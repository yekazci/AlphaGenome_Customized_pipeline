"""
================================================================================
MODULE : ag_predict.py
PURPOSE: Run AlphaGenome predictions for one or many prediction windows, and
         convert the returned TrackData objects into a tidy long-format
         DataFrame with correct, resolution-aware genomic coordinates.

WHY THIS MODULE EXISTS:
    AlphaGenome returns an Output object holding one TrackData per modality.
    Each TrackData is a (n_positions x n_tracks) array plus a metadata table.
    To do anything downstream — subset, summarise, join to other data — that
    array must be turned into rows carrying explicit genomic coordinates. Doing
    that conversion correctly requires the track resolution, because not every
    modality is predicted at 1 bp.

THE SIZE PROBLEM, AND THE slice_to ARGUMENT:
    Long format is expensive. One 16,384 bp window with 137 tracks is
    16,384 x 137 = 2.24 MILLION rows for a SINGLE region. For thousands of
    regions this is unusable.

    The fix is to slice the TrackData down to the region the user actually
    cares about BEFORE converting to long format. A 500 bp peak inside a
    16,384 bp window is a ~32x reduction, and the discarded positions are pure
    flanking context that no summary statistic would have used anyway.

    Therefore:
        slice_to=None      -> full prediction window. Use for PLOTTING a single
                              region, where the flanking context is the point.
        slice_to=<Interval> -> only the requested sub-interval. Use for BATCH
                              summarisation over many regions.

INPUTS :
    - an initialised dna_client model
    - prediction windows from ag_intervals.build_prediction_window(s)
    - ontology terms and output types from ag_ontology

OUTPUTS:
    - Output objects (raw model results), and/or
    - tidy long DataFrames with columns:
        region_id, chrom, pos, bin_width, output_type, track_index, value,
        + all track metadata columns

TOOLS  : alphagenome >= 0.1.0, numpy, pandas

USAGE  :
    import sys
    sys.path.append('python_scripts')
    import ag_intervals as agi, ag_ontology as ago, ag_predict as agp

    win  = agi.build_prediction_window('chr16', 66830745, 66831245, region_id='peak1')
    out  = agp.predict_region(dna_model, win, ontology_terms=curies,
                              requested_outputs=otypes)
    long_tbl = agp.output_to_long(out, region_id='peak1')

NOTES  :
    - Positions are bin STARTS. A row with pos=p and bin_width=w summarises the
      half-open genomic interval [p, p + w).
    - splice_junctions is returned as JunctionData, not TrackData, and is
      skipped by the tidy conversion (it is a junction list, not a signal track).
    - contact_maps values are not a simple (position x track) matrix and are
      likewise skipped by the tidy conversion.
================================================================================
"""

# ── IMPORTS ───────────────────────────────────────────────────────────────────

from __future__ import annotations
# Lazily-evaluated type hints; no runtime effect.

from pathlib import Path
# Path: used for building and creating cache file paths portably.

from typing import Any, Dict, Iterable, List, Optional, Sequence, Union
# Typing helpers documenting the signatures below. No runtime effect.

import time
# time: used to report elapsed prediction time, which is the dominant cost here.

import numpy as np
# numpy: array reshaping for the vectorised long-format conversion.

import pandas as pd
# pandas: the tidy output format and the parquet cache.

from alphagenome.data import genome
# genome: provides genome.Interval, needed to construct slice targets.

from alphagenome.models import dna_client
# dna_client: the model client; also provides the Organism enum.

from alphagenome.models import dna_output
# dna_output: provides OutputType and the Output container returned by the model.


# ── MODULE-LEVEL CONSTANTS ────────────────────────────────────────────────────

DEFAULT_OUTPUT_TYPES = (
    dna_output.OutputType.RNA_SEQ,
    dna_output.OutputType.CAGE,
    dna_output.OutputType.DNASE,
    dna_output.OutputType.ATAC,
    dna_output.OutputType.CHIP_HISTONE,
    dna_output.OutputType.CHIP_TF,
)
# The six modalities requested by the original pipeline, kept as the default so
# a plain call reproduces earlier behaviour.
#
# NOT INCLUDED BY DEFAULT, AND WHY:
#   SPLICE_SITES / SPLICE_SITE_USAGE  - splice-centric; not chromatin signal.
#   SPLICE_JUNCTIONS                  - returns JunctionData, a different shape.
#   CONTACT_MAPS                      - 2-D contact matrix, not a signal track.
#   PROCAP                            - human-only; opt in explicitly if wanted.
#   Pass requested_outputs= to request any of these deliberately.

_SKIP_IN_LONG_FORMAT = {
    dna_output.OutputType.SPLICE_JUNCTIONS,
    dna_output.OutputType.CONTACT_MAPS,
}
# Output types that cannot be represented as (position x track) rows. They are
# skipped by the tidy conversion with a warning rather than crashing it.

SLICE_MODES = ('start_within', 'overlap')
# How to decide which BINS belong to a requested sub-interval.
#
# WHY THIS CHOICE EXISTS AT ALL:
#   Not every modality is predicted at 1 bp. In practice CHIP_HISTONE and
#   CHIP_TF come back at 128 bp resolution, so a 16,384 bp window holds only
#   128 bins. A user region such as a 500 bp peak therefore does NOT align to
#   bin boundaries, and "which bins are in this region" has two defensible
#   answers:
#
#     'start_within' : keep bins whose START falls inside [start, end).
#                      A 500 bp peak on a 128 bp track keeps 3 bins.
#                      This reproduces the behaviour of the earlier pipeline,
#                      which filtered the long table with
#                      (pos >= start) & (pos < end).
#
#     'overlap'      : keep bins that overlap [start, end) by at least 1 bp.
#                      The same peak keeps 4 bins, because the bin straddling
#                      the left edge is retained.
#                      This matches TrackData.slice_by_interval(
#                      match_resolution=True), which silently widens the
#                      interval to bin boundaries.
#
#   For 1 bp tracks the two modes are IDENTICAL, so this only ever changes
#   CHIP_HISTONE and CHIP_TF (and any other binned modality).
#
#   'start_within' is the default because it preserves comparability with
#   previous runs. Choose 'overlap' when discarding a partially-covered bin
#   would lose real signal — most relevant for regions only a few bins wide.

DEFAULT_SLICE_MODE = 'start_within'
# Default bin-membership rule. See SLICE_MODES above for the reasoning.


# ── FUNCTION 1: supports_batch_prediction ─────────────────────────────────────

def supports_batch_prediction(dna_model) -> bool:
    """
    function contract ────────────────────────────────────────────────────────
      name      : supports_batch_prediction
      purpose   : Report whether the installed alphagenome client exposes the
                  native batch method predict_intervals().
      param 1   : dna_model — the AlphaGenome client.
      returns   : bool.
    ───────────────────────────────────────────────────────────────────────────

    WHY THIS CHECK EXISTS:
        predict_intervals() (plural) handles batching and parallelism inside the
        library, but it is not present in every alphagenome version. Rather than
        pinning to one version, predict_regions() calls this and falls back to a
        sequential loop over predict_interval() when the batch method is absent.
        The tidy output is identical either way.
    """

    return hasattr(dna_model, 'predict_intervals')
    # A plain attribute check: present means we can use the batch path.


# ── FUNCTION 2: predict_region (single window) ────────────────────────────────

def predict_region(
    dna_model,
    window: Union[Dict[str, Any], genome.Interval],
    ontology_terms: Sequence[str],
    requested_outputs: Iterable = DEFAULT_OUTPUT_TYPES,
    organism=dna_client.Organism.HOMO_SAPIENS,
    verbose: bool = True,
):
    """
    function contract ────────────────────────────────────────────────────────
      name      : predict_region
      purpose   : Predict all requested modalities for ONE prediction window.
      param 1   : dna_model — initialised AlphaGenome client.
      param 2   : window — window record dict from ag_intervals, OR a bare
                  genome.Interval.
      param 3   : ontology_terms — sequence of CURIE strings.
      param 4   : requested_outputs — iterable of OutputType.
      param 5   : organism — dna_client.Organism.
      param 6   : verbose — bool — print interval and elapsed time.
      returns   : dna_output.Output.
      assumes   : the interval width is a supported sequence length (guaranteed
                  when the window came from ag_intervals).
    ───────────────────────────────────────────────────────────────────────────

    NO FALLBACK-TO-INDIVIDUAL-MODALITY LOGIC:
        The original implementation wrapped the combined call in a try/except
        and, on failure, re-requested each modality separately. That hid the
        cause of failures and could silently multiply API calls by six. Here a
        failed prediction raises, so the reason is visible. Request fewer
        modalities explicitly if a combined request is genuinely too large.
    """

    interval = window['interval'] if isinstance(window, dict) else window
    # Accept either a window record (the normal case, from ag_intervals) or a
    # bare Interval (convenient for ad-hoc exploration).

    if interval is None:
        raise ValueError(
            'window has no interval; it may be a row flagged with an error by '
            'ag_intervals.build_prediction_windows().'
        )

    requested_outputs = list(requested_outputs)
    # Materialise once. An iterator would be consumed by the verbose print.

    if verbose:
        print(
            f'[predict_region] {interval} | '
            f'{len(requested_outputs)} output type(s) | '
            f'{len(ontology_terms)} ontology term(s)'
        )

    start_time = time.time()
    # Track elapsed time: the API call dominates the cost of this whole module.

    output = dna_model.predict_interval(
        interval=interval,
        organism=organism,
        requested_outputs=requested_outputs,
        ontology_terms=list(ontology_terms),
    )
    # The single network call. ontology_terms is coerced to a list because some
    # versions reject other sequence types.

    if verbose:
        print(f'[predict_region] done in {time.time() - start_time:.1f}s')

    return output
    # Raw Output object; convert with output_to_long() when needed.


# ── FUNCTION 3: predict_regions (many windows) ────────────────────────────────

def predict_regions(
    dna_model,
    windows_tbl: pd.DataFrame,
    ontology_terms: Sequence[str],
    requested_outputs: Iterable = DEFAULT_OUTPUT_TYPES,
    organism=dna_client.Organism.HOMO_SAPIENS,
    max_workers: int = 5,
    progress_bar: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : predict_regions
      purpose   : Predict all requested modalities for MANY prediction windows,
                  using the library's native batch method when available.
      param 1   : dna_model — initialised AlphaGenome client.
      param 2   : windows_tbl — DataFrame from ag_intervals.build_prediction_windows().
      param 3   : ontology_terms — sequence of CURIE strings.
      param 4   : requested_outputs — iterable of OutputType.
      param 5   : organism — dna_client.Organism.
      param 6   : max_workers — int — parallel requests (batch path only).
      param 7   : progress_bar — bool — show the library's progress bar.
      param 8   : verbose — bool — print a summary.
      returns   : dict mapping region_id -> Output, for successful regions only.
      assumes   : windows_tbl has 'region_id', 'interval' and 'error' columns.
    ───────────────────────────────────────────────────────────────────────────

    WHY A DICT KEYED BY region_id:
        A list would rely on positional correspondence with the input table,
        which silently breaks as soon as any region is skipped. Keying by
        region_id makes the association explicit and order-independent.

    ROWS WITH ERRORS ARE SKIPPED:
        Windows flagged by ag_intervals (e.g. exceeding the maximum supported
        length) have interval=None and are excluded here rather than causing
        the batch to fail.
    """

    if 'interval' not in windows_tbl.columns:
        raise KeyError(
            "windows_tbl has no 'interval' column; expected the output of "
            'ag_intervals.build_prediction_windows().'
        )

    if 'error' in windows_tbl.columns:
        usable_tbl = windows_tbl[windows_tbl['error'].isna()].copy()
        # Drop rows for which no valid window could be built.
    else:
        usable_tbl = windows_tbl.copy()

    usable_tbl = usable_tbl[usable_tbl['interval'].notna()]
    # Belt and braces: also drop any row whose interval is None for other reasons.

    n_skipped = len(windows_tbl) - len(usable_tbl)
    # Report how many regions are not being predicted, so a silent drop is
    # impossible to miss.

    if len(usable_tbl) == 0:
        raise ValueError('No usable prediction windows in windows_tbl.')

    intervals = list(usable_tbl['interval'])
    region_ids = list(usable_tbl['region_id'].astype(str))
    # Parallel lists; zipped back together after prediction.

    requested_outputs = list(requested_outputs)
    ontology_terms = list(ontology_terms)
    # Materialise once, reused for every call below.

    if verbose:
        print(
            f'[predict_regions] {len(intervals)} region(s)'
            + (f' ({n_skipped} skipped)' if n_skipped else '')
            + f' | {len(requested_outputs)} output type(s)'
            f' | {len(ontology_terms)} ontology term(s)'
        )

    start_time = time.time()
    # Wall-clock timer for the whole batch.

    if supports_batch_prediction(dna_model):
        # PREFERRED PATH: the library batches and parallelises internally.
        if verbose:
            print(f'[predict_regions] using native predict_intervals '
                  f'(max_workers={max_workers})')

        outputs = dna_model.predict_intervals(
            intervals=intervals,
            organism=organism,
            requested_outputs=requested_outputs,
            ontology_terms=ontology_terms,
            progress_bar=progress_bar,
            max_workers=max_workers,
        )
        # Returns a list of Output objects in the same order as `intervals`.

    else:
        # FALLBACK PATH: older clients have no predict_intervals(). We loop.
        if verbose:
            print('[predict_regions] predict_intervals not available; '
                  'falling back to sequential predict_interval calls')

        outputs = []
        # Collected in input order so the zip below still aligns.

        for idx, interval in enumerate(intervals):
            if verbose and (idx % 10 == 0):
                # Print every tenth region: enough to see progress, not enough
                # to flood the notebook on a large run.
                print(f'  [{idx + 1}/{len(intervals)}] {interval}')

            outputs.append(
                dna_model.predict_interval(
                    interval=interval,
                    organism=organism,
                    requested_outputs=requested_outputs,
                    ontology_terms=ontology_terms,
                )
            )

    elapsed = time.time() - start_time
    # Total wall-clock time for the batch.

    if verbose:
        per_region = elapsed / max(len(intervals), 1)
        print(
            f'[predict_regions] {len(outputs)} prediction(s) in '
            f'{elapsed / 60:.1f} min ({per_region:.2f}s per region)'
        )

    return dict(zip(region_ids, outputs))
    # region_id -> Output. Order-independent and safe against skipped rows.


# ── FUNCTION 4: track_data_to_long ────────────────────────────────────────────

def track_data_to_long(
    tdata,
    output_type_name: str,
    region_id: str,
    slice_to: Optional[genome.Interval] = None,
    slice_mode: str = DEFAULT_SLICE_MODE,
    extra_cols: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : track_data_to_long
      purpose   : Convert ONE TrackData object into tidy long format with
                  correct, resolution-aware genomic coordinates.
      param 1   : tdata — TrackData — one modality's predictions.
      param 2   : output_type_name — str — e.g. 'ATAC' (plain name, not enum).
      param 3   : region_id — str — identifier carried into every row.
      param 4   : slice_to — genome.Interval or None — if given, only bins
                  belonging to this interval are converted. This is the
                  memory-saving path; see the module docstring.
      param 5   : slice_mode — str — 'start_within' (default) or 'overlap'.
                  Only affects binned modalities; see SLICE_MODES.
      param 6   : extra_cols — dict or None — constant columns to append.
      returns   : DataFrame with one row per (kept position, track).
      assumes   : tdata.values is 2-D, shaped (n_positions, n_tracks).
      raises    : ValueError if slice_mode is not a recognised mode.
    ───────────────────────────────────────────────────────────────────────────

    HOW POSITIONS ARE COMPUTED:
        positions = interval.start + arange(n_positions) * resolution

        Each row's `pos` is the START of a bin covering [pos, pos + bin_width),
        and `bin_end` records that end explicitly. For 1 bp tracks bin_width is
        1 and pos is a single base. Recording bin_width and bin_end means
        downstream code never has to guess whether a position is a base or a
        bin — exactly the ambiguity that makes coordinate bugs hard to find.

    RESOLUTION IS NOT ALWAYS 1 bp:
        In practice CHIP_HISTONE and CHIP_TF are returned at 128 bp, so a
        16,384 bp window yields only 128 bins for those modalities and a 500 bp
        peak covers just 3-4 of them. Any summary computed over such a region
        is therefore an average over a handful of coarse bins, not over 500
        base-resolution values. slice_mode determines which of those few bins
        are kept, so on short regions it is not a cosmetic choice.
    """

    if tdata is None:
        return pd.DataFrame()
        # Nothing predicted for this modality; an empty frame concatenates
        # harmlessly.

    values = getattr(tdata, 'values', None)
    metadata = getattr(tdata, 'metadata', None)
    # Defensive access: a malformed or unexpected object yields None rather
    # than an AttributeError deep inside the arithmetic below.

    if values is None or metadata is None or len(metadata) == 0:
        return pd.DataFrame()
        # No tracks of this modality were returned (common when the requested
        # ontology terms have no data for it).

    if getattr(values, 'ndim', 0) != 2:
        # Guard for CONTACT_MAPS and anything else that is not a simple
        # (position x track) matrix.
        print(
            f'[track_data_to_long] SKIPPING {output_type_name} for {region_id}: '
            f'values has ndim={getattr(values, "ndim", "?")}, expected 2.'
        )
        return pd.DataFrame()

    n_positions, n_tracks = values.shape
    # Shape of the FULL predicted window, before any slicing.

    resolution = int(getattr(tdata, 'resolution', 1))
    # Bin width in bp. NOT always 1: CHIP_HISTONE and CHIP_TF are returned at
    # 128 bp, so a 16,384 bp window holds only 128 bins for those modalities.
    # Defaulting to 1 keeps behaviour sane if the attribute is ever absent.

    interval = getattr(tdata, 'interval', None)
    # The genomic interval this TrackData covers.

    if interval is not None:
        positions = interval.start + np.arange(n_positions, dtype=np.int64) * resolution
        # THE CORRECT COORDINATE CALCULATION. Bin i starts at
        # interval.start + i * resolution. Exact integer arithmetic; no
        # assumption that the interval width divides evenly by anything.
    else:
        positions = np.arange(n_positions, dtype=np.int64)
        # No interval attached (should not happen for model output). Fall back
        # to relative indices so the data is still usable, and make the absence
        # visible by the fact that positions start at 0.

    if slice_to is not None:
        # MEMORY-SAVING PATH. We restrict to the requested sub-interval BEFORE
        # building any rows, which for a 500 bp peak inside a 16,384 bp window
        # is roughly a 33x reduction on 1 bp tracks.
        #
        # WHY WE MASK POSITIONS INSTEAD OF CALLING slice_by_interval():
        #   TrackData.slice_by_interval() requires the interval width to be
        #   divisible by the track resolution, and raises ValueError otherwise.
        #   A 500 bp peak on a 128 bp track violates that. Its
        #   match_resolution=True option works, but silently WIDENS the
        #   interval to bin boundaries (500 bp -> 512 bp), which changes the
        #   answer without saying so. Masking on bin coordinates here is exact,
        #   has no divisibility constraint, and lets the caller choose the
        #   membership rule explicitly via slice_mode.

        if slice_mode not in SLICE_MODES:
            raise ValueError(
                f"slice_mode must be one of {SLICE_MODES}, got '{slice_mode}'."
            )

        bin_starts = positions
        # Start coordinate of each bin (inclusive).

        bin_ends = positions + resolution
        # End coordinate of each bin (exclusive). For 1 bp tracks this is
        # simply bin_starts + 1.

        if slice_mode == 'start_within':
            keep_mask = (bin_starts >= slice_to.start) & (bin_starts < slice_to.end)
            # Keep a bin only if its START lies inside the requested interval.
            # This reproduces the earlier pipeline's long-table filter
            # (pos >= start) & (pos < end), so results stay comparable.
        else:
            keep_mask = (bin_starts < slice_to.end) & (bin_ends > slice_to.start)
            # Keep any bin overlapping the requested interval by >= 1 bp,
            # including one straddling each edge. Equivalent to
            # slice_by_interval(match_resolution=True).

        if not keep_mask.any():
            return pd.DataFrame()
            # The requested slice selected no bins — either it fell outside the
            # predicted window, or (on a coarse track) it is narrower than one
            # bin and contains no bin start. Returning empty is correct; the
            # caller can switch to slice_mode='overlap' if that is unwanted.

        values = np.asarray(values)[keep_mask, :]
        # Restrict the value matrix to the kept bins. Rows are positions, so
        # this is a row mask; all tracks are retained.

        positions = positions[keep_mask]
        # Keep the coordinate vector aligned with the masked values.

        n_positions = values.shape[0]
        # Refresh the position count used by the flattening below.

    value_vec = np.asarray(values, dtype=np.float32).reshape(-1, order='F')
    # Flatten column-major (order='F'): all positions of track 0, then all
    # positions of track 1, and so on. This ordering lets the position and
    # track-index columns below be built with a single tile/repeat each,
    # which is far cheaper than pandas' melt().
    # float32 halves memory versus float64 and matches the model's precision.

    pos_vec = np.tile(positions, n_tracks)
    # Positions repeat once per track: [p0..pn, p0..pn, ...] — matching the
    # column-major flattening above.

    track_index_vec = np.repeat(np.arange(n_tracks, dtype=np.int32), n_positions)
    # Track index is constant within each block of n_positions values.

    long_tbl = pd.DataFrame({
        'region_id': region_id,          # scalar, broadcast by pandas.
        'output_type': output_type_name, # plain modality name.
        'pos': pos_vec,                  # bin START coordinate (inclusive).
        'bin_end': pos_vec + np.int64(resolution),
        # Bin END coordinate (exclusive). Stored explicitly so that a bin
        # extending beyond the edge of a requested region is VISIBLE in the
        # data rather than implied. On 1 bp tracks this is simply pos + 1.
        'bin_width': np.int32(resolution),  # bin width in bp.
        'track_index': track_index_vec,  # 0-based index into metadata.
        'value': value_vec,              # the predicted signal.
    })
    # Built in one construction call from pre-computed arrays.

    if interval is not None:
        long_tbl['chrom'] = interval.chromosome
        # Chromosome as a scalar column. Kept separate from `pos` so downstream
        # joins and groupbys are straightforward.

    meta = metadata.reset_index(drop=True).copy()
    # Track metadata, one row per track, indexed 0..n_tracks-1 to match
    # track_index above.

    meta['track_index'] = np.arange(len(meta), dtype=np.int32)
    # Explicit join key rather than relying on the index.

    long_tbl = long_tbl.merge(meta, on='track_index', how='left')
    # Attach name, biosample_name, histone_mark, transcription_factor, strand
    # and the rest to every row.

    if extra_cols:
        for col_name, col_value in extra_cols.items():
            long_tbl[col_name] = col_value
            # Constant columns, e.g. a run label or the ontology term set used.

    return long_tbl
    # One row per (position, track), fully annotated.


# ── FUNCTION 5: output_to_long ────────────────────────────────────────────────

def output_to_long(
    output,
    region_id: str,
    requested_outputs: Optional[Iterable] = None,
    slice_to: Optional[genome.Interval] = None,
    slice_mode: str = DEFAULT_SLICE_MODE,
    extra_cols: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : output_to_long
      purpose   : Convert a whole Output object (all modalities) into a single
                  tidy long DataFrame.
      param 1   : output — dna_output.Output — result of a prediction call.
      param 2   : region_id — str — identifier carried into every row.
      param 3   : requested_outputs — iterable of OutputType or None. If None,
                  every OutputType that is populated is converted.
      param 4   : slice_to — genome.Interval or None — see track_data_to_long().
      param 5   : slice_mode — str — 'start_within' or 'overlap'; only affects
                  binned modalities such as CHIP_HISTONE and CHIP_TF.
      param 6   : extra_cols — dict or None — constant columns to append.
      param 7   : verbose — bool — report per-modality row counts.
      returns   : concatenated DataFrame across modalities (empty if none).
    ───────────────────────────────────────────────────────────────────────────

    Uses Output.get(output_type) rather than attribute sniffing, so adding a new
    modality to AlphaGenome requires no change here.
    """

    if requested_outputs is None:
        requested_outputs = list(dna_output.OutputType)
        # Convert whatever is populated. Unpopulated modalities return None from
        # .get() and are skipped below.

    frames: List[pd.DataFrame] = []
    # One DataFrame per modality, concatenated at the end.

    for output_type in requested_outputs:
        if output_type in _SKIP_IN_LONG_FORMAT:
            # SPLICE_JUNCTIONS is JunctionData; CONTACT_MAPS is not a
            # (position x track) matrix. Neither fits this table shape.
            tdata_check = output.get(output_type)
            if tdata_check is not None and verbose:
                print(
                    f'[output_to_long] skipping {output_type.name} '
                    '(not representable as position x track rows)'
                )
            continue

        tdata = output.get(output_type)
        # Output.get() returns the TrackData for this modality, or None.

        if tdata is None:
            continue
            # Modality not requested, or no tracks matched the ontology terms.

        frame = track_data_to_long(
            tdata=tdata,
            output_type_name=output_type.name,
            region_id=region_id,
            slice_to=slice_to,
            slice_mode=slice_mode,
            extra_cols=extra_cols,
        )
        # Per-modality conversion, including any slicing.

        if len(frame) > 0:
            frames.append(frame)
            if verbose:
                print(
                    f'[output_to_long] {output_type.name}: {len(frame):,} rows '
                    f'({frame["track_index"].nunique()} tracks)'
                )

    if len(frames) == 0:
        return pd.DataFrame()
        # Nothing convertible; an empty frame is a valid result.

    long_tbl = pd.concat(frames, ignore_index=True)
    # Single concatenation at the end rather than repeated appends.

    leading = [
        'region_id', 'chrom', 'pos', 'bin_end', 'bin_width', 'output_type',
        'track_index', 'value',
    ]
    # Fixed leading column order so every produced table looks the same.

    present_leading = [c for c in leading if c in long_tbl.columns]
    trailing = [c for c in long_tbl.columns if c not in present_leading]
    long_tbl = long_tbl[present_leading + trailing]
    # Reorder: identity and coordinates first, metadata after.

    return long_tbl


# ── FUNCTION 6: predictions_to_long ───────────────────────────────────────────

def predictions_to_long(
    outputs: Dict[str, Any],
    windows_tbl: Optional[pd.DataFrame] = None,
    slice_to_original: bool = False,
    slice_mode: str = DEFAULT_SLICE_MODE,
    requested_outputs: Optional[Iterable] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : predictions_to_long
      purpose   : Convert many Output objects into one tidy long DataFrame,
                  optionally slicing each back to its original user region.
      param 1   : outputs — dict — region_id -> Output, from predict_regions().
      param 2   : windows_tbl — DataFrame or None — required when
                  slice_to_original is True, to supply the original coordinates.
      param 3   : slice_to_original — bool — if True, each region's predictions
                  are sliced to orig_start/orig_end before conversion.
      param 4   : slice_mode — str — 'start_within' or 'overlap'; only affects
                  binned modalities such as CHIP_HISTONE and CHIP_TF.
      param 5   : requested_outputs — iterable of OutputType or None.
      param 6   : verbose — bool — print progress and totals.
      returns   : concatenated tidy DataFrame across all regions.
      assumes   : when slicing, windows_tbl contains region_id, chromosome,
                  orig_start and orig_end.
    ───────────────────────────────────────────────────────────────────────────

    SET slice_to_original=True FOR ANY BATCH OF REALISTIC SIZE.
        Converting full windows for many regions produces enormous tables:
        16,384 positions x ~137 tracks = 2.24 million rows PER REGION. Slicing
        a 500 bp region out of a 16,384 bp window first is a ~33x reduction and
        discards only flanking context.
    """

    slice_lookup: Dict[str, genome.Interval] = {}
    # region_id -> the original interval to slice to. Empty when not slicing.

    if slice_to_original:
        if windows_tbl is None:
            raise ValueError(
                'slice_to_original=True requires windows_tbl to supply the '
                'original coordinates.'
            )

        required = {'region_id', 'chromosome', 'orig_start', 'orig_end'}
        missing = required - set(windows_tbl.columns)
        if missing:
            raise KeyError(f'windows_tbl is missing column(s): {sorted(missing)}')

        for row in windows_tbl.itertuples(index=False):
            # One Interval object per region. This loop is over regions (not
            # rows of signal), so it is cheap even for thousands of regions.
            if pd.isna(row.orig_start) or pd.isna(row.orig_end):
                continue
                # Skip rows flagged with an error upstream.
            slice_lookup[str(row.region_id)] = genome.Interval(
                chromosome=str(row.chromosome),
                start=int(row.orig_start),
                end=int(row.orig_end),
            )

    frames: List[pd.DataFrame] = []
    # One DataFrame per region.

    total_regions = len(outputs)
    # For progress reporting.

    for idx, (region_id, output) in enumerate(outputs.items()):
        if verbose and total_regions > 20 and idx % 50 == 0:
            # Progress only for genuinely large batches, printed sparsely.
            print(f'[predictions_to_long] {idx}/{total_regions} regions converted')

        frame = output_to_long(
            output=output,
            region_id=region_id,
            requested_outputs=requested_outputs,
            slice_to=slice_lookup.get(region_id),
            # .get() returns None when not slicing, which is the full-window path.
            slice_mode=slice_mode,
            verbose=True,
            # to see if any track such as Splice junction is lost !!
        )

        if len(frame) > 0:
            frames.append(frame)

    if len(frames) == 0:
        if verbose:
            print('[predictions_to_long] no convertible predictions.')
        return pd.DataFrame()

    long_tbl = pd.concat(frames, ignore_index=True)
    # Single concatenation.

    if verbose:
        mem_mb = long_tbl.memory_usage(deep=True).sum() / 1024 ** 2
        print(
            f'[predictions_to_long] {len(long_tbl):,} rows from '
            f'{len(frames)} region(s) | {mem_mb:,.0f} MB in memory'
        )
        # Reporting memory here makes the size problem visible immediately,
        # rather than when the kernel dies.

    return long_tbl


# ── FUNCTION 7: save_predictions ──────────────────────────────────────────────

def save_predictions(
    long_tbl: pd.DataFrame,
    path: Union[str, Path],
    compression: str = 'snappy',
) -> Path:
    """
    function contract ────────────────────────────────────────────────────────
      name      : save_predictions
      purpose   : Write a tidy prediction table to parquet, creating parent
                  directories as needed.
      param 1   : long_tbl — DataFrame — tidy predictions.
      param 2   : path — str or Path — destination .parquet file.
      param 3   : compression — str — parquet codec.
      returns   : Path actually written.
    ───────────────────────────────────────────────────────────────────────────

    Caching matters here because predictions cost time and quota. Steps that
    consume predictions (subsetting, summarising, plotting) should read from
    this cache rather than re-predicting.
    """

    path = Path(path)
    # Normalise to Path for consistent handling.

    path.parent.mkdir(parents=True, exist_ok=True)
    # Create the output directory if it does not exist, so callers do not have
    # to remember to.

    long_tbl.to_parquet(path, index=False, compression=compression)
    # index=False: the row index carries no information here.

    size_mb = path.stat().st_size / 1024 ** 2
    print(f'[save_predictions] wrote {len(long_tbl):,} rows to {path} '
          f'({size_mb:,.1f} MB)')

    return path


# ── FUNCTION 8: load_predictions ──────────────────────────────────────────────

def load_predictions(
    path: Union[str, Path],
    columns: Optional[Sequence[str]] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : load_predictions
      purpose   : Read a tidy prediction table back from parquet.
      param 1   : path — str or Path — parquet file, or a glob pattern matching
                  several chunk files.
      param 2   : columns — sequence of str or None — read only these columns.
      param 3   : verbose — bool — print what was loaded.
      returns   : DataFrame.
    ───────────────────────────────────────────────────────────────────────────

    Passing `columns` is the single most effective way to keep memory down when
    reading large prediction files: reading 6 of 20 columns reads roughly a
    third of the bytes.
    """

    path_str = str(path)
    # Glob detection works on the string form.

    if any(ch in path_str for ch in '*?['):
        import glob
        # Imported locally: only needed on the glob branch.

        files = sorted(glob.glob(path_str))
        if len(files) == 0:
            raise FileNotFoundError(f'No files matched pattern: {path_str}')

        frames = [pd.read_parquet(f, columns=columns) for f in files]
        # Read every matching chunk with the same column projection.

        long_tbl = pd.concat(frames, ignore_index=True)

        if verbose:
            print(f'[load_predictions] {len(long_tbl):,} rows from '
                  f'{len(files)} file(s)')
    else:
        long_tbl = pd.read_parquet(path_str, columns=columns)

        if verbose:
            print(f'[load_predictions] {len(long_tbl):,} rows from {path_str}')

    return long_tbl


# ── FUNCTION 9: inspect_output ────────────────────────────────────────────────

def inspect_output(output, region_id: str = '') -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : inspect_output
      purpose   : Report, per modality, the shape, resolution, interval and
                  track count of a prediction — before converting anything.
      param 1   : output — dna_output.Output.
      param 2   : region_id — str — label for the printed header.
      returns   : DataFrame, one row per populated modality.
    ───────────────────────────────────────────────────────────────────────────

    RUN THIS FIRST ON ANY NEW PREDICTION.
        It answers the questions that determine whether downstream coordinate
        handling is correct: what resolution is each modality predicted at, how
        many positions and tracks came back, and does the reported interval
        match the window that was requested. The `est_long_rows` column also
        makes the cost of long-format conversion explicit before you pay it.
    """

    rows: List[Dict[str, Any]] = []
    # One record per populated modality.

    for output_type in dna_output.OutputType:
        tdata = output.get(output_type)
        # None when the modality was not requested or returned nothing.

        if tdata is None:
            continue

        values = getattr(tdata, 'values', None)
        shape = tuple(values.shape) if values is not None else None
        # Raw array shape, whatever its dimensionality.

        n_positions = shape[0] if shape and len(shape) >= 1 else None
        n_tracks = getattr(tdata, 'num_tracks', None)
        # num_tracks is a TrackData property; JunctionData may not have it.

        interval = getattr(tdata, 'interval', None)
        resolution = getattr(tdata, 'resolution', None)

        rows.append({
            'output_type': output_type.name,       # modality name.
            'values_shape': str(shape),            # as a string, shapes vary in ndim.
            'n_positions': n_positions,            # first axis length.
            'n_tracks': n_tracks,                  # number of tracks returned.
            'resolution_bp': resolution,           # bin width.
            'interval': str(interval) if interval is not None else None,
            'interval_width': interval.width if interval is not None else None,
            'est_long_rows': (
                n_positions * n_tracks
                if (n_positions is not None and n_tracks is not None)
                else None
            ),
            # Rows this modality would contribute to a long-format table.
        })

    if len(rows) == 0:
        print(f'[inspect_output] {region_id}: no populated modalities.')
        return pd.DataFrame()

    inspect_tbl = pd.DataFrame(rows)

    total_rows = inspect_tbl['est_long_rows'].sum(skipna=True)
    # Total cost of converting this one region to long format.

    print(
        f'[inspect_output] {region_id}: {len(inspect_tbl)} modality(ies), '
        f'~{total_rows:,.0f} rows if converted to long format at full window width.'
    )

    return inspect_tbl


# ── RE-ENTRY STATE SUMMARY ────────────────────────────────────────────────────
# If you are returning to this module after an interruption, read this block.
#
# What this module produces:
#   - predict_region()      -> Output for one window.
#   - predict_regions()     -> dict region_id -> Output (batch, with fallback).
#   - track_data_to_long()  -> tidy rows for ONE modality, resolution-aware.
#   - output_to_long()      -> tidy rows for ALL modalities of one region.
#   - predictions_to_long() -> tidy rows for MANY regions, optional slicing.
#   - save_predictions()    -> parquet cache.
#   - load_predictions()    -> read cache, supports globs and column projection.
#   - inspect_output()      -> per-modality shape/resolution report.
#
# What the next step expects:
#   - ag_subset.py works on the same window records and can either slice
#     TrackData directly (cheap) or filter an existing long table (flexible).
#   - ag_summarize.py consumes the tidy long table and groups by
#     region_id x track to produce per-region summary statistics.
#
# Key facts to remember:
#   1. `pos` is a BIN START. The row covers [pos, pos + bin_width).
#      For 1 bp tracks bin_width is 1 and pos is a single base.
#   2. Long format is expensive: full 16,384 bp window x 137 tracks is ~2.24
#      million rows PER REGION. Use slice_to / slice_to_original for batches.
#   3. SPLICE_JUNCTIONS (JunctionData) and CONTACT_MAPS (non-2-D) are skipped
#      by the tidy conversion by design, not by accident.
#   4. There is no fallback-to-individual-modality retry. A failed prediction
#      raises so the cause is visible.
# ──────────────────────────────────────────────────────────────────────────────
