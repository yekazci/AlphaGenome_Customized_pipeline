"""
================================================================================
MODULE : ag_intervals.py
PURPOSE: Build AlphaGenome-compatible prediction windows from user-supplied
         genomic regions, and record the exact relationship between the region
         the user asked for and the (larger) window actually sent to the model.

WHY THIS MODULE EXISTS:
    AlphaGenome only accepts a small set of fixed input sequence lengths. A user
    region (e.g. a 500 bp ATAC peak) must therefore be expanded to the nearest
    supported length before prediction. Downstream steps then need to slice the
    prediction back down to the original region. Doing that correctly requires
    knowing how much padding was added on each side — information that is lost
    if only the final interval is returned. Every function here therefore
    carries that padding forward explicitly.

INPUTS :
    - chromosome / start / end coordinates (0-based, half-open; BED convention)
    - or a pandas DataFrame / list of dicts of many such regions

OUTPUTS:
    - a "window record" dict (single region), or
    - a pandas DataFrame of window records (many regions), each containing the
      original interval, the predicted interval, the chosen length, and the
      left/right padding.

TOOLS  : alphagenome >= 0.1.0, numpy, pandas

USAGE  :
    import sys
    sys.path.append('python_scripts')
    import ag_intervals as agi

    win = agi.build_prediction_window('chr16', 66830745, 66831245, region_id='peak1')
    wins_tbl = agi.build_prediction_windows(regions_df)

NOTES  :
    - Coordinates follow the AlphaGenome / BED convention: 0-based, half-open,
      so an interval includes `start` up to and including `end - 1`.
    - 2048 bp (2 kb) is EXCLUDED by default. See get_supported_lengths().
================================================================================
"""

# ── IMPORTS ───────────────────────────────────────────────────────────────────

from __future__ import annotations
# `from __future__ import annotations` makes all type hints lazily evaluated as
# strings. This lets us annotate with types that may not exist at import time
# and avoids circular-import problems. Harmless on all supported Python versions.

from typing import Any, Dict, Iterable, List, Optional, Sequence, Union
# Typing helpers used only for readability of the function signatures below.
# They have no runtime effect but document exactly what each argument expects.

import numpy as np
# numpy: used for the vectorised path in build_prediction_windows(). The whole
# point of using numpy here is to avoid a Python-level loop over regions.

import pandas as pd
# pandas: the many-region functions accept and return DataFrames, because that
# is the natural container for a region table read from a CSV/BED file.

from alphagenome.data import genome
# genome: provides genome.Interval, the object AlphaGenome's predict_interval()
# expects. We construct these at the very end, after all arithmetic is done.

from alphagenome.models import dna_client
# dna_client: provides SUPPORTED_SEQUENCE_LENGTHS (the authoritative dict of
# lengths the server accepts) and validate_sequence_length() (which raises
# ValueError on an unsupported length).


# ── MODULE-LEVEL CONSTANTS ────────────────────────────────────────────────────

DEFAULT_EXCLUDED_LENGTHS = (2048,)
# Sequence lengths that we deliberately refuse to use, even when the installed
# alphagenome version still advertises them as supported.
#
# WHY 2048 IS EXCLUDED:
#   alphagenome 0.1.0 lists SEQUENCE_LENGTH_2KB = 2048 as supported, and the
#   server accepts it. However, AlphaGenome removed 2 kb support in v0.5.0 on
#   the grounds that the model performs poorly at very short input lengths.
#   Excluding it here means:
#     (a) short regions snap to 16384 instead of 2048, matching the behaviour of
#         current alphagenome versions, so results stay comparable after upgrade;
#     (b) on any version where 2 kb is already gone, this exclusion is a
#         harmless no-op.
#   Pass exclude=() to get_supported_lengths() to override this and get the raw
#   library list back (only sensible when deliberately reproducing an old run).


# ── FUNCTION 1: get_supported_lengths ─────────────────────────────────────────

def get_supported_lengths(
    exclude: Iterable[int] = DEFAULT_EXCLUDED_LENGTHS,
) -> List[int]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : get_supported_lengths
      purpose   : Return the sequence lengths this pipeline is willing to send
                  to AlphaGenome, read from the installed library rather than
                  hardcoded, minus any explicitly excluded lengths.
      param 1   : exclude — iterable of int — lengths to drop from the library
                  list. Defaults to (2048,); see DEFAULT_EXCLUDED_LENGTHS.
      returns   : list of int, sorted ascending.
      assumes   : alphagenome is installed and exposes
                  dna_client.SUPPORTED_SEQUENCE_LENGTHS as a dict.
      raises    : RuntimeError if every supported length has been excluded.
    ───────────────────────────────────────────────────────────────────────────

    We read from the library (not a hardcoded list) so that a future alphagenome
    upgrade automatically propagates any change to the set of supported lengths.
    Note that the dict KEYS are rounded, human-friendly labels that do not match
    their values (e.g. 'SEQUENCE_LENGTH_100KB' maps to 131072, which is 128 KiB).
    We therefore always read .values() and never parse the key names.
    """

    library_lengths = dna_client.SUPPORTED_SEQUENCE_LENGTHS.values()
    # .values() gives the actual integer lengths. On alphagenome 0.1.0 this is
    # (2048, 16384, 131072, 524288, 1048576); on >= 0.5.0 the 2048 entry is
    # already absent.

    excluded_set = set(int(x) for x in exclude)
    # Normalise the exclusion list into a set of ints for O(1) membership tests,
    # and so the caller can pass a list, tuple, or set interchangeably.

    kept_lengths = [int(x) for x in library_lengths if int(x) not in excluded_set]
    # Keep every library length that is not excluded. int() coerces defensively
    # in case a future version stores these as numpy integers.

    kept_lengths = sorted(kept_lengths)
    # Sort ascending. Everything downstream (searchsorted, the "smallest length
    # that fits" rule) assumes ascending order, so we guarantee it here once
    # rather than re-sorting at each call site.

    if len(kept_lengths) == 0:
        # Defensive: if the caller excluded everything, no region can ever be
        # predicted. Fail loudly here rather than returning an empty list that
        # would cause a confusing error much later.
        raise RuntimeError(
            'No supported sequence lengths remain after exclusion. '
            f'Library offers {sorted(int(x) for x in library_lengths)}, '
            f'excluded {sorted(excluded_set)}.'
        )

    return kept_lengths
    # Return the sorted, filtered list.


# ── FUNCTION 2: find_optimal_supported_length ─────────────────────────────────

def find_optimal_supported_length(
    requested_length: int,
    supported_lengths: Optional[Sequence[int]] = None,
) -> Optional[int]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : find_optimal_supported_length
      purpose   : Find the smallest supported sequence length that can fully
                  contain a region of the requested width.
      param 1   : requested_length — int — width in bp of the region to cover.
      param 2   : supported_lengths — sequence of int or None — candidate
                  lengths. If None, get_supported_lengths() is used.
      returns   : int (the chosen length), or None if the request exceeds the
                  largest supported length.
      assumes   : supported_lengths, if supplied, is sorted ascending.
    ───────────────────────────────────────────────────────────────────────────

    Behaviour is identical to the original create_smart_interval() helper: pick
    the smallest window that fits. Returning None (rather than raising) is
    retained so the batch path can flag oversized regions without aborting.
    """

    if supported_lengths is None:
        supported_lengths = get_supported_lengths()
        # Default to the module-level policy (library list minus exclusions)
        # so callers do not have to thread this argument through everywhere.

    for length in sorted(supported_lengths):
        # Iterate ascending so the FIRST length that fits is also the SMALLEST
        # that fits. Sorting defensively costs nothing on a 4-element list.
        if length >= requested_length:
            # This window is wide enough to contain the whole region.
            return length

    return None
    # Fell through the loop: even the largest supported length is too small.
    # The caller decides whether that is an error or a row to flag.


# ── FUNCTION 3: build_prediction_window (single region) ───────────────────────

def build_prediction_window(
    chromosome: str,
    start: int,
    end: int,
    region_id: Optional[str] = None,
    pad_bp: int = 0,
    supported_lengths: Optional[Sequence[int]] = None,
    clamp_to_zero: bool = False,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : build_prediction_window
      purpose   : Expand one user region to the nearest supported AlphaGenome
                  sequence length, centred on the region, and return a record
                  describing BOTH the original and the predicted interval.
      param 1   : chromosome — str — e.g. 'chr16'.
      param 2   : start — int — 0-based inclusive start of the user region.
      param 3   : end — int — 0-based exclusive end of the user region.
      param 4   : region_id — str or None — stable identifier. If None, one is
                  generated as '<chrom>_<start>_<end>'.
      param 5   : pad_bp — int — extra bp added to EACH side before choosing the
                  supported length. Use this to force a larger context window.
      param 6   : supported_lengths — sequence of int or None — see
                  find_optimal_supported_length().
      param 7   : clamp_to_zero — bool — if True, a window that would start at a
                  negative coordinate is shifted right so it starts at 0.
                  Default False, which preserves the original behaviour exactly.
      param 8   : verbose — bool — print a human-readable summary of the window.
      returns   : dict with keys: region_id, chromosome, orig_start, orig_end,
                  orig_width, pred_start, pred_end, pred_width, pad_left,
                  pad_right, interval.
      assumes   : start < end, and both are non-negative integers.
      raises    : ValueError if start >= end, or if the padded region exceeds
                  the largest supported length.
    ───────────────────────────────────────────────────────────────────────────

    WHY WE RETURN PADDING AND NOT JUST THE INTERVAL:
        After prediction, the signal must be sliced back down to the region the
        user actually cares about. That slice needs to know where the original
        region sits inside the prediction window. Returning pad_left/pad_right
        (and the original coordinates) makes that a lookup instead of a
        re-derivation, which is where earlier versions of this workflow
        introduced avoidable coordinate bugs.
    """

    start = int(start)
    end = int(end)
    # Coerce to plain Python ints. numpy integer scalars can leak in from
    # DataFrame columns, and some alphagenome versions reject them when
    # constructing a genome.Interval.

    if start >= end:
        # A zero-width or inverted interval is always a caller error. Catch it
        # here where the message can name the offending coordinates.
        raise ValueError(
            f'Invalid region {chromosome}:{start}-{end}: start must be < end.'
        )

    if region_id is None:
        region_id = f'{chromosome}_{start}_{end}'
        # Deterministic fallback id. The same region always yields the same id,
        # which matters when joining results back to an input table later.

    orig_width = end - start
    # Width of the region the user actually asked about, before any expansion.

    padded_start = start - int(pad_bp)
    padded_end = end + int(pad_bp)
    # Apply the caller's explicit padding first. This is separate from the
    # automatic expansion to a supported length: pad_bp lets the user demand
    # extra biological context, and the supported-length snap then happens
    # around that already-padded region.

    padded_width = padded_end - padded_start
    # Width that the chosen supported length must be able to contain.

    optimal_length = find_optimal_supported_length(
        requested_length=padded_width,
        supported_lengths=supported_lengths,
    )
    # Smallest supported window that fully contains the padded region.

    if optimal_length is None:
        # The region is wider than AlphaGenome's largest input. There is no way
        # to predict it in one call, so this is a hard error for the single-
        # region path. (The batch path flags it instead — see below.)
        max_supported = max(
            supported_lengths
            if supported_lengths is not None
            else get_supported_lengths()
        )
        raise ValueError(
            f'Region {chromosome}:{padded_start}-{padded_end} '
            f'({padded_width:,} bp) exceeds the maximum supported sequence '
            f'length ({max_supported:,} bp).'
        )

    try:
        dna_client.validate_sequence_length(optimal_length)
        # Ask the library itself to confirm the length is acceptable. This
        # raises ValueError on failure and returns None on success. It is a
        # belt-and-braces check: our length came from the library's own list,
        # so this should never fire unless the exclusion logic is misused.
    except ValueError as exc:
        raise ValueError(
            f'Chosen length {optimal_length} rejected by '
            f'dna_client.validate_sequence_length: {exc}'
        ) from exc

    region_centre = (padded_start + padded_end) // 2
    # Integer midpoint of the padded region. Floor division matches the original
    # implementation, so odd-width regions round the same way they always did.

    pred_start = region_centre - optimal_length // 2
    # Place the window so its centre coincides with the region centre.

    pred_end = pred_start + optimal_length
    # End follows from start plus the exact supported length, guaranteeing that
    # pred_end - pred_start is EXACTLY a supported value (never off by one).

    if clamp_to_zero and pred_start < 0:
        # Optional guard for regions very close to the start of a chromosome,
        # where centring would produce a negative coordinate. We SHIFT the
        # window right rather than truncating it, because truncating would
        # change its width and make it an unsupported length.
        pred_end = pred_end - pred_start
        # Move the end right by the same amount we are about to move the start.
        pred_start = 0
        # Anchor at the chromosome start.

    pad_left = start - pred_start
    # How many bp of context sit to the LEFT of the user's original region
    # inside the prediction window. Note this is measured against the ORIGINAL
    # start, not the pad_bp-padded start, so it captures the total offset that
    # downstream slicing needs.

    pad_right = pred_end - end
    # Same, to the right of the user's original region.

    interval = genome.Interval(
        chromosome=str(chromosome),
        start=int(pred_start),
        end=int(pred_end),
    )
    # Build the AlphaGenome interval object last, once all arithmetic is
    # finished. str()/int() coercion guards against numpy scalar types, which
    # some alphagenome versions refuse to accept.

    window = {
        'region_id': region_id,          # stable identifier for joins.
        'chromosome': str(chromosome),   # chromosome name as given.
        'orig_start': start,             # user's region start (0-based).
        'orig_end': end,                 # user's region end (exclusive).
        'orig_width': orig_width,        # user's region width in bp.
        'pred_start': int(pred_start),   # prediction window start.
        'pred_end': int(pred_end),       # prediction window end.
        'pred_width': int(optimal_length),  # == pred_end - pred_start.
        'pad_left': int(pad_left),       # bp of context left of orig_start.
        'pad_right': int(pad_right),     # bp of context right of orig_end.
        'interval': interval,            # genome.Interval to send to the model.
    }
    # One flat dict so it can be turned into a DataFrame row directly, and so
    # every consumer reads the same key names whether it came from the single-
    # region or the many-region function.

    if verbose:
        # Human-readable summary, matching the spirit of the original
        # create_smart_interval(verbose=True) output.
        print(
            f'[{region_id}] {chromosome}:{start:,}-{end:,} '
            f'({orig_width:,} bp) -> {chromosome}:{pred_start:,}-{pred_end:,} '
            f'({optimal_length:,} bp) | pad L/R = {pad_left:,}/{pad_right:,}'
        )

    return window
    # Return the record. Callers that only want the interval use
    # window['interval'].


# ── FUNCTION 4: build_prediction_windows (many regions, vectorised) ───────────

def build_prediction_windows(
    regions: Union[pd.DataFrame, Sequence[Dict[str, Any]]],
    pad_bp: int = 0,
    supported_lengths: Optional[Sequence[int]] = None,
    clamp_to_zero: bool = False,
    chrom_col: str = 'chrom',
    start_col: str = 'start',
    end_col: str = 'end',
    id_col: str = 'id',
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : build_prediction_windows
      purpose   : Vectorised version of build_prediction_window() for many
                  regions at once.
      param 1   : regions — DataFrame or sequence of dicts — must provide
                  chromosome, start and end for each region; an id column is
                  optional and is generated when absent.
      param 2   : pad_bp — int — extra bp added to each side before snapping.
      param 3   : supported_lengths — sequence of int or None.
      param 4   : clamp_to_zero — bool — see build_prediction_window().
      param 5-8 : chrom_col / start_col / end_col / id_col — str — column names
                  in the input table.
      returns   : pandas DataFrame, one row per input region, with the same
                  columns as the single-region record plus an 'error' column
                  (None when the window was built successfully).
      assumes   : start < end for every row.
    ───────────────────────────────────────────────────────────────────────────

    WHY VECTORISED:
        The earlier implementation called the single-region helper inside a
        Python loop, which is O(n) interpreter overhead for what is really a
        handful of column-wise arithmetic operations. For ~9,000 regions the
        difference is seconds versus milliseconds. The only genuinely per-row
        step is constructing the genome.Interval objects, which must be a loop
        because they are Python objects.

    ERROR HANDLING DIFFERS FROM THE SINGLE-REGION FUNCTION:
        A region that is too wide to predict raises in build_prediction_window()
        but is FLAGGED here, in an 'error' column, so that one bad row in a
        9,000-row table does not abort the whole batch.
    """

    if not isinstance(regions, pd.DataFrame):
        regions_tbl = pd.DataFrame(list(regions))
        # Accept a list of dicts (the format the older batch code used) by
        # converting it to a DataFrame once, up front.
    else:
        regions_tbl = regions.copy()
        # Copy so we never mutate the caller's DataFrame in place.

    for required_col in (chrom_col, start_col, end_col):
        # Fail fast with a clear message if the expected columns are missing,
        # rather than raising an opaque KeyError deep in the arithmetic below.
        if required_col not in regions_tbl.columns:
            raise KeyError(
                f"Required column '{required_col}' not found in regions table. "
                f'Available columns: {list(regions_tbl.columns)}'
            )

    n_regions = len(regions_tbl)
    # Row count, used for building same-length output arrays.

    if n_regions == 0:
        # Empty input is not an error, but the arithmetic below would produce
        # confusing empty-array warnings, so return an empty, correctly-shaped
        # frame immediately.
        return pd.DataFrame(
            columns=[
                'region_id', 'chromosome', 'orig_start', 'orig_end',
                'orig_width', 'pred_start', 'pred_end', 'pred_width',
                'pad_left', 'pad_right', 'interval', 'error',
            ]
        )

    chrom_vec = regions_tbl[chrom_col].astype(str).to_numpy()
    # Chromosome names as a numpy object array of Python strings.

    start_vec = regions_tbl[start_col].to_numpy(dtype=np.int64)
    end_vec = regions_tbl[end_col].to_numpy(dtype=np.int64)
    # Coordinates as int64. Using a fixed width avoids surprises if the input
    # column happened to be float (which pandas does when a CSV has blanks).

    if np.any(start_vec >= end_vec):
        # Same validity rule as the single-region path, applied to the whole
        # column at once. Report the first few offenders so the user can find
        # them in their input file.
        bad_idx = np.flatnonzero(start_vec >= end_vec)[:5]
        raise ValueError(
            f'{len(np.flatnonzero(start_vec >= end_vec))} region(s) have '
            f'start >= end. First offending row indices: {bad_idx.tolist()}'
        )

    if id_col in regions_tbl.columns:
        region_id_vec = regions_tbl[id_col].astype(str).to_numpy()
        # Use the caller's identifiers when supplied.
    else:
        region_id_vec = np.array(
            [f'{c}_{s}_{e}' for c, s, e in zip(chrom_vec, start_vec, end_vec)],
            dtype=object,
        )
        # Otherwise generate the same deterministic ids as the single-region
        # function, so both paths agree.

    orig_width_vec = end_vec - start_vec
    # Width of each user region, before padding or snapping.

    padded_start_vec = start_vec - np.int64(pad_bp)
    padded_end_vec = end_vec + np.int64(pad_bp)
    # Apply the caller's explicit padding to every row at once.

    padded_width_vec = padded_end_vec - padded_start_vec
    # Width each chosen window must contain.

    if supported_lengths is None:
        supported_lengths = get_supported_lengths()
        # Resolve the policy once for the whole batch rather than per row.

    lengths_arr = np.asarray(sorted(supported_lengths), dtype=np.int64)
    # Ascending array of candidate lengths, ready for searchsorted().

    insert_idx_vec = np.searchsorted(lengths_arr, padded_width_vec, side='left')
    # THE VECTORISED CORE. For each padded width, searchsorted with side='left'
    # returns the index of the first element of lengths_arr that is >= that
    # width — which is precisely the "smallest length that fits" rule
    # implemented by the loop in find_optimal_supported_length(). One call
    # replaces the entire per-region loop.

    too_wide_mask = insert_idx_vec >= len(lengths_arr)
    # An index equal to the array length means searchsorted ran off the end,
    # i.e. no supported length is large enough for that region.

    safe_idx_vec = np.where(too_wide_mask, 0, insert_idx_vec)
    # Temporarily substitute index 0 for the oversized rows so the arithmetic
    # below cannot raise IndexError. Those rows are overwritten with NaN and
    # flagged in the 'error' column afterwards, so the substituted value is
    # never actually used.

    chosen_length_vec = lengths_arr[safe_idx_vec]
    # The supported window length selected for each region.

    centre_vec = (padded_start_vec + padded_end_vec) // 2
    # Integer midpoint of every padded region. Floor division matches the
    # single-region function exactly, so both paths agree bit-for-bit.

    pred_start_vec = centre_vec - chosen_length_vec // 2
    # Centre each window on its region.

    pred_end_vec = pred_start_vec + chosen_length_vec
    # End derived from start + exact supported length.

    if clamp_to_zero:
        # Shift (never truncate) any window that would start before position 0,
        # preserving its width so it remains a supported length.
        shift_vec = np.where(pred_start_vec < 0, -pred_start_vec, 0)
        # Amount to move each window right; zero for windows already in range.
        pred_start_vec = pred_start_vec + shift_vec
        pred_end_vec = pred_end_vec + shift_vec

    pad_left_vec = start_vec - pred_start_vec
    pad_right_vec = pred_end_vec - end_vec
    # Context flanking the ORIGINAL region on each side, which is what the
    # downstream subsetting step needs.

    error_vec = np.where(
        too_wide_mask,
        'region exceeds maximum supported sequence length',
        None,
    )
    # Human-readable reason, or None when the window was built successfully.

    windows_tbl = pd.DataFrame({
        'region_id': region_id_vec,        # identifier for joins.
        'chromosome': chrom_vec,           # chromosome name.
        'orig_start': start_vec,           # user's region start.
        'orig_end': end_vec,               # user's region end.
        'orig_width': orig_width_vec,      # user's region width.
        'pred_start': pred_start_vec,      # prediction window start.
        'pred_end': pred_end_vec,          # prediction window end.
        'pred_width': chosen_length_vec,   # chosen supported length.
        'pad_left': pad_left_vec,          # context left of orig_start.
        'pad_right': pad_right_vec,        # context right of orig_end.
        'error': error_vec,                # None on success.
    })
    # Assemble all the computed columns in one construction call.

    numeric_cols = [
        'pred_start', 'pred_end', 'pred_width', 'pad_left', 'pad_right',
    ]
    # Columns that are meaningless for a region we could not build a window for.

    windows_tbl.loc[too_wide_mask, numeric_cols] = np.nan
    # Blank out the placeholder arithmetic for oversized regions so nobody
    # mistakes the index-0 substitution above for a real result.

    intervals: List[Optional[genome.Interval]] = []
    # Container for the genome.Interval objects. This is the one unavoidable
    # Python-level loop: Interval is an object, not a numeric type, so it cannot
    # be built with array arithmetic.

    for is_too_wide, chrom, win_start, win_end in zip(
        too_wide_mask, chrom_vec, pred_start_vec, pred_end_vec
    ):
        if is_too_wide:
            intervals.append(None)
            # No valid window for this region, so no Interval to construct.
            continue
        intervals.append(
            genome.Interval(
                chromosome=str(chrom),
                start=int(win_start),
                end=int(win_end),
            )
        )
        # int()/str() coercion for the same reason as the single-region path:
        # numpy scalars are rejected by some alphagenome versions.

    windows_tbl['interval'] = intervals
    # Attach the Interval objects as an object-dtype column.

    windows_tbl = windows_tbl[[
        'region_id', 'chromosome', 'orig_start', 'orig_end', 'orig_width',
        'pred_start', 'pred_end', 'pred_width', 'pad_left', 'pad_right',
        'interval', 'error',
    ]]
    # Fix the column order so it matches the single-region record's key order,
    # with 'error' last. Stable column order makes diffing two runs easier.

    return windows_tbl
    # One row per input region, in the input order.


# ── FUNCTION 5: summarise_windows (convenience reporting) ─────────────────────

def summarise_windows(windows_tbl: pd.DataFrame) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : summarise_windows
      purpose   : Report how many regions were assigned to each window length,
                  and how much padding that implied. Intended as a sanity check
                  to run immediately after build_prediction_windows().
      param 1   : windows_tbl — DataFrame — output of build_prediction_windows().
      returns   : DataFrame, one row per distinct pred_width.
      assumes   : windows_tbl has the columns produced by
                  build_prediction_windows().
    ───────────────────────────────────────────────────────────────────────────

    WHY THIS IS WORTH RUNNING:
        It makes window inflation visible before any predictions are spent. A
        table showing that 500 bp peaks became 16,384 bp windows tells the user
        immediately that ~97% of every prediction is flanking context, which is
        exactly the fact that must be kept in mind when interpreting summaries
        computed over the full window rather than the original region.
    """

    ok_tbl = windows_tbl[windows_tbl['error'].isna()]
    # Consider only regions for which a window was successfully built; the
    # failed rows have NaN in every numeric column and would poison the means.

    if len(ok_tbl) == 0:
        # Nothing to summarise; return an empty frame with the right columns so
        # downstream printing code does not need a special case.
        return pd.DataFrame(
            columns=[
                'pred_width', 'n_regions', 'mean_orig_width',
                'mean_pad_left', 'mean_pad_right', 'mean_inflation_fold',
            ]
        )

    grouped = ok_tbl.groupby('pred_width')
    # One group per distinct chosen window length.

    summary_tbl = pd.DataFrame({
        'n_regions': grouped.size(),
        # How many user regions landed in this window size.
        'mean_orig_width': grouped['orig_width'].mean().round(1),
        # Typical size of the user regions in this group.
        'mean_pad_left': grouped['pad_left'].mean().round(1),
        # Typical context added on the left.
        'mean_pad_right': grouped['pad_right'].mean().round(1),
        # Typical context added on the right.
    }).reset_index()
    # reset_index() turns the pred_width group key back into a normal column.

    summary_tbl['mean_inflation_fold'] = (
        summary_tbl['pred_width'] / summary_tbl['mean_orig_width']
    ).round(1)
    # How many times larger the prediction window is than the region the user
    # asked about. This is the number that makes context inflation obvious.

    return summary_tbl
    # One row per window length, ready to print.


# ── RE-ENTRY STATE SUMMARY ────────────────────────────────────────────────────
# If you are returning to this module after an interruption, read this block.
#
# What this module produces:
#   - get_supported_lengths()          -> list[int], library list minus 2048.
#   - find_optimal_supported_length()  -> int | None, smallest length that fits.
#   - build_prediction_window()        -> dict, one region's window record.
#   - build_prediction_windows()       -> DataFrame, many regions, vectorised.
#   - summarise_windows()              -> DataFrame, window-length breakdown.
#
# What the next step expects:
#   - ag_predict.py consumes the 'interval' column of build_prediction_windows()
#     and sends it to dna_client.predict_interval / predict_intervals.
#   - ag_subset.py consumes 'orig_start', 'orig_end', 'pad_left' and 'pad_right'
#     to slice predictions back down to the user's original regions.
#
# Key invariant to preserve:
#   pred_end - pred_start is ALWAYS exactly one of the supported lengths.
#   Any future edit that changes window arithmetic must keep this true, or
#   AlphaGenome will reject the interval.
# ──────────────────────────────────────────────────────────────────────────────
