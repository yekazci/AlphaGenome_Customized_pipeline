"""
================================================================================
MODULE : ag_subset.py
PURPOSE: Restrict a tidy AlphaGenome prediction table to the genomic intervals
         the user actually cares about, discarding the flanking context that
         was only added to satisfy the model's fixed input lengths.

WHY THIS MODULE EXISTS:
    AlphaGenome must be given one of a few fixed sequence lengths, so a 500 bp
    peak is predicted inside a 16,384 bp window and a 20 kb region inside a
    131,072 bp window. Most of every prediction is therefore context that no
    per-region summary should include. This module performs that trim.

THE OPERATION, STATED ONCE:
    For each target interval, keep the rows of the prediction that
      (a) belong to the AlphaGenome region that interval was predicted within, and
      (b) have a bin position inside the target interval.

    In code, exactly what the earlier pipeline did:
        long_tbl[(long_tbl.region_id == rid) &
                 (long_tbl.pos >= start) &
                 (long_tbl.pos <  end)]

    The only change here is that all targets are masked in ONE vectorised pass
    instead of a Python loop over regions. The rows returned are the same rows.

WHY THE JOIN IS ON region_id AND NOT ON COORDINATES:
    Every AlphaGenome window is centred on its own region, so a target interval
    is always covered by the prediction of the region it came from. Matching on
    region_id makes that explicit and removes any possibility of picking up a
    neighbouring region's prediction. Matching on chromosome and position alone
    can match several overlapping windows, which is what forced an arbitrary
    tie-break in an earlier version of this workflow.

TWO SUPPORTED CASES, ONE FUNCTION:
    (A) target == the AlphaGenome region itself
        e.g. a 500 bp peak predicted in a 16,384 bp window.
        regions_tbl: region_id, orig_start, orig_end.

    (B) target is a DIFFERENT, nested interval
        e.g. a 3 kb TSS window inside a 20 kb region predicted at 131,072 bp.
        regions_tbl: region_id (the AlphaGenome region the target sits in),
        the target start/end, and a label column naming the target.

INPUTS :
    - tidy long prediction table (from ag_predict), or parquet chunk files
    - a regions table naming the target intervals

OUTPUTS:
    - the same tidy table, restricted to the target intervals

TOOLS  : numpy, pandas

USAGE  :
    import sys
    sys.path.append('python_scripts')
    import ag_subset as ags

    sub = ags.subset_long_by_regions(long_tbl, windows_tbl)
    sub = ags.subset_from_chunks('predictions/*_chunk*.parquet', windows_tbl)

NOTES  :
    - Membership rule is `pos >= start` and `pos < end`, on the BIN START,
      identical to the earlier pipeline. For 1 bp modalities pos is a base. For
      binned modalities (CHIP_HISTONE and CHIP_TF are returned at 128 bp) a bin
      is kept only when its start lies inside the target.
    - Row order of the input is preserved.
================================================================================
"""

# ── IMPORTS ───────────────────────────────────────────────────────────────────

from __future__ import annotations
# Lazily-evaluated type hints; no runtime effect.

from pathlib import Path
# Path: used when reporting which chunk file is being read.

from typing import List, Optional, Sequence, Union
# Typing helpers documenting the signatures below. No runtime effect.

import glob
# glob: expands the chunk-file pattern in subset_from_chunks().

import gc
# gc: explicit collection between chunks, to keep peak memory flat when
# processing many large parquet files in sequence.

import numpy as np
# numpy: row-order bookkeeping and boolean masking.

import pandas as pd
# pandas: the tidy table format and the parquet reader.


# ── FUNCTION 1: subset_long_by_regions ────────────────────────────────────────

def subset_long_by_regions(
    long_tbl: pd.DataFrame,
    regions_tbl: pd.DataFrame,
    region_id_col: str = 'region_id',
    start_col: str = 'orig_start',
    end_col: str = 'orig_end',
    label_col: Optional[str] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : subset_long_by_regions
      purpose   : Keep only the prediction rows lying inside each target
                  interval, joining predictions to targets on region_id.
      param 1   : long_tbl — DataFrame — tidy predictions; must have
                  'region_id' and 'pos' columns.
      param 2   : regions_tbl — DataFrame — target intervals.
      param 3   : region_id_col — str — column in regions_tbl holding the
                  AlphaGenome region_id each target belongs to.
      param 4   : start_col — str — column holding the target start (inclusive).
      param 5   : end_col — str — column holding the target end (exclusive).
      param 6   : label_col — str or None — column naming the target. Required
                  only in case (B), where several targets may share one
                  AlphaGenome region; its values are written to a 'target_id'
                  column in the result.
      param 7   : verbose — bool — print a before/after summary.
      returns   : DataFrame — the retained rows, in the input's row order.
      assumes   : long_tbl has 'region_id' and 'pos'; regions_tbl has the three
                  named columns.
    ───────────────────────────────────────────────────────────────────────────

    ONE-TO-ONE VERSUS ONE-TO-MANY:
        In case (A) each region_id appears once in regions_tbl, and every
        prediction row is either kept or dropped.
        In case (B) several targets can sit inside one AlphaGenome region. A
        prediction row overlapping two targets is then emitted TWICE, once per
        target, distinguished by 'target_id'. That duplication is intentional:
        each target is summarised independently downstream.

    ROW ORDER IS PRESERVED:
        The result is returned in the same relative order as long_tbl. This
        matters because downstream aggregations may use order-sensitive
        reducers such as 'first'.
    """

    for col in ('region_id', 'pos'):
        # These two columns define the operation; without them nothing works.
        if col not in long_tbl.columns:
            raise KeyError(
                f"long_tbl has no '{col}' column. "
                f'Available: {list(long_tbl.columns)}'
            )

    for col in (region_id_col, start_col, end_col):
        # The target definition must be complete.
        if col not in regions_tbl.columns:
            raise KeyError(
                f"regions_tbl has no '{col}' column. "
                f'Available: {list(regions_tbl.columns)}'
            )

    if len(long_tbl) == 0:
        return long_tbl.copy()
        # Nothing to subset; return an empty frame of the same shape.

    targets_tbl = regions_tbl[
        [region_id_col, start_col, end_col] + ([label_col] if label_col else [])
    ].copy()
    # Take only the columns we need, so nothing else from regions_tbl leaks
    # into the result and collides with a prediction column.

    targets_tbl = targets_tbl.dropna(subset=[region_id_col, start_col, end_col])
    # Drop targets with no usable definition, e.g. rows flagged with an error
    # by ag_intervals.build_prediction_windows().

    targets_tbl[region_id_col] = targets_tbl[region_id_col].astype(str)
    # region_id is matched as a string on both sides, so coerce once here.

    targets_tbl = targets_tbl.rename(columns={
        region_id_col: '_target_region_id',
        start_col: '_target_start',
        end_col: '_target_end',
    })
    # Rename to private names before merging. This guarantees no collision with
    # existing prediction columns, which in older parquet files include 'start'
    # and 'end' holding the PREDICTION window bounds — a genuine hazard here.

    if label_col:
        targets_tbl = targets_tbl.rename(columns={label_col: 'target_id'})
        # The user-facing name of each target, carried into the output.

    n_targets = len(targets_tbl)
    n_unique_regions = targets_tbl['_target_region_id'].nunique()
    # If these differ, case (B) applies and rows may be duplicated per target.

    work_tbl = long_tbl.copy()
    # Copy so the temporary ordering column below never touches the caller's
    # DataFrame.

    work_tbl['_row_order'] = np.arange(len(work_tbl), dtype=np.int64)
    # Explicit record of input order. pandas' merge does not guarantee order
    # preservation, so we restore it by sorting on this at the end.

    work_tbl['region_id'] = work_tbl['region_id'].astype(str)
    # Match the coercion applied to the target side.

    merged_tbl = work_tbl.merge(
        targets_tbl,
        left_on='region_id',
        right_on='_target_region_id',
        how='inner',
    )
    # Inner join: prediction rows whose region has no target are dropped here,
    # before any position masking. In case (B) this is also where a row
    # overlapping several targets is duplicated, once per target.

    if len(merged_tbl) == 0:
        if verbose:
            print(
                '[subset_long_by_regions] no region_id matched between '
                'long_tbl and regions_tbl — check that the identifiers agree.'
            )
        return merged_tbl.drop(
            columns=[c for c in merged_tbl.columns if c.startswith('_')]
        )
        # Return an empty frame with the private columns removed.

    keep_mask = (
        (merged_tbl['pos'] >= merged_tbl['_target_start'])
        & (merged_tbl['pos'] < merged_tbl['_target_end'])
    )
    # THE MEMBERSHIP RULE, applied to every row at once.
    # Identical to the earlier pipeline's per-region filter:
    #   (pos >= orig_start) & (pos < orig_end)
    # `pos` is the BIN START, so on a binned modality a bin is kept only when
    # its start falls inside the target — a bin straddling the left edge is
    # dropped, exactly as before.

    result_tbl = merged_tbl.loc[keep_mask].copy()
    # Retain the matching rows.

    result_tbl = result_tbl.sort_values('_row_order').reset_index(drop=True)
    # Restore the input's row order, discarded by the merge.

    result_tbl = result_tbl.drop(
        columns=[c for c in result_tbl.columns if c.startswith('_')]
    )
    # Remove the private bookkeeping columns. 'target_id', if requested, does
    # not start with an underscore and therefore survives.

    if verbose:
        n_regions_out = result_tbl['region_id'].nunique()
        pct = 100.0 * len(result_tbl) / len(long_tbl)
        case = 'B (nested targets)' if n_targets != n_unique_regions else 'A (region == target)'
        print(
            f'[subset_long_by_regions] case {case} | '
            f'{len(long_tbl):,} -> {len(result_tbl):,} rows ({pct:.1f}% kept) | '
            f'{n_regions_out} region(s) retained of {n_targets} target(s)'
        )
        # Reporting the percentage kept makes the scale of the trim obvious:
        # a 500 bp peak inside a 16,384 bp window keeps roughly 3% of rows.

    return result_tbl


# ── FUNCTION 2: subset_from_chunks ────────────────────────────────────────────

def subset_from_chunks(
    chunk_pattern: Union[str, Sequence[str]],
    regions_tbl: pd.DataFrame,
    region_id_col: str = 'region_id',
    start_col: str = 'orig_start',
    end_col: str = 'orig_end',
    label_col: Optional[str] = None,
    columns: Optional[Sequence[str]] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : subset_from_chunks
      purpose   : Apply subset_long_by_regions() across a set of parquet chunk
                  files, one at a time, so peak memory stays flat.
      param 1   : chunk_pattern — str glob (e.g. 'predictions/*_chunk*.parquet')
                  or an explicit sequence of file paths.
      param 2   : regions_tbl — DataFrame — target intervals.
      param 3-6 : region_id_col / start_col / end_col / label_col — as in
                  subset_long_by_regions().
      param 7   : columns — sequence of str or None — read only these columns
                  from each parquet file.
      param 8   : verbose — bool — print per-chunk progress.
      returns   : concatenated DataFrame of retained rows across all chunks.
      assumes   : every chunk file shares the same schema.
    ───────────────────────────────────────────────────────────────────────────

    WHY CHUNKS ARE SKIPPED CHEAPLY:
        Each file's 'region_id' column is read FIRST, on its own. Parquet is
        columnar, so this reads a small fraction of the file. If no requested
        region appears, the chunk is skipped without ever loading its values.
        This is the same saving the earlier chunk-mapping step aimed at, but it
        needs no precomputed map and cannot fall out of sync with the data.

    ON columns:
        Restricting the projection is the most effective way to control memory.
        If you pass `columns`, remember to include 'region_id' and 'pos' — they
        are required by the subsetting itself and are added automatically if
        omitted.
    """

    if isinstance(chunk_pattern, str):
        chunk_files = sorted(glob.glob(chunk_pattern))
        # Sorted so chunk order is deterministic across runs.
    else:
        chunk_files = list(chunk_pattern)
        # An explicit list was supplied; use it as given.

    if len(chunk_files) == 0:
        raise FileNotFoundError(f'No chunk files matched: {chunk_pattern}')

    wanted_regions = set(
        regions_tbl[region_id_col].dropna().astype(str)
    )
    # The region_ids we need. Used to decide whether a chunk is worth reading.

    if columns is not None:
        columns = list(columns)
        for required in ('region_id', 'pos'):
            if required not in columns:
                columns.append(required)
                # Silently add the columns the operation cannot work without,
                # rather than failing after the file has been read.

    frames: List[pd.DataFrame] = []
    # Retained rows from each chunk.

    n_read = 0
    n_skipped = 0
    # Counters for the summary line.

    for chunk_idx, chunk_file in enumerate(chunk_files):

        id_only_tbl = pd.read_parquet(chunk_file, columns=['region_id'])
        # Cheap probe: read just the identifier column. On a columnar format
        # this touches a small fraction of the file.

        chunk_regions = set(id_only_tbl['region_id'].astype(str).unique())
        # Which regions this chunk actually contains.

        del id_only_tbl
        # Release the probe immediately; only the set of ids is needed.

        if chunk_regions.isdisjoint(wanted_regions):
            n_skipped += 1
            # No requested region here, so the values are irrelevant.
            continue

        chunk_tbl = pd.read_parquet(chunk_file, columns=columns)
        # Full read (or the requested projection) only for relevant chunks.

        subset_tbl = subset_long_by_regions(
            long_tbl=chunk_tbl,
            regions_tbl=regions_tbl,
            region_id_col=region_id_col,
            start_col=start_col,
            end_col=end_col,
            label_col=label_col,
            verbose=False,
            # Silent per chunk; this function prints its own progress instead.
        )

        n_read += 1

        if verbose:
            print(
                f'  [chunk {chunk_idx + 1}/{len(chunk_files)}] '
                f'{Path(chunk_file).name}: '
                f'{len(chunk_tbl):,} -> {len(subset_tbl):,} rows'
            )

        if len(subset_tbl) > 0:
            frames.append(subset_tbl)

        del chunk_tbl
        gc.collect()
        # Free the chunk before reading the next one. Without this, peak memory
        # grows with the largest few chunks held simultaneously.

    if len(frames) == 0:
        if verbose:
            print('[subset_from_chunks] no rows retained from any chunk.')
        return pd.DataFrame()

    result_tbl = pd.concat(frames, ignore_index=True)
    # Single concatenation at the end.

    if verbose:
        mem_mb = result_tbl.memory_usage(deep=True).sum() / 1024 ** 2
        print(
            f'[subset_from_chunks] {len(result_tbl):,} rows retained | '
            f'{n_read} chunk(s) read, {n_skipped} skipped | '
            f'{mem_mb:,.1f} MB in memory'
        )

    return result_tbl


# ── RE-ENTRY STATE SUMMARY ────────────────────────────────────────────────────
# If you are returning to this module after an interruption, read this block.
#
# What this module produces:
#   - subset_long_by_regions() -> prediction rows inside each target interval.
#   - subset_from_chunks()     -> the same, streamed over parquet chunk files.
#
# The rule both apply, unchanged from the earlier pipeline:
#   keep rows where region_id matches AND (pos >= start) AND (pos < end)
#
# What the next step expects:
#   - ag_summarize.py groups the retained rows by region (or target_id) and
#     track, and computes per-modality summary statistics.
#
# Key facts to remember:
#   1. The join is on region_id, never on coordinates alone. Each AlphaGenome
#      window is centred on its own region, so the correct prediction for a
#      target is always the one it was predicted within. Matching by position
#      alone can hit several overlapping windows.
#   2. `pos` is a BIN START. On CHIP_HISTONE / CHIP_TF (128 bp bins) a 500 bp
#      target retains only about 3 bins, and a bin straddling the target's left
#      edge is NOT kept — matching the earlier behaviour exactly.
#   3. Case (B), where several targets share one AlphaGenome region, duplicates
#      the overlapping rows once per target and labels them with 'target_id'.
# ──────────────────────────────────────────────────────────────────────────────
