"""
================================================================================
MODULE : ag_summarize.py
PURPOSE: Reduce a tidy AlphaGenome prediction table to ONE ROW PER
         region x track, carrying every reasonable summary statistic, so that
         the choice of statistic becomes an analysis-time decision rather than
         something baked into the pipeline.

WHY THIS MODULE EXISTS:
    A per-region signal summary requires collapsing many positions into one
    number, and there is no single correct way to do that. A sharp promoter
    mark is well described by its peak height; a broad gene-body mark is not.
    Earlier versions of this workflow had to choose up front — first `max` for
    everything, later a hardcoded per-modality rule — and any change of mind
    meant recomputing from the full prediction table.

    Computing every statistic costs one groupby and a few extra columns. The
    resulting table is small (one row per region x track) and supports every
    downstream choice, including ones not anticipated when it was written.

THE STATISTICS, AND WHEN EACH IS APPROPRIATE:
    max        peak height. Right for punctate signals: accessibility, TF
               binding, CAGE, and sharp marks such as H3K4me3.
    p90        90th percentile. A robust stand-in for peak height on broader
               marks (H3K27ac, H3K4me1), less sensitive to a single spike.
    mean       average level. Right for diffuse signals spread over the whole
               region: H3K36me3, RNA-seq.
    median     robust centre; useful when a few bins dominate the mean.
    min        floor; mostly diagnostic (a non-zero minimum indicates broad
               background rather than a discrete peak).
    sum        raw total of bin values. NOT comparable across modalities of
               different resolution — see `auc`.
    auc        sum(value x bin_width): the area under the signal in
               value x bp units. This IS comparable across resolutions and is
               the natural "total signal" measure.
    n_bins     how many bins the statistic was computed over. Read this first:
               it determines how much any of the above can be trusted.
    pos_at_max genomic position of the maximum bin — the summit.

    None of these existed in the earlier pipeline except `max`, which is
    reproduced exactly. Nothing is being changed; more is being offered.

A WARNING ABOUT COARSE MODALITIES:
    CHIP_HISTONE and CHIP_TF are returned at 128 bp resolution. A 500 bp region
    therefore contains only about 3 bins, and max, mean, median and p90 over 3
    values carry nearly the same information. Check `n_bins` before drawing any
    conclusion from the choice of statistic on short regions. For the 3 kb
    windows used elsewhere in this project (~23 bins) the distinction is real.

INPUTS :
    - tidy long prediction table, normally the output of ag_subset

OUTPUTS:
    - long summary table: one row per region x track, all statistics
    - wide feature matrix: regions x tracks, one chosen statistic

TOOLS  : numpy, pandas

USAGE  :
    import sys
    sys.path.append('python_scripts')
    import ag_summarize as agsum

    summary  = agsum.summarize_signals(sub_tbl)
    wide     = agsum.pivot_summary(summary, stat='max')
    selected = agsum.apply_modality_rules(summary)
================================================================================
"""

# ── IMPORTS ───────────────────────────────────────────────────────────────────

from __future__ import annotations
# Lazily-evaluated type hints; no runtime effect.

from typing import Any, Dict, List, Optional, Sequence
# Typing helpers documenting the signatures below. No runtime effect.

import numpy as np
# numpy: percentile and the weighted sum used for the area statistic.

import pandas as pd
# pandas: the tidy input and the grouped output.


# ── MODULE-LEVEL CONSTANTS ────────────────────────────────────────────────────

DEFAULT_GROUP_COLS: Sequence[str] = (
    'region_id',
    'output_type',
    'name',
    'strand',
)
# The grouping keys used unless the caller says otherwise. Together these
# identify ONE track within one region.
#
# WHY 'strand' IS A KEY, AND WHY THIS MATTERS:
#   AlphaGenome returns stranded modalities as separate tracks that SHARE a
#   `name`. A single RNA-seq assay in one biosample appears three times:
#     'CL:0002618 polyA plus RNA-seq'  strand '+'
#     'CL:0002618 polyA plus RNA-seq'  strand '-'
#     'CL:0002618 polyA plus RNA-seq'  strand '.'   (unstranded aggregate)
#   CAGE behaves the same way, with a plus/minus pair per assay.
#
#   Grouping without 'strand' therefore POOLS these tracks and reduces across
#   them — so a reported maximum is the maximum over both strands and the
#   unstranded aggregate of the same assay, which counts the same underlying
#   signal repeatedly. Unstranded modalities (DNASE, ATAC, CHIP_*) all carry
#   strand '.' and are unaffected.
#
#   Earlier versions of this workflow grouped on
#   ('region_id', 'output_type', 'biosample_name', 'name') — or, in the 3 kb
#   script, on 'name' alone — and so pooled strands silently. The uniqueness
#   assertion inside summarize_signals() now makes any such pooling impossible
#   to miss. Pass pool_tracks=True to reproduce the older behaviour
#   deliberately, for comparison against previous results.
#
# WHY 'biosample_name' IS NO LONGER A KEY:
#   It is redundant. The ontology CURIE is already embedded in `name`
#   (e.g. 'CL:0002618 total RNA-seq'), so `name` is at least as specific.
#   biosample_name is carried through as metadata instead.

LEGACY_GROUP_COLS: Sequence[str] = (
    'region_id',
    'output_type',
    'biosample_name',
    'name',
)
# The grouping keys used by the earlier pipeline. Retained so previous results
# can be reproduced exactly for verification. These POOL stranded tracks; see
# DEFAULT_GROUP_COLS above.

CARRY_COLS: Sequence[str] = (
    'biosample_name',
    'histone_mark',
    'transcription_factor',
    'track_index',
    'bin_width',
    'chrom',
    'ontology_curie',
)
# Columns constant within a group, carried into the summary with 'first'.
#
# bin_width is included deliberately: it records the resolution the statistics
# were computed at, without which n_bins cannot be interpreted.
#
# histone_mark and transcription_factor are carried, never used as keys: they
# are NaN for every track of the other modalities, so grouping on them would
# silently drop those tracks entirely.

DEFAULT_MODALITY_RULES: Dict[str, str] = {
    'DNASE': 'max',
    'ATAC': 'max',
    'CHIP_TF': 'max',
    'CAGE': 'max',
    'RNA_SEQ': 'mean',
    'PROCAP': 'max',
}
# Which precomputed statistic to select for each modality.
# Reproduces the per-modality rules used in the earlier 3 kb summarisation
# script, extended only with PROCAP (absent there, punctate like CAGE).

DEFAULT_HISTONE_RULES: Dict[str, str] = {
    'H3K4ME3': 'max',      # sharp active-promoter mark: peak height is meaningful.
    'H3K27AC': 'p90',      # broader active-enhancer mark: robust peak proxy.
    'H3K4ME1': 'p90',      # broader enhancer mark: same reasoning.
    'H3K36ME3': 'mean',    # broad gene-body mark: average level is the signal.
}
# Per-histone-mark overrides, applied within CHIP_HISTONE.
#
# KEYS ARE UPPERCASE BY CONVENTION:
#   The metadata spells marks as 'H3K27ac' while some earlier code wrote
#   'H3K27AC'. Rather than listing both spellings at every comparison — which
#   is how that inconsistency propagated before — the lookup upper-cases the
#   mark once and matches against uppercase keys.

DEFAULT_FALLBACK_STAT = 'mean'
# Statistic used for any modality or mark not covered above. 'mean' is the
# conservative choice: it is defined for every signal shape and does not
# assume the region contains a discrete peak.

STAT_COLUMNS: Sequence[str] = (
    'max', 'min', 'mean', 'median', 'p90', 'sum', 'auc',
)
# The statistic columns produced by summarize_signals(), in output order.


# ── FUNCTION 1: summarize_signals ─────────────────────────────────────────────

def summarize_signals(
    long_tbl: pd.DataFrame,
    group_cols: Optional[Sequence[str]] = None,
    carry_cols: Optional[Sequence[str]] = None,
    value_col: str = 'value',
    pool_tracks: bool = False,
    check_uniqueness: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : summarize_signals
      purpose   : Collapse a tidy prediction table to one row per
                  region x track, computing every summary statistic at once.
      param 1   : long_tbl — DataFrame — tidy predictions, normally from
                  ag_subset.subset_long_by_regions().
      param 2   : group_cols — sequence of str or None — grouping keys.
                  Defaults to DEFAULT_GROUP_COLS, with 'target_id' prepended
                  automatically when that column is present.
      param 3   : carry_cols — sequence of str or None — constant metadata to
                  carry through with 'first'. Defaults to CARRY_COLS.
      param 4   : value_col — str — column holding the signal values.
      param 5   : pool_tracks — bool — if True, use LEGACY_GROUP_COLS, which
                  pool stranded tracks sharing a name. Reproduces the earlier
                  pipeline's behaviour for verification. Default False.
      param 6   : check_uniqueness — bool — assert that each group contains at
                  most one value per position. Default True.
      param 7   : verbose — bool — print a summary of what was produced.
      returns   : DataFrame with the grouping keys, the carried metadata,
                  n_bins, pos_at_max and the columns in STAT_COLUMNS.
      assumes   : long_tbl contains the grouping columns and value_col.
      raises    : ValueError if check_uniqueness is True and any group holds
                  more than one value per position.
    ───────────────────────────────────────────────────────────────────────────

    THE UNIQUENESS CHECK, AND WHY IT EXISTS:
        A correctly-keyed group contains exactly one value per genomic position,
        so n_bins must equal the number of DISTINCT positions in the group. If
        it is a multiple of that, several tracks have been pooled and every
        statistic is being computed across them — a maximum over two strands
        plus their unstranded aggregate, for instance. That is silent: the
        output looks entirely normal.

        Neither earlier version of this workflow performed this check, and both
        pooled stranded RNA_SEQ and CAGE tracks as a result. The check is cheap
        and catches the whole class of mis-keying, so it is on by default.

    REPRODUCING THE EARLIER PIPELINE:
        With pool_tracks=True the 'max' column reproduces the earlier
        max-per-region-per-track output exactly, including its strand pooling.
        With the default keys, stranded modalities will differ — correctly.

    WHY auc IS NOT THE SAME AS sum:
        `sum` adds bin values. On a 128 bp track a region has ~3 bins; on a
        1 bp track the same region has 500. Their sums are therefore on
        completely different scales and must not be compared. `auc` multiplies
        each value by its bin width before summing, giving an area in
        value x bp that is directly comparable across resolutions.
    """

    if group_cols is None:
        base_cols = LEGACY_GROUP_COLS if pool_tracks else DEFAULT_GROUP_COLS
        # pool_tracks selects the earlier pipeline's keys, which pool stranded
        # tracks sharing a name. Used only to reproduce previous results.

        group_cols = [c for c in base_cols if c in long_tbl.columns]
        # Keep only keys actually present. 'strand' is absent from some older
        # prediction files; dropping it silently would reintroduce pooling, so
        # the uniqueness check below is what catches that case.

        if 'target_id' in long_tbl.columns:
            group_cols = ['target_id'] + group_cols
            # Case (B) from ag_subset: several targets share one AlphaGenome
            # region. Without target_id as a key their rows would be pooled
            # into a single summary, silently merging distinct targets.
    else:
        group_cols = list(group_cols)

    missing_group = [c for c in group_cols if c not in long_tbl.columns]
    if missing_group:
        raise KeyError(
            f'long_tbl is missing grouping column(s): {missing_group}. '
            f'Available: {list(long_tbl.columns)}'
        )

    if value_col not in long_tbl.columns:
        raise KeyError(f"long_tbl has no '{value_col}' column.")

    if len(long_tbl) == 0:
        if verbose:
            print('[summarize_signals] input is empty; nothing to summarise.')
        return pd.DataFrame(
            columns=list(group_cols) + ['n_bins', 'pos_at_max'] + list(STAT_COLUMNS)
        )

    if check_uniqueness and 'pos' in long_tbl.columns:
        # THE MIS-KEYING CHECK. One correctly-identified track contributes
        # exactly one value per position, so the number of rows in a group must
        # equal the number of distinct positions in it. A ratio of 2 or 3 means
        # that many tracks have been pooled.
        counts_tbl = long_tbl.groupby(list(group_cols), sort=False, observed=True).agg(
            _n_rows=('pos', 'size'),
            _n_pos=('pos', 'nunique'),
        )
        # Computed once, on the same keys used for the aggregation below.

        pooled_mask = counts_tbl['_n_rows'] > counts_tbl['_n_pos']
        # Strictly more rows than distinct positions: duplicates present.

        if pooled_mask.any():
            n_pooled = int(pooled_mask.sum())
            worst = (counts_tbl.loc[pooled_mask, '_n_rows']
                     / counts_tbl.loc[pooled_mask, '_n_pos']).max()
            example = counts_tbl.loc[pooled_mask].head(3)
            # A few concrete offenders make the message actionable.

            message = (
                f'{n_pooled} group(s) contain more than one value per position '
                f'(up to {worst:.0f} tracks pooled per group). The grouping keys '
                f'{group_cols} do not uniquely identify a track, so every '
                f'statistic would be computed ACROSS several tracks.\n'
                f'Example groups:\n{example.to_string()}\n'
                f"Most often this means 'strand' is missing from the keys: "
                f'stranded RNA_SEQ and CAGE tracks share a name and differ only '
                f"by strand ('+', '-', '.'). Add the disambiguating column to "
                f'group_cols, or pass pool_tracks=True to reproduce the earlier '
                f'pooled behaviour deliberately.'
            )

            if pool_tracks:
                print(f'[summarize_signals] NOTE (pool_tracks=True): {message}')
                # Expected in legacy mode; report it but proceed, because
                # pooling is precisely what the caller asked for.
            else:
                raise ValueError(f'[summarize_signals] {message}')
                # Not expected: fail loudly rather than emit plausible-looking
                # numbers computed over the wrong set of tracks.

    if carry_cols is None:
        carry_cols = list(CARRY_COLS)
    carry_cols = [
        c for c in carry_cols
        if c in long_tbl.columns and c not in group_cols
    ]
    # Only carry columns that exist and are not already grouping keys, so a
    # caller-supplied group_cols overlapping CARRY_COLS cannot duplicate a
    # column in the output.

    grouped = long_tbl.groupby(list(group_cols), sort=False, observed=True)
    # sort=False preserves the order groups first appear, which keeps the
    # output aligned with the input ordering rather than re-sorting by key.
    # observed=True avoids materialising unused combinations if any grouping
    # column is categorical.

    agg_spec: Dict[str, Any] = {
        'n_bins': (value_col, 'size'),
        # How many bins contributed. READ THIS FIRST: it is 500 for a 500 bp
        # region on a 1 bp track, but only ~3 on a 128 bp track.

        'max': (value_col, 'max'),
        # Peak height. This column reproduces the earlier pipeline's output.

        'min': (value_col, 'min'),
        # Floor. Mostly diagnostic.

        'mean': (value_col, 'mean'),
        # Average level across the region.

        'median': (value_col, 'median'),
        # Robust centre.

        'p90': (value_col, lambda s: np.percentile(s.to_numpy(), 90)),
        # 90th percentile: a peak-height proxy that ignores a single spike.
        # np.percentile uses linear interpolation, matching the behaviour of
        # the earlier per-modality summarisation script.

        'sum': (value_col, 'sum'),
        # Raw total of bin values. Resolution-dependent; see 'auc'.
    }
    # Named aggregation: each output column is (input column, function).

    summary_tbl = grouped.agg(**agg_spec).reset_index()
    # One row per group, with the statistics above.

    if len(carry_cols) > 0:
        carried_tbl = grouped[carry_cols].first().reset_index()
        # 'first' is safe here because these columns are constant within a
        # group: a single track has one histone_mark, one bin_width, and so on.
        summary_tbl = summary_tbl.merge(carried_tbl, on=list(group_cols), how='left')

    if 'bin_width' in summary_tbl.columns:
        summary_tbl['auc'] = summary_tbl['sum'] * summary_tbl['bin_width']
        # AREA UNDER THE SIGNAL, in value x bp. Because bin_width is constant
        # within a group, multiplying the group's sum by that width is exactly
        # equal to summing value x bin_width row by row, at a fraction of the
        # cost.
    else:
        summary_tbl['auc'] = summary_tbl['sum']
        # No resolution information available; fall back to the raw sum and
        # leave the two columns equal rather than inventing a scale factor.

    if 'pos' in long_tbl.columns:
        max_idx = grouped[value_col].idxmax()
        # Row index of the maximum value within each group.
        summary_tbl['pos_at_max'] = (
            long_tbl.loc[max_idx.to_numpy(), 'pos'].to_numpy()
        )
        # Genomic position of the summit. Useful for checking whether a peak
        # sits centrally in the region or at its edge — an edge-adjacent summit
        # often means the real peak lies outside the region.
    else:
        summary_tbl['pos_at_max'] = np.nan

    leading = list(group_cols) + ['n_bins', 'pos_at_max'] + list(STAT_COLUMNS)
    present_leading = [c for c in leading if c in summary_tbl.columns]
    trailing = [c for c in summary_tbl.columns if c not in present_leading]
    summary_tbl = summary_tbl[present_leading + trailing]
    # Fixed column order: keys, then how-many/where, then the statistics, then
    # carried metadata.

    if verbose:
        n_regions = (
            summary_tbl['region_id'].nunique()
            if 'region_id' in summary_tbl.columns else 0
        )
        bins_by_res = (
            summary_tbl.groupby('bin_width')['n_bins'].agg(['min', 'max'])
            if 'bin_width' in summary_tbl.columns else None
        )
        print(
            f'[summarize_signals] {len(summary_tbl):,} rows '
            f'({n_regions} region(s) x tracks) | '
            f'statistics: {", ".join(STAT_COLUMNS)}'
        )
        if bins_by_res is not None:
            for bw, row in bins_by_res.iterrows():
                warn = '  <- few bins; statistics nearly equivalent' if row['max'] <= 5 else ''
                print(
                    f'    bin_width={bw:>4} bp : n_bins {row["min"]}-{row["max"]}{warn}'
                )
                # Surfacing the bin count per resolution here is the honest way
                # to show when a choice of statistic cannot matter much.

    return summary_tbl


# ── FUNCTION 2: pivot_summary ─────────────────────────────────────────────────

def pivot_summary(
    summary_tbl: pd.DataFrame,
    stat: str = 'max',
    index_col: str = 'region_id',
    columns_col: str = 'name',
    verbose: bool = True,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : pivot_summary
      purpose   : Reshape a summary table into a wide regions x tracks feature
                  matrix holding one chosen statistic.
      param 1   : summary_tbl — DataFrame — output of summarize_signals().
      param 2   : stat — str — which statistic column to place in the cells.
      param 3   : index_col — str — becomes the matrix rows. Use 'target_id'
                  for case (B) results.
      param 4   : columns_col — str — becomes the matrix columns.
      param 5   : verbose — bool — print the resulting shape and completeness.
      returns   : wide DataFrame, index_col as a column plus one column per track.
      assumes   : stat, index_col and columns_col exist in summary_tbl.
    ───────────────────────────────────────────────────────────────────────────

    Equivalent to the earlier pipeline's pivot_table step, with the statistic
    selectable rather than fixed to the maximum.

    A NOTE ON MISSING CELLS:
        A NaN means that track produced no rows for that region, not that the
        signal was zero. This happens when a modality returns no tracks for the
        requested ontology terms. The reported completeness percentage makes
        the extent of this visible; do not fill NaN with 0 without deciding
        that absence really does mean zero signal.
    """

    for col in (stat, index_col, columns_col):
        if col not in summary_tbl.columns:
            raise KeyError(
                f"summary_tbl has no '{col}' column. "
                f'Available: {list(summary_tbl.columns)}'
            )

    wide_tbl = summary_tbl.pivot_table(
        index=index_col,
        columns=columns_col,
        values=stat,
        aggfunc='first',
        # 'first' because summarize_signals() already guarantees one row per
        # region x track; there is nothing left to aggregate.
    ).reset_index()

    wide_tbl.columns.name = None
    # Drop the leftover axis name pandas attaches after a pivot, which would
    # otherwise appear as a stray header when the table is written out.

    if verbose:
        n_cells = (wide_tbl.shape[0]) * (wide_tbl.shape[1] - 1)
        n_missing = int(wide_tbl.drop(columns=[index_col]).isna().sum().sum())
        pct_complete = 100.0 * (n_cells - n_missing) / n_cells if n_cells else 0.0
        print(
            f"[pivot_summary] stat='{stat}' | "
            f'{wide_tbl.shape[0]} row(s) x {wide_tbl.shape[1] - 1} track(s) | '
            f'{pct_complete:.1f}% of cells populated'
        )

    return wide_tbl


# ── FUNCTION 3: apply_modality_rules ──────────────────────────────────────────

def apply_modality_rules(
    summary_tbl: pd.DataFrame,
    modality_rules: Optional[Dict[str, str]] = None,
    histone_rules: Optional[Dict[str, str]] = None,
    fallback_stat: str = DEFAULT_FALLBACK_STAT,
    out_col: str = 'selected_value',
    verbose: bool = True,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : apply_modality_rules
      purpose   : Choose one already-computed statistic per track, according to
                  its modality (and, for histone tracks, its mark).
      param 1   : summary_tbl — DataFrame — output of summarize_signals().
      param 2   : modality_rules — dict or None — output_type -> statistic name.
                  Defaults to DEFAULT_MODALITY_RULES.
      param 3   : histone_rules — dict or None — UPPERCASE mark -> statistic
                  name. Defaults to DEFAULT_HISTONE_RULES.
      param 4   : fallback_stat — str — used when no rule matches.
      param 5   : out_col — str — name of the column receiving the chosen value.
      param 6   : verbose — bool — print which rule fired how often.
      returns   : copy of summary_tbl with two added columns: out_col and
                  out_col + '_stat' recording which statistic was chosen.
      assumes   : summary_tbl contains the statistic columns it references.
    ───────────────────────────────────────────────────────────────────────────

    SELECTION, NOT RECOMPUTATION:
        Every value here is copied from a column summarize_signals() already
        produced. Changing the rules therefore cannot change the underlying
        numbers, only which of them is chosen — and a rule change costs a
        column lookup rather than a pass over the prediction data.

    WHY THE CHOSEN STATISTIC IS RECORDED:
        Without out_col + '_stat', a downstream table of "the signal per
        region" silently mixes maxima, means and percentiles with no way to
        tell which is which. Recording the choice per row keeps the result
        interpretable.
    """

    if modality_rules is None:
        modality_rules = dict(DEFAULT_MODALITY_RULES)
    if histone_rules is None:
        histone_rules = dict(DEFAULT_HISTONE_RULES)

    if 'output_type' not in summary_tbl.columns:
        raise KeyError("summary_tbl has no 'output_type' column.")

    result_tbl = summary_tbl.copy()
    # Copy so the caller's table is untouched.

    has_histone_col = 'histone_mark' in result_tbl.columns
    # Histone-specific rules can only be applied if the mark is present.

    output_type_vec = result_tbl['output_type'].astype(str).str.upper()
    # Upper-cased once for matching; the stored column is left as-is.

    if has_histone_col:
        histone_vec = (
            result_tbl['histone_mark'].astype(str).str.upper().str.strip()
        )
        # Upper-case the mark ONCE here rather than listing both 'H3K27ac' and
        # 'H3K27AC' at every comparison, which is how casing inconsistencies
        # crept into earlier versions of this workflow.
    else:
        histone_vec = pd.Series([''] * len(result_tbl), index=result_tbl.index)

    chosen_stat_vec = pd.Series(
        [fallback_stat] * len(result_tbl), index=result_tbl.index, dtype=object
    )
    # Start every row at the fallback, then overwrite where a rule applies.

    for output_type_name, stat_name in modality_rules.items():
        is_this_modality = output_type_vec == str(output_type_name).upper()
        # Vectorised comparison over the whole column.
        chosen_stat_vec.loc[is_this_modality] = stat_name

    is_histone = output_type_vec == 'CHIP_HISTONE'
    # Histone rules are applied after the modality rules so that a mark-level
    # rule takes precedence over any blanket CHIP_HISTONE rule.

    for mark_name, stat_name in histone_rules.items():
        is_this_mark = is_histone & (histone_vec == str(mark_name).upper())
        chosen_stat_vec.loc[is_this_mark] = stat_name

    missing_stats = sorted(set(chosen_stat_vec) - set(result_tbl.columns))
    if missing_stats:
        raise KeyError(
            f'Rules reference statistic column(s) not present in summary_tbl: '
            f'{missing_stats}. Available: '
            f'{[c for c in STAT_COLUMNS if c in result_tbl.columns]}'
        )
        # Fail here, with the offending names, rather than producing a column
        # silently full of NaN.

    selected_values = np.full(len(result_tbl), np.nan, dtype=float)
    # Destination array for the chosen values.

    for stat_name in sorted(set(chosen_stat_vec)):
        rows_using_stat = (chosen_stat_vec == stat_name).to_numpy()
        # All rows that selected this statistic, handled in one vectorised
        # assignment rather than row by row.
        selected_values[rows_using_stat] = (
            result_tbl.loc[rows_using_stat, stat_name].to_numpy()
        )

    result_tbl[out_col] = selected_values
    # The chosen value.

    result_tbl[out_col + '_stat'] = chosen_stat_vec.to_numpy()
    # Which statistic it came from — kept alongside so the result stays
    # self-describing.

    if verbose:
        usage_tbl = (
            pd.DataFrame({
                'output_type': result_tbl['output_type'],
                'stat': result_tbl[out_col + '_stat'],
            })
            .value_counts()
            .reset_index(name='n_tracks')
            .sort_values(['output_type', 'stat'])
        )
        print(f'[apply_modality_rules] statistic chosen per modality:')
        for row in usage_tbl.itertuples(index=False):
            print(f'    {row.output_type:<14} -> {row.stat:<7} ({row.n_tracks} track rows)')

    return result_tbl


# ── FUNCTION 4: compare_statistics ────────────────────────────────────────────

def compare_statistics(
    summary_tbl: pd.DataFrame,
    stats: Sequence[str] = ('max', 'mean', 'p90', 'auc'),
    group_col: str = 'output_type',
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : compare_statistics
      purpose   : Report how much the available statistics actually differ,
                  per modality, so the choice can be made on evidence.
      param 1   : summary_tbl — DataFrame — output of summarize_signals().
      param 2   : stats — sequence of str — statistic columns to compare.
      param 3   : group_col — str — grouping column, normally 'output_type'.
      returns   : DataFrame with one row per group: median n_bins and the
                  Spearman correlation of each statistic against 'max'.
      assumes   : the named statistic columns exist.
    ───────────────────────────────────────────────────────────────────────────

    WHY THIS IS WORTH RUNNING BEFORE CHOOSING:
        If mean and max correlate at rho ~ 1 across regions for a modality,
        then the choice between them cannot affect any downstream result and
        the decision is not worth agonising over. That is the expected outcome
        for CHIP_HISTONE over short regions, where only about three bins are
        available. Where the correlation is low, the choice genuinely matters
        and should be made deliberately.

    STATISTICAL NOTE:
        Spearman (rank) correlation is used rather than Pearson because the
        statistics are on different scales — auc in particular is orders of
        magnitude larger than max — and because only the ordering of regions
        matters for most downstream uses.
    """

    available = [s for s in stats if s in summary_tbl.columns]
    if 'max' not in available:
        raise KeyError("compare_statistics requires a 'max' column as reference.")

    rows: List[Dict[str, Any]] = []
    # One record per group.

    for group_value, group_tbl in summary_tbl.groupby(group_col, observed=True):

        record: Dict[str, Any] = {group_col: group_value, 'n_rows': len(group_tbl)}

        if 'n_bins' in group_tbl.columns:
            record['median_n_bins'] = float(group_tbl['n_bins'].median())
            # The context needed to interpret every correlation below.

        for stat_name in available:
            if stat_name == 'max':
                continue
                # No point correlating the reference with itself.

            paired = group_tbl[['max', stat_name]].dropna()
            # Spearman needs complete pairs.

            if len(paired) < 3 or paired['max'].nunique() < 2:
                record[f'rho_max_vs_{stat_name}'] = np.nan
                # Too few points, or no variation to rank. Report NaN rather
                # than a meaningless coefficient.
                continue

            record[f'rho_max_vs_{stat_name}'] = round(
                paired['max'].corr(paired[stat_name], method='spearman'), 3
            )

        rows.append(record)

    compare_tbl = pd.DataFrame(rows)
    return compare_tbl


# ── RE-ENTRY STATE SUMMARY ────────────────────────────────────────────────────
# If you are returning to this module after an interruption, read this block.
#
# What this module produces:
#   - summarize_signals()    -> one row per region x track, ALL statistics.
#   - pivot_summary()        -> wide regions x tracks matrix for one statistic.
#   - apply_modality_rules() -> selects one precomputed statistic per track.
#   - compare_statistics()   -> how much the statistics actually differ.
#
# Relationship to the earlier pipeline:
#   - The 'max' column reproduces the earlier max-per-region-per-track result.
#   - pivot_summary(stat='max') reproduces the earlier wide feature matrix.
#   - apply_modality_rules() with the defaults reproduces the earlier
#     per-modality rules, but by SELECTING a precomputed column rather than
#     recomputing, so the two can never disagree.
#
# Key facts to remember:
#   1. Check n_bins before trusting any choice of statistic. CHIP_HISTONE and
#      CHIP_TF are 128 bp resolution, so a 500 bp region has only ~3 bins and
#      max, mean, median and p90 are nearly the same number there.
#   2. 'sum' is NOT comparable across modalities of different resolution.
#      Use 'auc' (= sum x bin_width) for a resolution-independent total.
#   3. NaN in a pivoted matrix means the track produced no rows for that
#      region, NOT that the signal was zero.
#   4. Grouping is on 'name', never on 'histone_mark'/'transcription_factor',
#      which are NaN for most tracks and would drop them from the result.
# ──────────────────────────────────────────────────────────────────────────────
