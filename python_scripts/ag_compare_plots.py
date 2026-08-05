# ═══════════════════════════════════════════════════════════════════════════
# MODULE : ag_compare_plots.py
# PURPOSE: Plot SUMMARIZED signals (one value per region x track, from
#          ag_summarize) as box plots, comparing one or more user-defined
#          "region sets" against each other, per modality.
#
# THIS MODULE NEVER EDITS ag_intervals / ag_ontology / ag_predict / ag_subset
# / ag_summarize / ag_plots / ag_batch_predict. It only IMPORTS constants
# (HISTONE_COLORS) and calls functions (apply_modality_rules) from them.
#
# WHY THIS EXISTS:
#   ag_plots.py draws per-region signal TRACKS (position on x-axis, signal on
#   y-axis, one region at a time). This module draws the opposite thing: one
#   point per REGION (not per position), grouped into user-defined "region
#   sets" (e.g. "TSS regions" vs "enhancers", or "treated" vs "control"), so
#   the question answered is "does modality X differ between these groups of
#   regions", not "what does modality X look like across this one region".
# ═══════════════════════════════════════════════════════════════════════════

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
# mcolors.to_rgba(): used to bake box-fill transparency into the facecolor
# itself (see the boxplot styling fix in plot_modality_comparison), rather
# than using Patch.set_alpha() which fades the edge line too.

import ag_summarize as agsum
# The ONLY source of truth for "which statistic represents this modality" -
# this module NEVER invents its own per-modality statistic choice, it always
# calls agsum.apply_modality_rules() and plots whatever it selected.

from ag_plots import HISTONE_COLORS, DEFAULT_HISTONE_COLOR
# Reused, not redefined - see the answer to "should this have its own colour
# scheme" earlier in this conversation: default to ag_plots' existing
# histone-mark colours, for visual consistency with per-region figures.


# ── MODULE-LEVEL CONSTANTS ────────────────────────────────────────────────────

DEFAULT_TOP_N_TF = 10
# Default number of transcription factors to facet CHIP_TF by, when the
# caller does not specify an explicit TF list. Chosen (per the user's
# instruction) as "default with override" - a sensible cap that keeps a
# CHIP_TF comparison figure readable, without silently hiding data (the
# console output always states which TFs were kept and how many were
# dropped, so the choice is never silent).

STRANDED_MODALITIES = ('RNA_SEQ', 'CAGE', 'PROCAP')
# Modalities whose summary rows are split by strand. By DEFAULT these are
# faceted by 'strand' (all of +/-/. shown side by side, nothing lumped or
# hidden) - see collapse_strand_for_comparison()'s docstring for the
# opt-in, explicitly-warned alternative (collapsing to one row per
# region/track by taking whichever strand has the largest magnitude).

DEFAULT_REGION_SET_PALETTE = [
    '#4c72b0', '#dd8452', '#55a868', '#c44e52', '#8172b2',
    '#937860', '#da8bc3', '#8c8c8c', '#ccb974', '#64b5cd',
]
# A standard, colourblind-considered qualitative palette (seaborn's classic
# 'deep' palette values, hard-coded here so this module has no seaborn
# dependency) - used to colour DIFFERENT REGION SETS within one box plot.
# This is a SEPARATE colour axis from HISTONE_COLORS: HISTONE_COLORS colours
# histone MARKS (one colour per mark, reused across region sets), while this
# palette colours REGION SETS (one colour per group being compared) within
# a single mark's or modality's panel. The two are used together, not as
# alternatives - see plot_modality_comparison()'s docstring.


DEFAULT_TRACK_PALETTE = [
    '#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00',
    '#a65628', '#f781bf', '#999999', '#66c2a5', '#fc8d62',
    '#8da0cb', '#e78ac3', '#a6d854', '#ffd92f', '#e5c494', '#b3b3b3',
]
# A SEPARATE qualitative palette from DEFAULT_REGION_SET_PALETTE (Set1+Set2
# colours, deliberately different hues) - used ONLY to colour individual
# POINTS by which TRACK they came from, when a facet pools more than one
# distinct track (see plot_modality_comparison()'s docstring). Kept visually
# distinct from the region-set palette so the two colour axes (box fill =
# region_set, point colour = track) are never confusable with each other.

TRACK_IDENTITY_COL = '_track_identity'
# The name of a synthetic column this module computes internally. NEVER a
# real column in summary_tbl - added, used, and left in place on the
# returned/working copy only.


def build_track_identity(df: pd.DataFrame, include_strand: bool = True) -> pd.Series:
    """
    function contract ────────────────────────────────────────────────────────
      name      : build_track_identity
      purpose   : Build a string that uniquely identifies which TRACK each
                  row's value came from - the ONLY grouping guaranteed never
                  to silently combine two genuinely different tracks.
      param 1   : df — DataFrame — must contain some subset of
                  'biosample_name', 'name', 'strand'.
      param 2   : include_strand — bool — set False after strand-collapsing
                  (collapse_strand_for_comparison()), since a collapsed row
                  no longer represents one specific, separately-identifiable
                  strand-track - including the (arbitrary, per-region
                  "winning") strand value in the identity at that point would
                  be misleading, not clarifying.
      returns   : pd.Series of strings, same index as df.
    ───────────────────────────────────────────────────────────────────────────

    WHY THIS EXISTS, PRECISELY:
        'name' alone is usually descriptive (e.g. "CL:0002618 Histone
        ChIP-seq H3K4me1") but is NOT guaranteed unique on its own - two
        rows can share an identical 'name' while being genuinely different
        tracks distinguished only by 'strand' (confirmed directly earlier in
        this project: 'hCAGE CL:0000182' appears as both a '+' and a '-'
        track). Grouping by a coarser label instead - 'histone_mark',
        'transcription_factor', or 'biosample_name' alone - is WORSE: those
        routinely span multiple distinct tracks (e.g. the same histone mark
        measured in two different biosamples), and using them as a facet key
        silently pools those tracks' values into one shared distribution.
        (biosample_name, name, strand) together are the finest columns this
        pipeline carries that can distinguish tracks - combining all three
        (when present) is the only default that never merges two distinct
        tracks without the caller explicitly asking for it.
    """
    id_cols = [c for c in ('biosample_name', 'name') if c in df.columns]
    if include_strand and 'strand' in df.columns:
        id_cols = id_cols + ['strand']

    if not id_cols:
        return pd.Series(['unknown_track'] * len(df), index=df.index)

    return df[id_cols].astype(str).agg(' | '.join, axis=1)




def collapse_strand_for_comparison(
    summary_tbl: pd.DataFrame,
    value_col: str = 'selected_value',
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : collapse_strand_for_comparison
      purpose   : For stranded modalities (RNA_SEQ, CAGE, PROCAP), collapse
                  the +/-/. rows for a given region+track down to ONE row,
                  taking the value from whichever strand has the LARGEST
                  magnitude.
      param 1   : summary_tbl — DataFrame — output of
                  ag_summarize.apply_modality_rules() (must contain
                  'selected_value', 'output_type', 'strand', 'region_id',
                  'name').
      param 2   : value_col — str — which column to collapse by magnitude.
      returns   : DataFrame with the SAME columns, but at most one row per
                  (region_id, output_type, name) for stranded modalities;
                  unstranded modalities' rows are returned untouched.
    ───────────────────────────────────────────────────────────────────────────

    WHY THIS IS NEEDED FOR CROSS-REGION COMPARISON, BUT NOT WITHIN ONE GENE:
        Within ONE well-characterized locus (e.g. our APOL1 example), '+' vs
        '-' is meaningful: it tells you sense vs antisense relative to that
        SPECIFIC gene's orientation. But when comparing MANY DIFFERENT
        regions across a whole region-set (this module's purpose), a gene in
        region #12 might sit on '+' while a gene in region #340 sits on '-'
        - the strand LABEL is not a consistent axis of comparison across
        different regions. Boxplotting '+' values from one region-set
        against '+' values from another would silently mix "the strand this
        gene happens to be transcribed from" with "the strand that happens
        to carry real signal", understating true expression differences.

        Taking max(|value|) per region/track sidesteps this: it asks
        "however this locus is oriented, what is its expression level",
        which IS comparable across regions with different orientations.

    THIS IS NOT THE DEFAULT BEHAVIOUR. By default, plot_modality_comparison()
    facets stranded modalities by 'strand' instead - showing +/-/. as
    separate panels, with nothing hidden or lumped together. Call this
    function (or pass collapse_strand=True) only when you specifically want
    a CROSS-REGION comparison collapsed to one representative value per
    region/track, and are comfortable with the trade-off explained above.
    Doing so always prints an explicit warning, since it is a lossy step.
    """

    if 'strand' not in summary_tbl.columns:
        return summary_tbl.copy()
        # Nothing to collapse - the table has no strand column at all.

    is_stranded_modality = summary_tbl['output_type'].isin(STRANDED_MODALITIES)

    unstranded_rows = summary_tbl[~is_stranded_modality].copy()
    # Left completely alone: DNASE/ATAC/CHIP_HISTONE/CHIP_TF have no
    # meaningful per-region strand ambiguity to collapse.

    stranded_rows = summary_tbl[is_stranded_modality].copy()

    if len(stranded_rows) == 0:
        return unstranded_rows
        # No stranded modalities present in this table at all.

    stranded_rows['_abs_value'] = stranded_rows[value_col].abs()
    # A helper column: magnitude, used only to pick the winning strand row
    # below - never itself plotted.

    idx_of_max_abs_per_group = (
        stranded_rows
        .groupby(['region_id', 'output_type', 'name'], observed=True)['_abs_value']
        .idxmax()
        # .idxmax(): the ORIGINAL DataFrame index of the largest-magnitude
        # row within each (region, modality, track-name) group - not just
        # the value itself, so we can pull back the FULL row (all its
        # columns), not only value_col.
    )

    collapsed_stranded_rows = stranded_rows.loc[idx_of_max_abs_per_group].drop(
        columns='_abs_value'
    )
    # .loc[...]: select those winning rows by index; drop the helper column
    # since it was only needed to find them.

    return pd.concat([unstranded_rows, collapsed_stranded_rows], ignore_index=True)


# ── FUNCTION 2: select_top_tracks ─────────────────────────────────────────────

def select_top_tracks(
    summary_tbl: pd.DataFrame,
    track_label_col: str,
    value_col: str = 'selected_value',
    top_n: int = DEFAULT_TOP_N_TF,
    explicit_labels: Optional[Sequence[str]] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : select_top_tracks
      purpose   : Restrict a summary table to the top-N most-variable track
                  labels (e.g. transcription factors), OR to an explicit
                  caller-supplied list - "default with override", per the
                  user's instruction, with VERBOSE reporting either way.
      param 1   : summary_tbl — DataFrame.
      param 2   : track_label_col — str — column identifying the track
                  category to rank/filter by (e.g. 'transcription_factor').
      param 3   : value_col — str — column used to rank labels by variance,
                  when explicit_labels is not given.
      param 4   : top_n — int — how many labels to keep, if ranking.
      param 5   : explicit_labels — sequence of str or None — if given,
                  keep exactly these labels (in this order for plotting),
                  ignoring top_n entirely.
      param 6   : verbose — bool — print which labels were kept/dropped.
      returns   : filtered DataFrame, plus prints a clear report of the
                  filtering decision so it is never a silent narrowing.
    ───────────────────────────────────────────────────────────────────────────

    WHY RANK BY VARIANCE, NOT BY MEAN/MAX:
        A track with a huge, but constant, baseline signal is not
        interesting for a REGION-SET COMPARISON - what matters is which
        tracks actually DIFFER across regions/region-sets. Variance (of
        value_col across all rows for that label) is used as the ranking
        criterion for exactly this reason - it favours labels where there is
        something to compare, not just labels with big raw numbers.
    """

    all_labels = summary_tbl[track_label_col].dropna().unique().tolist()

    if explicit_labels is not None:
        kept_labels = list(explicit_labels)
        dropped_labels = [l for l in all_labels if l not in kept_labels]
        if verbose:
            print(f'[select_top_tracks] explicit_labels given: keeping '
                  f'{len(kept_labels)} of {len(all_labels)} {track_label_col} '
                  f'value(s): {kept_labels}')
            if dropped_labels:
                print(f'  dropped (not in explicit_labels): {dropped_labels}')
    else:
        variance_per_label = (
            summary_tbl.groupby(track_label_col, observed=True)[value_col]
            .var()
            .sort_values(ascending=False)
            # Descending: highest-variance (most-differentiating) labels
            # first.
        )
        kept_labels = variance_per_label.head(top_n).index.tolist()
        dropped_labels = variance_per_label.index[top_n:].tolist()

        if verbose:
            print(f'[select_top_tracks] no explicit_labels given: keeping '
                  f'top {min(top_n, len(all_labels))} of {len(all_labels)} '
                  f'{track_label_col} value(s) by variance in {value_col!r}: '
                  f'{kept_labels}')
            if dropped_labels:
                print(f'  dropped ({len(dropped_labels)} lower-variance '
                      f'{track_label_col} value(s)): {dropped_labels[:10]}'
                      + (' ...' if len(dropped_labels) > 10 else ''))
            print(f'  TO OVERRIDE: pass explicit_labels=[...] with the exact '
                  f'{track_label_col} value(s) you want, or raise/lower '
                  f'top_n (currently {top_n}).')

    return summary_tbl[summary_tbl[track_label_col].isin(kept_labels)].copy()


# ── FUNCTION 3: plot_modality_comparison ──────────────────────────────────────

def plot_modality_comparison(
    summary_tbl: pd.DataFrame,
    modality: str,
    region_set_col: str = 'region_set',
    facet_by: Optional[str] = None,
    pool_all: bool = False,
    top_n_tracks: Optional[int] = None,
    explicit_track_list: Optional[Sequence[str]] = None,
    region_set_colors: Optional[Dict[str, str]] = None,
    collapse_strand: Optional[bool] = None,
    log_scale: Optional[bool] = None,
    show_points: bool = True,
    fig_width_per_facet: float = 3.5,
    fig_height: float = 4.0,
    verbose: bool = True,
):
    """
    function contract ────────────────────────────────────────────────────────
      name      : plot_modality_comparison
      purpose   : Box-plot ONE modality's selected summary statistic, with
                  one box per region_set. SAFE BY DEFAULT: one panel per
                  DISTINCT TRACK (biosample_name + name + strand) - tracks
                  are NEVER merged into a shared distribution unless the
                  caller explicitly asks for it (facet_by set to something
                  coarser, or pool_all=True) - and even then, the merge is
                  never silent (see "ON POOLING" below).
      param 1   : summary_tbl — DataFrame — must already have gone through
                  ag_summarize.apply_modality_rules() (has 'selected_value',
                  'selected_value_stat') and must have a region_set_col
                  identifying which comparison group each row belongs to.
      param 2   : modality — str — e.g. 'CHIP_HISTONE', 'DNASE', 'RNA_SEQ'.
                  Only rows with this output_type are plotted.
      param 3   : region_set_col — str — column naming each row's comparison
                  group (e.g. 'condition_A' / 'condition_B').
      param 4   : facet_by — str or None. None (the DEFAULT) facets by the
                  FULL track identity - one panel per distinct track, always
                  safe. Pass an explicit COARSER column (e.g.
                  'histone_mark', 'transcription_factor', 'biosample_name')
                  ONLY if you deliberately want to POOL every track sharing
                  that value into one shared box/distribution - doing so
                  triggers the pooling warning/track-colouring below.
      param 5   : pool_all — bool — if True, ignores facet_by entirely and
                  draws ONE panel with EVERY track for this modality pooled
                  together. Also triggers the pooling warning/track-
                  colouring below. Use only when you deliberately want a
                  whole-modality overview, not a per-track view.
      param 6   : top_n_tracks / explicit_track_list — optional narrowing:
                  keep only the top-N distinct tracks by variance, or an
                  explicit list of track identities to keep. This REMOVES
                  low-signal tracks from the figure entirely (they simply
                  do not get a panel) - it never merges the tracks that ARE
                  kept. None (the default) keeps every distinct track -
                  no narrowing happens unless you explicitly ask for it.
      param 7   : region_set_colors — dict {region_set_name: hex_color} or
                  None. None uses DEFAULT_REGION_SET_PALETTE, cycling if
                  there are more region sets than palette entries. This
                  colours BOX FILL only (one colour per region set) - see
                  "ON POOLING" for the separate track-colour axis.
      param 8   : collapse_strand — bool or None. None/False (the DEFAULT):
                  do NOT collapse - strand becomes part of the default track
                  identity instead (a '+' and a '-' track are simply two
                  different panels). Pass True to collapse each region/track
                  down to whichever strand has the largest magnitude -
                  appropriate ONLY for cross-region comparisons where
                  per-region strand identity isn't itself meaningful (see
                  collapse_strand_for_comparison()'s docstring) - always
                  prints an explicit warning when used.
      param 9   : log_scale — bool or None. None = auto (True for CHIP_TF,
                  given its wide dynamic range across TFs; False elsewhere).
      param 10  : show_points — bool — overlay individual region values as
                  jittered points on top of each box.
      param 11  : fig_width_per_facet / fig_height — float — figure sizing.
                  NOTE: the safe per-track default can produce MANY panels
                  for modalities with many tracks (e.g. CHIP_HISTONE with
                  10 marks x 2 biosamples = up to 20 panels) - this is
                  intentional (showing every track is the safe behaviour),
                  not a bug; use top_n_tracks to narrow the FIGURE if that
                  many panels is unwieldy.
      param 12  : verbose — bool — report what is being plotted/dropped/
                  collapsed/pooled, and where the underlying values live for
                  further analysis.
      returns   : matplotlib Figure.
      assumes   : summary_tbl already ran through apply_modality_rules(); the
                  caller is responsible for building/labelling region_set_col.
    ───────────────────────────────────────────────────────────────────────────

    ON POOLING (facet_by set coarser than track identity, or pool_all=True):
        Whenever a facet's rows span MORE than one distinct track, this
        function:
          1. Prints an explicit, unmissable warning naming every track that
             got combined into that panel (never silent).
          2. Colours the individual scatter POINTS by which track they came
             from (DEFAULT_TRACK_PALETTE - a separate colour axis from
             region_set_colors), with a legend, so the pooling is visually
             obvious rather than looking like one homogeneous track.
        Box fill colour (region_set_colors) is unchanged either way - it
        always indicates region_set, never track.
    """

    modality_rows = summary_tbl[summary_tbl['output_type'] == modality].copy()

    if len(modality_rows) == 0:
        print(f'[plot_modality_comparison] no rows for modality={modality!r} '
              'in this table - nothing to plot.')
        return None

    if region_set_col not in modality_rows.columns:
        raise KeyError(
            f"'{region_set_col}' column not found. Build it by tagging each "
            "region-set's summary table BEFORE concatenating, e.g.: "
            f"summary_A['{region_set_col}'] = 'condition_A'; "
            f"summary_B['{region_set_col}'] = 'condition_B'; "
            "combined = pd.concat([summary_A, summary_B])."
        )

    if collapse_strand is None:
        collapse_strand = False
        # DEFAULT: do NOT collapse - strand becomes part of the default
        # track identity instead, so +/-/. simply become separate panels
        # rather than being lumped or thrown away.

    if collapse_strand:
        modality_rows = collapse_strand_for_comparison(modality_rows)
        if verbose:
            print(f'  strand collapsed: {len(modality_rows)} row(s) remain '
                  '(one per region/track, at most).')
            print(f'  *** WARNING: collapse_strand=True for {modality} - '
                  'each region/track is reduced to ONLY its largest-'
                  "magnitude strand, DISCARDING the other strand(s)' "
                  'values entirely. Set collapse_strand=False (the '
                  'default) to see all strands as separate panels instead.')

    # Track identity is computed AFTER strand-collapsing is decided, since
    # collapsing changes what "one track" means (see build_track_identity()'s
    # docstring for include_strand).
    modality_rows[TRACK_IDENTITY_COL] = build_track_identity(
        modality_rows, include_strand=not collapse_strand
    )

    if top_n_tracks is not None or explicit_track_list is not None:
        modality_rows = select_top_tracks(
            modality_rows, track_label_col=TRACK_IDENTITY_COL,
            top_n=top_n_tracks or DEFAULT_TOP_N_TF,
            explicit_labels=explicit_track_list, verbose=verbose,
        )
        # This REMOVES tracks from the figure entirely (they get no panel) -
        # it does NOT merge them with whatever is kept. Only runs if the
        # caller explicitly asked for narrowing.

    explicit_facet_requested = facet_by is not None
    if facet_by is None:
        facet_by = TRACK_IDENTITY_COL
        # SAFE DEFAULT: one panel per distinct track - see docstring.

    if pool_all:
        facet_by = None
        # pool_all overrides ANY facet_by (default or explicit) - one single
        # panel, everything pooled, always with the warning/track-colouring
        # below.

    if log_scale is None:
        log_scale = (modality == 'CHIP_TF')

    if verbose:
        print(f'[plot_modality_comparison] modality={modality} | '
              f'facet_by={"pool_all (single panel)" if pool_all else facet_by} | '
              f'collapse_strand={collapse_strand} | log_scale={log_scale}')

    # ── work out the facet list ─────────────────────────────────────────────
    if facet_by is not None and facet_by in modality_rows.columns:
        facet_values = sorted(modality_rows[facet_by].dropna().unique().tolist())
    else:
        facet_values = [None]
        # A single facet - either pool_all=True, or facet_by ended up not
        # being a real column (defensive fallback).

    n_facets = len(facet_values)

    fig, axes = plt.subplots(
        1, n_facets,
        figsize=(fig_width_per_facet * n_facets, fig_height),
        squeeze=False,
    )
    axes = axes[0]

    region_sets_present = sorted(modality_rows[region_set_col].dropna().unique().tolist())

    if region_set_colors is None:
        region_set_colors = {
            rs: DEFAULT_REGION_SET_PALETTE[i % len(DEFAULT_REGION_SET_PALETTE)]
            for i, rs in enumerate(region_sets_present)
        }

    for ax, facet_value in zip(axes, facet_values):
        if facet_value is not None:
            facet_rows = modality_rows[modality_rows[facet_by] == facet_value]
        else:
            facet_rows = modality_rows

        distinct_tracks_in_facet = sorted(facet_rows[TRACK_IDENTITY_COL].unique().tolist())
        is_pooling = len(distinct_tracks_in_facet) > 1
        # The ACTUAL test for whether this panel is pooling - not just
        # "was facet_by overridden", since an overridden facet_by could
        # still happen to correspond to exactly one track in some cases.

        if is_pooling:
            # Build a human-readable label per track (not the raw pipe-
            # joined TRACK_IDENTITY_COL string) for the warning and legend.
            track_label_lookup = (
                facet_rows[[TRACK_IDENTITY_COL, 'name', 'biosample_name']]
                .drop_duplicates(subset=[TRACK_IDENTITY_COL])
                .set_index(TRACK_IDENTITY_COL)
                .apply(lambda r: f"{r['name']} ({r['biosample_name']})", axis=1)
                .to_dict()
            )
            track_color_map = {
                tid: DEFAULT_TRACK_PALETTE[i % len(DEFAULT_TRACK_PALETTE)]
                for i, tid in enumerate(distinct_tracks_in_facet)
            }
            if verbose:
                facet_label = str(facet_value) if facet_value is not None else f'{modality} (all tracks pooled)'
                print(f"  *** POOLING WARNING: facet '{facet_label}' combines "
                      f"{len(distinct_tracks_in_facet)} DISTINCT TRACKS into "
                      f"one shared box per region_set:")
                for tid in distinct_tracks_in_facet:
                    print(f'      - {track_label_lookup[tid]}')
                print('      Points below are coloured BY TRACK (see legend), '
                      'not by region_set, to make this merge visually explicit.')

        box_data = [
            facet_rows.loc[facet_rows[region_set_col] == rs, 'selected_value'].dropna().to_numpy()
            for rs in region_sets_present
        ]
        box_colors = [region_set_colors[rs] for rs in region_sets_present]

        bplot = ax.boxplot(
            box_data, patch_artist=True, labels=region_sets_present,
            showfliers=not show_points, zorder=4,
        )
        for patch, color in zip(bplot['boxes'], box_colors):
            patch.set_facecolor(mcolors.to_rgba(color, alpha=0.5))
            patch.set_edgecolor('black')
            patch.set_linewidth(1.4)
        for element_name in ('whiskers', 'caps', 'medians'):
            for line in bplot[element_name]:
                line.set_zorder(5)
                line.set_linewidth(1.6)
        for line in bplot['medians']:
            line.set_color('black')
            line.set_linewidth(2.0)

        if show_points:
            rng = np.random.default_rng(seed=0)
            for i, rs in enumerate(region_sets_present):
                rs_rows = facet_rows[
                    (facet_rows[region_set_col] == rs) & facet_rows['selected_value'].notna()
                ]
                values = rs_rows['selected_value'].to_numpy()
                jitter = rng.uniform(-0.08, 0.08, size=len(values))
                if is_pooling:
                    point_colors = [
                        track_color_map[t] for t in rs_rows[TRACK_IDENTITY_COL].to_numpy()
                    ]
                    # Coloured BY TRACK, not by region_set - the whole point
                    # of the pooling-warning path: a viewer must be able to
                    # see at a glance that this box's points did not all
                    # come from one track.
                else:
                    point_colors = box_colors[i]
                    # Safe (non-pooling) path, UNCHANGED from before: every
                    # point in this box came from the SAME single track, so
                    # colouring by region_set is not misleading here.
                ax.scatter(
                    np.full(len(values), i + 1) + jitter, values,
                    color=point_colors, edgecolor='black', linewidth=0.3,
                    s=12, alpha=0.7 if not is_pooling else 0.8, zorder=3,
                )

            if is_pooling:
                from matplotlib.lines import Line2D
                legend_handles = [
                    Line2D([0], [0], marker='o', linestyle='', markersize=6,
                           markerfacecolor=track_color_map[tid], markeredgecolor='black',
                           label=track_label_lookup[tid])
                    for tid in distinct_tracks_in_facet
                ]
                ax.legend(handles=legend_handles, fontsize=5, loc='upper right',
                          title='track (pooled)', title_fontsize=6)

        # ── title ────────────────────────────────────────────────────────
        if not explicit_facet_requested and not pool_all and facet_value is not None:
            # SAFE DEFAULT path: facet_value is a TRACK_IDENTITY_COL string
            # (ugly, pipe-joined) - build a readable title from the facet's
            # own row instead of printing the raw composite key.
            sample_row = facet_rows.iloc[0]
            title = str(sample_row.get('name', facet_value))
            if 'histone_mark' in facet_rows.columns and pd.notna(sample_row.get('histone_mark')):
                title_color = HISTONE_COLORS.get(str(sample_row['histone_mark']).upper(), DEFAULT_HISTONE_COLOR)
                ax.set_title(title, color=title_color, fontweight='bold', fontsize=8)
            else:
                ax.set_title(title, fontweight='bold', fontsize=8)
        else:
            # pool_all -> facet_value is None -> title = modality name.
            # Explicit coarser facet_by -> facet_value IS that column's own
            # value (e.g. 'H3K4me1', 'CTCF') - use it directly, as before.
            title = str(facet_value) if facet_value is not None else f'{modality} (pooled)'
            if facet_by == 'histone_mark' and facet_value is not None:
                mark_color = HISTONE_COLORS.get(str(facet_value).upper(), DEFAULT_HISTONE_COLOR)
                ax.set_title(title, color=mark_color, fontweight='bold')
            else:
                ax.set_title(title, fontweight='bold')

        ax.set_xticklabels(region_sets_present, rotation=30, ha='right')

        if log_scale:
            ax.set_yscale('log')

        ax.grid(axis='y', alpha=0.3)

    stat_names_shown = sorted(modality_rows['selected_value_stat'].dropna().unique().tolist())
    ylabel = f"{modality} signal ({', '.join(stat_names_shown)})"
    axes[0].set_ylabel(ylabel)

    fig.suptitle(f'{modality}: comparison across region set(s)', fontweight='bold')
    fig.tight_layout()

    if verbose:
        print(f'  statistic(s) shown: {stat_names_shown}')
        print(f'  region set(s): {region_sets_present}')
        print(f'  panel(s) drawn: {n_facets}')
        print(f"  underlying values are in the 'selected_value' column of "
              'the (strand-collapsed / narrowed, if applicable) table this '
              'function built internally. To run your OWN statistical test '
              '(e.g. Mann-Whitney U between two region sets), reproduce '
              'that table yourself with collapse_strand_for_comparison() / '
              "select_top_tracks() as needed, then compare the region_set "
              "groups' 'selected_value' columns directly - this function "
              'does not compute or display p-values itself.')

    plt.close(fig)
    return fig


# ── FUNCTION 4: plot_all_modalities_comparison ────────────────────────────────

def plot_all_modalities_comparison(
    summary_tbl: pd.DataFrame,
    region_set_col: str = 'region_set',
    modalities: Optional[Sequence[str]] = None,
    verbose: bool = True,
    **kwargs,
) -> Dict[str, "plt.Figure"]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : plot_all_modalities_comparison
      purpose   : Call plot_modality_comparison() once per modality present
                  in summary_tbl, applying each modality's own sensible
                  defaults automatically.
      param 1   : summary_tbl — DataFrame — see plot_modality_comparison().
      param 2   : region_set_col — str.
      param 3   : modalities — sequence of str or None. None = every
                  output_type present in summary_tbl, in the order first
                  seen.
      param 4   : verbose — bool.
      param **  : forwarded to EVERY plot_modality_comparison() call (e.g.
                  region_set_colors= to use the SAME region-set colour
                  scheme across all modalities' figures).
      returns   : dict mapping modality name -> Figure (only for modalities
                  that actually produced a figure).
    ───────────────────────────────────────────────────────────────────────────
    """

    if modalities is None:
        modalities = list(dict.fromkeys(summary_tbl['output_type']))
        # dict.fromkeys(...): de-duplicates while preserving first-seen
        # order - a plain set() would give an unpredictable order across
        # runs, which matters for reproducible figure ordering.

    figures = {}

    for modality in modalities:
        if verbose:
            print(f'\n=== {modality} ===')
        fig = plot_modality_comparison(
            summary_tbl, modality=modality, region_set_col=region_set_col,
            verbose=verbose, **kwargs,
        )
        if fig is not None:
            figures[modality] = fig

    return figures
