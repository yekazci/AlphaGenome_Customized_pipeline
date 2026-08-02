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


# ── FUNCTION 1: collapse_strand_for_comparison ────────────────────────────────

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
    top_n_tf: int = DEFAULT_TOP_N_TF,
    explicit_tf_list: Optional[Sequence[str]] = None,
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
                  one box per region_set, faceted appropriately for that
                  modality (histone marks and CHIP_TF get sub-facets; other
                  modalities get one panel).
      param 1   : summary_tbl — DataFrame — must already have gone through
                  ag_summarize.apply_modality_rules() (has 'selected_value',
                  'selected_value_stat') and must have a region_set_col
                  identifying which comparison group each row belongs to.
      param 2   : modality — str — e.g. 'CHIP_HISTONE', 'DNASE', 'RNA_SEQ'.
                  Only rows with this output_type are plotted.
      param 3   : region_set_col — str — column naming each row's comparison
                  group (e.g. 'condition_A' / 'condition_B').
      param 4   : facet_by — str or None. Defaults (per modality) to
                  'histone_mark' for CHIP_HISTONE, 'transcription_factor' for
                  CHIP_TF, and None (single panel) for everything else. Pass
                  explicitly to override.
      param 5   : top_n_tf / explicit_tf_list — see select_top_tracks(); only
                  used when modality == 'CHIP_TF'.
      param 6   : region_set_colors — dict {region_set_name: hex_color} or
                  None. None uses DEFAULT_REGION_SET_PALETTE, cycling if
                  there are more region sets than palette entries. PASS THIS
                  to set custom colours per region set - e.g.
                  {'treated': '#d62728', 'control': '#1f77b4'}.
      param 7   : collapse_strand — bool or None. None/False (the DEFAULT):
                  do NOT collapse - RNA_SEQ/CAGE/PROCAP are instead faceted
                  by 'strand' automatically, so +/-/. each get their own
                  panel (no lumping, no silent information loss). Pass
                  True to instead collapse each region/track down to
                  whichever strand has the largest magnitude - appropriate
                  for cross-region comparisons where per-region strand
                  identity isn't itself meaningful (see
                  collapse_strand_for_comparison()'s docstring) - doing so
                  ALWAYS prints an explicit warning (when verbose=True)
                  about the information being discarded.
      param 8   : log_scale — bool or None. None = auto (True for CHIP_TF,
                  given its wide dynamic range across TFs; False elsewhere).
      param 9   : show_points — bool — overlay individual region values as
                  jittered points on top of each box.
      param 10  : fig_width_per_facet / fig_height — float — figure sizing.
      param 11  : verbose — bool — report what is being plotted/dropped/
                  collapsed, and where the underlying values live for
                  further analysis.
      returns   : matplotlib Figure.
      assumes   : summary_tbl already ran through apply_modality_rules(); the
                  caller is responsible for building/labelling region_set_col
                  (e.g. via pd.concat of multiple summarize_signals() runs,
                  each tagged before concatenation).
    ───────────────────────────────────────────────────────────────────────────

    ON COLOUR: region_set_colors controls the colour of each BOX (one colour
    per region set, consistent across every facet in this figure) - this is
    the axis the user asked to be able to override. HISTONE_COLORS (imported
    from ag_plots, not a parameter here) is used only for the STRIP of small
    coloured tick marks along each histone facet's title, so a CHIP_HISTONE
    comparison figure is visually traceable back to the same colour used for
    that mark in the earlier per-region ag_plots figures.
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

    # ── auto-decide collapse_strand, facet_by, log_scale per modality ──────
    if collapse_strand is None:
        collapse_strand = False
        # CHANGED DEFAULT: previously defaulted to True for stranded
        # modalities, silently collapsing +/-/. down to one row per
        # region/track (whichever strand had the largest magnitude). The
        # user wants NO lumping and NO silent collapsing by default - all
        # three strands should be visible unless the user explicitly opts
        # into collapsing (see the warning below when they do).

    if facet_by is None:
        if modality == 'CHIP_HISTONE':
            facet_by = 'histone_mark'
        elif modality == 'CHIP_TF':
            facet_by = 'transcription_factor'
        elif modality in STRANDED_MODALITIES and not collapse_strand:
            facet_by = 'strand'
            # DEFAULT for stranded modalities: facet by strand instead of
            # collapsing OR lumping. Without this, leaving collapse_strand=
            # False with facet_by=None would put +/-/. rows all in ONE box,
            # which is the "lumping" behaviour the user explicitly does NOT
            # want - faceting by strand is what actually shows all three
            # cleanly, side by side.
        # else: stays None -> single panel.

    if collapse_strand and facet_by == 'strand':
        # Contradiction: collapsing already reduces each region/track to a
        # SINGLE winning-strand row, so faceting by the (now mostly
        # meaningless, since it varies per-region-by-construction) leftover
        # 'strand' label would not show a clean 3-way split of the original
        # data - it would show an arbitrary, uninterpretable split driven by
        # which strand happened to win in which region. Force back to a
        # single panel instead.
        if verbose:
            print("  NOTE: collapse_strand=True together with facet_by="
                  "'strand' would facet by an arbitrary per-region 'winning "
                  "strand' label, not a clean +/-/. split - forcing a single "
                  "panel instead (facet_by=None).")
        facet_by = None

    if log_scale is None:
        log_scale = (modality == 'CHIP_TF')

    if collapse_strand and verbose:
        print(f'  *** WARNING: collapse_strand=True for {modality} - each '
              'region/track is reduced to ONLY its largest-magnitude strand '
              "(+/-/.), DISCARDING the other strand(s)' values entirely. "
              'This is appropriate for cross-region comparisons (strand '
              'identity is not consistent across different regions) but '
              'loses information within any single well-annotated locus. '
              'Set collapse_strand=False (the default) to see all strands.')
        # UNCONDITIONAL warning whenever collapsing is used, regardless of
        # whether the caller passed collapse_strand=True explicitly or (in
        # principle, if ever re-added) it was chosen automatically - the
        # point is that this lossy step is NEVER silent.

    if verbose:
        print(f'[plot_modality_comparison] modality={modality} | '
              f'facet_by={facet_by} | collapse_strand={collapse_strand} | '
              f'log_scale={log_scale}')

    if collapse_strand:
        modality_rows = collapse_strand_for_comparison(modality_rows)
        if verbose:
            print(f'  strand collapsed: {len(modality_rows)} row(s) remain '
                  '(one per region/track, at most).')

    if modality == 'CHIP_TF':
        modality_rows = select_top_tracks(
            modality_rows, track_label_col='transcription_factor',
            top_n=top_n_tf, explicit_labels=explicit_tf_list, verbose=verbose,
        )

    # ── work out the facet list ─────────────────────────────────────────────
    if facet_by is not None and facet_by in modality_rows.columns:
        facet_values = sorted(modality_rows[facet_by].dropna().unique().tolist())
    else:
        facet_values = [None]
        # A single "facet" representing the whole modality in one panel.

    n_facets = len(facet_values)

    fig, axes = plt.subplots(
        1, n_facets,
        figsize=(fig_width_per_facet * n_facets, fig_height),
        squeeze=False,
        # squeeze=False: ALWAYS returns a 2-D array of axes, even for
        # n_facets == 1 - avoids a separate code path for the single-panel
        # case below.
    )
    axes = axes[0]
    # Flatten the (1, n_facets) array to a plain 1-D list of axes.

    region_sets_present = sorted(modality_rows[region_set_col].dropna().unique().tolist())

    if region_set_colors is None:
        region_set_colors = {
            rs: DEFAULT_REGION_SET_PALETTE[i % len(DEFAULT_REGION_SET_PALETTE)]
            for i, rs in enumerate(region_sets_present)
        }
        # % (modulo): cycles the palette if there are more region sets than
        # palette entries, rather than raising or leaving some uncoloured.

    for ax, facet_value in zip(axes, facet_values):
        if facet_value is not None:
            facet_rows = modality_rows[modality_rows[facet_by] == facet_value]
        else:
            facet_rows = modality_rows

        box_data = [
            facet_rows.loc[facet_rows[region_set_col] == rs, 'selected_value'].dropna().to_numpy()
            for rs in region_sets_present
        ]
        # One array of values per region set, in the SAME order as
        # region_sets_present, so box position <-> region-set identity is
        # consistent across every facet in this figure.

        box_colors = [region_set_colors[rs] for rs in region_sets_present]

        bplot = ax.boxplot(
            box_data, patch_artist=True,
            # patch_artist=True: lets each box be filled with its own colour
            # (matplotlib's boxplot does not fill boxes by default).
            labels=region_sets_present,
            showfliers=not show_points,
            # If points are being overlaid individually below, suppress the
            # boxplot's own outlier markers to avoid double-drawing them.
            zorder=4,
            # EXPLICIT, HIGH zorder: without this, matplotlib's default
            # boxplot zorder (~2) sits BELOW the scatter overlay's zorder=3
            # below, so a dense point cloud (e.g. skewed data like DNASE,
            # where most values cluster near 0) visually paints OVER the
            # box/whiskers/median line, hiding them completely even though
            # they are correctly drawn underneath. 4 guarantees the box
            # outline is always the TOP-MOST layer.
        )
        for patch, color in zip(bplot['boxes'], box_colors):
            patch.set_facecolor(mcolors.to_rgba(color, alpha=0.5))
            # WHY to_rgba(..., alpha=0.5) INSTEAD OF patch.set_alpha(0.5):
            # Patch.set_alpha() fades the ENTIRE artist - fill AND edge line
            # together - which made the box outline nearly invisible
            # (especially for dark fill colours like blue, where a
            # half-transparent black edge blends straight into the fill).
            # Baking the alpha into the FACECOLOR only, via an RGBA tuple,
            # keeps the fill translucent while leaving the edge (set
            # explicitly below) fully opaque and clearly visible.
            patch.set_edgecolor('black')
            patch.set_linewidth(1.4)
            # An explicit, solid, reasonably thick edge - not left to
            # whatever faded default resulted from the alpha bug above.
        for element_name in ('whiskers', 'caps', 'medians'):
            for line in bplot[element_name]:
                line.set_zorder(5)
                # One level ABOVE the box patches themselves (zorder=4), so
                # the median line and whisker caps are never obscured by the
                # box's own fill colour either.
                line.set_linewidth(1.6)
                # Thickened slightly so the median line is clearly visible
                # against a busy point cloud, rather than a thin default
                # line that is easy to lose visually even once un-hidden.
        for line in bplot['medians']:
            line.set_color('black')
            line.set_linewidth(2.0)
            # Median specifically forced to solid black and made slightly
            # thicker than whiskers/caps - it is the single most important
            # summary line in the box, and needs to read clearly regardless
            # of which region-set colour the box itself is filled with.

        if show_points:
            rng = np.random.default_rng(seed=0)
            # Fixed seed: jitter position is reproducible across re-plots of
            # the SAME data, so a figure is not visually different every
            # time it happens to be regenerated.
            for i, values in enumerate(box_data):
                jitter = rng.uniform(-0.08, 0.08, size=len(values))
                ax.scatter(
                    np.full(len(values), i + 1) + jitter, values,
                    color=box_colors[i], edgecolor='black', linewidth=0.3,
                    s=12, alpha=0.7, zorder=3,
                )

        title = str(facet_value) if facet_value is not None else modality
        if facet_by == 'histone_mark' and facet_value is not None:
            mark_color = HISTONE_COLORS.get(str(facet_value).upper(), DEFAULT_HISTONE_COLOR)
            ax.set_title(title, color=mark_color, fontweight='bold')
            # Title coloured using ag_plots' own HISTONE_COLORS - the visual
            # consistency link with earlier per-region figures.
        else:
            ax.set_title(title, fontweight='bold')

        ax.set_xticklabels(region_sets_present, rotation=30, ha='right')

        if log_scale:
            ax.set_yscale('log')

        ax.grid(axis='y', alpha=0.3)

    # y-axis label: state WHICH statistic is being shown - critical, since
    # different facets (histone marks) may show DIFFERENT statistics.
    stat_names_shown = sorted(modality_rows['selected_value_stat'].dropna().unique().tolist())
    ylabel = f"{modality} signal ({', '.join(stat_names_shown)})"
    axes[0].set_ylabel(ylabel)

    fig.suptitle(f'{modality}: comparison across region set(s)', fontweight='bold')
    fig.tight_layout()

    if verbose:
        print(f'  statistic(s) shown: {stat_names_shown}')
        print(f'  region set(s): {region_sets_present}')
        print(f"  underlying values are in the 'selected_value' column of "
              'the (strand-collapsed / top-TF-filtered, if applicable) '
              'table this function built internally. To run your OWN '
              'statistical test (e.g. Mann-Whitney U between two region '
              'sets), reproduce that table yourself with '
              'collapse_strand_for_comparison() / select_top_tracks() as '
              'needed, then compare the region_set groups\' '
              "'selected_value' columns directly - this function does not "
              'compute or display p-values itself.')

    plt.close(fig)
    # WHY THIS IS NEEDED: Jupyter's inline matplotlib backend auto-displays
    # every figure created during a cell's execution once that cell
    # finishes - completely separately from Jupyter's own auto-display of
    # the LAST expression in a cell (which, here, is this function's
    # returned fig). Without plt.close(), BOTH mechanisms fire: the figure
    # appears once from the inline backend's own end-of-cell sweep, and a
    # second time from Jupyter re-displaying the returned object's repr -
    # hence the same figure appearing twice. plt.close(fig) removes it from
    # matplotlib's list of "currently open figures" (so the inline backend's
    # sweep no longer picks it up), while the returned `fig` OBJECT itself
    # is untouched and still renders correctly when it IS explicitly
    # displayed (as the cell's return value, or via display(fig)).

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
