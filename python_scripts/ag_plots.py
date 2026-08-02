"""
================================================================================
MODULE : ag_plots.py
PURPOSE: Draw AlphaGenome predictions. Plotting ONLY — this module never calls
         the model.

WHY THIS MODULE EXISTS, AND WHAT CHANGED:
    The earlier plot_chromatin_analysis() fused four jobs into one function:
    resolve ontology terms, build an interval, run predictions, and draw. That
    made it impossible to redraw a figure without re-predicting, and impossible
    to predict without drawing.

    Here the split is strict:
        ag_ontology  -> which tracks
        ag_intervals -> which window
        ag_predict   -> run the model
        ag_plots     -> draw an Output that already exists

    Every function below takes an Output object (or the pieces of one) and
    returns a matplotlib Figure. Nothing here spends API quota, so figures can
    be restyled and redrawn freely.

WHAT WAS KEPT UNCHANGED FROM THE ORIGINAL:
    - plot_components.Tracks for signal panels, TranscriptAnnotation for genes.
    - The histone colour scheme, and sorting histone tracks by mark so related
      marks sit together.
    - IntervalAnnotation highlighting the user's original region inside the
      larger prediction window.
    - Filtering CHIP_TF tracks to the top decile by peak height, so a panel of
      ~100 mostly-flat TF tracks is reduced to the informative ones.
    - plt.ioff()/plt.ion() around figure creation, so figures are returned
      rather than auto-displayed in a notebook.

INPUTS :
    - dna_output.Output from ag_predict
    - optionally a window record from ag_intervals (to highlight the original
      region) and a transcript extractor (to draw gene models)

OUTPUTS:
    - matplotlib Figure objects, returned and not displayed

TOOLS  : alphagenome, matplotlib, numpy, pandas

USAGE  :
    import sys
    sys.path.append('python_scripts')
    import ag_plots as agpl

    tx  = agpl.load_transcripts()                  # cached; large download once
    fig = agpl.plot_modality(out, 'CHIP_HISTONE', window=win, transcripts=tx)
    figs = agpl.plot_all_modalities(out, window=win, transcripts=tx)
    agpl.save_figures(figs, 'figures/peak1')

NOTES  :
    - Variant and per-gene analyses are deliberately absent: both PREDICT
      rather than draw, so they belong with ag_predict if wanted.
    - plot_components.Tracks RAISES ValueError when given more tracks than
      max_num_tracks (50 by default) — it does NOT truncate. These functions
      therefore apply the cap themselves, keeping the highest-signal tracks and
      reporting the reduction, so a modality returning many tracks produces a
      reduced figure instead of no figure at all.
================================================================================
"""

# ── IMPORTS ───────────────────────────────────────────────────────────────────

from __future__ import annotations
# Lazily-evaluated type hints; no runtime effect.

from pathlib import Path
# Path: building figure output paths.

from typing import Any, Dict, List, Optional, Sequence, Union
# Typing helpers documenting the signatures below. No runtime effect.

import matplotlib.pyplot as plt
# pyplot: only for interactive-mode control and figure closing. All actual
# drawing is delegated to alphagenome's plot_components.

import numpy as np
# numpy: percentile threshold for the TF filter.

import pandas as pd
# pandas: reading the GENCODE annotation feather file.

from alphagenome.data import gene_annotation, genome, transcript
# gene_annotation / transcript: build the gene models drawn under the tracks.

from alphagenome.models import dna_client, dna_output
# dna_output: OutputType enum, used to address modalities in an Output.

from alphagenome.visualization import plot_components
# plot_components: the library's plotting primitives. Reused rather than
# reimplemented, so figures match AlphaGenome's own documentation.


# ── MODULE-LEVEL CONSTANTS ────────────────────────────────────────────────────

HISTONE_COLORS: Dict[str, str] = {
    'H3K27AC': '#e41a1c',   # active enhancers.
    'H3K36ME3': '#ff7f00',  # gene bodies (transcribed regions).
    'H3K4ME1': '#377eb8',   # enhancers, primed or active.
    'H3K4ME3': '#984ea3',   # active promoters.
    'H3K9AC': '#4daf4a',    # active chromatin.
    'H3K27ME3': '#ffc0cb',  # polycomb-repressed chromatin.
    'H3K9ME3': '#8B4513',   # constitutive heterochromatin.
}
# Colour per histone mark, carried over unchanged from the original pipeline so
# figures remain visually comparable with earlier ones.
#
# KEYS ARE UPPERCASE:
#   Metadata spells marks as 'H3K27ac'; earlier code sometimes wrote 'H3K27AC'.
#   The lookup upper-cases the mark once before matching, rather than listing
#   both spellings, which is how that inconsistency spread previously.

DEFAULT_HISTONE_COLOR = '#000000'
# Colour for any mark absent from HISTONE_COLORS. Black, so an unrecognised
# mark is visible rather than silently sharing another mark's colour.

GTF_URLS: Dict[Any, str] = {
    dna_client.Organism.HOMO_SAPIENS: (
        'https://storage.googleapis.com/alphagenome/reference/gencode/'
        'hg38/gencode.v46.annotation.gtf.gz.feather'
    ),
    dna_client.Organism.MUS_MUSCULUS: (
        'https://storage.googleapis.com/alphagenome/reference/gencode/'
        'mm39/gencode.vM33.annotation.gtf.gz.feather'
    ),
}
# GENCODE annotation used to draw gene models. These are the same URLs the
# original code used.

_TRANSCRIPT_CACHE: Dict[Any, Dict[str, Any]] = {}
# Module-level cache of loaded transcript extractors, keyed by organism.
#
# WHY THIS IS CACHED SEPARATELY FROM PLOTTING:
#   The annotation file is a large download and takes seconds to parse. The
#   original code fetched and filtered it INSIDE the plotting function, so every
#   figure paid that cost again. Loading it once per session and passing the
#   extractor in makes redrawing essentially free.

DEFAULT_YLABEL_TEMPLATES: Dict[str, str] = {
    'ATAC': 'ATAC: {biosample_name}\n{name}',
    'DNASE': 'DNASE: {biosample_name}\n{name}',
    'CHIP_HISTONE': 'HISTONE: {biosample_name}\n{histone_mark}',
    'CHIP_TF': 'TF: {biosample_name}\n{transcription_factor}',
    'RNA_SEQ': 'RNA-seq: {biosample_name}\n{name} ({strand})',
    'CAGE': 'CAGE: {biosample_name}\n{name} ({strand})',
    'PROCAP': 'PRO-cap: {biosample_name}\n{name} ({strand})',
}
# Panel label per modality.
#
# WHY RNA_SEQ / CAGE / PROCAP INCLUDE {strand}:
#   Those modalities return several tracks sharing one name, differing only by
#   strand. Without {strand} in the label, two or three panels appear with
#   identical titles and no way to tell them apart. This also matches the
#   grouping fix in ag_summarize, where strand is a required key.

TF_TOP_PERCENTILE = 90
# Keep CHIP_TF tracks whose peak height is at or above this percentile.
# Carried over from the original. A typical request returns many TF tracks that
# are flat across the window; plotting all of them buries the few that are not.


# ── FUNCTION 1: load_transcripts ──────────────────────────────────────────────

def load_transcripts(
    organism=dna_client.Organism.HOMO_SAPIENS,
    transcript_support_levels: Sequence[str] = ('1',),
    use_cache: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : load_transcripts
      purpose   : Download and filter the GENCODE annotation once, returning
                  transcript extractors for gene-model panels.
      param 1   : organism — dna_client.Organism.
      param 2   : transcript_support_levels — sequence of str — TSL values to
                  keep. ('1',) keeps only the best-supported transcripts, as in
                  the original code.
      param 3   : use_cache — bool — reuse a previously loaded annotation.
      param 4   : verbose — bool — report progress; the download is slow enough
                  that silence looks like a hang.
      returns   : dict with keys 'extractor' (all filtered transcripts),
                  'longest_extractor' (one transcript per gene) and 'gtf'
                  (the filtered annotation table).
      assumes   : network access to storage.googleapis.com on first call.
    ───────────────────────────────────────────────────────────────────────────

    WHY TWO EXTRACTORS:
        'longest_extractor' draws one model per gene, which is what you want
        under a signal panel — readable, and enough to see where genes are.
        'extractor' keeps every filtered transcript, for when isoform structure
        matters. The original code built both and used them for exactly this.
    """

    if use_cache and organism in _TRANSCRIPT_CACHE:
        return _TRANSCRIPT_CACHE[organism]
        # Return the cached extractors. Not copied: extractors are read-only in
        # use, and copying them would defeat the purpose of caching.

    if organism not in GTF_URLS:
        raise KeyError(
            f'No GENCODE URL known for organism {organism}. '
            f'Known: {list(GTF_URLS)}'
        )

    if verbose:
        print(f'[load_transcripts] downloading GENCODE annotation for {organism} '
              '(large file; first call only)...')

    gtf_tbl = pd.read_feather(GTF_URLS[organism])
    # The full annotation, as a feather table.

    gtf_tbl = gene_annotation.filter_transcript_support_level(
        gene_annotation.filter_protein_coding(gtf_tbl),
        list(transcript_support_levels),
    )
    # Two filters, in the order the original code applied them: protein-coding
    # genes only, then well-supported transcripts only. Together these reduce a
    # very dense annotation to something legible under a signal track.

    extractor = transcript.TranscriptExtractor(gtf_tbl)
    # Extracts every retained transcript overlapping a given interval.

    gtf_longest = gene_annotation.filter_to_longest_transcript(gtf_tbl)
    # One representative transcript per gene: the longest.

    longest_extractor = transcript.TranscriptExtractor(gtf_longest)
    # Extracts one model per gene — the default for plotting.

    result = {
        'extractor': extractor,
        'longest_extractor': longest_extractor,
        'gtf': gtf_tbl,
    }

    if use_cache:
        _TRANSCRIPT_CACHE[organism] = result
        # Cached for the lifetime of the kernel.

    if verbose:
        print(f'[load_transcripts] ready: {len(gtf_tbl):,} transcript records '
              f'after filtering.')

    return result


# ── FUNCTION 2: build_region_annotation ───────────────────────────────────────

def build_region_annotation(
    window: Optional[Dict[str, Any]],
    color: str = 'red',
    alpha: float = 0.1,
    label: str = 'Original region',
) -> List[Any]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : build_region_annotation
      purpose   : Build the shaded annotation marking the user's ORIGINAL region
                  inside the larger prediction window.
      param 1   : window — window record from ag_intervals, or None.
      param 2   : color — str — shading colour.
      param 3   : alpha — float — shading transparency.
      param 4   : label — str — annotation label.
      returns   : list of annotations (empty if window is None).
      assumes   : window has 'chromosome', 'orig_start' and 'orig_end'.
    ───────────────────────────────────────────────────────────────────────────

    WHY THIS MATTERS MORE THAN IT LOOKS:
        A 500 bp peak is predicted inside a 16,384 bp window, so about 97% of
        every panel is flanking context. Without this shading it is genuinely
        difficult to see which part of the plot is the region under study, and
        easy to attribute a neighbouring peak to it.
    """

    if window is None:
        return []
        # No window supplied: draw no highlight rather than guessing one.

    required = ('chromosome', 'orig_start', 'orig_end')
    if not all(k in window for k in required):
        raise KeyError(
            f'window must contain {required} to highlight the original region.'
        )

    highlight_interval = genome.Interval(
        chromosome=str(window['chromosome']),
        start=int(window['orig_start']),
        end=int(window['orig_end']),
        name='Original_Region',
    )
    # The user's region, as an interval the plotting layer can shade.

    return [
        plot_components.IntervalAnnotation(
            [highlight_interval],
            colors=color,
            alpha=alpha,
            labels=[label],
        )
    ]


# ── FUNCTION 3: prepare_tracks_for_plot ───────────────────────────────────────

def prepare_tracks_for_plot(
    tdata,
    output_type_name: str,
    tf_percentile: Optional[float] = TF_TOP_PERCENTILE,
    sort_tracks: bool = True,
    max_tracks: Optional[int] = None,
    verbose: bool = False,
):
    """
    function contract ────────────────────────────────────────────────────────
      name      : prepare_tracks_for_plot
      purpose   : Order and, where necessary, reduce a TrackData so the
                  resulting panel is readable and small enough to draw.
      param 1   : tdata — TrackData — one modality's predictions.
      param 2   : output_type_name — str — e.g. 'CHIP_HISTONE'.
      param 3   : tf_percentile — float or None — for CHIP_TF, keep tracks whose
                  maximum is at or above this percentile. None disables the
                  filter and plots every TF track.
      param 4   : sort_tracks — bool — group related tracks adjacently.
      param 5   : max_tracks — int or None — hard cap on the number of tracks
                  returned. When exceeded, the highest-signal tracks are kept.
      param 6   : verbose — bool — report what was filtered or reordered.
      returns   : tuple (TrackData, track_colors) where track_colors is a list
                  of colour strings for histone panels and None otherwise.
      assumes   : tdata has .values and .metadata.
    ───────────────────────────────────────────────────────────────────────────

    THE THREE TRANSFORMATIONS, AND WHY EACH IS APPLIED:

      TF FILTERING. A CHIP_TF request commonly returns many tracks that are flat
      across the window. Keeping the top decile by peak height leaves the panels
      that carry signal. This is a DISPLAY choice only: it never affects any
      summary computed by ag_summarize.

      TRACK CAP. plot_components.Tracks RAISES ValueError when it is given more
      tracks than max_num_tracks — it does not truncate. Applying the cap here,
      by keeping the highest-signal tracks, converts what would be a fatal error
      into an explicit, reported reduction. Keeping the strongest tracks (rather
      than an arbitrary first N) means the panel shows the signal that exists.

      SORTING. Applied LAST, after any reduction, so the tracks that survive are
      still grouped sensibly. Histone tracks are ordered by mark so all H3K27ac
      panels sit together. Stranded modalities (RNA_SEQ, CAGE, PROCAP) are
      ordered by name then strand, so the +/-/. panels of one assay are adjacent
      rather than scattered.
    """

    metadata = tdata.metadata
    # Track metadata; the ordering below is expressed as an index permutation.

    if len(metadata) == 0:
        return tdata, None
        # No tracks to prepare.

    working = tdata
    # Reassigned as filters and reorderings are applied.

    if output_type_name == 'CHIP_TF' and tf_percentile is not None:
        max_per_track = working.values.max(axis=0)
        # Peak height of each track across the whole window.

        threshold = np.percentile(max_per_track, tf_percentile)
        # The cut-off. Computed from this window's own tracks, so it adapts to
        # how much signal is present rather than using a fixed absolute value.

        keep_mask = max_per_track >= threshold
        # Tracks at or above the threshold.

        if keep_mask.any():
            working = working.filter_tracks(keep_mask)
            if verbose:
                print(
                    f'[prepare_tracks_for_plot] CHIP_TF: kept '
                    f'{int(keep_mask.sum())}/{len(keep_mask)} tracks at or above '
                    f'the {tf_percentile:g}th percentile of peak height.'
                )
        metadata = working.metadata
        # Refresh after filtering; the steps below use the filtered metadata.

    if max_tracks is not None and len(metadata) > max_tracks:
        # THE CAP. Without this, plot_components.Tracks raises and no figure is
        # produced at all.
        max_per_track = working.values.max(axis=0)
        # Rank tracks by peak height.

        top_positions = np.argsort(max_per_track)[::-1][:max_tracks]
        # argsort ascending, reversed to descending, then the first max_tracks.

        keep_positions = np.sort(top_positions)
        # np.sort restores the original track order among the survivors, so the
        # reduction itself does not reorder anything; sorting below is what
        # decides the final order.
        #
        # POSITIONS, NOT INDEX LABELS: select_tracks_by_index() indexes into the
        # values array positionally. Passing metadata.index labels works only
        # while that index happens to be a contiguous 0..n-1 range, and breaks
        # as soon as any earlier step has subset the tracks.

        working = working.select_tracks_by_index(keep_positions)
        metadata = working.metadata

        if verbose:
            print(
                f'[prepare_tracks_for_plot] {output_type_name}: reduced to the '
                f'{max_tracks} highest-signal tracks of {len(max_per_track)} '
                '(display cap).'
            )

    if sort_tracks and len(metadata) > 1:

        positional_meta = metadata.reset_index(drop=True)
        # Re-index to a contiguous 0..n-1 range FIRST, so that .index values are
        # positions into the current values array rather than labels inherited
        # from before any earlier subsetting. select_tracks_by_index() indexes
        # positionally, so passing stale labels raises IndexError.

        if output_type_name == 'CHIP_HISTONE' and 'histone_mark' in positional_meta.columns:
            order_positions = positional_meta.sort_values('histone_mark').index.to_numpy()
            # Group marks together, as the original code did.

        elif output_type_name in ('RNA_SEQ', 'CAGE', 'PROCAP') and \
                {'name', 'strand'} <= set(positional_meta.columns):
            order_positions = positional_meta.sort_values(
                ['name', 'strand']
            ).index.to_numpy()
            # Keep the +/-/. tracks of one assay adjacent. Without this the
            # strands of a single assay can appear in separate parts of the
            # figure, which invites reading them as unrelated tracks.

        elif 'name' in positional_meta.columns:
            order_positions = positional_meta.sort_values('name').index.to_numpy()
            # Any other modality: alphabetical by track name, for determinism.

        else:
            order_positions = positional_meta.index.to_numpy()
            # Nothing to sort on; leave the order as returned.

        working = working.select_tracks_by_index(order_positions)
        # Apply the permutation.
        metadata = working.metadata

    track_colors = None
    # Only histone panels get explicit per-track colours.

    if output_type_name == 'CHIP_HISTONE' and 'histone_mark' in metadata.columns:
        track_colors = [
            HISTONE_COLORS.get(str(mark).upper(), DEFAULT_HISTONE_COLOR)
            for mark in metadata['histone_mark']
        ]
        # .upper() once here, so 'H3K27ac' and 'H3K27AC' both resolve.

    return working, track_colors


# ── FUNCTION 4: plot_modality ─────────────────────────────────────────────────

def plot_modality(
    output,
    output_type: Union[str, Any],
    window: Optional[Dict[str, Any]] = None,
    transcripts: Optional[Dict[str, Any]] = None,
    interval: Optional[genome.Interval] = None,
    title: Optional[str] = None,
    ylabel_template: Optional[str] = None,
    filled: bool = True,
    max_num_tracks: int = 50,
    tf_percentile: Optional[float] = TF_TOP_PERCENTILE,
    sort_tracks: bool = True,
    highlight_color: str = 'red',
    highlight_alpha: float = 0.1,
    fig_width: int = 20,
    fig_height_scale: float = 1.0,
    verbose: bool = True,
):
    """
    function contract ────────────────────────────────────────────────────────
      name      : plot_modality
      purpose   : Draw ONE modality of an existing prediction as a stack of
                  signal panels, with optional gene models and a highlight over
                  the user's original region.
      param 1   : output — dna_output.Output — an existing prediction.
      param 2   : output_type — str or OutputType — modality to draw.
      param 3   : window — window record from ag_intervals, or None. Supplies
                  the original-region highlight.
      param 4   : transcripts — dict from load_transcripts(), or None. Without
                  it, no gene-model panel is drawn.
      param 5   : interval — genome.Interval or None — x-axis extent. Defaults
                  to the TrackData's own interval.
      param 6   : title — str or None — figure title.
      param 7   : ylabel_template — str or None — panel label template.
                  Defaults to the modality's entry in DEFAULT_YLABEL_TEMPLATES.
      param 8   : filled — bool — fill under the signal traces.
      param 9   : max_num_tracks — int — panel cap; a warning is issued when
                  more tracks are present than can be drawn.
      param 10  : tf_percentile — float or None — CHIP_TF display filter.
      param 11  : sort_tracks — bool — group related tracks adjacently.
      param 12  : highlight_color / highlight_alpha — original-region shading.
      param 13  : fig_width / fig_height_scale — figure geometry.
      param 14  : verbose — bool — report what was drawn.
      returns   : matplotlib Figure, or None if the modality has no tracks.
      assumes   : `output` already exists; nothing here calls the model.
    ───────────────────────────────────────────────────────────────────────────

    RETURNS None RATHER THAN RAISING WHEN A MODALITY IS EMPTY:
        A request can legitimately return zero tracks for a modality — ATAC does
        this for some ontology terms. That is a fact about the data, not an
        error, so the caller gets None and a message rather than an exception.
    """

    if isinstance(output_type, str):
        output_type_enum = getattr(dna_output.OutputType, output_type.upper(), None)
        if output_type_enum is None:
            raise ValueError(
                f"Unknown output type '{output_type}'. Known: "
                f'{[m.name for m in dna_output.OutputType]}'
            )
    else:
        output_type_enum = output_type
        # Already an enum member.

    output_type_name = output_type_enum.name
    # Plain name, used for template lookup and messages.

    tdata = output.get(output_type_enum)
    # Output.get() returns the TrackData for this modality, or None.

    if tdata is None or len(getattr(tdata, 'metadata', [])) == 0:
        if verbose:
            print(f'[plot_modality] {output_type_name}: no tracks returned; '
                  'nothing to draw.')
        return None

    if getattr(tdata.values, 'ndim', 0) != 2:
        if verbose:
            print(f'[plot_modality] {output_type_name}: values are not a '
                  '(position x track) matrix; use a dedicated plot type '
                  '(e.g. Sashimi for splice junctions).')
        return None
        # CONTACT_MAPS and SPLICE_JUNCTIONS need different components; refuse
        # explicitly rather than producing a broken panel.

    n_tracks_available = len(tdata.metadata)
    # Track count BEFORE any display filtering, for the message below.

    plot_tdata, track_colors = prepare_tracks_for_plot(
        tdata=tdata,
        output_type_name=output_type_name,
        tf_percentile=tf_percentile,
        sort_tracks=sort_tracks,
        max_tracks=max_num_tracks,
        # The cap is applied HERE, not left to plot_components.Tracks, because
        # Tracks raises ValueError when given too many tracks rather than
        # truncating. Capping here turns a fatal error into a reported
        # reduction.
        verbose=verbose,
    )

    n_tracks = len(plot_tdata.metadata)
    if n_tracks < n_tracks_available and verbose:
        print(
            f'[plot_modality] NOTE {output_type_name}: showing {n_tracks} of '
            f'{n_tracks_available} tracks. Raise max_num_tracks to see more, '
            'or narrow the ontology terms.'
        )

    if interval is None:
        interval = plot_tdata.interval
        # Draw the full predicted window by default, which is what makes the
        # flanking context visible.

    if ylabel_template is None:
        ylabel_template = DEFAULT_YLABEL_TEMPLATES.get(
            output_type_name, '{name}:{strand}'
        )
        # Fall back to the library's own default for unlisted modalities.

    components: List[Any] = []
    # Assembled top to bottom.

    if transcripts is not None:
        gene_models = transcripts['longest_extractor'].extract(interval)
        # One model per gene overlapping the drawn interval.
        if len(gene_models) > 0:
            components.append(plot_components.TranscriptAnnotation(gene_models))
            # Gene models first, so they sit above the signal panels.

    components.append(
        plot_components.Tracks(
            tdata=plot_tdata,
            ylabel_template=ylabel_template,
            filled=filled,
            track_colors=track_colors,
            max_num_tracks=max(n_tracks, 1),
            # Exactly the number of tracks being passed. The cap has already
            # been enforced above, so this can never trip Tracks' own limit.
        )
    )
    # The signal panels themselves.

    annotations = build_region_annotation(
        window=window,
        color=highlight_color,
        alpha=highlight_alpha,
    )
    # Shading over the user's original region, if a window was supplied.

    if title is None:
        region_label = window['region_id'] if window and 'region_id' in window else ''
        title = f'{region_label} — {output_type_name}'.strip(' —')
        # A default title naming the region and modality, so a saved figure is
        # identifiable without its filename.

    plt.ioff()
    # Suppress automatic display, so the figure is returned rather than shown.
    # The original code did the same. Without it, a loop over modalities dumps
    # every figure into the notebook immediately.
    try:
        fig = plot_components.plot(
            components,
            interval=interval,
            annotations=annotations if annotations else None,
            title=title,
            despine_keep_bottom=True,
            fig_width=fig_width,
            fig_height_scale=fig_height_scale,
        )
    finally:
        plt.ion()
        # Restored in a finally block so an exception during plotting cannot
        # leave the notebook with interactive mode switched off.

    if verbose:
        print(f'[plot_modality] {output_type_name}: drew '
              f'{min(n_tracks, max_num_tracks)} track panel(s).')

    return fig


# ── FUNCTION 5: plot_all_modalities ───────────────────────────────────────────

def plot_all_modalities(
    output,
    window: Optional[Dict[str, Any]] = None,
    transcripts: Optional[Dict[str, Any]] = None,
    output_types: Optional[Sequence[Any]] = None,
    verbose: bool = True,
    **plot_kwargs,
) -> Dict[str, Any]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : plot_all_modalities
      purpose   : Draw one figure per populated modality of a prediction.
      param 1   : output — dna_output.Output.
      param 2   : window — window record from ag_intervals, or None.
      param 3   : transcripts — dict from load_transcripts(), or None.
      param 4   : output_types — sequence of OutputType or str, or None for all.
      param 5   : verbose — bool — report progress.
      param 6+  : **plot_kwargs — forwarded to plot_modality().
      returns   : dict mapping modality name -> Figure, for modalities that
                  produced one.
    ───────────────────────────────────────────────────────────────────────────

    Modalities returning no tracks are omitted from the result rather than
    mapped to None, so `for name, fig in figs.items()` never yields a null
    figure.
    """

    if output_types is None:
        output_types = list(dna_output.OutputType)
        # Try everything; empty modalities are skipped below.

    figures: Dict[str, Any] = {}
    # modality name -> Figure.

    for output_type in output_types:
        name = output_type if isinstance(output_type, str) else output_type.name
        # Normalise for use as a dict key and in messages.

        fig = plot_modality(
            output=output,
            output_type=output_type,
            window=window,
            transcripts=transcripts,
            verbose=verbose,
            **plot_kwargs,
        )

        if fig is not None:
            figures[name.upper()] = fig
            # Only successful figures are stored.

    if verbose:
        print(f'[plot_all_modalities] {len(figures)} figure(s): '
              f'{sorted(figures)}')

    return figures


# ── FUNCTION 6: plot_region_overview ──────────────────────────────────────────

def plot_region_overview(
    output,
    window: Optional[Dict[str, Any]] = None,
    transcripts: Optional[Dict[str, Any]] = None,
    output_types: Optional[Sequence[Any]] = None,
    interval: Optional[genome.Interval] = None,
    title: Optional[str] = None,
    filled: bool = True,
    max_num_tracks_per_modality: int = 10,
    tf_percentile: Optional[float] = TF_TOP_PERCENTILE,
    highlight_color: str = 'red',
    highlight_alpha: float = 0.1,
    fig_width: int = 20,
    fig_height_scale: float = 1.0,
    verbose: bool = True,
):
    """
    function contract ────────────────────────────────────────────────────────
      name      : plot_region_overview
      purpose   : Draw ALL modalities stacked in ONE figure, sharing a single
                  x-axis, so signals can be compared position by position.
      param 1   : output — dna_output.Output.
      param 2   : window — window record from ag_intervals, or None.
      param 3   : transcripts — dict from load_transcripts(), or None.
      param 4   : output_types — sequence of OutputType or str, or None for the
                  six chromatin modalities in a sensible reading order.
      param 5   : interval — genome.Interval or None — x-axis extent.
      param 6   : title — str or None.
      param 7   : filled — bool — fill under the traces.
      param 8   : max_num_tracks_per_modality — int — per-modality panel cap.
                  Lower than in plot_modality() because every modality shares
                  one figure here.
      param 9   : tf_percentile — float or None — CHIP_TF display filter.
      param 10  : highlight_color / highlight_alpha — original-region shading.
      param 11  : fig_width / fig_height_scale — figure geometry.
      param 12  : verbose — bool — report what was drawn.
      returns   : matplotlib Figure, or None if no modality had tracks.
    ───────────────────────────────────────────────────────────────────────────

    WHY A SINGLE SHARED AXIS IS WORTH A SEPARATE FUNCTION:
        Per-modality figures answer "what does the histone signal look like".
        This one answers "does the accessibility peak coincide with the H3K27ac
        peak", which is usually the actual question and cannot be read reliably
        from two figures side by side.

    KEEP max_num_tracks_per_modality SMALL:
        With six modalities and 22 ontology terms the total panel count runs
        into the hundreds and the figure becomes unreadable. The default of 10
        per modality is a deliberate compromise; raise it only after narrowing
        the terms.
    """

    if output_types is None:
        output_types = [
            dna_output.OutputType.ATAC,
            dna_output.OutputType.DNASE,
            dna_output.OutputType.CHIP_HISTONE,
            dna_output.OutputType.CHIP_TF,
            dna_output.OutputType.CAGE,
            dna_output.OutputType.RNA_SEQ,
        ]
        # Reading order from chromatin state down to transcription: openness,
        # then modification, then binding, then initiation, then output.

    components: List[Any] = []
    # Assembled top to bottom in the order given.

    drawn: List[str] = []
    # Modality names that contributed a panel, for the summary message.

    resolved_interval = interval
    # Determined from the first populated modality if not supplied.

    for output_type in output_types:

        if isinstance(output_type, str):
            output_type = getattr(dna_output.OutputType, output_type.upper())

        tdata = output.get(output_type)

        if tdata is None or len(getattr(tdata, 'metadata', [])) == 0:
            continue
            # Modality absent or empty; skip silently here, since the summary
            # below reports what was actually drawn.

        if getattr(tdata.values, 'ndim', 0) != 2:
            continue
            # Not a (position x track) matrix; needs a different component type.

        if resolved_interval is None:
            resolved_interval = tdata.interval
            # Use the first populated modality's interval as the x-axis extent.

        n_available = len(tdata.metadata)
        # Track count before display reduction, for the summary message.

        plot_tdata, track_colors = prepare_tracks_for_plot(
            tdata=tdata,
            output_type_name=output_type.name,
            tf_percentile=tf_percentile,
            sort_tracks=True,
            max_tracks=max_num_tracks_per_modality,
            # Enforced here for the same reason as in plot_modality(): Tracks
            # raises rather than truncating, and an overview figure that fails
            # entirely because one modality returned 14 tracks is useless.
            verbose=False,
        )

        n_shown = len(plot_tdata.metadata)

        components.append(
            plot_components.Tracks(
                tdata=plot_tdata,
                ylabel_template=DEFAULT_YLABEL_TEMPLATES.get(
                    output_type.name, '{name}:{strand}'
                ),
                filled=filled,
                track_colors=track_colors,
                max_num_tracks=max(n_shown, 1),
                # Exactly what is being passed; the cap is already applied.
            )
        )

        drawn.append(
            f'{output_type.name}({n_shown}'
            + (f'/{n_available}' if n_shown < n_available else '')
            + ')'
        )
        # Records both what was drawn and what was available, so a reduced
        # overview is self-documenting.

    if len(components) == 0:
        if verbose:
            print('[plot_region_overview] no populated modalities; nothing to draw.')
        return None

    if transcripts is not None and resolved_interval is not None:
        gene_models = transcripts['longest_extractor'].extract(resolved_interval)
        if len(gene_models) > 0:
            components.insert(0, plot_components.TranscriptAnnotation(gene_models))
            # Inserted at the top so gene models head the stack.

    annotations = build_region_annotation(
        window=window,
        color=highlight_color,
        alpha=highlight_alpha,
    )

    if title is None:
        region_label = window['region_id'] if window and 'region_id' in window else ''
        title = f'{region_label} — all modalities'.strip(' —')

    plt.ioff()
    try:
        fig = plot_components.plot(
            components,
            interval=resolved_interval,
            annotations=annotations if annotations else None,
            title=title,
            despine_keep_bottom=True,
            fig_width=fig_width,
            fig_height_scale=fig_height_scale,
        )
    finally:
        plt.ion()

    if verbose:
        print(f'[plot_region_overview] drew {", ".join(drawn)}')

    return fig


# ── FUNCTION 7: save_figures ──────────────────────────────────────────────────

def save_figures(
    figures: Union[Dict[str, Any], Any],
    out_dir: Union[str, Path],
    formats: Sequence[str] = ('png',),
    dpi: int = 300,
    prefix: str = '',
    close_after: bool = False,
    verbose: bool = True,
) -> List[Path]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : save_figures
      purpose   : Write one or many figures to disk.
      param 1   : figures — dict of name -> Figure, or a single Figure.
      param 2   : out_dir — str or Path — destination directory, created if
                  absent.
      param 3   : formats — sequence of str — e.g. ('png', 'pdf').
      param 4   : dpi — int — resolution for raster formats.
      param 5   : prefix — str — prepended to each filename.
      param 6   : close_after — bool — close each figure after writing.
      param 7   : verbose — bool — list what was written.
      returns   : list of Paths written.
    ───────────────────────────────────────────────────────────────────────────

    SET close_after=True WHEN SAVING FIGURES IN A LOOP OVER MANY REGIONS:
        matplotlib keeps every open figure in memory. Producing figures for
        hundreds of regions without closing them exhausts memory and triggers
        the "More than 20 figures have been opened" warning.
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Create the destination so the caller does not have to.

    if not isinstance(figures, dict):
        figures = {'figure': figures}
        # Accept a single Figure for convenience.

    written: List[Path] = []
    # Paths actually written.

    for name, fig in figures.items():
        if fig is None:
            continue
            # Skip empty modalities defensively.

        for fmt in formats:
            path = out_dir / f'{prefix}{name}.{fmt}'
            fig.savefig(path, dpi=dpi, bbox_inches='tight')
            # bbox_inches='tight' trims surrounding whitespace, which matters
            # for the wide, short panels these figures produce.
            written.append(path)

        if close_after:
            plt.close(fig)
            # Release the figure's memory.

    if verbose:
        print(f'[save_figures] wrote {len(written)} file(s) to {out_dir}')

    return written


# ── RE-ENTRY STATE SUMMARY ────────────────────────────────────────────────────
# If you are returning to this module after an interruption, read this block.
#
# What this module produces:
#   - load_transcripts()        -> cached GENCODE extractors for gene models.
#   - build_region_annotation() -> shading over the user's original region.
#   - prepare_tracks_for_plot() -> track ordering + CHIP_TF display filter.
#   - plot_modality()           -> one figure for one modality.
#   - plot_all_modalities()     -> dict of modality name -> Figure.
#   - plot_region_overview()    -> all modalities in ONE shared-axis figure.
#   - save_figures()            -> write figures to disk.
#
# Key facts to remember:
#   1. This module NEVER calls the model. Every function takes an Output that
#      already exists, so figures can be redrawn without spending quota.
#   2. load_transcripts() downloads a large annotation file on first call and
#      caches it for the session. Pass its result into the plot functions.
#   3. The CHIP_TF top-decile filter is a DISPLAY choice only. It never affects
#      anything computed by ag_summarize.
#   4. plot_components.Tracks RAISES when given more than max_num_tracks
#      tracks. These functions cap the track count themselves (keeping the
#      highest-signal tracks) and report the reduction, so a busy modality
#      yields a reduced figure rather than an exception.
#   5. RNA_SEQ, CAGE and PROCAP labels include {strand} because those
#      modalities return several tracks sharing one name — the same fact that
#      makes 'strand' a required grouping key in ag_summarize.
# ──────────────────────────────────────────────────────────────────────────────
