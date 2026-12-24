# alphagenome-region-analysis

This pipeline takes a set of genomic regions and returns AlphaGenome predictions for them,
trimmed back to the regions you asked about and reduced to one row per region and track. It
is a set of Python modules plus a tutorial notebook, and it runs in a Jupyter environment.

## What it does

Eight modules, each with one job. The split is deliberate: you can redraw a figure without
re-predicting, and predict without drawing.

| module | job |
|---|---|
| `ag_ontology` | turns keywords into ontology CURIEs and output types, across AlphaGenome's 5,563 human tracks, and shows why each track matched |
| `ag_intervals` | expands your regions to the fixed input lengths AlphaGenome accepts, recording how much padding went on each side |
| `ag_predict` | runs the model and converts its `TrackData` objects into tidy rows with resolution-aware coordinates |
| `ag_subset` | trims the flanking context back off, so a 500 bp peak predicted inside a 16,384 bp window is summarised on its own 500 bp |
| `ag_summarize` | reduces to one row per region and track |
| `ag_plots` | draws per-region signal tracks |
| `ag_compare_plots` | draws one point per region, grouped into region sets, per modality |
| `ag_batch_predict` | chunks large runs, paces them under the rate limit, saves each chunk as it lands, and resumes without redoing finished work |

## Summary statistics are an analysis-time choice

Collapsing many positions into one number has no single right answer. A sharp promoter mark is
well described by its peak height; a broad gene-body mark is not. Earlier versions of this
workflow picked one up front, first `max` for everything and later a hardcoded per-modality
rule, and changing your mind meant re-running.

`ag_summarize` instead carries all of them: `max`, `min`, `mean`, `median`, `p90`, `sum` and
`auc`. You choose when you analyse, and you can check whether a result survives the choice.

`auc` is kept separate from `sum` on purpose. `sum` adds bin values, so its scale depends on
the track's resolution and two modalities predicted at different resolutions cannot be
compared. `auc` multiplies by bin width and is resolution-independent.

## How we use it

The pipeline produces per-region values. What those values mean depends entirely on what you
compare them against, and that comparison is not built in. The workflow we use in our own
projects has two parts.

**Covariate-matched background regions.** Comparing a set of differential peaks against random
genome tells you mostly that peaks differ from non-peaks. We instead build a background set
matched to the focal set on accessibility, GC content, element class and distance to the
nearest transcription start site, then run both through this pipeline together and compare
them. The matching is done by our own scripts outside this repository; the pipeline only needs
the two region sets, tagged by a `region_set` column.

**Probability of superiority as the effect size.** We report rank-biserial correlation,
averaged over the candidate summary statistics, and read it as a probability: take one focal
region and one background region at random, and the focal region scores higher with probability
`(r + 1) / 2`. An effect of +0.23 means 61 times in 100. This is reported instead of a p-value,
because with thousands of regions almost everything is significant and the question worth
asking is how large the separation is, not whether it exists.

Averaging over statistics also acts as a stability check. In one of our analyses 83 of 88
ChIP track-direction pairs kept the same sign under all four candidate statistics, which is
what let us treat the ranking as something other than an artefact of the summary choice.

`ag_compare_plots` draws these comparisons but does not compute statistics or p-values, by
design. It tells you which column holds the underlying values so you can run your own test.

We have used this workflow with both AlphaGenome 1 and AlphaGenome 2.

## Quick start

`create_alpha_genome_juypter_lab.sh` sets up the environment. `ag_pipeline_tutorial.ipynb`
walks through the full path from keywords to figures.

Two example region files are included: `example_500_regions.csv` and `network_regions.csv`.

## Limits

An AlphaGenome API key is required, and large runs are paced against its rate limit.

Human tracks only, as shipped.

Region sets and matched backgrounds are inputs you supply. This repository does not build
them.

## Credit

Built on Google DeepMind's AlphaGenome. Please cite it.
