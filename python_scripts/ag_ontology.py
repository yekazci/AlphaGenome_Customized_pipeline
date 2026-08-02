"""
================================================================================
MODULE : ag_ontology.py
PURPOSE: Find AlphaGenome output tracks by keyword, across all modalities, and
         turn the result into the two things the model actually needs:
         a list of ontology CURIEs and a list of OutputTypes.

WHY THIS MODULE EXISTS:
    AlphaGenome exposes thousands of output tracks (5,563 for human). Each track
    is described by a row of metadata: which assay produced it, which biosample
    it came from, which ontology term that biosample maps to, and so on. To ask
    the model for "all endothelial data" you must first translate that phrase
    into the ontology CURIEs the API accepts. This module does that translation
    and, just as importantly, shows you WHY each track matched so the selection
    can be audited rather than trusted blindly.

WHAT THE MODEL CAN AND CANNOT FILTER:
    dna_client.predict_interval() accepts only two filters:
        requested_outputs -> which modalities (OutputType enums)
        ontology_terms    -> which biosamples (CURIE strings)
    There is NO per-track filter. Selecting individual tracks is therefore a
    POST-prediction operation, performed on the returned TrackData.metadata.
    export_track_table() / load_track_selection() support exactly that workflow.

INPUTS :
    - an initialised dna_client model (only for get_output_metadata)
    - thereafter, plain pandas DataFrames

OUTPUTS:
    - a filtered metadata table of matching tracks, annotated with the terms and
      columns responsible for each match
    - lists of CURIEs / OutputTypes ready to pass to the prediction functions

TOOLS  : alphagenome >= 0.1.0, numpy, pandas

USAGE  :
    import sys
    sys.path.append('python_scripts')
    import ag_ontology as ago

    meta   = ago.get_output_metadata(dna_model)
    hits   = ago.search_tracks(meta, ['brain', 'endothelial', 'vascular'])
    curies = ago.get_ontology_terms(hits)
    otypes = ago.get_output_types(hits)

REPRODUCIBILITY:
    The default search columns are exactly the two the original
    search_tissue_ontologies() effectively used ('biosample_name',
    'ontology_curie'), so a default call reproduces earlier track counts. Every
    enhancement (wider columns, AND-matching, regex) is opt-in via an argument.
================================================================================
"""

# ── IMPORTS ───────────────────────────────────────────────────────────────────

from __future__ import annotations
# Lazily-evaluated type hints; no runtime effect, avoids import-order problems.

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
# Typing helpers used to document the signatures below. No runtime effect.

import numpy as np
# numpy: boolean mask arithmetic for the vectorised search.

import pandas as pd
# pandas: the metadata is a DataFrame and every function here operates on one.

from alphagenome.models import dna_client
# dna_client: provides the Organism enum used as the default organism argument.

from alphagenome.models import dna_output
# dna_output: provides the OutputType enum, which is what the `output_type`
# metadata column actually contains (enum members, NOT strings).


# ── MODULE-LEVEL CONSTANTS ────────────────────────────────────────────────────

DEFAULT_SEARCH_COLUMNS: Tuple[str, ...] = (
    'biosample_name',
    'ontology_curie',
)
# The columns searched unless the caller says otherwise.
#
# WHY THESE TWO, AND WHY THIS IS THE DEFAULT:
#   The original search_tissue_ontologies() nominally searched
#   ['biosample_name', 'ontology_curie', 'tissue', 'cell_type'], but filtered
#   that list down to columns that actually exist in the metadata. AlphaGenome's
#   metadata has no 'tissue' or 'cell_type' column, so the effective search was
#   always these two. Keeping them as the default means a plain call to
#   search_tracks() reproduces the earlier track counts exactly.

WIDE_SEARCH_COLUMNS: Tuple[str, ...] = DEFAULT_SEARCH_COLUMNS + (
    'Assay title',            # e.g. 'ATAC-seq', 'PRO-cap', 'total RNA-seq'.
    'biosample_type',         # e.g. 'primary_cell', 'cell_line', 'tissue'.
    'histone_mark',           # e.g. 'H3K27ac'; NaN for non-histone tracks.
    'transcription_factor',   # e.g. 'CTCF'; NaN for non-TF tracks.
    'gtex_tissue',            # GTEx tissue label; NaN for non-GTEx tracks.
)
# Opt-in wider search. Pass search_columns=ago.WIDE_SEARCH_COLUMNS to use it.
#
# WHEN THIS IS USEFUL:
#   Searching 'brain' against the default columns finds tracks whose BIOSAMPLE
#   is named brain-ish. Searching the wide set additionally finds GTEx brain
#   tissues and assay titles mentioning brain. Searching 'H3K27ac' only works
#   against the wide set, because the histone mark lives in its own column.
#
# WHY IT IS NOT THE DEFAULT:
#   It changes the result of an existing search, which would break comparison
#   against previous runs. Enhancements must be opt-in.

_METADATA_CACHE: Dict[Any, pd.DataFrame] = {}
# Module-level cache of fetched metadata, keyed by organism.
#
# WHY CACHE:
#   dna_model.output_metadata() is a network round-trip to the AlphaGenome
#   server. The metadata is static for a given model version, so refetching it
#   on every search wastes time and quota. The cache lives for the lifetime of
#   the Python process (i.e. the notebook kernel).


# ── FUNCTION 1: get_output_metadata ───────────────────────────────────────────

def get_output_metadata(
    dna_model,
    organism=dna_client.Organism.HOMO_SAPIENS,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : get_output_metadata
      purpose   : Fetch the full output-track metadata table for one organism,
                  cache it, and add a string version of the output_type column.
      param 1   : dna_model — initialised AlphaGenome client.
      param 2   : organism — dna_client.Organism — defaults to human.
      param 3   : use_cache — bool — if False, force a refetch.
      returns   : pandas DataFrame, one row per output track.
      assumes   : dna_model is authenticated and reachable.
    ───────────────────────────────────────────────────────────────────────────

    THE output_type_name COLUMN, AND WHY IT MATTERS:
        The `output_type` column contains OutputType ENUM MEMBERS, not strings.
        This is a trap: str(OutputType.RNA_SEQ) is 'OutputType.RNA_SEQ', so a
        naive comparison against 'RNA_SEQ' silently fails and yields an empty
        intersection. We therefore add `output_type_name`, holding the plain
        member name ('RNA_SEQ'), and use THAT for every string comparison and
        keyword search. The original enum column is left untouched, because it
        is what must be passed back to the model in requested_outputs.
    """

    cache_key = organism
    # Cache is keyed by organism, since human and mouse have different tables.

    if use_cache and cache_key in _METADATA_CACHE:
        return _METADATA_CACHE[cache_key].copy()
        # Return a COPY so a caller mutating the result cannot corrupt the
        # cached table for everyone else.

    metadata_tbl = dna_model.output_metadata(organism).concatenate()
    # .output_metadata() returns an OutputMetadata object holding one table per
    # modality; .concatenate() stacks them into a single DataFrame. This is the
    # only network call in this module.

    metadata_tbl = metadata_tbl.copy()
    # Work on our own copy so we never mutate whatever the library handed back.

    metadata_tbl['output_type_name'] = metadata_tbl['output_type'].apply(
        lambda x: x.name if hasattr(x, 'name') else str(x)
    )
    # Normalise the enum to its plain name. hasattr(x, 'name') is a defensive
    # check in case a future version stores plain strings here instead of enum
    # members; in that case str(x) is already the right answer.

    if use_cache:
        _METADATA_CACHE[cache_key] = metadata_tbl.copy()
        # Store a copy, for the same isolation reason as above.

    return metadata_tbl
    # One row per track, with the added output_type_name column.


# ── FUNCTION 2: search_tracks ─────────────────────────────────────────────────

def search_tracks(
    metadata_tbl: pd.DataFrame,
    search_terms: Union[str, Sequence[str]],
    search_columns: Sequence[str] = DEFAULT_SEARCH_COLUMNS,
    case_sensitive: bool = False,
    match_all: bool = False,
    regex: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : search_tracks
      purpose   : Return every output track whose searched metadata columns
                  contain the given keyword(s), across ALL modalities, together
                  with an audit trail of which term and column matched.
      param 1   : metadata_tbl — DataFrame — output of get_output_metadata().
      param 2   : search_terms — str or sequence of str — keyword(s).
      param 3   : search_columns — sequence of str — columns to search.
                  Defaults to DEFAULT_SEARCH_COLUMNS (reproducible); pass
                  WIDE_SEARCH_COLUMNS to broaden.
      param 4   : case_sensitive — bool — case-sensitive matching.
      param 5   : match_all — bool — if True a track must match EVERY term (AND);
                  if False (default) matching ANY term suffices (OR).
      param 6   : regex — bool — treat terms as regular expressions. Default
                  False (literal substring), which is safer for terms containing
                  characters like '(' or '+'.
      param 7   : verbose — bool — print a one-line summary of the result.
      returns   : filtered copy of metadata_tbl with two added columns:
                  matched_terms   — ';'-joined terms that matched this row
                  matched_columns — ';'-joined columns where a match occurred
      assumes   : every name in search_columns exists in metadata_tbl; missing
                  columns are skipped with a warning rather than raising.
    ───────────────────────────────────────────────────────────────────────────

    WHY THE AUDIT COLUMNS EXIST:
        With the wide column set it is not obvious why a track matched: did
        'brain' hit biosample_name, or gtex_tissue, or an assay title? Recording
        the responsible term and column turns the result from something you must
        trust into something you can check.

    REPRODUCIBILITY NOTE:
        With default arguments this reproduces the original
        search_tissue_ontologies() behaviour: OR across terms, case-insensitive,
        searching biosample_name and ontology_curie. The one deliberate
        difference is regex=False (the original relied on pandas' regex=True
        default). For plain alphanumeric keywords the two are identical; they
        differ only for terms containing regex metacharacters, where literal
        matching is what a user actually means.
    """

    if isinstance(search_terms, str):
        search_terms = [search_terms]
        # Accept a bare string for convenience, e.g. search_tracks(meta, 'brain').

    search_terms = [str(t) for t in search_terms]
    # Normalise to a list of plain strings.

    if len(search_terms) == 0:
        raise ValueError('search_terms is empty; provide at least one keyword.')
        # An empty term list would match everything or nothing depending on the
        # AND/OR mode; both are surprising, so refuse explicitly.

    present_columns = [c for c in search_columns if c in metadata_tbl.columns]
    # Only search columns that actually exist, so a typo or a schema change in a
    # future alphagenome version degrades gracefully instead of raising.

    missing_columns = [c for c in search_columns if c not in metadata_tbl.columns]
    if missing_columns and verbose:
        print(
            f'[search_tracks] WARNING: requested column(s) not present and '
            f'skipped: {missing_columns}'
        )
        # Surface the skip rather than hiding it — silently searching fewer
        # columns than requested is exactly how the original code ended up
        # searching two columns while appearing to search four.

    if len(present_columns) == 0:
        raise KeyError(
            f'None of the requested search columns exist in the metadata. '
            f'Requested: {list(search_columns)}. '
            f'Available: {list(metadata_tbl.columns)}'
        )

    n_rows = len(metadata_tbl)
    # Row count, used to size the boolean masks.

    per_term_masks: List[np.ndarray] = []
    # One boolean array per search term: True where that term matched in ANY of
    # the searched columns. Used both for AND/OR combination and for the
    # matched_terms audit column.

    per_column_masks: Dict[str, np.ndarray] = {}
    # One boolean array per searched column: True where ANY term matched in that
    # column. Used for the matched_columns audit column.
    for col in present_columns:
        per_column_masks[col] = np.zeros(n_rows, dtype=bool)
        # Initialise all-False; we OR into these as matches are found.

    for term in search_terms:
        # Outer loop over terms. The number of terms is tiny (typically 1-5), so
        # this Python-level loop is irrelevant to performance; the real work is
        # the vectorised str.contains call inside.

        term_mask = np.zeros(n_rows, dtype=bool)
        # True where this term matched in at least one searched column.

        for col in present_columns:
            # Inner loop over columns, likewise tiny (2-7 columns).

            col_values = metadata_tbl[col].astype(str)
            # Coerce to string. Necessary because histone_mark,
            # transcription_factor and gtex_tissue are NaN for most rows, and
            # NaN has no .str accessor semantics we want here.

            col_match = col_values.str.contains(
                term,
                case=case_sensitive,
                na=False,
                regex=regex,
            ).to_numpy()
            # The actual vectorised search. na=False makes missing values
            # non-matching rather than propagating NaN into the mask.

            term_mask |= col_match
            # This term matched somewhere in this column.

            per_column_masks[col] |= col_match
            # Record that this column was responsible for at least one match.

        per_term_masks.append(term_mask)
        # Keep the per-term mask for combination and auditing.

    if match_all:
        combined_mask = np.logical_and.reduce(per_term_masks)
        # AND mode: a track must match EVERY term. Useful for narrowing, e.g.
        # ['brain', 'endothelial'] meaning brain AND endothelial.
    else:
        combined_mask = np.logical_or.reduce(per_term_masks)
        # OR mode (default, and the original behaviour): matching any single
        # term is enough.

    hits_tbl = metadata_tbl.loc[combined_mask].copy()
    # Subset to matching rows. .copy() so the added audit columns below do not
    # trigger a SettingWithCopyWarning.

    matched_terms_col: List[str] = []
    # ';'-joined list of the terms responsible for each retained row.

    for row_idx in np.flatnonzero(combined_mask):
        # Iterate only over the retained rows (typically a small subset), not
        # the whole metadata table.
        terms_here = [
            term
            for term, mask in zip(search_terms, per_term_masks)
            if mask[row_idx]
        ]
        # Which terms matched this particular row.
        matched_terms_col.append(';'.join(terms_here))

    hits_tbl['matched_terms'] = matched_terms_col
    # Audit column 1: why (which keyword) this track is in the result.

    matched_columns_col: List[str] = []
    # ';'-joined list of the columns in which a match occurred, per row.

    for row_idx in np.flatnonzero(combined_mask):
        cols_here = [
            col for col in present_columns if per_column_masks[col][row_idx]
        ]
        # Which searched columns matched this particular row.
        matched_columns_col.append(';'.join(cols_here))

    hits_tbl['matched_columns'] = matched_columns_col
    # Audit column 2: where the match happened.

    hits_tbl = hits_tbl.sort_values(
        ['output_type_name', 'biosample_name']
    ).reset_index(drop=True)
    # Stable, human-readable ordering: grouped by modality, then biosample.
    # Sorting on output_type_name (string) rather than output_type (enum)
    # guarantees a deterministic order across runs.

    if verbose:
        n_curies = hits_tbl['ontology_curie'].nunique()
        n_types = hits_tbl['output_type_name'].nunique()
        mode = 'ALL terms (AND)' if match_all else 'ANY term (OR)'
        print(
            f'[search_tracks] {len(hits_tbl)} tracks matched {search_terms} '
            f'[{mode}] across {n_types} output type(s), '
            f'{n_curies} ontology term(s); '
            f'searched columns: {present_columns}'
        )
        # One-line summary so the notebook shows what happened without needing
        # an extra inspection cell.

    return hits_tbl
    # Filtered, annotated, deterministically ordered.


# ── FUNCTION 3: summarise_tracks ──────────────────────────────────────────────

def summarise_tracks(
    tracks_tbl: pd.DataFrame,
    group_by: str = 'ontology_curie',
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : summarise_tracks
      purpose   : Aggregate a track table so the user can see what a search
                  actually returned before spending any predictions.
      param 1   : tracks_tbl — DataFrame — output of search_tracks() (or the
                  full metadata table).
      param 2   : group_by — str — column to group on. Typical choices:
                  'ontology_curie', 'output_type_name', 'biosample_name',
                  'Assay title'.
      returns   : DataFrame, one row per group, sorted by track count desc.
      assumes   : group_by exists in tracks_tbl.
    ───────────────────────────────────────────────────────────────────────────

    WHY GROUP BY ontology_curie BY DEFAULT:
        The CURIE is the unit the model actually filters on. Grouping by it
        answers the question that matters before prediction: "if I pass these
        terms, how many tracks and which modalities am I asking for?"
    """

    if group_by not in tracks_tbl.columns:
        raise KeyError(
            f"group_by column '{group_by}' not found. "
            f'Available: {list(tracks_tbl.columns)}'
        )

    if len(tracks_tbl) == 0:
        # Empty input is legitimate (a search that found nothing). Return an
        # empty frame with the right shape so printing code needs no special case.
        return pd.DataFrame(
            columns=[group_by, 'n_tracks', 'n_output_types', 'output_types',
                     'n_biosamples', 'example_biosample']
        )

    grouped = tracks_tbl.groupby(group_by)
    # One group per distinct value of the grouping column.

    summary_tbl = pd.DataFrame({
        'n_tracks': grouped.size(),
        # How many individual output tracks fall in this group.

        'n_output_types': grouped['output_type_name'].nunique(),
        # How many distinct modalities this group spans.

        'output_types': grouped['output_type_name'].apply(
            lambda s: ';'.join(sorted(s.unique()))
        ),
        # The modality names themselves, sorted for deterministic output.

        'n_biosamples': grouped['biosample_name'].nunique(),
        # How many distinct biosamples contributed.

        'example_biosample': grouped['biosample_name'].apply(
            lambda s: sorted(s.unique())[0]
        ),
        # One representative biosample name, to make the CURIE human-readable.
    }).reset_index()
    # reset_index() turns the group key back into an ordinary column.

    summary_tbl = summary_tbl.sort_values(
        'n_tracks', ascending=False
    ).reset_index(drop=True)
    # Most-represented groups first, which is the order a user wants to scan.

    return summary_tbl
    # One row per group.


# ── FUNCTION 4: get_ontology_terms ────────────────────────────────────────────

def get_ontology_terms(
    tracks_tbl: pd.DataFrame,
    drop_missing: bool = True,
) -> List[str]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : get_ontology_terms
      purpose   : Extract the unique ontology CURIEs from a track table, ready
                  to pass as `ontology_terms` to a prediction call.
      param 1   : tracks_tbl — DataFrame — output of search_tracks().
      param 2   : drop_missing — bool — drop rows whose CURIE is NaN/empty.
      returns   : sorted list of unique CURIE strings.
      assumes   : tracks_tbl has an 'ontology_curie' column.
    ───────────────────────────────────────────────────────────────────────────

    Sorted output is deliberate: it makes the argument passed to the model
    deterministic across runs, so two runs of the same notebook send byte-
    identical requests.
    """

    if 'ontology_curie' not in tracks_tbl.columns:
        raise KeyError("tracks_tbl has no 'ontology_curie' column.")

    curies = tracks_tbl['ontology_curie']
    # The column holding the ontology identifiers.

    if drop_missing:
        curies = curies.dropna()
        # Some track types (certain assays) carry no ontology annotation; those
        # rows cannot be requested by CURIE and are dropped.
        curies = curies[curies.astype(str).str.strip() != '']
        # Also drop empty strings, which dropna() does not catch.

    unique_curies = sorted(set(curies.astype(str)))
    # set() de-duplicates; sorted() makes the order deterministic.

    return unique_curies
    # Ready for ontology_terms=... in predict_interval / predict_intervals.


# ── FUNCTION 5: get_output_types ──────────────────────────────────────────────

def get_output_types(
    tracks_tbl: pd.DataFrame,
    as_enum: bool = True,
) -> List[Any]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : get_output_types
      purpose   : Extract the distinct modalities present in a track table,
                  ready to pass as `requested_outputs` to a prediction call.
      param 1   : tracks_tbl — DataFrame — output of search_tracks().
      param 2   : as_enum — bool — if True return OutputType enum members (what
                  the model requires); if False return plain names (for display).
      returns   : list of OutputType members, or list of str.
      assumes   : tracks_tbl has an 'output_type_name' column.
    ───────────────────────────────────────────────────────────────────────────

    WHY THIS RETURNS ENUMS BY DEFAULT:
        requested_outputs must contain OutputType members. Passing the strings
        from output_type_name would fail. Rebuilding the enum from the name here
        keeps that conversion in one place rather than scattered through the
        notebook.
    """

    if 'output_type_name' not in tracks_tbl.columns:
        raise KeyError(
            "tracks_tbl has no 'output_type_name' column; "
            'was it produced by get_output_metadata()?'
        )

    names = sorted(set(tracks_tbl['output_type_name'].astype(str)))
    # Distinct modality names, sorted for deterministic ordering.

    if not as_enum:
        return names
        # Caller wants plain strings, e.g. for printing.

    output_types = []
    # Enum members corresponding to those names.

    for name in names:
        member = getattr(dna_output.OutputType, name, None)
        # Look the name up on the enum class. getattr with a default of None
        # avoids an AttributeError if a future version adds a modality name we
        # cannot resolve.
        if member is None:
            raise ValueError(
                f"Output type '{name}' is not a member of "
                f'dna_output.OutputType. Known members: '
                f'{[m.name for m in dna_output.OutputType]}'
            )
        output_types.append(member)

    return output_types
    # Ready for requested_outputs=... in predict_interval / predict_intervals.


# ── FUNCTION 6: export_track_table ────────────────────────────────────────────

def export_track_table(
    tracks_tbl: pd.DataFrame,
    path: str,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : export_track_table
      purpose   : Write a track table to CSV with a pre-filled 'keep' column so
                  the user can audit and hand-edit the selection.
      param 1   : tracks_tbl — DataFrame — output of search_tracks().
      param 2   : path — str — CSV path to write.
      param 3   : columns — sequence of str or None — columns to include. If
                  None, a readable default subset is used.
      returns   : the DataFrame that was written (with the 'keep' column).
      assumes   : the destination directory exists.
    ───────────────────────────────────────────────────────────────────────────

    THE INTENDED WORKFLOW:
        1. search_tracks() -> export_track_table() -> open the CSV
        2. set keep=False on tracks you do not want
        3. load_track_selection() reads it back

        Note the asymmetry this exposes: the CURIEs from the edited file can be
        used to narrow the PREDICTION request, but dropping an individual track
        while keeping its CURIE cannot — the API has no per-track filter. Such
        selections are applied AFTER prediction, using the track mask that
        load_track_selection() also returns.
    """

    if columns is None:
        columns = [
            'name',                  # track identifier as returned by the model.
            'output_type_name',      # modality, as a plain string.
            'ontology_curie',        # the CURIE this track belongs to.
            'biosample_name',        # human-readable biosample.
            'biosample_type',        # primary_cell / cell_line / tissue / ...
            'Assay title',           # assay that produced the track.
            'histone_mark',          # populated for CHIP_HISTONE tracks.
            'transcription_factor',  # populated for CHIP_TF tracks.
            'strand',                # '+', '-' or '.'.
            'matched_terms',         # audit: which keyword matched.
            'matched_columns',       # audit: which column matched.
        ]
        # A readable subset rather than all 15+ metadata columns, chosen so the
        # CSV is scannable by eye in a spreadsheet.

    present = [c for c in columns if c in tracks_tbl.columns]
    # Tolerate absent columns (e.g. the audit columns are missing if the caller
    # passed the raw metadata table rather than a search result).

    export_tbl = tracks_tbl[present].copy()
    # Copy so the added 'keep' column does not touch the caller's table.

    export_tbl.insert(0, 'keep', True)
    # Pre-fill every row as kept, so an unedited file is a no-op. Placed first
    # so it is the leftmost column when the CSV is opened.

    export_tbl.to_csv(path, index=False)
    # index=False: the row numbers carry no meaning and would confuse editing.

    print(
        f'[export_track_table] wrote {len(export_tbl)} tracks to {path}. '
        "Edit the 'keep' column to False for tracks to exclude, then read it "
        'back with load_track_selection().'
    )

    return export_tbl
    # Return what was written, so the notebook can display it directly.


# ── FUNCTION 7: load_track_selection ──────────────────────────────────────────

def load_track_selection(
    path: str,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : load_track_selection
      purpose   : Read back a hand-edited track table and return both what can
                  be used to narrow the prediction request, and what must be
                  applied after prediction.
      param 1   : path — str — CSV written by export_track_table() and edited.
      param 2   : verbose — bool — print a summary of the selection.
      returns   : dict with keys:
                    'tracks_tbl'      — the kept rows as a DataFrame
                    'ontology_terms'  — CURIEs of kept tracks (pre-prediction)
                    'output_types'    — OutputTypes of kept tracks (pre-prediction)
                    'track_names'     — names of kept tracks (POST-prediction)
                    'partial_curies'  — CURIEs where only some tracks were kept
      assumes   : the CSV has a 'keep' column readable as boolean.
    ───────────────────────────────────────────────────────────────────────────

    WHY 'partial_curies' IS REPORTED:
        If a user keeps some but not all tracks of a given CURIE, the prediction
        request cannot express that: requesting the CURIE returns all of its
        tracks in the requested modalities. The unwanted ones must be filtered
        out of the returned TrackData afterwards, using 'track_names'. Listing
        the affected CURIEs makes that requirement explicit rather than leaving
        the user to discover it when the track count does not match.
    """

    selection_tbl = pd.read_csv(path)
    # Read the edited file.

    if 'keep' not in selection_tbl.columns:
        raise KeyError(
            f"No 'keep' column in {path}; was it written by export_track_table()?"
        )

    keep_col = selection_tbl['keep']
    # The user's edits.

    if keep_col.dtype == object:
        # A spreadsheet may write TRUE/FALSE, True/False, yes/no, 1/0 as text.
        # Normalise anything that is not recognisably falsey to True.
        keep_mask = ~keep_col.astype(str).str.strip().str.lower().isin(
            {'false', 'f', 'no', 'n', '0', ''}
        )
    else:
        keep_mask = keep_col.astype(bool)
        # Already boolean or numeric; a straight cast is correct.

    kept_tbl = selection_tbl.loc[keep_mask].copy()
    # The tracks the user wants.

    ontology_terms = (
        sorted(set(kept_tbl['ontology_curie'].dropna().astype(str)))
        if 'ontology_curie' in kept_tbl.columns
        else []
    )
    # CURIEs of the kept tracks; usable to narrow the prediction request.

    if 'output_type_name' in kept_tbl.columns:
        output_types = get_output_types(kept_tbl, as_enum=True)
        # Reuse the enum-resolution logic rather than duplicating it.
    else:
        output_types = []

    track_names = (
        sorted(set(kept_tbl['name'].astype(str)))
        if 'name' in kept_tbl.columns
        else []
    )
    # Track names, for filtering TrackData AFTER prediction.

    partial_curies: List[str] = []
    # CURIEs for which the user kept only a subset of tracks.

    if 'ontology_curie' in selection_tbl.columns:
        total_per_curie = selection_tbl.groupby('ontology_curie').size()
        # How many tracks each CURIE had in the exported file.
        kept_per_curie = kept_tbl.groupby('ontology_curie').size()
        # How many survived the edit.
        for curie, total_n in total_per_curie.items():
            kept_n = int(kept_per_curie.get(curie, 0))
            # .get with a default of 0 handles CURIEs dropped entirely.
            if 0 < kept_n < total_n:
                # Some but not all -> cannot be expressed in the request.
                partial_curies.append(str(curie))
        partial_curies = sorted(partial_curies)

    if verbose:
        print(
            f'[load_track_selection] kept {len(kept_tbl)} of '
            f'{len(selection_tbl)} tracks | {len(ontology_terms)} ontology '
            f'term(s) | {len(output_types)} output type(s).'
        )
        if partial_curies:
            print(
                f'[load_track_selection] NOTE: {len(partial_curies)} ontology '
                f'term(s) are only partially kept: {partial_curies}. '
                'The API cannot filter individual tracks, so predictions will '
                "include their unwanted tracks; filter with 'track_names' "
                'after prediction.'
            )

    return {
        'tracks_tbl': kept_tbl,           # the kept rows.
        'ontology_terms': ontology_terms, # pre-prediction filter.
        'output_types': output_types,     # pre-prediction filter.
        'track_names': track_names,       # post-prediction filter.
        'partial_curies': partial_curies, # where post-filtering is required.
    }


# ── FUNCTION 8: list_output_types ─────────────────────────────────────────────

def list_output_types(metadata_tbl: pd.DataFrame) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : list_output_types
      purpose   : Count available tracks per modality — an orientation table for
                  the whole metadata set, or for a search result.
      param 1   : metadata_tbl — DataFrame — from get_output_metadata() or
                  search_tracks().
      returns   : DataFrame with output_type_name, n_tracks, n_ontology_terms.
      assumes   : metadata_tbl has 'output_type_name' and 'ontology_curie'.
    ───────────────────────────────────────────────────────────────────────────
    """

    if 'output_type_name' not in metadata_tbl.columns:
        raise KeyError("metadata_tbl has no 'output_type_name' column.")

    grouped = metadata_tbl.groupby('output_type_name')
    # One group per modality.

    types_tbl = pd.DataFrame({
        'n_tracks': grouped.size(),
        # Total tracks of this modality.
        'n_ontology_terms': grouped['ontology_curie'].nunique(),
        # How many distinct biosample ontologies are represented.
    }).reset_index()

    types_tbl = types_tbl.sort_values(
        'n_tracks', ascending=False
    ).reset_index(drop=True)
    # Largest modalities first.

    return types_tbl


# ── RE-ENTRY STATE SUMMARY ────────────────────────────────────────────────────
# If you are returning to this module after an interruption, read this block.
#
# What this module produces:
#   - get_output_metadata()   -> full track metadata + output_type_name column.
#   - search_tracks()         -> matching tracks + matched_terms/matched_columns.
#   - summarise_tracks()      -> per-CURIE (or other) breakdown.
#   - get_ontology_terms()    -> list[str]  -> ontology_terms=...
#   - get_output_types()      -> list[OutputType] -> requested_outputs=...
#   - export_track_table()    -> CSV with a 'keep' column for manual audit.
#   - load_track_selection()  -> reads it back; pre- and post-prediction filters.
#   - list_output_types()     -> tracks per modality.
#
# What the next step expects:
#   - ag_predict.py consumes get_ontology_terms() and get_output_types() output
#     directly as the ontology_terms and requested_outputs arguments.
#
# Key facts to remember:
#   1. metadata['output_type'] holds ENUM MEMBERS, not strings. Compare against
#      'output_type_name' instead. str(OutputType.RNA_SEQ) == 'OutputType.RNA_SEQ',
#      which is why the earlier required-output matching silently scored 0/5.
#   2. The API filters by ontology and modality only. Per-track selection is a
#      POST-prediction operation on TrackData.metadata.
#   3. Default search columns reproduce the earlier behaviour. Widening the
#      search changes results and is therefore opt-in.
# ──────────────────────────────────────────────────────────────────────────────
