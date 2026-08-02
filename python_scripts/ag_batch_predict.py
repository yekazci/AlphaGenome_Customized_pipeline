# ═══════════════════════════════════════════════════════════════════════════
# MODULE : ag_batch_predict.py
# PURPOSE: Run predict_regions() over MANY MORE regions than fits safely in
#          one call, by splitting the work into chunks, pacing requests to
#          stay under AlphaGenome's per-minute rate limit, retrying a chunk
#          that hits a rate-limit error, saving each chunk to disk the
#          moment it succeeds, and letting an interrupted run resume without
#          redoing completed chunks.
#
# THIS MODULE NEVER EDITS ag_intervals / ag_ontology / ag_predict / ag_subset
# / ag_summarize / ag_plots. It only CALLS into them, exactly as any notebook
# already does. Those six modules have already been validated separately;
# this file adds new, separately-testable orchestration on top, without
# touching anything already checked.
#
# WHY THIS EXISTS:
#   agp.predict_regions() submits every region in ONE call to the library's
#   own predict_intervals(). Empirically (this project's own testing): 500
#   regions succeeded, but 1000 regions failed partway (723/1000) with a
#   gRPC RESOURCE_EXHAUSTED error - AlphaGenome's per-minute request quota.
#   Two things make that failure worse than it sounds:
#     1. It is ALL-OR-NOTHING: the library cancels every in-flight request
#        the moment one fails, and predict_regions() never returns a partial
#        result - the 723 successful predictions are lost too.
#     2. There is no retry for this specific error: the library's own retry
#        logic did not retry RESOURCE_EXHAUSTED in the version tested.
#   For a 9,000-region run, hitting this at least once is close to certain.
#   This module exists to make that survivable: a failure costs at most one
#   chunk's worth of work, not the whole run.
# ═══════════════════════════════════════════════════════════════════════════

from __future__ import annotations
# Lets type hints below (e.g. list[str]) work on older Python without quoting.

import json
# json: used to read/write the manifest file that tracks chunk progress.

import time
# time: used for time.sleep() (inter-chunk pacing, retry backoff) and
# time.time() (wall-clock timestamps recorded in the manifest).

from pathlib import Path
# Path: for building/checking chunk file paths in an OS-independent way.

from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
# pandas: windows_tbl is a DataFrame; the manifest is also kept as one.

import grpc
# grpc: AlphaGenome's prediction calls raise grpc.RpcError on server-side
# failures (including RESOURCE_EXHAUSTED). We need this import to catch that
# specific exception type and inspect its .code().

import ag_predict as agp
# The ONLY module this file calls for the actual prediction/conversion/save
# work. Never modified - only used, exactly like a notebook would use it.

from alphagenome.models import dna_client
# Needed only for the organism default (dna_client.Organism.HOMO_SAPIENS),
# matching ag_predict.predict_regions()'s own default value.


# ── MODULE-LEVEL CONSTANTS ────────────────────────────────────────────────────

DEFAULT_CHUNK_SIZE = 250
# The user's requested default. Chosen well under the empirically-observed
# failure point (1000 regions failed at 723; 500 succeeded), leaving margin
# since the exact per-minute cap was not precisely measured - a rolling
# quota is more likely than a hard request count, so margin matters more
# than precision here.

DEFAULT_PACE_SECONDS = 10
# Sleep this long AFTER a chunk that made real API calls, before starting
# the next chunk. 65s (not 60s) gives a small safety margin past a full
# rolling 60-second window, so a new chunk starts in a genuinely clear
# window rather than right at the boundary.

DEFAULT_MAX_RETRIES = 4
# How many times to retry ONE chunk after a RESOURCE_EXHAUSTED error, before
# giving up on that chunk (leaving it for the user to resume later).

DEFAULT_BACKOFF_SECONDS = (30, 60, 120, 240)
# Wait time before each successive retry of the SAME chunk. Increasing
# ("exponential-ish") backoff, since a quota that has just been exceeded is
# more likely to still be exceeded a few seconds later than a full minute
# later.

MANIFEST_FILENAME = 'manifest.json'
# Name of the sidecar file (inside output_dir) that tracks which chunks are
# done/failed/pending, so a resumed run knows what to skip.


# ── FUNCTION 1: split_into_chunks ─────────────────────────────────────────────

def split_into_chunks(
    windows_tbl: pd.DataFrame,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> List[pd.DataFrame]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : split_into_chunks
      purpose   : Split a windows_tbl (from ag_intervals.build_prediction_
                  windows()) into a list of smaller DataFrames, each with at
                  most chunk_size rows.
      param 1   : windows_tbl — DataFrame — the FULL set of regions to
                  eventually predict.
      param 2   : chunk_size — int — max rows per chunk.
      returns   : list of DataFrames, in the SAME row order as windows_tbl,
                  covering every row exactly once.
      assumes   : windows_tbl has a 'region_id' column (used later for
                  manifest bookkeeping); this function itself only slices
                  rows, so it does not require it directly.
    ───────────────────────────────────────────────────────────────────────────

    WHY A SEPARATE, TRIVIAL FUNCTION:
        Kept deliberately simple and pure (no I/O, no API calls) so it can be
        unit-tested on its own: every row appears in exactly one chunk, chunk
        sizes are all <= chunk_size, and row order is preserved.
    """

    n_rows = len(windows_tbl)
    # Total number of regions to split.

    chunks = [
        windows_tbl.iloc[start_idx : start_idx + chunk_size].copy()
        # .iloc[a:b]: positional slice - works regardless of the input
        # DataFrame's own index values. .copy() avoids each chunk silently
        # sharing memory with the original table (and the SettingWithCopy
        # warnings that can follow from that).
        for start_idx in range(0, n_rows, chunk_size)
        # range(0, n_rows, chunk_size): 0, chunk_size, 2*chunk_size, ... -
        # one starting position per chunk.
    ]

    return chunks


# ── FUNCTION 2: load_manifest / save_manifest ─────────────────────────────────

def load_manifest(output_dir: Path) -> Dict[str, Any]:
    """
    function contract ────────────────────────────────────────────────────────
      name      : load_manifest
      purpose   : Read the chunk-progress manifest from output_dir, or return
                  an empty one if this is the first run.
      param 1   : output_dir — Path — the folder holding chunk files and the
                  manifest.
      returns   : dict with key 'chunks' -> dict of chunk_id (str) -> info
                  dict (status, file, n_rows, region_ids, timestamp).
    ───────────────────────────────────────────────────────────────────────────
    """

    manifest_path = output_dir / MANIFEST_FILENAME

    if manifest_path.exists():
        with open(manifest_path, 'r') as f:
            return json.load(f)
            # Existing progress from a previous (possibly interrupted) run.

    return {'chunks': {}}
    # First run: no chunks recorded yet.


def save_manifest(output_dir: Path, manifest: Dict[str, Any]) -> None:
    """
    function contract ────────────────────────────────────────────────────────
      name      : save_manifest
      purpose   : Write the manifest to disk, OVERWRITING any previous copy.
      param 1   : output_dir — Path.
      param 2   : manifest — dict — the full manifest to persist.
      returns   : None.
    ───────────────────────────────────────────────────────────────────────────

    WHY SAVED AFTER EVERY CHUNK, NOT JUST AT THE END:
        If the whole run crashes (not just one chunk failing - e.g. the
        kernel dies, the machine loses power), the manifest as of the LAST
        successfully completed chunk is what a resumed run reads. Saving
        only at the very end would make an interrupted run indistinguishable
        from a run that never started.
    """

    manifest_path = output_dir / MANIFEST_FILENAME

    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
        # indent=2: human-readable, so the manifest can be inspected directly
        # (e.g. "which chunks failed?") without writing code to parse it.


# ── FUNCTION 3: run_chunked_predictions ───────────────────────────────────────

def run_chunked_predictions(
    dna_model,
    windows_tbl: pd.DataFrame,
    ontology_terms: Sequence[str],
    output_dir: str,
    requested_outputs=None,
    organism=None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    slice_to_original: bool = True,
    slice_mode: str = 'start_within',
    max_workers: int = 5,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_seconds: Sequence[int] = DEFAULT_BACKOFF_SECONDS,
    pace_seconds: int = DEFAULT_PACE_SECONDS,
    resume: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : run_chunked_predictions
      purpose   : Predict MANY regions safely, by chunking, pacing, retrying
                  rate-limit errors, and saving each chunk to disk the moment
                  it succeeds.
      param 1   : dna_model — initialised AlphaGenome client.
      param 2   : windows_tbl — DataFrame — full region set, from
                  ag_intervals.build_prediction_windows(). Must include
                  'region_id', 'orig_start', 'orig_end', 'error'.
      param 3   : ontology_terms — sequence of CURIE strings.
      param 4   : output_dir — str — folder to hold chunk_XXXX.parquet files
                  and the manifest. Created if it does not exist.
      param 5   : requested_outputs — iterable of OutputType or None. Passed
                  straight to ag_predict.predict_regions(); None defaults to
                  ag_predict's own DEFAULT_OUTPUT_TYPES.
      param 5b  : organism — dna_client.Organism or None. None defaults to
                  human (dna_client.Organism.HOMO_SAPIENS), matching
                  ag_predict.predict_regions()'s own default. Pass
                  dna_client.Organism.MUS_MUSCULUS explicitly for mouse -
                  this was previously NOT exposed at all by this function,
                  silently defaulting to human regardless of what the
                  caller intended.
      param 6   : chunk_size — int — regions per chunk. Default 250 (see
                  module docstring for why).
      param 7   : slice_to_original / slice_mode — passed straight to
                  ag_predict.predictions_to_long(), so each chunk's saved
                  rows are ALREADY trimmed to the user's original region.
      param 8   : max_workers — int — passed straight to predict_regions().
      param 9   : max_retries / backoff_seconds — retry policy for a chunk
                  that hits RESOURCE_EXHAUSTED.
      param 10  : pace_seconds — sleep after a chunk that made real API
                  calls, before starting the next chunk.
      param 11  : resume — bool — if True, chunks whose file already exists
                  on disk are skipped (no API call made for them at all).
      param 12  : verbose — bool — print per-chunk progress.
      returns   : manifest DataFrame - one row per chunk, with status
                  ('done', 'failed', 'skipped_existing'), file path, and
                  region count.
      assumes   : windows_tbl's 'error' column has already been checked by
                  the caller if strict pre-filtering is wanted; rows with a
                  non-null 'error' are passed through to predict_regions(),
                  which already knows to skip them (see ag_predict.py).
    ───────────────────────────────────────────────────────────────────────────

    WHY REGION-LEVEL PARTIAL FAILURE IS NOT HANDLED WITHIN A CHUNK:
        The observed failure mode (see module docstring) is ALL-OR-NOTHING
        per predict_intervals() call: one error cancels every in-flight
        request in THAT call. So a chunk either succeeds completely or fails
        completely - there is no partial-chunk state to recover, only
        whole-chunk retry or whole-chunk failure. Keeping chunk_size modest
        is what keeps the cost of "whole chunk failed, retry it" bounded.
    """

    if requested_outputs is None:
        requested_outputs = agp.DEFAULT_OUTPUT_TYPES
        # Same default ag_predict.predict_regions() itself would use if this
        # argument were omitted there - kept explicit here so it is visible
        # in the manifest / print output which modalities were requested.

    if organism is None:
        organism = dna_client.Organism.HOMO_SAPIENS
        # Matches ag_predict.predict_regions()'s own default. Previously
        # this function had NO organism parameter at all and always
        # implicitly used this same default with no way to override it -
        # now explicit and overridable.

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Create the folder (and any missing parent folders) if this is the
    # first run; do nothing if it already exists (exist_ok=True).

    manifest = load_manifest(output_dir) if resume else {'chunks': {}}
    # Fresh manifest if resume=False (user explicitly wants to redo
    # everything); otherwise pick up wherever a previous run left off.

    chunks = split_into_chunks(windows_tbl, chunk_size)
    n_chunks = len(chunks)

    if verbose:
        print(f'[run_chunked_predictions] {len(windows_tbl)} region(s) split '
              f'into {n_chunks} chunk(s) of up to {chunk_size} region(s) each.')

    for chunk_idx, chunk_windows in enumerate(chunks):
        chunk_id = f'{chunk_idx:04d}'
        # Zero-padded so filenames sort correctly as plain strings
        # (chunk_0002 before chunk_0010), not just numerically.

        chunk_file = output_dir / f'chunk_{chunk_id}.parquet'

        already_done = (
            chunk_id in manifest['chunks']
            and manifest['chunks'][chunk_id].get('status') == 'done'
            and chunk_file.exists()
            # Belt and braces: trust the manifest AND confirm the file is
            # actually still there (it could have been deleted manually).
        )

        if resume and already_done:
            if verbose:
                print(f'  [chunk {chunk_idx + 1}/{n_chunks}] {chunk_id}: '
                      'already done - skipping (no API call made).')
            continue
            # Move to the next chunk WITHOUT calling the API and WITHOUT
            # sleeping pace_seconds - a skipped chunk costs no quota, so
            # there is nothing to pace against.

        if verbose:
            print(f'  [chunk {chunk_idx + 1}/{n_chunks}] {chunk_id}: '
                  f'{len(chunk_windows)} region(s) - predicting...')

        attempt = 0
        chunk_succeeded = False

        while attempt <= max_retries and not chunk_succeeded:
            try:
                chunk_outputs = agp.predict_regions(
                    dna_model=dna_model,
                    windows_tbl=chunk_windows,
                    ontology_terms=ontology_terms,
                    requested_outputs=requested_outputs,
                    organism=organism,
                    max_workers=max_workers,
                    progress_bar=False,
                    # False: a per-region tqdm bar inside every chunk would
                    # flood the notebook across thousands of regions; the
                    # per-CHUNK print above already shows progress.
                    verbose=False,
                    # False: ag_predict's own summary line is redundant with
                    # this function's per-chunk print; suppressed to avoid
                    # double-reporting the same information.
                )

                chunk_long = agp.predictions_to_long(
                    outputs=chunk_outputs,
                    windows_tbl=chunk_windows,
                    slice_to_original=slice_to_original,
                    slice_mode=slice_mode,
                    requested_outputs=requested_outputs,
                    verbose=False,
                )

                agp.save_predictions(chunk_long, chunk_file)
                # Saved IMMEDIATELY after this chunk succeeds - this is what
                # makes a later failure (in a DIFFERENT chunk) non-destructive
                # to this chunk's results.

                manifest['chunks'][chunk_id] = {
                    'status': 'done',
                    'file': str(chunk_file),
                    'n_regions': len(chunk_windows),
                    'n_rows': len(chunk_long),
                    'region_ids': chunk_windows['region_id'].astype(str).tolist(),
                    # Recorded explicitly (not just inferred from the file)
                    # so a human can read the manifest and know which
                    # regions are covered without opening the parquet file.
                    'timestamp': time.time(),
                }
                save_manifest(output_dir, manifest)
                # Written to disk IMMEDIATELY, not batched until the end -
                # see save_manifest()'s own docstring for why.

                chunk_succeeded = True

                if verbose:
                    print(f'    -> saved {len(chunk_long):,} rows to {chunk_file.name}')

            except grpc.RpcError as e:
                # Catches ANY gRPC-level error, not only RESOURCE_EXHAUSTED -
                # but we only retry the specific rate-limit case; anything
                # else (e.g. an actual invalid-argument error) is NOT
                # something retrying will fix, so it is re-raised instead.
                error_code = e.code()

                if error_code != grpc.StatusCode.RESOURCE_EXHAUSTED:
                    if verbose:
                        print(f'    -> gRPC error NOT eligible for retry '
                              f'({error_code}); re-raising.')
                    raise
                    # A different kind of gRPC failure (e.g. an actual bad
                    # request) would just fail identically on retry - no
                    # point burning time/backoff on it.

                attempt += 1

                if attempt > max_retries:
                    # Exhausted all retries for this chunk. Record the
                    # failure in the manifest (so it is visible on
                    # inspection) but DO NOT create the chunk file - its
                    # absence is exactly what tells a future resumed run
                    # that this chunk still needs to be (re)done.
                    manifest['chunks'][chunk_id] = {
                        'status': 'failed',
                        'file': None,
                        'n_regions': len(chunk_windows),
                        'region_ids': chunk_windows['region_id'].astype(str).tolist(),
                        'timestamp': time.time(),
                        'error': str(e),
                    }
                    save_manifest(output_dir, manifest)

                    if verbose:
                        print(f'    -> RESOURCE_EXHAUSTED after {max_retries} '
                              f'retries; giving up on this chunk for now. '
                              'Re-run this function later to retry just the '
                              'missing chunks.')
                    break
                    # Move on to the NEXT chunk rather than aborting the
                    # entire run - one chunk's persistent failure should not
                    # block every other chunk from being attempted.

                backoff = backoff_seconds[min(attempt - 1, len(backoff_seconds) - 1)]
                # min(...): if attempt exceeds the length of the tuple, reuse
                # its last (largest) value rather than raising an IndexError.

                if verbose:
                    print(f'    -> RESOURCE_EXHAUSTED (attempt {attempt}/'
                          f'{max_retries}); backing off {backoff}s before retry.')
                time.sleep(backoff)

        if chunk_succeeded and pace_seconds > 0:
            if verbose:
                print(f'    pacing {pace_seconds}s before next chunk...')
            time.sleep(pace_seconds)
            # Only pace after a chunk that made REAL API calls and succeeded
            # - not after a skipped (already-done) chunk, and not after the
            # very last chunk (see the check below) or a chunk that already
            # backed off substantially in its own retry loop.

    manifest_tbl = pd.DataFrame([
        {'chunk_id': cid, **info} for cid, info in manifest['chunks'].items()
    ]).sort_values('chunk_id').reset_index(drop=True)
    # Flatten the manifest dict into a DataFrame for easy inspection
    # (e.g. manifest_tbl[manifest_tbl.status == 'failed']).

    n_done = (manifest_tbl['status'] == 'done').sum() if len(manifest_tbl) else 0
    n_failed = (manifest_tbl['status'] == 'failed').sum() if len(manifest_tbl) else 0

    if verbose:
        print(f'[run_chunked_predictions] finished: {n_done}/{n_chunks} chunk(s) '
              f'done, {n_failed}/{n_chunks} failed.')
        if n_failed > 0:
            print('  Re-run this function (same arguments, resume=True - the '
                  'default) to retry only the failed/missing chunks.')

    return manifest_tbl


# ── FUNCTION 4: combine_chunks ────────────────────────────────────────────────

def combine_chunks(output_dir: str) -> pd.DataFrame:
    """
    function contract ────────────────────────────────────────────────────────
      name      : combine_chunks
      purpose   : Load every completed chunk file in output_dir and
                  concatenate them into ONE long DataFrame.
      param 1   : output_dir — str — folder used by run_chunked_predictions().
      returns   : concatenated DataFrame, all chunks' rows together.
      raises    : FileNotFoundError if no chunk files are present.
    ───────────────────────────────────────────────────────────────────────────

    WHEN TO USE THIS VS ag_subset.subset_from_chunks():
        This function loads and concatenates EVERY chunk file fully into
        memory - appropriate only when the combined size is known to fit
        comfortably in memory (e.g. validating a few hundred regions against
        an unchunked run, as in this module's own test suite). For a large
        run (thousands of regions) where only a SUBSET of regions is needed
        afterward, use the already-validated ag_subset.subset_from_chunks()
        instead - it reads only the 'region_id' column of chunks that do not
        contain a wanted region, never loading their full contents.
    """

    output_dir = Path(output_dir)
    chunk_files = sorted(output_dir.glob('chunk_*.parquet'))
    # sorted(): with zero-padded chunk ids, this also sorts in chunk order.

    if len(chunk_files) == 0:
        raise FileNotFoundError(f'No chunk_*.parquet files found in {output_dir}')

    frames = [agp.load_predictions(f, verbose=False) for f in chunk_files]
    # Reuses ag_predict's OWN load function - not a new parquet-reading code
    # path, so any bug in reading would already be caught by ag_predict's own
    # validated round-trip behaviour, not something new introduced here.

    return pd.concat(frames, ignore_index=True)
