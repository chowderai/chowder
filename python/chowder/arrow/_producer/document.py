"""Document-grain Arrow producers and their PDF pipeline/cache integration."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import tempfile
import threading
import time
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterable, Iterator
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import pyarrow as pa
import pyarrow.ipc as ipc

from chowder._cache import _results as _cache
from chowder._cancel import CANCEL_POLL_S, QueryCancelledError, StopToken, raise_if_cancelled
from chowder._native import (
    CacheReplayPass,
    DocumentSourceFeed,
    DrivePipeline,
    ParseUnitFeed,
    PipelineAdmission,
    PipelinePermit,
    SQLError,
    envelope_to_batches,
    release_document_source,
)
from chowder._progress import ProgressSink, resolve_reporter
from chowder.arrow._producer.shared import (
    _QUIET_RESULT_CHANGES,
    BlobSource,
    DemandedSource,
    SourceDone,
    _as_blob_source,
    _bind_scan_progress,
    _expand_source_glob,
    _max_file_bytes,
    _needs_content,
    _parallel_source_stream,
    _pushed_upper_ceiling,
    _skip_oversize,
    _threaded_batch_stream,
    _warn_result_change,
)
from chowder.arrow._source_kinds import DOCUMENT_EXTS, SOURCE_PROGRESS_PHASE_IDS
from chowder.arrow.schema import PAGE_SCHEMA, validate_page_columns
from chowder.onnx.planning import (
    DEFAULT_READ_DOCUMENTS_ADMISSION,
    read_documents_admission_limit,
)
from chowder.pdf.pipeline import build_pdf_pipeline
from chowder.pdf.types import DocumentEnvelope, PageResult
from chowder.pipeline import (
    EXPLODE_CEILING_KEY,
    ROW_BUDGET_KEY,
    Pipeline,
    RowBudget,
    WorkUnit,
)
from chowder.reader_config import ReaderConfig

if TYPE_CHECKING:
    from chowder.model_runtime import OnnxRuntimeConfig
    from chowder.onnx.planning import OnnxRuntimeState

_log = logging.getLogger(__name__)

_DOCUMENT_METADATA_COLUMNS = frozenset({"source", "page_number", "page_count"})
assert _DOCUMENT_METADATA_COLUMNS.issubset(PAGE_SCHEMA.names)


# Direct calls use bounded process caches; progress-bearing calls use query-local graphs.
# Engines retain one graph per weakly held ONNX state to route deferred loads correctly.
# Compatible native sessions share independently through bounded caches.
_default_pipeline: tuple[str, Pipeline] | None = None
_configured_pipelines: OrderedDict[str, Pipeline] = OrderedDict()
_state_pipelines: WeakKeyDictionary[Any, Pipeline] = WeakKeyDictionary()
_pipeline_lock = threading.Lock()
_MAX_CONFIGURED_PIPELINES = 4


def _pipeline_reusable(pipeline: Pipeline) -> bool:
    """A failed conditional artifact latch is query-scoped through graph replacement."""

    return not any(
        bool(getattr(node.stage, "has_latched_artifact_failure", False))
        for node in pipeline.nodes.values()
    )


def get_pipeline(
    *,
    progress: ProgressSink | None = None,
    onnx_runtime: OnnxRuntimeState | OnnxRuntimeConfig | None = None,
) -> Pipeline:
    """Return the canonical production PDF pipeline for this runtime owner.

    Engine-owned state gets one weakly held graph so conditional artifact loads retain the live
    Engine progress holder. Direct calls without progress retain bounded process caches, while a
    progress-bearing direct scan gets a query-local graph. Native ONNX sessions may still share
    when their canonical backend session configuration matches.
    """
    from chowder.onnx.planning import OnnxRuntimeState, normalize_onnx_runtime_state
    from chowder.pdf.onnx_contracts import OnnxOperation

    state_owned = isinstance(onnx_runtime, OnnxRuntimeState)
    state = normalize_onnx_runtime_state(onnx_runtime, load_progress=progress)
    config = state.config
    function_plan = state.resolve(OnnxOperation.READ_DOCUMENTS)
    if state_owned:
        # Keep one graph per state/Engine so deferred loads use its ProgressRouter.
        with _pipeline_lock:
            cached = _state_pipelines.get(state)
        if cached is not None and _pipeline_reusable(cached):
            return cached
        built = build_pdf_pipeline(progress=progress, onnx_runtime=state)
        with _pipeline_lock:
            cached = _state_pipelines.get(state)
            if cached is None or not _pipeline_reusable(cached):
                _state_pipelines[state] = built
                return built
            return cached

    # A direct progress sink is query-scoped and must not be retained by a process cache.
    if progress is not None:
        return build_pdf_pipeline(progress=progress, onnx_runtime=state)
    if not config.requested():
        global _default_pipeline
        cached_default = _default_pipeline
        if (
            cached_default is not None
            and cached_default[0] == function_plan.fingerprint
            and _pipeline_reusable(cached_default[1])
        ):
            return cached_default[1]
        built = build_pdf_pipeline(progress=None, onnx_runtime=state)
        with _pipeline_lock:
            cached_default = _default_pipeline
            if (
                cached_default is None
                or cached_default[0] != function_plan.fingerprint
                or not _pipeline_reusable(cached_default[1])
            ):
                _default_pipeline = (function_plan.fingerprint, built)
                return built
            return cached_default[1]

    key = function_plan.fingerprint
    with _pipeline_lock:
        cached = _configured_pipelines.get(key)
        if cached is not None and _pipeline_reusable(cached):
            _configured_pipelines.move_to_end(key)
            return cached
    built = build_pdf_pipeline(progress=None, onnx_runtime=state)
    with _pipeline_lock:
        cached = _configured_pipelines.get(key)
        if cached is None or not _pipeline_reusable(cached):
            cached = built
            _configured_pipelines[key] = cached
            if len(_configured_pipelines) > _MAX_CONFIGURED_PIPELINES:
                _configured_pipelines.popitem(last=False)
        else:
            _configured_pipelines.move_to_end(key)
        return cached


DOCUMENT_MAX_BATCH_ROWS = 64
"""Pages per RecordBatch within a document. Smaller = finer LIMIT early-exit;
larger = less per-batch overhead. A document smaller than this emits a single batch."""


# See src/session/python.rs, "At a glance": concurrent parse requests.
DEFAULT_MAX_CONCURRENT_PARSES = DEFAULT_READ_DOCUMENTS_ADMISSION
"""Parse admission: cap on concurrent in-flight parse pipelines (one pipeline run
each). Bounds thread/memory fan-out when N ``read_documents`` requests
hit a shared served engine at once. Tune via ``CHOWDER_MAX_CONCURRENT_PARSES``."""


def _max_concurrent_parses() -> int:
    return read_documents_admission_limit()


_parse_sem: PipelineAdmission | None = None
_parse_sem_lock = threading.Lock()


def _parse_semaphore() -> PipelineAdmission:
    """Process-wide cap on concurrent in-flight parse pipelines, created
    lazily (double-checked, mirroring ``get_pipeline``). Held through the stream
    and actual native-worker retirement, so N concurrent ``read_documents`` requests
    (Flight clients + Python) can't each fork a full thread-DAG over the
    shared singleton stages."""
    global _parse_sem
    if _parse_sem is not None:
        return _parse_sem
    with _parse_sem_lock:
        if _parse_sem is None:
            _parse_sem = PipelineAdmission(_max_concurrent_parses())
    return _parse_sem


def _run_documents(
    units: Iterator[WorkUnit[bytes]],
    *,
    progress: ProgressSink | None = None,
    onnx_runtime: OnnxRuntimeState | OnnxRuntimeConfig | None = None,
    _admission: PipelinePermit | None = None,
) -> Iterator[Any]:
    """Run a stream of single-document units through the chowder pipeline, yielding outputs
    (``WorkUnit[DocumentEnvelope]`` / ``ErrorEnvelope``) as each document completes.

    The DAG is driven by the native ``flume`` runtime (``src/pipeline_rt.rs``): one OS thread per
    Stage, bounded GIL-free channels between them, pulling ``units`` lazily so a large glob stays
    memory-bounded. It is the only driver.

    ``progress`` is retained by runtime state and conditional stages so artifact acquisition
    can be announced when routed page work first needs a model. The parse bar is driven by
    ``on_doc``, above this.

    Test seam: monkeypatched in unit tests to avoid the ML pipeline.
    """
    from chowder._native import run_pipeline

    return iter(
        run_pipeline(
            get_pipeline(progress=progress, onnx_runtime=onnx_runtime),
            units,
            admission=_admission,
        )
    )


def _full_batches(
    envelope: DocumentEnvelope, *, source: str, max_batch_rows: int
) -> Iterator[pa.RecordBatch]:
    """Yield full-``PAGE_SCHEMA`` batches for one document's (or document shard's) pages, chunked
    to ``max_batch_rows`` pages each. Page numbers are global (``envelope.page_offset`` anchors a
    shard in its document).

    The assembly is Rust (``src/pdf/parse/page_batch.rs``): the
    envelope is a native struct and its markdown a native render, so arrow-rs builders are filled
    directly and a parsed page never becomes a Python dict.

    STREAMING — the native side renders a chunk per ``__next__``, so this stays a generator and a
    ``LIMIT`` that stops after the first batch never renders the rest of the document. Totality
    lives inside the iterator: a page whose render throws becomes a flagged placeholder row, which
    is what lets it be lazy (a caller can't unwind after batches are handed out).
    """
    for batch in envelope_to_batches(envelope, source, max_batch_rows):
        # Arrow PyCapsule import is zero-copy; downstream stamping/caching stays on pyarrow types.
        yield pa.record_batch(batch)


def _document_failure_batches(*, source: str, error: str) -> list[pa.RecordBatch]:
    """One uncached failure row for a document whose page tree could not be opened.

    Page identity is unknown, not page 1 of a fictitious one-page document.
    Reuse the page failure assembly for all other columns.
    """
    batches = _placeholder_batches(source=source, pages=1, pages_total=1, error=error)
    return [
        batch.set_column(
            PAGE_SCHEMA.get_field_index("page_number"),
            PAGE_SCHEMA.field("page_number"),
            pa.nulls(1, pa.int64()),
        ).set_column(
            PAGE_SCHEMA.get_field_index("page_count"),
            PAGE_SCHEMA.field("page_count"),
            pa.nulls(1, pa.int64()),
        )
        for batch in batches
    ]


def _placeholder_batches(
    *,
    source: str,
    pages: int,
    pages_total: int,
    error: str,
    max_batch_rows: int = DOCUMENT_MAX_BATCH_ROWS,
) -> list[pa.RecordBatch]:
    """Flagged placeholder rows for a document that could not be rendered at all — **one row per
    page the envelope carried**, built by the same native assembly so a row can't drift from a real
    one. ``error`` is the render failure's message, published on every row as
    ``metadata['error']``.

    Totality here is per PAGE, not per document, and three surfaces enumerate those pages
    independently: the scan (one row per page), ``count_document_pages`` (the ``count(*)`` probe —
    the pdfium page tree), and :func:`_page_skeleton_batches` (the metadata-only projection, that
    same tree). Emitting a SINGLE row made all three disagree for one failed document —
    ``count(*)`` said N while ``SELECT content`` returned 1, and ``SELECT source, page`` said N
    while ``SELECT source, content`` said 1 — the PROJECTION changed the row count, which SQL
    forbids.

    ``pages`` is the ENVELOPE's page count, not ``pages_total``: under a truncating LIMIT budget a
    successful render of the same envelope would also have emitted fewer than ``pages_total`` rows,
    so mirroring it keeps the failed and successful paths identical. ``pages_total`` still rides the
    manifest column, and every row is flagged ``incomplete`` (never cached).

    Calls the assembly DIRECTLY rather than through ``_full_batches``: this is the handler for a
    ``_full_batches`` failure, and routing the recovery back through the thing that just failed
    would be circular."""
    envelope = DocumentEnvelope(
        # The placeholder assembler does not read doc_id. Keep the internal content-identity field
        # intentionally empty rather than mislabeling the user-facing source path as an identity.
        doc_id="",
        page_count=pages,
        pages=[
            PageResult(route="FAILED", worker_id="failed-render", error=error) for _ in range(pages)
        ],
        incomplete=True,
        pages_total=pages_total,
    )
    # Chunked like a real render, so an 11k-page document's failure doesn't build one giant batch.
    return [pa.record_batch(b) for b in envelope_to_batches(envelope, source, max_batch_rows)]


# Loop-invariant plumbing for ``_stamp``, derived once from the schema: the
# metadata struct's field list and the index of its serve-time-mutable child.
_META_FIELDS = [
    PAGE_SCHEMA.field("metadata").type.field(j)
    for j in range(PAGE_SCHEMA.field("metadata").type.num_fields)
]
_META_CACHED_IDX = [f.name for f in _META_FIELDS].index("cached")


def _stamp(batch: pa.RecordBatch, *, source: str, cached: bool) -> pa.RecordBatch:
    """Overwrite the ``source`` column and the ``metadata.cached`` field —
    used on cache hits, where the stored path may be stale (file
    renamed/moved) and ``cached`` must reflect that this row was served from
    disk. ``cached`` lives inside the ``metadata`` struct, so the struct
    column is rebuilt with that one child swapped."""
    n = batch.num_rows
    i_src = batch.schema.get_field_index("source")
    batch = batch.set_column(i_src, PAGE_SCHEMA.field("source"), pa.repeat(source, n))

    i_meta = batch.schema.get_field_index("metadata")
    meta = batch.column(i_meta)
    children = [
        pa.repeat(cached, n) if j == _META_CACHED_IDX else meta.field(j)
        for j in range(len(_META_FIELDS))
    ]
    rebuilt = pa.StructArray.from_arrays(children, fields=_META_FIELDS)
    return batch.set_column(i_meta, PAGE_SCHEMA.field("metadata"), rebuilt)


def _replay_cached_doc(
    digest: str, *, source: str, proj: list[str], cache_dir: str | Path | None
) -> list[pa.RecordBatch] | None:
    """Buffer a cached document's stamped+projected page batches, or ``None`` on a cache
    MISS or a stale/corrupt entry (caller re-parses either way; ``open_reader`` owns
    the miss semantics, including dropping stale-schema entries).

    ``open_reader`` validates the descriptor and schema header up front; the streaming checksum and
    Arrow body are finalized during ITERATION. Buffering the whole document
    (rather than streaming straight to the consumer) lets a mid-stream failure fall back
    cleanly to a fresh parse — no half-emitted-then-re-parsed duplication, and never a
    crash, honoring ``open_reader``'s "corrupt → miss, not crash" contract. Positively corrupt
    entries
    are conditionally retired only while their observed generation remains current; transient
    I/O failures are non-destructive misses. Per-document materialization matches the parse path
    (``_drive_pipeline``)."""
    reader = _cache.open_reader(digest, cache_dir=cache_dir)
    if reader is None:
        return None
    try:
        return [_stamp(b, source=source, cached=True).select(proj) for b in reader]
    except QueryCancelledError:
        raise
    except (pa.ArrowInvalid, OSError) as exc:
        _log.warning("corrupt cache for %s (%r); dropping it and re-parsing", source, exc)
        return None
    finally:
        reader.close()


class _DocumentProgress:
    """Document-grain accounting for one parse phase."""

    def __init__(
        self,
        progress: ProgressSink | None,
        *,
        total: int | None,
        scan_progress: Any = None,
    ) -> None:
        self.reporter = resolve_reporter(progress)
        self.phase_id = self.reporter.start_phase(
            "Parse",
            total=total,
            unit="document",
            kind="parse",
            label="Read documents",
            phase_id=SOURCE_PROGRESS_PHASE_IDS["document"],
            unique=True,
        )
        _bind_scan_progress(scan_progress, self.phase_id)
        # Shards complete out of order, so progress must deduplicate by source.
        self.seen: set[str] = set()
        self._lock = threading.Lock()

    def __call__(
        self,
        source: str,
        doc_pages: int,
        *,
        cached: bool = False,
        metadata_only: bool = False,
    ) -> None:
        with self._lock:
            first = source not in self.seen
            self.seen.add(source)
        self.reporter.advance(
            self.phase_id,
            1 if first else 0,
            metrics={
                "pages": doc_pages,
                "cached_documents": int(cached and first),
                "parsed_documents": int(not cached and not metadata_only and first),
                "metadata_documents": int(metadata_only and first),
            },
        )


def _parse_progress(
    progress: ProgressSink | None,
    *,
    total: int | None,
    scan_progress: Any = None,
) -> _DocumentProgress:
    """Start the ``Parse`` phase and return its per-document tick — shared by both doc-sources (the
    glob path and the lazy blob/remote path). ``total`` is the file count when known for free (the
    glob), or ``None`` for a lazy blob stream (never pre-walked) → a count-up display.

    **DEDUPED BY ``source``, because the tick is per-ENVELOPE, not per-document.** A document over
    ``CHOWDER_SHARD_PAGES`` explodes into shards, and ``DrivePipeline`` fires ``on_doc`` once per
    shard envelope (``src/pdf/parse/drive_pipeline.rs`` — it ticks before handing the batches out,
    so a satisfied LIMIT can't skip the boundary document). Counting each of those as a document
    made a single sharded doc report ``3/1``. So the DOCUMENT counter and the per-document metrics
    advance on first sight of a ``source`` only, while ``pages`` accumulates from EVERY shard — the
    page total stays whole for a doc whose shards land out of order and interleaved with other
    docs."""
    return _DocumentProgress(progress, total=total, scan_progress=scan_progress)


def count_document_pages(pattern: str, *, max_bytes: int | None = None) -> int:
    """EXACT row count for ``read_documents(pattern)`` WITHOUT parsing — the metadata-only **count
    probe**. A document's rows are its PAGES, and pdfium reads a PDF's page count from the page tree
    cheaply (no OCR / layout / render — the 83%-ML pipeline skipped). Sums page counts over
    matching, non-oversized files (an unloadable PDF contributes one failure row), so
    ``count(*)`` can be answered without the ONNX pipeline.

    This is EXACT (not an estimate): ``read_documents`` is total over pages — the reducer emits one
    row per page for every openable document (a failed/dropped page becomes a flagged placeholder
    row, and a wholesale render failure one per page, never lost), so the emitted row count always
    equals this probe. An unloadable PDF contributes one row with unknown page identity.

    ``max_bytes`` overrides the size cap the count is taken under. The caller must pass the cap that
    will ACTUALLY gate the scan: for a REMOTE engine that is the SERVER's, since the client ships
    every file it globs and the server is the only side that skips (see
    ``SourceRegistry.count_probe``). ``None`` = this process's own ``CHOWDER_MAX_FILE_MB``, which is
    right for a local scan because one host then owns every skip gate.
    See ``src/count_star.rs``."""
    from chowder.pdf._pdfium import page_count_path

    max_bytes = _max_file_bytes() if max_bytes is None else max_bytes
    total = 0
    for path in _expand_source_glob(pattern, DOCUMENT_EXTS):
        raise_if_cancelled()
        try:
            if path.stat().st_size > max_bytes:
                continue
        except OSError:
            continue
        try:
            n = page_count_path(path)
        except OSError:
            continue  # Unreadable sources are skipped by the full parse feed too.
        raise_if_cancelled()
        total += 1 if n is None else n
    return total


# Only an upper page bound can safely reduce per-document parsing.
DOCUMENT_PUSHDOWN_COLS = ("page_number",)


def _page_ceiling(filters: list[tuple[str, str, Any]] | None) -> int | None:
    """The max 1-based ``page_number`` to explode — ``WHERE page_number <= 5`` stops each doc's
    parse after page 5
    (skipping the later-page ONNX parse). A ``page_number >= j`` lower bound is deferred (it can't
    stop the
    parse early AND would break the reducer's cross-page boilerplate evidence) — see the shared
    helper."""
    return _pushed_upper_ceiling(filters, "page_number")


def _explode_meta(budget: RowBudget | None, page_ceiling: int | None) -> dict[str, Any]:
    """The per-``WorkUnit`` explode metadata `DecomposeStage` reads off each parent: the stream's
    ``RowBudget`` (LIMIT pushdown) and/or the per-doc page cap (``WHERE page_number <= k``
    pushdown). Both
    are set only when present; a fresh dict per unit (see ``pipeline/budget.py``)."""
    meta: dict[str, Any] = {}
    if budget is not None:
        meta[ROW_BUDGET_KEY] = budget
    if page_ceiling is not None:
        meta[EXPLODE_CEILING_KEY] = page_ceiling
    return meta


def _page_skeleton_batches(
    paths: list[Path],
    *,
    proj: list[str],
    limit: int | None,
    max_batch_rows: int,
    on_doc: Callable[[str, int], None],
) -> Iterator[pa.RecordBatch]:
    """Page-skeleton rows for a METADATA-ONLY projection (mechanism #2 of
    lazy-to-query-granularity): one row per page of every openable document, built from the pdfium
    page-tree probe alone — no ONNX parse, no render, no content hash, no cache. Emits exactly the
    rows a full scan would for these columns: ``read_documents`` is TOTAL over pages, and the
    skip/count semantics here mirror :func:`count_document_pages` (oversize → skipped; unloadable →
    one failure row). ``limit`` bounds rows like the parse path's static budget (the boundary
    document simply emits fewer rows, in page order).

    The SELECTION — which files get probed at all, the size cap, the page-tree probe, the batch
    chunking and the global page numbering — is ``SkeletonBatches`` in
    ``src/pdf/parse/skeleton.rs``. What stays here is the PROGRESS observation: the tick belongs in
    a ``finally`` so a LIMIT that closes the stream mid-document still counts that document, and the
    Rust equivalent of that ``finally`` is ``Drop``, which may fire off-GIL under GC — calling
    Python there is exactly what ``native-python-finalization.md`` forbids. Progress is a
    side-observer of this stream, not something the producer owns.

    So the iterator reports ``(source, batch)`` per batch and ``(source, None)`` for a document that
    produced no rows: a 0-page PDF still has to be COUNTED, and a stream of batches alone cannot say
    "this document existed and was empty"."""
    from chowder._native import SkeletonBatches

    source: str | None = None
    doc_pages = 0
    try:
        for src, batch in SkeletonBatches(
            [str(p) for p in paths], proj, limit, max_batch_rows, _max_file_bytes()
        ):
            if src != source:
                if source is not None:
                    on_doc(source, doc_pages)
                source, doc_pages = src, 0
            if batch is None:
                continue
            out = pa.record_batch(batch)
            # Count before yielding so early generator closure retains delivered-page progress.
            doc_pages += out.num_rows
            yield out
    finally:
        if source is not None:
            on_doc(source, doc_pages)


def iter_document_batches(
    pattern: str,
    *,
    columns: list[str] | None = None,
    cache_dir: str | Path | None = None,
    max_batch_rows: int = DOCUMENT_MAX_BATCH_ROWS,
    limit: int | None = None,
    filters: list[tuple[str, str, Any]] | None = None,
    budget: RowBudget | None = None,
    progress: ProgressSink | None = None,
    _onnx_runtime: OnnxRuntimeState | OnnxRuntimeConfig | None = None,
    _scan_progress: Any = None,
    _reader_config: ReaderConfig | None = None,
) -> Iterator[pa.RecordBatch]:
    """Stream page batches for every file matching ``pattern``.

    Args:
      pattern: glob (``~`` and ``**`` supported).
      columns: projection — emit only these columns, in canonical schema
        order (see ``validate_page_columns``). ``None`` = all. Unknown names raise
        ``ValueError``.
      cache_dir: override the durable result-cache root.
      max_batch_rows: pages per emitted batch within a document.
      limit: row-quota hint — a SQL ``LIMIT`` pushed into the scan. The
        consumer will stop after this many rows, so don't START work past it:
        once the quota is served, remaining files aren't probed (or parsed),
        and the parse explodes only the remaining quota's worth of pages (a
        shared ``RowBudget`` claimed by ``DecomposeStage``) — the boundary
        document is emitted ``incomplete`` and kept out of the cache. Cache
        hits are sliced to the static budget before emission.
        ``None`` = unbounded.
      budget: an EXTERNALLY-OWNED (growable) ``RowBudget`` — the dynamic parse
        budget the AI-filter conveyor grants from observed selectivity, so the
        parse is PACED to consumption (page-grain flow control under a
        ``WHERE infer(..., BOOLEAN) LIMIT k``, where the LIMIT can't push as ``limit``;
        ``src/row_budget.rs``). Mutually exclusive with
        ``limit`` in practice (the scan's limit is ``None`` under a filter); when
        given it takes precedence over deriving a static budget from ``limit``.

    Each emitted batch has the projected schema. The cache always
    stores the full schema, so projection is a column selection on the
    way out. Full schema means all columns for the produced pages; a parse budget
    can truncate page work, and partial results are not published to the cache.

    Metadata-only projection (mechanism #2): if every projected column is
    metadata (:data:`_DOCUMENT_METADATA_COLUMNS` — ``source``/``page_number``/
    ``page_count``) — e.g. ``SELECT source, page_number`` / ``count(distinct source)``
    — the parse NEVER runs: page-skeleton rows are emitted from the pdfium
    page-tree probe alone (no ONNX, no render, no content hash, no cache
    read/write). Only a content query pays the parse.

    Sources are admitted in glob order. Cached and parsed results can interleave;
    callers requiring a particular output order must use SQL ORDER BY."""
    proj = validate_page_columns(columns)
    if limit is not None and limit <= 0:
        return
    paths = _expand_source_glob(pattern, DOCUMENT_EXTS)
    if not paths:
        _warn_result_change("glob %r matched no files", pattern)
        return

    # The drain owns the shared reporter; this lazy producer only publishes observations.
    _doc_done = _parse_progress(progress, total=len(paths), scan_progress=_scan_progress)

    if not _needs_content(proj, _DOCUMENT_METADATA_COLUMNS):
        # Metadata-only projections require no parse or dynamic parse budget.
        batches = _page_skeleton_batches(
            paths,
            proj=proj,
            limit=limit,
            max_batch_rows=max_batch_rows,
            on_doc=lambda source, pages: _doc_done(source, pages, metadata_only=True),
        )
        yield from batches
        return

    if budget is None and limit is not None:
        budget = RowBudget(limit)
    width = (_reader_config or ReaderConfig()).source_concurrency
    if limit is not None:
        width = min(width, limit)
    max_bytes = _max_file_bytes()
    page_ceiling = _page_ceiling(filters)

    def produce(emit: Callable[[pa.RecordBatch], None], stop: StopToken) -> None:
        index: dict[str, tuple[str, str]] = {}

        class LocalUnits(Iterator[WorkUnit[bytes]]):
            """One owner from cache verification through the existing native document DAG.

            Prime only a path descriptor before process admission. Encoded bytes are read by
            ParseUnitFeed after the native pipeline owns its process permit. The native feeder
            closes this iterator at actual retirement, not concurrently with an active read.
            """

            def __init__(self) -> None:
                self.sources = DocumentSourceFeed(
                    (WorkUnit(payload=path, parent_id=path.stem) for path in paths), width
                )
                self.ready: WorkUnit[Path] | None = None
                self.closed = False

            def _next_miss(self) -> WorkUnit[Path] | None:
                while not stop.is_set() and not (budget is not None and budget.spent):
                    root = next(self.sources, None)
                    if root is None:
                        break
                    source = str(root.payload)
                    cache_pass = CacheReplayPass(source, proj, cache_dir, max_bytes)
                    hit = False
                    pages = 0
                    try:
                        for _, batch in cache_pass:
                            hit = True
                            if batch is None:
                                continue
                            # A static LIMIT funds cached and parsed pages from the same quota.
                            # Growable budgets still meter expensive parsing, not cheap cache hits.
                            if budget is not None and not budget.growable:
                                claimed = budget.take(batch.num_rows)
                                if not claimed:
                                    break
                                batch = batch.slice(0, claimed)
                            pages += batch.num_rows
                            emit(batch)
                            if stop.is_set() or (budget is not None and budget.spent):
                                break
                    finally:
                        if hit:
                            _doc_done(source, pages, cached=True)
                    if cache_pass.missed:
                        return root
                    # Served from the cache or skipped: no parse output will release its slot.
                    release_document_source(root)
                    del root
                self.close()
                return None

            def prime(self) -> bool:
                self.ready = self._next_miss()
                return self.ready is not None

            def __iter__(self) -> LocalUnits:
                return self

            def __next__(self) -> WorkUnit[bytes]:
                while not self.closed:
                    root, self.ready = self.ready, None
                    if root is None:
                        root = self._next_miss()
                    if root is None:
                        break
                    parsed = next(
                        ParseUnitFeed([str(root.payload)], index, budget, page_ceiling, max_bytes),
                        None,
                    )
                    if parsed is not None:
                        # Keep the read-time digest/index identity (including the TOCTOU guard),
                        # while carrying the original source credit into all downstream shards.
                        return parsed.replace(metadata={**parsed.metadata, **root.metadata})
                    release_document_source(root)
                    del root
                self.close()
                raise StopIteration

            def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    self.ready = None
                    self.sources.close()

        units = LocalUnits()
        try:
            if not units.prime():
                return  # every source hit/skipped: no model pipeline or parse permit needed
        except BaseException:
            units.close()
            raise
        with contextlib.closing(
            _drive_pipeline(
                units,
                index=index,
                proj=proj,
                cache_dir=cache_dir,
                max_batch_rows=max_batch_rows,
                on_doc=_doc_done,
                progress=progress,
                onnx_runtime=_onnx_runtime,
            )
        ) as pages:
            for batch in pages:
                emit(batch)
                if stop.is_set():
                    break

    yield from _threaded_batch_stream(produce)


class _ShardSpool:
    """Assembles a multi-shard document's cache entry on DISK, off the hot path.

    Shard envelopes complete in any order; each complete shard's full-schema
    batches are spooled to a temp file (the spool adds no doc-sized buffering —
    transient memory is one shard's batches, which the emission path has
    already materialized), and
    once the spooled rows cover the doc's ``pages_total`` the parts are merged
    — in page order — into ONE standard cache entry via ``cache.write``. The
    cache format and replay path are untouched: a sharded doc's entry is
    indistinguishable from a normal one, and the unified catalog budget applies
    to it like any other. Spool files live in the system temp dir, outside the
    result-cache publication protocol and its staging cleanup, and are
    deleted after the merge, on poisoning (a truncated/failed shard means the
    doc can never be complete), and on stream close (``GeneratorExit`` /
    exhaustion), so an abandoned stream leaks nothing.
    """

    def __init__(self, *, cache_dir: str | Path | None) -> None:
        self._cache_dir = cache_dir
        self._parts: dict[str, dict[int, tuple[str, int]]] = {}
        self._poisoned: set[str] = set()

    def add(
        self, digest: str, source: str, envelope: DocumentEnvelope, batches: list[pa.RecordBatch]
    ) -> None:
        """Spool one COMPLETE shard; merge + cache when the doc is covered."""
        if digest in self._poisoned or envelope.pages_total is None or not batches:
            return
        path: str | None = None
        try:
            fd, path = tempfile.mkstemp(prefix="chowder-shard-spool-", suffix=".arrow")
            with os.fdopen(fd, "wb") as sink, ipc.new_stream(sink, PAGE_SCHEMA) as writer:
                for batch in batches:
                    writer.write_batch(batch)
        except BaseException as exc:
            if path is not None:
                _unlink_quiet(path)
            if isinstance(exc, QueryCancelledError) or not isinstance(exc, OSError):
                raise
            _log.warning("shard spool write failed for %s: %r", source, exc)
            self.poison(digest)
            return
        parts = self._parts.setdefault(digest, {})
        stale = parts.get(envelope.page_offset)
        if stale is not None:
            _unlink_quiet(stale[0])
        parts[envelope.page_offset] = (path, envelope.page_count)
        if sum(rows for _, rows in parts.values()) >= envelope.pages_total:
            self._merge(digest, source)

    def poison(self, digest: str) -> None:
        """This doc can never be cached this stream (truncated / failed
        shard / spool error) — drop its parts and refuse later ones."""
        self._poisoned.add(digest)
        self._drop(digest)

    def close(self) -> None:
        """Delete every unmerged part (stream closed or exhausted)."""
        for digest in list(self._parts):
            self._drop(digest)

    def _merge(self, digest: str, source: str) -> None:
        parts = self._parts.pop(digest)

        def _ordered() -> Iterator[pa.RecordBatch]:
            for offset in sorted(parts):
                with ipc.open_stream(parts[offset][0]) as reader:
                    yield from reader

        try:
            _cache.write(digest, _ordered(), cache_dir=self._cache_dir)
        except QueryCancelledError:
            raise
        except (OSError, pa.ArrowInvalid) as exc:
            _log.warning("shard-merge cache write failed for %s: %r", source, exc)
        finally:
            for path, _ in parts.values():
                _unlink_quiet(path)

    def _drop(self, digest: str) -> None:
        parts = self._parts.pop(digest, None)
        if parts:
            for path, _ in parts.values():
                _unlink_quiet(path)


def _unlink_quiet(path: str) -> None:
    with contextlib.suppress(OSError):
        os.unlink(path)


def _drive_pipeline(
    units: Iterator[WorkUnit[bytes]],
    *,
    index: dict[str, tuple[str, str]],
    proj: list[str],
    cache_dir: str | Path | None,
    max_batch_rows: int,
    on_doc: Callable[[str, int], None] | None = None,
    progress: ProgressSink | None = None,
    onnx_runtime: OnnxRuntimeState | OnnxRuntimeConfig | None = None,
    cache_results: bool = True,
    source_done: bool = False,
) -> Generator[pa.RecordBatch | SourceDone]:
    """Drive a lazy stream of cache-miss ``units`` through the one
    native ``flume`` runtime — explode docs→pages, run the stages (inter- and
    intra-document parallel, bounded in-flight), reduce back to a document
    (or document shard) — and yield each completed envelope's projected
    ``PAGE_SCHEMA`` batches (and write the cache: directly for a complete
    single-shard doc; via the disk-backed ``_ShardSpool`` merge for a
    multi-shard one, so huge docs cache without doc-sized producer memory).
    Server compute supplies no cache owner via ``cache_results=False``; it reuses
    the same driver without publication or spool allocation. With ``source_done``, a
    ``SourceDone`` follows each document's last page, after all of its shards.

    ``index`` maps each unit's ``unit_id`` → its ``(source, digest)``; the
    feeder populates it as it yields units, and the reducer's envelopes map
    back to their source here via ``source_unit_id`` (multi-shard docs) or
    ``doc_id`` (== the parent unit's ``unit_id``, set by DecomposeStage).

    The engine-uniform half: the glob and blob doc-sources both feed it; only
    the unit *feeder* (paths-on-disk vs bytes-on-the-wire) differs."""
    permit: PipelinePermit | None = None
    spool = _ShardSpool(cache_dir=cache_dir) if cache_results else None
    run: Iterator[Any] | None = None
    # Generator teardown owns spool cleanup, including early LIMIT closure. Do not
    # move it into an off-GIL/GC Rust Drop; see src/python_bridge/finalization.rs.
    try:
        permit = _parse_semaphore().acquire()
        assert permit is not None  # blocking acquisition returns a permit or raises cancellation
        run = _run_documents(units, progress=progress, onnx_runtime=onnx_runtime, _admission=permit)
        yield from DrivePipeline(
            run,
            index,
            spool,
            proj,
            cache_dir,
            max_batch_rows,
            on_doc,
            source_done,
        )
    finally:
        try:
            # Before handoff (including a cancelled permit wait), the caller still owns input.
            # After handoff the native feeder retires it; never close a concurrently active feed.
            close = getattr(run if run is not None else units, "close", None)
            if close is not None:
                close()
        finally:
            try:
                if spool is not None:
                    spool.close()
            finally:
                # Native workers hold their own reference. Consumer closure stops admission
                # promptly without pretending a still-running stage has retired.
                if permit is not None:
                    permit.close()


def iter_document_batches_from_blobs(
    blobs: Iterable[tuple[str, bytes] | BlobSource | DemandedSource],
    *,
    columns: list[str] | None = None,
    cache_dir: str | Path | None = None,
    max_batch_rows: int = DOCUMENT_MAX_BATCH_ROWS,
    limit: int | None = None,
    filters: list[tuple[str, str, Any]] | None = None,
    progress: ProgressSink | None = None,
    _onnx_runtime: OnnxRuntimeState | OnnxRuntimeConfig | None = None,
    _scan_progress: Any = None,
    _reader_config: ReaderConfig | None = None,
    _cache_results: bool = True,
    _remote_transport: Any = None,
    _remote_lanes: Any = None,
    _source_done: bool = False,
) -> Iterator[pa.RecordBatch | SourceDone]:
    """Stream page batches for a lazy stream of blobs — the **blob doc-source**, peer of the glob
    :func:`iter_document_batches`. Each blob is a :class:`BlobSource` (name + deferred ``read`` +
    optional ``version``); a bare ``(name, bytes)`` tuple is accepted and normalized to an eager,
    version-less source (the in-memory / wire feed).

    **Two-level cache.** A versioned blob (an object-store ``(uri, etag)``) first probes the URI
    index: an unchanged object already parsed replays from the content cache WITHOUT calling
    ``read`` — the network GET is skipped entirely. On a URI miss the bytes are fetched and probed
    in the content cache (addressed by their SHA-256, so identical content replays across a
    uri/version change and the local↔remote move); a genuine miss is parsed and cached, and the
    ``(uri, etag) → digest`` mapping recorded for next time. A version-less blob (the Flight feed,
    bytes in hand) skips the URI level. Reference-server calls set the internal
    ``_cache_results=False`` policy: no lookup, cache-only hashing, indexing or
    publication occurs there. Local/client blob calls retain the two-level cache.

    ``limit`` is the pushed-down ``LIMIT`` carried OVER THE WIRE (the remote
    page-grain pushdown): the server installs a static ``RowBudget(limit)`` that
    ``DecomposeStage`` claims, so a parse over the wire explodes only ``limit``
    pages instead of the whole upload (the boundary doc emits ``incomplete``).
    Backpressure still bounds the parse when ``limit`` is ``None`` (e.g. a
    ``WHERE infer`` LIMIT, which can't push) — the client's early-exit cooperatively stops admitted
    work; ``limit`` supplies
    a page-grain quota.

    Same engine downstream (explode→stages→reduce, bounded in-flight); the only
    difference is the bytes arrive in-memory (over the wire, in the remote/hybrid
    path), so the server never reads the caller's filesystem. Cache hits replay on a fast path,
    merged into the same output stream as freshly parsed documents. Closing the returned iterator
    (LIMIT early-exit) sets ``stop``, which unwinds the parse generator (``GeneratorExit``)
    and stops pulling ``blobs``. Remote uploads use cooperative stop/drain/half-close
    teardown for already-admitted sources; closing this iterator does not retract their grants.

    Why a worker thread (vs the glob source's inline ``yield from``): the blob feed does
    blocking ``RemoteSource`` I/O (``block_on`` — fatal on the tokio poll thread) and the
    parse is heavy, so this source reuses :func:`_threaded_batch_stream` and
    :func:`_parallel_source_stream`. A native source credit is acquired before cache verification
    or GET and follows a miss through the existing single document DAG. A finished GET does not
    release a source that is still parsing. Cache hits replay through the same bounded output
    queue. Reader concurrency bounds whole admitted sources, not just simultaneous fetches."""
    proj = validate_page_columns(columns)
    if limit is not None and limit <= 0:
        return
    # Shared across sources: local parsing charges DecomposeStage; replay,
    # metadata skeletons and remote results charge their emitted rows here.
    budget = RowBudget(limit) if limit is not None else None
    page_ceiling = _page_ceiling(filters)
    max_bytes = _max_file_bytes()
    metadata_only = not _needs_content(proj, _DOCUMENT_METADATA_COLUMNS)
    remote = None
    if _remote_transport is not None:
        from .document_remote import RemoteDocumentCompute

        remote = RemoteDocumentCompute(_remote_transport, _remote_lanes)
        max_bytes = min(max_bytes, remote.max_file_bytes)
    index: dict[str, tuple[str, str]] = {}

    # Do not pre-walk this lazy stream for a total. Freshly parsed documents tick
    # before their batches are handed out, preserving the boundary document on LIMIT.
    # Cache replay ticks in finally after emitting batches, including on early exit.
    _doc_done = _parse_progress(progress, total=None, scan_progress=_scan_progress)
    window: int | Callable[[], int]
    if remote is None:
        window = (_reader_config or ReaderConfig()).source_concurrency
    elif _reader_config is None:
        # Offloaded parsing: the servers' advertised windows are their capacity. The local default
        # is sized for local reads and would leave the servers' admitted slots empty. Under a GPU
        # reservation the window is the document stage's, which rises as its lanes are granted.
        window = remote.live_window
    else:
        configured = _reader_config.source_concurrency
        live_window = remote.live_window
        window = lambda: min(configured, live_window())  # noqa: E731

    def _produce(emit: Callable[[pa.RecordBatch], None], stop: StopToken) -> None:
        def _replay_hit(digest: str, name: str) -> bool:
            """Replay cached pages for ``digest`` if present (emitting them), returning ``True`` on
            a hit. Stops emitting if the consumer walked away (``stop``); the caller's next ``stop``
            check then unwinds."""
            cached = _cache.open_verified_reader(
                digest,
                cache_dir=cache_dir,
                schema=PAGE_SCHEMA,
                check_cancelled=raise_if_cancelled,
            )
            if cached is None:
                return False
            doc_pages = 0
            try:
                for batch in cached:
                    if budget is not None:
                        claimed = budget.take(batch.num_rows)
                        if claimed == 0:
                            break
                        batch = batch.slice(0, claimed)
                    emit(_stamp(batch, source=name, cached=True).select(proj))
                    doc_pages += batch.num_rows
                    if stop.is_set():
                        break
            finally:
                cached.close()
                # A cache hit is a completed doc — tick even on early-exit.
                _doc_done(name, doc_pages, cached=True)
            if _source_done and not stop.is_set():
                emit(SourceDone(name))
            return True

        def _sources() -> Iterator[WorkUnit[BlobSource | DemandedSource]]:
            """Descriptors only. Admission precedes cache verification, GET and hashing, and a
            demanded source's grant: it is named when it arrives, in ``_prepare``."""
            for raw in blobs:
                if stop.is_set() or (budget is not None and budget.spent):
                    return
                blob = raw if isinstance(raw, DemandedSource) else _as_blob_source(raw)
                yield WorkUnit(
                    payload=blob,
                    parent_id="" if isinstance(blob, DemandedSource) else Path(blob.name).stem,
                    metadata=_explode_meta(budget, page_ceiling),
                )

        def _prepare(unit: WorkUnit[BlobSource | DemandedSource]) -> Iterator[WorkUnit[bytes]]:
            # An admitted source that never reaches the parse DAG (a cache hit, a skipped or
            # never-arriving source) returns its slot here; one that does releases it when its
            # output is consumed. Remote and metadata-only reads take no slot, so for them this
            # releases nothing.
            handed_off = [False]
            try:
                yield from _prepare_admitted(unit, handed_off)
            finally:
                if not handed_off[0]:
                    release_document_source(unit)

        def _prepare_admitted(
            unit: WorkUnit[BlobSource | DemandedSource], handed_off: list[bool]
        ) -> Iterator[WorkUnit[bytes]]:
            if stop.is_set() or (budget is not None and budget.spent):
                return
            if isinstance(unit.payload, DemandedSource):
                arrived = unit.payload.receive()
                if arrived is None:
                    return
                unit = unit.replace(payload=arrived, parent_id=Path(arrived.name).stem)
                blob = arrived
            else:
                blob = unit.payload
            # Reject known oversize sources before trusting a version hint.
            if blob.size is not None and _skip_oversize(blob.name, blob.size, max_bytes):
                return
            if _cache_results and blob.version is not None:
                hint = _cache.uri_index_get(blob.name, blob.version, cache_dir=cache_dir)
                if hint is not None and _replay_hit(hint, blob.name):
                    return
            payload = blob.read()
            raise_if_cancelled()
            # Local adapters use empty bytes to signal a skipped/disappeared nonempty source.
            # A declared zero-byte source is instead an unopened PDF and needs its failure row.
            if (not payload and blob.size != 0) or _skip_oversize(
                blob.name, len(payload), max_bytes
            ):
                return
            if metadata_only:
                from chowder._native import SkeletonBatches
                from chowder.pdf._pdfium import page_count

                count = page_count(payload)
                if count is None:
                    if budget is None or budget.take(1):
                        for batch in _document_failure_batches(
                            source=blob.name,
                            error="decompose: PdfiumError: pdfium: could not open the document",
                        ):
                            emit(batch.select(proj))
                        _doc_done(blob.name, 0, metadata_only=True)
                    if _source_done:
                        emit(SourceDone(blob.name))
                else:
                    ceiling = min(
                        value for value in (limit, page_ceiling, count) if value is not None
                    )
                    if budget is not None:
                        ceiling = budget.take(ceiling)
                    pages = 0
                    for _, native_batch in SkeletonBatches.from_count(
                        blob.name, count, proj, ceiling, max_batch_rows
                    ):
                        if native_batch is not None:
                            batch = pa.record_batch(native_batch)
                            pages += batch.num_rows
                            emit(batch)
                    _doc_done(blob.name, pages, metadata_only=True)
                    if _source_done:
                        emit(SourceDone(blob.name))
                return
            digest = _cache.sha256_of_bytes(payload) if _cache_results else ""
            if _cache_results and blob.version is not None:
                _cache.uri_index_put(blob.name, blob.version, digest, cache_dir=cache_dir)
            elif _cache_results and blob.hint is not None:
                # A lookup hint for the next query's cache probe (remote_scan_needs_parse).
                _cache.source_hint_put(blob.name, blob.hint, digest, cache_dir=cache_dir)
            if _cache_results and _replay_hit(digest, blob.name):
                return
            if remote_stream is not None:
                # The query's one remote exchange takes this miss when the receiver grants it.
                remote_stream.submit(blob.name, payload, digest)
                return
            index[unit.unit_id] = (blob.name, digest)
            _log.info("parsing %s (sha256=%s)", blob.name, digest[:12])
            # The original source's processing token follows the carrier through the one DAG;
            # finishing this GET worker does not return the whole-source admission credit.
            handed_off[0] = True
            yield unit.replace(payload=payload)

        emitted: dict[str, int] = {}

        def _remote_pages(name: str, batch: pa.RecordBatch) -> bool:
            """Emit a document's remote pages; False once LIMIT is spent or the consumer left."""
            if budget is not None:
                claimed = budget.take(batch.num_rows)
                if claimed == 0:
                    return False
                batch = batch.slice(0, claimed)
            emit(batch.select(proj))
            emitted[name] = emitted.get(name, 0) + batch.num_rows
            return not stop.is_set()

        def _remote_done(name: str, rows: int, confirmed: bool) -> None:
            _doc_done(name, emitted.pop(name, 0))  # progress counts pages handed out
            # A forwarding server relays its receiver's confirmation, never its own guess.
            if confirmed and _source_done:
                emit(SourceDone(name))

        remote_stream = (
            _RemoteDocumentStream(
                remote,
                window=window,
                limit=limit,
                filters=filters,
                cache_dir=cache_dir,
                cache_results=_cache_results,
                pages=_remote_pages,
                done=_remote_done,
            )
            if remote is not None
            else None
        )

        def _units() -> Iterator[WorkUnit[bytes]]:
            assert isinstance(window, int)  # local parsing has a fixed window
            feed = DocumentSourceFeed(_sources(), window)
            with contextlib.closing(
                _parallel_source_stream(feed, _prepare, window=window)
            ) as units:
                yield from units

        pages: Generator[pa.RecordBatch] | None = None
        try:
            if remote is not None or metadata_only:
                # Source workers carry each source through cache lookup, then hand a miss to the
                # query's one remote exchange; no separate admission/feed is needed.
                with contextlib.closing(
                    _parallel_source_stream(_sources(), _prepare, window=window)
                ) as work:
                    for _ in work:
                        pass
                if remote_stream is not None and not stop.is_set():
                    remote_stream.finish()
                return
            pages = _drive_pipeline(
                _units(),
                index=index,
                proj=proj,
                cache_dir=cache_dir,
                max_batch_rows=max_batch_rows,
                on_doc=_doc_done,
                progress=progress,
                onnx_runtime=_onnx_runtime,
                cache_results=_cache_results,
                source_done=_source_done,
            )
            for batch in pages:
                emit(batch)
                if stop.is_set():
                    break
        finally:
            if remote_stream is not None:
                remote_stream.close()
            if pages is not None:
                pages.close()  # GeneratorExit → the pipeline → _units → stop pulling `blobs`

    yield from _threaded_batch_stream(_produce)


def local_document_blobs(pattern: str) -> Iterator[BlobSource]:
    """Deferred, pinned native reads for the remote document compute port."""
    from chowder._native import _ByteSource

    def read(path: Path) -> bytes:
        try:
            file = path.open("rb")
        except FileNotFoundError:
            return b""  # Disappeared after discovery; the blob reader skips empty input.
        with file, contextlib.closing(_ByteSource.from_fd(file.fileno())) as source:
            if _skip_oversize(path, source.size, _max_file_bytes()):
                return b""  # Grew beyond admission; skip without reading oversized bytes.
            return source.read_at(0, source.size)

    paths = _expand_source_glob(pattern, DOCUMENT_EXTS)
    if not paths:
        _warn_result_change("glob %r matched no files", pattern)
    for path in paths:
        raise_if_cancelled()
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        # The stat identity is a change detector for the cache probe, never replay authority.
        hint = f"{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"
        yield BlobSource(str(path), partial(read, path), size=stat.st_size, hint=hint)


def remote_scan_needs_parse(
    blobs: Iterable[BlobSource | DemandedSource], *, cache_dir: str | Path | None, max_bytes: int
) -> bool:
    """Whether a remote document scan over ``blobs`` needs parsing: whether some source misses the
    result cache's lookup hints. A query asks before its GPU reservation, so documents already
    parsed take no GPU (src/flight/reservation.rs, "Cached documents").

    Hints only, never content: a versioned source's URI index, else an unversioned source's stat
    hint, then one catalog lookup for the digest. No source is read or hashed (the scan still
    verifies every hit by content before replaying it), and the walk stops at the first miss. A
    source over ``max_bytes`` is skipped by the scan, so it needs nothing. A cache failure is a
    miss. The listing's own warnings are left to the scan."""
    token = _QUIET_RESULT_CHANGES.set(True)
    listing = iter(blobs)
    try:
        for raw in listing:
            raise_if_cancelled()
            if isinstance(raw, DemandedSource):
                return True  # Its bytes arrive later; nothing to look up yet.
            blob = _as_blob_source(raw)
            if blob.size is not None and blob.size > max_bytes:
                continue
            try:
                if blob.version is not None:
                    digest = _cache.uri_index_get(blob.name, blob.version, cache_dir=cache_dir)
                elif blob.hint is not None:
                    digest = _cache.source_hint_get(blob.name, blob.hint, cache_dir=cache_dir)
                else:
                    return True
                if digest is None or not _cache.contains(digest, cache_dir=cache_dir):
                    return True
            except (OSError, pa.ArrowException):
                return True
        return False
    finally:
        close = getattr(listing, "close", None)
        if close is not None:
            close()  # a lazy listing (an object store's, the Hub's) stops at the first miss
        _QUIET_RESULT_CHANGES.reset(token)


class _PageCoverage:
    """Exact, bounded cache-publication evidence for out-of-order page shards.

    Consecutive pages collapse to one interval. Excess fragmentation forfeits
    caching rather than growing an unbounded per-page set or changing results.
    """

    MAX_RANGES = 1024

    def __init__(self) -> None:
        self.ranges: list[tuple[int, int]] = []

    def add(self, page: int) -> bool:
        ranges = self.ranges
        index = bisect_left(ranges, (page, page))
        if (index and ranges[index - 1][1] >= page) or (
            index < len(ranges) and ranges[index][0] == page
        ):
            raise ValueError("duplicate remote document page identity")
        start = end = page
        if index and ranges[index - 1][1] + 1 == page:
            index -= 1
            start, _ = ranges.pop(index)
        if index < len(ranges) and ranges[index][0] == page + 1:
            _, end = ranges.pop(index)
        if len(ranges) >= self.MAX_RANGES:
            return False
        ranges.insert(index, (start, end))
        return True


class _RemoteDocument:
    """One document's remote pages: identity checks, cache staging and completion.

    Only the cache owner stages and publishes: a complete, exactly covered document is
    committed under its content digest. Cache failures never change the pages returned."""

    def __init__(
        self, name: str, digest: str, *, cache_dir: str | Path | None, cache_results: bool
    ) -> None:
        self.name = name
        self.digest = digest
        self.rows = 0
        self.total: int | None = None
        self.complete = True
        self.failed = False
        self.coverage = _PageCoverage()
        self.tracking_coverage = True
        self.writer: _cache.ExternalStreamWriter | None = None
        if cache_results:
            try:
                self.writer = _cache.ExternalStreamWriter(cache_dir=cache_dir, schema=PAGE_SCHEMA)
            except OSError as exc:
                _log.warning("document cache staging unavailable for %s: %r", name, exc)

    def accept(self, batch: pa.RecordBatch) -> pa.RecordBatch:
        """Validate this document's rows and stage them; returns the stamped batch."""
        for item in batch.select(
            ["source", "page_number", "page_count", "incomplete", "metadata"]
        ).to_pylist():
            count, number = item["page_count"], item["page_number"]
            if count is None and number is None:
                metadata = item["metadata"] or {}
                if (
                    item["source"] != self.name
                    or self.rows != 0
                    or batch.num_rows != 1
                    or item["incomplete"] is not True
                    or metadata.get("routing") != "FAILED"
                    or not metadata.get("error")
                ):
                    raise ValueError("invalid remote document failure identity")
                self.failed = True
                self.complete = False
                self.rows += 1
                self.discard()
                continue
            if (
                self.failed
                or item["source"] != self.name
                or type(count) is not int
                or type(number) is not int
                or not 1 <= number <= count
            ):
                raise ValueError("invalid remote document page identity")
            if self.total is None:
                self.total = count
            if (
                count != self.total
                or item["incomplete"] is not False
                or (item["metadata"] or {}).get("error") is not None
            ):
                self.complete = False
            self.rows += 1
            # Protocol checks cannot depend on the availability of the cache.
            # Excess fragmentation retains the existing bounded-memory policy:
            # forfeit exact coverage (and publication), not valid query rows.
            if self.tracking_coverage and not self.coverage.add(number):
                self.tracking_coverage = False
                self.discard()
                self.coverage.ranges.clear()
        batch = _stamp(batch, source=self.name, cached=False)
        if self.writer is not None:
            try:
                self.writer.write_batch(batch)
            except OSError as exc:
                _log.warning("document cache staging failed for %s: %r", self.name, exc)
                self.discard()
        return batch

    @property
    def covered(self) -> bool:
        """Every page arrived, exactly once, and none is incomplete."""
        return (
            self.complete
            and self.total is not None
            and self.rows == self.total
            and self.coverage.ranges == [(1, self.total)]
        )

    def publish(self) -> None:
        """Commit a covered document's staged pages under its digest."""
        if self.writer is not None and self.covered:
            try:
                self.writer.commit(self.digest)
            except OSError as exc:
                _log.warning("document cache publication failed for %s: %r", self.name, exc)

    def discard(self) -> None:
        abandoned, self.writer = self.writer, None
        if abandoned is not None:
            try:
                abandoned.close()
            except OSError as exc:
                _log.warning("document cache cleanup failed for %s: %r", self.name, exc)


def _source_runs(batch: pa.RecordBatch) -> Iterator[tuple[str, pa.RecordBatch]]:
    """Split a result batch into consecutive same-source runs within that batch."""
    names = batch.column("source").to_pylist()
    start = 0
    for index in range(1, len(names) + 1):
        if index == len(names) or names[index] != names[start]:
            yield names[start], batch.slice(start, index - start)
            start = index


# How long a remote stream waits before asking its lane source again after none was available.
LANE_RETRY_S = 5.0


class _RemoteDocumentStream:
    """One remote exchange per document stream (one query's documents), never one per document.

    Senders keep source and cache ownership: cache hits replay locally and never reach this
    stream. Each miss is sent through the stream's one exchange when the receiver grants it, so
    the receiver parses the query's documents in one pipeline run with its own document window.
    Returned pages are routed back to their document, whose checks, cache staging and progress
    are unchanged. A document is published only when the receiver confirms it finished
    (``parse_source_done``) and its pages cover it exactly. The exchange opens at the first
    miss; ``finish`` ends its sources and drains it; ``close`` retires it. Nothing is shared
    with any other stream.

    With ``remote.lanes``, the stream can spread over several servers: while the documents
    waiting beyond what its lanes can admit fill another server's window, it adds a lane (one
    at a time, up to ``lanes.limit``). Every lane takes the stream's next document only after
    its server grants one, so a faster or emptier server receives more. Lanes are released
    when the stream ends.

    Under a GPU reservation the exchange is the stream's scan on its query's document stage
    (``remote.staged``): its documents queue with every other scan's for the grant's lanes, and its
    own pages come back on its own per-lane exchanges. It adds no lane."""

    def __init__(
        self,
        remote: Any,
        *,
        window: int | Callable[[], int],
        limit: int | None,
        filters: list[tuple[str, str, Any]] | None,
        cache_dir: str | Path | None,
        cache_results: bool,
        pages: Callable[[str, pa.RecordBatch], bool],
        done: Callable[[str, int, bool], None],
    ) -> None:
        self._remote = remote
        self._window = window
        self._limit = limit
        self._filters = filters
        self._cache_dir = cache_dir
        self._cache_results = cache_results
        self._pages = pages
        self._done = done
        self._lock = threading.Lock()
        self._exchange: Any = None
        self._reader: threading.Thread | None = None
        self._documents: dict[str, _RemoteDocument] = {}
        self._error: BaseException | None = None
        self._stopping = False
        self._ended = False
        self._retired = False
        self._lanes: list[Any] = []  # added lanes, released when the stream ends
        # The stream's window is one bound across its lanes: each lane asks its server for a
        # share of it, and the shares never sum past it.
        self._admitted = 0
        self._growing = False
        self._no_more_lanes = remote.lanes is None
        self._next_lane_at = 0.0  # after "none available", ask again from this monotonic time
        # The stream belongs to the query, not to whichever source worker submits the first
        # miss: the exchange and its reader take the query's cancellation scope, captured here.
        self._context = contextvars.copy_context()

    def submit(self, name: str, payload: bytes, digest: str) -> None:
        """Send one cache miss. Waits (without the GIL) until the receiver can take it."""
        from chowder.engine._parse_stream import INPUT_SCHEMA

        with self._lock:
            # A failure stops the stream too: surface it to this source worker now, so the
            # query's remaining sources stop instead of being fetched and dropped.
            if self._error is not None:
                raise self._error
            if self._stopping:
                return
            ended = self._ended
        if ended:
            self._check_ended()
            return
        with self._lock:
            if name in self._documents:
                raise ValueError("duplicate document source in one remote stream")
            self._documents[name] = _RemoteDocument(
                name, digest, cache_dir=self._cache_dir, cache_results=self._cache_results
            )
            if self._exchange is None:
                share = min(self._window_now(), self._remote.source_concurrency)
                self._exchange = self._context.run(
                    self._remote.open_stream,
                    window=share,
                    limit=self._limit,
                    filters=self._filters,
                )
                self._admitted = share
                self._reader = threading.Thread(
                    target=self._context.copy().run,
                    args=(self._read,),
                    name="chowder-remote-documents",
                    daemon=True,
                )
                self._reader.start()
            exchange = self._exchange
            grow = self._wants_lane()
            if grow:
                self._growing = True
        if grow:
            threading.Thread(
                target=self._context.copy().run,
                args=(self._add_lane, exchange),
                name="chowder-remote-lane",
                daemon=True,
            ).start()
        source = pa.record_batch([[name], [payload], [len(payload)]], schema=INPUT_SCHEMA)
        try:
            exchange.send_source(source)
        except RuntimeError:
            self._check_ended()  # a graceful end returns: the miss is not needed

    def _window_now(self) -> int:
        return self._window() if callable(self._window) else self._window

    def _lane_share(self) -> int:
        """Under the lock: the window a further lane would ask for, 0 when none is left."""
        window: int = self._remote.source_concurrency
        return min(self._window_now() - self._admitted, window)

    def _wants_lane(self) -> bool:
        """Under the lock: whether documents waiting beyond the lanes' admitted windows fill
        another lane's share of the stream's window."""
        if (
            self._no_more_lanes
            or getattr(self._remote, "staged", False)
            or self._growing
            or self._stopping
            or self._ended
            or self._retired
        ):
            return False
        if time.monotonic() < self._next_lane_at:
            return False
        share = self._lane_share()
        limit: int = self._remote.lanes.limit
        return (
            1 + len(self._lanes) < limit
            and share > 0
            and (len(self._documents) - self._admitted >= share)
        )

    def _add_lane(self, exchange: Any) -> None:
        """Add lanes while they are wanted, one at a time: this is the only thread adding
        (``_growing``). After each addition growth is checked again here, since the source
        workers that would ask may all be blocked on lanes whose servers grant nothing."""
        while True:
            added = self._add_one_lane(exchange)
            with self._lock:
                self._growing = False
                if not (added and self._wants_lane()):
                    return
                self._growing = True

    def _add_one_lane(self, exchange: Any) -> bool:
        """One acquisition; whether it added a lane."""
        from .document_remote import document_contract

        lane = None
        try:
            lane = self._remote.lanes.acquire()
            if lane is None:
                # None available now (all in use, or the source's placement landed on one this
                # stream uses): ask again while the backlog lasts, as further servers start. A
                # timer asks, since every source worker may be blocked on a stalled lane and
                # no new submission would.
                with self._lock:
                    self._next_lane_at = time.monotonic() + LANE_RETRY_S
                retry = threading.Timer(
                    LANE_RETRY_S, self._context.copy().run, args=(self._retry_lane, exchange)
                )
                retry.daemon = True
                retry.start()
                return False
            contract = (self._remote.max_file_bytes, self._remote.source_concurrency)
            if document_contract(lane.transport) != contract:
                raise RuntimeError("a document lane's server has a different contract")
            with self._lock:
                # Only this thread adds lanes (``_growing``), so the share cannot shrink here.
                share = self._lane_share()
            exchange.add_lane(lane.transport, share)
            with self._lock:
                self._admitted += share
                if not self._retired:
                    self._lanes.append(lane)
                    lane = None
                    return True
            return False
        except (RuntimeError, ValueError, OSError) as error:
            # The stream continues on the lanes it has; only its speed is affected. A server's
            # refusal of an optional lane (a cap, say) is its answer, not a fault.
            if isinstance(error, SQLError) and error.status is not None:
                _log.debug("a further document lane was refused: %s", error)
            else:
                _log.warning("could not add a document lane: %s", error)
            with self._lock:
                self._no_more_lanes = True
            return False
        finally:
            if lane is not None:
                lane.release()

    def _retry_lane(self, exchange: Any) -> None:
        with self._lock:
            self._next_lane_at = 0.0  # this is the retry: the interval has passed
            grow = self._wants_lane()
            if grow:
                self._growing = True
        if grow:
            self._add_lane(exchange)

    def _release_lanes(self) -> None:
        with self._lock:
            self._retired = True
            lanes, self._lanes = self._lanes, []
        for lane in lanes:
            lane.release()
        # A leased first lane belongs to the compute port that opened the stream.
        self._remote.release()

    def _check_ended(self) -> None:
        """The exchange takes no more sources: wait for its reader, then tell a graceful end
        (stopped, or ended by the receiver at the query's LIMIT) from a failure."""
        reader = self._reader
        if reader is not None:
            while reader.is_alive():
                reader.join(CANCEL_POLL_S)
                raise_if_cancelled()
        if self._error is not None:
            raise self._error
        if self._stopping or (self._ended and self._limit is not None):
            return
        raise RuntimeError("remote document stream ended before its sources")

    @property
    def stopping(self) -> bool:
        """The stream was stopped on purpose (LIMIT, consumer close), not by a failure."""
        return self._stopping

    def _read(self) -> None:
        exchange = self._exchange
        try:
            while True:
                raise_if_cancelled()
                try:
                    batch = exchange.read()
                except StopIteration:
                    self._ended = True
                    return
                if isinstance(batch, str):
                    self._confirm(batch)
                    continue
                batch.validate(full=True)
                if not batch.schema.equals(PAGE_SCHEMA):
                    raise ValueError("invalid remote document result schema")
                for name, run in _source_runs(batch):
                    with self._lock:
                        document = self._documents.get(name)
                    if document is None:
                        raise ValueError("invalid remote document page identity")
                    if not self._pages(name, document.accept(run)):
                        self._stop()
                        return
        except BaseException as error:  # re-raised on the stream's owner by finish()
            if not self.stopping:
                self._error = error
            self._stop()

    def _confirm(self, name: str) -> None:
        """The receiver finished ``name``: publish it if exactly covered, then report it done."""
        with self._lock:
            document = self._documents.get(name)
        if document is None:
            raise ValueError("invalid remote document completion")
        document.publish()
        self._finish_document(name, confirmed=True)

    def _finish_document(self, name: str, *, confirmed: bool) -> None:
        with self._lock:
            document = self._documents.pop(name)
        document.discard()
        self._done(name, document.rows, confirmed)

    def _stop(self) -> None:
        with self._lock:
            self._stopping = True
            exchange = self._exchange
        if exchange is not None:
            exchange.close()

    def finish(self) -> None:
        """No more misses: end the exchange's sources, drain its pages, then report every
        document that is still open (filtered, limited or incomplete) as done."""
        with self._lock:
            exchange, reader = self._exchange, self._reader
        if exchange is not None:
            exchange.finish_sources()
        if reader is not None:
            while reader.is_alive():
                reader.join(CANCEL_POLL_S)
                raise_if_cancelled()
        self._release_lanes()
        if self._error is not None:
            raise self._error
        # Unconfirmed documents (stopped by LIMIT, or never finished) are done but not cached.
        for name in list(self._documents):
            self._finish_document(name, confirmed=False)

    def close(self) -> None:
        """Retire the exchange and discard any staged, unpublished pages."""
        self._stop()
        reader = self._reader
        if reader is not None:
            reader.join()
        self._release_lanes()
        with self._lock:
            documents, self._documents = list(self._documents.values()), {}
        for document in documents:
            document.discard()
