"""``DecomposeStage`` — split a PDF into per-page WorkUnit[Page] children.

The pipeline's first explode operation: takes a ``WorkUnit[bytes]`` (the
input PDF) and yields one ``WorkUnit[Page]`` per page (each carrying a
standalone single-page PDF in its payload).

Why standalone single-page PDFs (not pointers back to the parent):
- Self-contained: each Page can be processed on any process / node without
  re-opening the parent. Survives queue serialization cleanly.
- Disposable: the parent PDF bytes can be garbage-collected once decomposed.
- Trivially shardable: pages are independent; no shared mutable state.

Cost: ~1-3 ms of PDFium work per page to extract+save. Negligible vs the
downstream parsing cost (10s-100s of ms per page).

Streaming explode (chunked): pages are extracted in chunks of
``EXPLODE_CHUNK_PAGES`` and yielded between chunks, so decompose never
materializes a whole document's page-PDFs — memory is O(chunk), and queue
backpressure reaches the explode. The chunking is also the pdfium lock
discipline: ``pdfium_lock`` is held only *during* a chunk's extraction
(yielding while holding it could deadlock — decompose blocked on a full
queue while downstream pdfium stages need the lock to drain it). The parent
is re-opened per chunk (one xref parse, ~ms) so no pdfium handle is ever
held across a lock release.

Document shards: a document with more pages than ``CHOWDER_SHARD_PAGES`` (the
shard size; default ``DEFAULT_SHARD_PAGES``) is exploded into consecutive
shards of at most that many pages. Each shard gets a synthetic parent key
(``{unit_id}#s{j}``) so the reducer fences, runs the cross-page boilerplate pass, and
emits *per shard* — bounding reducer memory by the shard size while every
page of an arbitrarily large document still parses (large docs used to be
skipped outright). Children carry ``DOC_PAGES_TOTAL_KEY`` (the whole doc's
page count) and ``SHARD_PAGE_OFFSET_KEY`` (the shard's global start page) so
global page numbers and doc-level completeness survive the shard grain. A
document that fits one shard keeps ``parent_id == unit_id`` exactly —
byte-identical behavior to the unsharded pipeline.

Row budget — two semantics (``src/row_budget.rs``):
- **Static quota** (pushed-down ``LIMIT``): the stage claims the document's
  whole grant up front (truncation is known before the first child emits —
  every child must carry ``EXPLODE_TRUNCATED_KEY``, since any page may be
  the one that completes the reducer's buffer); a 100-page doc under
  ``LIMIT 2`` explodes 2 pages, not 100, and the reducer emits the doc
  ``incomplete`` (kept out of the parse cache). An exhausted static budget
  skips remaining parents without opening them.
- **Dynamic pacing** (``growable`` budget, granted live by the AI-filter
  operator from observed selectivity): claims happen per CHUNK and BLOCK
  until topped up — the explode is throttled, never truncated, so a paced
  document completes and caches normally. The wait polls the run's cancel
  signal, so a satisfied ``LIMIT`` tears it down promptly.
In both modes an unopenable parent consumes no budget and a failed
extraction refunds its unproduced claim.

Error handling:
- Encrypted, malformed, or unreadable PDFs → emit ``ErrorEnvelope`` carrying
  the original ``WorkUnit[bytes]`` + the exception, before any child emits.
- A failure mid-extraction emits an anchored page-level ``ErrorEnvelope`` for
  every unproduced page. The reducer preserves the document's page count using
  failed placeholders, marks the affected emission unit incomplete, and excludes
  it from cache publication; completion does not wait for unrelated sources.
- A 0-page PDF (rare; usually corruption) is treated as a successful empty
  decompose — no children are emitted.

See ``src/pdf/mod.rs`` for the pipeline shape.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from typing import Any, ClassVar

from chowder._config import env_int
from chowder._native import run_native_stage
from chowder.pdf._pdfium import libpdfium_path, native_pdfium
from chowder.pdf.types import Page
from chowder.pipeline import ErrorEnvelope, Stage, WorkUnit

# The native decompose bridge resolves this logger for shard diagnostics.
_log = logging.getLogger(__name__)

DEFAULT_SHARD_PAGES = 5000
"""Max pages per document shard (= per reducer buffer / boilerplate-pass
scope). Tune via ``CHOWDER_SHARD_PAGES``; sharding means any document parses
in bounded memory (there is no page-count reject — the env var replaced the
retired ``CHOWDER_MAX_PAGES`` threshold). Tiny values degrade the cross-page boilerplate pass,
whose detector needs ≥3 pages of signal, and whole-document markdown cannot join paragraph
continuations across shard boundaries. The default keeps shards big enough that both behaviors
remain doc-like.

One knob, THREE coupled effects (worth knowing before tuning): (1) reducer
memory — buffers keyed by shard parent, with out-of-order completion able to retain multiple
shards for one source;
(2) the completeness-contract grain — docs over the shard size report
doc-level completeness via the ``page_count`` manifest
(``count(*) = max(page_count)`` for a complete unfiltered source scan) instead of the row-stamped
``incomplete``
flag; (3) the dynamic parse budget's evidence grain — under
``WHERE infer(document, question, BOOLEAN).output LIMIT k`` selectivity evidence reaches the grantor
per emission unit, so the shard size bounds how much of a huge doc must parse
before pacing can stop it (``src/row_budget.rs``)."""

EXPLODE_CHUNK_PAGES = 128
"""Pages extracted per ``pdfium_lock`` hold (decompose's materialization
bound). Internal pacing knob — decoupled from the shard size on purpose:
chunks bound decompose memory + lock holds; shards bound reducer memory.

COUPLED to the dynamic budget's WARMUP grant (``CHOWDER_DYN_WARMUP_ROWS``,
default 128, in ``src/operators/ai_conveyor.rs``): a paced claim is one chunk, so
``warmup >= EXPLODE_CHUNK_PAGES`` means the FIRST claim is always fully
funded and the anti-starvation valve below never enters the hot path.
MEASURED 2026-07-20: with the default warmup the valve fires 0 times; with
an artificially small warmup (4, as the pacing test uses) it fires once and
costs ``_PACED_PATIENCE_S`` of dead wait. A warmup below the chunk size
puts the valve back on the critical path."""

SHARD_KEY_SEP = "#s"
"""Separator between a parent ``unit_id`` and the shard index in a
multi-shard child's ``parent_id``. INTERNAL to the explode→reduce fence:
the suffixed key only exists so the reducer's generic per-parent buffering
emits per shard. Consumers never parse it — the original identity travels
as typed metadata (``DOC_UNIT_ID_KEY``) into ``DocumentEnvelope.source_unit_id``."""

DOC_PAGES_TOTAL_KEY = "doc_pages_total"
"""Metadata key on every child: the source document's TOTAL page count
(pre-budget, pre-shard). Surfaces as the ``page_count`` column — the
manifest half of doc-level completeness accounting."""

SHARD_PAGE_OFFSET_KEY = "shard_page_offset"
"""Metadata key on every child: its shard's 0-based global start page, so
the producer can emit global page numbers from a shard envelope."""

DOC_UNIT_ID_KEY = "doc_unit_id"
"""Metadata key on a multi-shard doc's children: the ORIGINAL parent
``unit_id`` (their ``parent_id`` carries the internal fence key). The
reducer promotes it to ``DocumentEnvelope.source_unit_id``."""

SHARD_INDEX_KEY = "shard_index"
"""Metadata key on a multi-shard doc's children: the 0-based shard number.
The reducer promotes it to ``DocumentEnvelope.shard_index``."""


def _shard_pages() -> int:
    """The configured shard size (``CHOWDER_SHARD_PAGES``), clamped to ≥1."""
    return env_int("CHOWDER_SHARD_PAGES", DEFAULT_SHARD_PAGES)


# Logical output type: a successful page or a failed-parent envelope. The stage streams
# chunk-by-chunk, supports sharding and row budgets, and preserves error envelopes.
# The envelope item is WorkUnit[bytes] for a DOC-level failure (unopenable parent, no child
# ever emitted) or WorkUnit[Page] for a PAGE-level backfill (mid-extraction failure — each
# unproduced page ships an anchored envelope so the reducer's accounting stays total).
DecomposeOutput = WorkUnit[Page] | ErrorEnvelope[Any]


class DecomposeStage(Stage[WorkUnit[bytes], DecomposeOutput]):
    """Splits each input PDF into per-page Pages via PDFium — streaming
    (chunked extraction), sharded above ``CHOWDER_SHARD_PAGES``, budget-aware.

    Output stream contains a mix of:
      - ``WorkUnit[Page]``                   — one per page in each parent
      - ``ErrorEnvelope[WorkUnit[bytes]]``   — one per parent that failed
      - ``ErrorEnvelope[WorkUnit[Page]]``    — each page missing after extraction failure

    Children inherit ``parent_id`` (= parent's ``unit_id``, suffixed
    ``#s{j}`` for shard j of a multi-shard doc), ``sequence`` (0-indexed
    within the shard), and ``total_in_parent`` (the shard's page count).
    Global identity rides metadata: ``page_number`` (1-based, global),
    ``SHARD_PAGE_OFFSET_KEY``, ``DOC_PAGES_TOTAL_KEY``.
    """

    # Keep document read-ahead shallow: each queued item can hold a whole capped file.
    # Downstream parallelism operates on pages, so deep document queues only inflate memory.
    input_capacity: ClassVar[int] = 4

    __native_stage__: ClassVar[str] = "decompose"

    def run(self, stream: Iterable[WorkUnit[bytes]]) -> Iterator[DecomposeOutput]:
        """Explode each parent chunk by chunk — implemented in ``src/pdf/parse/decompose.rs``.

        The explode is the reason the native stage contract is PULL-based: delivery follows consumer
        pulls, while each extraction chunk materializes up to
        ``EXPLODE_CHUNK_PAGES`` single-page payloads. An 11k-page document therefore stays
        chunk-bounded, with backpressure between delivered pages. See the module docstring for the
        semantics, and
        ``src/pdf/parse/decompose.rs`` for the port."""
        return iter(run_native_stage(self, stream))


_PACED_PATIENCE_S = 0.5
"""Anti-starvation valve: the grantor's evidence (output rows) arrives in
emission-unit quanta (the reducer holds a doc/shard until it completes), so
a paced claim inside an unfinished unit can starve — the grantor is waiting
for rows only this claim can produce. A claim that has waited this long
with no grant self-funds the chunk, guaranteeing the current emission unit
can make progress. A small warmup or unfinished emission unit can trigger the valve
even with a live grantor. Liveness over
economy — see ``src/row_budget.rs``.

READ FRESH by the native explode on every claim (not captured at construction), so a test that
tightens the window actually tightens it."""


def _extract_chunk_locked(parent_payload: bytes, start: int, end: int) -> list[bytes]:
    """Single-page PDF bytes for pages ``[start, end)``, extracted under ``pdfium_lock``.

    The lock boundary is HERE rather than around the whole explode on purpose: it is held for the
    extraction call only, never while a page is handed downstream. Yielding under the lock
    deadlocks — decompose would block on a full queue that the downstream pdfium stages need the
    lock to drain."""
    return _extract_chunk_pages(parent_payload, range(start, end))


def _extract_chunk_pages(parent_payload: bytes, indices: range) -> list[bytes]:
    """Single-page PDF bytes for each index in ``indices``, via the native ``pdfium-render``
    bridge — the same libpdfium pypdfium2 ships, so the copied page content is identical.

    The whole chunk goes down in ONE call so the parent is parsed once per chunk. A per-page
    bridge call re-parses the parent for every page: invisible on the bench, quadratic on the
    11k-page forms this streaming explode exists for. The native call owns the pdfium lock;
    callers must not hold an outer Python guard across it."""
    from chowder._native import pdfium_split_pages

    def _call() -> list[bytes]:
        pages: list[bytes] = pdfium_split_pages(libpdfium_path(), parent_payload, list(indices))
        return pages

    return native_pdfium(_call)
