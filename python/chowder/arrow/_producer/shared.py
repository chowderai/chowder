"""Transport-neutral producer machinery shared by every source modality."""

from __future__ import annotations

import contextlib
import contextvars
import glob as _glob
import io
import json
import logging
import os
import queue
import sys
import threading
import time
import warnings
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any, NamedTuple

import pyarrow as pa

from chowder._cancel import (
    CANCEL_POLL_S,
    QueryCancelledError,
    StopToken,
    capture_source_stop,
    is_cancelled,
    put_cancelable,
    raise_if_cancelled,
)
from chowder._config import env_float
from chowder._native import _PythonWorker, _SourceStopToken, _start_python_worker
from chowder._progress import (
    ProgressSink,
    _advance_phase,
    _finish_phase,
    _start_phase,
    resolve_reporter,
)
from chowder.arrow._range_reader import _READAHEAD, _RangeReader
from chowder.arrow.schema import MEDIA_METADATA_TYPE

_log = logging.getLogger(__name__)


def _failure_message(step: str, exc: BaseException) -> str:
    """Format an exception-backed ``metadata.error`` as
    ``"<step>: <ExceptionType>: <message>"``; the Python twin of ``failure_message`` in
    ``src/pdf/parse/parse_types.rs``."""
    return f"{step}: {type(exc).__qualname__}: {exc}"


def _media_metadata_column(errors: list[str | None]) -> pa.StructArray:
    """The media ``metadata`` struct column (``MEDIA_METADATA_TYPE``) from per-row error text."""
    return pa.StructArray.from_arrays(
        [pa.array(errors, type=pa.string())], fields=[MEDIA_METADATA_TYPE.field(0)]
    )


# Set while a source listing is walked only to probe the cache (a remote document scan's
# lookup-hint probe): the scan's own listing reports its skips and empty matches, once.
_QUIET_RESULT_CHANGES: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "chowder_quiet_result_changes", default=False
)


def _warn_result_change(message: str, *args: object) -> None:
    """Surface every recoverable event that removes or degrades returned data.

    These are repeatable query events, not once-per-source diagnostics.  An ephemeral warning
    registry keeps an identical notebook rerun visible and avoids retaining one registry entry per
    skipped filename.  Host filters still decide whether the event is shown, ignored, or raised.
    A cache probe's walk of a listing (``_QUIET_RESULT_CHANGES``) reports nothing: the scan that
    returns the data reports it.
    """
    if _QUIET_RESULT_CHANGES.get():
        return
    caller = sys._getframe(1)
    warnings.warn_explicit(
        message % args if args else message,
        RuntimeWarning,
        filename=caller.f_code.co_filename,
        lineno=caller.f_lineno,
        module=caller.f_globals.get("__name__"),
        registry=None,
    )


def _needs_content(proj: list[str], metadata_columns: frozenset[str]) -> bool:
    """Whether the projection requires the frame's encoded bytes (a file read / video decode): True
    unless EVERY projected column is metadata. Complement of the (small, stable) metadata set, so a
    new column defaults to content — correct-but-unoptimized, never silently served empty."""
    return bool(set(proj) - metadata_columns)


def _int_literal(val: object) -> int | None:
    """``val`` as an EXACT integer, else ``None`` — the ONE literal parse for the integer-domain
    filter interpreters (``_size_bounds``, ``_pushed_upper_ceiling``). Bare ``int()`` TRUNCATES a
    float (``int(1000.5) == 1000``), which flips the ``<`` → ``v-1`` arithmetic from conservative
    to UNDER-inclusive (``size_bytes < 1000.5`` must keep a 1000-byte file) — so a non-integral
    numeric does NOT constrain the bound at all (safe: the ``Inexact`` FilterExec above re-checks
    every row). Robust at THIS layer by contract — not by DataFusion's incidental cast-wrapping of
    coerced comparisons. Bools are rejected (``int(True)`` is 1; a boolean literal on an integer
    column is a type confusion, never a bound)."""
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and val.is_integer():
        return int(val)
    return None


# See python/chowder/serving.py, "Resource rails".
DEFAULT_MAX_FILE_BYTES = 500 * 1024 * 1024
"""Resource rails: skip a source file larger than this (the obvious OOM lever on a
shared host). Tune via ``CHOWDER_MAX_FILE_MB``.

(There is deliberately no page-count reject anymore: ``CHOWDER_SHARD_PAGES`` is
now the document SHARD size — ``DecomposeStage`` explodes any page count in
bounded memory and the reducer buffers at most one shard per in-flight doc,
so a huge document parses instead of being silently skipped.)"""


def _max_file_bytes() -> int:
    """Per-file size cap from "Resource rails" in engine-and-serving.md, in bytes.

    ``minimum`` is exclusive-positive: a 0 MB cap would skip every file,
    which is never what someone setting it means."""
    mb = env_float("CHOWDER_MAX_FILE_MB", DEFAULT_MAX_FILE_BYTES / (1024 * 1024), minimum=1e-9)
    return int(mb * 1024 * 1024)


def _skip_oversize(
    name: str | Path, n_bytes: int, max_bytes: int, *, remedy: str = "raise CHOWDER_MAX_FILE_MB"
) -> bool:
    """Whether ``name`` exceeds the file-size cap — logging the skip warning if so. One home for the
    cap message, shared by the glob, blob, and remote document sources (each measures size its own
    way: on-disk stat, fetched bytes, or the listed object size). ``remedy`` names what would admit
    the file, when the binding cap is not the local setting."""
    if n_bytes <= max_bytes:
        return False
    _warn_result_change(
        "skipping %s (%d bytes > %d-byte cap; %s)",
        name,
        n_bytes,
        max_bytes,
        remedy,
    )
    return True


def _stat_or_skip(path: Path, max_bytes: int) -> int | None:
    """A local file's size, or ``None`` to skip it when stat fails or it exceeds ``max_bytes``.
    Shared by the local media loops' concurrent workers, where the stat-then-oversize preamble was
    duplicated verbatim."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        _warn_result_change("skipping %s (stat failed): %r", path, exc)
        return None
    return None if _skip_oversize(path, size, max_bytes) else size


_TEARDOWN_POLL_S = 0.1
"""How often a blocking wait rechecks the cooperative-close signal. Teardown must be bounded even
when a producer misbehaves: generator reclamation runs GIL-held at a known-safe point, so an
unbounded wait blocks the consumer thread and can wedge it forever. These waits poll instead.
LIMIT, consumer close, explicit interrupt, and kernel signals share cooperative stream teardown."""

_TEARDOWN_JOIN_S = 5.0
"""Deadline for joining a producer thread on query close. After this bound, the query stops
waiting and reports the timeout; the native worker registry still owns the thread and its
process-exit retirement barrier. Cooperative producers normally finish within this interval."""


def expand_glob(pattern: str) -> list[Path]:
    """Sorted, deterministic file expansion. Expands ``~`` (which
    ``glob`` doesn't) so user-facing path syntax is consistent."""
    if pattern.startswith("~"):
        pattern = str(Path(pattern).expanduser())
    matches = _glob.glob(pattern, recursive=True)
    return sorted(p for m in matches if (p := Path(m)).is_file())


def _ext_matches(name: str, exts: frozenset[str]) -> bool:
    """Case-insensitive extension membership — the ONE kind-filter predicate (over ``_source_kinds``
    sets), shared by every bare-directory lister (local ``os.walk``, HF ``fs.find``, object-store
    prefix list). Mirrors Ray Data's ``_has_file_extension``."""
    return Path(name).suffix[1:].lower() in exts


def _has_glob_magic(pattern: str) -> bool:
    """Whether ``pattern`` carries a glob metacharacter (``*``/``?``/``[``) — i.e. it's an explicit
    glob, NOT a bare path/directory. The ONE predicate for that distinction, shared by every source
    lister (local ``_expand_source_glob``, HF ``_hf_blobs``, object-store ``_remote_blobs``)."""
    return any(c in pattern for c in "*?[")


def _dir_file_selected(key: str, base: str, exts: frozenset[str]) -> bool:
    """Whether a file ``key`` found by recursively listing the bare source directory ``base`` is
    read: its extension is in the kind's set AND no path component below ``base`` is hidden
    (dot-prefixed). The recursive bare-folder filter for the REMOTE listers (HF ``fs.find``,
    object-store prefix list), where — unlike local ``os.walk`` — hidden dirs can't be pruned during
    the walk, so they're filtered here. ``key``/``base`` are in the same namespace (both
    protocol-stripped, or both full URIs). Mirrors Ray Data's post-expansion extension filter + its
    dot-prefixed path skip; local ``_expand_source_glob`` applies the same rule via ``os.walk``."""
    rel = key[len(base) :] if key.startswith(base) else key
    parts = [p for p in rel.split("/") if p]
    return (
        bool(parts) and not any(p.startswith(".") for p in parts) and _ext_matches(parts[-1], exts)
    )


def _expand_source_glob(pattern: str, exts: frozenset[str]) -> list[Path]:
    """Expand a SOURCE glob to files. If ``pattern`` is a bare DIRECTORY (no glob metacharacter AND
    a real directory), read the ``exts``-matching files anywhere UNDER it, RECURSIVELY — the
    explicit table function already told us the kind, so ``read_videos('/folder/')`` means "the
    video files in /folder/ and its subfolders". Extension match is case-insensitive (like the
    bare-path router).

    Walks with :func:`os.walk` for full control (``pathlib.rglob`` descends into dot-dirs, and the
    ``glob`` module follows directory symlinks into loops — neither is right): it prunes hidden/dot
    directories *during* the walk (a ``.git`` / ``.Trash`` / cache is never descended into or
    pulled) and does NOT follow directory symlinks (no loops). Hidden files are skipped too. To
    scope to just the top level, pass an explicit shallow glob (``/folder/*.mp4``). Otherwise a
    normal :func:`expand_glob` (an explicit glob, a single file, or a non-directory path is used
    verbatim). See ``chowder.arrow._source_kinds``."""
    root = Path(pattern).expanduser() if pattern.startswith("~") else Path(pattern)
    if not _has_glob_magic(pattern) and root.is_dir():
        found: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            raise_if_cancelled()
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            # The per-dirpath checkpoint above already bounds cancellation latency to one
            # directory listing; a per-filename poll would only add a ContextVar lookup per file.
            for name in filenames:
                if not name.startswith(".") and _ext_matches(name, exts):
                    found.append(Path(dirpath) / name)
        return sorted(found)
    found = expand_glob(pattern)
    raise_if_cancelled()
    return found


def _pushed_upper_ceiling(filters: list[tuple[str, str, Any]] | None, col: str) -> int | None:
    """The max value of integer column ``col`` to KEEP, from pushed ``col <cmp> literal`` predicates
    (``None`` = unbounded). Only UPPER bounds tighten it — ``<`` → ``v-1``, ``<=``/``=`` → ``v``;
    ``>``/``>=`` (a lower bound can't stop a forward scan early), ``!=``, a non-``col`` column and a
    non-integer literal don't constrain it. Conservative: never below the max the predicate keeps
    (pushed ``Inexact``, so the ``FilterExec`` re-checks). Shared by ``page_number``
    (read_documents) and ``line_number`` (read_text) — the value is a plain column bound; the
    grain is the caller's."""
    if not filters:
        return None
    ceiling: int | None = None
    for c, op, val in filters:
        if c != col:
            continue
        v = _int_literal(val)
        if v is None:
            continue
        if op == "<":
            k = v - 1
        elif op in ("<=", "="):
            k = v
        else:
            continue  # >, >=, != : no upper bound (left to the FilterExec)
        ceiling = k if ceiling is None else min(ceiling, k)
    return ceiling


# A few documents’ output keeps the consumer fed without buffering the corpus.
_BLOB_OUT_QUEUE_MAX = 8


@dataclass(frozen=True)
class BlobSource:
    """One source in a blob feed: its ``name`` (the client-side path / URI that flows to
    ``PAGE_SCHEMA.source``), a deferred byte ``read`` callback and an optional ``version`` token.
    Its consumer owns read and cache policy.

    ``version`` is an object-store etag / version id, or ``None`` when the source has no cheap
    version (the Flight wire feed, where the bytes already arrived). When present it keys the URI
    cache: an unchanged ``(name, version)`` whose content is already parsed replays straight from
    the content cache, skipping the ``read`` (the network GET). See ``cache.uri_index_*`` and
    ``src/remote_source.rs``.

    ``open_handle`` is an optional factory for a fresh binary, SEEKABLE file-like over the same
    object (``_ObjectStoreReader`` for object storage and resolved ``hf://`` sources). It lets
    a consumer STREAM instead of ``read``-ing the whole file: ``read_videos``/``read_audio``
    decode incrementally over it; video can seek-sample frames and audio reads windows.
    Limits and metadata projections can reduce reads. Media requires this capability; eager bytes
    supply a fresh ``BytesIO``
    without fetching anything. A lazy whole-object reader alone cannot serve incremental media.
    Document/text feeds don't use it.

    ``size`` is the object's byte length from the LISTING (object-store metadata / HF ``info``) — in
    hand at enumeration for no extra I/O. It lets a metadata-only read serve ``size_bytes`` and skip
    oversize WITHOUT a GET (``read_images`` ``SELECT size_bytes`` / mechanism #2). ``None`` when the
    feed has no cheap size. Resolving it may call a deferred reader and perform I/O; eager
    sources already hold their bytes.

    ``hint`` is a cheap change detector for a source WITHOUT a version (a local file's stat
    identity). It keys an untrusted locator to the content digest the source last hashed to, so a
    remote query can tell before its GPU reservation whether a document scan needs parsing. It is
    never a replay authority: the source is still read and hashed before any cached row returns."""

    name: str
    read: Callable[[], bytes]
    version: str | None = None
    open_handle: Callable[[], Any] | None = None
    size: int | None = None
    hint: str | None = None

    @classmethod
    def eager(cls, name: str, data: bytes) -> BlobSource:
        """Bytes already in hand (the in-memory / wire feed) — no deferral, no version, so it
        always takes the content-addressed path (no URI cache)."""
        return cls(
            name=name,
            read=lambda: data,
            version=None,
            open_handle=lambda: io.BytesIO(data),
            size=len(data),
        )


@dataclass(slots=True)
class _SourceProgress:
    """One source scan's two progress grains.

    ``completed`` always means settled input sources. Emitted Arrow rows and modality work are
    additive metrics on that same phase instead of pretending to be the source count. This split
    is what lets ``read_videos`` say "2 videos, 612 frames" rather than exposing its internal
    frame/window row grain as "612 images".

    Media workers may settle independent sources concurrently; this object serializes the terminal
    advance/finish pair and makes finish idempotent. Callers own exactly-once settlement; this
    object deliberately does not retain source names or an unbounded dedup set. Documents are the
    one exception because shards require source-level deduplication, and keep their specialized
    helper in ``document.py``.
    """

    reporter: ProgressSink
    phase_id: str | None
    total: int | None = None
    auto_finish: bool = True
    settled: int = 0
    finished: bool = False
    lock: threading.RLock = dataclass_field(default_factory=threading.RLock, repr=False)

    def work(self, n: int, *, metric: str) -> None:
        """Record emitted/processed sub-work without advancing the source count."""
        if n > 0:
            with self.lock:
                if not self.finished:
                    _advance_phase(
                        self.reporter,
                        self.phase_id,
                        0,
                        metrics={metric: n, "rows_read": n},
                    )

    def observe(self, n: int, *, metric: str) -> None:
        """Record secondary work that is not an emitted source row.

        Cache hits are the motivating case: one cached media transcript is source-grain work, not
        one of the frame/window rows emitted from that source. Keeping this separate from
        :meth:`work` prevents observability from corrupting ``rows_read``.
        """
        if n > 0:
            with self.lock:
                if not self.finished:
                    _advance_phase(
                        self.reporter,
                        self.phase_id,
                        0,
                        metrics={metric: n},
                    )

    def settle(
        self,
        outcome: str = "processed",
        *,
        metrics: dict[str, int | float] | None = None,
    ) -> None:
        """Advance one input source and attach its terminal work/outcome metrics."""
        self.settle_many(1, outcome, metrics=metrics)

    def settle_many(
        self,
        count: int,
        outcome: str = "processed",
        *,
        metrics: dict[str, int | float] | None = None,
    ) -> None:
        """Advance a batch of source-grain rows while preserving the same finish invariant."""
        if count <= 0:
            return
        if outcome not in {"processed", "filtered", "skipped"}:
            raise ValueError(f"unknown source progress outcome {outcome!r}")
        updates: dict[str, int | float] = dict(metrics or {})
        if outcome == "filtered":
            updates["filtered_sources"] = count
        elif outcome == "skipped":
            updates["skipped_sources"] = count
        # Keep the final advance and finish atomic with respect to other producer workers. Without
        # this lock a slower worker could publish after the known-total phase had already closed,
        # losing its metrics even though every source was settled exactly once.
        with self.lock:
            if self.finished:
                return
            _advance_phase(self.reporter, self.phase_id, count, metrics=updates)
            self.settled += count
            if self.auto_finish and self.total is not None and self.settled >= self.total:
                if self.phase_id is not None:
                    _finish_phase(
                        self.reporter,
                        self.phase_id,
                        termination_reason="completed",
                    )
                self.finished = True

    def finish(self) -> None:
        """Finish after true exhaustion (or a known-total producer's deferred terminal flush)."""
        with self.lock:
            if self.finished:
                return
            if self.phase_id is not None:
                # Natural producer exhaustion is stronger than an executor's provisional fetch
                # boundary. This explicit reason lets independently observed exhaustion win if
                # concurrent source workers finish after the native latch is published.
                _finish_phase(
                    self.reporter,
                    self.phase_id,
                    termination_reason="completed",
                )
            self.finished = True


def _bind_scan_progress(scan_progress: Any, phase_id: str | None) -> None:
    """Bind one resolved reporter phase to native scan state without affecting source execution."""
    if phase_id is None or scan_progress is None:
        return
    try:
        scan_progress.bind_phase(phase_id)
    except Exception as exc:
        # Optional progress telemetry must not break source execution.
        _log.warning(
            "native scan progress binding failed (%r); "
            "continuing without limit termination telemetry",
            exc,
        )


def _source_read_progress(
    progress: ProgressSink | None,
    *,
    total: int | None,
    unit: str,
    label: str,
    phase_id: str,
    auto_finish: bool = True,
    scan_progress: Any = None,
) -> _SourceProgress:
    """Start a source-grain ``Read`` phase without enumerating a lazy input for its total."""
    reporter = resolve_reporter(progress)
    resolved_id = _start_phase(
        reporter,
        "Read",
        total=total,
        unit=unit,
        kind="read",
        label=label,
        phase_id=phase_id,
    )
    _bind_scan_progress(scan_progress, resolved_id)
    source_progress = _SourceProgress(
        reporter,
        resolved_id,
        total=total,
        auto_finish=auto_finish,
    )
    if total == 0:
        source_progress.finish()
    return source_progress


def _zero_column_batch(row_carrier: list[Any]) -> pa.RecordBatch:
    """A batch with ``len(row_carrier)`` rows and ZERO columns — for an EMPTY projection (e.g.
    ``SELECT count(*)``), which still needs the ROW COUNT but no data. Builds a cheap throwaway
    column from ``row_carrier`` (any already-in-hand per-row list — no read/probe/decode) and drops
    it: ``select([])`` preserves ``num_rows`` where ``from_arrays([], empty_schema)`` reports 0. The
    one home for that pyarrow idiom, shared by every frame/window/line assembler."""
    return pa.RecordBatch.from_arrays([pa.array(row_carrier)], names=["_"]).select([])


def _temporal_window_column(
    name: str,
    *,
    window_number: Sequence[int] | None,
    window_count: Sequence[int | None] | None,
    start_s: Sequence[float] | None,
    end_s: Sequence[float] | None,
    duration_s: Sequence[float | None] | None,
) -> pa.Array | None:
    """Build one canonical temporal-window column, or ``None`` for a different trait."""
    columns: dict[str, tuple[Sequence[Any] | None, pa.DataType]] = {
        "window_number": (window_number, pa.int64()),
        "window_count": (window_count, pa.int64()),
        "start_s": (start_s, pa.float64()),
        "end_s": (end_s, pa.float64()),
        "duration_s": (duration_s, pa.float64()),
    }
    spec = columns.get(name)
    return None if spec is None else pa.array(spec[0], type=spec[1])


# Use a worker thread for blocking RemoteSource I/O: list/get call block_on and
# would panic on DataFusion’s tokio poll thread. The bounded fetch window and
# output queue are shared; produce supplies image/video-specific assembly.


def _as_blob_source(raw: tuple[str, bytes] | BlobSource) -> BlobSource:
    """Normalize a blob-feed item to a :class:`BlobSource` — a bare ``(name, bytes)`` becomes an
    eager source with known size and a fresh ``BytesIO`` handle factory (the in-memory / wire
    feed)."""
    return raw if isinstance(raw, BlobSource) else BlobSource.eager(*raw)


class DemandedSource:
    """A wire source its sender uploads only on demand (the parse exchange's ``parse_source``
    grant). ``receive()`` issues the grant, waits for the upload, and returns the source as an
    eager :class:`BlobSource`, or ``None`` once the sender's stream has ended or when the source
    is skipped as oversize. Like :attr:`BlobSource.read`, consumers call it on the worker that
    holds the source's admission credit, so every admitted slot has its own grant in flight:
    sources arrive together instead of one network round trip apart."""

    __slots__ = ("receive",)

    def __init__(self, receive: Callable[[], BlobSource | None]) -> None:
        self.receive = receive


def _arrived(raw: tuple[str, bytes] | BlobSource | DemandedSource) -> BlobSource | None:
    """The source ``raw`` stands for, receiving a demanded one (see :class:`DemandedSource`)."""
    return raw.receive() if isinstance(raw, DemandedSource) else _as_blob_source(raw)


class _SourceOwnership:
    """Close a source iterator only after admission ends and all its workers retire.

    Shared by source threads and executor futures. This owns lifecycle only; it
    neither schedules work nor changes the caller's concurrency/result window.
    """

    def __init__(self, items: Iterable[Any], on_error: Callable[[BaseException], None]) -> None:
        self.iterator = iter(items)
        self._on_error = on_error
        self._lock = threading.Lock()
        self._active = 0
        self._sealed = False
        self._closed = False

    def retain(self) -> None:
        with self._lock:
            if self._sealed:
                raise RuntimeError("source admission is closed")
            self._active += 1

    def retire(self) -> None:
        with self._lock:
            self._active -= 1
        self._close_if_idle()

    def seal(self) -> None:
        with self._lock:
            self._sealed = True
        self._close_if_idle()

    def _close_if_idle(self) -> None:
        with self._lock:
            if not self._sealed or self._active or self._closed:
                return
            self._closed = True
        try:
            close = getattr(self.iterator, "close", None)
            if close is not None:
                close()
        except BaseException as exc:
            self._on_error(exc)


def _concurrent_map(
    items: Iterable[Any],
    fn: Callable[[Any], Any],
    *,
    window: int | Callable[[], int],
    ordered: bool = True,
    stop: StopToken | None = None,
    discard: Callable[[Any], None] | None = None,
    thread_name_prefix: str = "chowder-cmap",
    refill_before_yield: bool = True,
    on_idle: Callable[[], None] | None = None,
    input_on_worker: bool = False,
) -> Generator[Any, None, None]:
    """Yield ``fn(item)`` with bounded concurrency, in submission order by default.

    The bounded-concurrent-map primitive shared by image read/probe work and media
    transcription fan-out. ``fn`` must release the GIL during heavy work for real concurrency;
    native decoding, native transcription and Flight transport provide that boundary.

    ``window <= 1`` runs **serially** — byte-identical to a plain ``for item in items: yield
    fn(item)`` (same order, same one-at-a-time timing), so it is the safe default. With a window,
    results still emerge in submission order (a FIFO of futures, ``popleft``), so ordering holds.
    ``ordered=False`` consumes any ready result and refills its slot before yielding: a slow
    earlier call cannot leave workers idle behind already-completed results. It also makes failure
    timing completion-order dependent: an error propagates as soon as its call is picked, possibly
    before earlier-submitted calls have drained, so the yielded prefix before a failure is not
    deterministic. At most ``window``
    unconsumed futures plus the yielded result are retained; the input is never eagerly drained.

    ``stop`` (optional) lets a threaded caller cut the feed early — new items stop being pulled once
    it is set, bounding over-compute to ≤ ``window`` past a stop/quota bound. ``window`` may be a
    callable for a runtime whose safe capacity becomes known only after one
    successful item. It starts serially, rechecks after each result, and switches once to the first
    positive effective window. This is the Whisper "prove once, then widen" path: planned capacity
    never runs ahead of effective native evidence.

    With a plain generator consumer, closing the generator runs the ``finally`` (pool shutdown,
    cancelling still-queued futures), which bounds over-compute the same way. ``discard`` owns
    results that finish after that early close, allowing callers whose results hold resources to
    release them explicitly instead of relying on interpreter finalization. Already-finished results
    are discarded on the caller's
    thread; unfinished futures run the discard callback on their completing worker.

    ``on_idle`` flushes an unordered consumer's partial output before waiting for
    outstanding work. It does not release source credits or schedule extra work.
    A short idle coalescing interval avoids one-row output handoffs for nearby
    completions without waiting for an entire source group. Existing callers
    without this callback retain their original polling and serial fast path.

    ``input_on_worker`` transfers source iteration into each bounded job. Use it for
    independently owned source inputs (e.g. blob listings), so a blocked next input
    cannot hold ready output. The default keeps input acquisition on its caller:
    a decoder iterator may borrow a caller-owned native container, which must not
    close while a worker is inside next(). This is an internal ownership boundary,
    not a reader concurrency setting or a second executor."""
    if on_idle is not None and ordered:
        raise ValueError("on_idle requires completion-order consumption")
    # Decoders can opt out of the extra lookahead item: retain at most `window`
    # submitted items, including the result currently handed to their consumer.
    stop = stop or threading.Event()

    def _stopped() -> bool:
        if is_cancelled():
            stop.set()
        return stop.is_set()

    resolved = window() if callable(window) else window
    if resolved <= 1 and (callable(window) or on_idle is None):
        src = iter(items)
        serial_end = object()
        transferred = False
        try:
            while True:
                if _stopped():
                    raise_if_cancelled()
                    return
                if on_idle is not None:
                    on_idle()
                    if _stopped():
                        raise_if_cancelled()
                        return
                item = next(src, serial_end)
                if item is serial_end:
                    # Cancellation wins the race with a natural end of input.
                    raise_if_cancelled()
                    return
                result = fn(item)
                if _stopped():
                    if discard is not None:
                        discard(result)
                    raise_if_cancelled()
                    return
                yield result
                resolved = window() if callable(window) else window
                if resolved > 1:
                    # The concurrent owner's leases keep the iterator alive until
                    # its last worker retires. Do not close it again in this frame.
                    transferred = True
                    yield from _concurrent_map(
                        src,
                        fn,
                        window=resolved,
                        ordered=ordered,
                        stop=stop,
                        discard=discard,
                        thread_name_prefix=thread_name_prefix,
                        refill_before_yield=refill_before_yield,
                        on_idle=on_idle,
                        input_on_worker=input_on_worker,
                    )
                    return
        finally:
            if not transferred:
                close = getattr(src, "close", None)
                if close is not None:
                    close()
    window = max(1, resolved)
    pool = ThreadPoolExecutor(max_workers=max(1, window), thread_name_prefix=thread_name_prefix)
    inflight: deque[Future[Any]] = deque()
    current: Future[Any] | None = None
    exhausted = object()
    closed = threading.Event()
    source_ended = threading.Event()
    source_turn = threading.Condition()
    next_ticket = 0
    reading_ticket = 0
    close_errors: list[BaseException] = []

    def source_close_failed(error: BaseException) -> None:
        close_errors.append(error)
        _log.warning("source iterator close failed: %r", error)

    ownership = _SourceOwnership(items, source_close_failed)

    def run_item(ticket: int) -> Any:
        nonlocal reading_ticket
        # Input acquisition is part of the existing bounded job, not work on the result-polling
        # thread. Tickets preserve submission order even if executor threads start out of order.
        # Never hold the condition across next(): close/cancellation must still wake other jobs.
        with source_turn:
            while ticket != reading_ticket:
                if closed.is_set() or source_ended.is_set() or _stopped():
                    return exhausted
                source_turn.wait(timeout=_TEARDOWN_POLL_S)
        if closed.is_set() or source_ended.is_set() or _stopped():
            return exhausted
        try:
            item = next(ownership.iterator, exhausted)
            if item is exhausted:
                source_ended.set()
        except BaseException:
            source_ended.set()
            raise
        finally:
            with source_turn:
                reading_ticket += 1
                source_turn.notify_all()
        if item is exhausted or closed.is_set() or _stopped():
            return exhausted
        return fn(item)

    def submit_item(item: Any = exhausted) -> Future[Any]:
        nonlocal next_ticket
        # Each job owns its own copied query context and a lifetime lease through actual
        # retirement, including a blocked next(). Late callbacks cannot close a live iterator.
        context = contextvars.copy_context()
        ticket = next_ticket
        next_ticket += 1
        ownership.retain()

        def run_owned_item() -> Any:
            try:
                return run_item(ticket) if input_on_worker else fn(item)
            finally:
                # Retire before Future publishes completion, so natural drain also observes
                # iterator-close errors. A done callback alone races the consumer's final check.
                ownership.retire()

        try:
            future = pool.submit(context.run, run_owned_item)
        except BaseException:
            ownership.retire()
            raise
        # A cancelled queued job never enters run_owned_item and must release its lease here.
        future.add_done_callback(lambda result: ownership.retire() if result.cancelled() else None)
        return future

    def _fill() -> None:
        while len(inflight) < window:
            if _stopped() or source_ended.is_set():
                return
            item = exhausted
            if not input_on_worker:
                item = next(ownership.iterator, exhausted)
                if item is exhausted:
                    source_ended.set()
                    return
            inflight.append(submit_item(item))

    try:
        _fill()
        while inflight:
            if _stopped():
                raise_if_cancelled()
                return
            if ordered:
                current = inflight.popleft()
                if refill_before_yield:
                    _fill()
                # Poll so stop interrupts the wait for an in-flight call, which may be a long
                # transcription. Without stop, await completion to preserve ordering.
                while True:
                    if _stopped():
                        raise_if_cancelled()
                        return
                    try:
                        result = current.result(timeout=_TEARDOWN_POLL_S)
                        break
                    except FutureTimeout:
                        # Distinguish a callable's TimeoutError from this polling timeout.
                        if current.done():
                            result = current.result()
                            break
                        continue
            else:
                # wait polls stop without confusing its timeout with an fn-raised TimeoutError.
                # Resolve completed futures without a timeout and yield them even if stop lands
                # after resolution, matching the ordered branch.
                done, _ = wait(
                    inflight,
                    timeout=0.0001 if on_idle is not None else _TEARDOWN_POLL_S,
                    return_when=FIRST_COMPLETED,
                )
                if not done:
                    if on_idle is not None:
                        on_idle()
                        # The callback may block on output backpressure or set stop.
                        if _stopped():
                            raise_if_cancelled()
                            return
                        wait(inflight, timeout=_TEARDOWN_POLL_S, return_when=FIRST_COMPLETED)
                    continue
                current = done.pop()
                inflight.remove(current)
                result = current.result()
                if refill_before_yield:
                    _fill()
            if result is exhausted:
                current = None
                continue
            # Clear before yield so cleanup cannot discard a consumer-owned result.
            current = None
            yield result
            if not refill_before_yield:
                _fill()
        # Natural exhaustion, including a fill that stopped on cancellation before
        # submitting anything: a cancelled query never ends as success.
        raise_if_cancelled()
    finally:
        closed.set()
        with source_turn:
            source_turn.notify_all()
        pool.shutdown(wait=False, cancel_futures=True)
        if discard is not None:
            # Futures already yielded belong to the consumer. The current future still belongs to
            # this generator when ``stop`` interrupts its polling; everything queued does too.
            # A callback closes results that finish after shutdown(wait=False) on their worker.
            def _discard_result(future: Future[Any]) -> None:
                if future.cancelled():
                    return
                try:
                    value = future.result()
                except BaseException:
                    return
                if value is not exhausted:
                    discard(value)

            owned = ([current] if current is not None else []) + list(inflight)
            for future in owned:
                if not future.cancel():
                    if future.done():
                        _discard_result(future)
                    else:
                        future.add_done_callback(_discard_result)
        ownership.seal()
    if close_errors:
        raise close_errors[0]


class SourceDone(NamedTuple):
    """In-band marker a served parse stream yields after a source's last page: every page
    was handed out, then nothing failed it. Only a confirmed source may be cached."""

    source: str


def _threaded_batch_stream[T](
    produce: Callable[[Callable[[T], None], StopToken], None],
) -> Generator[T, None, None]:
    """Run ``produce(emit, stop)`` on a dedicated worker thread, streaming its emitted batches over
    one bounded queue to the caller (the tokio consumer). ``produce`` calls ``emit(batch)`` and
    checks ``stop`` to bail on a consumer walk-away (LIMIT). A worker error is re-surfaced to the
    caller unless the consumer already closed. Closing the returned iterator (early exit)
    sets ``stop`` and drains so the worker can never wedge posting into a full queue — the same
    teardown ``iter_document_batches_from_blobs`` uses. Shared by the remote image + video sources
    and
    (via :func:`_parallel_source_stream`) remote text and the media seek paths.

    OWNERSHIP CONTRACT — ``stop`` vs ``consumer_closed``: ``stop`` is the cooperative-close
    broadcast producers CHECK to bail early; the consumer's teardown or the registered process-exit
    callback sets it. A producer must
    NEVER signal its own failure by setting ``stop`` (raise instead — the skeleton records and
    re-raises it). Delivery of batches, the ``done`` sentinel, and the error record are all keyed on
    ``consumer_closed`` — set in the consumer's ``finally`` or process-exit callback — so even a
    producer that
    (buggily) sets ``stop`` mid-run can neither drop the terminal sentinel nor suppress its own
    error: the consumer can never wedge on a producer failure, by construction. (The pre-split
    version keyed all three on ``stop``; a producer-set ``stop`` then swallowed the error AND the
    sentinel — a permanent consumer hang.)"""
    out_q: queue.Queue[Any] = queue.Queue(maxsize=_BLOB_OUT_QUEUE_MAX)
    stop = capture_source_stop()  # native child: query stop propagates; local stop stays local
    # set by consumer teardown (before stop), or the process-exit callback
    consumer_closed = threading.Event()
    done = object()  # sentinel: the worker has finished (or errored / early-exited)
    worker_error: list[BaseException] = []  # a FATAL feed error, re-raised to the consumer

    def _emit(item: object) -> None:
        """Hand a batch — or the terminal ``done`` sentinel — to the consumer, blocking for
        backpressure but rechecking ``consumer_closed`` so a walked-away consumer can't wedge us on
        a full queue. Keyed on consumer-close, NOT ``stop``, so the sentinel is delivered even when
        a producer set ``stop`` — it's never silently dropped while the consumer still listens."""
        put_cancelable(out_q, item, consumer_closed, poll=0.2)

    def _worker() -> None:
        from chowder._cancel import bind_cancel_token, reset_cancel_token

        binding = bind_cancel_token(stop)
        try:
            produce(_emit, stop)
        except BaseException as exc:  # transfer control-flow failures too; never swallow them
            if not consumer_closed.is_set():  # a close-driven unwind is expected, not an error
                worker_error.append(exc)
            if not isinstance(exc, QueryCancelledError):
                _log.warning("blob read worker failed: %r", exc)
        finally:
            try:
                _emit(done)  # backpressure-safe terminal sentinel — never silently dropped
            finally:
                reset_cancel_token(binding)

    def shutdown() -> None:
        consumer_closed.set()
        stop.set()

    worker = _start_python_worker(_worker, shutdown, "chowder-blob-read")
    try:
        while True:
            try:
                item = out_q.get(timeout=CANCEL_POLL_S)
            except queue.Empty:
                # Cancellation is a failure, never a clean end: a consumer that
                # publishes on EOF (a complete-result cache) must not see one.
                raise_if_cancelled()
                continue
            if item is done:
                break
            yield item
            # An internal carrier may own source admission. Do not retain the previous item
            # while waiting for the next one, which may itself need that source credit.
            del item
    finally:
        # Release producers before stopping them, then drain so a full queue cannot deadlock exit.
        consumer_closed.set()
        stop.set()
        # Do not join from the worker thread during cyclic GC. Bound other joins so a stuck
        # reader cannot hang query reclamation. The native exit registry still owns
        # an outstanding worker after this bounded join gives up.
        if not worker.is_current():
            deadline = time.monotonic() + _TEARDOWN_JOIN_S
            while worker.is_alive() and time.monotonic() < deadline:
                with contextlib.suppress(queue.Empty):
                    while True:
                        out_q.get_nowait()
                worker.join(timeout=_TEARDOWN_POLL_S)
            if worker.is_alive():
                _log.warning(
                    "source worker did not exit within %.0fs of close; abandoning "
                    "the query join (a stuck read?); process exit still owns its retirement",
                    _TEARDOWN_JOIN_S,
                )
    # Only natural drain reaches this fatal-error boundary; LIMIT exits through GeneratorExit.
    if worker_error:
        raise worker_error[0]
    # A producer that stops on cancellation still posts ``done``: cancellation wins the race
    # with that EOF and is never reported as success.
    raise_if_cancelled()


def _parallel_source_stream[T](
    sources: Iterable[Any],
    per_source: Callable[[Any], Iterator[T]],
    *,
    window: int | Callable[[], int],
    advance: Callable[[T], None] | None = None,
    on_exhausted: Callable[[], None] | None = None,
) -> Generator[T, None, None]:
    """Stream batches from many sources with up to ``window`` read CONCURRENTLY — each source's
    batches produced by ``per_source(src)`` — over the shared :func:`_threaded_batch_stream`
    skeleton (whose ``emit`` / ``stop`` are thread-safe, so several workers post to one queue).
    UNORDERED across sources (a SQL source has no inherent order); each source's OWN batches keep
    their order — one worker carries a source start to finish. Memory stays bounded: the skeleton's
    output queue backpressures, so at most ``window`` sources build a batch at once. A downstream
    LIMIT closes the stream → ``stop`` → the workers exit (bounded over-fetch, like the blob
    prefetch). Callers additionally pass ``per_source`` a PER-FILE ``limit`` quota (one file stops
    at the LIMIT; over-fetch stays bounded and the downstream LIMIT truncates the total — a shared
    cross-file quota would over-count, since workers race).

    ERROR CONTRACT: a failure in ``per_source`` OR in the shared ``sources`` iterator (the lister)
    aborts the remaining workers via a LOCAL ``abort`` event and re-raises on the skeleton, which
    re-surfaces it to the consumer — never the skeleton's ``stop``, which is consumer-owned (see
    :func:`_threaded_batch_stream`'s ownership contract; setting it here swallowed the error AND
    the done sentinel, causing a permanent consumer hang.

    ``advance(item)`` is the post-emit SHARED progress tick, serialized across workers.
    ``per_source`` must NOT also report progress, or ``start_phase`` double-fires and splits the
    counter. ``on_exhausted`` runs on the producer side after every source worker completes and
    before the terminal sentinel, so downstream processing cannot delay a source phase's finish.
    It never runs for cancellation, consumer close, or producer error. ``window <= 1`` degrades to
    the serial single-worker skeleton (source concurrency one), so the concurrency is purely
    additive."""
    exhausted = object()  # next()-default sentinel (a source could legitimately be falsy)

    def _drain(
        emit: Callable[[T], None], cancelled: Callable[[], bool], src: Any, adv_lock: Any
    ) -> None:
        batches = iter(per_source(src))
        try:
            for batch in batches:
                if cancelled():
                    return
                emit(batch)
                if advance is not None:
                    with adv_lock:
                        advance(batch)
        finally:
            close = getattr(batches, "close", None)
            if close is not None:
                close()

    if not callable(window) and window <= 1:

        def produce_serial(emit: Callable[[Any], None], stop: StopToken) -> None:
            adv_lock = threading.Lock()
            src_iter = iter(sources)
            try:
                while not stop.is_set() and not is_cancelled():
                    src = next(src_iter, exhausted)
                    if src is exhausted:
                        break
                    _drain(emit, stop.is_set, src, adv_lock)
                    del src
            finally:
                close = getattr(src_iter, "close", None)
                if close is not None:
                    close()
            if not stop.is_set() and not is_cancelled() and on_exhausted is not None:
                on_exhausted()

        yield from _threaded_batch_stream(produce_serial)
        return

    def produce(emit: Callable[[Any], None], stop: StopToken) -> None:
        src_lock = threading.Lock()  # guards the shared source iterator (one source per worker)
        adv_lock = threading.Lock()  # guards the shared progress tick
        abort = _SourceStopToken(stop)  # sibling failure never sets the consumer's parent stop
        errors: list[BaseException] = []

        def source_close_failed(error: BaseException) -> None:
            errors.append(error)
            abort.set()

        ownership = _SourceOwnership(sources, source_close_failed)

        def cancelled() -> bool:
            return stop.is_set() or abort.is_set() or is_cancelled()

        def run_source_worker() -> None:
            while not cancelled():
                try:
                    # Route listing failures through the shared error channel so siblings
                    # cannot mistake a broken iterator for exhaustion.
                    with src_lock:
                        if cancelled():
                            return
                        src = next(ownership.iterator, exhausted)
                    if src is exhausted:
                        return
                    _drain(emit, cancelled, src, adv_lock)
                    del src
                except BaseException as exc:
                    errors.append(exc)
                    abort.set()
                    return

        def worker() -> None:
            from chowder._cancel import bind_cancel_token, reset_cancel_token

            try:
                # Carry sibling failure into an in-flight native window, not only
                # the between-batch loop. The original producer error still travels
                # through its own error channel; never set the consumer's stop.
                binding = bind_cancel_token(abort)
                try:
                    run_source_worker()
                finally:
                    reset_cancel_token(binding)
            except BaseException as exc:
                errors.append(exc)
                abort.set()
            finally:
                ownership.retire()

        threads: list[_PythonWorker] = []

        def widen() -> None:
            # Like _concurrent_map's prove-then-widen contract, start from the
            # effective capacity, not an unverified planned accelerator. Only
            # add workers; already-admitted sources finish under existing bounds.
            target = max(1, int(window() if callable(window) else window))
            while len(threads) < target and not cancelled():
                ownership.retain()
                try:
                    thread = _start_python_worker(worker, abort.set, "chowder-src-stream")
                except BaseException:
                    ownership.retire()
                    raise
                threads.append(thread)

        try:
            widen()
        except BaseException as exc:
            errors.append(exc)
            abort.set()
        # Deadline joins after cancellation so a stuck reader cannot withhold the terminal signal.
        deadline: float | None = None
        for t in threads:
            while t.is_alive():
                if callable(window) and not cancelled():
                    try:
                        widen()
                    except BaseException as exc:
                        errors.append(exc)
                        abort.set()
                if deadline is None and cancelled():
                    deadline = time.monotonic() + _TEARDOWN_JOIN_S
                if deadline is not None and time.monotonic() >= deadline:
                    break
                t.join(timeout=_TEARDOWN_POLL_S)
        ownership.seal()
        stragglers = [t for t in threads if t.is_alive()]
        if stragglers:
            _log.warning(
                "%d source reader(s) did not exit within %.0fs of cancellation; "
                "abandoning them (a stuck read?)",
                len(stragglers),
                _TEARDOWN_JOIN_S,
            )
        if errors:
            # ``stop`` is still unset (consumer alive), so the skeleton records this and re-raises
            # it to the consumer after the done sentinel — a loud failure, never a hang.
            raise errors[0]
        if not cancelled() and not stragglers and on_exhausted is not None:
            on_exhausted()

    yield from _threaded_batch_stream(produce)


class _ObjectStoreReader(_RangeReader):
    """A binary, SEEKABLE file object over an object-store object (s3/gs/az/http), backed by
    the retained native byte source (the ``_RangeReader`` skeleton + read-ahead) — so a remote
    file is read in range-GET chunks instead of downloaded whole (the object-store peer of
    ``HfFileSystem.open``). Python file-like consumers use its seek/read-ahead interface;
    native media codecs consume ``native_source`` directly, bypassing this Python buffer.

    ``size`` and identity come from the feed's listing or explicit HEAD. Requiring this metadata
    avoids a redundant size-only HEAD that would lose the object's available validators."""

    def __init__(
        self,
        remote: Any,
        uri: str,
        size: int,
        *,
        etag: str | None = None,
        version: str | None = None,
        last_modified_ns: int | None = None,
        readahead: int = _READAHEAD,
    ) -> None:
        super().__init__(readahead=readahead)
        self._size = int(size)
        # Retain the listed size/available identity and client without another
        # HEAD. Missing cache validators do not imply a different I/O contract.
        self.native_source = remote.open_byte_source(
            (uri, self._size, etag, version, last_modified_ns)
        )
        strong = version or (etag if etag and not etag.lstrip().startswith("W/") else None)
        self.cache_identity = json.dumps([uri, self._size, version, etag]) if strong else None

    def _fetch_range(self, offset: int, length: int) -> bytes:
        length = min(length, self._size - offset)  # native ranges must stay within pinned size
        if length <= 0:
            return b""
        # Cloud upload/cache reads share the decoder's retained native authority,
        # including size/range validation even without version headers.
        return bytes(self.native_source.read_at(offset, length))
