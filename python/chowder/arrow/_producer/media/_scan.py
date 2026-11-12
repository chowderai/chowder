"""Shared media scan planning, quota accounting, and row accumulation."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from chowder._native import (
    QuotaFlusher,
)
from chowder._progress import ProgressSink
from chowder.arrow._manifest import source_may_match
from chowder.arrow._producer.image import _build_image_batch
from chowder.arrow._producer.shared import (
    _media_metadata_column,
    _needs_content,
    _source_read_progress,
    _SourceProgress,
    _temporal_window_column,
    _zero_column_batch,
)
from chowder.arrow._source_kinds import SOURCE_PROGRESS_PHASE_IDS
from chowder.arrow.audio_schema import AUDIO_SCHEMA, validate_audio_columns
from chowder.arrow.image_schema import (
    VIDEO_SCHEMA,
    validate_video_columns,
)

from ._decode import (
    _VIDEO_FRAME_METADATA_COLUMNS,
    DEFAULT_WINDOW_S,
    MEDIA_MANIFEST,
    _grid_bounds,
    _window_count,
    _window_s,
)
from ._transcript import _PLACEHOLDER_FRAME_ERROR, _whisper_language, _WhisperPlanPin

if TYPE_CHECKING:
    from chowder.whisper.planning import (
        RemoteWhisperRuntimeState,
        WhisperRuntimeState,
    )


def _quota_flusher(
    render: Callable[[], pa.RecordBatch],
    pending: Callable[[], int],
    *,
    max_batch_rows: int,
    limit: int | None,
    advance: Callable[[int], None],
) -> tuple[
    Callable[[], tuple[pa.RecordBatch | None, bool]],
    Callable[[], pa.RecordBatch | None],
    Callable[[], int | None],
]:
    """The batch-flush quota helper shared by media accumulators (frame/window): the ``emitted``
    counter, the flush-at-``max_batch_rows``-or-``limit`` decision,
    and the trailing flush. Implemented in ``src/quota_flush.rs``.

    It lives in ONE place because a slip in the ``done`` arithmetic silently over- or under-serves a
    ``LIMIT`` — it doesn't crash, it returns the wrong number of rows — and the three accumulators
    used to each carry a verbatim copy.

    The caller keeps its own named column buffers and supplies two closures over them: ``render()``
    — assemble a batch from the buffers AND clear them (the per-source ``_build_*_batch`` call) —
    and ``pending()`` — how many rows are buffered but not yet flushed. Only the ARITHMETIC is
    native; the column layout stays with the producer that owns its schema. Returns
    ``(note, flush, remaining)``:

      - ``note()`` → ``(batch|None, done)``: call AFTER appending one row; returns the batch to emit
        at a flush boundary (``None`` otherwise) and whether the ``limit`` quota is now met;
      - ``flush()`` → the trailing partial batch (or ``None``);
      - ``remaining()`` → rows still owed the ``limit`` quota, counting the buffered-not-yet-flushed
        ones (``None`` = unbounded) — a budget for how many rows of the next source to
        decode. It must count the buffered rows too; subtracting only ``emitted`` would over-read
        at every file boundary."""
    flusher = QuotaFlusher(render, advance, max_batch_rows=max_batch_rows, limit=limit)
    # Pass pending state explicitly so Rust-backed buffers avoid a Python callback per row.
    return (
        lambda: flusher.note(pending()),
        lambda: flusher.flush(pending()),
        lambda: flusher.remaining(pending()),
    )


def _video_frame_accumulator(
    proj: list[str],
    max_batch_rows: int,
    limit: int | None,
    advance: Callable[[int], None],
    window_s: float,
) -> Any:
    """A tiny stateful accumulator shared by the local + remote video producers: append sampled
    frames (name, jpeg, index, count, timestamp, transcript), auto-flushing a VIDEO_SCHEMA batch at
    ``max_batch_rows`` or the ``limit`` quota (the shared :func:`_quota_flusher` spine). ``add``
    returns the batch to emit (or ``None``); ``flush`` returns the trailing partial batch (or
    ``None``); ``remaining`` reports rows owed, including buffered rows. Keeps the producers from
    diverging on the frame-batching + LIMIT logic."""
    names: list[str] = []
    data: list[bytes] = []
    numbers: list[int] = []
    counts: list[int | None] = []
    starts: list[float] = []
    ends: list[float] = []
    durations: list[float | None] = []
    frame_timestamps: list[float | None] = []
    transcripts: list[Any] = []  # per-frame list of segment dicts; only built if projected
    errors: list[str | None] = []  # per-frame failure: the placeholder reason or the transcript's
    placeholders: list[bool] = []  # per-frame: emitted without a decodable frame
    want_sizes = "size_bytes" in proj
    want_transcript = "transcript" in proj
    # Empty decoded payloads are placeholders; metadata-only scans leave every payload empty.
    want_frames = _needs_content(proj, _VIDEO_FRAME_METADATA_COLUMNS)

    def _render() -> pa.RecordBatch:
        # Frame size_bytes measures encoded bytes; compute lengths only when projected.
        batch = _build_image_batch(
            names,
            proj,
            schema=VIDEO_SCHEMA,
            data=data,
            sizes=[len(d) for d in data] if want_sizes else None,
            window_number=numbers,
            window_count=counts,
            start_s=starts,
            end_s=ends,
            duration_s=durations,
            frame_timestamp_s=frame_timestamps,
            transcript=transcripts if want_transcript else None,
            errors=errors if want_frames else None,
            placeholders=placeholders if want_frames else None,
        )
        for column in (
            names,
            data,
            numbers,
            counts,
            starts,
            ends,
            durations,
            frame_timestamps,
            transcripts,
            errors,
            placeholders,
        ):
            column.clear()
        return batch

    note, flush, remaining = _quota_flusher(
        _render, lambda: len(data), max_batch_rows=max_batch_rows, limit=limit, advance=advance
    )

    def add(
        *,
        source: str,
        jpeg: bytes,
        grid_index: int,
        window_count: int | None,
        frame_timestamp_s: float,
        duration: float | None,
        transcript: Any = None,
        error: str | None = None,
    ) -> tuple[pa.RecordBatch | None, bool]:
        """Append one sampled window using explicit names for its identity and coordinates.
        ``error`` is the file's transcript failure, if any; a placeholder window's own reason
        precedes it, and a decoded frame's probe failure (if any) is the assembler's to report."""
        names.append(source)
        data.append(jpeg)
        placeholder = want_frames and not jpeg
        placeholders.append(placeholder)
        errors.append(_PLACEHOLDER_FRAME_ERROR if placeholder else error)
        start = grid_index * window_s
        numbers.append(grid_index + 1)
        counts.append(window_count)
        starts.append(start)
        ends.append(min(start + window_s, duration) if duration is not None else start + window_s)
        durations.append(duration)
        frame_timestamps.append(frame_timestamp_s)
        transcripts.append(transcript)
        return note()

    return add, flush, remaining


# Share projection, quota, grid and transcription decisions across local/blob producers.
# Enumeration and source-size admission remain with each caller.


_MediaAccumulator = Callable[
    [list[str], int, int | None, Callable[[int], None], float],
    tuple[Any, Any, Callable[[], int | None]],
]


@dataclass(frozen=True)
class _MediaKindSpec:
    """Typed per-kind facts consumed by the shared media-scan preamble."""

    validate_columns: Callable[[list[str] | None], list[str]]
    accumulator: _MediaAccumulator
    source_unit: str
    progress_label: str
    work_metric: str
    frame_metadata_columns: frozenset[str] | None


_MEDIA_KINDS_SPEC: dict[str, _MediaKindSpec] = {
    "video": _MediaKindSpec(
        validate_video_columns,
        _video_frame_accumulator,
        "video",
        "Read videos",
        "frames",
        _VIDEO_FRAME_METADATA_COLUMNS,
    ),
    # The lambda defers lookup until _audio_window_accumulator is defined below.
    "audio": _MediaKindSpec(
        validate_audio_columns,
        lambda proj, rows, limit, advance, window: _audio_window_accumulator(
            proj, rows, limit, advance, window
        ),
        "audio file",
        "Read audio",
        "windows",
        None,
    ),
}


@dataclass(frozen=True)
class _MediaScan:
    """One media scan's resolved decisions, shared by every entry point for that kind."""

    proj: list[str]
    #: Seconds per row: video-frame sampling and audio-window duration.
    window_s: float
    #: Pushed timestamp/window filters expressed as a slice of the sampling grid.
    grid_range: tuple[int, int | None]
    #: The same pushed filter list, retained separately for source-manifest evaluation. Grid and
    #: manifest capabilities share transport but never interpretation.
    filters: list[tuple[str, str, Any]] | None
    #: The projection-gated content axes (mechanism #2): frames need a decode, while ``transcript``
    #: needs the bounded incremental transcription adapter.
    need_frames: bool
    need_transcript: bool
    #: Per-source chunk preparation/request window, not the number of active source files.
    transcribe_window: int | Callable[[], int]
    #: The one frozen local/remote plan authority for every transcription in this scan.
    whisper_runtime: Any
    whisper_plan_pin: _WhisperPlanPin | None
    whisper_language: str | None
    #: Source progress plus the secondary row-work tick used by accumulators.
    source_progress: _SourceProgress
    #: Set only when a parallel per-source worker actually stops on its local pushed quota. This is
    #: terminal control-flow state, not a duplicate output counter; PyGenExec still classifies the
    #: SQL termination. An unset event lets a LIMIT above the corpus retain early natural finish.
    quota_stopped: threading.Event | None
    advance: Callable[[int], None]
    add: Any
    flush: Any
    #: Authoritative quota, including rows buffered by the shared accumulator but not yet emitted.
    remaining: Callable[[], int | None]
    _fresh_accumulator: Callable[[], tuple[Any, Any]]
    #: One query-scoped server contract snapshot shared by admission and cache/transport paths.
    remote_capabilities: dict[str, Any] | None = None

    def fresh_accumulator(self) -> tuple[Any, Any]:
        """A SECOND accumulator over the same decisions, for a concurrent per-file worker: it
        needs its own batch buffer and its own ``limit`` quota (a shared cross-file quota would
        over-count, since workers race), and it must NOT tick progress — ``advance`` owns that."""
        return self._fresh_accumulator()

    def finish_after_parallel_exhaustion(self) -> None:
        """Finish only when every worker naturally exhausts instead of stopping on its quota."""
        if self.quota_stopped is None or not self.quota_stopped.is_set():
            self.source_progress.finish()

    def mark_parallel_quota_stop(self) -> None:
        """Record that at least one worker returned because its local row quota was satisfied."""
        if self.quota_stopped is not None:
            self.quota_stopped.set()

    @property
    def has_manifest_filter(self) -> bool:
        """Whether this scan needs a duration-header manifest probe before expensive work."""
        return bool(
            self.filters
            and any(MEDIA_MANIFEST.supports(column, op) for column, op, _v in self.filters)
        )

    def source_may_match(self, duration_s: float | None) -> bool:
        """Whether a source with this authoritative duration can pass its manifest predicates."""
        facts: dict[str, int | float | None] = {
            "duration_s": duration_s,
            "window_count": (
                None if duration_s is None else _window_count(duration_s, self.window_s)
            ),
        }
        return source_may_match(MEDIA_MANIFEST, facts, self.filters)

    def settle_source(
        self,
        outcome: str = "processed",
        *,
        media_seconds: float | None = None,
    ) -> None:
        """Settle one media source, optionally adding the timeline duration actually processed."""
        metrics = (
            {"media_seconds": media_seconds}
            if media_seconds is not None and media_seconds > 0
            else None
        )
        self.source_progress.settle(outcome, metrics=metrics)

    def record_cache_hit(self) -> None:
        """Report one source transcript served from the persistent results cache."""
        self.source_progress.observe(1, metric="cache_hits")


def _media_scan(
    kind: str,
    *,
    columns: list[str] | None,
    limit: int | None,
    filters: list[tuple[str, str, Any]] | None,
    window_s: float | None,
    max_batch_rows: int,
    progress: ProgressSink | None = None,
    progress_total: int | None = None,
    whisper_runtime: WhisperRuntimeState | RemoteWhisperRuntimeState | None = None,
    compute_endpoint: str | None = None,
    compute_token: str | None = None,
    scan_progress: Any = None,
) -> _MediaScan | None:
    """Resolve one media scan's decisions, or ``None`` for ``LIMIT 0`` (a query returning no rows
    must do no work — the caller returns immediately)."""
    spec = _MEDIA_KINDS_SPEC[kind]
    proj = spec.validate_columns(columns)
    if limit is not None and limit <= 0:
        return None
    win = _window_s(window_s)
    need_transcript = "transcript" in proj
    if need_transcript and whisper_runtime is None:
        from chowder.whisper.planning import RemoteWhisperRuntimeState, WhisperRuntimeState

        endpoint = (compute_endpoint or "").strip()
        whisper_runtime = (
            RemoteWhisperRuntimeState(endpoint, compute_token)
            if endpoint
            else WhisperRuntimeState()
        )
    whisper_operation = "read_audio" if kind == "audio" else "read_videos"
    whisper_plan_pin = (
        _WhisperPlanPin(whisper_runtime, whisper_operation)
        if need_transcript and whisper_runtime is not None
        else None
    )
    source_progress = _source_read_progress(
        progress,
        total=progress_total,
        unit=spec.source_unit,
        label=spec.progress_label,
        phase_id=SOURCE_PROGRESS_PHASE_IDS[kind],
        auto_finish=False,
        scan_progress=scan_progress,
    )

    def advance(n_rows: int) -> None:
        source_progress.work(n_rows, metric=spec.work_metric)

    add, flush, remaining = spec.accumulator(proj, max_batch_rows, limit, advance, win)

    def _fresh_accumulator() -> tuple[Any, Any]:
        add, flush, _remaining = spec.accumulator(proj, max_batch_rows, limit, lambda _n: None, win)
        return add, flush

    return _MediaScan(
        proj=proj,
        window_s=win,
        grid_range=_grid_bounds(filters, win),
        filters=filters,
        need_frames=spec.frame_metadata_columns is not None
        and _needs_content(proj, spec.frame_metadata_columns),
        need_transcript=need_transcript,
        transcribe_window=(
            whisper_plan_pin.effective_media_window if whisper_plan_pin is not None else 1
        ),
        whisper_runtime=whisper_runtime,
        whisper_plan_pin=whisper_plan_pin,
        whisper_language=_whisper_language() if need_transcript else None,
        source_progress=source_progress,
        quota_stopped=threading.Event() if limit is not None else None,
        advance=advance,
        add=add,
        flush=flush,
        remaining=remaining,
        _fresh_accumulator=_fresh_accumulator,
    )


def _build_audio_batch(
    proj: list[str],
    *,
    source: list[str],
    window_number: list[int],
    window_count: list[int],
    start_s: list[float],
    end_s: list[float],
    duration_s: list[float],
    error: list[str | None],
    transcript: list[Any] | None = None,
) -> pa.RecordBatch:
    """Assemble one ``AUDIO_SCHEMA`` RecordBatch (projected to ``proj``) from per-window columns.
    Row count is ``len(source)``. Only projected columns are built; ``transcript`` is required iff
    projected. ``error`` is the per-window ``metadata.error`` (the file's transcript failure, or
    ``None``)."""
    if not proj:
        return _zero_column_batch(source)
    if "transcript" in proj and transcript is None:
        raise AssertionError("transcript was projected but no segments were provided")

    def _col(name: str) -> pa.Array:
        if name == "source":
            return pa.array(source, type=pa.string())
        window_column = _temporal_window_column(
            name,
            window_number=window_number,
            window_count=window_count,
            start_s=start_s,
            end_s=end_s,
            duration_s=duration_s,
        )
        if window_column is not None:
            return window_column
        if name == "transcript":
            return pa.array(transcript, type=AUDIO_SCHEMA.field("transcript").type)
        if name == "metadata":
            return _media_metadata_column(error)
        raise AssertionError(f"unhandled audio column {name!r}")

    out_schema = pa.schema([AUDIO_SCHEMA.field(c) for c in proj])
    return pa.RecordBatch.from_arrays([_col(c) for c in proj], schema=out_schema)


def _audio_window_accumulator(
    proj: list[str],
    max_batch_rows: int,
    limit: int | None,
    advance: Callable[[int], None],
    _window_s: float = DEFAULT_WINDOW_S,
) -> Any:
    """Stateful accumulator shared by the local + remote audio producers: append windows, auto-flush
    an AUDIO_SCHEMA batch at ``max_batch_rows`` or the ``limit`` quota (the shared
    :func:`_quota_flusher` spine). ``add`` → ``(batch|None, done)``; ``flush`` → the trailing batch
    (or ``None``); ``remaining`` reports the shared quota. Mirrors the video accumulator."""
    src: list[str] = []
    cidx: list[int] = []
    ccount: list[int] = []
    starts: list[float] = []
    ends: list[float] = []
    durs: list[float] = []
    transcripts: list[Any] = []
    errors: list[str | None] = []
    want_transcript = "transcript" in proj

    def _render() -> pa.RecordBatch:
        batch = _build_audio_batch(
            proj,
            source=src,
            window_number=cidx,
            window_count=ccount,
            start_s=starts,
            end_s=ends,
            duration_s=durs,
            transcript=transcripts if want_transcript else None,
            error=errors,
        )
        for column in (src, cidx, ccount, starts, ends, durs, transcripts, errors):
            column.clear()
        return batch

    note, flush, remaining = _quota_flusher(
        _render, lambda: len(src), max_batch_rows=max_batch_rows, limit=limit, advance=advance
    )

    def add(
        source: str,
        index: int,
        count: int,
        start: float,
        end: float,
        duration: float,
        transcript: Any,
        error: str | None = None,
    ) -> tuple[pa.RecordBatch | None, bool]:
        src.append(source)
        cidx.append(index + 1)
        ccount.append(count)
        starts.append(start)
        ends.append(end)
        durs.append(duration)
        transcripts.append(transcript)
        errors.append(error)
        return note()

    return add, flush, remaining
