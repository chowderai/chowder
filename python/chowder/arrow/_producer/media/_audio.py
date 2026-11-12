"""Local and remote audio batch producers and remote count probes."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from chowder._cancel import (
    CANCEL_POLL_S,
    QueryCancelledError,
    bind_cancel_token,
    capture_source_stop,
    is_cancelled,
    raise_if_cancelled,
    reset_cancel_token,
)
from chowder._native import (
    _start_python_worker,
    audio_windows,
)
from chowder._progress import ProgressSink
from chowder.arrow._producer.shared import (
    BlobSource,
    _as_blob_source,
)
from chowder.arrow._source_kinds import AUDIO_EXTS

from ._decode import (
    _FULL_GRID,
    AUDIO_MAX_BATCH_ROWS,
    _count_media_files,
    _count_source_handle,
    _window_s,
)

if TYPE_CHECKING:
    from chowder.reader_config import ReaderConfig
    from chowder.whisper.planning import (
        RemoteWhisperRuntimeState,
        WhisperRuntimeState,
    )

_log = logging.getLogger(__name__)

# Audio rows use the same window_s grid as video. Duration alone supplies count(*);
# silent windows still emit rows. Transcription runs only when projected.
# Audio must open the duration header even for metadata-only projections.


def count_audio_windows(
    pattern: str, window_s: float | None, max_bytes: int | None = None
) -> int | None:
    """EXACT row count for ``read_audio(pattern, window_s)`` WITHOUT decoding — the metadata-only
    **count probe**. An audio file's rows are its windows = ``ceil(duration / window_s)``, from the
    container DURATION header (no decode, no transcription). Sums over matching, non-oversize files
    (an unopenable file / one with no audio stream counts 0, as the scan would emit ~none).

    Returns ``None`` if ANY openable file lacks a duration → ``count(*)`` falls back to a real scan
    (:func:`CountStarProbeRule` only fires on an exact count). read_audio is total over the window
    grid, so this equals the emitted row count exactly. ``max_bytes`` is the scan's file limit
    (default: the local cap)."""
    return _count_media_files(pattern, AUDIO_EXTS, "audio", window_s, max_bytes)


def _remote_count_probe(
    kind: str,
    blobs: Callable[[], Iterable[tuple[str, bytes] | BlobSource]],
    window_s: float | None,
    file_limit: Callable[[], int] | None = None,
) -> Callable[[], int | None]:
    """A ``count(*)`` probe for a REMOTE blob glob (object storage / ``hf://``) that avoids the full
    decode: images = the listing count (no bytes read); video/audio = summed
    ``ceil(duration/window_s)`` from each file's header (a range-GET via ``open_handle`` — no
    whole-file download). Returns a ``() -> int | None`` for ``PyGenProvider`` →
    :func:`CountStarProbeRule`; ``None`` (any file not cheaply-exact, or a transport error) falls
    back to a real scan. Oversize files are already dropped at the lister
    (:func:`~chowder.engine._backends._remote_blobs`/``_hf_blobs``), so this feed matches the scan's
    under local admission policy. The worker also checks an optional lower server
    ``file_limit`` before probing each blob.

    Runs the feed on a WORKER THREAD: native listing and Source I/O use ``block_on``,
    which panics on the DataFusion tokio poll thread the count rule fires on (the same reason
    :func:`_threaded_batch_stream` exists); ``join`` releases the GIL so the worker runs Python.
    ``count(*)`` over ``read_documents``/``read_text`` isn't wired here — a document needs the
    pdfium page tree (the doc feed offers no ``open_handle``) and text is intrinsically all-bytes;
    both stay a real scan. See ``src/count_star.rs``."""

    def probe() -> int | None:
        result: list[int | None] = []
        cancellation_errors: list[QueryCancelledError] = []
        stop = capture_source_stop()

        def _run() -> None:
            binding = bind_cancel_token(stop)
            source = None
            try:
                window = _window_s(window_s)
                # The lister drops files above the local cap; a remote server's lower limit
                # (``file_limit``) is applied here, as its scan applies it.
                limit = None if file_limit is None else file_limit()
                total = 0
                source = iter(blobs())
                while True:
                    raise_if_cancelled()
                    try:
                        raw = next(source)
                    except StopIteration:
                        break
                    blob = _as_blob_source(raw)
                    if limit is not None and blob.size is not None and blob.size > limit:
                        continue
                    n = _count_one_blob(kind, blob, window)
                    raise_if_cancelled()
                    if n is None:
                        result.append(None)
                        return
                    total += n
                result.append(total)
            except QueryCancelledError as error:
                # Transfer cancellation to the caller rather than reporting it
                # as an unhandled worker error or the full-scan sentinel.
                cancellation_errors.append(error)
            except Exception:
                result.append(None)
            finally:
                try:
                    close = getattr(source, "close", None)
                    if close is not None:
                        try:
                            close()
                        except QueryCancelledError:
                            # Cancellation during iterator cleanup must not escape
                            # through the native worker's unraisable-error hook.
                            # The caller still observes the authoritative query token.
                            pass
                        except Exception:
                            # This is a best-effort count optimization, not a source
                            # result stream. Cleanup must not replace its outcome.
                            _log.debug("count-probe iterator cleanup failed", exc_info=True)
                finally:
                    reset_cancel_token(binding)

        # Reuse source-worker ownership: bounded query cancellation may return
        # before the callback, but process exit must still retire that callback.
        worker = _start_python_worker(_run, stop.set, "chowder-remote-count")
        try:
            while worker.is_alive() and not is_cancelled():
                worker.join(timeout=CANCEL_POLL_S)
        finally:
            stop.set()
        if is_cancelled():
            # Raise like the sibling local count helpers: `None` is the "not cheaply exact →
            # full scan" sentinel, and a cancelled probe must never start the scan the user
            # just cancelled.
            raise_if_cancelled()
        if cancellation_errors:
            raise cancellation_errors[0]
        return result[0] if result else None

    return probe


def _count_one_blob(kind: str, blob: BlobSource, window_s: float) -> int | None:
    """The cheap row count for ONE remote blob, or ``None`` when it can't be counted cheaply-exactly
    (→ the whole probe declines to a real scan). See :func:`_remote_count_probe`."""
    if kind == "image":
        return 1
    # Keep the cheap duration-header capability explicit: only video/audio blobs
    # qualify. MEDIA_KINDS currently contains the same two names, but describes
    # routing; extending that set must not automatically opt a kind into this probe.
    if kind not in ("video", "audio"):
        return None
    if blob.open_handle is None:
        return None  # Never fetch a whole source merely to optimize count(*).
    try:
        with blob.open_handle() as target:
            return _count_source_handle(target, kind, window_s)
    except QueryCancelledError:
        raise
    except OSError:
        return None


def _audio_windows(
    duration_s: float,
    window_s: float,
    source: str,
    buckets: dict[int, list[Any]] | None,
    grid_range: tuple[int, int | None] = _FULL_GRID,
) -> Iterator[tuple[str, int, int, float, float, float, Any]]:
    """Enumerate a file's ``ceil(duration/window_s)`` windows as
    ``(source, index, count, start_s, end_s, duration_s, transcript)`` rows — ``transcript`` is the
    window's bucketed segment list (``None`` when unprojected). Implemented in
    ``src/media_grid.rs``.

    A pushed ``grid_range`` slices these decode-free rows. The shared incremental pipeline owns
    transcription lookahead and any continuation needed before the selected rows.
    The last window's ``end_s``
    is clamped to the duration, so it reports the real span of media it covers. The native iterator
    allocates one tuple per consumed row, so a LIMIT does not materialize the remaining grid."""
    for row in audio_windows(duration_s, window_s, source, buckets, grid_range):
        raise_if_cancelled()
        yield row


def iter_audio_batches(
    pattern: str,
    *,
    window_s: float | None = None,
    cache_dir: str | Path | None = None,
    compute_endpoint: str | None = None,
    compute_token: str | None = None,
    _media_transport: Any = None,
    columns: list[str] | None = None,
    limit: int | None = None,
    filters: list[tuple[str, str, Any]] | None = None,
    progress: ProgressSink | None = None,
    max_batch_rows: int = AUDIO_MAX_BATCH_ROWS,
    _whisper_runtime: WhisperRuntimeState | RemoteWhisperRuntimeState | None = None,
    _reader_config: ReaderConfig | None = None,
    _scan_progress: Any = None,
) -> Iterator[pa.RecordBatch]:
    """Stream audio through the shared bounded incremental media pipeline."""
    from ..media_stream import iter_local_sources

    yield from iter_local_sources(
        pattern,
        "audio",
        window_s=window_s,
        cache_dir=cache_dir,
        compute_endpoint=compute_endpoint,
        compute_token=compute_token,
        _media_transport=_media_transport,
        columns=columns,
        limit=limit,
        filters=filters,
        progress=progress,
        max_batch_rows=max_batch_rows,
        _whisper_runtime=_whisper_runtime,
        _reader_config=_reader_config,
        _scan_progress=_scan_progress,
    )


def iter_audio_batches_from_blobs(
    blobs: Iterable[tuple[str, bytes] | BlobSource],
    *,
    window_s: float | None = None,
    cache_dir: str | Path | None = None,
    compute_endpoint: str | None = None,
    compute_token: str | None = None,
    _media_transport: Any = None,
    columns: list[str] | None = None,
    limit: int | None = None,
    filters: list[tuple[str, str, Any]] | None = None,
    progress: ProgressSink | None = None,
    max_batch_rows: int = AUDIO_MAX_BATCH_ROWS,
    _whisper_runtime: WhisperRuntimeState | RemoteWhisperRuntimeState | None = None,
    _reader_config: ReaderConfig | None = None,
    _scan_progress: Any = None,
) -> Iterator[pa.RecordBatch]:
    """Stream audio through the shared bounded incremental media pipeline."""
    from ..media_stream import iter_blob_sources

    yield from iter_blob_sources(
        blobs,
        "audio",
        window_s=window_s,
        cache_dir=cache_dir,
        compute_endpoint=compute_endpoint,
        compute_token=compute_token,
        _media_transport=_media_transport,
        columns=columns,
        limit=limit,
        filters=filters,
        progress=progress,
        max_batch_rows=max_batch_rows,
        _whisper_runtime=_whisper_runtime,
        _reader_config=_reader_config,
        _scan_progress=_scan_progress,
    )
