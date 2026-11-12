"""Shared media grid arithmetic and native source probing."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

from chowder._cancel import (
    QueryCancelledError,
    raise_if_cancelled,
)
from chowder._native import (
    grid_bounds,
    grid_index_span,
    window_count,
)
from chowder.arrow._manifest import ManifestCapability
from chowder.arrow._producer.shared import (
    _expand_source_glob,
    _max_file_bytes,
)
from chowder.arrow._source_kinds import VIDEO_EXTS
from chowder.arrow.image_schema import (
    VIDEO_SCHEMA,
)

AUDIO_MAX_BATCH_ROWS = 32
"""Window rows per RecordBatch for read_audio."""

DEFAULT_WINDOW_S = 5.0
"""The shared multimodal sampling window, in seconds per row."""

_VIDEO_DECODE_THREADS = 4
"""Per-decoder ceiling, not a pool per file. Decoder lanes beyond a file's first share the native
process-wide decoder-session budget."""

WHISPER_SAMPLE_RATE = 16000
"""whisper.cpp's required input sample rate."""

_VIDEO_METADATA_COLUMNS = frozenset(
    {"source", "window_number", "window_count", "start_s", "end_s", "duration_s"}
)
_VIDEO_FRAME_METADATA_COLUMNS = _VIDEO_METADATA_COLUMNS | {"transcript"}
assert _VIDEO_FRAME_METADATA_COLUMNS.issubset(VIDEO_SCHEMA.names)


# Video emits one VIDEO_SCHEMA row per window_s grid point, sharing the audio grid.


def _window_s(window_s: float | None) -> float:
    """The sampling window in SECONDS (one row per window): ``window_s`` or :data:`DEFAULT_WINDOW_S`
    must be positive. The shared temporal knob for read_videos (a frame per window) and read_audio
    (a window's transcript)."""
    value = DEFAULT_WINDOW_S if window_s is None else float(window_s)
    if value <= 0:
        raise ValueError(f"window_s must be positive, got {value}")
    return value


def _window_count(duration_s: float, window_s: float) -> int:
    """The DETERMINISTIC number of ``window_s``-second rows a media file of ``duration_s`` seconds
    yields = ``ceil(duration_s / window_s)`` — the grid points 0, window_s, 2·window_s, … within the
    duration. Implemented in ``src/media_grid.rs``.

    SHARED by read_videos (frame count) + read_audio (window count), and by the ``count(*)`` probe
    as well as the producer — so ``count(*)`` cannot disagree with the rows a scan returns
    (soundness by construction, not by a test of either side). read_videos is TOTAL over this grid,
    backfilling a flagged placeholder for any grid point with no decodable frame.

    The epsilon keeps an EXACT multiple robust to float noise: a 10s clip at ``window_s=5`` is 2
    rows ([0,5)/[5,10)), not 3 — a third window would contain no media at all."""
    return window_count(duration_s, window_s)


def _media_span_s(index: int, window_s: float, duration_s: float | None) -> float:
    """Timeline seconds represented by one sampled row, clamped at a known media end."""
    start = index * window_s
    end = start + window_s if duration_s is None else min(start + window_s, duration_s)
    return max(0.0, end - start)


# Grid columns map predicates to inclusive sample indexes: INDEX=k, TIME=k·window_s,
# END=(k+1)·window_s. Time bounds widen by one window for seek/PTS drift; indexes are exact.
# Declared pushdowns combine grid and source-manifest capabilities, never content columns.
_GRID_NUMBER, _GRID_TIME, _GRID_END = range(3)
_GRID_COLS: dict[str, tuple[int, int]] = {
    "window_number": (_GRID_NUMBER, 0),
    "frame_timestamp_s": (_GRID_TIME, 1),
    "start_s": (_GRID_TIME, 1),
    "end_s": (_GRID_END, 1),
}
VIDEO_GRID_PUSHDOWN_COLS = ("window_number", "frame_timestamp_s", "start_s", "end_s")
AUDIO_GRID_PUSHDOWN_COLS = ("window_number", "start_s", "end_s")
MEDIA_MANIFEST = ManifestCapability(
    integer_fields=frozenset({"window_count"}), number_fields=frozenset({"duration_s"})
)
VIDEO_PUSHDOWN_COLS = VIDEO_GRID_PUSHDOWN_COLS + MEDIA_MANIFEST.columns
AUDIO_PUSHDOWN_COLS = AUDIO_GRID_PUSHDOWN_COLS + MEDIA_MANIFEST.columns
assert set(VIDEO_GRID_PUSHDOWN_COLS) <= _GRID_COLS.keys(), (
    "a VIDEO pushdown col is unknown to _grid_bounds"
)
assert set(AUDIO_GRID_PUSHDOWN_COLS) <= _GRID_COLS.keys(), (
    "an AUDIO pushdown col is unknown to _grid_bounds"
)

_FULL_GRID: tuple[int, int | None] = (0, None)


def _grid_bounds(
    filters: list[tuple[str, str, Any]] | None, window_s: float
) -> tuple[int, int | None]:
    """Translate pushed structural predicates on the sampling grid's columns into an inclusive
    grid-index range ``(k_lo, k_hi)`` to emit (``k_hi=None`` ⟹ unbounded above). Implemented in
    ``src/pushdown_bounds.rs``.

    CONSERVATIVE by contract: it must never drop a window whose row could satisfy a predicate — the
    ``FilterExec`` DataFusion keeps above (these filters are pushed ``Inexact``) re-checks every
    row, so over-emitting is correct and only UNDER-emitting is a wrong result. Time columns
    (``frame_timestamp_s``/``start_s``/``end_s``) map to an index via ``window_s`` with a
    1-window margin (a seek lands the nearest frame, whose presentation time drifts within the
    window; the audio grid is exact but shares the margin harmlessly); the one-based
    ``window_number`` is exact.
    ``!=`` / unrecognized columns / non-numeric literals don't
    constrain the range (left to the FilterExec). ``(0, None)`` when nothing is pushed."""
    return grid_bounds(filters, window_s)


def _grid_indices(n: int, grid_range: tuple[int, int | None]) -> range:
    """The grid indices ``k`` in ``[0, n)`` that survive ``grid_range`` — for the count-bounded
    samplers. Empty when the pushed range excludes the whole file. Span computed in
    ``src/media_grid.rs``."""
    return range(*grid_index_span(n, grid_range))


def count_video_frames(
    pattern: str, window_s: float | None, max_bytes: int | None = None
) -> int | None:
    """EXACT row count for ``read_videos(pattern, window_s)`` WITHOUT decoding — the metadata-only
    **count probe**. A video's rows are its sampled frames = the grid-point count from its DURATION
    (read cheaply from the container header — no frame decode). Sums over the matching, non-oversize
    files (an unopenable video / one with no video stream counts 0, as a scan would emit ~none).

    Returns ``None`` if ANY openable video lacks a duration — then it can't be exact for the whole
    glob, so ``count(*)`` falls back to a real decode-scan (:func:`CountStarProbeRule` only fires on
    an exact count). ``read_videos`` is total over the grid, so this equals the emitted row count
    exactly. ``max_bytes`` is the scan's file limit (default: the local cap). See
    ``src/count_star.rs``."""
    return _count_media_files(pattern, VIDEO_EXTS, "video", window_s, max_bytes)


def _count_source_handle(target: Any, kind: str, window_s: float) -> int | None:
    """Probe the same pinned source as scans, without decoding a known grid.

    Missing/invalid media contributes zero; a source error declines the entire
    exact-count optimization instead of silently removing a source from SQL.
    """
    from chowder._native import _AudioCodecError, _VideoCodecError

    from ..media_stream import READ_SIZE, native_source_for_handle

    raise_if_cancelled()
    source = None
    try:
        source, _fd = native_source_for_handle(target)
        readahead = getattr(target, "_readahead", READ_SIZE)
        if kind == "video":
            with contextlib.closing(
                source.open_video(window_s, readahead, content=False, threads=1)
            ) as reader:
                present = reader.has_video
                duration = reader.duration_s
        else:
            info = source.probe_audio(readahead)
            present = info is not None
            duration = info[0] if info is not None else None
        source.validate()
        raise_if_cancelled()
        if not present:
            return 0
        return None if duration is None else _window_count(duration, window_s)
    except (_AudioCodecError, _VideoCodecError):
        return 0
    except QueryCancelledError:
        raise  # This is an InterruptedError/OSError subclass, not a cache miss.
    except OSError:
        return None
    finally:
        if source is not None and source is not getattr(target, "native_source", None):
            source.close()


def _count_media_files(
    pattern: str,
    extensions: frozenset[str],
    kind: str,
    window_s: float | None,
    max_bytes: int | None = None,
) -> int | None:
    """Shared local count traversal; retain bounded one-source-at-a-time probing."""
    import os

    window = _window_s(window_s)
    if max_bytes is None:
        max_bytes = _max_file_bytes()
    total = 0
    for path in _expand_source_glob(pattern, extensions):
        raise_if_cancelled()
        try:
            target = path.open("rb")
        except QueryCancelledError:
            raise
        except OSError:
            continue
        try:
            with target:
                # Check the opened inode, not a pathname that can change before open.
                if os.fstat(target.fileno()).st_size > max_bytes:
                    continue
                n = _count_source_handle(target, kind, window)
        except QueryCancelledError:
            raise
        except OSError:
            return None
        raise_if_cancelled()
        if n is None:
            return None
        total += n
    return total


def _grid_placeholder_frames(
    n: int,
    window_s: float,
    grid_range: tuple[int, int | None] = _FULL_GRID,
    duration_s: float | None = None,
) -> Iterator[tuple[bytes, int, int, float, float | None]]:
    """The metadata-only frame grid: exactly ``n`` empty-placeholder rows fixed by the duration
    alone — no container, no decode, no PyAV. Used when a projection needs the row grid but no bytes
    (``SELECT source``/``window_number``, or the frame axis of a transcript-only read). Keeps the
    seek sampler free of a None-container path (mechanism #2 without a dual-encoded invariant). A
    pushed ``grid_range`` slices the emitted rows (pure arithmetic — no bytes either way)."""
    for k in _grid_indices(n, grid_range):
        yield b"", k, n, k * window_s, duration_s
