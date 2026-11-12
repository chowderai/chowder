"""Local and remote video batch producers."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from chowder._progress import ProgressSink
from chowder.arrow._producer.image import IMAGE_MAX_BATCH_ROWS
from chowder.arrow._producer.shared import (
    BlobSource,
)

if TYPE_CHECKING:
    from chowder.reader_config import ReaderConfig
    from chowder.whisper.planning import (
        RemoteWhisperRuntimeState,
        WhisperRuntimeState,
    )

_log = logging.getLogger(__name__)


def iter_video_batches(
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
    max_batch_rows: int = IMAGE_MAX_BATCH_ROWS,
    _whisper_runtime: WhisperRuntimeState | RemoteWhisperRuntimeState | None = None,
    _reader_config: ReaderConfig | None = None,
    _scan_progress: Any = None,
) -> Iterator[pa.RecordBatch]:
    """Stream video through the shared bounded incremental media pipeline."""
    from ..media_stream import iter_local_sources

    yield from iter_local_sources(
        pattern,
        "video",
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


def iter_video_batches_from_blobs(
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
    max_batch_rows: int = IMAGE_MAX_BATCH_ROWS,
    _whisper_runtime: WhisperRuntimeState | RemoteWhisperRuntimeState | None = None,
    _reader_config: ReaderConfig | None = None,
    _scan_progress: Any = None,
) -> Iterator[pa.RecordBatch]:
    """Stream video through the shared bounded incremental media pipeline."""
    from ..media_stream import iter_blob_sources

    yield from iter_blob_sources(
        blobs,
        "video",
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
