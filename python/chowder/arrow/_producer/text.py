"""Incremental line-oriented text RecordBatch producers."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Collection, Iterable, Iterator
from typing import Any

import pyarrow as pa

from chowder._native import QuotaFlusher, TextLines, TextLineScan
from chowder._progress import ProgressSink
from chowder.arrow._producer.shared import (
    _pushed_upper_ceiling,
    _source_read_progress,
)
from chowder.arrow.text_schema import TEXT_SCHEMA, validate_text_columns

TEXT_MAX_BATCH_ROWS = 1024
"""Lines per RecordBatch for read_text."""


# Local text scans run in src/text_source.rs; these utilities serve uploaded Flight
# blobs with the same decoding, projection, counting and quota contract.

_TEXT_CHUNK = 1 << 20


TEXT_PUSHDOWN_COLS = ("line_number",)


def _line_ceiling(filters: list[tuple[str, str, Any]] | None) -> int | None:
    """The number of leading lines needed per file for a pushed one-based ``line_number`` upper
    bound. For example, ``WHERE line_number < 100`` reads at most 99 lines."""
    return _pushed_upper_ceiling(filters, "line_number")


def iter_text_batches(
    sources: Iterable[tuple[str, Callable[[], Any]]],
    *,
    columns: list[str] | None = None,
    limit: int | None = None,
    filters: list[tuple[str, str, Any]] | None = None,
    progress: ProgressSink | None = None,
    max_batch_rows: int = TEXT_MAX_BATCH_ROWS,
) -> Iterator[pa.RecordBatch]:
    """Stream line-grain (``TEXT_SCHEMA``) batches from ``sources`` — an iterable of ``(name,
    open_stream)`` where ``open_stream()`` returns a binary, incrementally-readable file object. The
    uploaded-text adapter used by the Flight server. SQL file and object-store scans use
    DataFusion's native text source. Each file is read INCREMENTALLY; a ``limit``
    (LIMIT) stops mid-file and skips the rest. A pushed ``line_number`` upper bound (``filters``,
    via :func:`_line_ceiling`) stops each file at its cap — "first k lines of every file" reads no
    further. A file that fails to open/read aborts the query, matching the native ``read_text``
    source: returning a silently incomplete row set is never a successful read."""
    proj = validate_text_columns(columns)
    if limit is not None and limit <= 0:
        return
    ceiling = _line_ceiling(filters)  # per-file leading-row count (None = every line)
    if ceiling is not None and ceiling <= 0:
        return  # a one-based bound below line 1 excludes every source; open/read nothing
    source_progress = _source_read_progress(
        progress,
        total=len(sources) if isinstance(sources, Collection) else None,
        unit="text file",
        label="Read text",
        phase_id="source.read.text",
        auto_finish=False,
    )

    def _advance(n_rows: int) -> None:
        source_progress.work(n_rows, metric="lines")

    # Keep handle lifetime in the generator so early LIMIT closure releases it under the GIL.
    # Rust Drop can run off-GIL under GC; see src/python_bridge/finalization.rs.
    scan = TextLineScan(
        pa.schema([TEXT_SCHEMA.field(c) for c in proj]),
        QuotaFlusher(lambda: None, _advance, max_batch_rows=max_batch_rows, limit=limit),
    )
    for name, open_stream in sources:
        try:
            fileobj = open_stream()
        except OSError as exc:
            raise OSError(f"read_text: opening {name!r} failed: {exc}") from exc
        try:
            with contextlib.closing(fileobj):
                scan.start_file(name, TextLines(fileobj, _TEXT_CHUNK, "content" in proj), ceiling)
                yield from scan
        except OSError as exc:
            raise OSError(f"read_text: reading {name!r} failed: {exc}") from exc
        source_progress.settle()
        if scan.done:
            return
    tail = scan.flush()
    # Reaching this point means the iterable itself was exhausted. This upload adapter is
    # not a DataFusion physical scan, so it reports source work only; SQL termination is owned by
    # the native read_text execution path.
    source_progress.finish()
    if tail is not None:
        yield tail
