"""Encoded-image producers and shared visual RecordBatch assembly."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from typing import Any, NamedTuple

import pyarrow as pa

from chowder._cancel import StopToken, raise_if_cancelled
from chowder._native import ImageFileScan
from chowder._native import size_bounds as _size_bounds
from chowder._progress import NullReporter, ProgressSink
from chowder.arrow._manifest import ManifestCapability, source_may_match
from chowder.arrow._producer.shared import (
    BlobSource,
    DemandedSource,
    _arrived,
    _as_blob_source,
    _concurrent_map,
    _expand_source_glob,
    _max_file_bytes,
    _media_metadata_column,
    _needs_content,
    _skip_oversize,
    _source_read_progress,
    _temporal_window_column,
    _threaded_batch_stream,
    _warn_result_change,
    _zero_column_batch,
)
from chowder.arrow._source_kinds import IMAGE_EXTS, SOURCE_PROGRESS_PHASE_IDS
from chowder.arrow.image_schema import (
    IMAGE_SCHEMA,
    validate_image_columns,
)
from chowder.reader_config import ReaderConfig

# Consumed by the native ImageFileScan warning bridge, not Python call sites.
_log = logging.getLogger(__name__)

IMAGE_MAX_BATCH_ROWS = 32
"""Frames per RecordBatch for read_images and read_videos."""

# How often a consumer waiting on an in-flight listing pull rechecks stop and cancellation.
_LISTING_POLL_S = 0.05
_PROBED_COLUMNS = frozenset({"format", "width", "height", "metadata"})
_IMAGE_METADATA_COLUMNS = frozenset({"source", "size_bytes"})
assert _IMAGE_METADATA_COLUMNS.issubset(IMAGE_SCHEMA.names)

IMAGE_MANIFEST = ManifestCapability(integer_fields=frozenset({"size_bytes"}))
IMAGE_PUSHDOWN_COLS = IMAGE_MANIFEST.columns


class _ImageProbe(NamedTuple):
    content_id: str | None
    format: str | None
    width: int | None
    height: int | None
    error: str | None


class _PreparedImage(NamedTuple):
    name: str
    payload: bytes
    probe: _ImageProbe | None


def _build_image_batch(
    names: list[str],
    proj: list[str],
    *,
    schema: pa.Schema = IMAGE_SCHEMA,
    data: list[bytes] | None = None,
    sizes: list[int] | None = None,
    window_number: list[int] | None = None,
    window_count: list[int | None] | None = None,
    start_s: list[float] | None = None,
    end_s: list[float] | None = None,
    duration_s: list[float | None] | None = None,
    frame_timestamp_s: list[float | None] | None = None,
    transcript: list[Any] | None = None,
    errors: list[str | None] | None = None,
    placeholders: list[bool] | None = None,
    _probed: list[_ImageProbe] | None = None,
) -> pa.RecordBatch:
    """Assemble one visual RecordBatch, typed by ``schema``—encoded-image grain for
    ``IMAGE_SCHEMA`` or sampled-window grain for ``VIDEO_SCHEMA``. Only projected columns are
    materialized, so a metadata-only scan never builds the large binary payload.

      - ``data`` — the encoded bytes, required iff a CONTENT column (``image`` or a probed column)
        is projected; ``probe_images`` computes header format/dimensions GIL-free
        over rayon, and the bytes are carried verbatim into ``image``. Omitted for a metadata scan.
      - ``sizes`` — per-row ``size_bytes``, required iff ``size_bytes`` is projected. The caller
        decides its meaning (a still's file size from ``stat``, or an encoded video frame's length),
        so this assembler never has to re-derive it from ``data``.
      - ``transcript`` — per-row list of aural segment dicts (``{start_s, end_s, text}``), required
        iff ``transcript`` is projected (read_videos only). The video producer buckets whisper's
        segments onto frame rows by start time; an empty list means no speech started in this frame
        and ``None`` means the transcript could not be produced.
      - ``errors`` / ``placeholders`` — per-row facts the CALLER already knows (read_videos
        only). A placeholder row (a window with no decodable frame) is not probed at all: its
        probe fields and ``image_content_id`` are ``null`` and ``errors`` supplies its reason.
        On any other row the probe's own failure wins over the caller's (transcript) error.

    A video's derived-image probe hash is exposed as ``image_content_id``. Whole-source hashes are
    not public schema fields because they would force a complete read before the first row."""
    from chowder._native import probe_images

    if not proj:
        return _zero_column_batch(names)

    need_probe = bool((_PROBED_COLUMNS | {"image_content_id"}) & set(proj))
    if (need_probe or "image" in proj) and data is None:
        raise AssertionError("a content column was projected but no bytes were provided")
    if "size_bytes" in proj and sizes is None:
        raise AssertionError("size_bytes was projected but no sizes were provided")
    if "transcript" in proj and transcript is None:
        raise AssertionError("transcript was projected but no segments were provided")
    ids: list[str | None] | None = None
    formats: list[str | None] | None = None
    widths: list[int | None] | None = None
    heights: list[int | None] | None = None
    row_errors: list[str | None] | None = None
    if need_probe:
        assert data is not None
        want_id = "image_content_id" in proj
        if _probed is not None:
            assert len(_probed) == len(names) and placeholders is None
            ids = [p.content_id for p in _probed]
            formats = [p.format for p in _probed]
            widths = [p.width for p in _probed]
            heights = [p.height for p in _probed]
            row_errors = [p.error for p in _probed]
        elif placeholders is None or not any(placeholders):
            ids, formats, widths, heights, row_errors = probe_images(data, want_id)
        else:
            # Probe only the real frames and scatter the results; a placeholder has nothing to
            # probe and no identity.
            keep = [i for i, p in enumerate(placeholders) if not p]
            probed = probe_images([data[i] for i in keep], want_id)
            n = len(data)
            ids, formats, widths, heights, row_errors = (
                [None] * n,
                [None] * n,
                [None] * n,
                [None] * n,
                [None] * n,
            )
            for j, i in enumerate(keep):
                ids[i], formats[i], widths[i], heights[i], row_errors[i] = (
                    probed[0][j],
                    probed[1][j],
                    probed[2][j],
                    probed[3][j],
                    probed[4][j],
                )
        if errors is not None:
            row_errors = [p or e for p, e in zip(row_errors, errors, strict=True)]

    def _col(name: str) -> pa.Array:
        if name == "image_content_id":
            return pa.array(ids, type=pa.string())
        if name == "source":
            return pa.array(names, type=pa.string())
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
        if name == "frame_timestamp_s":
            return pa.array(frame_timestamp_s, type=pa.float64())
        if name == "image":
            return pa.array(data, type=pa.large_binary())
        if name == "format":
            return pa.array(formats, type=pa.string())
        if name == "width":
            return pa.array(widths, type=pa.int32())
        if name == "height":
            return pa.array(heights, type=pa.int32())
        if name == "size_bytes":
            return pa.array(sizes, type=pa.int64())
        if name == "metadata":
            assert row_errors is not None
            return _media_metadata_column(row_errors)
        if name == "transcript":
            return pa.array(transcript, type=schema.field("transcript").type)
        raise AssertionError(f"unhandled frame column {name!r}")

    out_schema = pa.schema([schema.field(c) for c in proj])
    return pa.RecordBatch.from_arrays([_col(c) for c in proj], schema=out_schema)


def count_image_frames(pattern: str) -> int:
    """EXACT row count for ``read_images(pattern)`` WITHOUT reading any file contents — the
    metadata-only **count probe** (one frame per file, minus oversize skips). It is consumed by the
    native ``CountStarProbeRule`` (``src/count_star.rs``), which rewrites a bare ``count(*)`` over
    this source to a one-row literal — firing ONLY on ``count(*)`` so ``LIMIT``/``SELECT *`` never
    pay it (the eager ``TableProvider`` ``Statistics`` approach was tried and REVERTED: it ran the
    probe on every stats-reading rule). Only files that stat within the size cap are counted,
    matching :func:`iter_image_batches`' skip.

    A file that stats-ok but fails to READ is emitted by the scan as an error row (empty
    payload → probe error), so this count and the scan agree BY CONSTRUCTION on every
    projection — unreadable files are visible rows, never a silent count drift. See
    ``src/count_star.rs``."""
    max_bytes = _max_file_bytes()
    n = 0
    for path in _expand_source_glob(pattern, IMAGE_EXTS):
        raise_if_cancelled()
        try:
            if path.stat().st_size <= max_bytes:
                n += 1
        except OSError:
            continue
    return n


def iter_image_batches(
    pattern: str,
    *,
    columns: list[str] | None = None,
    limit: int | None = None,
    filters: list[tuple[str, str, Any]] | None = None,
    progress: ProgressSink | None = None,
    max_batch_rows: int = IMAGE_MAX_BATCH_ROWS,
    _reader_config: ReaderConfig | None = None,
    _scan_progress: Any = None,
) -> Iterator[pa.RecordBatch]:
    """Stream encoded-image (``IMAGE_SCHEMA``) batches for every file matching ``pattern`` — the
    still-image peer of :func:`iter_document_batches`.

    Args:
      pattern: glob (``~`` and ``**`` supported), same expansion as ``read_documents``.
      columns: projection — emit only these columns, canonical schema order (see
        ``validate_image_columns``). ``None`` = all.
      limit: the pushed-down ``LIMIT``. A frame is one row, so it bounds the FILES read: once the
        quota is met, remaining files aren't read or probed. ``None`` = unbounded.
      progress: a ``ProgressReporter`` for the ``Read`` phase, or ``None``.

    Each emitted batch has the projected schema; a bad column name raises ``ValueError``.

    Metadata-only projection (mechanism #2): if every projected column is metadata
    (:data:`_IMAGE_METADATA_COLUMNS`) — e.g. ``SELECT source`` / ``count(distinct source)`` /
    ``SELECT size_bytes`` — the file is NEVER read; ``source`` comes from the path and
    ``size_bytes`` from ``stat`` (== ``len(bytes)``). Only a content query pays the read + probe."""
    proj = validate_image_columns(columns)
    if limit is not None and limit <= 0:
        return
    paths = _expand_source_glob(pattern, IMAGE_EXTS)
    if not paths:
        _warn_result_change("image glob %r matched no files", pattern)
        return
    source_progress = _source_read_progress(
        progress,
        total=len(paths),
        unit="image",
        label="Read images",
        phase_id=SOURCE_PROGRESS_PHASE_IDS["image"],
        scan_progress=_scan_progress,
    )

    def _settle(outcome: str) -> None:
        source_progress.settle(
            outcome,
            metrics={"rows_read": 1} if outcome == "processed" else None,
        )

    low, high = _size_bounds(filters)
    projected = set(proj)
    content = _needs_content(proj, _IMAGE_METADATA_COLUMNS)
    needs_probe = bool(projected & _PROBED_COLUMNS)
    # Pass the canonical schema and policy to Rust so it does not duplicate either.
    # With progress off, None avoids a Rust→Python callback for every inspected file.
    settle = None if isinstance(source_progress.reporter, NullReporter) else _settle
    scan = ImageFileScan(
        [str(p) for p in paths],
        pa.schema([IMAGE_SCHEMA.field(name) for name in proj]),
        content,
        needs_probe,
        limit,
        max_batch_rows,
        _max_file_bytes(),
        low,
        high,
        settle,
        (_reader_config or ReaderConfig()).source_concurrency,
    )
    with closing(scan):
        yield from scan


# Remote images and video share the bounded blob worker in shared.py.


def iter_image_batches_from_blobs(
    blobs: Iterable[tuple[str, bytes] | BlobSource | DemandedSource],
    *,
    columns: list[str] | None = None,
    limit: int | None = None,
    filters: list[tuple[str, str, Any]] | None = None,
    progress: ProgressSink | None = None,
    max_batch_rows: int = IMAGE_MAX_BATCH_ROWS,
    _reader_config: ReaderConfig | None = None,
    _scan_progress: Any = None,
) -> Iterator[pa.RecordBatch]:
    """Frame-grain (``IMAGE_SCHEMA``) batches over a lazy blob stream — the remote peer of
    :func:`iter_image_batches` (object storage / HuggingFace Hub, via the shared ``_remote_blobs`` /
    ``_hf_blobs`` feeds). The reader request bounds concurrent whole-image reads and probes;
    the default ReaderConfig applies without an explicit request. Ready images are consumed first,
    without waiting for an earlier slow file. Partial output batches flush before waiting
    for outstanding processing. Cross-file row order is unspecified; use SQL ``ORDER BY``
    when needed. ``source_concurrency=1`` retains serial source processing and listing order;
    ``limit`` (the pushed-down ``LIMIT``) bounds the files fetched, over-fetching by ≤ ``window``.

    No parse cache: unlike a document, the output IS the bytes, so there is no expensive re-parse to
    skip. Runs on the shared worker-thread skeleton (:func:`_threaded_batch_stream`).

    Mechanism #2 (remote peer of the local path): a metadata-only projection (``source`` / the frame
    constants / ``size_bytes``) uses listing metadata where available. ``size_bytes`` uses
    ``BlobSource.size``;
    if the size is unknown, ``blob.read()`` supplies it and may perform deferred I/O.
    Content queries (``image``/``format``/dimensions) fetch the bytes. See
    src/count_star.rs."""
    proj = validate_image_columns(columns)
    if limit is not None and limit <= 0:
        return
    max_bytes = _max_file_bytes()
    window = (_reader_config or ReaderConfig()).source_concurrency
    source_progress = _source_read_progress(
        progress,
        total=None,
        unit="image",
        label="Read images",
        phase_id=SOURCE_PROGRESS_PHASE_IDS["image"],
        scan_progress=_scan_progress,
    )
    content = _needs_content(proj, _IMAGE_METADATA_COLUMNS)
    need_probe = bool(_PROBED_COLUMNS.intersection(proj))
    need_size = "size_bytes" in proj

    def _manifest_accepts_size(size: int | None) -> bool:
        # ``None`` means the listing did not establish a size, not SQL NULL. Omit the fact and fail
        # open; once eager bytes arrive below, their authoritative length is checked before probe.
        facts = {} if size is None else {"size_bytes": size}
        return source_may_match(IMAGE_MANIFEST, facts, filters)

    def _produce(emit: Callable[[pa.RecordBatch], None], stop: StopToken) -> None:
        names: list[str] = []
        data: list[bytes] = []
        sizes: list[int] = []
        probes: list[_ImageProbe] = []
        emitted = 0
        source_exhausted = False

        def _flush() -> pa.RecordBatch:
            nonlocal emitted
            batch = _build_image_batch(
                names,
                proj,
                data=data if content else None,
                sizes=sizes,
                _probed=probes if probes else None,
            )
            emitted += batch.num_rows
            names.clear()
            data.clear()
            sizes.clear()
            probes.clear()
            return batch

        def _flush_ready() -> None:
            if names and not stop.is_set():
                emit(_flush())

        def _quota_met() -> bool:
            return stop.is_set() or (limit is not None and emitted + len(names) >= limit)

        def _flush_if_full() -> bool:
            # At the row cap, emit a batch; True ⟹ the post-flush quota is now met (stop).
            if len(names) < max_batch_rows:
                return False
            batch = _flush()
            emit(batch)
            return stop.is_set() or (limit is not None and emitted >= limit)

        if content:
            # Pre-filter by the LISTED size so an out-of-range image is never GETted (the size
            # pushdown's remote win); a feed with no listed size streams unfiltered.
            listing_done = False
            # The listing raised: its end is unknowable, so an exactly met LIMIT is not proof the
            # read completed (and a waiting consumer must stop waiting).
            listing_failed = False
            fed = 0
            # Signals each listing pull's outcome (another blob, or the end) to the consumer.
            pulled = threading.Condition()

            def _accepted_blobs() -> Iterator[BlobSource | DemandedSource]:
                # ``fed``/``listing_done`` let the consumer tell "quota met exactly at the feed's
                # end" (the prefetch window's pull-ahead has already drained the listing; nothing
                # is in flight) from "quota met with downloads still in flight" — without pulling,
                # and thus without ever blocking on an unrelated download. Do not perform a GET
                # merely to prove exhaustion when the quota is already satisfied.
                nonlocal listing_done, listing_failed, fed
                try:
                    for raw in blobs:
                        blob = raw if isinstance(raw, DemandedSource) else _as_blob_source(raw)
                        # A demanded source has no listed size; its bytes are checked on arrival.
                        if isinstance(blob, BlobSource) and not _manifest_accepts_size(blob.size):
                            source_progress.settle("filtered")
                            continue
                        with pulled:
                            fed += 1
                            pulled.notify_all()
                        yield blob
                except BaseException:
                    with pulled:
                        listing_failed = True
                        pulled.notify_all()
                    raise
                with pulled:
                    listing_done = True
                    pulled.notify_all()

            def _listing_ended_at(count: int) -> bool:
                # Whether the listing ends right after its first ``count`` accepted blobs. The
                # window refills before yielding each result, so when every fed blob has been
                # received a job is already pulling the next listing entry. Wait for that pull,
                # never for a source's body: an exactly met LIMIT must not report a truncated read
                # merely because that pull had not been scheduled yet.
                with pulled:
                    while not (listing_done or listing_failed or fed > count):
                        if stop.is_set():
                            return False
                        raise_if_cancelled()
                        pulled.wait(timeout=_LISTING_POLL_S)
                    return listing_done and fed == count

            def _read_image(raw: BlobSource | DemandedSource) -> tuple[_PreparedImage | None, str]:
                # One source credit covers its grant or GET and native header probe.
                # Return only after the source's synchronous processing has retired. Do not
                # create a second probe pool or release the credit at download completion.
                blob = _arrived(raw)
                if blob is None:
                    return None, "absent"
                payload = blob.read()
                raise_if_cancelled()
                if _skip_oversize(blob.name, len(payload), max_bytes):
                    return None, "skipped"
                if not _manifest_accepts_size(len(payload)):
                    return None, "filtered"
                probe = None
                if need_probe:
                    from chowder._native import probe_images

                    ids, formats, widths, heights, errors = probe_images([payload], False)
                    probe = _ImageProbe(ids[0], formats[0], widths[0], heights[0], errors[0])
                return _PreparedImage(blob.name, payload, probe), "processed"

            # Explicit close cancels queued source work on LIMIT/error/consumer close. A running
            # foreign read still owns its resources until it returns; no replacement is admitted.
            received = 0
            with closing(
                _concurrent_map(
                    _accepted_blobs(),
                    _read_image,
                    window=window,
                    stop=stop,
                    ordered=False,
                    thread_name_prefix="chowder-image-read",
                    on_idle=_flush_ready,
                    input_on_worker=True,
                )
            ) as fetched:
                for row, outcome in fetched:
                    received += 1
                    if _quota_met():
                        break
                    if row is None:
                        # "absent": a demanded slot found the sender's stream ended, or its
                        # source was skipped on arrival (the serving side reports no progress).
                        if outcome != "absent":
                            source_progress.settle(outcome)
                        continue
                    names.append(row.name)
                    data.append(row.payload)
                    sizes.append(len(row.payload))
                    if row.probe is not None:
                        probes.append(row.probe)
                    source_progress.settle(metrics={"rows_read": 1})
                    if _flush_if_full() or _quota_met():
                        # The quota can land exactly at the feed's natural end: the listing is
                        # drained and every fed blob received, so nothing is in flight and
                        # exhaustion is knowable WITHOUT pulling. Anywhere short of that, break
                        # truncated — never wait on an unrelated download.
                        source_exhausted = (
                            received == fed and _listing_ended_at(received) and not stop.is_set()
                        )
                        break
                else:
                    if not stop.is_set():
                        source_exhausted = True
        else:
            # Metadata-only: use listing fields and BlobSource.size where available.
            # If size_bytes is requested without a known size, read() supplies the length;
            # custom deferred feeds may perform I/O, while eager/wire feeds hold the bytes.
            # Lister admission applies the size policy for ordinary listed sources.
            for raw in blobs:
                if _quota_met():
                    break
                arrived = _arrived(raw)
                if arrived is None:
                    continue
                blob = arrived
                if not _manifest_accepts_size(blob.size):
                    source_progress.settle("filtered")
                    continue
                size = blob.size
                if need_size and size is None:
                    size = len(blob.read())
                if size is not None and not _manifest_accepts_size(size):
                    source_progress.settle("filtered")
                    continue
                if size is not None and _skip_oversize(blob.name, size, max_bytes):
                    source_progress.settle("skipped")
                    continue
                names.append(blob.name)
                if need_size:
                    sizes.append(size if size is not None else 0)
                source_progress.settle(metrics={"rows_read": 1})
                if _flush_if_full():
                    return
            else:
                if not stop.is_set():
                    source_exhausted = True
        tail = _flush() if names and not stop.is_set() else None
        if source_exhausted and not stop.is_set():
            source_progress.finish()
        if tail is not None:
            emit(tail)

    yield from _threaded_batch_stream(_produce)
