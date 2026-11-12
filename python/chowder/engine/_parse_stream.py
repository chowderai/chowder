"""Demand-driven blob transport for the existing shared source readers.

This is transport flow control, not a source scheduler. A reader asks for input
only after its existing source admission succeeds, and each admitted slot asks on
its own, so a window of sources is in flight at once. Native Flight reads retain one
owner thread; control messages and result batches retain the RPC writer owner.
"""

from __future__ import annotations

import contextlib
import queue
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import pyarrow as pa

from chowder._cancel import (
    CANCEL_POLL_S,
    StopToken,
    capture_cancel_check,
    put_cancelable,
    raise_if_cancelled,
)
from chowder.arrow._producer.shared import (
    BlobSource,
    DemandedSource,
    SourceDone,
    _max_file_bytes,
    _skip_oversize,
    _threaded_batch_stream,
)
from chowder.reader_config import ReaderConfig, normalize_reader_config

FEATURE = "parse_source_window"
CHUNKS_FEATURE = "parse_source_chunks"
INPUT_SCHEMA = pa.schema(
    [("name", pa.string()), ("data", pa.large_binary()), ("size_bytes", pa.uint64())]
)
CHUNKED_INPUT_SCHEMA = INPUT_SCHEMA.append(pa.field("offset", pa.uint64(), nullable=False))


def _read_source(reader: Any, max_bytes: int) -> tuple[str, bytes | None, int]:
    """Consume one bounded source; native transport owns chunk validation/assembly."""
    batch = reader.read_source(max_bytes)
    if (
        batch is None
        or batch.num_rows != 1
        or not batch.schema.equals(INPUT_SCHEMA, check_metadata=False)
    ):
        raise ValueError("invalid parse upload schema or source row count")
    name, data, size = (batch.column(i)[0].as_py() for i in range(3))
    if name is None or size is None:
        raise ValueError("invalid parse source identity or size")
    if data is None:
        if size <= max_bytes:
            raise ValueError("parse source payload missing below byte limit")
    elif len(data) != size or size > max_bytes:
        raise ValueError("invalid or oversized parse source payload")
    return name, data, size


def _await_upload_end(reader: Any, max_bytes: int) -> None:
    """Read the sender's remaining upload to its end, discarding it, before the exchange completes.

    A parse that stops early (a LIMIT) can leave a granted source in flight: the sender uploads it
    in response to its grant, then half-closes on ``parse_upload_stop``. Completing the exchange
    while that client data is still arriving races the call's completion against the sender's
    write; the call is reset, and the sender's client discards the response it had not read yet
    (the rows). Waiting for the half-close is bounded: the sender may send only granted sources.
    A transport failure means the sender is gone, so there is nothing left to wait for.
    """
    import pyarrow.flight as flight

    try:
        while True:
            reader.read_source(max_bytes)
    except StopIteration:
        return
    except (ValueError, MemoryError, flight.FlightError):
        return


@dataclass(frozen=True, slots=True)
class SourceRequest:
    index: int
    cancelled: Callable[[], bool]


def serve_parse_stream(server: Any, request: dict[str, Any], reader: Any, writer: Any) -> None:
    """Serve one negotiated exchange without reading ahead of source admission."""
    import json

    if type(request.get("source_window_v")) is not int or request["source_window_v"] != 1:
        raise ValueError("unsupported parse source-window version")
    if type(request.get("source_chunks_v")) is not int or request["source_chunks_v"] != 1:
        raise ValueError("unsupported parse source-chunks version")
    # Sources are an open-ended stream: the sender decides what to send while the exchange runs
    # (a query's cache misses, forwarded as found) and ends its upload after its last source.
    wanted = normalize_reader_config({"source_concurrency": request.get("source_concurrency")})
    configured = server._reader_config
    policy = ReaderConfig(
        source_concurrency=min(wanted.source_concurrency, configured.source_concurrency)
    )
    kind = request.get("kind", "document")
    if "document_result_version" in request:
        from chowder._cache._results import SCHEMA_VERSION

        if kind != "document" or request["document_result_version"] != SCHEMA_VERSION:
            raise ValueError("document result contract changed; retry with matching client/server")
    columns = request.get("columns")
    limit = request.get("limit")
    schema = server._parse_schema(kind, columns)
    control_batch = pa.RecordBatch.from_pylist([], schema=schema)
    raw_filters = request.get("filters")
    filters = [tuple(value) for value in raw_filters] if raw_filters else None
    max_bytes = _max_file_bytes()

    # One grant per admitted slot: a slot's worker grants its source and waits for it, so the
    # parse's source window bounds grants in flight plus sources in process. This queue hands
    # each arrival to a waiting slot; it is not a prefetch pool.
    incoming: queue.Queue[tuple[str, bytes | None, int]] = queue.Queue(maxsize=1)
    read_requested = threading.Semaphore(0)
    stopped = threading.Event()
    upload_done = threading.Event()
    upload_errors: list[BaseException] = []
    cancelled = capture_cancel_check()
    # The sender's stream ended (rather than the parse stopping early at a LIMIT).
    sources_ended = False
    # The sender half-closed its upload (seen by the upload reader), as opposed to the reader
    # leaving because the parse stopped.
    sender_ended = False
    granting = threading.Lock()  # grants go out in index order
    next_index = 0

    def receive_upload() -> None:
        nonlocal sender_ended
        try:
            while True:
                while not read_requested.acquire(timeout=CANCEL_POLL_S):
                    if stopped.is_set() or cancelled():
                        return
                if stopped.is_set() or cancelled():
                    return
                try:
                    name, payload, size = _read_source(reader, max_bytes)
                except StopIteration:
                    sender_ended = True
                    return  # the upload ended: the sender's last source was the previous one
                if not put_cancelable(incoming, (name, payload, size), stopped):
                    return
                # The handoff now owns the payload; do not pin the previous
                # source (and its encoded Arrow batch) while awaiting another grant.
                del payload
        except BaseException as error:
            if not stopped.is_set() and not cancelled():
                upload_errors.append(error)
        finally:
            upload_done.set()

    def produce(emit: Callable[[SourceRequest | pa.RecordBatch], None], stop: StopToken) -> None:
        def receive() -> BlobSource | None:
            """Grant one source and wait for it, on the admitted slot's own worker."""
            nonlocal sources_ended, next_index
            with granting:
                if sources_ended or stop.is_set():
                    return None
                emit(SourceRequest(next_index, capture_cancel_check()))
                next_index += 1
            while True:
                raise_if_cancelled()
                if stop.is_set():
                    return None
                try:
                    source = incoming.get(timeout=CANCEL_POLL_S)
                    break
                except queue.Empty:
                    if not upload_done.is_set():
                        continue
                # An arrival is queued before the upload ends: take any still waiting.
                try:
                    source = incoming.get_nowait()
                    break
                except queue.Empty:
                    if upload_errors:
                        raise upload_errors[0] from None
                    sources_ended = True  # the sender's stream ended before this grant
                    return None
            name, payload, size = source
            del source
            if _skip_oversize(name, size, max_bytes):
                return None
            assert payload is not None  # validated by the sole input owner
            return BlobSource.eager(name, payload)

        def sources() -> Iterator[DemandedSource]:
            while not sources_ended:
                raise_if_cancelled()
                if stop.is_set():
                    return
                yield DemandedSource(receive)

        with contextlib.closing(
            server._parse_pages(
                kind,
                sources(),
                columns=columns,
                limit=limit,
                filters=filters,
                reader_config=policy,
            )
        ) as pages:
            for page in pages:  # page batches, and SourceDone after a document's last page
                raise_if_cancelled()
                if stop.is_set():
                    return
                emit(page)
        # Wait for upload completion only when every source arrived. A parse that stopped
        # early (a LIMIT) leaves the upload to the parse_upload_stop sent below.
        if sources_ended:
            while not upload_done.wait(CANCEL_POLL_S):
                raise_if_cancelled()
                if stop.is_set():
                    return
            if upload_errors:
                raise upload_errors[0]

    worker = threading.Thread(target=receive_upload, name="chowder-flight-blob-reader", daemon=True)
    events: Any = None
    started = False
    try:
        writer.begin(schema)
        worker.start()
        started = True
        events = _threaded_batch_stream(produce)
        for event in events:
            raise_if_cancelled()
            if isinstance(event, SourceDone):
                writer.write_with_metadata(
                    control_batch,
                    json.dumps(
                        {"type": "parse_source_done", "v": 1, "source": event.source}
                    ).encode(),
                )
            elif isinstance(event, SourceRequest):
                if event.cancelled():
                    continue
                writer.write_with_metadata(
                    control_batch,
                    json.dumps(
                        {
                            "type": "parse_source",
                            "v": 1,
                            "index": event.index,
                            "max_file_bytes": max_bytes,
                        }
                    ).encode(),
                )
                read_requested.release()
            else:
                writer.write_batch(event)
    finally:
        stopped.set()
        # Whether this cleanup asked the sender to half-close: only then is its upload sure to
        # end, so only then may completion wait for it (an upload error sends no stop). Decided
        # by the sender's state, never by whether our upload reader has already left: after
        # ``stopped`` it may exit while the sender is still uploading a granted source.
        stop_sent = False
        try:
            if started and not sender_ended and not upload_errors and not cancelled():
                # A granted input may still be parked in client I/O. Ask its
                # owning upload stream to half-close before joining our borrowed
                # native reader; returning without that join would be unsafe.
                writer.write_with_metadata(
                    control_batch, json.dumps({"type": "parse_upload_stop", "v": 1}).encode()
                )
                stop_sent = True
        finally:
            try:
                if events is not None:
                    events.close()
            finally:
                if started:
                    from ._flight import _drain_join

                    _drain_join([worker], incoming)
                    if stop_sent and not sender_ended and not upload_errors and not cancelled():
                        _await_upload_end(reader, max_bytes)
