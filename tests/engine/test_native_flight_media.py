"""Native ingress runs the existing media backend, not a parallel pipeline."""

import hashlib
import json
from types import SimpleNamespace

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._flight_contract import MEDIA_CHUNK_CONCURRENCY_MAX
from chowder._native import _NativeFlightServer
from chowder.arrow._producer.media_stream import POLICY
from chowder.arrow._producer.media_wire import INPUT_SCHEMA
from chowder.arrow.audio_schema import AUDIO_SCHEMA
from chowder.engine._media import serve_native_media
from chowder.engine._media_exchange import validate_media_request

from tests._media_lease import SessionLeasing, leased
from tests.arrow.test_media_stream import wav_bytes


@pytest.mark.parametrize("cache", [True, False, None, "false"])
def test_media_rejects_obsolete_server_cache_option(cache):
    with pytest.raises(flight.FlightServerError, match="caching is client-owned"):
        validate_media_request({"cache": cache})


@pytest.mark.parametrize("chunk_concurrency", [0, MEDIA_CHUNK_CONCURRENCY_MAX + 1, True])
def test_media_refuses_a_chunk_window_outside_the_contract(chunk_concurrency):
    request = {
        "result_credits": 1,
        "chunk_concurrency": chunk_concurrency,
        "policy": POLICY,
        "kind": "audio",
        "size": 4,
        "window_s": 5,
        "columns": ["transcript"],
        "name": "fixture",
    }
    # An out-of-range window names the contract's bounds, so a client newer than the server
    # learns why instead of seeing the catch-all refusal.
    match = "chunk_concurrency must be 1 to" if type(chunk_concurrency) is int else "invalid"
    with pytest.raises(flight.FlightServerError, match=match):
        validate_media_request(request)
    request["chunk_concurrency"] = MEDIA_CHUNK_CONCURRENCY_MAX
    assert validate_media_request(request)[0] == "audio"


@pytest.mark.parametrize("kind", ["audio", "video"])
@pytest.mark.parametrize("stale", [False, True])
def test_oss_media_checks_advertised_revision_not_operation_plan(monkeypatch, kind, stale):
    import contextlib

    from chowder.engine import _media

    operations, receipts, rows, calls = [], [], [], []

    def resolve(operation):
        operations.append(operation)
        return SimpleNamespace(fingerprint=f"plan-{operation}")

    runtime = SimpleNamespace(resolve=resolve, output_identity=lambda _: "output")
    server = SimpleNamespace(
        _transcription_proxy=None,
        _whisper_runtime=runtime,
        _media_observer=lambda _request: None,
        _transcription_runtime=lambda: None,
        _transcription_capability=lambda: {"revision": "plan-read_audio"},
    )
    request = {
        "result_credits": 1,
        "chunk_concurrency": 1,
        "policy": POLICY,
        "kind": kind,
        "size": 4,
        "window_s": 5,
        "columns": ["transcript"],
        "name": "fixture",
        "transcription_receipts": True,
        "revision": "stale" if stale else "plan-read_audio",
    }
    batch = pa.record_batch(
        [pa.array([[]], type=AUDIO_SCHEMA.field("transcript").type)], names=["transcript"]
    )

    def batches(*args, **kwargs):
        calls.append(True)
        yield batch

    monkeypatch.setattr(_media.media_stream, "source_batches", batches)
    monkeypatch.setattr(_media.media_stream, "local_transcriber", lambda *args: object())
    exchange = SimpleNamespace(
        read_at=lambda *_: pytest.fail("stub must not read source"),
        native_media=contextlib.nullcontext,
        write_batch=rows.append,
        write_metadata=lambda data: receipts.append(json.loads(data)),
        finish=lambda: None,
    )
    if stale:
        with pytest.raises(flight.FlightServerError, match="CHOWDER_STALE_WHISPER_REVISION"):
            _media._process_media(server, request, exchange, exchange)
        assert not calls and not rows and not receipts
    else:
        _media._process_media(server, request, exchange, exchange)
        assert len(rows) == 1
        assert receipts[0]["revision"] == "plan-read_audio"
    assert operations == ["read_audio" if kind == "audio" else "read_videos"]


def _gil_probe_peer(pipe):
    """Independent compatibility peer: no shared interpreter/GIL with client."""
    import threading
    import time

    schema = pa.schema([("value", pa.int64())])
    done = threading.Event()

    class Peer(flight.FlightServerBase):
        def do_action(self, context, action):
            from tests._media_lease import FACTS

            yield flight.Result(json.dumps({"media_revision": FACTS["media_revision"]}).encode())

        def do_exchange(self, context, descriptor, reader, writer):
            from tests._media_lease import grant, is_lease

            if is_lease(descriptor.command):
                writer.write_metadata(grant())
                while not context.is_cancelled():
                    time.sleep(0.02)
                return
            assert pipe.recv() == "start"
            time.sleep(0.1)  # Parent enters the GIL-held native call first.
            started = time.monotonic()
            writer.begin(schema)
            # One directive starts the push; the client streams without replies.
            writer.write_metadata(
                json.dumps({"type": "stream", "offset": 0, "until": 8 * 4096}).encode()
            )
            batch = reader.read_chunk().data
            assert batch.column(0).to_pylist() == [0]
            assert batch.column(1).to_pylist() == [b"x" * (8 * 4096)]
            pipe.send((started, time.monotonic()))
            writer.write_batch(pa.record_batch([[42]], schema=schema))
            assert reader.read_chunk().data.column(0).to_pylist() == [-1]
            done.set()

    with Peer("grpc://127.0.0.1:0") as server:
        pipe.send(server.port)
        assert done.wait(10)
        assert pipe.recv() == "stop"


def test_native_client_push_transfer_progresses_while_python_holds_gil(tmp_path):
    import ctypes
    import multiprocessing as mp
    import time

    from chowder._native import _ByteSource

    # PyDLL deliberately retains the GIL, unlike CDLL or time.sleep. The peer
    # records completed byte transfers inside that interval, not after release.
    sleep = ctypes.PyDLL(None).usleep
    sleep.argtypes = [ctypes.c_uint]
    sleep.restype = ctypes.c_int
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_gil_probe_peer, args=(child,))
    process.start()
    child.close()
    try:
        assert parent.poll(10), "compatibility peer did not start"
        port = parent.recv()
        path = tmp_path / "native-source.bin"
        path.write_bytes(b"x" * (8 * 4096))
        with path.open("rb") as file:
            source = _ByteSource.from_fd(file.fileno())
        schema = pa.schema([("value", pa.int64())])
        command = json.dumps({"fn": "media", "size": 8 * 4096, "result_credits": 1})
        with chowder.Engine(location=f"grpc://127.0.0.1:{port}") as engine:
            exchange = leased(engine._session.media_flight_transport()).exchange(
                source, command, schema
            )
            try:
                parent.send("start")
                held_start = time.monotonic()
                assert sleep(900_000) == 0
                held_end = time.monotonic()
                assert parent.poll(5), "native upload stalled behind Python GIL"
                transfer_start, transfer_end = parent.recv()
                assert held_start < transfer_start < transfer_end < held_end
                batch, metadata = exchange.read_chunk()
                assert metadata is None
                assert batch.column(0).to_pylist() == [42]
                exchange.acknowledge()
                with pytest.raises(StopIteration):
                    exchange.read_chunk()
            finally:
                exchange.close()
        parent.send("stop")
        process.join(5)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
        process.join(5)
        parent.close()


def _gil_probe_client(pipe, port):
    import time

    with flight.FlightClient(f"grpc://127.0.0.1:{port}") as client:
        writer, reader = client.do_exchange(
            flight.FlightDescriptor.for_command(b"gil-source"),
            options=flight.FlightCallOptions(timeout=10),
        )
        try:
            writer.begin(INPUT_SCHEMA)
            first = json.loads(bytes(reader.read_chunk().app_metadata))
            assert first == {"type": "stream", "offset": 0, "until": 1024 * 1024}
            pipe.send("stream-pending")
            assert pipe.recv() == "start"
            time.sleep(0.1)
            started = time.monotonic()
            frames = 0
            for offset in range(0, 1024 * 1024, 262144):
                writer.write_batch(
                    pa.record_batch([[offset], [b"x" * 262144]], schema=INPUT_SCHEMA)
                )
                frames += 1
            pipe.send((started, time.monotonic(), frames))
            chunk = reader.read_chunk()
            while chunk.data is None:  # Grants carry no rows.
                chunk = reader.read_chunk()
            assert chunk.data.column(0).to_pylist() == [42]
            writer.write_batch(pa.record_batch([[-1], [b""]], schema=INPUT_SCHEMA))
            assert list(reader) == []
        finally:
            writer.close()


def test_native_server_source_refills_progress_while_python_holds_gil():
    import ctypes
    import multiprocessing as mp
    import time

    schema = pa.schema([("value", pa.int64())])

    class Handler:
        def authorize(self, headers):
            pass

        def prepare_exchange(self, command, headers):
            return "media", (1024 * 1024, 1, schema), self.execute

        def execute(self, exchange):
            # One native read spans several pushed frames.
            assert exchange.source().read_at(0, 1024 * 1024) == b"x" * (1024 * 1024)
            exchange.write_batch(pa.record_batch([[42]], schema=schema))
            exchange.finish()

    sleep = ctypes.PyDLL(None).usleep
    sleep.argtypes = [ctypes.c_uint]
    sleep.restype = ctypes.c_int
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    server = _NativeFlightServer("127.0.0.1:0", SessionLeasing(Handler()))
    process = context.Process(target=_gil_probe_client, args=(child, server.port))
    process.start()
    child.close()
    try:
        assert parent.poll(10)
        assert parent.recv() == "stream-pending"
        parent.send("start")
        held_start = time.monotonic()
        assert sleep(900_000) == 0
        held_end = time.monotonic()
        assert parent.poll(5), "native server refills stalled behind Python GIL"
        transfer_start, transfer_end, ranges = parent.recv()
        assert ranges >= 4
        assert held_start < transfer_start < transfer_end < held_end
        process.join(5)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
        process.join(5)
        parent.close()
        server.shutdown()


def test_engine_media_query_uses_native_upload_not_python_range_client(tmp_path, monkeypatch):
    from chowder.arrow._producer import media_wire
    from chowder.engine._flight import ChowderFlightServer

    path = tmp_path / "query.wav"
    path.write_bytes(wav_bytes(90))
    monkeypatch.setattr(
        media_wire.flight,
        "FlightClient",
        lambda *a, **kw: pytest.fail("media regressed to Python Flight"),
    )
    server = ChowderFlightServer("grpc://127.0.0.1:0")
    try:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
        ) as engine:
            query = f"SELECT window_number, start_s, end_s FROM read_audio('{path}', 5)"
            reader = iter(engine.sql(query))
            try:
                assert next(reader).num_rows > 0
            finally:
                reader.close()
            assert engine.sql(query).to_arrow_table().num_rows == 18
            assert server.exchange_counts["media"] == 2
    finally:
        server.shutdown()


@pytest.mark.parametrize("concurrent", [False, True])
@pytest.mark.parametrize("unaligned", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_native_push_streams_source_once_for_interleaved_decoders(concurrent, unaligned, overlap):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack, closing
    from threading import Barrier

    from chowder._native import _ByteSource
    from chowder.engine._media_exchange import native_media_backend

    mib = 1024 * 1024
    block = 256 * 1024
    size = 64 * mib
    distance = 4096 if overlap else 32 * mib
    starts = (17, distance + 123) if unaligned else (0, distance)
    reads = []

    def contents(offset, length):
        # Offset-dependent bytes without retaining a whole source in memory.
        pattern = bytes(range(251))
        start = offset % len(pattern)
        return (pattern * ((length + start) // len(pattern) + 1))[start : start + length]

    def read_at(offset, length):
        reads.append((offset, length))
        return contents(offset, length)

    source = _ByteSource._from_range_transport(size, read_at)
    schema = pa.schema([("value", pa.int64())])

    class Handler:
        def authorize(self, headers):
            pass

        def prepare_exchange(self, command, headers):
            return "media", (size, 1, schema), self.execute

        def execute(self, exchange):
            with (
                native_media_backend(exchange) as backend,
                backend.native_media() as media,
                ExitStack() as stack,
            ):
                cursors = [
                    stack.enter_context(closing(media.source.open_reader(media.readahead)))
                    for _ in range(2)
                ]

                def read(cursor, start, step):
                    offset = start + step * block
                    cursor.seek(offset)
                    assert cursor.read(block) == contents(offset, block)

                if concurrent:
                    ready = Barrier(2)

                    def consume(cursor, start):
                        ready.wait(timeout=5)
                        for step in range(32):
                            read(cursor, start, step)

                    with ThreadPoolExecutor(max_workers=2) as workers:
                        futures = [
                            workers.submit(consume, cursor, start)
                            for cursor, start in zip(cursors, starts, strict=True)
                        ]
                        for future in futures:
                            future.result(timeout=15)
                else:
                    for step in range(32):
                        for cursor, start in zip(cursors, starts, strict=True):
                            read(cursor, start, step)
            exchange.write_batch(pa.record_batch([[42]], schema=schema))
            exchange.finish()

    server = _NativeFlightServer("127.0.0.1:0", SessionLeasing(Handler()))
    try:
        with (
            chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine,
            closing(
                leased(engine._session.media_flight_transport()).exchange(
                    source,
                    json.dumps({"fn": "media", "size": size, "result_credits": 1}),
                    schema,
                    readahead=5 * mib,
                )
            ) as exchange,
        ):
            batch, _ = exchange.read_chunk()
            assert batch.column(0).to_pylist() == [42]
            exchange.acknowledge()
            with pytest.raises(StopIteration):
                exchange.read_chunk()
        # Push streams the source once, in order, from the start: however the two
        # decoder cursors interleave, no byte is fetched twice and no read seeks.
        position = 0
        for offset, length in reads:
            assert offset == position
            position += length
        assert max(start + 32 * block for start in starts) <= position <= size
    finally:
        server.shutdown()
        source.close()


def test_native_upload_reuses_bounded_source_readahead():
    from chowder._native import _ByteSource, _SourceDigest

    block = 256 * 1024
    payload = bytes(range(256)) * (4 * block // 256)
    reads = []

    def read_at(offset, length):
        reads.append((offset, length))
        return payload[offset : offset + length]

    source = _ByteSource._from_range_transport(len(payload), read_at)
    digest = _SourceDigest(len(payload))
    schema = pa.schema([("value", pa.int64())])

    class Handler:
        def authorize(self, headers):
            pass

        def prepare_exchange(self, command, headers):
            return "media", (len(payload), 1, schema), self.execute

        def execute(self, exchange):
            for offset in (0, block, 17, 2 * block):
                assert exchange.source().read_at(offset, block) == payload[offset : offset + block]
            exchange.write_batch(pa.record_batch([[42]], schema=schema))
            exchange.finish()

    server = _NativeFlightServer("127.0.0.1:0", SessionLeasing(Handler()))
    try:
        with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine:
            exchange = leased(engine._session.media_flight_transport()).exchange(
                source,
                json.dumps({"fn": "media", "size": len(payload), "result_credits": 1}),
                schema,
                readahead=len(payload),
                digest=digest,
            )
            try:
                batch, _ = exchange.read_chunk()
                assert batch.column(0).to_pylist() == [42]
                exchange.acknowledge()
                with pytest.raises(StopIteration):
                    exchange.read_chunk()
            finally:
                exchange.close()
        assert reads == [(0, len(payload))]
    finally:
        server.shutdown()
        source.close()


@pytest.mark.parametrize("limit", [None, 5])
def test_session_native_media_roundtrip_reuses_source_digest(tmp_path, limit):
    from chowder._native import _ByteSource, _SourceDigest

    raw = wav_bytes(90)
    path = tmp_path / "native.wav"
    path.write_bytes(raw)
    with path.open("rb") as file:
        source = _ByteSource.from_fd(file.fileno())
    digest = _SourceDigest(len(raw))
    columns = ["window_number", "start_s", "end_s"]
    schema = pa.schema([AUDIO_SCHEMA.field(column) for column in columns])
    request = {
        "fn": "media",
        "result_credits": 1,
        "chunk_concurrency": 1,
        "policy": POLICY,
        "kind": "audio",
        "size": len(raw),
        "window_s": 5,
        "columns": columns,
        "name": "native.wav",
        "source_results": 1,
        "transcript_stream": 1,
        "limit": limit,
    }
    semantic = SimpleNamespace(
        _transcription_proxy=None,
        _whisper_runtime=None,
        _media_observer=lambda _request: None,
        _transcription_runtime=lambda: None,
    )

    class Handler:
        def authorize(self, headers):
            assert headers.get("chowder-account-key") == ["qualification"]
            # A plain account key carries no front-door credential.
            assert "authorization" not in headers

        def prepare_exchange(self, command, headers):
            decoded = json.loads(command)
            validate_media_request(decoded)
            return (
                "media",
                (decoded["size"], decoded["result_credits"], schema),
                lambda exchange: serve_native_media(semantic, decoded, exchange),
            )

    server = _NativeFlightServer("127.0.0.1:0", SessionLeasing(Handler()))
    try:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", token="qualification"
        ) as engine:
            transport = engine._session.media_flight_transport()
            # One owner supports early abandonment followed by a fresh complete
            # exchange. No Python read_at callback supplies either upload.
            for abandon in (True, False):
                exchange = leased(transport).exchange(
                    source, json.dumps(request), schema, digest=digest
                )
                rows, events = [], []
                try:
                    while True:
                        try:
                            batch, metadata = exchange.read_chunk()
                        except StopIteration:
                            break
                        if metadata is not None:
                            events.append(json.loads(metadata))
                        if batch is not None:
                            rows.extend(batch.to_pylist())
                            if abandon:
                                break
                            exchange.acknowledge()
                finally:
                    exchange.close()
                assert exchange.source_touched
                if not abandon:
                    assert rows == [
                        {"window_number": i + 1, "start_s": i * 5.0, "end_s": (i + 1) * 5.0}
                        for i in range(18 if limit is None else limit)
                    ]
                    completions = [event for event in events if event["type"] == "media_complete"]
                    assert len(completions) == (1 if limit is None else 0)
                    # This metadata-only projection need not decode the whole
                    # audio. Uploaded ranges must advance the SAME digest, but
                    # finishing unobserved bytes remains the cache owner's job.
                    assert 0 < digest.covered <= len(raw)
                    while digest.covered < len(raw):
                        offset = digest.covered
                        digest.observe(
                            offset, source.read_at(offset, min(262144, len(raw) - offset))
                        )
                    assert digest.observed() == hashlib.sha256(raw).hexdigest()
                    assert digest.verified() is None
    finally:
        server.shutdown()


@pytest.mark.parametrize("limit", [None, 5, 0])
def test_native_media_backend_preserves_window_rows_and_completion(limit):
    raw = wav_bytes(90)
    columns = ["window_number", "start_s", "end_s"]
    request = {
        "result_credits": 1,
        "chunk_concurrency": 1,
        "policy": POLICY,
        "kind": "audio",
        "size": len(raw),
        "window_s": 5,
        "limit": limit,
        "columns": columns,
        "name": "qualification.wav",
        "source_results": 1,
    }
    schema = pa.schema([AUDIO_SCHEMA.field(column) for column in columns])
    semantic = SimpleNamespace(
        _transcription_proxy=None,
        _whisper_runtime=None,
        _media_observer=lambda _request: None,
        _transcription_runtime=lambda: None,
    )

    class Handler:
        def authorize(self, headers):
            assert headers.get("chowder-account-key") == ["qualification"]

        def prepare_exchange(self, command, headers):
            decoded = json.loads(command)
            validate_media_request(decoded)
            return (
                "media",
                (decoded["size"], decoded["result_credits"], schema),
                lambda exchange: serve_native_media(semantic, decoded, exchange),
            )

    server = _NativeFlightServer("127.0.0.1:0", SessionLeasing(Handler()))
    rows = []
    events = []
    sent = 0
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            writer, reader = client.do_exchange(
                flight.FlightDescriptor.for_command(json.dumps(request).encode()),
                options=flight.FlightCallOptions(
                    timeout=10, headers=[(b"chowder-account-key", b"qualification")]
                ),
            )
            try:
                writer.begin(INPUT_SCHEMA)
                for chunk in reader:
                    if chunk.app_metadata is not None:
                        event = json.loads(bytes(chunk.app_metadata))
                        if event["type"] in {"stream", "grant"}:
                            # Minimal compatible push client: whole grant at once.
                            sent = event.get("offset", sent)
                            while sent < event["until"]:
                                size = min(262144, event["until"] - sent)
                                writer.write_batch(
                                    pa.record_batch(
                                        [[sent], [raw[sent : sent + size]]], schema=INPUT_SCHEMA
                                    )
                                )
                                sent += size
                        else:
                            events.append(event)
                    if chunk.data is not None:
                        rows.extend(chunk.data.to_pylist())
                        writer.write_batch(pa.record_batch([[-1], [b""]], schema=INPUT_SCHEMA))
                writer.done_writing()
            finally:
                writer.close()
    finally:
        server.shutdown()
    count = 18 if limit is None else limit
    assert rows == [
        {"window_number": i + 1, "start_s": i * 5.0, "end_s": (i + 1) * 5.0} for i in range(count)
    ]
    if limit is None:
        assert [event["type"] for event in events] == ["media_complete"]


def test_native_backend_failure_after_drain_preserves_failed_trailer():
    schema = pa.schema([("value", pa.int64())])

    class Handler:
        def authorize(self, headers):
            assert headers.get("chowder-account-key") == ["qualification"]

        def prepare_exchange(self, command, headers):
            return "media", (10, 1, schema), self.execute

        def execute(self, exchange):
            exchange.write_batch(pa.record_batch([[42]], schema=schema))
            exchange.finish()
            raise RuntimeError("backend failed after drain")

    server = _NativeFlightServer("127.0.0.1:0", SessionLeasing(Handler()))
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            writer, reader = client.do_exchange(
                flight.FlightDescriptor.for_command(b"late-failure"),
                options=flight.FlightCallOptions(
                    timeout=5, headers=[(b"chowder-account-key", b"qualification")]
                ),
            )
            try:
                writer.begin(INPUT_SCHEMA)
                chunk = reader.read_chunk()
                while chunk.data is None:  # The opening stream directive carries no rows.
                    chunk = reader.read_chunk()
                assert chunk.data.column(0).to_pylist() == [42]
                writer.write_batch(pa.record_batch([[-1], [b""]], schema=INPUT_SCHEMA))
                with pytest.raises(flight.FlightError, match="backend failed after drain") as error:
                    reader.read_chunk()
                assert not isinstance(error.value, flight.FlightCancelledError)
            finally:
                # A failed trailer is also observed when closing the write half.
                import contextlib

                with contextlib.suppress(flight.FlightError):
                    writer.close()
    finally:
        server.shutdown()


@pytest.mark.parametrize("late_failure", [True, False])
def test_session_native_client_separates_transport_and_source_completion(tmp_path, late_failure):
    from chowder._native import _ByteSource

    path = tmp_path / "source.bin"
    path.write_bytes(b"test")
    with path.open("rb") as file:
        source = _ByteSource.from_fd(file.fileno())
    schema = pa.schema([("value", pa.int64())])
    command = json.dumps({"fn": "media", "size": 4, "result_credits": 1, "source_results": 1})

    class Handler:
        def authorize(self, headers):
            pass

        def prepare_exchange(self, command, headers):
            return "media", (4, 1, schema), self.execute

        def execute(self, exchange):
            exchange.write_batch(pa.record_batch([[42]], schema=schema))
            exchange.finish()
            if late_failure:
                raise RuntimeError("backend failed after drain")
            # Natural EOF is valid transport completion, not a cache receipt.

    server = _NativeFlightServer("127.0.0.1:0", SessionLeasing(Handler()))
    try:
        with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine:
            exchange = leased(engine._session.media_flight_transport()).exchange(
                source, command, schema
            )
            try:

                def consume():
                    while True:
                        batch, metadata = exchange.read_chunk()
                        assert metadata is None  # No invented source receipt.
                        if batch is not None:
                            exchange.acknowledge()

                if late_failure:
                    with pytest.raises(RuntimeError, match="backend failed after drain"):
                        consume()
                else:
                    with pytest.raises(StopIteration):
                        consume()
            finally:
                exchange.close()
            assert not exchange.source_touched
    finally:
        server.shutdown()


class _RangeFiles:
    """A loopback HTTP server with single-range GETs: a remote client source."""

    def __init__(self, root):
        import http.server
        import os
        import re
        import threading

        self.served = 0
        files = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_HEAD(self):
                self._serve(head=True)

            def do_GET(self):
                self._serve(head=False)

            def _serve(self, head):
                path = os.path.join(root, self.path.lstrip("/"))
                size = os.path.getsize(path)
                start, end, status = 0, size - 1, 200
                match = re.match(r"bytes=(\d+)-(\d*)$", self.headers.get("Range", ""))
                if match:
                    start = int(match[1])
                    end = min(int(match[2]) if match[2] else size - 1, size - 1)
                    status = 206
                self.send_response(status)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(end - start + 1))
                self.send_header("ETag", f'"{size:x}"')
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                if not head:
                    with open(path, "rb") as file:
                        file.seek(start)
                        data = file.read(end - start + 1)
                    self.wfile.write(data)
                    files.served += len(data)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def test_only_local_client_sources_answer_range_advice(tmp_path, monkeypatch):
    """A remote client source keeps the sequential push: no advice, one read pass."""
    import contextlib
    import shutil
    from pathlib import Path

    from chowder.engine import _media_exchange
    from chowder.engine._flight import ChowderFlightServer

    video = Path(__file__).resolve().parents[1] / "data" / "gops_h264_96x64.mp4"
    shutil.copy(video, tmp_path / "gops.mp4")
    size = video.stat().st_size
    stats = []
    backend = _media_exchange.native_media_backend

    @contextlib.contextmanager
    def observed(exchange):
        with backend(exchange) as native:
            try:
                yield native
            finally:
                stats.append(exchange.statistics())

    monkeypatch.setattr(_media_exchange, "native_media_backend", observed)
    files = _RangeFiles(tmp_path)
    server = ChowderFlightServer("grpc://127.0.0.1:0")
    try:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
        ) as engine:

            def frames(source):
                # Sparse windows: the spans cover a fraction of the file.
                query = f"SELECT window_number, image FROM read_videos('{source}', 9)"
                return engine.sql(query).to_arrow_table()

            local = frames(tmp_path / "gops.mp4")
            # The local source is advised: the check below can tell the paths apart.
            assert stats[-1]["advised_spans"] > 0
            remote = frames(f"{files.url}/gops.mp4")
            assert remote.num_rows == local.num_rows > 0
            assert remote.column("image").to_pylist() == local.column("image").to_pylist()
            assert stats[-1]["advised_spans"] == 0
            assert stats[-1]["repositions"] == 0
            # One pass over the remote source: the push already covered every
            # byte, so publishing the result needed no second digest read.
            assert files.served == size
            exchanges = server.exchange_counts["media"]
            assert frames(f"{files.url}/gops.mp4").num_rows == remote.num_rows
            assert server.exchange_counts["media"] == exchanges, "the result was published"
    finally:
        server.shutdown()
        files.close()


def test_only_sampled_frames_of_a_local_file_offer_range_pulls(tmp_path):
    from chowder._native import _ByteSource
    from chowder.arrow._producer.media_wire import offers_ranges

    path = tmp_path / "local.bin"
    path.write_bytes(b"x" * 64)
    with path.open("rb") as file:
        local = _ByteSource.from_fd(file.fileno())
    # A Python file-like source reaches native code as a range transport.
    custom = _ByteSource._from_range_transport(64, lambda offset, length: b"x" * length)
    try:
        assert local.is_local
        assert not custom.is_local
        frames = SimpleNamespace(need_frames=True, need_transcript=False)
        assert offers_ranges(local, "video", frames)
        assert not offers_ranges(custom, "video", frames)
        assert not offers_ranges(local, "audio", frames)
        both = SimpleNamespace(need_frames=True, need_transcript=True)
        assert not offers_ranges(local, "video", both)
        metadata = SimpleNamespace(need_frames=False, need_transcript=False)
        assert not offers_ranges(local, "video", metadata)
    finally:
        local.close()
        custom.close()
