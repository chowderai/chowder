"""Regression gates for native ingress lifecycle and bounded parse framing."""

import contextlib
import hashlib
import signal
import subprocess
import sys
import threading
import time

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._native import _MEDIA_READ_SIZE, _MEDIA_RESULT_CREDITS
from chowder.arrow._producer import media_stream, media_wire
from chowder.engine._parse_stream import CHUNKED_INPUT_SCHEMA, INPUT_SCHEMA


def _arrivals(sources):
    """``(name, bytes)`` of a served parse's demanded sources, received one after another."""
    from chowder.arrow._producer.shared import _arrived

    for source in sources:
        blob = _arrived(source)
        if blob is not None:
            yield blob.name, blob.read()


def test_media_protocol_constants_have_one_native_authority():
    assert media_stream.READ_SIZE == _MEDIA_READ_SIZE
    assert media_wire.RESULT_CREDITS == _MEDIA_RESULT_CREDITS


def test_embedded_server_shutdown_and_join_exits_cleanly():
    """Test process exit, not just RPC success before native thread teardown."""
    script = """
import threading
import pyarrow.flight as flight
from chowder.engine._flight import build_flight_server
from chowder.serving import SecurityConfig

server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
thread = threading.Thread(target=server.serve, daemon=True)
thread.start()
try:
    with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
        list(client.do_action(flight.Action("server_capabilities", b"")))
finally:
    server.shutdown()
    thread.join(timeout=10)
    assert not thread.is_alive(), "serving thread did not retire"
print("RETIRED", flush=True)
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RETIRED" in result.stdout
    assert "FATAL:" not in result.stderr


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("active", [False, True])
def test_operator_signal_retires_native_server(signum, active):
    script = """
import chowder
from chowder.engine._flight import build_flight_server
from chowder.serving import SecurityConfig
server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
import threading
import time
import sys
import json
import pyarrow as pa
import pyarrow.flight as flight
from chowder._flight_contract import FLIGHT_WIRE_VERSION
def blocked(req, context, reader, writer, cancel_check):
    schema = pa.schema([("value", pa.int64())])
    writer.begin(schema)
    writer.write_batch(pa.record_batch([[1]], schema=schema))
    while not cancel_check():
        time.sleep(0.01)
    print("HANDLER_STOPPED", flush=True)
if sys.argv[1] == "1":
    server._dispatch_exchange = blocked
# Announce readiness from a handler, proving serve() installed its signal policy.
old = server.wait
def wait():
    if sys.argv[1] == "1":
        client = flight.FlightClient(f"grpc://127.0.0.1:{server.port}")
        writer, reader = client.do_exchange(flight.FlightDescriptor.for_command(
            json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "parse"}).encode()
        ))
        writer.begin(pa.schema([("unused", pa.int64())]))
        reader.read_chunk()
    print("READY", flush=True)
    old()
server.wait = wait
try:
    server.serve()
finally:
    print("RETIRED", flush=True)
"""
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", script, str(int(active))],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # A bounded readiness wait avoids hanging the test if startup fails.
        import selectors

        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(20), "server did not become ready"
        assert process.stdout.readline().strip() == "READY"
        process.send_signal(signum)
        output, error = process.communicate(timeout=15)
        assert "RETIRED" in output, error
        if active:
            assert "HANDLER_STOPPED" in output, error
        assert process.returncode != 0
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=10)


def chunks(rows):
    return (
        pa.record_batch([[name], [data], [size], [offset]], schema=CHUNKED_INPUT_SCHEMA)
        for name, data, size, offset in rows
    )


def _read_source(batches, max_bytes, chunked):
    """Exercise the production native assembler, not a Python imitation."""
    from chowder._native import _NativeFlightServer

    assert chunked

    class Handler:
        def authorize(self, headers):
            pass

        def prepare_exchange(self, command, headers):
            def execute(exchange):
                exchange.begin(INPUT_SCHEMA)
                exchange.write_batch(exchange.read_source(max_bytes))

            return "batches", None, execute

    server = _NativeFlightServer("127.0.0.1:0", Handler())
    writer = None
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            writer, reader = client.do_exchange(
                flight.FlightDescriptor.for_command(b"source"),
                options=flight.FlightCallOptions(timeout=5),
            )
            writer.begin(CHUNKED_INPUT_SCHEMA)
            for batch in batches:
                writer.write_batch(batch)
            writer.done_writing()
            row = reader.read_all().to_pylist()[0]
            return row["name"], row["data"], row["size_bytes"]
    finally:
        if writer is not None:
            with contextlib.suppress(flight.FlightError, pa.ArrowInvalid):
                writer.close()
        server.shutdown()


def test_chunked_upload_reassembles_and_preserves_oversize_marker():
    assert _read_source(chunks([("a", b"ab", 4, 0), ("a", b"cd", 4, 2)]), 4, True) == (
        "a",
        b"abcd",
        4,
    )
    assert _read_source(chunks([("a", None, 5, 0)]), 4, True) == ("a", None, 5)
    assert _read_source(chunks([("a", b"", 0, 0)]), 4, True) == ("a", b"", 0)


def test_batch_exchange_statistics_advance_while_read_source_blocks():
    """A server bounds a document lane's silence from the last received frame: another thread
    reads the counters while ``read_source`` is still assembling a slowly uploaded file."""
    from chowder._native import _NativeFlightServer

    exchanges = []
    assembled = threading.Event()

    class Handler:
        def authorize(self, headers):
            pass

        def prepare_exchange(self, command, headers):
            def execute(exchange):
                exchanges.append(exchange)
                exchange.begin(INPUT_SCHEMA)
                source = exchange.read_source(9)
                assembled.set()
                exchange.write_batch(source)

            return "batches", None, execute

    def wait_for_rows(rows):
        deadline = time.monotonic() + 5
        while not exchanges or exchanges[0].statistics()["input_rows"] < rows:
            assert time.monotonic() < deadline, "counters did not advance"
            time.sleep(0.01)
        return exchanges[0].statistics()

    server = _NativeFlightServer("127.0.0.1:0", Handler())
    writer = None
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            writer, reader = client.do_exchange(
                flight.FlightDescriptor.for_command(b"source"),
                options=flight.FlightCallOptions(timeout=10),
            )
            writer.begin(CHUNKED_INPUT_SCHEMA)
            seen = []
            for index, part in enumerate([b"abc", b"def", b"ghi"]):
                (batch,) = chunks([("a", part, 9, 3 * index)])
                writer.write_batch(batch)
                seen.append(wait_for_rows(index + 1))
                if index < 2:
                    time.sleep(0.2)  # a slow upload: read_source stays blocked meanwhile
                    assert not assembled.is_set()
            writer.done_writing()
            assert reader.read_all().to_pylist()[0]["data"] == b"abcdefghi"
        assert [stats["input_rows"] for stats in seen] == [1, 2, 3]
        assert 0 < seen[0]["input_bytes"] < seen[1]["input_bytes"] < seen[2]["input_bytes"]
        assert exchanges[0].statistics()["output_rows"] == 1
    finally:
        if writer is not None:
            with contextlib.suppress(flight.FlightError, pa.ArrowInvalid):
                writer.close()
        server.shutdown()


@pytest.mark.parametrize(
    "rows",
    [
        [("a", b"a", 2, 1)],
        [("a", b"a", 2, 0), ("b", b"b", 2, 1)],
        [("a", b"a", 2, 0), ("a", b"b", 3, 1)],
        [("a", b"abc", 2, 0)],
        [("a", None, 2, 0)],
        [("a", b"", 2, 0)],
        [("a", b"x" * (_MEDIA_READ_SIZE + 1), _MEDIA_READ_SIZE + 1, 0)],
    ],
)
def test_chunked_upload_rejects_invalid_frames(rows):
    with pytest.raises(ValueError):
        _read_source(chunks(rows), 1024 * 1024, True)


def test_chunked_upload_rejects_truncated_source():
    with pytest.raises(pa.ArrowInvalid, match="before source completion"):
        _read_source(chunks([("a", b"a", 2, 0)]), 4, True)


@pytest.mark.parametrize(
    ("file_bytes", "frame_limit"), [(2 * 1024**2, 1024**2), (70 * 1024**2, 64 * 1024**2)]
)
def test_native_parse_upload_larger_than_message_limit(
    tmp_path, monkeypatch, file_bytes, frame_limit
):
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    monkeypatch.setenv("CHOWDER_FLIGHT_MAX_MESSAGE_BYTES", str(frame_limit))
    path = tmp_path / "large.pdf"
    with path.open("wb") as target:
        target.truncate(file_bytes)
        target.seek(_MEDIA_READ_SIZE - 3)
        target.write(b"across-frame-boundary")
        target.seek(file_bytes - 4)
        target.write(b"tail")
    with path.open("rb") as source:
        expected_digest = hashlib.file_digest(source, "sha256").digest()
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    seen = []

    def pages(kind, sources, *, columns, **kwargs):
        schema = server._parse_schema(kind, columns)
        for name, data in _arrivals(sources):
            assert hashlib.sha256(data).digest() == expected_digest
            seen.append((name, len(data)))
            # A one-page document whose content reports the bytes that arrived.
            row = {
                "source": name,
                "page_number": 1,
                "page_count": 1,
                "incomplete": False,
                "content": str(len(data)),
            }
            yield pa.RecordBatch.from_pylist(
                [{column: row.get(column) for column in schema.names}], schema=schema
            )

    monkeypatch.setattr(server, "_parse_pages", pages)
    try:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
        ) as engine:
            result = engine.sql(f"SELECT content FROM read_documents('{path}')").to_arrow_table()
        assert result.column("content").to_pylist() == [str(file_bytes)]
        assert seen == [(str(path), file_bytes)]
    finally:
        server.shutdown()


def test_private_native_constructor_rejects_network_without_explicit_policy():
    from chowder._native import _NativeFlightServer

    with pytest.raises(ValueError, match="loopback-only"):
        _NativeFlightServer("0.0.0.0:0", object())


@pytest.mark.parametrize(
    "command", [{}, {"source_window_v": 1}, {"source_window_v": 1, "source_chunks_v": False}]
)
def test_parse_rejects_removed_upload_shapes_before_reading(command):
    from chowder.engine._flight import ChowderFlightServer

    class Untouched:
        def __getattr__(self, name):
            raise AssertionError(f"obsolete upload accessed {name}")

    with pytest.raises(ValueError, match="unsupported parse source-"):
        ChowderFlightServer._do_parse(Untouched(), command, Untouched(), Untouched())
