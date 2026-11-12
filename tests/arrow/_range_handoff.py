"""Synthetic loopback fixture for bounded native media transport tests."""

import contextlib
import hashlib
import json
import tempfile
import time

import pyarrow as pa
from chowder.arrow._producer.media_stream import READ_SIZE
from chowder.arrow._producer.media_wire import RESULT_CREDITS

OUTPUT_SCHEMA = pa.schema([("report", pa.string())])
BLOCK = bytes(range(256)) * (READ_SIZE // 256)


def payload(offset, length):
    # Callers request aligned blocks or slices within a block. Never allocate a
    # synthetic whole-file object just to benchmark bounded transport.
    within = offset % READ_SIZE
    if within + length > READ_SIZE:
        raise ValueError("synthetic read crosses block boundary")
    return BLOCK[within : within + length]


def consume(read_at, size, read_size):
    digest = hashlib.sha256()
    calls = 0
    for offset in range(0, size, read_size):
        data = read_at(offset, min(read_size, size - offset))
        if len(data) != min(read_size, size - offset):
            raise ValueError("short synthetic read")
        digest.update(data)
        calls += 1
    return {
        "consumer_calls": calls,
        "sha256": digest.hexdigest(),
    }


class NativeRangeHandler:
    def authorize(self, headers):
        pass  # Synthetic loopback fixture only; never a production server.

    def action(self, kind, body):
        # The media revision every data lease grant is checked against.
        return [json.dumps({"media_revision": "fixture"}).encode()]

    def prepare_exchange(self, command, headers):
        request = json.loads(command)
        if request.get("fn") == "data_lease":
            # Every media query holds a lease; this fixture grants a session location.
            def lease(exchange):
                grant = {
                    "type": "lease",
                    "face": "media",
                    "location": "session",
                    "token": "fixture",
                    "connections": 1,
                    "media_revision": "fixture",
                    "media_result_identity": "fixture",
                }
                exchange.write_metadata(json.dumps(grant).encode())
                while not exchange.is_cancelled():
                    time.sleep(0.02)

            return "batches", None, lease

        def execute(exchange):
            with contextlib.closing(exchange.source()) as source:
                report = consume_source(source, request)
            stats = exchange.statistics()
            report.update(range_requests=stats["source_reads"], receive_s=stats["source_wait_s"])
            exchange.write_batch(
                pa.record_batch([pa.array([json.dumps(report)])], schema=OUTPUT_SCHEMA)
            )
            exchange.finish()

        return "media", (request["size"], request["result_credits"], OUTPUT_SCHEMA), execute


def consume_source(source, request):
    if request["consumer"] == "direct":
        return consume(source.read_at, request["size"], request["read_size"])
    # Small reads exercise the buffered cursor used by native codecs.
    with contextlib.closing(source.open_reader(READ_SIZE)) as reader:
        return consume(
            lambda _offset, length: reader.read(length), request["size"], request["read_size"]
        )


def native_run(transport, source, request):
    hold = transport.media_lease()
    exchange = transport.exchange(
        source, json.dumps({"fn": "media", **request}), OUTPUT_SCHEMA, lease=hold
    )
    with contextlib.closing(exchange):
        batch, metadata = exchange.read_chunk()
        if batch is None or metadata is not None:
            raise ValueError("expected synthetic report")
        report = json.loads(batch.column(0)[0].as_py())
        exchange.acknowledge()
        try:
            exchange.read_chunk()
        except StopIteration:
            return report
        raise ValueError("unexpected extra synthetic result")


def range_handoff(consumer):
    import chowder
    from chowder._native import _ByteSource, _NativeFlightServer

    request = {
        "size": 1024**2,
        "read_size": 32768,
        "result_credits": RESULT_CREDITS,
        "consumer": consumer,
    }
    with contextlib.ExitStack() as stack:
        file = stack.enter_context(tempfile.TemporaryFile())
        for _ in range(request["size"] // READ_SIZE):
            file.write(BLOCK)
        file.flush()
        source = stack.enter_context(contextlib.closing(_ByteSource.from_fd(file.fileno())))
        server = _NativeFlightServer("127.0.0.1:0", NativeRangeHandler())
        stack.callback(server.shutdown)
        engine = stack.enter_context(chowder.Engine(location=f"grpc://127.0.0.1:{server.port}"))
        transport = engine._session.media_flight_transport()
        # Exercise a warmed connection, as the original regression probe did.
        native_run(transport, source, request)
        memory = consume(payload, request["size"], request["read_size"])
        native = native_run(transport, source, request)
    return {
        "transport": "native",
        "results": [{"mode": "memory", **memory}, {"mode": "native", **native}],
    }
