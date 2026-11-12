"""Duplex protocol/lifetime gates independent of model execution and native builds."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading

import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder.engine._ai_stream import ROW_ID, serve_ai_stream
from chowder.engine._flight import ChowderFlightServer


class _WireServer(ChowderFlightServer):
    def __init__(self):
        super().__init__(
            "grpc://127.0.0.1:0",
            inference_endpoints={"infer": {"url": "unused", "concurrency": 2}},
        )
        self.release = threading.Event()
        self.finished = threading.Event()

    @contextlib.asynccontextmanager
    async def _ai_stream_compute(self, request, context, window):
        async def compute(batch):
            document = batch.column("document")[0].as_py()
            if document == "hold" and not await asyncio.to_thread(self.release.wait, 10):
                raise RuntimeError("test gate was not released")
            if document == "fail":
                raise RuntimeError("synthetic model failure")
            return pa.record_batch({"answer": [document]})

        yield compute

    def do_exchange(self, context, descriptor, reader, writer):
        try:
            super().do_exchange(context, descriptor, reader, writer)
        finally:
            self.finished.set()


@pytest.fixture
def wire_server():
    server = _WireServer()
    worker = threading.Thread(target=server.serve, daemon=True)
    worker.start()
    try:
        yield server
    finally:
        server.release.set()
        server.shutdown()
        worker.join(timeout=5)
        assert not worker.is_alive()


def _open(server):
    client = flight.FlightClient(f"grpc://127.0.0.1:{server.port}")
    descriptor = flight.FlightDescriptor.for_command(
        json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "infer", "route": "infer"}).encode()
    )
    writer, reader = client.do_exchange(descriptor, options=flight.FlightCallOptions(timeout=8))
    writer.begin(pa.schema([("document", pa.string()), (ROW_ID, pa.uint64())]))
    return client, writer, reader


def _send(writer, identity, value):
    writer.write_batch(
        pa.record_batch({"document": [value], ROW_ID: pa.array([identity], type=pa.uint64())})
    )


def test_results_and_replacement_do_not_wait_for_upload_eof(wire_server):
    client, writer, reader = _open(wire_server)
    try:
        _send(writer, 0, "hold")
        _send(writer, 1, "first")
        first = reader.read_chunk().data
        assert first.column(ROW_ID).to_pylist() == [1]
        _send(writer, 2, "replacement")
        second = reader.read_chunk().data
        assert second.column(ROW_ID).to_pylist() == [2]
        assert not wire_server.release.is_set()
        writer.done_writing()
        wire_server.release.set()
        third = reader.read_chunk().data
        assert third.column(ROW_ID).to_pylist() == [0]
        receipt = json.loads(bytes(reader.read_chunk().app_metadata))
        assert receipt == {"type": "ai_complete", "rows": 3}
        with pytest.raises(StopIteration):
            reader.read_chunk()
        assert wire_server.finished.wait(2)
    finally:
        wire_server.release.set()
        reader.cancel()
        client.close()


def test_error_frame_wakes_client_and_cancellation_releases_upload_reader(wire_server):
    client, writer, reader = _open(wire_server)
    try:
        _send(writer, 0, "fail")
        # Deliberately do not close upload: the server's pending read must be
        # released by the protocol's error -> client cancellation handshake.
        error = json.loads(bytes(reader.read_chunk().app_metadata))
        assert error["type"] == "ai_abort"
        reader.cancel()
        assert wire_server.finished.wait(2), "borrowed upload reader outlived cancellation"
    finally:
        reader.cancel()
        client.close()


def test_abort_half_close_preserves_authoritative_error_trailers(wire_server):
    client, writer, reader = _open(wire_server)
    try:
        _send(writer, 0, "fail")
        error = json.loads(bytes(reader.read_chunk().app_metadata))
        assert error["type"] == "ai_abort"
        writer.done_writing()
        with pytest.raises(flight.FlightError, match="synthetic model failure"):
            reader.read_chunk()
        assert wire_server.finished.wait(2)
    finally:
        reader.cancel()
        client.close()


@pytest.mark.parametrize(
    ("identities", "message"),
    [
        ([0, 0], "duplicate or out-of-window"),
        ([4], "duplicate or out-of-window"),
        ([1], "missing row identities"),
        ([0, 1, 2], "exceeds configured limits"),
        ([None], "invalid AI stream row identities"),
        ([], "exceeds configured limits"),
    ],
)
def test_invalid_input_identities_fail_and_release_stream(wire_server, identities, message):
    client, writer, reader = _open(wire_server)
    try:
        writer.write_batch(
            pa.record_batch(
                {
                    "document": pa.array(["row"] * len(identities), type=pa.string()),
                    ROW_ID: pa.array(identities, type=pa.uint64()),
                }
            )
        )
        writer.done_writing()
        # A valid row before a missing-ID EOF may already have been returned;
        # successful EOF is still forbidden, even after partial results.
        with pytest.raises(pa.ArrowInvalid, match=message):
            while True:
                reader.read_chunk()
        assert wire_server.finished.wait(2)
    finally:
        reader.cancel()
        with contextlib.suppress(pa.ArrowException):
            writer.close()
        client.close()


def test_empty_upload_has_zero_completion_receipt(wire_server):
    client, writer, reader = _open(wire_server)
    try:
        writer.done_writing()
        receipt = json.loads(bytes(reader.read_chunk().app_metadata))
        assert receipt == {"type": "ai_complete", "rows": 0}
        with pytest.raises(StopIteration):
            reader.read_chunk()
        assert wire_server.finished.wait(2)
    finally:
        reader.cancel()
        client.close()


def test_blocked_output_bounds_input_lookahead(wire_server):
    """Stop at the writer boundary; do not infer backpressure from socket buffers."""
    from types import SimpleNamespace

    writing = threading.Event()
    release = threading.Event()

    class Reader:
        reads = 0

        def read_chunk(self):
            identity = self.reads
            self.reads += 1
            if identity == 100:
                raise StopIteration
            return SimpleNamespace(
                app_metadata=None,
                data=pa.record_batch(
                    {"document": ["ready"], ROW_ID: pa.array([identity], type=pa.uint64())}
                ),
            )

    class Writer:
        rows = 0

        def begin(self, schema):
            pass

        def write_batch(self, batch):
            writing.set()
            if not release.wait(5):
                raise TimeoutError("test did not release output")
            self.rows += batch.num_rows

        def write_metadata(self, metadata):
            assert json.loads(metadata) == {"type": "ai_complete", "rows": 100}

    reader, writer = Reader(), Writer()
    errors = []

    def run():
        try:
            serve_ai_stream(
                wire_server,
                {"fn": "infer", "route": "infer"},
                SimpleNamespace(is_cancelled=lambda: False),
                reader,
                writer,
            )
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert writing.wait(3)
        # At most 2W backend callbacks + W buffered rows + one pending read.
        # This direct reader deliberately ignores client wire credits. With
        # output blocked no new reads launch; an existing read can still finish.
        assert reader.reads <= 7
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert not errors
    assert writer.rows == 100
