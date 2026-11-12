"""Reference media uses existing native admission, independently of model calls."""

import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._cancel import raise_if_cancelled
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder.arrow._producer.media_stream import POLICY
from chowder.arrow._producer.media_wire import INPUT_SCHEMA
from chowder.arrow.audio_schema import AUDIO_SCHEMA
from chowder.engine import _media
from chowder.engine._flight import build_flight_server
from chowder.serving import SecurityConfig

from tests._media_lease import session_lease


@pytest.mark.parametrize("cancel_queued", [False, True])
def test_media_source_permit_replenishes_and_cancelled_waiter_never_starts(
    monkeypatch, cancel_queued
):
    entered = [threading.Event() for _ in range(4)]
    retired = [threading.Event() for _ in range(4)]
    release = [threading.Event() for _ in range(4)]
    release[3].set()
    schema = pa.schema([AUDIO_SCHEMA.field("window_number")])

    def process(server, request, reader, writer):
        index = request["index"]
        entered[index].set()
        while not release[index].wait(0.01):
            raise_if_cancelled()
        writer.write_batch(pa.record_batch([[index]], schema=schema))
        writer.finish()

    monkeypatch.setattr(_media, "serve_media", process)
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        reader_config={"source_concurrency": 2},
    )
    original_exchange = server.do_exchange

    def exchange(context, descriptor, reader, writer):
        try:
            original_exchange(context, descriptor, reader, writer)
        finally:
            retired[json.loads(bytes(descriptor.command))["index"]].set()

    monkeypatch.setattr(server, "do_exchange", exchange)
    thread = threading.Thread(target=server.serve, daemon=True)
    thread.start()
    handles = [queue.Queue(maxsize=1) for _ in range(4)]

    def read(index):
        with (
            flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client,
            session_lease(client) as lease,
        ):
            writer, reader = client.do_exchange(
                flight.FlightDescriptor.for_command(
                    json.dumps(
                        {
                            "v": FLIGHT_WIRE_VERSION,
                            "fn": "media",
                            "index": index,
                            "kind": "audio",
                            "size": 1,
                            "window_s": 5,
                            "columns": ["window_number"],
                            "name": "admission.wav",
                            "policy": POLICY,
                            "result_credits": 1,
                            "chunk_concurrency": 1,
                        }
                    ).encode()
                ),
                options=flight.FlightCallOptions(timeout=5, headers=[lease]),
            )
            writer.begin(INPUT_SCHEMA)
            handles[index].put(reader)
            # Match the production incremental reader. PyArrow read_all wraps
            # ArrowCancelled in SignalStopHandler and injects process SIGINT,
            # which is not the cancellation contract exercised here.
            values = []
            for chunk in reader:
                values.extend(chunk.data.column("window_number").to_pylist())
                writer.write_batch(pa.record_batch([[-1], [b""]], schema=INPUT_SCHEMA))
            writer.done_writing()
            return values

    try:
        assert server._server_capabilities()["limits"]["media_source_window"] == 2
        with ThreadPoolExecutor(max_workers=3) as pool:
            try:
                first = pool.submit(read, 0)
                assert entered[0].wait(2)
                second = pool.submit(read, 1)
                assert entered[1].wait(2)
                third = pool.submit(read, 2)
                queued_reader = handles[2].get(timeout=2)
                assert not entered[2].wait(0.1), "a third source bypassed process admission"
                if cancel_queued:
                    queued_reader.cancel()
                    with pytest.raises(flight.FlightCancelledError):
                        third.result(timeout=2)
                    # Client cancellation is asynchronous. Require server-side
                    # acknowledgement while both permits are still occupied.
                    assert retired[2].wait(2), "queued cancellation waited for a source to finish"
                release[1].set()
                assert second.result(timeout=2) == [1]
                if cancel_queued:
                    assert not entered[2].is_set()
                else:
                    assert entered[2].wait(2), "replacement waited for unrelated first source"
                    release[2].set()
                    assert third.result(timeout=2) == [2]
                release[0].set()
                assert first.result(timeout=2) == [0]
                assert read(3) == [3]
                assert server._media_source_admission.available == 2
            finally:
                for event in release:
                    event.set()
    finally:
        server.shutdown()
        thread.join(timeout=5)
        assert not thread.is_alive()
