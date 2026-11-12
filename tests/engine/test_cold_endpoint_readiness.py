"""Waiting for a starting (scaled-to-zero) server: one wait per query, isolated from others."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chowder
import pyarrow as pa
import pytest
from chowder._cancel import current_cancel_token
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder._native import PyGenProvider, _NativeFlightServer

DOCUMENT = Path(__file__).resolve().parents[1] / "data" / "synthetic-text-one-page.pdf"


def test_cancelling_one_query_does_not_fail_another_waiting_on_the_same_probe(monkeypatch):
    monkeypatch.setenv("CHOWDER_FLIGHT_READY_TIMEOUT_S", "5")
    release, entered = threading.Event(), threading.Event()
    tokens, calls = [], []

    class Handler:
        def authorize(self, headers):
            pass

        def action(self, kind, body):
            calls.append(kind)
            entered.set()
            release.wait(5)
            yield json.dumps(
                {"wire_version": FLIGHT_WIRE_VERSION, "limits": {"max_file_bytes": 123}}
            ).encode()

    server = _NativeFlightServer("127.0.0.1:0", Handler())
    engine = chowder.Engine(location=f"grpc://127.0.0.1:{server.port}")
    transport = engine._session.media_flight_transport()
    schema = pa.schema([("value", pa.int64())])

    def factory(hints):
        def batches():
            tokens.append(current_cancel_token())
            value = transport.max_file_bytes
            yield pa.RecordBatch.from_arrays([pa.array([value], type=pa.int64())], schema=schema)

        return batches()

    engine._session.register_table("probe_source", PyGenProvider(schema, factory))
    queries = [
        engine.sql("SELECT * FROM probe_source"),
        engine.sql("SELECT infer('text', 'q?', BOOL)['output']"),
    ]

    def drain(index):
        try:
            return queries[index].to_arrow_table()
        except Exception as error:
            return error

    try:
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(drain, 0)
            assert entered.wait(3)
            second = pool.submit(drain, 1)
            time.sleep(0.3)
            tokens[0].cancel()
            assert isinstance(first.result(timeout=3), chowder.QueryCancelledError)
            release.set()
            other = second.result(timeout=3)
            # This fixture advertises no inference, so the other query may fail for that,
            # but never with the first query's cancellation.
            assert "cancelled" not in str(other), str(other)
    finally:
        release.set()
        engine.close()
        server.shutdown()


def test_a_document_count_waits_for_a_starting_server_once(monkeypatch):
    monkeypatch.setenv("CHOWDER_FLIGHT_READY_TIMEOUT_S", "2")
    requests = []

    class Handler:
        def authorize(self, headers):
            pass

        def action(self, kind, body):
            requests.append(kind)
            raise AssertionError("the starting server's front end answers every request")

    server = _NativeFlightServer("127.0.0.1:0", Handler())
    # A starting server's front end answers HTTP 503 (no gRPC status) to everything.
    server.front_end_refusals(1_000_000)
    try:
        with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine:
            started = time.monotonic()
            with pytest.raises(Exception, match="timed out waiting for the remote endpoint"):
                engine.sql(f"SELECT count(*) FROM read_documents('{DOCUMENT}')").to_arrow_table()
            elapsed = time.monotonic() - started
            # Planning waited once; the query failed there instead of waiting again to scan.
            assert elapsed < 2.8, f"a 2-second readiness budget took {elapsed:.2f}s"
            assert requests == []
    finally:
        server.shutdown()


GIL_SCRIPT = """
import json, os, threading, time
from concurrent.futures import ThreadPoolExecutor

import chowder
import pyarrow as pa
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder._native import PyGenProvider, _NativeFlightServer
from chowder.arrow._producer.media_wire import media_capabilities

os.environ["CHOWDER_FLIGHT_READY_TIMEOUT_S"] = "3"
entered, release, second_entered = threading.Event(), threading.Event(), threading.Event()


class Handler:
    def authorize(self, headers):
        pass

    def action(self, kind, body):
        entered.set()
        release.wait(6)
        yield json.dumps(
            {"wire_version": FLIGHT_WIRE_VERSION, "limits": {"max_file_bytes": 123}}
        ).encode()


server = _NativeFlightServer("127.0.0.1:0", Handler())
engine = chowder.Engine(location=f"grpc://127.0.0.1:{server.port}")
transport = engine._session.media_flight_transport()
schema = pa.schema([("v", pa.int64())])


def factory(hints):
    def batches():
        second_entered.set()
        media_capabilities(transport)
        yield pa.record_batch([[1]], schema=schema)

    return batches()


engine._session.register_table("p", PyGenProvider(schema, factory))
query = engine.sql("SELECT * FROM p")


def second():
    try:
        return query.to_arrow_table().to_pydict()
    except Exception as error:
        return str(error)


try:
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(lambda: transport.max_file_bytes)
        assert entered.wait(2)
        start = time.monotonic()
        waiting = pool.submit(second)
        assert second_entered.wait(2)
        # The main thread must be able to run (here: release the server) at once.
        release.set()
        print("main thread delayed seconds", round(time.monotonic() - start, 3), flush=True)
        print("first result", first.result(timeout=5), "second", waiting.result(timeout=5))
finally:
    release.set()
    engine.close()
    server.shutdown()
"""


def test_a_readiness_wait_never_blocks_other_python_threads(tmp_path):
    import subprocess
    import sys

    script = tmp_path / "gil_probe.py"
    script.write_text(GIL_SCRIPT)
    result = subprocess.run(
        [sys.executable, str(script)], text=True, capture_output=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
    delayed = next(
        line for line in result.stdout.splitlines() if line.startswith("main thread delayed")
    )
    assert float(delayed.rsplit(" ", 1)[1]) < 0.5, result.stdout
    assert "first result 123" in result.stdout, result.stdout
