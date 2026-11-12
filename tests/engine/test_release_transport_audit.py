"""Independent release audit of terminal control state while source input is parked."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._native import PyGenProvider

from tests.engine._mock_inference import YesAsk, _StubBackedServer
from tests.engine.test_remote_ai_publication import query, serving


@pytest.mark.parametrize("position", ["projection", "filter", "alias"])
@pytest.mark.parametrize("route", ["infer", "infer:bool", "embed"])
@pytest.mark.parametrize(
    "fault", ["early-success", "abort-stalled-trailers", "abort-repeated", "abort-error"]
)
def test_terminal_control_cannot_wait_for_source(tmp_path, monkeypatch, position, route, fault):
    _terminal_control_case(tmp_path, monkeypatch, position, route, fault)


def test_terminal_deadline_excludes_slow_model_setup(tmp_path, monkeypatch):
    _terminal_control_case(
        tmp_path, monkeypatch, "alias", "infer:bool", "abort-stalled-trailers", delay=1.25
    )


def _terminal_control_case(tmp_path, monkeypatch, position, route, fault, *, delay=0.0):
    source_release = threading.Event()
    server_release = threading.Event()
    terminal_sent = threading.Event()
    # Do not let model/mock setup consume the terminal-control deadline. Arm
    # that short deadline immediately before sending the terminal frame below.
    monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "60")
    mock = _StubBackedServer(ask=YesAsk(), delay=delay)
    with serving(monkeypatch, route=route, mock=mock) as server:
        original = server.do_exchange

        class OneChunk:
            def __init__(self, reader):
                self.reader = reader
                self.read = False

            def read_chunk(self):
                if self.read:
                    raise StopIteration
                self.read = True
                return self.reader.read_chunk()

        class Writer:
            def __init__(self, writer):
                self.writer = writer

            def __getattr__(self, name):
                return getattr(self.writer, name)

            def write_metadata(self, metadata):
                if json.loads(metadata)["type"] == "ai_complete":
                    monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "1")
                    if fault.startswith("abort-"):
                        self.writer.write_metadata(json.dumps({"type": "ai_abort"}).encode())
                        terminal_sent.set()
                        if fault == "abort-error":
                            raise flight.FlightServerError("audit authoritative failure")
                        if fault == "abort-repeated":
                            # A peer cannot indefinitely extend a terminal deadline
                            # by repeating an otherwise valid abort control frame.
                            while not server_release.wait(0.2):
                                self.writer.write_metadata(
                                    json.dumps({"type": "ai_abort"}).encode()
                                )
                            return
                        assert server_release.wait(15)
                        return
                    self.writer.write_metadata(metadata)
                    terminal_sent.set()
                else:
                    self.writer.write_metadata(metadata)

        def exchange(context, descriptor, reader, writer):
            return original(context, descriptor, OneChunk(reader), Writer(writer))

        monkeypatch.setattr(server, "do_exchange", exchange)
        batch = pa.record_batch({"content": ["release terminal control document"]})

        def source(hints):
            yield batch if hints.columns is None else batch.select(hints.columns)
            assert source_release.wait(15)

        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
        ) as engine:
            engine._session.register_table("docs", PyGenProvider(batch.schema, source))
            with ThreadPoolExecutor(max_workers=1) as pool:
                task = pool.submit(lambda: engine.sql(query(position, route)).to_arrow_table())
                try:
                    assert terminal_sent.wait(5), "no terminal control was sent"
                    message = {
                        "early-success": "before upload EOF",
                        "abort-stalled-trailers": "completion deadline exceeded",
                        "abort-repeated": "completion deadline exceeded",
                        "abort-error": "audit authoritative failure",
                    }[fault]
                    with pytest.raises(chowder.SQLExecutionError, match=message):
                        task.result(timeout=3)
                finally:
                    source_release.set()
                    server_release.set()
                    with suppress(chowder.SQLExecutionError):
                        task.result(timeout=5)

        calls = []

        def healthy(context, descriptor, reader, writer):
            calls.append(True)
            return original(context, descriptor, reader, writer)

        monkeypatch.setattr(server, "do_exchange", healthy)
        monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "60")
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
        ) as recovered:
            recovered._session.register_memtable("docs", pa.Table.from_batches([batch]).to_reader())
            assert recovered.sql(query(position, route)).to_arrow_table().num_rows == 1
        assert calls, "incomplete terminal exchange populated the durable result cache"
        assert not list(tmp_path.rglob("*.memo")), "terminal failure leaked private staging"
