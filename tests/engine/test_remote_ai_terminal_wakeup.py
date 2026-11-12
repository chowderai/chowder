"""Terminal transport errors must wake operators independently of source data."""

import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import suppress

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._native import PyGenProvider

from tests.engine.test_remote_ai_publication import query, serving


@pytest.mark.parametrize("position", ["projection", "filter", "alias"])
@pytest.mark.parametrize("route", ["infer", "infer:bool", "embed"])
@pytest.mark.parametrize("union", [False, True], ids=["source-gap", "union-gap"])
def test_terminal_failure_wakes_parked_source(tmp_path, monkeypatch, position, route, union):
    _terminal_failure_case(tmp_path, monkeypatch, position, route, union)


@pytest.mark.parametrize("position", ["projection", "filter", "alias"])
@pytest.mark.parametrize("fault", ["before-row", "invalid-metadata"])
def test_protocol_failure_wakes_parked_source(tmp_path, monkeypatch, position, fault):
    _terminal_failure_case(tmp_path, monkeypatch, position, "infer:bool", False, fault)


@pytest.mark.parametrize("position", ["projection", "filter"])
def test_mixed_route_failure_wakes_parked_source(tmp_path, monkeypatch, position):
    _terminal_failure_case(tmp_path, monkeypatch, position, "infer", False, mixed=True)


def test_healthy_source_gap_is_not_an_exchange_deadline(tmp_path, monkeypatch):
    release, delivered = threading.Event(), threading.Event()
    monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "1")
    with serving(monkeypatch) as server:
        batch = pa.record_batch({"content": ["healthy source gap"]})

        def source(hints):
            selected = batch if hints.columns is None else batch.select(hints.columns)
            yield selected
            assert release.wait(15), "test did not release healthy source"
            yield selected

        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
        ) as engine:
            engine._session.register_table("docs", PyGenProvider(batch.schema, source))

            def consume():
                reader = iter(engine.sql(query("projection", "infer")))
                rows = 0
                try:
                    for output in reader:
                        rows += output.num_rows
                        delivered.set()
                finally:
                    reader.close()
                return rows

            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(consume)
                try:
                    assert delivered.wait(5), "first row waited for source EOF"
                    with pytest.raises(TimeoutError):
                        result.result(timeout=1.2)
                finally:
                    release.set()
                assert result.result(timeout=5) == 2


def _terminal_failure_case(
    tmp_path, monkeypatch, position, route, union, fault="after-row", *, mixed=False
):
    release, failed = threading.Event(), threading.Event()
    # The terminal signal, not a row timeout, must wake the operator. Keep the
    # transport deadline beyond both test watchdogs so slow mock startup cannot
    # replace the injected error. The three-second post-failure assertion below
    # still requires prompt failure while the source remains parked.
    monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "60")
    with serving(monkeypatch, route, include_bool=mixed) as server:
        original = server.do_exchange

        class Writer:
            def __init__(self, writer):
                self.writer = writer

            def begin(self, schema):
                self.writer.begin(schema)

            def write_metadata(self, metadata):
                self.writer.write_metadata(metadata)

            def write_batch(self, batch):
                if fault != "before-row":
                    self.writer.write_batch(batch)
                if fault == "invalid-metadata":
                    self.writer.write_metadata(b"not valid JSON")
                raise flight.FlightServerError("terminal wakeup test failure")

        def exchange(context, descriptor, reader, writer):
            try:
                original(context, descriptor, reader, Writer(writer))
            finally:
                failed.set()

        monkeypatch.setattr(server, "do_exchange", exchange)
        batch = pa.record_batch({"content": ["terminal wakeup document"]})

        def first(hints):
            yield batch if hints.columns is None else batch.select(hints.columns)

        def source(hints):
            yield from first(hints)
            assert release.wait(15), "test did not release its source"

        def tail(hints):
            assert release.wait(15), "test did not release its UNION tail"
            yield from first(hints)

        location = f"grpc://127.0.0.1:{server.port}"
        with chowder.Engine(location=location, cache_dir=str(tmp_path)) as engine:
            sql = query(position, route)
            if mixed:
                sql = {
                    "projection": "SELECT infer(content, 'q?', TEXT), "
                    "infer(content, 'keep?', BOOL) FROM docs",
                    "filter": "SELECT * FROM docs WHERE "
                    "infer(content, 'q?', TEXT)['output'] IS NOT NULL "
                    "AND infer(content, 'keep?', BOOL)['output']",
                }[position]
            if union:
                engine._session.register_table("a", PyGenProvider(batch.schema, first))
                engine._session.register_table("b", PyGenProvider(batch.schema, tail))
                sql = sql.replace("FROM docs", "FROM (SELECT * FROM a UNION ALL SELECT * FROM b)")
            else:
                engine._session.register_table("docs", PyGenProvider(batch.schema, source))
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(lambda: engine.sql(sql).to_arrow_table())
                try:
                    assert failed.wait(5), "server never terminated the exchange"
                    message = (
                        "invalid AI stream control frame"
                        if fault == "invalid-metadata"
                        else "terminal wakeup test failure"
                    )
                    with pytest.raises(chowder.SQLExecutionError, match=message):
                        result.result(timeout=3)
                finally:
                    # Cleanup may release the producer only AFTER prompt failure
                    # has been asserted; otherwise it would mask the regression.
                    release.set()
                    with suppress(chowder.SQLExecutionError):
                        result.result(timeout=5)

        # Failure must not publish provisional rows. A fresh engine with this
        # cache must contact the server, then recover normally on the same source.
        calls = []

        def healthy(context, descriptor, reader, writer):
            calls.append(True)
            return original(context, descriptor, reader, writer)

        monkeypatch.setattr(server, "do_exchange", healthy)
        with chowder.Engine(location=location, cache_dir=str(tmp_path)) as engine:
            engine._session.register_table("docs", PyGenProvider(batch.schema, first))
            assert engine.sql(query(position, route)).to_arrow_table().num_rows == 1
        assert calls, "failed exchange populated the persistent cache"
        assert not list(tmp_path.rglob("*.memo")), "private publication staging leaked"
