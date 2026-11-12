"""SQL errors and cache admission must agree across Local and remote execution."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder.engine._flight import build_flight_server
from chowder.serving import SecurityConfig

from tests.engine._mock_inference import YesAsk, _StubBackedServer, mock_backed_by


@contextmanager
def serving(monkeypatch, route="infer", *, mock=None, include_bool=False, concurrency=2):
    mock = mock if mock is not None else _StubBackedServer(ask=YesAsk())
    mock.start()
    endpoint = {
        "url": mock.url,
        "concurrency": concurrency,
        "model": "publication-test",
        "model_hash": "a" * 64,
    }
    if route == "embed":
        endpoint.update(dim=1024, prompt_contract="qwen3-vl-chat-v1")
    endpoints = {route: endpoint}
    if include_bool:
        endpoints["infer:bool"] = endpoint
    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
    )
    thread = threading.Thread(target=server.serve, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(5)
        mock.stop()


def query(position, route):
    expression = {
        "infer": "infer(content, 'q?', TEXT)['output']",
        "infer:bool": "infer(content, 'q?', BOOL)['output']",
        "embed": "embed(content)['output'][1]",
    }[route]
    return {
        "projection": f"SELECT {expression} AS answer FROM docs",
        "scalar": f"SELECT content FROM docs ORDER BY {expression}",
        "filter": f"SELECT content FROM docs WHERE {expression} IS NOT NULL",
        "alias": (
            f"SELECT answer FROM (SELECT {expression} AS answer FROM docs) q "
            "WHERE answer IS NOT NULL"
        ),
    }[position]


def register(engine):
    table = pa.table({"content": ["cache publication document"]})
    engine._session.register_memtable("docs", table.to_reader())


@pytest.mark.parametrize("position", ["projection", "scalar", "filter", "alias"])
@pytest.mark.parametrize("route", ["infer", "infer:bool", "embed"])
def test_failed_exchange_is_not_a_persistent_hit(tmp_path, monkeypatch, position, route):
    with serving(monkeypatch, route) as server:
        original = server.do_exchange
        exchanges = []
        fail = True

        def exchange(context, descriptor, reader, writer):
            exchanges.append(True)
            original(context, descriptor, reader, writer)
            if fail:
                raise flight.FlightServerError("terminal publication failure")

        monkeypatch.setattr(server, "do_exchange", exchange)
        for attempt in range(4):
            # Both failed attempts must contact the server. A validated success
            # must then persist across engine lifetimes without another exchange.
            with chowder.Engine(
                location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
            ) as engine:
                register(engine)
                if attempt < 2:
                    with pytest.raises(
                        chowder.SQLExecutionError, match="terminal publication failure"
                    ):
                        engine.sql(query(position, route)).to_arrow_table()
                else:
                    assert engine.sql(query(position, route)).to_arrow_table().num_rows == 1
            assert len(exchanges) == min(attempt + 1, 3)
            if attempt == 1:
                fail = False
        assert not list(tmp_path.rglob("*.memo")), "execution staging leaked"


@pytest.mark.parametrize("mode", ["local", "remote"])
def test_sql_predicate_errors_fail_the_query(tmp_path, monkeypatch, mode):
    def check(engine):
        register(engine)
        expression = "infer(content, 'q?', TEXT)['output']"
        with pytest.raises(chowder.SQLExecutionError, match=r"[Cc]ast|parse"):
            engine.sql(f"SELECT * FROM docs WHERE CAST({expression} AS INT) > 0").to_arrow_table()
        # SQL NULL/non-match behavior remains distinct from SQL evaluation errors.
        assert (
            engine.sql(f"SELECT * FROM docs WHERE TRY_CAST({expression} AS INT) > 0")
            .to_arrow_table()
            .num_rows
            == 0
        )

    if mode == "local":
        with mock_backed_by(YesAsk()) as engine:
            check(engine)
    else:
        with (
            serving(monkeypatch) as server,
            chowder.Engine(
                location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
            ) as engine,
        ):
            check(engine)


@pytest.mark.parametrize("abandon", ["failure", "cancel"])
@pytest.mark.parametrize("position", ["projection", "alias"])
def test_provisional_rows_are_invisible_to_another_engine(tmp_path, monkeypatch, abandon, position):
    entered, release = threading.Event(), threading.Event()
    with serving(monkeypatch) as server:
        original = server.do_exchange
        exchanges = []

        class Writer:
            def __init__(self, writer):
                self.writer = writer

            def __getattr__(self, name):
                return getattr(self.writer, name)

            def write_metadata(self, metadata):
                if json.loads(metadata)["type"] == "ai_complete":
                    entered.set()
                    assert release.wait(10)
                self.writer.write_metadata(metadata)

        def exchange(context, descriptor, reader, writer):
            first = not exchanges
            exchanges.append(True)
            original(context, descriptor, reader, Writer(writer) if first else writer)
            raise flight.FlightServerError("terminal publication failure")

        monkeypatch.setattr(server, "do_exchange", exchange)
        profile = {"location": f"grpc://127.0.0.1:{server.port}", "cache_dir": str(tmp_path)}
        with chowder.Engine(**profile) as producer, ThreadPoolExecutor(max_workers=1) as pool:
            register(producer)
            result = producer.sql(query(position, "infer"))
            task = pool.submit(result.to_arrow_table)
            try:
                assert entered.wait(5)
                with chowder.Engine(**profile) as observer:
                    register(observer)
                    with pytest.raises(
                        chowder.SQLExecutionError, match="terminal publication failure"
                    ):
                        observer.sql(query(position, "infer")).to_arrow_table()
                assert len(exchanges) == 2, "observer reused an unvalidated result"
                if abandon == "cancel":
                    producer.interrupt()
                    with pytest.raises(chowder.QueryCancelledError):
                        task.result(timeout=2)
                else:
                    release.set()
                    with pytest.raises(
                        chowder.SQLExecutionError, match="terminal publication failure"
                    ):
                        task.result(timeout=5)
            finally:
                release.set()
        assert not list(tmp_path.rglob("*.memo")), "abandoned staging leaked"
