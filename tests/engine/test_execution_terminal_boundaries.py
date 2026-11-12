"""Terminal control and resource retirement must bypass blocked parent operators."""

import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import suppress

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._native import PyGenProvider
from chowder.runtime import release_catalog

from tests.engine._mock_inference import _extract_document, _message_content, _StubBackedServer
from tests.engine.test_ai_alias_identity import model_engine
from tests.engine.test_blocked_filter_callback import _run_fresh
from tests.engine.test_remote_ai_publication import serving
from tests.engine.test_tokenize import _tokenizer_path


@pytest.mark.parametrize(
    "position", ["output_expression", "output_sibling", "ai_argument", "ai_predicate"]
)
@pytest.mark.parametrize("action", ["failure", "interrupt"])
@pytest.mark.parametrize("repeat", range(3))
def test_callback_positions(tmp_path, monkeypatch, request, position, action, repeat):
    if _run_fresh(request):
        return
    loading, release, failed = (threading.Event() for _ in range(3))
    tokenizer = _tokenizer_path(tmp_path)
    monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "1")
    monkeypatch.setenv("CHOWDER_AI_CONVEYOR_WINDOW", "2")

    def resolve(*_args, **_kwargs):
        loading.set()
        assert release.wait(15), "test did not release tokenizer"
        return tokenizer

    monkeypatch.setattr(release_catalog, "resolve_release_file", resolve)
    with serving(monkeypatch) as server:
        original = server.do_exchange

        class Writer:
            def __init__(self, writer):
                self.writer = writer

            def __getattr__(self, name):
                return getattr(self.writer, name)

            def write_batch(self, batch):
                self.writer.write_batch(batch)
                assert loading.wait(5), "callback never started after reply"
                if action == "failure":
                    raise flight.FlightServerError("audit terminal failure")

        def exchange(context, descriptor, reader, writer):
            try:
                original(context, descriptor, reader, Writer(writer))
            finally:
                failed.set()

        monkeypatch.setattr(server, "do_exchange", exchange)
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
        ) as engine:
            table = pa.table({"id": [0, 1], "content": ["first", "second"]})
            if position != "ai_argument":
                table = table.slice(0, 1)
            engine._session.register_memtable("docs", table.to_reader(max_chunksize=1))
            expr = "infer(content, 'q?', TEXT)['output']"
            sql = {
                "output_expression": f"SELECT tokens({expr}) AS n FROM docs",
                "output_sibling": f"SELECT {expr} AS answer, tokens(content) AS n FROM docs",
                "ai_argument": (
                    "SELECT infer(CASE WHEN id = 0 THEN content ELSE "
                    "CAST(tokens(content) AS TEXT) END, 'q?', TEXT) FROM docs"
                ),
                "ai_predicate": f"SELECT id FROM docs WHERE tokens({expr}) > 0",
            }[position]
            plan = engine._session.physical_plan_string(sql)
            with ThreadPoolExecutor(max_workers=1) as pool:
                task = pool.submit(lambda: engine.sql(sql).to_arrow_table())
                try:
                    if not loading.wait(7):
                        if task.done():
                            task.result()
                        pytest.fail(f"callback not reached\n{plan}")
                    if action == "failure":
                        assert failed.wait(7), "server did not terminate"
                        expected = chowder.SQLExecutionError
                        match = "audit terminal failure"
                    else:
                        engine.interrupt()
                        expected = chowder.QueryCancelledError
                        match = None
                    with pytest.raises(expected, match=match):
                        try:
                            task.result(timeout=2)
                        except TimeoutError:
                            pytest.fail(f"{action} hidden behind {position}\n{plan}")
                    if action == "failure":
                        assert not list((tmp_path / "cache").rglob("*.memo")), (
                            "failed query retained private cache staging behind the callback"
                        )
                finally:
                    release.set()
                    with suppress(chowder.SQLExecutionError, chowder.QueryCancelledError):
                        task.result(timeout=5)


@pytest.mark.parametrize("repeat", range(3))
def test_local_downstream_callback_releases_model(tmp_path, monkeypatch, request, repeat):
    if _run_fresh(request):
        return
    loading, release = threading.Event(), threading.Event()
    tokenizer = _tokenizer_path(tmp_path)

    def resolve(*_args, **_kwargs):
        loading.set()
        assert release.wait(15)
        return tokenizer

    monkeypatch.setattr(release_catalog, "resolve_release_file", resolve)
    with model_engine(tmp_path, monkeypatch, "local", "infer", _StubBackedServer()) as engine:
        engine._session.register_memtable("docs", pa.table({"content": ["first"]}).to_reader())
        sql = "SELECT tokens(infer(content, 'q?', TEXT)['output']) FROM docs"
        plan = engine._session.physical_plan_string(sql)
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(lambda: engine.sql(sql).to_arrow_table())
            try:
                assert loading.wait(7), "callback was not reached"
                engine.interrupt()
                with pytest.raises(chowder.QueryCancelledError):
                    task.result(timeout=2)
                assert engine._host._total_in_use() == 0, (
                    f"blocked downstream callback retained model lease\n{plan}"
                )
            finally:
                release.set()
                with suppress(chowder.QueryCancelledError):
                    task.result(timeout=5)


def test_closing_blocked_projection_preserves_other_query_lease(tmp_path, monkeypatch, request):
    if _run_fresh(request):
        return
    loading, release = threading.Event(), threading.Event()
    healthy_started, healthy_release = threading.Event(), threading.Event()
    tokenizer = _tokenizer_path(tmp_path)

    def resolve(*_args, **_kwargs):
        loading.set()
        assert release.wait(15)
        return tokenizer

    def model_request(_kind, request):
        if "healthy" in _extract_document(_message_content(request)):
            healthy_started.set()
            assert healthy_release.wait(15)

    monkeypatch.setattr(release_catalog, "resolve_release_file", resolve)
    with model_engine(
        tmp_path, monkeypatch, "local", "infer", _StubBackedServer(reject_request=model_request)
    ) as engine:
        for name in ("abandoned", "healthy"):
            engine._session.register_memtable(name, pa.table({"content": [name]}).to_reader())
        readers = {
            name: engine.sql(f"SELECT {expression} FROM {name}")._execute()[0]
            for name, expression in (
                ("abandoned", "tokens(infer(content, 'q?', TEXT)['output'])"),
                ("healthy", "infer(content, 'q?', TEXT)"),
            )
        }

        def consume(reader):
            with engine._reclaim_generators():
                return list(reader)

        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = {name: pool.submit(consume, reader) for name, reader in readers.items()}
            try:
                assert loading.wait(7)
                assert healthy_started.wait(7)
                readers["abandoned"].close()
                with pytest.raises(chowder.QueryCancelledError):
                    tasks["abandoned"].result(timeout=2)
                assert engine._host._total_in_use() == 1, "another query's lease was affected"
                assert not tasks["healthy"].done()
                healthy_release.set()
                assert sum(batch.num_rows for batch in tasks["healthy"].result(timeout=3)) == 1
                assert engine._host._total_in_use() == 0
            finally:
                release.set()
                healthy_release.set()
                for reader in readers.values():
                    reader.close()


def test_callback_can_close_another_idle_reader(tmp_path, monkeypatch):
    closed = threading.Event()
    with model_engine(tmp_path, monkeypatch, "local", "infer", _StubBackedServer()) as engine:
        engine._session.register_memtable("docs", pa.table({"content": ["first"]}).to_reader())
        reader = engine.sql("SELECT infer(content, 'q?', TEXT) FROM docs")._execute()[0]
        assert next(reader).num_rows == 1
        assert not reader.closed

        batch = pa.record_batch({"value": [1]})

        def factory(_hints):
            reader.close()
            closed.set()
            return iter([batch])

        engine._session.register_table("closing_source", PyGenProvider(batch.schema, factory))
        try:
            assert engine.sql("SELECT * FROM closing_source").to_arrow_table().num_rows == 1
            assert closed.is_set()
            assert list(reader) == []
            assert engine._host._total_in_use() == 0
        finally:
            reader.close()


@pytest.mark.parametrize("route", ["infer", "infer:bool", "embed"])
@pytest.mark.parametrize("shape", ["alias", "union", "limited", "filter_then_project"])
def test_terminal_failure_crosses_sql_boundaries(tmp_path, monkeypatch, request, route, shape):
    if _run_fresh(request):
        return
    loading, release, failed = (threading.Event() for _ in range(3))
    tokenizer = _tokenizer_path(tmp_path)
    monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "1")
    # Exercise the downstream callback before completion validation. A buffering
    # round-robin exchange can otherwise withhold this single-row filter result
    # until EOF, so the callback gate would never be reached by the fixture.
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "1")

    def resolve(*_args, **_kwargs):
        loading.set()
        assert release.wait(15)
        return tokenizer

    monkeypatch.setattr(release_catalog, "resolve_release_file", resolve)
    with serving(monkeypatch, route=route) as server:
        original = server.do_exchange

        class Writer:
            def __init__(self, writer):
                self.writer = writer

            def __getattr__(self, name):
                return getattr(self.writer, name)

            def write_batch(self, batch):
                self.writer.write_batch(batch)
                assert loading.wait(5)
                raise flight.FlightServerError("SQL boundary terminal failure")

        def exchange(context, descriptor, reader, writer):
            try:
                original(context, descriptor, reader, Writer(writer))
            finally:
                failed.set()

        monkeypatch.setattr(server, "do_exchange", exchange)
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
        ) as engine:
            engine._session.register_memtable("docs", pa.table({"content": ["first"]}).to_reader())
            value = {
                "infer": "infer(content, 'q?', TEXT)['output']",
                "infer:bool": "infer(content, 'q?', BOOL)['output']",
                "embed": "embed(content)['output'][1]",
            }[route]
            base = f"SELECT {value} AS answer FROM docs"
            sql = {
                "alias": f"SELECT tokens(CAST(answer AS TEXT)) FROM ({base}) q",
                "union": f"SELECT tokens(CAST(answer AS TEXT)) FROM ({base} UNION ALL {base}) q",
                "limited": f"SELECT tokens(CAST(answer AS TEXT)) FROM ({base}) q LIMIT 1",
                "filter_then_project": (
                    f"SELECT tokens(content) FROM docs WHERE {value} IS NOT NULL"
                ),
            }[shape]
            plan = engine._session.physical_plan_string(sql)
            with ThreadPoolExecutor(max_workers=1) as pool:
                task = pool.submit(lambda: engine.sql(sql).to_arrow_table())
                try:
                    assert loading.wait(7), f"callback not reached\n{plan}"
                    assert failed.wait(5)
                    with pytest.raises(chowder.SQLExecutionError, match="SQL boundary terminal"):
                        task.result(timeout=2)
                    assert not list((tmp_path / "cache").rglob("*.memo"))
                finally:
                    release.set()
                    with suppress(chowder.SQLExecutionError):
                        task.result(timeout=5)
            monkeypatch.setattr(server, "do_exchange", original)
            assert engine.sql(sql).to_arrow_table().num_rows == (2 if shape == "union" else 1)
