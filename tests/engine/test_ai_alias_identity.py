"""An evaluated AI alias is row data, not a promise of a later memo hit."""

import json
import threading
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import chowder
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.engine._mock_inference import _chat_response, _StubBackedServer, mock_backed_by
from tests.engine.test_ai_operator_invariants import _register
from tests.engine.test_remote_ai_publication import serving


class FirstTrue:
    def __init__(self):
        self.calls = Counter()
        self.lock = threading.Lock()

    def batch(self, items):
        with self.lock:
            answers = []
            for _question, document in items:
                self.calls[document] += 1
                answers.append(SimpleNamespace(answer=self.calls[document] == 1, confidence=None))
            return answers


def test_plain_struct_queries_keep_leaf_expression_pushdown(tmp_path):
    with chowder.Engine(cache_dir=str(tmp_path)) as engine:
        table = pa.table({"payload": [{"x": 1}, {"x": -1}]})
        engine._session.register_memtable("docs", table.to_reader())
        sql = "SELECT payload FROM docs WHERE payload['x'] > 0"
        explained = engine.sql("EXPLAIN VERBOSE " + sql).to_arrow_table().to_pylist()
        assert any(
            row["plan_type"] == "logical_plan after extract_leaf_expressions"
            and "__datafusion_extracted" in row["plan"]
            for row in explained
        )
        assert engine.sql(sql).to_arrow_table().to_pylist() == [{"payload": {"x": 1}}]


@pytest.mark.parametrize("mode", ["local", "remote"])
def test_volatile_input_alias_stays_materialized(tmp_path, monkeypatch, mode):
    ask = FirstTrue()
    with model_engine(
        tmp_path, monkeypatch, mode, "infer:bool", _StubBackedServer(ask=ask)
    ) as engine:
        source(engine, tmp_path, "memtable")
        sql = """
            SELECT r FROM (SELECT CAST(random() AS TEXT) AS r FROM docs) q
            WHERE infer(r, 'q?', BOOL)['output']
        """
        rows = engine.sql(sql).to_arrow_table().to_pylist()
        assert Counter(row["r"] for row in rows) == ask.calls


@pytest.mark.parametrize("mode", ["local", "remote"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_volatile_projection_does_not_duplicate_ai_alias(tmp_path, monkeypatch, mode, wrapped):
    ask = FirstTrue()
    with model_engine(
        tmp_path, monkeypatch, mode, "infer:bool", _StubBackedServer(ask=ask)
    ) as engine:
        src = source(engine, tmp_path, "union")
        call = "infer(content, 'q?', BOOL)"
        projection = (
            f"named_struct('envelope', {call}, 'salt', random()) AS container"
            if wrapped
            else f"{call} AS hit, random() AS salt"
        )
        alias = "container['envelope']" if wrapped else "hit"
        rows = (
            engine.sql(
                f"SELECT {alias} AS hit FROM (SELECT {projection} FROM {src}) q "
                f"WHERE {alias}['output']"
            )
            .to_arrow_table()
            .to_pylist()
        )
        assert len(rows) == 4
        assert all(row["hit"]["output"] is True for row in rows)
        assert all(count == 1 for count in ask.calls.values()), ask.calls


@contextmanager
def model_engine(tmp_path, monkeypatch, mode, route, mock, *, remote_concurrency=2):
    # One byte: no AI envelope fits. Neither backend may hide recomputation
    # behind durable cache publication.
    monkeypatch.setenv("CHOWDER_CACHE_GB", "0.000000001")
    if mode == "local":
        with mock_backed_by(server=mock) as engine:
            yield engine
    else:
        with (
            serving(monkeypatch, route, mock=mock, concurrency=remote_concurrency) as server,
            chowder.Engine(
                location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
            ) as engine,
        ):
            yield engine


def source(engine, tmp_path, kind, count=4):
    table = pa.table({"id": list(range(count)), "content": [f"document {i}" for i in range(count)]})
    if kind == "union":
        _register(engine, "a", table.slice(0, count // 2))
        _register(engine, "b", table.slice(count // 2))
        return "(SELECT * FROM a UNION ALL SELECT * FROM b)"
    if kind == "parquet":
        path = tmp_path / "docs.parquet"
        pq.write_table(table, path)
        return f"'{path}'"
    engine._session.register_memtable("docs", table.to_reader())
    return "docs"


@pytest.mark.parametrize("mode", ["local", "remote"])
@pytest.mark.parametrize("kind", ["memtable", "union", "parquet"])
@pytest.mark.parametrize("suffix", ["", " LIMIT 1", " LIMIT 2 OFFSET 1"])
def test_filtered_alias_is_carried_without_cache(tmp_path, monkeypatch, mode, kind, suffix):
    ask = FirstTrue()
    with model_engine(
        tmp_path, monkeypatch, mode, "infer:bool", _StubBackedServer(ask=ask)
    ) as engine:
        src = source(engine, tmp_path, kind)
        sql = f"""
            SELECT hit FROM (SELECT infer(content, 'q?', BOOL) AS hit FROM {src}) q
            WHERE hit['output'] {suffix}
        """
        plan = engine._session.physical_plan_string(sql)
        assert "AiFilterExec" in plan
        assert "AiProjectExec" not in plan, plan
        rows = engine.sql(sql).to_arrow_table().to_pylist()
        assert len(rows) == (4 if not suffix else 1 if suffix == " LIMIT 1" else 2)
        assert all(row["hit"]["output"] is True for row in rows)
        assert all(count == 1 for count in ask.calls.values()), ask.calls


@pytest.mark.parametrize("mode", ["local", "remote"])
@pytest.mark.parametrize("kind", ["text", "structured", "embed"])
def test_alias_identity_preserves_all_envelope_types(tmp_path, monkeypatch, mode, kind):
    calls = []

    def reply(_kind, _request):
        calls.append(True)
        first = len(calls) == 1
        if kind == "embed":
            return 200, {"data": [{"embedding": [1.0 if first else -1.0] + [0.0] * 1023}]}
        value = (
            ("first" if first else "second") if kind == "text" else json.dumps({"answer": first})
        )
        return 200, _chat_response(value)

    mock = _StubBackedServer(reject_request=reply)
    route = "embed" if kind == "embed" else "infer"
    with model_engine(tmp_path, monkeypatch, mode, route, mock) as engine:
        source(engine, tmp_path, "memtable", count=1)
        expression, predicate = {
            "text": ("infer(content, 'q?', TEXT)", "hit['output'] = 'first'"),
            "structured": ("infer(content, 'q?', STRUCT<answer BOOL>)", "hit['output']['answer']"),
            "embed": ("embed(content)", "hit['output'][1] > 0"),
        }[kind]
        sql = f"SELECT hit FROM (SELECT {expression} AS hit FROM docs) q WHERE {predicate}"
        rows = engine.sql(sql).to_arrow_table().to_pylist()
        assert len(rows) == 1
        output = rows[0]["hit"]["output"]
        if kind == "embed":
            assert output[0] > 0
        else:
            assert output == ({"answer": True} if kind == "structured" else "first")
        assert calls == [True], "projection inferred the alias again"


@pytest.mark.parametrize("mode", ["local", "remote"])
@pytest.mark.parametrize(
    "shape", ["nested", "cte", "sort", "group", "two_aliases", "constant", "field", "mixed", "join"]
)
def test_alias_reuse_across_consumers(tmp_path, monkeypatch, mode, shape):
    ask = FirstTrue()
    with model_engine(
        tmp_path, monkeypatch, mode, "infer:bool", _StubBackedServer(ask=ask)
    ) as engine:
        src = source(engine, tmp_path, "union")
        inner = f"SELECT id, infer(content, 'q?', BOOL) AS hit FROM {src}"
        if shape == "constant":
            inner = f"SELECT id, infer('constant', 'q?', BOOL) AS hit FROM {src}"
        sql = {
            "nested": (
                f"SELECT answer AS hit FROM (SELECT hit AS answer FROM ({inner}) q) r "
                "WHERE answer['output']"
            ),
            "cte": (
                f"WITH q AS ({inner}) SELECT hit FROM q "
                "WHERE hit['output'] AND hit['output'] IS NOT NULL"
            ),
            "sort": (
                f"SELECT hit FROM ({inner}) q WHERE hit['output'] "
                "ORDER BY hit['output'], id DESC LIMIT 2"
            ),
            "group": (
                f"SELECT hit['output'] AS answer, count(*) AS n FROM ({inner}) q "
                "WHERE hit['output'] GROUP BY hit['output']"
            ),
            "two_aliases": f"SELECT hit, hit AS again FROM ({inner}) q WHERE hit['output']",
            "constant": f"SELECT hit FROM ({inner}) q WHERE hit['output']",
            "field": f"SELECT hit['output'] AS answer FROM ({inner}) q WHERE hit['output']",
            "mixed": (
                f"SELECT hit FROM ({inner}) q "
                "WHERE hit['output'] AND infer(CAST(id AS TEXT), 'other?', BOOL)['output']"
            ),
            "join": (
                f"SELECT q.hit FROM ({inner}) q JOIN (VALUES (TRUE)) v(flag) "
                "ON q.hit['output'] = v.flag WHERE q.hit['output']"
            ),
        }[shape]
        result = engine.sql(sql).to_arrow_table().to_pylist()
        assert result
        if shape == "group":
            assert result == [{"answer": True, "n": 4}]
        elif shape == "field":
            assert result == [{"answer": True}] * 4
        else:
            assert all(row["hit"]["output"] is True for row in result)
            if shape == "two_aliases":
                assert all(row["hit"] == row["again"] for row in result)
        assert all(count == 1 for count in ask.calls.values()), ask.calls
