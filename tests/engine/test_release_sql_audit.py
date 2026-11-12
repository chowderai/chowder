"""Independent release audit of SQL binding and operator boundary contracts."""

import pyarrow as pa
import pytest

from tests.engine._mock_inference import _StubBackedServer
from tests.engine.test_ai_alias_identity import FirstTrue, model_engine, source


@pytest.mark.parametrize("mode", ["local", "legacy", "duplex"])
@pytest.mark.parametrize(
    "shape",
    [
        "or",
        "case",
        "coalesce",
        "is_not_false",
        "distinct",
        "window",
        "having",
        "outer_join",
        "nested_filters",
        "union_distinct",
        "sort_only",
        "array_alias",
    ],
)
def test_release_alias_boundaries(tmp_path, monkeypatch, mode, shape):
    ask = FirstTrue()
    with model_engine(
        tmp_path, monkeypatch, mode, "infer:bool", _StubBackedServer(ask=ask)
    ) as engine:
        src = source(engine, tmp_path, "union")
        inner = f"SELECT id, infer(content, 'q?', BOOL) AS hit FROM {src}"
        sql = {
            "or": f"SELECT hit FROM ({inner}) q WHERE hit['output'] OR id = 0",
            "case": f"SELECT hit FROM ({inner}) q WHERE "
            "CASE WHEN id >= 0 THEN hit['output'] ELSE FALSE END",
            "coalesce": f"SELECT hit FROM ({inner}) q WHERE COALESCE(hit['output'], FALSE)",
            "is_not_false": f"SELECT hit FROM ({inner}) q WHERE hit['output'] IS NOT FALSE",
            "distinct": f"SELECT DISTINCT hit FROM ({inner}) q WHERE hit['output']",
            "window": "SELECT hit FROM (SELECT hit, row_number() OVER "
            f"(ORDER BY hit['output'], id) AS rn FROM ({inner}) q) r "
            "WHERE hit['output'] AND rn <= 2",
            "having": f"SELECT hit, count(*) AS n FROM ({inner}) q "
            "GROUP BY hit HAVING hit['output']",
            "outer_join": f"SELECT q.hit FROM ({inner}) q LEFT JOIN (VALUES (TRUE)) v(flag) "
            "ON q.hit['output'] = v.flag WHERE q.hit['output']",
            "nested_filters": f"SELECT hit FROM (SELECT * FROM ({inner}) q WHERE hit['output']) r "
            "WHERE hit['output'] AND id >= 0",
            "union_distinct": "SELECT hit FROM (SELECT infer(content, 'q?', BOOL) AS hit FROM a "
            "UNION SELECT infer(content, 'q?', BOOL) AS hit FROM b) q WHERE hit['output']",
            "sort_only": f"SELECT hit FROM ({inner}) q ORDER BY hit['output'], id LIMIT 2",
            "array_alias": "SELECT cells[1] AS hit FROM "
            f"(SELECT ARRAY[hit] AS cells FROM ({inner}) q) r WHERE cells[1]['output']",
        }[shape]
        rows = engine.sql(sql).to_arrow_table().to_pylist()
        assert rows
        assert all(row["hit"]["output"] is True for row in rows), rows
        assert all(count == 1 for count in ask.calls.values()), ask.calls


@pytest.mark.parametrize("mode", ["local", "legacy", "duplex"])
@pytest.mark.parametrize(
    "predicate, expected",
    [
        ("hit['output']", [0, 2]),
        ("hit['output'] IS NULL", [1, 3]),
        ("hit['output'] IS NOT FALSE", [0, 1, 2, 3]),
        ("NOT hit['output']", []),
        ("hit['output'] OR id = 1", [0, 1, 2]),
    ],
)
def test_release_null_predicate_semantics(tmp_path, monkeypatch, mode, predicate, expected):
    ask = FirstTrue()
    with model_engine(
        tmp_path, monkeypatch, mode, "infer:bool", _StubBackedServer(ask=ask)
    ) as engine:
        engine._session.register_memtable(
            "docs",
            pa.table({"id": [0, 1, 2, 3], "content": ["first", None, "second", None]}).to_reader(),
        )
        rows = (
            engine.sql(
                "SELECT id, hit FROM (SELECT id, infer(content, 'q?', BOOL) AS hit FROM docs) q "
                f"WHERE {predicate} ORDER BY id"
            )
            .to_arrow_table()
            .to_pylist()
        )
        assert [row["id"] for row in rows] == expected
        assert all(row["hit"]["output"] is (True if row["id"] % 2 == 0 else None) for row in rows)
        assert dict(ask.calls) == {"first": 1, "second": 1}


@pytest.mark.parametrize("mode", ["local", "legacy", "duplex"])
@pytest.mark.parametrize("shape", ["projection", "alias", "scalar"])
@pytest.mark.parametrize("empty", [True, False])
def test_release_zero_work_is_inert(tmp_path, monkeypatch, mode, shape, empty):
    ask = FirstTrue()
    with model_engine(
        tmp_path, monkeypatch, mode, "infer:bool", _StubBackedServer(ask=ask)
    ) as engine:
        src = source(engine, tmp_path, "memtable", count=0 if empty else 4)
        sql = {
            "projection": f"SELECT infer(content, 'q?', BOOL) FROM {src}",
            "alias": f"SELECT hit FROM (SELECT infer(content, 'q?', BOOL) AS hit FROM {src}) q "
            "WHERE hit['output']",
            "scalar": f"SELECT id FROM {src} ORDER BY infer(content, 'q?', BOOL)['output']",
        }[shape]
        if not empty:
            sql += " LIMIT 0"
        assert engine.sql(sql).to_arrow_table().num_rows == 0
        assert not ask.calls


@pytest.mark.parametrize("mode", ["local", "legacy", "duplex"])
def test_release_nested_scalar_argument_completes(tmp_path, monkeypatch, mode):
    with model_engine(tmp_path, monkeypatch, mode, "infer", _StubBackedServer()) as engine:
        source(engine, tmp_path, "memtable", count=32)
        rows = (
            engine.sql(
                "SELECT infer(infer(content, 'inner', TEXT)['output'], 'outer', TEXT) AS answer "
                "FROM docs"
            )
            .to_arrow_table()
            .to_pylist()
        )
        assert len(rows) == 32
        assert all(row["answer"]["output"] is not None for row in rows)
