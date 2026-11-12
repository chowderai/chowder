"""Set operations whose branches disagree on nullability materialize under the plan schema.

DataFusion's ``UNION ALL`` passes each branch's batches through unchanged, so a literal branch
arrives ``not null`` under a nullable plan field. Every Python materializer must still produce
batches that carry the plan schema (found by the differential SQL fuzzer).
"""

from __future__ import annotations

import chowder
import pyarrow as pa
import pytest

T1 = pa.table({"a": pa.array([1, None, 3], pa.int64()), "b": pa.array([1, 2, 3], pa.int64())})

CASES = [
    ("SELECT a FROM t1 UNION ALL SELECT 1", [1, None, 3, 1]),
    ("SELECT 1 AS x UNION ALL SELECT a FROM t1", [1, 1, None, 3]),
    ("SELECT b FROM t1 UNION ALL SELECT 1", [1, 2, 3, 1]),
    ("SELECT a FROM t1 UNION SELECT 7", [1, None, 3, 7]),
    ("SELECT a FROM t1 INTERSECT SELECT 3", [3]),
    ("SELECT a FROM t1 EXCEPT SELECT 3", [1, None]),
    ("SELECT a FROM t1 UNION ALL SELECT NULL", [1, None, 3, None]),
]


def _sorted(values: list[object]) -> list[object]:
    return sorted(values, key=lambda v: (v is None, v))


@pytest.fixture
def engine() -> chowder.Engine:
    return chowder.Engine()


@pytest.mark.parametrize(("sql", "expected"), CASES)
def test_set_operation_materializes_under_the_plan_schema(
    engine: chowder.Engine, sql: str, expected: list[object]
) -> None:
    t1 = T1  # noqa: F841 - Chowder resolves the caller's Arrow table by name
    relation = engine.sql(sql)
    table = relation.to_arrow_table()
    assert table.schema == relation.schema
    assert _sorted(table.column(0).to_pylist()) == _sorted(expected)


@pytest.mark.parametrize(("sql", "expected"), CASES[:3])
def test_every_materializer_sees_the_plan_schema(
    engine: chowder.Engine, sql: str, expected: list[object]
) -> None:
    t1 = T1  # noqa: F841 - Chowder resolves the caller's Arrow table by name
    relation = engine.sql(sql)
    batches = list(relation)
    assert all(batch.schema == relation.schema for batch in batches)
    assert _sorted([v for b in batches for v in b.column(0).to_pylist()]) == _sorted(expected)

    reader = pa.RecordBatchReader.from_stream(engine.sql(sql))
    streamed = reader.read_all()
    assert streamed.schema == relation.schema
    assert _sorted(streamed.column(0).to_pylist()) == _sorted(expected)

    pandas = pytest.importorskip("pandas")
    frame = engine.sql(sql).to_pandas()
    assert isinstance(frame, pandas.DataFrame) and len(frame) == len(expected)


def test_a_remote_located_engine_materializes_under_the_plan_schema(serve_flight, tmp_path) -> None:
    """A Flight-located engine still plans and executes SQL on the client: the server serves
    sources, leases and AI exchanges (``do_get`` is unimplemented), so results reach Python
    through the same stream seam the local engine uses."""
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    sql, expected = CASES[0]
    with chowder.Engine(location=serve_flight(server), cache_dir=str(tmp_path)) as engine:
        engine._session.register_memtable("t1", T1.to_reader())
        relation = engine.sql(sql)
        table = relation.to_arrow_table()
        assert table.schema == relation.schema
        assert _sorted(table.column(0).to_pylist()) == _sorted(expected)
        streamed = pa.RecordBatchReader.from_stream(engine.sql(sql)).read_all()
        assert streamed.schema == relation.schema
