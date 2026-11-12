"""Round-robin repartition stays a preserved DataFusion optimization, protected surgically.

chowder keeps `enable_round_robin_repartition` ON (a core DataFusion optimization — fanning a
single-partition source across cores) so analytical queries parallelize. Streaming invariants stay
protected WITHOUT a global disable:

- an in-memory `MemTable` KEEPS round-robin (pull-ahead is free): a non-equi `NestedLoopJoin` over a
  precomputed embedding table fans across cores instead of running single-partition;
- a streaming `PyGenExec` (`read_documents`) has eligible round-robin over all-streaming
chains/UNION wrappers stripped
  (`StripStreamingRepartitionRule`), because its pull-ahead reader would over-parse past a
  cooperative-close / dynamic-budget LIMIT short-circuit (the budget tests in `test_engine_df.py`
  cover the behavioral half; this pins the plan shape).
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from chowder._native import PyGenProvider
from chowder.ai_envelope import ModelProvenance

from tests.engine._mock_inference import BooleanResult, mock_backed_by


@pytest.fixture(autouse=True)
def _fixed_partition_count(monkeypatch):
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")


def _table_provider(rows: pa.Table, *, max_chunksize: int | None = None) -> PyGenProvider:
    """Expose an in-memory fixture as a lazy source, respecting projected columns."""

    def factory(hints):
        columns = hints.columns
        for batch in rows.to_batches(max_chunksize=max_chunksize):
            yield batch if columns is None else batch.select(columns)

    return PyGenProvider(rows.schema, factory)


class _Ask:
    def __init__(self, kw: str) -> None:
        self.kw = kw

    def batch(self, items: object) -> list[BooleanResult]:
        return [
            BooleanResult(answer=self.kw in (d or "").lower(), confidence=None, raw_token=None)
            for (_q, d) in list(items)  # type: ignore[arg-type]
        ]

    @property
    def provenance(self) -> ModelProvenance:
        return ModelProvenance(model="m", model_hash="h")


def test_round_robin_kept_over_in_memory_join() -> None:
    """An in-memory non-equi self-join keeps round-robin (fans the probe across cores)."""
    import chowder

    n, dim = 100_000, 8
    res = pa.table(  # noqa: F841 — captured by chowder.sql's frame scan, invisible to the linter
        {
            "title": pa.array([f"t{i}" for i in range(n)]),
            "v": pa.FixedSizeListArray.from_arrays(
                pa.array(np.zeros(n * dim, dtype="float32")), dim
            ),
        }
    )
    q = (
        "SELECT a.title, b.title FROM res a LEFT JOIN res b "
        "ON a.title != b.title AND sim(a.v, b.v) > 0.9 LIMIT 100"
    )
    assert "RoundRobinBatch" in chowder.sql(q).explain()


def test_round_robin_stripped_over_streaming_scan() -> None:
    """A conveyor over a streaming PyGenExec strips round-robin (streaming/budget preserved)."""
    rows = pa.table({"content": ["a firm", "nope", "yes firm"], "page": [0, 1, 2]})

    with mock_backed_by(_Ask("firm")) as engine:
        engine._session.register_table("docs", _table_provider(rows))
        plan = engine._session.physical_plan_string(
            "SELECT page FROM docs WHERE infer(content, 'q', BOOL)['output'] LIMIT 1"
        )
    assert "PyGenExec" in plan
    assert "RoundRobinBatch" not in plan


@pytest.mark.parametrize("nested", [False, True])
def test_union_streaming_projection_plan(nested: bool) -> None:
    """Projection/Unnest/Filter must not hide all-streaming UNION ALL branches."""
    rows = pa.table({"content": [["firm"]], "page": [0]})

    with mock_backed_by(_Ask("firm")) as engine:
        for name in ("a", "b", "c"):
            engine._session.register_table(name, _table_provider(rows))
        branches = "SELECT * FROM a UNION ALL SELECT * FROM b"
        if nested:
            branches = f"SELECT * FROM ({branches}) WHERE page >= 0 UNION ALL SELECT * FROM c"
        sql = (
            "SELECT page, infer(speech, 'q', BOOL) AS answer FROM "
            f"(SELECT page, unnest(content) AS speech FROM ({branches}))"
        )
        plan = engine._session.physical_plan_string(sql)
        assert "UnionExec" in plan, plan
        assert "AiProjectExec" in plan, plan
        assert "RoundRobinBatch" not in plan, plan
        result = engine.sql(sql).to_arrow_table()
        assert result.num_rows == (3 if nested else 2)


@pytest.mark.parametrize("limit", [None, 1])
@pytest.mark.parametrize("expression", ["infer(speech, 'q', BOOL)", "embed(speech)"])
@pytest.mark.parametrize(
    ("source_sql", "first_page"),
    [
        pytest.param("SELECT * FROM a UNION ALL SELECT * FROM b", 0, id="union"),
        pytest.param("SELECT * FROM a LIMIT 64", 0, id="inner-limit"),
        pytest.param("SELECT * FROM a OFFSET 1", 1, id="inner-offset"),
        pytest.param("SELECT * FROM a LIMIT 64 OFFSET 1", 1, id="inner-limit-offset"),
        pytest.param(
            "SELECT * FROM (SELECT * FROM a UNION ALL SELECT * FROM b) LIMIT 64",
            None,
            id="union-inner-limit",
        ),
        pytest.param(
            "SELECT * FROM (SELECT * FROM a UNION ALL SELECT * FROM b) OFFSET 1",
            None,
            id="union-inner-offset",
        ),
        pytest.param(
            "SELECT * FROM (SELECT * FROM a UNION ALL SELECT * FROM b) LIMIT 64 OFFSET 1",
            None,
            id="union-inner-limit-offset",
        ),
    ],
)
def test_first_ai_output_does_not_require_source_eof(
    limit: int | None, expression: str, source_sql: str, first_page: int | None
) -> None:
    """An unconsumed tail stays gated until after first AI output (no timing benchmark)."""
    import threading

    schema = pa.schema([("page", pa.int64()), ("content", pa.list_(pa.string()))])
    release = threading.Event()
    received = threading.Event()
    completed: list[str] = []
    started: list[str] = []
    errors: list[BaseException] = []
    output: list[pa.RecordBatch] = []

    def factory(name):
        def batches(hints):
            from chowder._cancel import is_cancelled

            started.append(name)
            for page in range(64):
                if page == 32:
                    while not release.wait(0.01):
                        if is_cancelled():
                            return
                batch = pa.record_batch([[page], [["firm"]]], schema=schema)
                yield batch if hints.columns is None else batch.select(hints.columns)
            completed.append(name)

        return batches

    with mock_backed_by(_Ask("firm")) as engine:
        for name in ("a", "b"):
            engine._session.register_table(name, PyGenProvider(schema, factory(name)))
        sql = (
            f"SELECT page, {expression} AS answer FROM "
            f"(SELECT page, unnest(content) AS speech FROM ({source_sql}))"
        )
        if limit is not None:
            sql += f" LIMIT {limit}"
        plan = engine._session.physical_plan_string(sql)
        assert "RoundRobinBatch" not in plan, plan
        if first_page is None:
            assert "CoalescePartitionsExec" in plan, plan
        reader = iter(engine.sql(sql))

        def consume():
            try:
                output.append(next(reader))
            except BaseException as exc:
                errors.append(exc)
            finally:
                received.set()

        worker = threading.Thread(target=consume, daemon=True)
        worker.start()
        try:
            assert received.wait(5), "first AI output waited for the gated source tail"
            assert not errors, errors
            assert output[0].num_rows > 0
            if first_page is not None:
                assert output[0]["page"][0].as_py() == first_page
            assert completed == [], "first output required a complete source"
            if limit is None and first_page is not None:
                assert started == ["a"], "ordered source drain eagerly started a later partition"
            # LIMIT may legally use an unordered merge, so either branch can start. Neither
            # path should need the gated tail, including when closing the consumer early.
            reader.close()
            assert completed == []
        finally:
            release.set()
            worker.join(5)
            reader.close()
        assert not worker.is_alive()
        # Closing/limiting this query must not poison another query on the same engine.
        assert engine.sql("SELECT 42 AS n").to_arrow_table()["n"].to_pylist() == [42]


def test_union_streaming_rows_and_explicit_order() -> None:
    rows = pa.table({"page": [2, 0, 1], "content": [["firm"], ["no"], ["firm"]]})

    with mock_backed_by(_Ask("firm")) as engine:
        for name in ("a", "b"):
            engine._session.register_table(name, _table_provider(rows, max_chunksize=1))
        sql = (
            "SELECT page, infer(speech, 'q', BOOL) AS answer FROM "
            "(SELECT page, unnest(content) AS speech FROM "
            "(SELECT * FROM a UNION ALL SELECT * FROM b))"
        )
        result = engine.sql(sql).to_arrow_table()
        assert result["page"].to_pylist() == [2, 0, 1, 2, 0, 1]
        assert [row["answer"]["output"] for row in result.to_pylist()] == [
            True,
            False,
            True,
            True,
            False,
            True,
        ]
        ordered = engine.sql(sql + " ORDER BY page LIMIT 4").to_arrow_table()
        assert ordered["page"].to_pylist() == [0, 0, 1, 1]
        # Traversing a limit in the safeguard must not remove its skip/fetch semantics.
        for clause, expected in (
            ("LIMIT 2", [2, 0]),
            ("OFFSET 1", [0, 1]),
            ("LIMIT 1 OFFSET 1", [0]),
        ):
            limited = (
                "SELECT page, infer(speech, 'q', BOOL) AS answer FROM "
                f"(SELECT page, unnest(content) AS speech FROM (SELECT * FROM a {clause}))"
            )
            result = engine.sql(limited).to_arrow_table()
            assert result["page"].to_pylist() == expected


@pytest.mark.parametrize("clause", ["", "LIMIT 64", "OFFSET 1", "LIMIT 64 OFFSET 1"])
def test_mixed_union_retains_round_robin(clause: str) -> None:
    rows = pa.table({"content": [["firm"]], "page": [0]})

    with mock_backed_by(_Ask("firm")) as engine:
        engine._session.register_table("a", _table_provider(rows))
        engine._session.register_memtable("b", rows.to_reader())
        plan = engine._session.physical_plan_string(
            "SELECT page, infer(speech, 'q', BOOL) AS answer FROM "
            "(SELECT page, unnest(content) AS speech FROM "
            f"(SELECT * FROM (SELECT * FROM a UNION ALL SELECT * FROM b) {clause}))"
        )
        assert "UnionExec" in plan, plan
        assert "RoundRobinBatch" in plan, plan


@pytest.mark.parametrize("expression", ["infer(speech, 'q', BOOL)", "embed(speech)"])
@pytest.mark.parametrize(
    ("clause", "expected_rows"),
    [("LIMIT 2", 2), ("OFFSET 1", 5), ("LIMIT 1 OFFSET 1", 1), ("OFFSET 6", 0)],
)
def test_inner_union_limit_preserves_row_count(expression: str, clause: str, expected_rows: int):
    """Keep the unordered partition merge and global skip/fetch, not a limit per branch."""
    rows = pa.table({"page": [0, 1, 2], "content": [["firm"], ["firm"], ["firm"]]})
    with mock_backed_by(_Ask("firm")) as engine:
        for name in ("a", "b"):
            engine._session.register_table(name, _table_provider(rows, max_chunksize=1))
        sql = (
            f"SELECT page, {expression} AS answer FROM "
            "(SELECT page, unnest(content) AS speech FROM "
            f"(SELECT * FROM (SELECT * FROM a UNION ALL SELECT * FROM b) {clause}))"
        )
        result = engine.sql(sql).to_arrow_table()
        assert result.num_rows == expected_rows


def test_streaming_union_aggregate_keeps_hash_distribution() -> None:
    import chowder

    rows = pa.table({"page": [0, 1, 0]})

    with chowder.Engine() as engine:
        for name in ("a", "b"):
            engine._session.register_table(name, _table_provider(rows, max_chunksize=1))
        sql = (
            "SELECT page, count(*) AS n FROM "
            "(SELECT * FROM a UNION ALL SELECT * FROM b) GROUP BY page"
        )
        plan = engine._session.physical_plan_string(sql)
        assert "RepartitionExec: partitioning=Hash" in plan, plan
        assert sorted(engine.sql(sql).to_arrow_table().to_pylist(), key=lambda r: r["page"]) == [
            {"page": 0, "n": 4},
            {"page": 1, "n": 2},
        ]
