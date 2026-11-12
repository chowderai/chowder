"""``chowder.Relation`` — the native output of the SQL surface.

Relation semantics: plans at the call, executes only through explicit consumption, re-runnable
(notebook-safe), inert schema display, materializing ``to_*`` converters, and Arrow C-stream
interop. See ``python/chowder/engine/_relation.py``.

The shared 6-row ``docs_table`` fixture lives in ``tests/engine/conftest.py``.
"""

from __future__ import annotations

import gc
import os
from collections.abc import Iterator

import chowder
import pyarrow as pa
import pytest
from chowder.runtime.artifact_reference import ResolvedArtifact

from tests.engine._mock_inference import mock_backed_by
from tests.engine.test_engine_df import _PDF_67P, KeywordAsk, _mini_parse_pipeline


def test_sql_returns_relation_with_plan_time_schema(docs_table: pa.Table) -> None:
    with mock_backed_by(KeywordAsk()) as engine:
        result = engine.sql("SELECT content, page FROM docs_table")
        assert isinstance(result, chowder.Relation)
        assert not hasattr(chowder, "Query" + "Result")
        assert result.schema.names == ["content", "page"]
        assert "FROM docs_table" in result.sql


def test_construction_plans_but_does_not_parse(tmp_path, monkeypatch) -> None:
    """sql() must surface plan errors immediately but run ZERO parse work —
    laziness is the architecture, the result object must not regress it."""
    from chowder.arrow._producer import document as prod

    exploded: dict[str, int] = {}
    monkeypatch.setattr(prod, "get_pipeline", lambda **_kw: _mini_parse_pipeline(exploded))
    with mock_backed_by(KeywordAsk(), cache_dir=str(tmp_path / "cache")) as engine:
        result = engine.sql(f"SELECT page_number FROM read_documents('{_PDF_67P}')")
        assert result.schema.names == ["page_number"]
        assert sum(exploded.values()) == 0, "constructing a result must not parse"
        del result


@pytest.mark.parametrize(
    ("query", "message"),
    [
        ("SELEC 1", "Expected: an SQL statement"),
        ("SELECT * FROM no_such_table", "table 'datafusion.public.no_such_table' not found"),
        ("SELECT CAST('x' AS INT) + 1", "Cannot cast string 'x'"),
    ],
    ids=["parsing", "logical-planning", "physical-optimization"],
)
def test_engine_sql_raises_normalized_planning_errors(query: str, message: str) -> None:
    with (
        chowder.Engine(progress=False) as engine,
        pytest.raises(chowder.SQLPlanningError, match=message) as caught,
    ):
        engine.sql(query)
    assert isinstance(caught.value, chowder.SQLError)
    assert isinstance(caught.value, RuntimeError)
    assert "sql failed:" not in str(caught.value)
    assert "ParserError" not in str(caught.value)


def test_lazy_query_failure_raises_normalized_execution_error() -> None:
    schema = pa.schema([("value", pa.int64())])

    def batches() -> Iterator[pa.RecordBatch]:
        yield pa.record_batch([[1]], schema=schema)
        raise ValueError("source exploded")

    reader = pa.RecordBatchReader.from_batches(schema, batches())  # noqa: F841 - autocaptured
    with chowder.Engine(progress=False) as engine:
        result = engine.sql("SELECT * FROM reader")
        with pytest.raises(chowder.SQLExecutionError, match="source exploded") as caught:
            result.to_arrow_table()

    assert isinstance(caught.value, chowder.SQLError)
    assert isinstance(caught.value, RuntimeError)
    assert "External error:" not in str(caught.value)
    assert "Execution error:" not in str(caught.value)


def test_arrow_kernel_failure_drops_arrow_variant_label() -> None:
    with chowder.Engine(progress=False) as engine:
        result = engine.sql("SELECT to_timestamp('nope')")
        with pytest.raises(chowder.SQLExecutionError, match="Error parsing timestamp") as caught:
            result.to_arrow_table()

    assert "Parser error:" not in str(caught.value)
    assert "Arrow error:" not in str(caught.value)


def test_arrow_c_stream_documents_its_text_only_error_boundary() -> None:
    schema = pa.schema([("value", pa.int64())])

    def batches() -> Iterator[pa.RecordBatch]:
        yield pa.record_batch([[1]], schema=schema)
        raise ValueError("C-stream source exploded")

    reader = pa.RecordBatchReader.from_batches(schema, batches())  # noqa: F841 - autocaptured
    with chowder.Engine(progress=False) as engine:
        result = engine.sql("SELECT * FROM reader")
        with pytest.raises(pa.ArrowInvalid, match="C-stream source exploded") as caught:
            pa.table(result)

    assert not isinstance(caught.value, chowder.SQLError)


def test_chowder_results_expose_one_explicit_arrow_materializer() -> None:
    assert hasattr(chowder.Relation, "to_arrow_table")
    assert hasattr(chowder.StatementResult, "to_arrow_table")
    assert not hasattr(chowder.Relation, "read_all")
    assert not hasattr(chowder.StatementResult, "read_all")


def test_rematerialization_is_equal_not_empty(docs_table: pa.Table) -> None:
    """The DuckDB-relation property: every materialization is an independent
    execution with equal results — never a silently-empty second read."""
    with mock_backed_by(KeywordAsk()) as engine:
        result = engine.sql("SELECT content, page FROM docs_table ORDER BY page")
        first = result.to_arrow_table()
        second = result.to_arrow_table()
        assert first.num_rows == 6
        assert first.equals(second)
        assert sum(b.num_rows for b in result) == 6
        assert pa.table(result).num_rows == 6


def test_same_engine_relation_composes_as_a_native_view() -> None:
    """A lazy Chowder result is a relation, not a nested Arrow-stream execution.

    Registering its DataFrame plan as a view keeps the outer query re-runnable and permits multiple
    scans in one plan; the old generic-capsule path panicked on Tokio's nested ``block_on`` before
    producing even the first row.
    """
    with chowder.Engine(progress=False) as engine:
        base = engine.sql(  # noqa: F841 - autocaptured by the derived query
            "SELECT * FROM (VALUES (1, 'a'), (2, 'b'), (3, 'c')) AS t(id, value)"
        )
        derived = engine.sql(
            "SELECT a.id, a.value FROM base a JOIN base b ON a.id = b.id "
            "WHERE b.id >= 2 ORDER BY a.id"
        )

        expected = pa.table({"id": [2, 3], "value": ["b", "c"]})
        assert derived.to_arrow_table().equals(expected)
        assert derived.to_arrow_table().equals(expected), "the composed result must re-run"
        assert "PyGenExec" not in derived.explain(), "Relation crossed the Arrow-stream seam"


def test_composed_relation_keeps_its_plan_time_capture() -> None:
    """Composition and reruns use one stable, already-bound logical plan.

    A later scope rebind affects queries planned afterward, never an existing Relation or a
    relation composed from it. This avoids reparsing SQL by name and mirrors DataFusion's native
    DataFrame semantics.
    """
    with chowder.Engine(progress=False) as engine:
        frame = pa.table({"value": [1]})
        inner = engine.sql("SELECT * FROM frame")  # noqa: F841 - captured below
        derived = engine.sql("SELECT count(*) AS n FROM inner")
        assert derived.to_arrow_table().column("n").to_pylist() == [1]
        middle = engine.sql("SELECT * FROM inner")  # noqa: F841 - transitive view layer
        stacked = engine.sql("SELECT count(*) AS n FROM middle")
        assert stacked.to_arrow_table().column("n").to_pylist() == [1]

        frame = pa.table({"value": [1, 2]})  # noqa: F841 - used by newly planned queries
        latest = engine.sql("SELECT * FROM frame")  # keep its registration lease alive

        sibling = engine.sql("SELECT count(*) AS n FROM inner")
        assert sibling.to_arrow_table().column("n").to_pylist() == [1]
        assert derived.to_arrow_table().column("n").to_pylist() == [1]
        assert stacked.to_arrow_table().column("n").to_pylist() == [1]
        assert latest.to_arrow_table().num_rows == 2


def test_self_referential_rebinding_does_not_compound_the_plan() -> None:
    """The iterative notebook idiom binds the old frame once, never recursively by name."""
    with chowder.Engine(progress=False) as engine:
        df = pa.table({"v": [1, 2, 3]})
        df = engine.sql("SELECT v * 2 AS v FROM df")  # noqa: F841 - captured by SQL
        out = engine.sql("SELECT v + 100 AS v FROM df ORDER BY v")

        expected = [102, 104, 106]
        assert out.to_arrow_table().column("v").to_pylist() == expected
        assert out.to_arrow_table().column("v").to_pylist() == expected
        assert out.to_arrow_table().column("v").to_pylist() == expected


def test_self_referential_rebinding_releases_relation_leases_on_gc() -> None:
    """A result identity lease must not keep the result's own lease finalizer alive."""
    import weakref

    with chowder.Engine(progress=False) as engine:

        def rebind_in_autocaptured_scope() -> tuple[
            chowder.Relation, weakref.ReferenceType[chowder.Relation]
        ]:
            # Python <=3.12 caches a dict snapshot when Engine.sql reads this frame's f_locals.
            # Let the inspected frame exit before testing ownership so that stale interpreter
            # bookkeeping cannot impersonate a Relation registration leak.
            df = pa.table({"v": [1, 2, 3]})
            df = engine.sql("SELECT v * 2 AS v FROM df")
            previous = weakref.ref(df)
            df = engine.sql("SELECT v + 1 AS v FROM df")
            return df, previous

        df, previous = rebind_in_autocaptured_scope()
        latest = weakref.ref(df)

        gc.collect()
        assert previous() is None
        assert df.to_arrow_table().column("v").to_pylist() == [3, 5, 7]

        del df
        gc.collect()

        assert latest() is None
        assert "df" not in engine._reg_leases
        with pytest.raises(RuntimeError, match=r"table .*df.* not found"):
            engine.sql("SELECT * FROM df")


def test_result_and_frame_capture_use_one_consistent_binding() -> None:
    """One statement retains the old base-view provider and newly captured frame provider
    under their respective already-bound references."""
    with chowder.Engine(progress=False) as engine:
        frame = pa.table({"value": [1]})
        base = engine.sql("SELECT * FROM frame")  # noqa: F841 - captured below
        frame = pa.table({"value": [1, 2]})  # noqa: F841 - separately captured below
        mixed = engine.sql(
            "SELECT (SELECT count(*) FROM base) AS b, (SELECT count(*) FROM frame) AS f"
        )

        expected = [{"b": 1, "f": 2}]
        assert mixed.to_arrow_table().to_pylist() == expected
        assert mixed.to_arrow_table().to_pylist() == expected


def test_outer_limit_pushes_through_relation_view() -> None:
    """Logical composition preserves streaming: an outer LIMIT must not drain the inner source."""
    from chowder._native import PyGenProvider

    schema = pa.schema([("i", pa.int64())])
    pulled: list[int] = []

    def factory(_hints: object) -> object:
        def batches():
            for i in range(100):
                pulled.append(i)
                yield pa.record_batch({"i": [i]}, schema=schema)

        return batches()

    with chowder.Engine(progress=False) as engine:
        engine._session.register_table("view_limit_source", PyGenProvider(schema, factory))
        base = engine.sql(  # noqa: F841 - autocaptured by the limited query
            "SELECT i FROM view_limit_source"
        )
        limited = engine.sql("SELECT i FROM base LIMIT 3")
        assert pulled == [], "constructing the composed plan executed its source"

        out = limited.to_arrow_table()
        assert out.column("i").to_pylist() == [0, 1, 2]
        assert len(pulled) < 100, f"outer LIMIT drained the inner source ({len(pulled)} rows)"


def test_infer_runs_over_composed_relation(docs_table: pa.Table) -> None:
    """Chowder's AI planner sees through the native view instead of losing the plan to Arrow."""
    with mock_backed_by(KeywordAsk("firm"), progress="json") as engine:
        base = engine.sql(  # noqa: F841 - autocaptured by the inference query
            "SELECT content, page FROM docs_table"
        )
        result = engine.sql(
            "SELECT infer(content, 'mentions firm?', BOOL) AS answer, page FROM base LIMIT 3"
        )
        assert "AiProjectExec" in result.explain()
        inferred = result.to_arrow_table()

        assert inferred.num_rows == 3
        assert inferred.schema.names == ["answer", "page"]

        projected = engine.sql("SELECT answer FROM result LIMIT 1")
        assert projected._used_counted, "infer inside a view disappeared from progress detection"
        assert projected.to_arrow_table().num_rows == 1


def test_counted_progress_detection_enters_subquery_composed_views() -> None:
    """A counted UDF below both a scalar subquery and a native view still enables monitoring."""
    with chowder.Engine(progress="json") as engine:
        base = engine.sql("SELECT tokens('hello world') AS n")  # noqa: F841 - captured below
        nested = engine.sql("SELECT (SELECT count(*) FROM base) AS n")

        assert nested._used_counted
        assert nested.to_arrow_table().column("n").to_pylist() == [1]


def test_result_composition_rejects_unsafe_lifecycles() -> None:
    """A logical plan cannot safely cross engines, and a closed result has no usable contract."""
    with chowder.Engine(progress=False) as left, chowder.Engine(progress=False) as right:
        inner = left.sql("SELECT 1 AS value")
        with pytest.raises(TypeError, match=r"different Engine.*materialize"):
            right.sql("SELECT * FROM inner")

        inner.close()
        with pytest.raises(TypeError, match=r"different Engine.*materialize"):
            right.sql("SELECT * FROM inner")
        with pytest.raises(RuntimeError, match=r"Relation.*closed"):
            left.sql("SELECT * FROM inner")


def test_closing_inner_does_not_break_an_already_planned_outer_result() -> None:
    """The outer plan owns its native provider arc independently of the inner Python handle."""
    with chowder.Engine(progress=False) as engine:
        inner = engine.sql("SELECT 1 AS value")
        outer = engine.sql("SELECT value + 1 AS value FROM inner")
        inner.close()

        assert outer.to_arrow_table().column("value").to_pylist() == [2]
        assert outer.to_arrow_table().column("value").to_pylist() == [2]


def test_explain_result_is_read_only_but_not_composable() -> None:
    """DataFusion requires EXPLAIN at the root; Chowder rejects nesting it at capture time."""
    with chowder.Engine(progress=False) as engine:
        explanation = engine.sql("EXPLAIN SELECT 1")
        assert explanation.to_arrow_table().num_rows > 0
        with pytest.raises(TypeError, match="not a composable relation"):
            engine.sql("SELECT * FROM explanation")


def test_side_effecting_statement_result_is_not_replayed_as_a_view(tmp_path) -> None:
    """View registration rejects statement plans before DataFusion can execute their side effect."""
    output = tmp_path / "copy-output"
    with chowder.Engine(progress=False) as engine:
        statement = engine.sql(f"COPY (SELECT 1 AS value) TO '{output}' STORED AS CSV")
        assert isinstance(statement, chowder.StatementResult)
        assert not output.exists(), "constructing the statement result must stay lazy"

        with pytest.raises(TypeError, match="not a read-only Relation"):
            engine.sql("SELECT * FROM statement")
        assert not output.exists(), "relation composition replayed a side-effecting statement"


def test_statement_result_is_single_use_and_explain_never_replays_it() -> None:
    """A statement's pending run is consumable once; no introspection or rerun reparses its SQL."""
    with chowder.Engine(progress=False) as engine:
        statement = engine.sql("CREATE TABLE single_use_statement AS SELECT 1 AS value")

        assert isinstance(statement, chowder.StatementResult)
        with pytest.raises(RuntimeError, match=r"cannot explain a StatementResult"):
            statement.explain()
        rows = engine.sql("SELECT count(*) AS n FROM single_use_statement").to_arrow_table()
        assert rows.column("n").to_pylist() == [1], "explain replayed the CTAS side effect"

        statement.to_arrow_table()
        with pytest.raises(RuntimeError, match=r"StatementResult is single-use"):
            statement.to_arrow_table()
        rows = engine.sql("SELECT count(*) AS n FROM single_use_statement").to_arrow_table()
        assert rows.column("n").to_pylist() == [1], "statement rematerialization replayed the CTAS"


def test_reentrant_arrow_wrapper_returns_an_error_instead_of_panicking() -> None:
    """Third-party capsule callbacks can re-enter Chowder; the sync bridge must fail normally."""

    class ReentrantCapsule:
        def __init__(self, result: chowder.Relation) -> None:
            self.result = result

        def __arrow_c_stream__(self, requested_schema: object = None) -> object:
            # Materialization exercises the nested sql() rejection *and* the reclaim-generators
            # finally path that formerly called Runtime::block_on and turned it into a
            # PanicException.
            return self.result.to_arrow_table().__arrow_c_stream__(requested_schema)

    with chowder.Engine(progress=False) as engine:
        inner = engine.sql("SELECT 1 AS value")
        wrapped = ReentrantCapsule(inner)  # noqa: F841 - autocaptured by name
        outer = engine.sql("SELECT * FROM wrapped")

        # PyO3's PanicException inherits BaseException rather than Exception, so this assertion also
        # proves the runtime guard did not let a Tokio panic cross the Python boundary.
        with pytest.raises(Exception, match="inside a Tokio runtime worker"):
            outer.to_arrow_table()


def test_reentrant_explain_returns_an_error_instead_of_panicking() -> None:
    """Plan inspection uses the same explicit synchronous-runtime boundary as execution."""

    class ExplainingCapsule:
        def __init__(self, result: chowder.Relation) -> None:
            self.result = result

        def __arrow_c_stream__(self, requested_schema: object = None) -> object:
            self.result.explain()
            return pa.table({"value": [1]}).__arrow_c_stream__(requested_schema)

    with chowder.Engine(progress=False) as engine:
        inner = engine.sql("SELECT 1 AS value")
        wrapped = ExplainingCapsule(inner)  # noqa: F841 - autocaptured by name
        outer = engine.sql("SELECT * FROM wrapped")

        with pytest.raises(Exception, match="inside a Tokio runtime worker"):
            outer.to_arrow_table()


def test_one_shot_reader_input_raises_clearly_on_second_run(docs_table: pa.Table) -> None:
    """An in-scope one-shot reader (auto-captured by name) cannot re-run: the
    second materialization must raise the clear one-shot error, not return
    silently-empty rows (the regression the one-shot guard prevents). The
    repr must not spend the single run."""
    with mock_backed_by(KeywordAsk("firm")) as engine:
        reader = docs_table.to_reader()  # noqa: F841 — captured by name
        result = engine.sql("SELECT content FROM reader")
        assert "An executable query plan." in repr(result)
        assert result.to_arrow_table().num_rows == 6
        with pytest.raises(Exception, match="one-shot"):
            result.to_arrow_table()


def test_temp_registrations_survive_reruns_and_release_on_close(docs_table: pa.Table) -> None:
    """Auto-captured scope tables stay registered for the RESULT's lifetime
    (reruns retain the already-bound provider in the Relation plan), and close() releases them; a
    later query
    re-captures cleanly."""
    with mock_backed_by(KeywordAsk()) as engine:
        result = engine.sql("SELECT count(*) AS n FROM docs_table")
        assert result.to_arrow_table().column("n").to_pylist() == [6]
        assert result.to_arrow_table().column("n").to_pylist() == [6]
        result.close()
        gc.collect()
        again = engine.sql("SELECT count(*) AS n FROM docs_table")
        assert again.to_arrow_table().column("n").to_pylist() == [6]


def test_two_live_results_share_one_scope_capture(docs_table: pa.Table) -> None:
    """The headline notebook pattern: two cells querying the same in-scope
    frame while both results are alive. Registrations are leased — the
    second query must NOT fail with 'table already exists', and closing one
    result must not break the other's re-runs."""
    with mock_backed_by(KeywordAsk()) as engine:
        r1 = engine.sql("SELECT count(*) AS n FROM docs_table")
        r2 = engine.sql("SELECT max(page) AS mx FROM docs_table")
        assert r1.to_arrow_table().column("n").to_pylist() == [6]
        assert r2.to_arrow_table().column("mx").to_pylist() == [5]
        r1.close()
        gc.collect()
        assert r2.to_arrow_table().column("mx").to_pylist() == [5]
        r2.close()
        gc.collect()
        again = engine.sql("SELECT count(*) AS n FROM docs_table")
        assert again.to_arrow_table().column("n").to_pylist() == [6]


def test_interrupted_result_registration_releases_its_input_lease_once(
    docs_table: pa.Table,
) -> None:
    """Failure after finalizer registration cannot spend a sibling Relation's shared lease."""

    class InterruptingResults:
        def add(self, _result: object) -> None:
            raise KeyboardInterrupt

    with chowder.Engine(progress=False) as engine:
        retained = engine.sql("SELECT * FROM docs_table")
        assert engine._reg_leases["docs_table"][0] == 1
        real_results = engine._results
        engine._results = InterruptingResults()  # type: ignore[assignment]
        try:
            with pytest.raises(KeyboardInterrupt):
                engine.sql("SELECT * FROM docs_table")
        finally:
            engine._results = real_results

        gc.collect()
        assert engine._reg_leases["docs_table"][0] == 1
        assert retained.to_arrow_table().num_rows == docs_table.num_rows


def test_rebound_scope_name_affects_only_new_plans(docs_table: pa.Table) -> None:
    """A name rebound to a DIFFERENT object between queries: the catalog
    holds the newest capture (one name = one registration), so the new
    result sees the new value while the older result retains its plan-time provider."""
    with mock_backed_by(KeywordAsk()) as engine:
        frame = pa.table({"v": [1, 2, 3]})
        r1 = engine.sql("SELECT count(*) AS n FROM frame")
        assert r1.to_arrow_table().column("n").to_pylist() == [3]
        frame = pa.table({"v": [1, 2, 3, 4, 5]})  # rebind  # noqa: F841
        r2 = engine.sql("SELECT count(*) AS n FROM frame")
        assert r2.to_arrow_table().column("n").to_pylist() == [5]
        assert r1.to_arrow_table().column("n").to_pylist() == [3]


def test_closed_result_explain_never_rebinds_its_sql_name() -> None:
    with chowder.Engine(progress=False) as engine:
        frame = pa.table({"v": [1]})
        result = engine.sql("SELECT * FROM frame")
        result.close()

        frame = pa.table({"v": [2, 3]})  # noqa: F841 - captured by the newly planned query
        latest = engine.sql("SELECT * FROM frame")
        assert latest.to_arrow_table().column("v").to_pylist() == [2, 3]
        with pytest.raises(RuntimeError, match="Relation is closed"):
            result.explain()


def test_closed_result_raises_on_execution() -> None:
    """close() is terminal: further executions raise the clear closed error
    (never a silent re-execution or an opaque planner error), while the
    repr reports that its execution actions are unavailable."""
    with chowder.Engine(progress=False) as engine:
        result = engine.sql("SELECT 1 AS value")
        result.close()
        with pytest.raises(RuntimeError, match="closed"):
            result.to_arrow_table()
        with pytest.raises(RuntimeError, match="closed"):
            result.explain()
        assert repr(result) == ("chowder.Relation (closed)\n\nSchema:\n    value BIGINT")


def test_closed_engine_raises_cleanly_on_rerun(docs_table: pa.Table) -> None:
    """Every execution routes through the engine's one seam, so a re-run on
    a closed ENGINE raises the engine-closed error instead of running a
    parse on a torn-down backend."""
    engine = chowder.Engine()
    result = engine.sql("SELECT content FROM docs_table")
    assert result.to_arrow_table().num_rows == 6
    engine.close()
    for operation in (result.to_arrow_table, result.explain):
        with pytest.raises(RuntimeError, match="this chowder Engine has been closed"):
            operation()
    text = repr(result)
    assert text.startswith("chowder.Relation (closed)\n\nSchema:\n")
    assert "Execute:" not in text and "Explain:" not in text


def test_closed_engine_raises_on_the_unconsumed_pending_stream(docs_table: pa.Table) -> None:
    """The PENDING (construction-time) stream is bounded by the engine's lifetime too.

    `test_closed_engine_raises_cleanly_on_rerun` above covers the RE-RUN path, which always went
    through the engine seam. The pending branch did not: a result built before `close()` and drained
    after it kept a suspended producer generator alive past `close()`'s `reclaim_generators()` (so
    teardown waited on GC), and an AI query surfaced "model manager is closed" from a layer
    that cannot explain why. A result borrows the engine's resources, so the engine bounds it."""
    engine = chowder.Engine(progress=False)
    result = engine.sql("SELECT content FROM docs_table")
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        result.to_arrow_table()


def test_close_releases_the_engines_temp_registrations(docs_table: pa.Table) -> None:
    """`close()` means "I have let go of everything I was holding" — including the temp input
    registrations, which capture the USER's frames (an auto-captured DataFrame / reader) and
    otherwise stayed in the session catalog until the Engine itself was collected."""
    engine = chowder.Engine(progress=False)
    result = engine.sql("SELECT content FROM docs_table")
    assert engine._reg_leases, "the in-scope table was auto-captured"
    engine.close()
    assert not engine._reg_leases, "close() must drop the leases it held"
    # The result's own finalizer releasing an already-dropped lease is a no-op, not an error.
    result.close()


@pytest.mark.parametrize("consume", [False, True], ids=["pending", "consumed"])
def test_engine_close_releases_live_result_plans_and_python_sources(consume: bool) -> None:
    """Engine.close is the final safe reclamation point for every outstanding result.

    A consumed read-only result retains its bound plan for reruns; a pending result also owns its
    physical stream. Both can hold a PyGenProvider whose factory closes over the original Python
    source. Shutdown must close those results before deregistration and native reclamation so the
    source is released deterministically even while the invalid result handle remains reachable.
    """
    import weakref

    class Capsule:
        def __arrow_c_stream__(self, requested_schema: object = None) -> object:
            return pa.table({"value": [1]}).__arrow_c_stream__(requested_schema)

    engine = chowder.Engine(progress=False)
    try:

        def bind_in_autocaptured_scope() -> tuple[chowder.Relation, weakref.ReferenceType[Capsule]]:
            # Keep the Python <=3.12 f_locals snapshot inside this helper. Once its frame exits,
            # only the bound Relation plan/provider may retain the source under test.
            source = Capsule()
            source_ref = weakref.ref(source)
            result = engine.sql("SELECT * FROM source")
            if consume:
                assert result.to_arrow_table().column("value").to_pylist() == [1]
            return result, source_ref

        result, source_ref = bind_in_autocaptured_scope()
        gc.collect()
        assert source_ref() is not None, "the live result must own its bound input before shutdown"

        engine.close()
        gc.collect()
        assert result._closed and result._plan is None and result._pending is None
        assert not engine._results and not engine._reg_leases
        assert source_ref() is None, "Engine.close left a Python source behind its final reclaim"
    finally:
        engine.close()


def test_engine_close_reaches_host_teardown_after_one_result_close_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cleanup anomaly in one result cannot strand the engine's process-owning host."""

    class HostSpy:
        closed = False

        def close(self) -> None:
            self.closed = True

    engine = chowder.Engine(progress=False)
    try:
        result = engine.sql("SELECT 1 AS value")
        assert engine._host is not None
        engine._host.close()  # safely release the real host before replacing this test seam
        host = HostSpy()
        engine._host = host

        def fail_close() -> None:
            raise RuntimeError("simulated result cleanup failure")

        monkeypatch.setattr(result, "close", fail_close)
        engine.close()
        assert engine._closed and host.closed
    finally:
        engine.close()


def test_relation_repr_is_exact_schema_guidance_and_never_executes(monkeypatch) -> None:
    complex_table = pa.table(  # noqa: F841 - captured by SQL
        {
            "customer id": pa.array([1], type=pa.int64()),
            "select": pa.array(["yes"], type=pa.string()),
            "embedding": pa.array([[0.1, 0.2, 0.3]], type=pa.list_(pa.float32(), 3)),
            "inference": pa.array(
                [{"output": True, "confidence": 0.9}],
                type=pa.struct(
                    [pa.field("output", pa.bool_()), pa.field("confidence", pa.float32())]
                ),
            ),
        }
    )
    with chowder.Engine(progress=False) as engine:
        result = engine.sql("SELECT * FROM complex_table")

        def fail_execute(*_args, **_kwargs):
            raise AssertionError("display executed the relation")

        monkeypatch.setattr(engine, "_execute_plan", fail_execute)
        text = repr(result)
        html = result._repr_html_()
        bundle = result._repr_mimebundle_()

    assert text == (
        "chowder.Relation\n\n"
        "An executable query plan.\n\n"
        "Schema:\n"
        '    "customer id" BIGINT\n'
        '    "select" VARCHAR\n'
        "    embedding FLOAT[3]\n"
        "    inference STRUCT<\n"
        "        output BOOLEAN,\n"
        "        confidence FLOAT\n"
        "    >\n\n"
        "Execute:\n"
        "    for batch in relation: ...  # stream Arrow RecordBatches\n"
        "    relation.to_arrow_table()   # materialize Arrow Table\n"
        "    relation.to_polars()        # materialize Polars DataFrame\n"
        "    relation.to_pandas()        # materialize Pandas DataFrame\n\n"
        "Explain:\n"
        "    relation.explain()"
    )
    assert "&quot;customer id&quot; BIGINT" in html
    assert bundle == {"text/plain": text, "text/html": html}


def test_displayed_identifiers_are_safe_and_selectable_sql() -> None:
    ordinary_names = [
        "id",
        "name",
        "value",
        "type",
        "key",
        "text",
        "path",
        "source",
        "count",
        "date",
        "time",
        "timestamp",
        "status",
        "url",
        "file",
        "error",
        "output",
        "metadata",
    ]
    unsafe_names = [
        "null",
        "true",
        "not",
        "exists",
        "current_date",
        "interval",
        "all",
        "distinct",
        "struct",
        "trim",
        "current_timestamp",
        "select",
        "limit",
        "order",
        "where",
        "a$b",
    ]
    names = ordinary_names + unsafe_names
    source = pa.table({name: [index] for index, name in enumerate(names)})  # noqa: F841
    with chowder.Engine(progress=False) as engine:
        result = engine.sql("SELECT * FROM source")
        displayed = [identifier for identifier, _data_type in result._display_schema]
        selected = engine.sql(f"SELECT {', '.join(displayed)} FROM source").to_arrow_table()

    assert displayed == ordinary_names + [f'"{name}"' for name in unsafe_names]
    assert selected.schema.names == names
    assert selected.to_pylist() == [{name: index for index, name in enumerate(names)}]


def test_control_character_identifier_is_visible_without_breaking_schema_layout() -> None:
    source = pa.table({"line\nbreak": [1]})  # noqa: F841
    with chowder.Engine(progress=False) as engine:
        result = engine.sql("SELECT * FROM source")

    assert result.schema.names == ["line\nbreak"]
    assert result._display_schema == ((r'"line\nbreak"', "BIGINT"),)
    assert r'    "line\nbreak" BIGINT' in repr(result)


def test_inference_relation_display_uses_the_real_envelope_without_model_work(capsys) -> None:
    with chowder.Engine(progress="json") as engine:
        result = engine.sql("SELECT infer('passage', 'question?', BOOLEAN) AS inference")
        text = repr(result)
        assert engine._host._total_in_use() == 0
        assert engine._host.resident_models() == []

    assert result._display_schema == (
        (
            "inference",
            "STRUCT<\n"
            "    output BOOLEAN,\n"
            "    confidence FLOAT,\n"
            "    error VARCHAR,\n"
            "    input_tokens BIGINT,\n"
            "    input_ms DOUBLE,\n"
            "    output_tokens BIGINT,\n"
            "    output_ms DOUBLE,\n"
            "    model VARCHAR,\n"
            "    model_id VARCHAR,\n"
            "    probabilities STRUCT<\n"
            '        "true" FLOAT,\n'
            '        "false" FLOAT,\n'
            "        unknown FLOAT\n"
            "    >\n"
            ">",
        ),
    )
    assert "        output BOOLEAN," in text and "        model_id VARCHAR" in text
    assert capsys.readouterr().err == "", "display emitted progress without an execution"


def test_embedding_relation_display_preserves_the_plan_time_fixed_width(
    tmp_path, monkeypatch
) -> None:
    import chowder.llm.models.embed as embed_mod

    from tests.engine._mock_inference import write_minimal_gguf

    model = tmp_path / "embed.gguf"
    write_minimal_gguf(model, embedding_length=384)
    monkeypatch.setattr(
        embed_mod, "_resolve_qwen3_vl_resource", lambda *, projector: ResolvedArtifact.local(model)
    )
    with chowder.Engine(progress=False) as engine:
        result = engine.sql("SELECT embed('passage') AS embedding")
        assert "output FLOAT[384]" in repr(result)
        assert engine._host._total_in_use() == 0
        assert engine._host.resident_models() == []


def test_repeated_display_is_inert_before_and_after_execution(
    docs_table: pa.Table, monkeypatch
) -> None:
    with mock_backed_by(KeywordAsk()) as engine:
        result = engine.sql("SELECT content, page FROM docs_table")
        pending = result._pending
        calls = 0
        real_execute_plan = engine._execute_plan

        def counting(*args, **kwargs):
            nonlocal calls
            calls += 1
            return real_execute_plan(*args, **kwargs)

        monkeypatch.setattr(engine, "_execute_plan", counting)
        assert repr(result) == repr(result)
        assert result._repr_mimebundle_() == result._repr_mimebundle_()
        assert result._pending is pending and calls == 0

        assert result.to_arrow_table().num_rows == 6
        assert repr(result) == repr(result)
        assert calls == 0, "display after execution started an independent rerun"


def test_relation_iteration_is_re_runnable_but_relation_is_not_an_iterator() -> None:
    with chowder.Engine(progress=False) as engine:
        result = engine.sql("SELECT * FROM (VALUES (1), (2)) AS t(value)")
        with pytest.raises(TypeError):
            next(result)  # type: ignore[call-overload]
        assert next(iter(result)).column("value").to_pylist() == [1, 2]
        assert next(iter(result)).column("value").to_pylist() == [1, 2]


def test_describe_and_relation_display_share_canonical_type_strings() -> None:
    source = pa.table(  # noqa: F841 - captured by SQL
        {
            "id": pa.array([1], type=pa.int64()),
            "active": pa.array([True], type=pa.bool_()),
            "embedding": pa.array([[1.0, 2.0]], type=pa.list_(pa.float32(), 2)),
            "payload": pa.array(
                [{"answer": "yes", "score": 0.5}],
                type=pa.struct([pa.field("answer", pa.string()), pa.field("score", pa.float64())]),
            ),
        }
    )
    with chowder.Engine(progress=False) as engine:
        result = engine.sql("SELECT * FROM source")
        described = engine.sql("DESCRIBE SELECT * FROM source").to_arrow_table().to_pylist()

    assert [row["column_name"] for row in described] == result.schema.names
    assert [row["data_type"] for row in described] == [
        kind for _name, kind in result._display_schema
    ]
    assert [row["is_nullable"] for row in described] == ["YES"] * len(described)


def test_described_arrow_extensions_are_valid_chowder_cast_targets() -> None:
    source = pa.Table.from_arrays(  # noqa: F841 - captured by SQL
        [
            pa.array([], type=pa.uint8()),
            pa.array([], type=pa.duration("ms")),
            pa.array([], type=pa.timestamp("us", tz="America/New_York")),
            pa.array([], type=pa.list_(pa.float32(), 3)),
            pa.array([], type=pa.map_(pa.string(), pa.int64())),
        ],
        names=["unsigned", "elapsed", "recorded_at", "embedding", "attributes"],
    )
    with chowder.Engine(progress=False) as engine:
        displayed = engine.sql("SELECT * FROM source")._display_schema
        for _name, data_type in displayed:
            cast = engine.sql(f"SELECT CAST(NULL AS {data_type}) AS value")
            assert cast._display_schema[0][1] == data_type


def test_statement_result_repr_is_inert_and_distinct(tmp_path) -> None:
    output = tmp_path / "statement-output"
    with chowder.Engine(progress=False) as engine:
        statement = engine.sql(f"COPY (SELECT 1) TO '{output}' STORED AS CSV")
        assert isinstance(statement, chowder.StatementResult)
        assert not isinstance(statement, chowder.Relation)
        assert repr(statement).startswith("chowder.StatementResult (single-use)")
        assert not output.exists()
        statement.to_arrow_table()
        assert output.exists()


@pytest.mark.parametrize(
    "statement",
    [
        "SET datafusion.execution.batch_size = 1024",
        "RESET datafusion.execution.batch_size",
    ],
)
def test_session_commands_return_single_use_statement_results(statement: str) -> None:
    """SET/RESET mutate session state once; they must never masquerade as Relations."""
    with chowder.Engine(progress=False) as engine:
        result = engine.sql(statement)
        assert isinstance(result, chowder.StatementResult)
        assert not isinstance(result, chowder.Relation)


def test_closed_statement_result_never_advises_repeating_the_statement() -> None:
    with chowder.Engine(progress=False) as engine:
        result = engine.sql("SET datafusion.execution.batch_size = 1024")
        result.close()
        with pytest.raises(RuntimeError, match="already executed and cannot be re-read"):
            result.to_arrow_table()


def test_explain_shows_the_ai_operator(docs_table: pa.Table) -> None:
    with mock_backed_by(KeywordAsk("firm")) as engine:
        result = engine.sql(
            "SELECT content FROM docs_table WHERE infer(content, 'q?', BOOL)['output'] LIMIT 2"
        )
        plan = result.explain()
        assert "AiFilterExec" in plan


def test_to_polars(docs_table: pa.Table) -> None:
    import polars as pl

    with mock_backed_by(KeywordAsk()) as engine:
        df = engine.sql("SELECT content, page FROM docs_table").to_polars()
        assert isinstance(df, pl.DataFrame) and df.height == 6


def test_to_polars_empty_result_keeps_schema(docs_table: pa.Table) -> None:
    """An empty result materializes as a 0-row polars frame WITH its columns, not a crash. The
    reader carries its schema even with zero batches; regression — ``from_arrow`` over a drained
    reader had no batch to infer from and raised "Must pass schema" (the symptom a remote read with
    no matching keys / a swallowed fetch error produced)."""
    import polars as pl

    with mock_backed_by(KeywordAsk()) as engine:
        df = engine.sql("SELECT content, page FROM docs_table WHERE page < 0").to_polars()
        assert isinstance(df, pl.DataFrame)
        assert df.height == 0
        assert df.columns == ["content", "page"]


def test_to_pandas(docs_table: pa.Table) -> None:
    import pandas as pd

    with mock_backed_by(KeywordAsk()) as engine:
        df = engine.sql("SELECT content, page FROM docs_table").to_pandas()
        assert isinstance(df, pd.DataFrame) and len(df) == 6


def test_read_documents_method_returns_relation(tmp_path, monkeypatch) -> None:
    from chowder.arrow._producer import document as prod

    exploded: dict[str, int] = {}
    monkeypatch.setattr(prod, "get_pipeline", lambda **_kw: _mini_parse_pipeline(exploded))
    pattern = os.path.join(os.path.dirname(_PDF_67P), "*.pdf")
    with mock_backed_by(KeywordAsk(), cache_dir=str(tmp_path / "cache")) as engine:
        result = engine.read_documents(pattern)
        assert isinstance(result, chowder.Relation)
        result.close()
