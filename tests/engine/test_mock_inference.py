"""Hermetic native inference tests using the deterministic mock server.

The mock drives real Rust operators and checks KeywordAsk-equivalent results
without a GPU, Hugging Face model, or llama-server process.
"""

from __future__ import annotations

import json

import chowder
import pyarrow as pa
import pytest
from _mock_inference import mock_inference
from chowder._progress._native import decode_counts

_DOCS = pa.table(
    {
        "content": ["a consulting firm", "nope", "another firm", "x", "the firm", "y"],
        "page": list(range(6)),
    }
)


def _register(engine: chowder.Engine, table: pa.Table) -> None:
    from chowder._native import PyGenProvider

    def factory(hints) -> object:
        columns = hints.columns
        for b in table.to_batches():
            yield b if columns is None else b.select(columns)

    engine._session.register_table("docs", PyGenProvider(table.schema, factory))


def _rows(snap: dict[str, list[int]], fn: str) -> int:
    """Rows across every call site of ``fn`` in the versioned native progress snapshot."""
    return sum(decode_counts(counts).rows for label, counts in snap.items() if label.startswith(fn))


def test_projection_progress_reuses_exact_memtable_row_count(capsys) -> None:
    with mock_inference(keyword="firm"), chowder.Engine(progress="json") as engine:
        engine._session.register_memtable("docs", _DOCS)
        out = engine.sql("SELECT infer(content, 'q?', BOOL) FROM docs").to_arrow_table()

    assert out.num_rows == 6
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    infer = [event for event in events if event["kind"] == "infer"]
    assert infer and all(event["total"] == 6 for event in infer)


def test_mock_drives_real_conveyor_replicating_keyword_ask() -> None:
    with mock_inference(keyword="firm") as mock, chowder.Engine() as engine:
        _register(engine, _DOCS)
        query = (
            "SELECT page FROM docs "
            "WHERE infer(content, 'mentions a firm?', BOOL)['output'] ORDER BY page"
        )
        assert "AiFilterExec" in engine._session.physical_plan_string(query)
        pages = engine.sql(query).to_arrow_table().column("page").to_pylist()
    assert pages == [0, 2, 4]
    assert mock.requests == 6


def test_mock_limit_short_circuits_inference() -> None:
    with mock_inference(keyword="firm") as mock, chowder.Engine() as engine:
        _register(engine, _DOCS)
        out = engine.sql(
            "SELECT page FROM docs WHERE infer(content, 'q?', BOOL)['output'] LIMIT 1"
        ).to_arrow_table()
    assert out.num_rows == 1
    assert mock.requests == 1, f"LIMIT 1 ran {mock.requests} inferences — expected 1"


def test_udf_progress_counts_classified_rows() -> None:
    """The execution-scoped inference counter (the progress monitor polls it) rises as infer
    rows are classified — through the REAL conveyor, GIL-free (no per-row Python callback). A full
    scan of the 6-row corpus classifies all 6; embed stays 0."""
    with mock_inference(keyword="firm") as mock, chowder.Engine(progress="json") as engine:
        _register(engine, _DOCS)
        result = engine.sql("SELECT page FROM docs WHERE infer(content, 'q?', BOOL)['output']")
        execution = result._pending_execution
        assert execution is not None
        snap0 = execution.udf_progress_snapshot()
        assert _rows(snap0, "infer") == 0 and _rows(snap0, "embed") == 0
        result.to_arrow_table()
        snap = execution.udf_progress_snapshot()
        boolean, embed = _rows(snap, "infer"), _rows(snap, "embed")
    assert boolean == 6, f"all 6 rows classified → boolean count 6, got {boolean}"
    assert embed == 0
    assert mock.requests == 6


def test_udf_progress_respects_limit_short_circuit() -> None:
    """The counter never counts phantom work past a LIMIT — `LIMIT 1` classifies exactly one row."""
    with mock_inference(keyword="firm") as mock, chowder.Engine(progress="json") as engine:
        _register(engine, _DOCS)
        result = engine.sql(
            "SELECT page FROM docs WHERE infer(content, 'q?', BOOL)['output'] LIMIT 1"
        )
        execution = result._pending_execution
        assert execution is not None
        result.to_arrow_table()
        boolean = _rows(execution.udf_progress_snapshot(), "infer")
    assert boolean == 1 and mock.requests == 1


def test_disabled_progress_creates_no_native_ai_telemetry() -> None:
    """Off means no plan classification flag and no per-row native progress state."""
    with mock_inference(keyword="firm") as mock, chowder.Engine(progress=False) as engine:
        _register(engine, _DOCS)
        result = engine.sql("SELECT page FROM docs WHERE infer(content, 'q?', BOOL)['output']")
        execution = result._pending_execution
        assert execution is not None
        assert result._used_counted is False
        result.to_arrow_table()
        assert execution.udf_progress_snapshot() == {}

    assert mock.requests == 6


def test_used_counted_flag_gates_monitor_in_every_position() -> None:
    """The monitor gate: a query is flagged ``used_counted`` iff it calls a counted GIL-free UDF
    (`infer`/`embed`/`tokenize`/`tokens`) ANYWHERE. The flag is read off the already-built logical
    plan (no
    re-plan), so it catches the bare-UDF positions (ORDER BY) a plan-OPERATOR check would miss —
    that robustness is the reason we walk expressions. No mock needed: planning resolves the UDF but
    runs no inference."""
    with chowder.Engine(progress="json") as engine:
        _register(engine, _DOCS)

        def used_counted(sql: str) -> bool:
            return engine.sql(sql)._used_counted

        assert used_counted("SELECT page FROM docs WHERE infer(content, 'q', BOOL)['output']")
        assert used_counted("SELECT infer(content, 'q', BOOL) AS h FROM docs")
        assert used_counted("SELECT page FROM docs ORDER BY infer(content, 'q', BOOL)['output']")
        assert used_counted("SELECT tokens(content) AS n FROM docs")
        assert used_counted("SELECT page FROM docs WHERE page > 1") is False


def test_progress_json_reports_boolean_phase(capsys) -> None:
    """End-to-end: the AI monitor polls the counter during the drain and drives the unified
    reporter, so JSON progress gets `infer` phase events (unit `row`) — all 6."""
    with (
        mock_inference(keyword="firm"),
        chowder.Engine(progress="json") as engine,
    ):
        _register(engine, _DOCS)
        engine.sql(
            "SELECT page FROM docs WHERE infer(content, 'q?', BOOL)['output']"
        ).to_arrow_table()
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    boolean = [e for e in events if e["kind"] == "infer" and e["event"] == "finished"]
    assert boolean, "the AI monitor should report infer progress"
    assert boolean[-1]["completed"] == 6 and boolean[-1]["unit"] == "row"
    assert "model_inputs" not in boolean[-1]["metrics"]
    assert boolean[-1]["metrics"]["input_tokens"] == 60
    assert boolean[-1]["metrics"]["input_token_observations"] == 6
    assert boolean[-1]["metrics"]["output_tokens"] == 6
    assert boolean[-1]["metrics"]["output_token_observations"] == 6
    preparation = [e for e in events if e["kind"] == "model_prepare" and e["event"] == "finished"]
    assert preparation and preparation[-1]["metrics"]["models_prepared"] == 1
    assert events[-1]["kind"] == "query" and events[-1]["event"] == "finished"


def test_progress_json_reports_authoritative_embedding_tokens(capsys) -> None:
    table = pa.table({"content": ["alpha", "beta"]})
    with mock_inference(), chowder.Engine(progress="json") as engine:
        _register(engine, table)
        engine.sql("SELECT embed(content)['output'] FROM docs").to_arrow_table()

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    embed = [e for e in events if e["kind"] == "embed" and e["event"] == "finished"]
    assert embed and embed[-1]["completed"] == 2
    assert embed[-1]["metrics"]["input_tokens"] == 14
    assert embed[-1]["metrics"]["input_token_observations"] == 2


def test_progress_json_omits_embedding_tokens_without_endpoint_usage(capsys) -> None:
    from _mock_inference import _StubBackedServer, mock_backed_by

    table = pa.table({"content": ["alpha", "beta"]})
    with mock_backed_by(server=_StubBackedServer(embed_usage=None), progress="json") as engine:
        _register(engine, table)
        engine.sql("SELECT embed(content)['output'] FROM docs").to_arrow_table()

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    embed = [e for e in events if e["kind"] == "embed" and e["event"] == "finished"]
    assert embed and embed[-1]["completed"] == 2
    assert "input_tokens" not in embed[-1]["metrics"]
    assert "input_token_observations" not in embed[-1]["metrics"]


@pytest.mark.parametrize("return_type", ["BOOL", "TEXT"])
@pytest.mark.parametrize(
    ("completion_timings", "expected_input_tokens"),
    [(None, None), ({"prompt_n": 10, "prompt_ms": 1.0}, 20)],
    ids=["absent", "partial"],
)
def test_progress_json_reports_each_authoritative_inference_token_count_independently(
    capsys,
    return_type: str,
    completion_timings: dict[str, int | float] | None,
    expected_input_tokens: int | None,
) -> None:
    from _mock_inference import YesAsk, _StubBackedServer, mock_backed_by

    table = pa.table({"content": ["alpha", "beta"]})
    server = _StubBackedServer(ask=YesAsk(), completion_timings=completion_timings)
    with mock_backed_by(server=server, progress="json") as engine:
        _register(engine, table)
        engine.sql(
            f"SELECT infer(content, 'question?', {return_type})['output'] FROM docs"
        ).to_arrow_table()

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    infer = [event for event in events if event["kind"] == "infer" and event["event"] == "finished"]
    assert infer and infer[-1]["completed"] == 2
    if expected_input_tokens is None:
        assert "input_tokens" not in infer[-1]["metrics"]
        assert "input_token_observations" not in infer[-1]["metrics"]
    else:
        assert infer[-1]["metrics"]["input_tokens"] == expected_input_tokens
        assert infer[-1]["metrics"]["input_token_observations"] == 2
    assert "output_tokens" not in infer[-1]["metrics"]
    assert "output_token_observations" not in infer[-1]["metrics"]


def test_progress_reports_expensive_work_separately_from_rows(capsys) -> None:
    repeated = pa.table({"content": ["same", "same", None]})
    with (
        mock_inference(keyword="same") as mock,
        chowder.Engine(progress="json") as engine,
    ):
        _register(engine, repeated)
        query = "SELECT infer(content, 'progress-metrics?', BOOL)['output'] FROM docs"
        engine.sql(query).to_arrow_table()
        engine.sql(query).to_arrow_table()

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    infer = [e for e in events if e["kind"] == "infer" and e["event"] == "finished"]
    assert len(infer) == 2 and all(e["completed"] == 3 for e in infer)
    # AiProject's continuous scheduler submits these as separate invocations, so within-batch dedup
    # is correctly zero; the second run's two non-null rows are cache hits.
    assert "model_inputs" not in infer[0]["metrics"]
    assert infer[0]["metrics"]["input_tokens"] == 20
    assert infer[0]["metrics"]["input_token_observations"] == 2
    assert infer[0]["metrics"]["output_tokens"] == 2
    assert infer[0]["metrics"]["output_token_observations"] == 2
    assert infer[0]["metrics"].get("deduplicated_rows", 0) == 0
    assert infer[0]["metrics"]["null_rows"] == 1
    assert "model_inputs" not in infer[1]["metrics"]
    assert infer[1]["metrics"]["cache_hits"] == 2
    assert "input_tokens" not in infer[1]["metrics"]
    assert "input_token_observations" not in infer[1]["metrics"]
    assert "output_tokens" not in infer[1]["metrics"]
    assert "output_token_observations" not in infer[1]["metrics"]
    assert mock.requests == 2
