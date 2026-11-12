"""Row-error telemetry agrees with the public envelopes on real native execution paths."""

from __future__ import annotations

import json

import pyarrow as pa
import pytest

from tests.engine._mock_inference import YesAsk, _StubBackedServer, mock_backed_by


@pytest.mark.parametrize(
    "expression", ["infer(content, 'q', BOOL)", "infer(content, 'q', TEXT)", "embed(content)"]
)
@pytest.mark.parametrize("position", ["project", "bare"])
def test_error_progress_counts_input_rows_and_resets(capsys, expression, position):
    def reject(_kind, req):
        if "bad-row" in json.dumps(req):
            return 400, {"error": {"message": "row rejected"}}
        return None

    server = _StubBackedServer(ask=YesAsk(), reject_request=reject)
    with mock_backed_by(server=server, progress="json") as engine:
        engine._session.register_memtable(
            "docs", pa.table({"content": ["bad-row", "good-row", "bad-row", None]})
        )
        query = (
            f"SELECT {expression} AS result FROM docs"
            if position == "project"
            else f"SELECT content FROM docs ORDER BY {expression}['error']"
        )
        for _ in range(2):
            table = engine.sql(query).to_arrow_table()
            assert table.num_rows == 4
            if position == "project":
                errors = table.column("result").combine_chunks().field("error")
                assert len(errors) - errors.null_count == 2

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    phases = [e for e in events if e["kind"] in ("infer", "embed") and e["event"] == "finished"]
    assert len(phases) == 2
    assert all(e["completed"] == 4 and e["metrics"]["error_rows"] == 2 for e in phases)
    assert all(e["status"] == "success" for e in phases)
    queries = [e for e in events if e["kind"] == "query" and e["event"] == "finished"]
    assert all(e["metrics"]["error_rows"] == 2 for e in queries)
    if position == "bare":
        assert all(e["metrics"]["deduplicated_rows"] == 1 for e in phases)


@pytest.mark.parametrize("output_type", ["BOOL", "STRUCT<name TEXT>"])
def test_confidence_only_errors_count_without_losing_output(capsys, output_type):
    server = _StubBackedServer(ask=YesAsk(), boolean_logprob=None, constrained_logprob=None)
    with mock_backed_by(server=server, progress="json") as engine:
        engine._session.register_memtable("docs", pa.table({"content": ["a", "b", None]}))
        table = engine.sql(
            f"SELECT infer(content, 'q', {output_type}) AS result FROM docs"
        ).to_arrow_table()
        result = table.column("result").combine_chunks()
        assert result.field("output").null_count == 1
        assert result.field("error").null_count == 1
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    phase = next(e for e in events if e["kind"] == "infer" and e["event"] == "finished")
    assert phase["metrics"]["error_rows"] == 2


def test_embedding_dimension_errors_are_counted_after_envelope_validation(capsys):
    server = _StubBackedServer(embed=lambda _text: [])
    with mock_backed_by(server=server, progress="json") as engine:
        engine._session.register_memtable("docs", pa.table({"content": ["a", None]}))
        table = engine.sql("SELECT embed(content) AS result FROM docs").to_arrow_table()
        errors = table.column("result").combine_chunks().field("error").to_pylist()
        assert "dimension mismatch" in errors[0]
        assert errors[1] is None
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    phase = next(e for e in events if e["kind"] == "embed" and e["event"] == "finished")
    assert phase["metrics"]["error_rows"] == 1


def test_truncated_text_errors_are_counted_after_envelope_validation(capsys):
    server = _StubBackedServer()
    server.truncate_free = True
    with mock_backed_by(server=server, progress="json") as engine:
        engine._session.register_memtable("docs", pa.table({"content": ["a", None]}))
        table = engine.sql("SELECT infer(content, 'q', TEXT) AS result FROM docs").to_arrow_table()
        errors = table.column("result").combine_chunks().field("error").to_pylist()
        assert "truncated" in errors[0]
        assert errors[1] is None
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    phase = next(e for e in events if e["kind"] == "infer" and e["event"] == "finished")
    assert phase["metrics"]["error_rows"] == 1


def test_filter_errors_count_even_when_no_query_rows_survive(capsys):
    server = _StubBackedServer(
        reject_request=lambda _kind, _req: (400, {"error": {"message": "row rejected"}})
    )
    with mock_backed_by(server=server, progress="json") as engine:
        engine._session.register_memtable("docs", pa.table({"content": ["a", "b"]}))
        table = engine.sql(
            "SELECT content FROM docs WHERE infer(content, 'q', BOOL)['output']"
        ).to_arrow_table()
        assert table.num_rows == 0
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    phase = next(e for e in events if e["kind"] == "infer" and e["event"] == "finished")
    assert phase["completed"] == 2
    assert phase["metrics"]["error_rows"] == 2
    assert events[-1]["status"] == "success"
