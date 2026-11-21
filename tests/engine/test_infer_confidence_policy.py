"""Root-type confidence policy through native execution, caching, and Flight."""

from __future__ import annotations

import math

import chowder
import pytest

from tests.engine._mock_inference import _chat_response, _StubBackedServer, mock_backed_by
from tests.engine.test_infer import _DOCS, _AlphaAsk, _register


@pytest.mark.parametrize("schema", ["TEXT", "STRING", "VARCHAR"])
def test_text_aliases_score_answer_tokens_and_cache(schema):
    def respond(kind, request):
        assert "response_format" not in request
        assert request["logprobs"] is True
        return 200, _chat_response(
            "Hello é\nworld!",
            token_logprobs=[("Hello ", -0.2), ("é\n", -0.6), ("world!", -1.0), ("<|eot_id|>", 0.5)],
        )

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=respond)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = f"SELECT infer(content, 'Summarize', {schema}) AS r FROM docs"
        first = engine.sql(query).to_arrow_table()
        second = engine.sql(query).to_arrow_table()
    row = first.column("r").to_pylist()[0]
    assert row["output"] == "Hello é\nworld!"
    assert row["confidence"] == pytest.approx(math.exp(-0.6))
    assert row["error"] is None
    assert second.equals(first)
    assert server.free_calls == 1


@pytest.mark.parametrize(
    "schema",
    [
        "ENUM('a','b')",
        "INT",
        "INTEGER",
        "BIGINT",
        "FLOAT",
        "REAL",
        "DOUBLE",
        "ARRAY<INT>",
        "TEXT[]",
        "DOUBLE[2]",
        "ARRAY<STRUCT<a INT>>",
    ],
)
def test_unscored_roots_do_not_request_confidence_and_cache(schema):
    requests = []

    def observe(kind, request):
        requests.append(request)
        assert "response_format" in request
        assert "logprobs" not in request
        return None

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=observe, constrained_logprob=None)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = f"SELECT infer(content, 'Extract', {schema}) AS r FROM docs"
        first = engine.sql(query).to_arrow_table()
        second = engine.sql(query).to_arrow_table()
    row = first.column("r").to_pylist()[0]
    assert row["output"] is not None
    assert row["confidence"] is None
    assert row["error"] is None
    assert first.equals(second)
    assert len(requests) == 1


@pytest.mark.parametrize("failure", ["missing", "positive", "unaligned", "ambiguous"])
def test_text_confidence_failures_preserve_output_and_retry(failure):
    broken = True

    def respond(kind, request):
        tokens = [("answer", -0.4)]
        if broken:
            tokens = {
                "missing": None,
                "positive": [("answer", 1e-7)],
                "unaligned": [("different", -0.4)],
                "ambiguous": [("answer", -8.0), ("<think>", -1.0), ("answer", -0.4)],
            }[failure]
        return 200, _chat_response("answer", token_logprobs=tokens)

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=respond)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = "SELECT infer(content, 'Summarize', TEXT) AS r FROM docs"
        for expected_calls in (1, 2):
            row = engine.sql(query).to_arrow_table().column("r").to_pylist()[0]
            assert row["output"] == "answer"
            assert row["confidence"] is None
            assert row["error"].startswith("confidence unavailable:")
            assert server.free_calls == expected_calls
        broken = False
        recovered = engine.sql(query).to_arrow_table()
        cached = engine.sql(query).to_arrow_table()
    assert recovered.column("r").to_pylist()[0]["confidence"] == pytest.approx(math.exp(-0.4))
    assert recovered.column("r").to_pylist()[0]["error"] is None
    assert cached.equals(recovered)
    assert server.free_calls == 3


@pytest.mark.parametrize("schema", ["BOOL", "BOOLEAN"])
def test_boolean_aliases_keep_classifier_confidence(schema):
    with mock_backed_by(_AlphaAsk()) as engine:
        _register(engine, "docs", _DOCS)
        rows = (
            engine.sql(f"SELECT infer(content, 'Classify', {schema}) AS r FROM docs")
            .to_arrow_table()
            .column("r")
            .to_pylist()
        )
    assert all(row["confidence"] is not None and row["error"] is None for row in rows)


@pytest.mark.parametrize("schema", ["TEXT", "INT", "ARRAY<VARCHAR>", "STRUCT<a VARCHAR>"])
def test_confidence_policy_over_flight_and_reopened_client_cache(schema, tmp_path):
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    mock = _StubBackedServer()
    mock.start()
    server = None
    try:
        server = build_flight_server(
            "grpc://127.0.0.1:0",
            security=SecurityConfig(),
            inference_endpoints={
                "infer": {"url": mock.url, "model": "policy-test", "model_hash": "policy-test"}
            },
        )
        query = f"SELECT infer('document', 'Summarize', {schema}) AS r"
        results = []
        for _ in range(2):
            with chowder.Engine(
                location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
            ) as engine:
                results.append(engine.sql(query).to_arrow_table())
        row = results[0].column("r").to_pylist()[0]
        assert row["output"] is not None
        assert row["error"] is None
        assert (row["confidence"] is not None) == (schema == "TEXT" or schema.startswith("STRUCT"))
        assert results[0].equals(results[1])
        assert mock.free_calls + mock.constrained_calls == 1
    finally:
        if server is not None:
            server.shutdown()
        mock.stop()
