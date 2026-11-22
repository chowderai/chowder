"""Root-type confidence policy through native execution, caching, and Flight."""

from __future__ import annotations

import math

import chowder
import pytest

from tests.engine._mock_inference import _chat_response, _StubBackedServer, mock_backed_by
from tests.engine.test_infer import _DOCS, _AlphaAsk, _image_table, _register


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
    ],
)
def test_scalar_roots_request_confidence_with_direct_instructions_and_cache(schema):
    requests = []

    def observe(kind, request):
        requests.append(request)
        assert "response_format" in request
        assert request["logprobs"] is True
        content = request["messages"][0]["content"]
        assert "JSON Schema" not in content
        if schema.startswith("ENUM"):
            assert 'Respond with exactly one of these JSON strings: "a", "b"' in content
        elif schema in {"INT", "INTEGER", "BIGINT"}:
            assert "Respond with only an integer" in content
            grammar = request["response_format"]["json_schema"]["schema"]
            if schema == "BIGINT":
                assert "anyOf" in grammar
            else:
                assert grammar["minimum"] == -(2**31)
        else:
            assert "Respond with only a number" in content
        return None

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=observe)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = f"SELECT infer(content, 'Extract', {schema}) AS r FROM docs"
        first = engine.sql(query).to_arrow_table()
        second = engine.sql(query).to_arrow_table()
    row = first.column("r").to_pylist()[0]
    assert row["output"] is not None
    assert 0.0 < row["confidence"] <= 1.0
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


@pytest.mark.parametrize(
    "schema,image",
    [
        ("TEXT", False),
        ("INT", False),
        ("ENUM('positive','negative')", False),
        ("FLOAT", False),
        ("BIGINT", False),
        ("ARRAY<VARCHAR>", False),
        ("STRUCT<a VARCHAR>", False),
        ("BOOL", True),
        ("BOOLEAN", True),
        ("ARRAY<ENUM('positive','negative')>", True),
        ("STRUCT<has_handle BOOL>", True),
    ],
)
def test_confidence_policy_over_flight_and_reopened_client_cache(schema, image, tmp_path):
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
                "infer": {
                    "url": mock.url,
                    "model": "policy-test",
                    "model_hash": "policy-test",
                    "supports_images": True,
                }
            },
        )
        query = (
            f"SELECT infer(image, 'Summarize', {schema}) AS r FROM images"
            if image
            else f"SELECT infer('document', 'Summarize', {schema}) AS r"
        )
        results = []
        for _ in range(2):
            with chowder.Engine(
                location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
            ) as engine:
                if image:
                    _register(engine, "images", _image_table().slice(0, 1))
                results.append(engine.sql(query).to_arrow_table())
        row = results[0].column("r").to_pylist()[0]
        assert row["output"] is not None
        assert row["error"] is None
        assert row["confidence"] is not None
        if schema == "STRUCT<has_handle BOOL>":
            assert 0.0 < row["confidence"]["has_handle"] <= 1.0
        if schema.startswith("ARRAY"):
            assert len(row["confidence"]) == len(row["output"])
            assert all(0.0 < score <= 1.0 for score in row["confidence"])
        assert results[0].equals(results[1])
        assert mock.free_calls + mock.constrained_calls == 1
    finally:
        if server is not None:
            server.shutdown()
        mock.stop()


@pytest.mark.parametrize(
    "schema,expected",
    [
        ("ARRAY<INT>", [0]),
        ("TEXT[]", ["x"]),
        ("DOUBLE[2]", [0.0, 0.0]),
        ("ARRAY<ENUM('positive','negative')>", ["positive"]),
        ("ARRAY<STRUCT<a INT>>", [{"a": 0}]),
    ],
)
def test_array_roots_request_confidence_and_cache(schema, expected):
    def observe(kind, request):
        assert request["response_format"]["json_schema"]["schema"]["type"] == "array"
        assert request["logprobs"] is True
        return None

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=observe)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = f"SELECT infer(content, 'Extract', {schema}) AS r FROM docs"
        first = engine.sql(query).to_arrow_table()
        second = engine.sql(query).to_arrow_table()
    row = first.column("r").to_pylist()[0]
    assert row["output"] == expected
    assert row["error"] is None
    assert len(row["confidence"]) == len(expected)
    if schema == "ARRAY<STRUCT<a INT>>":
        assert 0.0 < row["confidence"][0]["a"] <= 1.0
    else:
        assert all(0.0 < score <= 1.0 for score in row["confidence"])
    assert first.equals(second)
    assert server.constrained_calls == 1


def test_array_confidence_excludes_container_tokens_and_recovers_before_caching():
    missing = True

    def respond(kind, request):
        return 200, _chat_response(
            '["positive","negative"]',
            token_logprobs=None
            if missing
            else [
                ("[", -20.0),
                ('"positive"', -0.2),
                (",", -18.0),
                ('"negative"', -0.6),
                ("]", -30.0),
            ],
        )

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=respond)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = (
            "SELECT infer(content, 'Extract', ARRAY<ENUM('positive','negative')>) AS r FROM docs"
        )
        for expected_calls in (1, 2):
            row = engine.sql(query).to_arrow_table().column("r").to_pylist()[0]
            assert row["output"] == ["positive", "negative"]
            assert row["confidence"] is None
            assert row["error"].startswith("confidence unavailable:")
            assert server.constrained_calls == expected_calls
        missing = False
        recovered = engine.sql(query).to_arrow_table()
        cached = engine.sql(query).to_arrow_table()
    row = recovered.column("r").to_pylist()[0]
    assert row["confidence"] == pytest.approx([math.exp(-0.2), math.exp(-0.6)])
    assert row["error"] is None
    assert recovered.equals(cached)
    assert server.constrained_calls == 3


@pytest.mark.parametrize("schema", ["BOOL", "BOOLEAN"])
def test_image_boolean_aliases_request_confidence_with_direct_instruction_and_cache(schema):
    def respond(kind, request):
        assert request["response_format"]["json_schema"]["schema"]["type"] == "boolean"
        assert request["logprobs"] is True
        content = request["messages"][0]["content"][0]["text"]
        assert "Respond with only true or false" in content
        assert "JSON Schema" not in content
        return 200, _chat_response("true", token_logprobs=[("true", -0.2)])

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=respond)
    with mock_backed_by(server=server) as engine:
        _register(engine, "images", _image_table().slice(0, 1))
        query = f"SELECT infer(image, 'Does it have a handle?', {schema}) AS r FROM images"
        first = engine.sql(query).to_arrow_table()
        second = engine.sql(query).to_arrow_table()
    row = first.column("r").to_pylist()[0]
    assert row["output"] is True
    assert 0.0 < row["confidence"] <= 1.0
    assert row["error"] is None
    assert first.equals(second)
    assert server.constrained_calls == 1
    assert server.boolean_calls == 0


@pytest.mark.parametrize(
    "tokens,expected",
    [
        ([('"', -20.0), ("mostly ", -0.2), ("positive", -0.6), ('"', -30.0)], math.exp(-0.4)),
        ([('"mostly ', -0.8), ('positive"', -0.4)], math.exp(-0.6)),
    ],
)
def test_root_enum_excludes_only_isolated_outer_quote_tokens(tokens, expected):
    def respond(kind, request):
        return 200, _chat_response('"mostly positive"', token_logprobs=tokens)

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=respond)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = (
            "SELECT infer(content, 'Classify', ENUM('mostly positive','mostly negative')) "
            "AS r FROM docs"
        )
        first = engine.sql(query).to_arrow_table()
        second = engine.sql(query).to_arrow_table()
    row = first.column("r").to_pylist()[0]
    assert row["output"] == "mostly positive"
    assert row["confidence"] == pytest.approx(expected)
    assert row["error"] is None
    assert first.equals(second)
    assert server.constrained_calls == 1


@pytest.mark.parametrize("spec", ["ENUM('','other')", "ENUM('other','')"])
@pytest.mark.parametrize("quoted", [False, True])
def test_empty_standalone_enum_labels_are_rejected_before_inference(spec, quoted):
    server = _StubBackedServer()
    argument = "'" + spec.replace("'", "''") + "'" if quoted else spec
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        with pytest.raises(Exception, match="Standalone ENUM labels must be non-empty"):
            engine.sql(f"SELECT infer(content, 'Classify', {argument}) AS r FROM docs")
    assert server.constrained_calls == 0


@pytest.mark.parametrize(
    "spec,expected",
    [("STRUCT<label ENUM('','other')>", {"label": ""}), ("ARRAY<ENUM('','other')>", [""])],
)
def test_nested_empty_enum_labels_remain_scored_and_cacheable(spec, expected):
    server = _StubBackedServer()
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = f"SELECT infer(content, 'Classify', {spec}) AS r FROM docs"
        first = engine.sql(query).to_arrow_table()
        second = engine.sql(query).to_arrow_table()
    row = first.column("r").to_pylist()[0]
    assert row["output"] == expected
    scores = list(row["confidence"].values()) if isinstance(expected, dict) else row["confidence"]
    assert len(scores) == 1 and 0.0 < scores[0] <= 1.0
    assert row["error"] is None
    assert first.equals(second)
    assert server.constrained_calls == 1


@pytest.mark.parametrize(
    "schema,value,tokens,expected",
    [
        (
            "ENUM('mostly positive','mostly negative')",
            '"mostly positive"',
            [('"', -20.0), ("mostly ", -0.2), ("positive", -0.6), ('"', -20.0)],
            math.exp(-0.4),
        ),
        ("INT", "5", [("5", -0.5)], math.exp(-0.5)),
        ("BIGINT", "5000000000", [("5000000000", -0.5)], math.exp(-0.5)),
        ("FLOAT", "90.00", [("90", -0.2), (".", -0.4), ("00", -0.6)], math.exp(-0.4)),
        ("DOUBLE", "90.00", [("90", -0.2), (".", -0.4), ("00", -0.6)], math.exp(-0.4)),
    ],
)
def test_scalar_and_struct_fixture_scores_match_without_changing_struct_scoring(
    schema, value, tokens, expected
):
    import json

    def respond(kind, request):
        shape = request["response_format"]["json_schema"]["schema"]
        if shape.get("type") == "object":
            field_tokens = tokens
            if schema.startswith("ENUM"):
                field_tokens = [('"', -0.4), ("mostly ", -0.2), ("positive", -0.6), ('"', -0.4)]
            return 200, _chat_response(
                '{"value":' + value + "}",
                token_logprobs=[('{"value":', -20.0), *field_tokens, ("}", -20.0)],
            )
        return 200, _chat_response(value, token_logprobs=tokens)

    server = _StubBackedServer(reject_request=respond)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        scalar = (
            engine.sql(f"SELECT infer(content, 'Extract', {schema}) AS r FROM docs")
            .to_arrow_table()
            .column("r")
            .to_pylist()[0]
        )
        wrapped = (
            engine.sql(f"SELECT infer(content, 'Extract', STRUCT<value {schema}>) AS r FROM docs")
            .to_arrow_table()
            .column("r")
            .to_pylist()[0]
        )
    assert scalar["output"] == json.loads(value)
    assert wrapped["output"] == {"value": json.loads(value)}
    assert scalar["confidence"] == pytest.approx(expected)
    assert wrapped["confidence"] == {"value": pytest.approx(expected)}
    assert scalar["error"] is None and wrapped["error"] is None


@pytest.mark.parametrize(
    "prefix,suffix,terminal",
    [("", "\n", ""), (" \t", "\r\n", ""), ("", "", "<|eot_id|>")],
)
def test_enum_formatting_only_tokens_do_not_change_label_confidence(prefix, suffix, terminal):
    def respond(kind, request):
        return 200, _chat_response(
            prefix + '"positive"' + suffix,
            token_logprobs=[
                (prefix + '"', -30.0),
                ("positive", -0.2),
                ('"' + suffix + terminal, -40.0),
            ],
        )

    server = _StubBackedServer(reject_request=respond)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = "SELECT infer(content, 'Classify', ENUM('positive','negative')) AS r FROM docs"
        first = engine.sql(query).to_arrow_table()
        second = engine.sql(query).to_arrow_table()
    row = first.column("r").to_pylist()[0]
    assert row["output"] == "positive"
    assert row["confidence"] == pytest.approx(math.exp(-0.2))
    assert row["error"] is None
    assert second.equals(first)
    assert server.constrained_calls == 1


@pytest.mark.parametrize(
    "label,tokens,expected",
    [
        (" ", [('"', -30.0), (" ", -0.2), ('"', -40.0)], math.exp(-0.2)),
        ('"', [('"', -30.0), ("\\", -0.2), ('"', -0.6), ('"', -40.0)], math.exp(-0.4)),
    ],
)
def test_enum_label_whitespace_and_escaped_quotes_remain_evidence(label, tokens, expected):
    import json

    server = _StubBackedServer(
        reject_request=lambda kind, request: (
            200,
            _chat_response(json.dumps(label), token_logprobs=tokens),
        )
    )
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = f"SELECT infer(content, 'Classify', ENUM('{label}','other')) AS r FROM docs"
        row = engine.sql(query).to_arrow_table().column("r").to_pylist()[0]
    assert row["output"] == label
    assert row["confidence"] == pytest.approx(expected)
    assert row["error"] is None


def test_root_enum_ambiguous_tokens_retry_then_recover_and_cache():
    ambiguous = True

    def respond(kind, request):
        tokens = [('"', -30.0), ("positive", -0.2), ('"\n', -40.0)]
        if ambiguous:
            tokens = [('"positive"', -8.0), ("<think>", -9.0), *tokens]
        return 200, _chat_response('"positive"', token_logprobs=tokens)

    server = _StubBackedServer(reject_request=respond)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = "SELECT infer(content, 'Classify', ENUM('positive','negative')) AS r FROM docs"
        for calls in (1, 2):
            row = engine.sql(query).to_arrow_table().column("r").to_pylist()[0]
            assert row["output"] == "positive"
            assert row["confidence"] is None
            assert "message content more than once" in row["error"]
            assert server.constrained_calls == calls
        ambiguous = False
        recovered = engine.sql(query).to_arrow_table()
        cached = engine.sql(query).to_arrow_table()
    row = recovered.column("r").to_pylist()[0]
    assert row["confidence"] == pytest.approx(math.exp(-0.2))
    assert row["error"] is None
    assert recovered.equals(cached)
    assert server.constrained_calls == 3
