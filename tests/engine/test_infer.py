"""End-to-end: the ``infer()`` AI function over the REAL Rust projection operator, driven
hermetically by the mock inference server (no llama-server / HF / GPU).

``infer()`` routes from output schema plus input modality: text BOOL/BOOLEAN uses the specialized
Boolean model, image BOOL uses constrained vision inference, and STRUCT<...> uses constrained
decoding.
The mock returns deterministic route-conforming results, so these tests verify signals → route →
plan-time type → transport → decode end to end.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

import chowder
import pyarrow as pa
import pytest

from tests.engine._mock_inference import _StubBackedServer, mock_backed_by


class _AlphaAsk:
    def batch(self, pairs: list[tuple[str, str]]) -> list[object]:
        from tests.engine._mock_inference import BooleanResult

        return [
            BooleanResult("alpha" in document, 1.0, "true" if "alpha" in document else "false")
            for _question, document in pairs
        ]


_DOCS = pa.table({"content": ["alpha", "beta", "gamma"], "page": [0, 1, 2]})
# Representative leaves: ENUM (first variant), INT and ARRAY<VARCHAR>.
_SCHEMA = (
    "STRUCT<sentiment ENUM('positive', 'neutral', 'negative'), score INT, tags ARRAY<VARCHAR>>"
)
# This fixture deliberately exercises the quoted-string bridge, so inner enum quotes are escaped.
_SCHEMA_SQL = _SCHEMA.replace("'", "''")
_IMAGE_BYTES = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff\xe0")


def _markdown_code_snippets(markdown: str) -> list[str]:
    """Return fenced and inline code without treating alias prose as executable SQL."""
    fenced_pattern = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
    fenced = [match.group(1) for match in fenced_pattern.finditer(markdown)]
    without_fences = fenced_pattern.sub("", markdown)
    inline = re.findall(r"(?<!`)`([^`\n]+)`(?!`)", without_fences)
    return [*fenced, *inline]


_NONCANONICAL_SQL_TYPE_PATTERNS = {
    "infer output alias": re.compile(
        r"\binfer\s*\((?:(?!\)).)*,\s*'?(?:BOOL|TEXT|STRING)'?\s*"
        r"(?=\)|,\s*['\"])",
        re.IGNORECASE | re.DOTALL,
    ),
    "nested scalar alias": re.compile(
        r"\b(?:STRUCT|ARRAY)\s*<(?:(?!>).)*\b(?:BOOL|TEXT|STRING)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    "postfix scalar alias": re.compile(
        r"\b(?:BOOL|TEXT|STRING)\s*\[\s*(?:\d+)?\s*\]", re.IGNORECASE
    ),
    "cast scalar alias": re.compile(r"\bAS\s+(?:BOOL|TEXT|STRING)\b", re.IGNORECASE),
}


def _register(engine: object, name: str, table: pa.Table) -> None:
    from chowder._native import PyGenProvider

    def factory(hints) -> object:
        columns = hints.columns
        for b in table.to_batches():
            yield b if columns is None else b.select(columns)

    engine._session.register_table(name, PyGenProvider(table.schema, factory))  # type: ignore[attr-defined]


def _image_table(*, include_page: bool = True, one_row_batches: bool = False) -> pa.Table:
    columns: dict[str, Any] = {
        "image": pa.array(_IMAGE_BYTES, type=pa.large_binary()),
    }
    if include_page:
        columns["page"] = [0, 1]
    table = pa.table(columns)
    return pa.Table.from_batches(table.to_batches(max_chunksize=1)) if one_row_batches else table


def _model_factory_recorder(pinned: set[str], vision_requests: list[bool] | None = None) -> Any:
    def recorder(route: str, real: Any) -> Any:
        def factory(**kw: Any) -> Any:
            pinned.add(route)
            if route == "structured" and vision_requests is not None:
                vision_requests.append(bool(kw.get("vision")))
            return real(**kw)

        return factory

    return recorder


def test_infer_projects_struct_conforming_to_schema() -> None:
    query = (
        f"SELECT page, infer(content, 'Classify', '{_SCHEMA_SQL}') AS out FROM docs ORDER BY page"
    )
    with mock_backed_by(_AlphaAsk()) as engine:
        _register(engine, "docs", _DOCS)

        plan = engine._session.physical_plan_string(query)
        assert "AiProjectExec" in plan, f"projection rule did not fire:\n{plan}"

        out = engine.sql(query).to_arrow_table()

    envs = out.column("out").to_pylist()
    assert len(envs) == 3
    for env in envs:
        assert env["error"] is None
        assert env["output"] == {"sentiment": "positive", "score": 0, "tags": ["x"]}
        assert env["model"] is not None

    out_type = out.schema.field("out").type
    output_field = out_type.field("output")
    assert pa.types.is_struct(output_field.type)
    names = {output_field.type.field(i).name for i in range(output_field.type.num_fields)}
    assert names == {"sentiment", "score", "tags"}


_STRUCTURED_SCHEMA_REGRESSIONS = (
    "STRUCT<total DOUBLE, date VARCHAR>",
    "STRUCT<entities ARRAY<STRUCT<entity VARCHAR, type VARCHAR>>>",
)


def test_public_output_contract_examples_plan_verbatim() -> None:
    """The public README's structured example remains executable under mock inference."""
    document = Path(__file__).resolve().parents[2] / "README.md"
    pattern = (
        r"STRUCT<\s*resolution\s+ENUM\('resolved', 'unresolved', 'escalated'\),"
        r"\s*--[^\n]*\n\s*sentiment\s+ENUM\('positive', 'neutral', 'negative'\),"
        r"\s*summary\s+VARCHAR,\s*action_items\s+ARRAY<VARCHAR>\s*>"
    )
    match = re.search(pattern, document.read_text())
    assert match is not None, document
    with mock_backed_by() as engine:
        _register(engine, "docs", _DOCS)
        query = f"SELECT infer(content, 'q', {match.group(0)}) AS out FROM docs"
        assert "AiProjectExec" in engine._session.physical_plan_string(query)


@pytest.mark.parametrize("schema", _STRUCTURED_SCHEMA_REGRESSIONS)
def test_structured_schema_regressions_plan(schema: str) -> None:
    """Preserve scalar and nested-array cases independently of private documentation."""
    with mock_backed_by() as engine:
        _register(engine, "docs", _DOCS)
        query = f"SELECT infer(content, 'q', {schema}) AS out FROM docs"
        assert "AiProjectExec" in engine._session.physical_plan_string(query)


def test_public_sql_examples_use_canonical_type_spellings() -> None:
    """README code and the retained schema cases teach canonical SQL spellings."""
    document = Path(__file__).resolve().parents[2] / "README.md"
    snippets = [*_markdown_code_snippets(document.read_text()), *_STRUCTURED_SCHEMA_REGRESSIONS]
    violations: list[str] = []
    for snippet in snippets:
        for label, pattern in _NONCANONICAL_SQL_TYPE_PATTERNS.items():
            if match := pattern.search(snippet):
                violations.append(f"{label}: {match.group(0)!r}")
    assert not violations, "public SQL examples must use BOOLEAN/VARCHAR:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    ("pattern_name", "sql"),
    [
        ("infer output alias", "SELECT infer(content, 'q', BOOL)"),
        ("infer output alias", "SELECT infer(content, 'q', 'TEXT', 'model')"),
        ("nested scalar alias", "STRUCT<flag BOOL>"),
        ("nested scalar alias", "ARRAY<STRING>"),
        ("postfix scalar alias", "BOOL[]"),
        ("postfix scalar alias", "TEXT[3]"),
        ("cast scalar alias", "CAST(value AS BOOL)"),
        ("cast scalar alias", "CAST(value AS STRING)"),
    ],
)
def test_doc_conformance_patterns_cover_every_alias_position(pattern_name: str, sql: str) -> None:
    assert _NONCANONICAL_SQL_TYPE_PATTERNS[pattern_name].search(sql), (pattern_name, sql)


def test_structured_confidence_recursively_twins_output() -> None:
    """Every scalar leaf is float32 while struct/list/null topology mirrors ``output``."""
    schema = (
        "STRUCT<label VARCHAR, detail STRUCT<score FLOAT, flags ARRAY<BOOLEAN>>, "
        "tags ARRAY<VARCHAR>>"
    )
    query = f"SELECT infer(content, 'Classify', {schema}) AS out FROM docs ORDER BY page"
    with mock_backed_by(_AlphaAsk()) as engine:
        _register(engine, "docs", _DOCS)
        out = engine.sql(query).to_arrow_table()

    env_type = out.schema.field("out").type
    output_type = env_type.field("output").type
    confidence_type = env_type.field("confidence").type
    assert output_type == pa.struct(
        [
            pa.field("label", pa.string()),
            pa.field(
                "detail",
                pa.struct(
                    [
                        pa.field("score", pa.float32()),
                        pa.field("flags", pa.list_(pa.bool_())),
                    ]
                ),
            ),
            pa.field("tags", pa.list_(pa.string())),
        ]
    )
    assert confidence_type == pa.struct(
        [
            pa.field("label", pa.float32()),
            pa.field(
                "detail",
                pa.struct(
                    [
                        pa.field("score", pa.float32()),
                        pa.field("flags", pa.list_(pa.float32())),
                    ]
                ),
            ),
            pa.field("tags", pa.list_(pa.float32())),
        ]
    )

    for env in out.column("out").to_pylist():
        assert env["output"] == {
            "label": "x",
            "detail": {"score": 0.0, "flags": [False]},
            "tags": ["x"],
        }
        confidence = env["confidence"]
        leaves = [
            confidence["label"],
            confidence["detail"]["score"],
            confidence["detail"]["flags"][0],
            confidence["tags"][0],
        ]
        assert all(0.0 < score <= 1.0 for score in leaves)
        # Position-varying token logprobs ensure every scalar span receives a distinct score. The
        # Scorer unit/conformance tests pin token-to-field attribution independently.
        assert len(set(leaves)) == len(leaves)
        assert env["error"] is None


def test_missing_structured_logprobs_preserves_valid_output() -> None:
    """Scoring is auxiliary: a provider/alignment failure cannot discard valid model output."""
    server = _StubBackedServer(ask=_AlphaAsk(), constrained_logprob=None)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS)
        out = engine.sql(
            "SELECT infer(content, 'Classify', STRUCT<label VARCHAR>) AS out "
            "FROM docs ORDER BY page"
        ).to_arrow_table()

    for env in out.column("out").to_pylist():
        assert env["output"] == {"label": "x"}
        assert env["confidence"] is None
        assert "confidence unavailable" in env["error"].lower()
        assert "logprob" in env["error"].lower()


def test_structured_confidence_round_trips_through_persistent_cache() -> None:
    server = _StubBackedServer(ask=_AlphaAsk())
    query = (
        "SELECT infer(content, 'Classify', STRUCT<label VARCHAR>) AS out FROM docs ORDER BY page"
    )
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS)
        first = engine.sql(query).to_arrow_table()
        second = engine.sql(query).to_arrow_table()

    assert server.constrained_calls == _DOCS.num_rows
    assert second.equals(first)
    for env in second.column("out").to_pylist():
        assert 0.0 < env["confidence"]["label"] <= 1.0


def test_failed_structured_confidence_is_not_persistently_cached() -> None:
    """A transient missing-logprobs response must recover without clearing the LMDB cache."""
    server = _StubBackedServer(ask=_AlphaAsk(), constrained_logprob=None)
    query = (
        "SELECT infer(content, 'Classify', STRUCT<label VARCHAR>) AS out FROM docs ORDER BY page"
    )
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS)

        failed = engine.sql(query).to_arrow_table()
        calls_after_failure = server.constrained_calls
        server.constrained_logprob = -0.1
        recovered = engine.sql(query).to_arrow_table()
        calls_after_recovery = server.constrained_calls
        cached = engine.sql(query).to_arrow_table()

    assert calls_after_failure == _DOCS.num_rows
    assert calls_after_recovery - calls_after_failure == _DOCS.num_rows
    assert server.constrained_calls == calls_after_recovery
    for env in failed.column("out").to_pylist():
        assert env["output"] == {"label": "x"}
        assert env["confidence"] is None
        assert env["error"] is not None
    for env in recovered.column("out").to_pylist():
        assert env["output"] == {"label": "x"}
        assert 0.0 < env["confidence"]["label"] <= 1.0
        assert env["error"] is None
    assert cached.equals(recovered)


@pytest.mark.parametrize(
    "schema,content,expected",
    [
        ("STRUCT<n INT>", '{"n":1}', {"n": 1}),
        ("STRUCT<label VARCHAR>", '{"label":"x"}', {"label": "x"}),
    ],
)
def test_ambiguous_answer_tokens_preserve_output_and_retry_until_cacheable(
    schema: str, content: str, expected: Any
) -> None:
    """Mixed reasoning/answer tokens are diagnosed without guessing which occurrence to score."""
    import math

    from tests.engine._mock_inference import _chat_response

    ambiguous = True

    def respond(kind, request):
        assert request["chat_template_kwargs"]["enable_thinking"] is False
        assert request["logprobs"] is True
        assert request["response_format"]["type"] == "json_schema"
        tokens = [(content, -0.2)]
        if ambiguous:
            # Both occurrences start at token boundaries and have different probabilities.
            # Choosing either by position would silently guess at the provider's evidence.
            tokens = [("<think>", -9.0), (content, -8.0), ("</think>", -9.0), *tokens]
        return 200, _chat_response(content, token_logprobs=tokens)

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=respond)
    query = f"SELECT infer(content, 'Classify', {schema}) AS out FROM docs"
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        for expected_calls in (1, 2):
            row = engine.sql(query).to_arrow_table().column("out").to_pylist()[0]
            assert row["output"] == expected
            assert row["confidence"] is None
            assert row["error"].startswith("confidence unavailable:")
            assert "message content more than once" in row["error"]
            assert server.constrained_calls == expected_calls

        # A conforming response recovers on the same cache key without clearing LMDB.
        ambiguous = False
        recovered = engine.sql(query).to_arrow_table()
        assert server.constrained_calls == 3
        row = recovered.column("out").to_pylist()[0]
        assert row["output"] == expected
        assert row["error"] is None
        score = next(iter(row["confidence"].values()))
        assert score == pytest.approx(math.exp(-0.2))
        cached = engine.sql(query).to_arrow_table()
        assert server.constrained_calls == 3
        assert cached.equals(recovered)


@pytest.mark.parametrize("positive_logprob", [1e-7, 0.5])
def test_positive_logprobs_preserve_output_and_retry_until_cacheable(
    positive_logprob: float,
) -> None:
    """Even a tiny positive logprob is an error; zero is valid and can recover the same key."""
    from tests.engine._mock_inference import _chat_response

    logprob = positive_logprob

    def respond(kind, request):
        return 200, _chat_response('{"n":1}', token_logprobs=[('{"n":1}', logprob)])

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=respond)
    query = "SELECT infer(content, 'Extract', STRUCT<n INT>) AS out FROM docs"
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        for expected_calls in (1, 2):
            row = engine.sql(query).to_arrow_table().column("out").to_pylist()[0]
            assert row["output"] == {"n": 1}
            assert row["confidence"] is None
            assert row["error"].startswith("confidence unavailable:")
            assert "Token log probabilities must not be positive" in row["error"]
            assert server.constrained_calls == expected_calls

        logprob = 0.0
        recovered = engine.sql(query).to_arrow_table()
        assert server.constrained_calls == 3
        row = recovered.column("out").to_pylist()[0]
        assert row["output"] == {"n": 1}
        assert row["confidence"] == {"n": 1.0}
        assert row["error"] is None
        cached = engine.sql(query).to_arrow_table()
        assert server.constrained_calls == 3
        assert cached.equals(recovered)


def test_complete_structured_output_at_token_limit_is_scored_but_not_cached() -> None:
    """A valid value and cache admission are independent decisions at the token boundary."""
    server = _StubBackedServer(ask=_AlphaAsk())
    server.truncate_constrained = True
    query = (
        "SELECT infer(content, 'Classify', STRUCT<label VARCHAR>) AS out FROM docs ORDER BY page"
    )
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS)
        first = engine.sql(query).to_arrow_table()
        second = engine.sql(query).to_arrow_table()

    # `finish_reason=length` remains non-cacheable even when the constrained JSON happened to close
    # on the final token, so the second query must reach the model again.
    assert server.constrained_calls == 2 * _DOCS.num_rows
    assert second.equals(first)
    for env in first.column("out").to_pylist():
        assert env["output"] == {"label": "x"}
        assert 0.0 < env["confidence"]["label"] <= 1.0
        assert env["error"] is None


@pytest.mark.parametrize("schema", ["BOOL", "BOOLEAN", "bool", "boolean"])
def test_infer_boolean_aliases_route_to_boolean_output(schema: str) -> None:
    query = f"SELECT infer(content, 'contains alpha?', {schema}) AS out FROM docs ORDER BY page"
    with mock_backed_by(_AlphaAsk()) as engine:
        _register(engine, "docs", _DOCS)
        plan = engine._session.physical_plan_string(query)
        assert "AiProjectExec" in plan
        out = engine.sql(query).to_arrow_table()

    assert pa.types.is_boolean(out.schema.field("out").type.field("output").type)
    assert [row["output"] for row in out.column("out").to_pylist()] == [True, False, False]


def test_retired_boolean_udf_is_not_registered() -> None:
    retired_name = "bool" + "_qa"
    with mock_backed_by() as engine, pytest.raises(Exception) as exc:
        engine._session.physical_plan_string(f"SELECT {retired_name}('text', 'question?')")
    assert "invalid function" in str(exc.value).lower()


def test_filter_uses_the_effective_parallel_for_all_backpressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pinned resident owns both W and the default reorder cap on the filter path."""
    parallel = 64
    monkeypatch.delenv("CHOWDER_AI_CONVEYOR_WINDOW", raising=False)
    monkeypatch.delenv("CHOWDER_AI_FILTER_BUFFER", raising=False)
    runtime = chowder.LocalRuntimeConfig(llama_cpp={"parallel": parallel})
    docs = pa.table({"content": [f"alpha {index}" for index in range(parallel * 2)]})
    # Park the initial handlers while probing for the first forbidden request (p64 + 1). The exact
    # peak then distinguishes the effective p64 window from both the old 32-row cap and accidental
    # oversubscription without depending on request duration.
    server = _StubBackedServer(ask=_AlphaAsk(), hold_until_inflight=parallel + 1)

    with mock_backed_by(server=server, local_runtime=runtime) as engine:
        _register(engine, "parallel_docs", docs)
        engine.sql(
            "SELECT content FROM parallel_docs "
            "WHERE infer(content, 'contains alpha?', BOOL)['output']"
        ).to_arrow_table()

    assert server.peak_inflight == parallel, (
        f"effective p{parallel} filter admitted {server.peak_inflight} concurrent requests; "
        "the provisional plan may be limiting it or the scheduler may be oversubscribing it"
    )


def test_image_boolean_routes_to_vision_model_with_constrained_decoding() -> None:
    """Input modality refines root-BOOL routing without changing its declared output type.

    Text BOOL keeps the specialist/logprobs path (covered above). Binary BOOL must instead pin the
    general infer model with vision enabled and send a root Boolean JSON Schema, because the
    specialist has no projector.
    """
    import chowder.llm.models as models

    image_table = _image_table()
    pinned: set[str] = set()
    vision_requests: list[bool] = []
    recorder = _model_factory_recorder(pinned, vision_requests)

    server = _StubBackedServer(ask=_AlphaAsk())
    query = (
        "SELECT page, infer(image, 'Does it contain a dog?', BOOL) AS out FROM images ORDER BY page"
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(models, "boolean_model", recorder("boolean", models.boolean_model))
        mp.setattr(models, "infer_model", recorder("structured", models.infer_model))
        with mock_backed_by(server=server) as engine:
            _register(engine, "images", image_table)
            plan = engine._session.physical_plan_string(query)
            assert "AiProjectExec" in plan
            out = engine.sql(query).to_arrow_table()

    assert pinned == {"structured"}, f"image BOOL must pin the vision-capable route, got {pinned}"
    assert vision_requests and vision_requests[-1] is True, (
        "the execution pin must load the structured model's multimodal projector"
    )
    assert out.schema.field("out").type.field("output").type == pa.bool_()
    assert [row["output"] for row in out.column("out").to_pylist()] == [False, False]
    assert (server.boolean_calls, server.constrained_calls) == (0, 2)

    # Routing is what makes the two BOOL arms differ in confidence derivation while sharing one
    # public envelope type. This constrained generation is scored by the engine; the text specialist
    # uses emitted-token probability. The twin of a root BOOL is a plain float32 in both cases.
    assert out.schema.field("out").type.field("confidence").type == pa.float32()
    for env in out.column("out").to_pylist():
        assert env["error"] is None, env
        assert 0.0 < env["confidence"] <= 1.0, env


def test_image_boolean_composes_as_an_ai_filter_predicate() -> None:
    image_table = _image_table()
    server = _StubBackedServer(ask=_AlphaAsk())
    query = (
        "SELECT page FROM images "
        "WHERE NOT infer(image, 'Does it contain a dog?', BOOL)['output'] ORDER BY page"
    )
    with mock_backed_by(server=server) as engine:
        _register(engine, "images", image_table)
        plan = engine._session.physical_plan_string(query)
        assert "AiFilterExec" in plan
        out = engine.sql(query).to_arrow_table()

    assert out.column("page").to_pylist() == [0, 1]
    assert (server.boolean_calls, server.constrained_calls) == (0, 2)


def test_image_boolean_composes_through_the_bare_udf() -> None:
    """GROUP BY bypasses the AI projection/filter rules but must consume the same persisted plan."""
    image_table = _image_table(include_page=False, one_row_batches=True)
    server = _StubBackedServer(ask=_AlphaAsk())
    expression = "infer(image, 'Does it contain a dog?', BOOL)['output']"
    query = f"SELECT {expression} AS hit, count(*) AS n FROM images GROUP BY {expression}"
    with mock_backed_by(server=server) as engine:
        _register(engine, "images", image_table)
        out = engine.sql(query).to_arrow_table()

    assert out.to_pylist() == [{"hit": False, "n": 2}]
    assert (server.boolean_calls, server.constrained_calls) == (0, 2)


def test_infer_over_image_column_plans_and_projects_struct() -> None:
    # Exercise binary input through signature, vision pin, transport and decode with
    # a schema-conforming mock. Avoid naming the local table imgs so autocapture
    # cannot collide with explicit registration.
    img_table = _image_table()
    query = f"SELECT page, infer(image, 'Describe', '{_SCHEMA_SQL}') AS out FROM imgs ORDER BY page"
    with mock_backed_by() as engine:
        _register(engine, "imgs", img_table)
        plan = engine._session.physical_plan_string(query)
        assert "AiProjectExec" in plan, f"projection rule did not fire for an image infer:\n{plan}"

        envs = engine.sql(query).to_arrow_table().column("out").to_pylist()

    assert len(envs) == 2
    for env in envs:
        assert env["error"] is None
        assert env["output"] == {"sentiment": "positive", "score": 0, "tags": ["x"]}
        assert env["model"] is not None


def test_llama_invalid_image_rejection_stays_on_its_row() -> None:
    bad = b"not-an-image"
    bad_base64 = base64.b64encode(bad).decode()

    def reject_bad_image(kind: str, request: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
        if kind == "completion" and bad_base64 in str(request["messages"][0]["content"]):
            return 400, {
                "error": {
                    "code": 400,
                    "type": "invalid_request_error",
                    "message": "Failed to format input: Failed to load image or audio file",
                }
            }
        return None

    image_table = pa.table(
        {
            "image": pa.array([bad, _IMAGE_BYTES[0]], type=pa.large_binary()),
            "page": [0, 1],
        }
    )
    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=reject_bad_image)
    query = f"SELECT page, infer(image, 'Describe', '{_SCHEMA_SQL}') AS out FROM imgs ORDER BY page"

    with mock_backed_by(server=server) as engine:
        _register(engine, "imgs", image_table)
        envs = engine.sql(query).to_arrow_table().column("out").to_pylist()

    assert envs[0]["output"] is None
    assert "Failed to load image or audio file" in envs[0]["error"]
    assert envs[1]["error"] is None
    assert envs[1]["output"] == {"sentiment": "positive", "score": 0, "tags": ["x"]}


@pytest.mark.parametrize(
    ("status", "error_type", "message"),
    [
        (400, "invalid_request_error", "query-constant request rejected"),
        (500, "server_error", "model unavailable"),
    ],
)
def test_uniform_provider_rejection_is_returned_on_every_row(
    status: int, error_type: str, message: str
) -> None:
    def reject_every_request(_kind: str, _request: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return status, {"error": {"code": status, "type": error_type, "message": message}}

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=reject_every_request)
    with mock_backed_by(server=server) as engine:
        _register(engine, "images", _image_table())
        envs = (
            engine.sql("SELECT infer(image, 'Describe', VARCHAR) AS out FROM images")
            .to_arrow_table()
            .column("out")
            .to_pylist()
        )

    assert len(envs) == 2
    assert all(env["output"] is None for env in envs)
    expected = f"llama-server HTTP {status}: {message}"
    assert [env["error"] for env in envs] == [expected, expected]


def test_uniform_provider_rejection_in_a_filter_is_deliberately_row_data() -> None:
    def reject_every_request(_kind: str, _request: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 400, {
            "error": {
                "code": 400,
                "type": "invalid_request_error",
                "message": "shared request rejected",
            }
        }

    rows = pa.table({"content": ["alpha", "beta"], "page": [0, 1]})
    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=reject_every_request)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", rows)
        filtered = engine.sql(
            "SELECT page FROM docs WHERE infer(content, 'Classify', BOOL).output"
        ).to_arrow_table()

    assert filtered.to_pylist() == []


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ("BOOLEAN", True),
        (
            f"'{_SCHEMA_SQL}'",
            {"sentiment": "positive", "score": 0, "tags": ["x"]},
        ),
    ],
)
def test_llama_text_request_rejection_stays_on_its_row(schema: str, expected: object) -> None:
    rejected_text = "ROW-EXCEEDS-CONTEXT"

    def reject_overlong_text(
        kind: str, request: dict[str, Any]
    ) -> tuple[int, dict[str, Any]] | None:
        if kind == "completion" and rejected_text in str(request):
            return 400, {
                "error": {
                    "code": 400,
                    "type": "exceed_context_size_error",
                    "message": "Request exceeds the available context size",
                }
            }
        return None

    request_rows = pa.table({"content": [rejected_text, "alpha"], "page": [0, 1]})
    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=reject_overlong_text)
    query = (
        f"SELECT page, infer(content, 'Classify', {schema}) AS out FROM text_inputs ORDER BY page"
    )

    with mock_backed_by(server=server) as engine:
        _register(engine, "text_inputs", request_rows)
        envs = engine.sql(query).to_arrow_table().column("out").to_pylist()

    assert envs[0]["output"] is None
    assert "exceeds the available context size" in envs[0]["error"]
    assert envs[1]["error"] is None
    assert envs[1]["output"] == expected


def test_infer_null_input_yields_null_output() -> None:
    # Named to avoid the engine's in-scope frame autocapture of a local named ``docs`` (we register
    # it explicitly below).
    docs_with_null = pa.table({"content": ["alpha", None], "page": [0, 1]})
    query = (
        f"SELECT page, infer(content, 'Classify', '{_SCHEMA_SQL}') AS out FROM docs ORDER BY page"
    )
    with mock_backed_by() as engine:
        _register(engine, "docs", docs_with_null)
        envs = engine.sql(query).to_arrow_table().column("out").to_pylist()

    assert envs[0]["output"] is not None and envs[0]["error"] is None
    assert envs[1]["output"] is None and envs[1]["error"] is None


def test_infer_non_constant_schema_errors_clearly() -> None:
    query = "SELECT infer(content, 'Classify', content) AS out FROM docs"
    with mock_backed_by() as engine:
        _register(engine, "docs", _DOCS)
        with pytest.raises(Exception) as exc:
            engine._session.physical_plan_string(query)
    assert "constant" in str(exc.value).lower()


def test_infer_in_where_rides_the_filter_conveyor() -> None:
    # Structured-output predicates must use AiFilterExec’s cheap-first pruning and
    # LIMIT behavior, just like Boolean predicates.
    query = (
        "SELECT page FROM docs "
        "WHERE infer(content, 'Classify', "
        "STRUCT<sentiment ENUM('positive', 'negative')>).output.sentiment = 'positive' "
        "LIMIT 3"
    )
    with mock_backed_by() as engine:
        _register(engine, "docs", _DOCS)
        plan = engine._session.physical_plan_string(query)
        assert "AiFilterExec" in plan, f"infer-in-WHERE did not ride the conveyor:\n{plan}"
        pages = engine.sql(query).to_arrow_table().column("page").to_pylist()

    # The mock returns the first enum variant ('positive') for every row, so the predicate is true
    # for all — every row passes (bounded by the LIMIT).
    assert sorted(pages) == [0, 1, 2]


def test_infer_ergonomic_struct_sugar_surface() -> None:
    # The pre-parse pass transports a bare canonical SQL type to the planner as the constant schema
    # argument — the same result as the quoted form, without quoting ceremony.
    query = (
        "SELECT page, infer(content, 'Classify', "
        "STRUCT<sentiment ENUM('positive', 'neutral', 'negative'), "
        "score INT, tags ARRAY<VARCHAR>>) "
        "AS out FROM docs ORDER BY page"
    )
    with mock_backed_by() as engine:
        _register(engine, "docs", _DOCS)
        assert "AiProjectExec" in engine._session.physical_plan_string(query)
        envs = engine.sql(query).to_arrow_table().column("out").to_pylist()

    assert len(envs) == 3
    for env in envs:
        assert env["error"] is None
        assert env["output"] == {"sentiment": "positive", "score": 0, "tags": ["x"]}


def test_infer_mixed_text_and_vision_columns_completes(monkeypatch: pytest.MonkeyPatch) -> None:
    """THE H2 regression: one projection with a TEXT infer column FIRST and a VISION infer column
    second, on the same (default) model. Pre-fix this deadlocked PERMANENTLY: build_runtimes
    pinned the text server, held its lease in the partially-built runtime Vec, and the vision pin
    then waited (untimed) for that very lease to drain — a self-wait; vision-first happened to
    work, so the hang was query-shape-dependent. The vision pre-scan now upgrades every infer pin
    of the name up front (a VLM serves text, so it's free and order-independent). The tightened
    upgrade timeout is the safety net: a regression fails this test in ~10s with a clear error
    instead of wedging the suite."""
    monkeypatch.setenv("CHOWDER_VISION_UPGRADE_TIMEOUT_S", "10")
    mixed_table = pa.table(
        {
            "content": ["alpha", "beta"],
            "image": pa.array([b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff\xe0"], type=pa.large_binary()),
            "page": [0, 1],
        }
    )
    query = (
        f"SELECT page, infer(content, 'Classify', '{_SCHEMA_SQL}') AS t, "
        f"infer(image, 'Describe', '{_SCHEMA_SQL}') AS v FROM mixed_tv ORDER BY page"
    )
    with mock_backed_by() as engine:
        _register(engine, "mixed_tv", mixed_table)
        out = engine.sql(query).to_arrow_table()
    for col in ("t", "v"):
        envs = out.column(col).to_pylist()
        assert len(envs) == 2
        for env in envs:
            assert env["error"] is None
            assert env["output"]["sentiment"] == "positive"
    t_models = {e["model"] for e in out.column("t").to_pylist()}
    v_models = {e["model"] for e in out.column("v").to_pylist()}
    assert t_models == v_models and len(t_models) == 1


@pytest.mark.parametrize(
    ("sql", "columns"),
    [
        # A CTE's column list, and a derived table's — with and without `AS`.
        ("WITH infer(a, b, bool) AS (SELECT 1, 2, 3) SELECT * FROM infer", ["a", "b", "bool"]),
        ("WITH infer(a, b, BOOL) AS (SELECT 1, 2, 3) SELECT bool FROM infer", ["bool"]),
        (
            "WITH infer(a, b, boolean) AS (SELECT 1, 2, 3) SELECT * FROM infer",
            ["a", "b", "boolean"],
        ),
        ("SELECT * FROM (SELECT 1 AS x, 2 AS y, 3 AS z) AS infer(a, b, bool)", ["a", "b", "bool"]),
        ("SELECT * FROM (SELECT 1 AS x, 2 AS y, 3 AS z) infer(a, b, BOOL)", ["a", "b", "bool"]),
        ("SELECT bool FROM (SELECT 1 AS x, 2 AS y, 3 AS z) infer(a, b, BOOL)", ["bool"]),
        (
            "WITH t AS (SELECT 1 AS x, 2 AS y, 3 AS z) SELECT bool FROM t infer(a, b, BOOL)",
            ["bool"],
        ),
    ],
)
def test_a_name_that_looks_like_a_call_is_left_alone(sql: str, columns: list[str]) -> None:
    """A dialect pass must never change what stock-valid SQL returns.

    `infer` is not reserved, so it is a legal CTE / table alias, and `bool` is a legal column name —
    which makes a column ALIAS LIST indistinguishable from a call by token shape. Lowering the
    identifier to a string literal there is not cosmetic: an unquoted identifier normalizes to lower
    case and a quoted one does not, so the column silently comes back as `BOOL` and a later
    `SELECT bool` fails against it. Asserted on the RESULT, not on the rewritten text, because the
    result is what the invariant is about — and because sqlparser accepts the corrupted form, so a
    plan-level check passes straight through the bug."""
    with chowder.Engine(progress=False) as engine:
        got = engine.sql(sql).to_arrow_table()
    assert got.schema.names == columns


def _pinned_models(query: str, ask: Any = None) -> set[str]:
    """The DISTINCT models actually made resident by `query`.

    The mock points every route at ONE url, so the answer cannot say which model ran — this
    intercepts the layer that DECIDES: the per-route model factory the Engine resolves its pins
    from. A set, since a route resolves its factory more than once during route selection/pinning;
    how many times is not the claim — WHICH model is."""
    import chowder.llm.models as models

    pinned: set[str] = set()
    recorder = _model_factory_recorder(pinned)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(models, "boolean_model", recorder("boolean", models.boolean_model))
        mp.setattr(models, "infer_model", recorder("structured", models.infer_model))
        with mock_backed_by(ask or _AlphaAsk()) as engine:
            _register(engine, "docs", _DOCS)
            engine.sql(query).to_arrow_table()
    return pinned


def test_the_declared_type_routes_the_MODEL_not_just_the_output_type() -> None:
    """The routing claim itself, asserted on RESIDENCY.

    Output-only tests here would still pass if both routes ran the same model: a general instruct
    model returns a plausible boolean, and the output type is fixed by `return_field_from_args`
    either way. Which weights were loaded is the only observable that separates "routed" from
    "happens to answer"."""
    assert _pinned_models("SELECT infer(content, 'contains alpha?', BOOL) AS e FROM docs") == {
        "boolean"
    }, "BOOL must pin the boolean specialist"
    assert _pinned_models("SELECT infer(content, 'x', STRUCT<name VARCHAR>) AS e FROM docs") == {
        "structured"
    }, "STRUCT must pin the general model"


def test_the_declared_type_routes_the_TRANSPORT_not_only_the_weights() -> None:
    """`response_format` rides only the grammar path; the specialist is read from token logprobs.

    Counting the two apart proves the declared type selected a whole PROTOCOL, not merely different
    weights — which is why they are separate routes rather than one route with a model flag."""
    server = _StubBackedServer(ask=_AlphaAsk())
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS)
        engine.sql("SELECT infer(content, 'contains alpha?', BOOL) AS e FROM docs").to_arrow_table()
    assert (server.boolean_calls, server.constrained_calls) == (_DOCS.num_rows, 0), (
        "the BOOL route must send no grammar"
    )

    other = _StubBackedServer(ask=_AlphaAsk())
    with mock_backed_by(server=other) as engine:
        _register(engine, "docs", _DOCS)
        engine.sql(
            "SELECT infer(content, 'x', STRUCT<name VARCHAR>) AS e FROM docs"
        ).to_arrow_table()
    assert (other.boolean_calls, other.constrained_calls) == (0, _DOCS.num_rows), (
        "the STRUCT route must use a grammar"
    )


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("BOOL", "BOOLEAN"),
        ("bool", "BOOL"),
        ("STRUCT<a VARCHAR>", "STRUCT<a  VARCHAR>"),
        ("STRUCT<a VARCHAR>", "struct<a varchar>"),
    ],
)
def test_two_spellings_of_one_type_are_one_inference(a: str, b: str) -> None:
    """One TYPE must be one call, however it is spelled.

    The route participates in the call's equality, which is what common-subexpression elimination
    uses — so anything carried there that varies with SPELLING rather than with the TYPE splits one
    call into two and DOUBLES real inference. That is a silent hit on the exact cost this engine
    exists to minimize: nothing fails, the query just runs the model twice per row."""
    server = _StubBackedServer(ask=_AlphaAsk())
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS)
        engine.sql(
            f"SELECT infer(content, 'q', {a}) AS x, infer(content, 'q', {b}) AS y FROM docs"
        ).to_arrow_table()
    ran = server.boolean_calls + server.constrained_calls
    assert ran == _DOCS.num_rows, f"{a!r} vs {b!r} ran {ran} inferences over {_DOCS.num_rows} rows"


def test_a_bare_path_relation_also_takes_an_alias_list(tmp_path: Path) -> None:
    """The same claim over chowder's OWN relation form.

    A bare path (`FROM 'docs/*.pdf'`, `FROM 's3://…/x.parquet'`) names a table here just as an
    identifier does, so it takes an AS-less column alias list the same way — but it is a string
    LITERAL in the token stream, not a word, so a guard that only recognises identifier relations
    walks straight past it. Worth its own test because the bare path is chowder's headline source
    syntax: this is the shape most likely to be hit in practice, not the least."""
    import pyarrow.parquet as pq

    src = tmp_path / "data.parquet"
    pq.write_table(pa.table({"a": [1, 2], "b": ["x", "y"], "c": [True, False]}), src)

    with chowder.Engine(progress=False) as engine:
        listed = engine.sql(f"SELECT * FROM '{src}' infer(x, y, BOOL)").to_arrow_table()
        assert listed.schema.names == ["x", "y", "bool"], "the alias list must survive verbatim"
        # The consequence the case-change causes: an unquoted identifier lower-cases, so this
        # resolves — against a corrupted `"BOOL"` it raises instead.
        assert (
            engine.sql(f"SELECT bool FROM '{src}' infer(x, y, BOOL)").to_arrow_table().num_rows == 2
        )


# Pin all root-type routes end to end: text BOOL uses the specialist, image BOOL
# uses constrained vision, TEXT is free-form, and other supported roots are constrained.


@pytest.mark.parametrize(
    ("schema_sql", "arrow_type", "value"),
    [
        # (schema as written in SQL, the envelope's `output` Arrow type, the decoded value)
        ("ENUM('positive', 'neutral', 'negative')", pa.string(), "positive"),
        ("INT", pa.int32(), 0),
        ("BIGINT", pa.int64(), 0),
        ("FLOAT", pa.float32(), 0.0),
        ("DOUBLE", pa.float64(), 0.0),
        ("ARRAY<VARCHAR>", pa.list_(pa.string()), ["x"]),
        ("DOUBLE[2]", pa.list_(pa.float64(), 2), [0.0, 0.0]),
        ("STRUCT<a VARCHAR>", None, {"a": "x"}),
    ],
)
def test_constrained_roots_decode_without_a_wrapping_struct(
    schema_sql: str, arrow_type: Any, value: Any
) -> None:
    """A root enum/scalar/array decodes straight into its own Arrow type.

    Before this, classification meant inventing a one-field struct and unwrapping `.output.<field>`;
    the invented name also leaked into the PROMPT (the schema is rendered into it), so it silently
    did prompt-engineering work for a field the caller never wanted."""
    query = f"SELECT infer(content, 'Classify', {schema_sql}) AS out FROM docs ORDER BY page"
    server = _StubBackedServer(ask=_AlphaAsk())
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS)
        assert "AiProjectExec" in engine._session.physical_plan_string(query)
        out = engine.sql(query).to_arrow_table()

    output_field = out.schema.field("out").type.field("output")
    if arrow_type is not None:
        assert output_field.type == arrow_type
    envs = out.column("out").to_pylist()
    assert [e["output"] for e in envs] == [value] * 3
    assert all(e["error"] is None for e in envs)
    if schema_sql.startswith("STRUCT"):
        assert all(e["confidence"] is not None for e in envs)
    else:
        assert all(e["confidence"] is None for e in envs)
    assert server.constrained_calls == 3
    assert server.boolean_calls == 0
    assert server.free_calls == 0


@pytest.mark.parametrize(
    ("schema_sql", "expected"),
    [
        ("TEXT", [("summary: alpha", 1), ("summary: beta", 1), ("summary: gamma", 1)]),
        ("ENUM('positive','negative')", [("positive", 3)]),
    ],
)
def test_generative_roots_compose_through_the_bare_udf(
    schema_sql: str, expected: list[tuple[str, int]]
) -> None:
    """The return-field plan must survive positions the projection rule cannot rewrite.

    A GROUP BY expression executes through DataFusion's stock scalar-UDF path. Cover one free and
    one constrained root so both plan metadata spellings are reconciled there, not only inside
    ``AiProjectExec``.
    """
    expression = f"infer(content, 'Q', {schema_sql})['output']"
    query = (
        f"SELECT {expression} AS value, count(*) AS n FROM docs "
        f"GROUP BY {expression} ORDER BY value"
    )
    # Provide three Arrow chunks; execution may coalesce them. This checks scalar-UDF
    # results and plan shape, not an observed physical invocation count.
    multibatch_docs = pa.Table.from_batches(_DOCS.to_batches(max_chunksize=1))
    with mock_backed_by(_AlphaAsk()) as engine:
        _register(engine, "docs", multibatch_docs)
        plan = engine._session.physical_plan_string(query)
        assert "AiProjectExec" not in plan, (
            f"GROUP BY unexpectedly used the projection rule:\n{plan}"
        )
        rows = engine.sql(query).to_arrow_table().to_pylist()

    assert [(row["value"], row["n"]) for row in rows] == expected


def test_text_root_is_free_form_and_sends_no_grammar() -> None:
    """`infer(..., TEXT)` is UNCONSTRAINED: no `response_format`, no schema in the prompt.

    A root `{"type":"string"}` grammar would also produce a Utf8 column — and would still be wrong:
    llama.cpp then forces a JSON-ESCAPED, quote-wrapped string (measured), so multi-paragraph prose
    spends its budget on escaping. The wire assertion below is what distinguishes the two."""
    query = "SELECT infer(content, 'Summarize', TEXT) AS out FROM docs ORDER BY page"
    server = _StubBackedServer(ask=_AlphaAsk())
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS)
        assert "AiProjectExec" in engine._session.physical_plan_string(query)
        out = engine.sql(query).to_arrow_table()

    assert out.schema.field("out").type.field("output").type == pa.string()
    envs = out.column("out").to_pylist()
    assert [e["output"] for e in envs] == ["summary: alpha", "summary: beta", "summary: gamma"]
    assert all(e["confidence"] == pytest.approx(0.81873075) for e in envs)
    assert all(e["error"] is None for e in envs)
    assert all(e["model"] is not None for e in envs)
    assert server.free_calls == 3
    assert server.constrained_calls == 0
    assert server.boolean_calls == 0


def test_text_root_shares_the_structured_model_not_a_new_route() -> None:
    """Free-form is a DECODING mode, not a route: it must pin the same weights a STRUCT call pins.

    Minting a third route would force the configured route table (and the Flight server's advertised
    endpoints) to carry an entry for a model it already serves."""
    assert _pinned_models("SELECT infer(content, 'Summarize', TEXT) AS e FROM docs") == {
        "structured"
    }


def test_free_form_and_constrained_do_not_share_a_cache_entry() -> None:
    """General infer cache keys include model, question, document, schema, modality, token
    budget and confidence contract. These calls must differ by schema discriminator and
    confidence method so constrained and free-form outputs cannot collide.

    Free-form contributes a fixed sentinel where a constrained call contributes BLAKE3 of its
    rendered JSON Schema; a collision would serve prose where a struct was declared."""
    server = _StubBackedServer(ask=_AlphaAsk())
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS)
        free = engine.sql(
            "SELECT infer(content, 'Q', TEXT) AS o FROM docs ORDER BY page"
        ).to_arrow_table()
        constrained = engine.sql(
            "SELECT infer(content, 'Q', STRUCT<a VARCHAR>) AS o FROM docs ORDER BY page"
        ).to_arrow_table()

    assert server.free_calls == 3 and server.constrained_calls == 3
    assert [e["output"] for e in free.column("o").to_pylist()] == [
        "summary: alpha",
        "summary: beta",
        "summary: gamma",
    ]
    assert [e["output"] for e in constrained.column("o").to_pylist()] == [{"a": "x"}] * 3


def test_free_form_text_in_where_rides_the_filter_conveyor() -> None:
    # Free-form TEXT predicates must use the conveyor too.
    query = (
        "SELECT page FROM docs "
        "WHERE infer(content, 'Summarize', TEXT).output LIKE '%alpha%' "
        "LIMIT 3"
    )
    with mock_backed_by(_AlphaAsk()) as engine:
        _register(engine, "docs", _DOCS)
        plan = engine._session.physical_plan_string(query)
        assert "AiFilterExec" in plan, f"free-form TEXT in WHERE did not ride the conveyor:\n{plan}"
        pages = engine.sql(query).to_arrow_table().column("page").to_pylist()

    # The mock echoes the document, so only the 'alpha' row's summary matches.
    assert pages == [0]


def test_a_truncated_free_form_generation_reports_its_own_budget_message() -> None:
    """Truncation is the ONLY completeness signal free-form has.

    Length-terminated constrained output may still be valid JSON; it remains non-cacheable
    independently of parse validity.
    Free-form truncation parses fine — it just stops mid-sentence — so the flag is load-bearing, and
    the advice must name a knob the caller actually has (not 'narrow the schema')."""
    server = _StubBackedServer(ask=_AlphaAsk())
    server.free_text = lambda content: "a very long answer that got cut off"
    server.truncate_free = True
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS)
        envs = (
            engine.sql("SELECT infer(content, 'Summarize', TEXT) AS o FROM docs")
            .to_arrow_table()
            .column("o")
            .to_pylist()
        )

    for env in envs:
        assert env["output"] is None, (
            "a truncated row must not present a partial answer as complete"
        )
        assert "truncated" in env["error"]
        assert "VARCHAR" in env["error"] and "narrow the schema" not in env["error"]


def test_a_bad_schema_argument_names_the_actual_mistake() -> None:
    """A constant NULL, a column, and a malformed type are three different mistakes.

    They used to share one message: `infer(doc, q, NULL)` reported "not a column or expression",
    naming something the caller had not written about a value that IS knowable at plan time and
    simply carries no schema. The parser's own errors also arrived double-prefixed
    ("infer schema: infer schema: ...") with Rust vocabulary in them ("got None").
    """
    with mock_backed_by() as engine:
        _register(engine, "docs", _DOCS)

        def error(query: str) -> str:
            with pytest.raises(Exception) as exc:
                engine._session.physical_plan_string(query)
            return str(exc.value)

        # A constant NULL is knowable at plan time — it just has no type in it.
        null_schema = error("SELECT infer(content, 'q', NULL) FROM docs")
        assert "is NULL" in null_schema
        assert "not a column or expression" not in null_schema
        for spelling in (
            "BOOLEAN",
            "VARCHAR",
            "ENUM",
            "INT",
            "BIGINT",
            "FLOAT",
            "DOUBLE",
            "ARRAY<T>",
            "T[]",
            "T[N]",
            "STRUCT<field T, ...>",
        ):
            assert spelling in null_schema, null_schema

        assert "not a column or expression" in error(
            "SELECT infer(content, 'q', content) FROM docs"
        )

        end_of_input = error("SELECT infer(content, 'q', 'STRUCT<a VARCHAR') FROM docs")
        assert end_of_input.count("infer schema:") == 1, end_of_input
        assert (
            "end of input" in end_of_input or "EOF" in end_of_input
        ) and "None" not in end_of_input

        # Unsupported spellings use the ordinary strict-parser/type error path. Chowder is
        # pre-release, so it carries no compatibility-specific replacement diagnostics.
        for unsupported in ("STRUCT(a INT)", "LIST<INT>", "INT64", "FLOAT64"):
            diagnostic = error(f"SELECT infer(content, 'q', '{unsupported}') FROM docs")
            assert diagnostic.count("infer schema:") == 1, diagnostic


def test_infer_field_names_follow_the_live_session_normalization_option() -> None:
    """The schema literal and field access use the same mutable DataFusion session policy."""
    with mock_backed_by() as engine:
        _register(engine, "docs", _DOCS)
        engine.sql("SET datafusion.sql_parser.enable_ident_normalization = false")

        query = (
            "SELECT infer(content, 'q', STRUCT<firstName VARCHAR>).output.firstName AS value "
            "FROM docs ORDER BY page"
        )
        relation = engine.sql(query)
        assert relation.schema.field("value").type == pa.string()
        assert relation.to_arrow_table().column("value").to_pylist() == ["x"] * 3

        cast = engine.sql("SELECT CAST(NULL AS STRUCT<firstName VARCHAR>) AS value")
        assert cast.schema.field("value").type.field("firstName").name == "firstName"


def test_infer_schema_canonicalization_preserves_exact_quoted_field_names() -> None:
    """Planning must not apply the display formatter's visible control-character escapes."""
    field_name = "line\nbreak"
    contract = f'STRUCT<"{field_name}" VARCHAR>'
    with mock_backed_by() as engine:
        _register(engine, "docs", _DOCS)
        inferred = (
            engine.sql(f"SELECT infer(content, 'q', {contract}) AS value FROM docs")
            .schema.field("value")
            .type.field("output")
            .type
        )
        cast = engine.sql(f"SELECT CAST(NULL AS {contract}) AS value").schema.field("value").type

    assert inferred.field(0).name == field_name
    assert cast.field(0).name == field_name


@pytest.mark.parametrize("array_spec", ["ARRAY<VARCHAR>", "VARCHAR[]"])
def test_every_array_spelling_reaches_the_same_type_end_to_end(array_spec: str) -> None:
    """Both spellings must be interchangeable through the whole path, not just the parser.

    `ARRAY<T>` and `T[]` are what DataFusion's own SQL accepts
    (`CAST(x AS VARCHAR[])`), so the schema argument spells an array the same way the
    surrounding query does. `T[]` needs the pre-parse pass: sqlparser cannot parse it
    in argument position at all.
    """
    query = f"SELECT infer(content, 'List the tags', {array_spec}) AS out FROM docs ORDER BY page"
    with mock_backed_by() as engine:
        _register(engine, "docs", _DOCS)
        assert "AiProjectExec" in engine._session.physical_plan_string(query)
        out = engine.sql(query).to_arrow_table()

    assert out.schema.field("out").type.field("output").type == pa.list_(pa.string())
    assert [e["output"] for e in out.column("out").to_pylist()] == [["x"]] * 3


def test_nested_fixed_array_binding_is_unambiguous_and_resource_bounded() -> None:
    with mock_backed_by() as engine:
        _register(engine, "docs", _DOCS)

        safe = engine.sql(
            "SELECT infer(content, 'q', STRUCT<a ARRAY<VARCHAR> >[5]) AS out FROM docs"
        )
        output = safe.schema.field("out").type.field("output").type
        assert pa.types.is_fixed_size_list(output)
        assert output.list_size == 5
        assert pa.types.is_struct(output.value_type)

        with pytest.raises(Exception, match="ambiguous"):
            engine.sql("SELECT infer(content, 'q', STRUCT<a ARRAY<VARCHAR>>[5]) AS out FROM docs")
        with pytest.raises(Exception, match="physical slots"):
            engine.sql("SELECT infer(content, 'q', DOUBLE[4097]) AS out FROM docs")


def test_enum_variants_require_sql_string_literals() -> None:
    with mock_backed_by() as engine:
        _register(engine, "docs", _DOCS)
        with pytest.raises(Exception, match="single-quoted"):
            engine.sql("SELECT infer(content, 'q', ENUM(Positive, Negative)) FROM docs")


@pytest.mark.parametrize(
    "schema,content,expected",
    [
        ("ENUM('positive','negative')", '"positive"', "positive"),
        (
            "STRUCT<label ENUM('positive','negative')>",
            '{"label":"positive"}',
            {"label": "positive"},
        ),
        ("ARRAY<INT>", "[1,2]", [1, 2]),
    ],
)
@pytest.mark.parametrize(
    "json_suffix,terminal_tokens",
    [("\r\n", []), ("\r\n", [("<|eot_id|>", -9.0)]), ("<|im_end|>", [])],
)
def test_trimmed_token_confidence_round_trips_through_cache(
    schema, content, expected, json_suffix, terminal_tokens
):
    import math

    from tests.engine._mock_inference import _chat_response

    def respond(kind, request):
        return 200, _chat_response(
            content,
            token_logprobs=[(" ", -5.0), (" \n" + content + json_suffix, -0.2), *terminal_tokens],
        )

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=respond)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = f"SELECT infer(content, 'Classify', {schema}) AS out FROM docs"
        first = engine.sql(query).to_arrow_table()
        second = engine.sql(query).to_arrow_table()
    assert server.constrained_calls == 1
    assert first.equals(second)
    row = first.column("out").to_pylist()[0]
    assert row["output"] == expected
    assert row["error"] is None
    confidences = row["confidence"]
    if not schema.startswith("STRUCT"):
        assert confidences is None
        return
    if isinstance(confidences, dict):
        confidences = list(confidences.values())
    elif not isinstance(confidences, list):
        confidences = [confidences]
    assert all(score == pytest.approx(math.exp(-0.2)) for score in confidences)


@pytest.mark.parametrize("raw", ['Reasoning: "positive"', '\u00a0"positive"', '"negative"'])
def test_unscored_enum_ignores_unalignable_logprobs_and_caches(raw):
    from tests.engine._mock_inference import _chat_response

    def respond(kind, request):
        return 200, _chat_response('"positive"', token_logprobs=[(raw, -0.2)])

    server = _StubBackedServer(ask=_AlphaAsk(), reject_request=respond)
    with mock_backed_by(server=server) as engine:
        _register(engine, "docs", _DOCS.slice(0, 1))
        query = "SELECT infer(content, 'Classify', ENUM('positive','negative')) AS out FROM docs"
        for _ in range(2):
            row = engine.sql(query).to_arrow_table().column("out").to_pylist()[0]
            assert row["output"] == "positive"
            assert row["confidence"] is None
            assert row["error"] is None
    assert server.constrained_calls == 1
