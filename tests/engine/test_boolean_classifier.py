"""``infer(..., BOOLEAN)`` through a three-way classifier GGUF, end to end on the real operators.

The tiny classifier GGUF and mock ``/completion`` server (``tests/_boolean_classifier.py``) exercise
the Rust transport's contract loading, prompt rendering, tokenization, left truncation, request and
readout, and the envelope's ``probabilities``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests._boolean_classifier import (
    BOS,
    FALSE,
    GEN,
    TRUE,
    UNKNOWN,
    USER_TEMPLATE,
    classifier_engine,
    decode,
    write_classifier_gguf,
)


def verdict(document: str) -> tuple[float, float, float]:
    if "sunny" in document:
        return (0.8, 0.15, 0.05)
    if "rainy" in document:
        return (0.1, 0.85, 0.05)
    return (0.2, 0.1, 0.7)


def _rows(engine, documents: list[str]) -> list[dict]:
    values = ", ".join(f"({i}, '{d}')" for i, d in enumerate(documents))
    table = engine.sql(
        f"SELECT i, infer(d, 'Is it sunny?', BOOLEAN) AS r FROM (VALUES {values}) AS t(i, d) "
        "ORDER BY i"
    ).to_arrow_table()
    return [row["r"] for row in table.to_pylist()]


def test_a_classifier_returns_the_label_its_probabilities_and_null_for_unknown(tmp_path: Path):
    with classifier_engine(tmp_path, verdict) as (engine, server):
        sunny, rainy, silent = _rows(engine, ["A sunny day.", "A rainy day.", "A day."])

    assert sunny["output"] is True
    assert sunny["confidence"] == pytest.approx(0.8)
    assert dict(sunny["probabilities"]) == pytest.approx(
        {"true": 0.8, "false": 0.15, "unknown": 0.05}
    )
    assert rainy["output"] is False
    # unknown is SQL NULL, with its probability as the confidence and no error.
    assert silent["output"] is None
    assert silent["error"] is None
    assert silent["confidence"] == pytest.approx(0.7)
    assert dict(silent["probabilities"])["unknown"] == pytest.approx(0.7)
    assert sunny["input_tokens"] > 0

    # The request: token ids of the rendered template, sampling restricted to the three labels.
    request = next(r for r in server.requests if "A sunny day." in decode(r["prompt"]))
    assert request["path"] == "/completion"
    assert request["prompt"][0] == BOS and request["prompt"][-1] == GEN
    expected = USER_TEMPLATE.format(document="A sunny day.", proposition="Is it sunny?")
    assert decode(request["prompt"]) == f"<s>{expected}<a>"
    assert request["logit_bias"] == [[TRUE, 100.0], [FALSE, 100.0], [UNKNOWN, 100.0]]
    assert request["top_k"] == 3 and request["post_sampling_probs"] is True


def test_probabilities_are_queryable_in_sql(tmp_path: Path):
    with classifier_engine(tmp_path, verdict) as (engine, _):
        table = engine.sql(
            "SELECT r.probabilities['unknown'] AS p_unknown, r.output IS NULL AS abstained FROM "
            "(SELECT infer(d, 'Is it sunny?', BOOLEAN) AS r FROM (VALUES ('A day.')) AS t(d))"
        ).to_arrow_table()
    [row] = table.to_pylist()
    assert row["p_unknown"] == pytest.approx(0.7)
    assert row["abstained"] is True


def test_a_long_document_is_cut_from_the_left_so_the_proposition_survives(tmp_path: Path):
    with classifier_engine(tmp_path, verdict, max_prompt_tokens=200) as (engine, server):
        [row] = _rows(engine, ["x" * 1000 + " sunny"])
    request = server.requests[-1]
    assert len(request["prompt"]) == 200
    assert decode(request["prompt"]).endswith("## Proposition:\nIs it sunny?\n\nThe answer is:<a>")
    assert row["output"] is True


def test_a_generative_boolean_model_keeps_no_probabilities():
    """A GGUF without a contract keeps the chat path (see test_rust_project_e2e / mocks)."""
    import tempfile

    from chowder.llm.gguf_meta import classifier_contract_of

    from tests._gguf import write_minimal_gguf

    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / "plain.gguf"
        write_minimal_gguf(plain)
        assert classifier_contract_of(str(plain)) is None
        contract = classifier_contract_of(str(write_classifier_gguf(Path(tmp) / "c.gguf")))
    assert contract is not None
    assert contract["labels"] == ["true", "false", "unknown"]
    assert contract["label_token_ids"] == [TRUE, FALSE, UNKNOWN]
    assert contract["max_prompt_tokens"] == 12288
    assert contract["truncation"] == "left"


def test_a_warm_pin_keeps_the_classifier_contract_of_its_cold_load(tmp_path: Path):
    """Review of #356: model, hash and classifier contract travel together. Replacing a generative
    GGUF with a classifier at the same path must not switch a warm resident to the classifier
    path (which would send /completion to the old model and cache under its hash); only a fresh
    cold load picks up the new contract with its new hash."""
    from chowder.engine._engine import _boolean_pin_factory
    from chowder.llm.model_spec import LlmModel, ModelProvenanceResolver
    from chowder.llm.models.boolean import classifier_contract

    from tests._gguf import write_minimal_gguf

    gguf = tmp_path / "boolean.gguf"
    write_minimal_gguf(gguf)  # generative: no chowder.classifier.* contract
    resident = {"warm": False}

    class _Lease:
        def release(self) -> None:
            pass

    class _Host:
        def pin(self, name: str, fn, vision: bool = False) -> tuple:
            if not resident["warm"]:
                fn()  # a cold load resolves the spec
                resident["warm"] = True
            return ("http://127.0.0.1:1", _Lease(), 4)

        def resident_satisfies(self, name: str, vision: bool = False) -> bool:
            return resident["warm"]

    def model_fn() -> LlmModel:
        return LlmModel(name="infer:bool", gguf_path=gguf)

    pin = _boolean_pin_factory(
        _Host(), ModelProvenanceResolver(model_fn, companion=classifier_contract)
    )
    *_, cold_hash, _, _, cold_contract = pin()
    assert cold_contract is None

    # Swap a classifier GGUF in at the same path while the old model stays resident.
    write_classifier_gguf(gguf)
    *_, warm_hash, _, _, warm_contract = pin()
    assert warm_contract is None, "a warm pin keeps its resident's (generative) contract"
    assert warm_hash == cold_hash, "and its resident's hash"

    # A fresh cold load (the resident evicted or restarted) picks up the classifier and its hash.
    resident["warm"] = False
    *_, new_hash, _, _, new_contract = pin()
    assert new_contract is not None and new_contract["key"] == new_hash
    assert new_hash != cold_hash
