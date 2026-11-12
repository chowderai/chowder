"""``infer(..., BOOLEAN)`` through ``chowder.serve()`` to a classifier behind ``/classify``.

A served Boolean route configured with a classifier contract (the ``chowder.classifier.*`` keys of
a classifier GGUF, as JSON) renders and tokenizes each row exactly as a local Engine does from the
GGUF, sends the token ids to the server's ``/classify`` (one row per request, or as lists), and
returns the same envelope: the label (``unknown`` → NULL), its probability as the confidence, and
all three ``probabilities``. Every model file a served route uses is read and checked against its
pin once, at startup; nothing on disk is read again.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import chowder
import pyarrow as pa
import pytest
from chowder.serving import SecurityConfig

from tests._boolean_classifier import (
    USER_TEMPLATE,
    MockClassifierServer,
    classifier_engine,
    decode,
    write_classifier_gguf,
)
from tests.engine.test_remote_infer_lists import serving

DOCUMENTS = ["A sunny day.", "A rainy day.", "A day.", "x" * 400 + " sunny tail."]
QUERY = "SELECT i, infer(d, 'Is it sunny?', BOOLEAN) AS r FROM t ORDER BY i"


def verdict(document: str) -> tuple[float, float, float]:
    if "sunny" in document:
        return (0.8, 0.15, 0.05)
    if "rainy" in document:
        return (0.1, 0.85, 0.05)
    return (0.2, 0.1, 0.7)


def contract_file(tmp_path: Path, *, max_prompt_tokens: int = 12288) -> Path:
    """The tiny classifier GGUF's contract, exported as the operator tool writes it."""
    from chowder.llm.gguf_meta import read_classifier_contract

    gguf = write_classifier_gguf(tmp_path / "classifier.gguf", max_prompt_tokens=max_prompt_tokens)
    with gguf.open("rb") as stream:
        contract = read_classifier_contract(stream)
    out = tmp_path / "contract.json"
    out.write_text(json.dumps(contract, sort_keys=True))
    return out


def classifier_route(url: str, contract: Path, *, rows: int = 1) -> dict[str, Any]:
    return {
        "url": url,
        "model": "srv-classifier",
        "concurrency": 4,
        "dialect": "vllm",
        "served_model": "chowder-classifier",
        "batch_rows": rows,
        "batch_requests": 2,
        "classifier_contract_path": str(contract),
        "classifier_contract_sha256": hashlib.sha256(contract.read_bytes()).hexdigest(),
    }


def rows(engine: Any, documents: list[str]) -> list[dict[str, Any]]:
    t = pa.table({"i": list(range(len(documents))), "d": documents})  # noqa: F841 - SQL reads t
    table = engine.sql(QUERY).to_arrow_table()
    return [row["r"] for row in table.to_pylist()]


@contextmanager
def served(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    rows: int = 1,
    max_prompt_tokens: int = 60,
    **mock: Any,
) -> Iterator[tuple[Any, MockClassifierServer, Path]]:
    contract = contract_file(tmp_path, max_prompt_tokens=max_prompt_tokens)
    upstream = MockClassifierServer(verdict, **mock)
    upstream.start()
    try:
        endpoints = {"infer:bool": classifier_route(upstream.url, contract, rows=rows)}
        with serving(endpoints, monkeypatch), chowder.Engine(progress=False) as engine:
            yield engine, upstream, contract
    finally:
        upstream.stop()


def comparable(envelope: dict[str, Any], *, approx: bool = False) -> dict[str, Any]:
    probabilities = None if envelope["probabilities"] is None else dict(envelope["probabilities"])
    confidence = envelope["confidence"]
    if approx:
        confidence = pytest.approx(confidence)
        probabilities = None if probabilities is None else pytest.approx(probabilities)
    return {
        "output": envelope["output"],
        "error": envelope["error"],
        "confidence": confidence,
        "probabilities": probabilities,
    }


@pytest.mark.parametrize("list_rows", [1, 4])
def test_a_served_classifier_matches_a_local_engine_row_for_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, list_rows: int
) -> None:
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    with classifier_engine(local_dir, verdict, max_prompt_tokens=60) as (engine, llama):
        local = rows(engine, DOCUMENTS)
        local_ids = {
            decode(r["prompt"]): r["prompt"] for r in llama.requests if r["path"] == "/completion"
        }
    with served(tmp_path, monkeypatch, rows=list_rows, delay=0.2) as (engine, upstream, _):
        remote = rows(engine, DOCUMENTS)
    classify = [r for r in upstream.requests if r["path"] == "/classify"]
    served_ids = {decode(ids): ids for r in classify for ids in r["input"]}

    assert [comparable(e) for e in remote] == [comparable(e, approx=True) for e in local]
    assert [e["output"] for e in remote] == [True, False, None, True]
    assert remote[2]["error"] is None  # unknown is NULL with no error
    assert remote[0]["model"] == "srv-classifier"
    # The same token ids, from the same contract, including the left-truncated long row.
    assert served_ids == local_ids
    long_prompt = next(p for p in served_ids if "tail" in p)
    assert len(served_ids[long_prompt]) == 60
    assert long_prompt.endswith("Is it sunny?\n\nThe answer is:<a>")
    assert all(r["model"] == "chowder-classifier" and r["use_activation"] is True for r in classify)
    if list_rows > 1:
        assert max(len(r["input"]) for r in classify) > 1


def test_input_tokens_are_each_rows_own_id_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with served(tmp_path, monkeypatch, rows=4) as (engine, upstream, _):
        envelopes = rows(engine, DOCUMENTS[:2])
    sent = {decode(ids): len(ids) for r in upstream.requests for ids in r["input"]}
    expected = sorted(sent.values())
    assert sorted(e["input_tokens"] for e in envelopes) == expected


def test_a_server_whose_label_order_differs_is_a_row_error_not_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with served(tmp_path, monkeypatch, classify_labels=("false", "true", "unknown")) as (
        engine,
        _,
        _,
    ):
        sunny, _rainy, silent, _long = rows(engine, DOCUMENTS)
    assert sunny["output"] is None and sunny["probabilities"] is None
    assert sunny["error"] is not None and "label" in sunny["error"]
    # Where the server agrees (unknown), the row stands.
    assert silent["error"] is None and dict(silent["probabilities"])["unknown"] == pytest.approx(
        0.7
    )


def test_the_contract_is_read_once_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with served(tmp_path, monkeypatch, max_prompt_tokens=12288) as (engine, upstream, contract):
        changed = json.loads(contract.read_text())
        changed["user_template"] = "SWAPPED {document} / {proposition}"
        contract.write_text(json.dumps(changed))
        rows(engine, DOCUMENTS[:1])
    prompt = decode(upstream.requests[-1]["input"][0])
    assert "SWAPPED" not in prompt
    assert (
        prompt
        == "<s>" + USER_TEMPLATE.format(document="A sunny day.", proposition="Is it sunny?") + "<a>"
    )


def _build(endpoint: dict[str, Any]) -> Any:
    from chowder.engine._flight import build_flight_server

    return build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer:bool": endpoint},
    )


def test_a_contract_that_is_not_its_pin_is_refused_at_startup(tmp_path: Path) -> None:
    contract = contract_file(tmp_path)
    endpoint = classifier_route("http://unused", contract)
    _build(endpoint).shutdown()
    with pytest.raises(ValueError, match="classifier contract does not match"):
        _build({**endpoint, "classifier_contract_sha256": "0" * 64})
    with pytest.raises(ValueError, match="needs a vllm endpoint"):
        _build({**endpoint, "dialect": "llama.cpp"})
    with pytest.raises(ValueError, match="chat_template_path does not apply"):
        _build({**endpoint, "chat_template_path": str(contract)})
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({**json.loads(contract.read_text()), "truncation": "right"}))
    with pytest.raises(ValueError, match="truncation"):
        _build(classifier_route("http://unused", broken))


def test_a_template_beside_a_tokenizer_config_needs_that_config_pinned(tmp_path: Path) -> None:
    from tests.engine.test_tokenize import _tokenizer_path

    tokenizer = Path(_tokenizer_path(tmp_path))
    template = tmp_path / "chat_template.jinja"
    template.write_text("{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}")
    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps({"bos_token": "<s>"}))

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    endpoint = {
        "url": "http://unused",
        "dialect": "vllm",
        "served_model": "m",
        "batch_rows": 4,
        "tokenizer_path": str(tokenizer),
        "tokenizer_sha256": sha(tokenizer),
        "chat_template_path": str(template),
        "chat_template_sha256": sha(template),
    }
    with pytest.raises(ValueError, match=r"tokenizer config .* needs its tokenizer_config_sha256"):
        _build(endpoint)
    with pytest.raises(ValueError, match="tokenizer config does not match"):
        _build({**endpoint, "tokenizer_config_sha256": "0" * 64})
    _build({**endpoint, "tokenizer_config_sha256": sha(config)}).shutdown()
