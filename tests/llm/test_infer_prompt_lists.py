"""`infer` and Boolean rows as vLLM `/v1/completions` prompt lists, against a fake vLLM.

The fake renders chat requests with the same ChatML template the transport renders, tokenizes like
the fixture's byte-level tokenizer, and answers each row the same way through chat and through a
list, so a row's result must not depend on which path carried it.
"""

from __future__ import annotations

import http.server
import json
import math
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tests._served_files import snapshot

ADDED = ["<|im_start|>", "<|im_end|>", "true", "false"]
CHATML = (
    "{%- for message in messages %}\n"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content.strip() + '<|im_end|>\\n' }}\n"
    "{%- endfor %}\n"
    "{%- if add_generation_prompt %}\n"
    "{{- '<|im_start|>assistant\\n' }}\n"
    "{%- if enable_thinking is defined and enable_thinking is false %}\n"
    "{{- '<think>\\n\\n</think>\\n\\n' }}\n"
    "{%- endif %}\n"
    "{%- endif %}"
)
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


def _alphabet() -> list[str]:
    """GPT-2's byte-level alphabet: byte `b`'s character, in vocabulary (id) order."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1)]
    printable += range(ord("®"), ord("ÿ") + 1)
    return [chr(c) for c in printable] + [chr(256 + i) for i in range(256 - len(printable))]


def _byte_ids() -> dict[int, int]:
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1)]
    printable += range(ord("®"), ord("ÿ") + 1)
    rest = [b for b in range(256) if b not in printable]
    return {b: i for i, b in enumerate([*printable, *rest])}


BYTE_IDS = _byte_ids()
ADDED_IDS = {token: 256 + i for i, token in enumerate(ADDED)}


def encode(text: str, added_tokens: list[str] = ADDED) -> list[int]:
    """Exactly the fixture tokenizer: an added token wherever one starts, else one id per byte."""
    ids: list[int] = []
    i = 0
    while i < len(text):
        added = next((t for t in added_tokens if text.startswith(t, i)), None)
        if added is not None:
            ids.append(ADDED_IDS[added])
            i += len(added)
        else:
            ids.extend(BYTE_IDS[b] for b in text[i].encode())
            i += 1
    return ids


def chat_render(content: str, *, thinking_block: bool = True) -> str:
    think = "<think>\n\n</think>\n\n" if thinking_block else ""
    return f"<|im_start|>user\n{content.strip()}<|im_end|>\n<|im_start|>assistant\n{think}"


@pytest.fixture
def model_files(tmp_path: Path) -> dict[str, Any]:
    alphabet = _alphabet()
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": ADDED_IDS[t],
                "content": t,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": t.startswith("<|"),
            }
            for t in ADDED
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "vocab": {c: i for i, c in enumerate(alphabet)},
            "merges": [],
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
        },
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (tmp_path / "chat_template.jinja").write_text(CHATML)
    return {
        "tokenizer_path": str(tmp_path / "tokenizer.json"),
        "chat_template_path": str(tmp_path / "chat_template.jinja"),
    }


def _answer(prompt_or_content: str, structured: bool) -> str:
    if structured:
        return json.dumps({"answer": "é" if "accent" in prompt_or_content else "plain"})
    return "true" if "sky" in prompt_or_content else "false"


def _logprob(position: int) -> float:
    return -0.05 * (position + 1)


@contextmanager
def fake_vllm(
    *,
    mismatch: bool = False,
    tokenize_status: int = 200,
    tokenize_delay: float = 0.0,
    other_vocabulary: bool = False,
    tokenize_body: bytes | None = None,
    structured_answer: str | None = None,
) -> Iterator[tuple[str, list]]:
    """`other_vocabulary` serves a model whose vocabulary is not the fixture's (its labels are
    plain bytes), as a stale local tokenizer would see it."""
    requests: list[tuple[str, Any]] = []
    served = [t for t in ADDED if t.startswith("<|")] if other_vocabulary else ADDED

    def answer(content: str, structured: bool) -> str:
        return (
            structured_answer
            if structured and structured_answer is not None
            else _answer(content, structured)
        )

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            status, reply = 200, {}
            if self.path == "/tokenize":
                time.sleep(tokenize_delay)
                if tokenize_status != 200:
                    status, reply = tokenize_status, {"error": "starting"}
                elif "messages" in body:
                    content = body["messages"][0]["content"]
                    rendered = chat_render(content, thinking_block=not mismatch)
                    reply = {"tokens": encode(rendered, served)}
                else:
                    reply = {"tokens": encode(body["prompt"], served)}
            elif self.path == "/v1/completions":
                prompts = body["prompt"]
                if any("row bad" in p for p in prompts):
                    status, reply = 400, {"error": {"message": "rejected row", "code": 400}}
                else:
                    structured = "structured_outputs" in body
                    choices = []
                    for i, prompt in enumerate(prompts):
                        ids = encode(answer(prompt, structured))
                        choices.append(
                            {
                                "index": i,
                                "text": answer(prompt, structured),
                                "finish_reason": "stop",
                                "logprobs": {
                                    "tokens": [f"token_id:{t}" for t in ids],
                                    "token_logprobs": [_logprob(p) for p in range(len(ids))],
                                    "top_logprobs": [
                                        {f"token_id:{t}": _logprob(p), "token_id:256": -9.0}
                                        for p, t in enumerate(ids)
                                    ],
                                },
                            }
                        )
                    reply = {
                        "choices": choices,
                        "usage": {"prompt_tokens": sum(len(encode(p)) for p in prompts)},
                    }
            else:  # /v1/chat/completions
                content = body["messages"][0]["content"]
                if "row bad" in content:
                    status, reply = 400, {"error": {"message": "rejected row", "code": 400}}
                else:
                    structured = "response_format" in body
                    text = answer(content, structured)
                    entries = []
                    for p, t in enumerate(encode(text)):
                        raw = (
                            list(ADDED[t - 256].encode())
                            if t >= 256
                            else [b for b, i in BYTE_IDS.items() if i == t]
                        )
                        entry = {
                            "token": bytes(raw).decode("utf-8", "replace"),
                            "logprob": _logprob(p),
                            "bytes": raw,
                        }
                        alt = {
                            "token": "<|im_start|>",
                            "logprob": -9.0,
                            "bytes": list(b"<|im_start|>"),
                        }
                        entries.append({**entry, "top_logprobs": [entry, alt]})
                    reply = {
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": text},
                                "logprobs": {"content": entries},
                            }
                        ],
                        "usage": {
                            "prompt_tokens": len(encode(chat_render(content))),
                            "completion_tokens": len(entries),
                        },
                    }
            data = json.dumps(reply).encode()
            if self.path == "/tokenize" and tokenize_body is not None:
                data = tokenize_body
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_: Any) -> None:
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}", requests
        finally:
            server.shutdown()


def lists(files: dict[str, Any], *, rows: int = 4, requests: int = 2) -> dict[str, Any]:
    return {
        "dialect": "vllm",
        "served_model": "chowder-infer",
        "batch_rows": rows,
        "batch_requests": requests,
        "files": snapshot(**files),
    }


QUESTIONS = ["Is it about the weather above?"] * 10
DOCUMENTS = [f"document {i}: {'sky' if i % 3 else 'sea'} ✓" for i in range(10)]


def test_boolean_rows_share_lists_and_match_their_chat_results(model_files) -> None:
    from chowder._native import AiServingRuntime, boolean_batch

    runtime = AiServingRuntime(max_inflight=4)
    with fake_vllm() as (url, requests):
        chat = boolean_batch(url, QUESTIONS, DOCUMENTS, concurrency=4, runtime=runtime)
        listed = boolean_batch(
            url, QUESTIONS, DOCUMENTS, concurrency=4, runtime=runtime, **lists(model_files)
        )
    sent = [body for path, body in requests if path == "/v1/completions"]
    assert sum(len(body["prompt"]) for body in sent) == len(DOCUMENTS)
    assert all(len(body["prompt"]) <= 4 for body in sent)
    assert any(len(body["prompt"]) > 1 for body in sent), "rows share lists"
    assert all(
        body["add_special_tokens"] is False and body["return_tokens_as_token_ids"] for body in sent
    )
    assert all(body["max_tokens"] == 1 and body["logprobs"] == 2 for body in sent)
    for key in ("output", "confidence", "raw_token", "error", "prompt_n", "predicted_n"):
        assert listed[key] == chat[key], key
    assert listed["output"] == [i % 3 != 0 for i in range(10)]
    assert all(math.isclose(c, math.exp(-0.05)) for c in listed["confidence"])
    assert all(n and n > 0 for n in listed["prompt_n"])


def test_structured_rows_match_their_chat_output_and_confidence(model_files) -> None:
    from chowder._native import AiServingRuntime, infer_batch

    runtime = AiServingRuntime(max_inflight=4)
    documents = ["an accent row", "a plain row", "another accent"]
    questions = ["Extract the answer."] * 3
    schema = json.dumps(SCHEMA)
    with fake_vllm() as (url, requests):
        chat = infer_batch(url, questions, documents, schema, concurrency=4, runtime=runtime)
        listed = infer_batch(
            url, questions, documents, schema, concurrency=4, runtime=runtime, **lists(model_files)
        )
    sent = [body for path, body in requests if path == "/v1/completions"]
    assert sent and all(body["structured_outputs"]["json"] for body in sent)
    assert all(body["logprobs"] == 0 for body in sent)
    for key in (
        "output_json",
        "confidence_json",
        "confidence_error",
        "confidence_method",
        "truncated",
        "error",
        "prompt_n",
        "predicted_n",
    ):
        assert listed[key] == chat[key], key
    assert json.loads(listed["output_json"][0]) == {"answer": "é"}
    assert all(c is not None for c in listed["confidence_json"]), listed["confidence_error"]


def test_free_form_rows_send_no_schema_and_keep_output_token_counts(model_files) -> None:
    from chowder._native import AiServingRuntime, infer_batch

    runtime = AiServingRuntime(max_inflight=4)
    with fake_vllm() as (url, requests):
        listed = infer_batch(
            url,
            ["Say it."] * 2,
            ["sky", "sea"],
            None,
            concurrency=4,
            runtime=runtime,
            **lists(model_files),
        )
    sent = [body for path, body in requests if path == "/v1/completions"]
    assert sent and all("structured_outputs" not in body for body in sent)
    assert listed["output_json"] == ["true", "false"]
    assert listed["predicted_n"] == [1, 1]
    assert all(value is not None for value in listed["confidence_json"])
    assert listed["confidence_error"] == [None, None]
    assert all("logprobs" in body for body in sent)


def test_a_rejected_row_errors_alone(model_files) -> None:
    from chowder._native import AiServingRuntime, boolean_batch

    runtime = AiServingRuntime(max_inflight=4)
    documents = ["sky one", "row bad", "sky two", "sea three"]
    with fake_vllm() as (url, _):
        listed = boolean_batch(
            url,
            ["q?"] * 4,
            documents,
            concurrency=4,
            runtime=runtime,
            **lists(model_files, rows=4, requests=1),
        )
    assert listed["output"] == [True, None, True, False]
    assert [e is not None for e in listed["error"]] == [False, True, False, False]


def test_conformance_accepts_matching_rendering_and_says_why_otherwise(model_files) -> None:
    from chowder._native import AiServingRuntime, prompt_list_conformance

    runtime = AiServingRuntime()
    paths = (snapshot(**model_files),)
    with fake_vllm() as (url, _):
        assert prompt_list_conformance(url, "chowder-infer", *paths, runtime=runtime) is None
    with fake_vllm(mismatch=True) as (url, _):
        retryable, reason = prompt_list_conformance(url, "chowder-infer", *paths, runtime=runtime)
        assert not retryable and "tokenizes differently" in reason
    with fake_vllm(tokenize_status=503) as (url, _):
        retryable, reason = prompt_list_conformance(url, "chowder-infer", *paths, runtime=runtime)
        assert retryable and "503" in reason
    # A route the server does not serve is an answer, not "not reachable yet": refused, logged.
    with fake_vllm(tokenize_status=404, tokenize_body=b"") as (url, _):
        retryable, reason = prompt_list_conformance(url, "chowder-infer", *paths, runtime=runtime)
        assert not retryable and "404" in reason and "POST /tokenize" in reason


def test_a_tokenizer_that_is_not_byte_level_is_refused(model_files, tmp_path: Path) -> None:
    from chowder._native import AiServingRuntime, prompt_list_conformance

    word_level = tmp_path / "word_level.json"
    word_level.write_text(
        json.dumps(
            {
                "version": "1.0",
                "truncation": None,
                "padding": None,
                "added_tokens": [],
                "normalizer": None,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": None,
                "decoder": None,
                "model": {
                    "type": "WordLevel",
                    "vocab": {"▁hello": 0, "<unk>": 1},
                    "unk_token": "<unk>",
                },
            }
        )
    )
    with fake_vllm() as (url, _):
        retryable, reason = prompt_list_conformance(
            url,
            "chowder-infer",
            snapshot(
                chat_template_path=model_files["chat_template_path"], tokenizer_path=word_level
            ),
            runtime=AiServingRuntime(),
        )
    assert not retryable and "not byte-level" in reason


def test_a_local_tokenizer_that_is_not_the_served_vocabulary_is_refused(model_files) -> None:
    """The server's own two tokenizations agree, but the local tokenizer reads ids differently:
    returned ids would be decoded with the wrong vocabulary, so lists are refused."""
    from chowder._native import AiServingRuntime, prompt_list_conformance

    paths = (snapshot(**model_files),)
    with fake_vllm(other_vocabulary=True) as (url, _):
        retryable, reason = prompt_list_conformance(
            url, "chowder-infer", *paths, runtime=AiServingRuntime()
        )
    assert not retryable and "not the served model's vocabulary" in reason


def test_a_cancelled_query_stops_the_check(model_files) -> None:
    from chowder._native import AiServingRuntime, prompt_list_conformance

    paths = (snapshot(**model_files),)
    deadline = time.monotonic() + 0.2
    with fake_vllm(tokenize_delay=5.0) as (url, _):
        started = time.monotonic()
        with pytest.raises(InterruptedError):
            prompt_list_conformance(
                url,
                "chowder-infer",
                *paths,
                lambda: time.monotonic() > deadline,
                runtime=AiServingRuntime(),
            )
    assert time.monotonic() - started < 2.0


def test_root_enum_chat_and_prompt_lists_share_direct_prompt_and_label_scoring(model_files):
    from chowder._native import AiServingRuntime, infer_batch

    runtime = AiServingRuntime(max_inflight=4)
    schema = json.dumps({"type": "string", "enum": ["café positive", "mostly negative"]})
    with fake_vllm(structured_answer='"café positive"') as (url, requests):
        chat = infer_batch(url, ["Classify"], ["a review"], schema, concurrency=4, runtime=runtime)
        listed = infer_batch(
            url,
            ["Classify"],
            ["a review"],
            schema,
            concurrency=4,
            runtime=runtime,
            **lists(model_files),
        )
    for key in ("output_json", "confidence_json", "confidence_error", "confidence_method"):
        assert chat[key] == listed[key]
    assert json.loads(chat["output_json"][0]) == "café positive"
    assert 0.0 < json.loads(chat["confidence_json"][0]) <= 1.0
    assert chat["confidence_error"] == [None]
    sent = [body for path, body in requests if path == "/v1/completions"]
    assert sent and all("JSON Schema" not in prompt for body in sent for prompt in body["prompt"])
    assert all(
        'Respond with exactly one of these JSON strings: "café positive", "mostly negative"'
        in prompt
        for body in sent
        for prompt in body["prompt"]
    )
