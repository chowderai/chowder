"""The `vllm` embedding dialect of the native transport, against a fake vLLM server.

Text rows on a `vllm` endpoint coalesce into `input` lists in the serving runtime's shared batcher
while every row still completes on its own reply; images go as chat `messages`; the `llama.cpp`
dialect is unchanged. See src/ai/lists.rs.
"""

from __future__ import annotations

import base64
import http.server
import json
import re
import struct
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tests._served_files import snapshot

QWEN3_VL_PREFIX = "<|im_start|>system\nRepresent the user's input.<|im_end|>\n<|im_start|>user\n"
QWEN3_VL_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
# The fake tokenizer: whitespace pre-tokenization over an empty vocabulary, so one token per
# pre-token. The fake server counts with the same rule.
PRE_TOKEN = re.compile(r"\w+|[^\w\s]+")


def rendered(text: str) -> str:
    return f"{QWEN3_VL_PREFIX}{text}{QWEN3_VL_SUFFIX}"


def tokens(text: str) -> int:
    return len(PRE_TOKEN.findall(text))


def as_requested(reply: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    """Encode the reply's vectors as vLLM does for the request's `encoding_format`: base64 of
    little-endian float32, or plain numbers."""
    if body.get("encoding_format") != "base64" or "data" not in reply:
        return reply
    return {
        **reply,
        "data": [
            {
                **item,
                "embedding": base64.b64encode(
                    struct.pack(f"<{len(item['embedding'])}f", *item["embedding"])
                ).decode(),
            }
            for item in reply["data"]
        ],
    }


@pytest.fixture
def tokenizer_file(tmp_path: Path) -> Path:
    path = tmp_path / "tokenizer.json"
    path.write_text(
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
                "model": {"type": "WordLevel", "vocab": {"<unk>": 0}, "unk_token": "<unk>"},
            }
        )
    )
    return path


@contextmanager
def fake_vllm(*, delay: float = 0.0, miscount: bool = False) -> Iterator[tuple[str, list[Any]]]:
    """A vLLM `/v1/embeddings` stand-in. A list input gets one vector per item, `[len(item), 1,
    0]`; a chat payload gets `[0, 0, 1]`. Any list item containing "row bad" rejects the request."""
    requests: list[Any] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            time.sleep(delay)
            if "messages" in body:
                reply = {
                    "data": [{"index": 0, "embedding": [0, 0, 1]}],
                    "usage": {"prompt_tokens": 7},
                }
                status = 200
            else:
                inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
                if any("row bad" in text for text in inputs):
                    status, reply = 400, {"error": {"message": "rejected", "code": 400}}
                else:
                    status = 200
                    total = sum(tokens(text) for text in inputs) + (1 if miscount else 0)
                    reply = {
                        "data": [
                            {"index": i, "embedding": [len(text), 1, 0]}
                            for i, text in enumerate(inputs)
                        ],
                        "usage": {"prompt_tokens": total},
                    }
            data = json.dumps(as_requested(reply, body)).encode()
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


def embed(url: str, runtime: Any, texts: Any, *, images: Any = None, **kwargs: Any) -> Any:
    from chowder._native import embed_batch

    return embed_batch(
        url,
        texts,
        False,
        "qwen3-vl-chat-v1",
        concurrency=4,
        images=images,
        runtime=runtime,
        **kwargs,
    )


VLLM = {"dialect": "vllm", "served_model": "chowder-embed"}


def test_concurrent_text_rows_share_lists_and_complete_individually(tokenizer_file: Path) -> None:
    from chowder._native import AiServingRuntime

    runtime = AiServingRuntime(max_inflight=4)
    texts = [f"row {'a' * (i % 3 + 1)}" for i in range(12)]
    with fake_vllm(delay=0.05) as (url, requests):
        lists = {
            **VLLM,
            "batch_rows": 4,
            "batch_requests": 1,
            "files": snapshot("embed", tokenizer_path=tokenizer_file),
        }
        # One row per call, as the server's stream loop calls it: rows coalesce across calls.
        with ThreadPoolExecutor(len(texts)) as pool:
            results = list(pool.map(lambda text: embed(url, runtime, [text], **lists), texts))
    sizes = [len(body["input"]) for body in requests]
    assert max(sizes) <= 4 and len(requests) < len(texts) and sum(sizes) == len(texts)
    assert all(
        body["model"] == "chowder-embed" and body["use_activation"] is False for body in requests
    )
    for text, result in zip(texts, results, strict=True):
        assert result["error"] == [None]
        assert result["vector"] == [[len(rendered(text)), 1, 0]]
        assert result["processed_tokens"] == [tokens(rendered(text))]


def test_a_rejected_row_errors_alone() -> None:
    from chowder._native import AiServingRuntime

    runtime = AiServingRuntime(max_inflight=4)
    with fake_vllm() as (url, _):
        result = embed(
            url, runtime, ["row a", "row bad", "row b"], **VLLM, batch_rows=8, batch_requests=1
        )
    assert result["error"][0] is None and result["error"][2] is None
    assert result["error"][1] is not None and "rejected" in result["error"][1]
    assert result["vector"][1] is None and result["vector"][0] and result["vector"][2]


def test_token_counts_that_disagree_with_the_provider_are_unavailable(tokenizer_file: Path) -> None:
    from chowder._native import AiServingRuntime

    runtime = AiServingRuntime(max_inflight=4)
    with fake_vllm(miscount=True) as (url, _):
        result = embed(
            url,
            runtime,
            ["row a", "row b"],
            **VLLM,
            batch_rows=8,
            batch_requests=1,
            files=snapshot("embed", tokenizer_path=tokenizer_file),
        )
    assert result["error"] == [None, None] and all(result["vector"])
    assert result["processed_tokens"] == [None, None]


def test_vllm_images_are_chat_messages_one_per_request() -> None:
    from chowder._native import AiServingRuntime

    runtime = AiServingRuntime(max_inflight=4)
    jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF"
    with fake_vllm() as (url, requests):
        result = embed(url, runtime, [None, None], images=[jpeg, jpeg], **VLLM, batch_rows=8)
    assert result["vector"] == [[0, 0, 1], [0, 0, 1]] and result["processed_tokens"] == [7, 7]
    assert len(requests) == 2
    body = requests[0]
    assert body["model"] == "chowder-embed" and body["continue_final_message"] is True
    assert body["add_special_tokens"] is True and body["use_activation"] is False
    system, user, assistant = body["messages"]
    assert system == {
        "role": "system",
        "content": [{"type": "text", "text": "Represent the user's input."}],
    }
    assert user["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert user["content"][1] == {"type": "text", "text": ""}
    assert assistant == {"role": "assistant", "content": [{"type": "text", "text": ""}]}


def test_llama_cpp_dialect_is_unchanged() -> None:
    from chowder._native import AiServingRuntime

    runtime = AiServingRuntime(max_inflight=4)
    with fake_vllm() as (url, requests):
        result = embed(url, runtime, ["row a", "row b"], batch_rows=8, batch_requests=2)
    assert result["error"] == [None, None]
    assert sorted(json.dumps(body, sort_keys=True) for body in requests) == sorted(
        json.dumps({"input": rendered(text)}, sort_keys=True) for text in ("row a", "row b")
    )


def test_vllm_requires_a_served_model() -> None:
    from chowder._native import AiServingRuntime

    with pytest.raises(ValueError, match="served model"):
        embed("http://127.0.0.1:1", AiServingRuntime(), ["x"], dialect="vllm")


def test_list_rejection_retries_stay_within_the_one_row_budget() -> None:
    """Several rejected lists resend their rows one at a time through the runtime's one-row
    budget, never all at once (8 lists x 32 rows would otherwise be 256 requests in flight)."""
    from chowder._native import AiServingRuntime

    active = peak = 0
    lock = threading.Lock()
    # A retry is a lone row the fake already rejected inside a list; a list of one waiting row is
    # an ordinary list send, bounded separately by batch_requests.
    rejected: set[str] = set()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal active, peak
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            inputs = body["input"]
            with lock:
                single = len(inputs) == 1 and inputs[0] in rejected
                if len(inputs) > 1:
                    rejected.update(inputs)
            if single:
                with lock:
                    active += 1
                    peak = max(peak, active)
            try:
                time.sleep(0.02)
                if any("row bad" in text for text in inputs):
                    status, reply = 400, {"error": {"message": "rejected", "code": 400}}
                else:
                    status = 200
                    reply = {
                        "data": [
                            {"index": i, "embedding": [len(text), 1, 0]}
                            for i, text in enumerate(inputs)
                        ]
                    }
            finally:
                if single:
                    with lock:
                        active -= 1
            data = json.dumps(as_requested(reply, body)).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_: Any) -> None:
            pass

    budget = 2
    runtime = AiServingRuntime(max_inflight=budget)
    texts = [f"row bad {i}" if i % 8 == 0 else f"row {'a' * (i % 5 + 1)} {i}" for i in range(32)]
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with ThreadPoolExecutor(len(texts)) as pool:
            results = list(
                pool.map(
                    lambda text: embed(
                        url, runtime, [text], **VLLM, batch_rows=8, batch_requests=4
                    ),
                    texts,
                )
            )
        server.shutdown()
    assert 0 < peak <= budget, peak
    for text, result in zip(texts, results, strict=True):
        if "row bad" in text:
            assert result["error"][0] is not None and result["vector"] == [None]
        else:
            assert result["error"] == [None]
            assert result["vector"] == [[len(rendered(text)), 1, 0]]


@contextmanager
def scripted_vllm(delays: dict[str, float], reject: str) -> Iterator[tuple[str, list[Any]]]:
    """Lists or rows containing a `delays` key wait that long; ones containing `reject` are
    rejected (after their delay). Every request is recorded with its arrival time."""
    requests: list[Any] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            inputs = body["input"]
            requests.append((time.monotonic(), inputs))
            time.sleep(
                max([d for key, d in delays.items() if any(key in t for t in inputs)] or [0])
            )
            if any(reject in text for text in inputs):
                status, reply = 400, {"error": {"message": "rejected", "code": 400}}
            else:
                status = 200
                reply = {
                    "data": [
                        {"index": i, "embedding": [len(text), 1, 0]}
                        for i, text in enumerate(inputs)
                    ]
                }
            data = json.dumps(as_requested(reply, body)).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client cancelled this request

        def log_message(self, *_: Any) -> None:
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}", requests
        finally:
            server.shutdown()


def cancelled_after(seconds: float) -> Any:
    deadline = time.monotonic() + seconds
    return lambda: time.monotonic() > deadline


def test_a_list_nobody_waits_for_frees_its_slot() -> None:
    from chowder._native import AiServingRuntime

    runtime = AiServingRuntime(max_inflight=4)
    lists = {**VLLM, "batch_rows": 8, "batch_requests": 1}
    with scripted_vllm({"slow": 5.0}, reject="never") as (url, _):
        with pytest.raises(InterruptedError):
            embed(url, runtime, ["row slow"], cancel_check=cancelled_after(0.3), **lists)
        started = time.monotonic()
        result = embed(url, runtime, ["row a"], **lists)
        waited = time.monotonic() - started
    assert result["error"] == [None]
    assert waited < 2.0, f"the cancelled list held the only slot for {waited:.1f}s"


def test_rows_whose_callers_stopped_are_not_retried() -> None:
    """A rejected list keeps serving its live rows, but a row whose caller stopped waiting is not
    resent: it takes no permit and sends no request."""
    from chowder._native import AiServingRuntime

    runtime = AiServingRuntime(max_inflight=4)
    lists = {**VLLM, "batch_rows": 8, "batch_requests": 1}
    with (
        scripted_vllm({"warm": 0.5, "row": 1.0}, reject="bad") as (url, requests),
        ThreadPoolExecutor(3) as pool,
    ):
        # The occupant holds the only list slot, so the next two rows queue into one list,
        # sent at 0.5 s and rejected at 1.5 s; "row bad"'s caller stops at 0.8 s.
        occupant = pool.submit(embed, url, runtime, ["warm up"], **lists)
        time.sleep(0.1)
        stopped = pool.submit(
            embed, url, runtime, ["row bad"], cancel_check=cancelled_after(0.7), **lists
        )
        live = pool.submit(embed, url, runtime, ["row a"], **lists)
        assert occupant.result()["error"] == [None]
        with pytest.raises(InterruptedError):
            stopped.result()
        assert live.result()["error"] == [None]
    sent = [inputs for _, inputs in requests]
    assert [len(inputs) for inputs in sent] == [1, 2, 1], sent
    assert "row a" in sent[2][0], "only the live row is resent"
