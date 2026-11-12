"""A tiny Boolean classifier GGUF and a mock llama-server ``/completion`` for hermetic tests.

The GGUF carries a real ``chowder.classifier.*`` contract (no weights): a character tokenizer whose
label words and chat markers are added tokens, a one-line chat template and the Bitsy user-turn
template. The mock decodes the prompt ids it receives back to text with the same vocabulary, finds
the document, and answers with label probabilities the way llama-server's post-sampling
``top_probs`` do — so the real Rust transport's rendering, tokenization, request and readout are
all exercised.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import os
import struct
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from tests._gguf import gguf_bytes, gguf_string, kv_str_array, kv_string, kv_u32

_ARRAY = 9
_INT32 = 5

CHARS = [chr(c) for c in range(0x20, 0x7F)] + ["\n"]
TRUE, FALSE, UNKNOWN, BOS, GEN = range(len(CHARS), len(CHARS) + 5)
ADDED = {TRUE: "true", FALSE: "false", UNKNOWN: "unknown", BOS: "<s>", GEN: "<a>"}
USER_TEMPLATE = (
    "Decide using only the document below.\n\n## Document:\n{document}\n\n"
    "## Proposition:\n{proposition}\n\nThe answer is:"
)
CHAT_TEMPLATE = (
    "<s>{% for m in messages %}{{ m.content }}{% endfor %}"
    "{% if add_generation_prompt %}<a>{% endif %}"
)


def tokenizer_json() -> str:
    added = [
        {
            "id": token,
            "content": text,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": text.startswith("<"),
        }
        for token, text in ADDED.items()
    ]
    return json.dumps(
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": added,
            "normalizer": None,
            "pre_tokenizer": {
                "type": "Split",
                "pattern": {"Regex": "(?s)."},
                "behavior": "Isolated",
                "invert": False,
            },
            "post_processor": None,
            "decoder": None,
            "model": {
                "type": "WordLevel",
                "vocab": {c: i for i, c in enumerate(CHARS)},
                "unk_token": "?",
            },
        }
    )


def decode(ids: list[int]) -> str:
    return "".join(ADDED.get(i) or CHARS[i] for i in ids)


def _kv_i32_array(key: str, values: list[int]) -> bytes:
    body = struct.pack("<I", _INT32) + struct.pack("<Q", len(values))
    body += b"".join(struct.pack("<i", v) for v in values)
    return gguf_string(key) + struct.pack("<I", _ARRAY) + body


def write_classifier_gguf(path: Path, *, max_prompt_tokens: int = 12288) -> Path:
    prefix = "chowder.classifier."
    path.write_bytes(
        gguf_bytes(
            [
                kv_string("general.architecture", "qwen35"),
                kv_u32("qwen35.embedding_length", 64),
                kv_string(prefix + "contract", "chowder-classifier-v1"),
                kv_str_array(prefix + "labels", ["true", "false", "unknown"]),
                _kv_i32_array(prefix + "label_token_ids", [TRUE, FALSE, UNKNOWN]),
                kv_string(prefix + "user_template", USER_TEMPLATE),
                kv_string(prefix + "chat_template", CHAT_TEMPLATE),
                kv_string(prefix + "hf_tokenizer", tokenizer_json()),
                kv_string(prefix + "hf_tokenizer_config", "{}"),
                kv_u32(prefix + "max_prompt_tokens", max_prompt_tokens),
                kv_string(prefix + "truncation", "left"),
            ]
        )
    )
    return path


def document_of(prompt: str) -> str:
    """The document in a rendered prompt; a left-truncated prompt has lost its header."""
    head = prompt.split("\n\n## Proposition:", 1)[0]
    return head.split("## Document:\n", 1)[-1]


class MockClassifierServer:
    """Answers ``/completion`` (llama-server, the classifier GGUF) and ``/classify`` (a pooling
    server serving the checkpoint, as vLLM does) with label probabilities chosen by
    ``verdict(document)``. ``classify_labels`` are the class names the pooling server reports."""

    def __init__(
        self,
        verdict: Callable[[str], tuple[float, float, float]],
        *,
        classify_labels: tuple[str, ...] = ("true", "false", "unknown"),
        delay: float = 0.0,
    ) -> None:
        self.verdict = verdict
        self.classify_labels = classify_labels
        self.delay = delay
        self.requests: list[dict[str, Any]] = []
        self._server: http.server.ThreadingHTTPServer | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def start(self) -> None:
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                outer.requests.append({"path": self.path, **req})
                if self.path == "/classify":
                    time.sleep(outer.delay)  # lets concurrent rows wait for a list
                    data = []
                    for index, ids in enumerate(req["input"]):
                        probs = list(outer.verdict(document_of(decode(ids))))
                        best = max(range(len(probs)), key=probs.__getitem__)
                        data.append(
                            {
                                "index": index,
                                "label": outer.classify_labels[best],
                                "probs": probs,
                                "num_classes": len(probs),
                            }
                        )
                    tokens = sum(len(ids) for ids in req["input"])
                    status, payload = (
                        200,
                        {"data": data, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}},
                    )
                elif self.path != "/completion":
                    status, payload = 404, {"error": {"message": f"no route {self.path}"}}
                else:
                    probs = outer.verdict(document_of(decode(req["prompt"])))
                    top = [
                        {"id": token, "token": ADDED[token], "prob": p}
                        for token, p in zip((TRUE, FALSE, UNKNOWN), probs, strict=True)
                    ]
                    top.sort(key=lambda t: -t["prob"])
                    status, payload = (
                        200,
                        {
                            "content": top[0]["token"],
                            "completion_probabilities": [{"top_probs": top}],
                            "timings": {
                                "prompt_n": len(req["prompt"]),
                                "prompt_ms": 1.0,
                                "predicted_n": 1,
                                "predicted_ms": 0.1,
                            },
                        },
                    )
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


@contextlib.contextmanager
def classifier_engine(
    tmp_path: Path, verdict: Callable[[str], tuple[float, float, float]], **gguf: Any
) -> Iterator[tuple[Any, MockClassifierServer]]:
    """A local ``chowder.Engine`` whose Boolean model is the tiny classifier, served by the mock."""
    import chowder

    gguf_path = write_classifier_gguf(tmp_path / "classifier.gguf", **gguf)
    server = MockClassifierServer(verdict)
    server.start()
    keys = ("CHOWDER_TEST_BOOLEAN_MODEL_FILE", "CHOWDER_TEST_LLAMA_SERVER_URL", "CHOWDER_CACHE_DIR")
    prior = {key: os.environ.get(key) for key in keys}
    os.environ["CHOWDER_TEST_BOOLEAN_MODEL_FILE"] = str(gguf_path)
    os.environ["CHOWDER_TEST_LLAMA_SERVER_URL"] = server.url
    os.environ["CHOWDER_CACHE_DIR"] = str(tmp_path / "cache")
    try:
        engine = chowder.Engine()
        try:
            yield engine, server
        finally:
            engine.close()
    finally:
        server.stop()
        for key, value in prior.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
