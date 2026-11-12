"""A starting model server (HTTP 503, empty body) is waited for, not a failed query."""

from __future__ import annotations

import http.server
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


@contextmanager
def starting_server(unavailable: int) -> Iterator[tuple[str, list[int]]]:
    """Answers its first `unavailable` requests with a bare 503, then a one-token chat reply."""
    statuses: list[int] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            if len(statuses) < unavailable:
                statuses.append(503)
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            statuses.append(200)
            entry = {"token": "true", "logprob": -0.1, "bytes": list(b"true"), "top_logprobs": []}
            data = json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "true"},
                            "logprobs": {"content": [entry]},
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_: Any) -> None:
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}", statuses
        finally:
            server.shutdown()


def test_boolean_rows_wait_for_a_starting_server() -> None:
    from chowder._native import AiServingRuntime, boolean_batch

    with starting_server(unavailable=2) as (url, statuses):
        out = boolean_batch(url, ["q?"], ["doc"], runtime=AiServingRuntime())
    assert out["output"] == [True] and out["error"] == [None]
    assert statuses == [503, 503, 200]


def test_infer_rows_wait_for_a_starting_server() -> None:
    from chowder._native import AiServingRuntime, infer_batch

    with starting_server(unavailable=2) as (url, statuses):
        out = infer_batch(url, ["q?"], ["doc"], None, runtime=AiServingRuntime())
    assert out["output_json"] == ["true"] and out["error"] == [None]
    assert statuses == [503, 503, 200]
