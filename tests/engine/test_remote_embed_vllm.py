"""Remote `embed` through Chowder's server to a `vllm` upstream: text lists and chat-form images.

The client runs SQL against a Chowder Flight server whose embed endpoint declares the vllm
dialect; the server's native transport talks to a fake vLLM. See
src/ai/lists.rs.
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import socket
import struct
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder.serving import SecurityConfig

DIM = 4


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


@contextmanager
def fake_vllm(
    delay: float = 0.02, *, drop: bool = False, bearers: list[str] | None = None
) -> Iterator[tuple[str, list[Any]]]:
    """A vLLM embeddings server; with ``drop``, it closes every connection without answering."""
    requests: list[Any] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            if bearers is not None:
                bearers.append(self.headers.get("Authorization", ""))
            if drop:
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            time.sleep(delay)
            if "messages" in body:
                data = [{"index": 0, "embedding": [0.0, 0.0, 0.0, 1.0]}]
            else:
                data = [
                    {"index": i, "embedding": [float(len(text)), 1.0, 0.0, 0.0]}
                    for i, text in enumerate(body["input"])
                ]
            reply = json.dumps(
                as_requested({"data": data, "usage": {"prompt_tokens": 3}}, body)
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_: Any) -> None:
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}", requests
        finally:
            server.shutdown()


def vllm_embed(url: str, **extra: Any) -> dict[str, Any]:
    return {
        "url": url,
        "dim": DIM,
        "model": "srv-embed",
        "concurrency": 2,
        "prompt_contract": "qwen3-vl-chat-v1",
        "dialect": "vllm",
        "served_model": "chowder-embed",
        "supports_images": True,
        "batch_rows": 8,
        "batch_requests": 2,
        **extra,
    }


@contextmanager
def serving(endpoints: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    from chowder.engine._flight import build_flight_server

    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
    )
    try:
        port = server.port
        client = flight.FlightClient(f"grpc://127.0.0.1:{port}")
        try:
            client.wait_for_available(timeout=5)
        finally:
            client.close()
        monkeypatch.setenv("CHOWDER_REMOTE", "1")
        monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
        yield server
    finally:
        server.shutdown()


def test_text_rows_reach_vllm_as_lists_in_row_order(monkeypatch: pytest.MonkeyPatch) -> None:
    texts = [f"hello {'x' * i}" for i in range(40)]
    t = pa.table({"c": pa.array([*texts, None])})  # noqa: F841 - read by name in SQL
    with fake_vllm() as (url, requests), serving({"embed": vllm_embed(url)}, monkeypatch) as server:
        window = server._server_capabilities()["models"]["embed"]["ai_stream_window"]
        with chowder.Engine(progress=False) as engine:
            rows = engine.sql("SELECT embed(c) AS env FROM t").to_arrow_table()
    assert window == 32, "two lists of eight rows, plus one bounded ready-input window"
    envelopes = rows.column("env").to_pylist()
    assert envelopes[-1]["output"] is None
    # Vectors come back as base64 float32 (the same values, without their decimal text).
    assert {body["encoding_format"] for body in requests} == {"base64"}
    sizes = [len(body["input"]) for body in requests]
    assert sum(sizes) == len(texts) and max(sizes) <= 8 and len(requests) < len(texts)
    prompts = [prompt for body in requests for prompt in body["input"]]
    for text, envelope in zip(texts, envelopes, strict=False):
        (prompt,) = [p for p in prompts if f"user\n{text}<|im_end|>" in p]
        # The fake's raw vector is [len(prompt), 1, 0, 0]; the client normalizes it.
        output = envelope["output"]
        assert envelope["error"] is None and output[0] / output[1] == pytest.approx(len(prompt))


def test_images_reach_vllm_as_chat_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF"
    # Distinct bytes: identical images are deduplicated by the client before the server.
    t = pa.table({"img": pa.array([jpeg + b"1", jpeg + b"2"], pa.large_binary())})  # noqa: F841
    with fake_vllm() as (url, requests), serving({"embed": vllm_embed(url)}, monkeypatch) as server:
        assert "embed_image_input" in server._server_capabilities()["features"]
        with chowder.Engine(progress=False) as engine:
            rows = engine.sql("SELECT embed(img) AS env FROM t").to_arrow_table()
    assert [e["output"] for e in rows.column("env").to_pylist()] == [[0.0, 0.0, 0.0, 1.0]] * 2
    assert {body["encoding_format"] for body in requests} == {"base64"}
    assert [("messages" in body, body["model"]) for body in requests] == [
        (True, "chowder-embed")
    ] * 2


def test_read_images_are_read_by_the_client_and_only_embedded_remotely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server need not read plain sources: the client reads `read_images` itself and sends only
    the `embed` calls, so it works against a server whose only parsed source kind is documents."""
    from PIL import Image

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    for i, color in enumerate(("red", "green", "blue")):
        Image.new("RGB", (8 + i, 8), color).save(imgs / f"i{i}.png")
    with fake_vllm() as (url, requests), serving({"embed": vllm_embed(url)}, monkeypatch) as server:
        assert server._server_capabilities()["faces"]["sources"] == ["document"]
        with chowder.Engine(progress=False) as engine:
            assert engine.status()["mode"] == "remote"
            rows = engine.sql(
                f"SELECT source, embed(image) AS env FROM read_images('{imgs}/*.png') "
                "ORDER BY source"
            ).to_arrow_table()
        assert server.exchange_counts.get("parse", 0) == 0, "the server never read an image"
    assert rows.column("source").to_pylist() == [str(imgs / f"i{i}.png") for i in range(3)]
    assert [e["output"] for e in rows.column("env").to_pylist()] == [[0.0, 0.0, 0.0, 1.0]] * 3
    assert len(requests) == 3 and all("messages" in body for body in requests)


def test_read_text_lines_are_read_by_the_client_and_only_embedded_remotely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "a.txt").write_text("alpha\nbeta beta\n")
    with fake_vllm() as (url, requests), serving({"embed": vllm_embed(url)}, monkeypatch) as server:
        with chowder.Engine(progress=False) as engine:
            rows = engine.sql(
                f"SELECT content, embed(content) AS env FROM read_text('{logs}/*.txt') "
                "ORDER BY content"
            ).to_arrow_table()
        assert server.exchange_counts.get("parse", 0) == 0
    assert rows.column("content").to_pylist() == ["alpha", "beta beta"]
    envelopes = rows.column("env").to_pylist()
    assert all(e["error"] is None and e["output"] is not None for e in envelopes)
    assert sum(len(body["input"]) for body in requests) == 2


@pytest.mark.parametrize(
    ("route", "endpoint", "message"),
    [
        ("embed", {"dialect": "vllm"}, "served_model"),
        ("embed", {"dialect": "openai"}, "dialect"),
        ("infer", {"dialect": "vllm", "served_model": "m", "batch_rows": 4}, "tokenizer_path"),
        (
            "infer:bool",
            {"dialect": "vllm", "served_model": "m", "batch_rows": 4, "tokenizer_path": "t"},
            "chat_template_path",
        ),
        ("embed", {"batch_rows": 4}, "supported for vllm"),
        ("embed", {"batch_requests": 0}, "batch_requests"),
    ],
)
def test_upstream_settings_are_validated_at_build(route: str, endpoint: Any, message: str) -> None:
    from chowder.engine._flight import build_flight_server

    with pytest.raises(ValueError, match=message):
        build_flight_server(
            "grpc://127.0.0.1:0",
            security=SecurityConfig(),
            inference_endpoints={route: {"url": "http://unused", **endpoint}},
        )


def test_tokenizer_must_match_its_hash(tmp_path: Path) -> None:
    from chowder.engine._flight import build_flight_server

    from tests.engine.test_tokenize import _tokenizer_path

    tokenizer = Path(_tokenizer_path(tmp_path))
    digest = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    for expected, ok in ((digest, True), ("0" * 64, False)):
        endpoints = {
            "embed": vllm_embed(
                "http://unused", tokenizer_path=str(tokenizer), tokenizer_sha256=expected
            )
        }
        if ok:
            build_flight_server(
                "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
            ).shutdown()
        else:
            with pytest.raises(ValueError, match="tokenizer"):
                build_flight_server(
                    "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
                )


def test_rows_go_to_the_upstream_the_server_chooses(monkeypatch: pytest.MonkeyPatch) -> None:
    from chowder.engine._flight import InferenceUpstream

    t = pa.table({"c": [f"row {i}" for i in range(20)]})  # noqa: F841 - read by name in SQL
    bearers: list[str] = []
    with (
        fake_vllm() as (configured, configured_requests),
        fake_vllm(bearers=bearers) as (chosen, chosen_requests),
        serving({"embed": vllm_embed(configured)}, monkeypatch) as server,
    ):
        server._inference_upstream = lambda route, principal, failed=None, cancelled=None: (
            InferenceUpstream(chosen, "chosen-key")
        )
        with chowder.Engine(progress=False) as engine:
            rows = engine.sql("SELECT embed(c) AS env FROM t").to_arrow_table()
        assert all(env["error"] is None for env in rows.column("env").to_pylist())
        assert configured_requests == [] and chosen_requests
        assert set(bearers) == {"Bearer chosen-key"}
        # The exchange released the chosen upstream's connections when it ended.
        assert server._ai_resource_holds == {}
        assert set(server._ai_resources) <= set(server._configured_upstreams().values())


def test_a_dropped_connection_is_sent_once_more_to_a_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder.engine._flight import InferenceUpstream

    t = pa.table({"c": [f"row {i}" for i in range(20)]})  # noqa: F841 - read by name in SQL
    replaced: list[InferenceUpstream] = []
    with (
        fake_vllm(drop=True) as (dropping, dropped_requests),
        fake_vllm() as (healthy, healthy_requests),
        serving({"embed": vllm_embed(dropping)}, monkeypatch) as server,
    ):
        lost = InferenceUpstream(dropping, None)

        def choose(
            route: str,
            principal: Any,
            failed: InferenceUpstream | None = None,
            cancelled: Any = None,
        ) -> InferenceUpstream:
            if failed is None:
                return lost
            replaced.append(failed)
            return InferenceUpstream(healthy, None)

        server._inference_upstream = choose
        with chowder.Engine(progress=False) as engine:
            rows = engine.sql("SELECT embed(c) AS env FROM t").to_arrow_table()
    envelopes = rows.column("env").to_pylist()
    assert all(env["error"] is None and env["output"] for env in envelopes)
    assert dropped_requests and healthy_requests
    # Every row that failed on the lost upstream went again; the server replaced it once.
    assert replaced == [lost]
    assert sum(len(body["input"]) for body in healthy_requests) >= sum(
        len(body["input"]) for body in dropped_requests
    )


def test_an_upstream_that_drops_again_fails_the_query(monkeypatch: pytest.MonkeyPatch) -> None:
    t = pa.table({"c": ["only row"]})  # noqa: F841 - read by name in SQL
    with (
        fake_vllm(drop=True) as (dropping, requests),
        serving({"embed": vllm_embed(dropping)}, monkeypatch),
        chowder.Engine(progress=False) as engine,
        pytest.raises(chowder.SQLExecutionError, match="lost its model server"),
    ):
        engine.sql("SELECT embed(c) AS env FROM t").to_arrow_table()
    # The reference server's only upstream is the configured one: sent there twice, then failed.
    assert len(requests) == 2


def test_concurrent_failures_of_one_choice_replace_it_once() -> None:
    """A resolver may restart an upstream behind the same address; the calls that failed on one
    choice still ask for one replacement, not one each."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from chowder.engine._ai_stream import _ExchangeUpstreams
    from chowder.engine._flight import InferenceUpstream

    same = InferenceUpstream("http://unit", "key")
    asked: list[InferenceUpstream | None] = []
    server = SimpleNamespace(
        _inference_upstream=lambda route, principal, failed=None, cancelled=None: (
            asked.append(failed) or same
        ),
        _ai_model_resources=lambda route, upstream: SimpleNamespace(),
    )
    upstreams = _ExchangeUpstreams(server, "embed", None, lambda: False)
    failed = upstreams.current()
    with ThreadPoolExecutor(8) as pool:
        retries = list(pool.map(lambda _: upstreams.replace(failed), range(8)))
    assert asked == [None, same], "chosen once, then replaced once"
    assert {retry.number for retry in retries} == {failed.number + 1}
    # A failure on the replacement is a new choice, so it asks again.
    upstreams.replace(retries[0])
    assert len(asked) == 3


def test_routes_sharing_a_chosen_replica_share_its_capacity() -> None:
    from chowder.engine._flight import InferenceUpstream, build_flight_server

    def route(concurrency: int) -> dict[str, Any]:
        return {"url": "http://replica", "concurrency": concurrency, "model": "m"}

    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer": route(4), "infer:bool": route(2)},
    )
    try:
        chosen = InferenceUpstream("http://unit", "key")
        infer = server._ai_model_resources("infer", chosen)
        assert server._ai_model_resources("infer:bool", chosen) is infer
        assert infer.runtime is not None and infer.pool._max_workers == 4
        server._release_ai_model_resources("infer", chosen)
        assert chosen in server._ai_resources, "still held by the other route's exchange"
        server._release_ai_model_resources("infer:bool", chosen)
        assert chosen not in server._ai_resources and server._ai_resource_holds == {}
    finally:
        server.shutdown()


def test_a_chosen_upstream_that_is_another_route_s_configured_one_shares_its_capacity() -> None:
    from chowder.engine._flight import InferenceUpstream, build_flight_server

    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={
            "infer:bool": {"url": "http://replica", "concurrency": 2, "model": "m"},
            "infer": {"url": "http://elsewhere", "concurrency": 8, "model": "m"},
        },
    )
    try:
        configured = server._ai_model_resources("infer:bool")
        # `infer` chooses the Boolean route's replica: one budget, sized where it is configured.
        same = InferenceUpstream("http://replica", server._inference_api_key)
        assert server._ai_model_resources("infer", same) is configured
        assert configured.pool._max_workers == 2
        server._release_ai_model_resources("infer", same)
        assert server._ai_model_resources("infer:bool") is configured, "configured: never closed"
    finally:
        server.shutdown()


def test_choosing_an_upstream_can_see_the_query_s_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deployment that waits for an upstream gets the exchange's own cancellation, readable
    from its thread while the stream's loop is blocked on the choice."""
    import threading

    from chowder.engine._ai_stream import _ExchangeUpstreams
    from chowder.engine._flight import InferenceUpstream

    t = pa.table({"c": ["one row"]})  # noqa: F841 - read by name in SQL
    seen: list[Any] = []
    with (
        fake_vllm() as (url, _),
        serving({"embed": vllm_embed(url)}, monkeypatch) as server,
    ):

        def choose(route: str, principal: Any, failed: Any = None, cancelled: Any = None) -> Any:
            seen.append(cancelled())  # read while the query runs
            return InferenceUpstream(url, None)

        server._inference_upstream = choose
        with chowder.Engine(progress=False) as engine:
            engine.sql("SELECT embed(c) AS env FROM t").to_arrow_table()
    assert seen == [False]

    # The check reaches the resolver from any thread, as the exchange's cancellation changes.
    flag = threading.Event()
    asked: list[bool] = []

    class Server:
        def _inference_upstream(self, route, principal, failed=None, cancelled=None):
            asked.append(cancelled())
            flag.set()
            asked.append(cancelled())
            return InferenceUpstream("http://unit", None)

        def _ai_model_resources(self, route, upstream):
            return object()

    _ExchangeUpstreams(Server(), "embed", None, flag.is_set)
    assert asked == [False, True]
