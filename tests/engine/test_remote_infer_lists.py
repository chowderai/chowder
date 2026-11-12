"""Remote Boolean `infer` through Chowder's server to a `vllm` upstream as prompt lists.

The server reuses a successful compatibility check that its rendering matches the upstream's chat
rendering, then sends rows
as `/v1/completions` lists; a refused or unreachable check keeps rows on chat requests; unreachable
checks may
retry after cooldown. See
src/ai/lists.rs.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder.serving import SecurityConfig

from tests.llm.test_infer_prompt_lists import fake_vllm
from tests.llm.test_infer_prompt_lists import model_files as model_files  # the fixture

QUERY = "SELECT infer(d, 'Is it about the weather above?', BOOLEAN)['output'] AS x FROM t"
DOCUMENTS = [f"row {i}: {'sky' if i % 2 else 'sea'}" for i in range(12)]
CANARY_CHECKS = 10  # five canaries, each tokenized as chat messages and as a rendered prompt


def boolean_lists(url: str, files: dict[str, Any]) -> dict[str, Any]:
    digest = {
        key.replace("_path", "_sha256"): hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for key, path in files.items()
    }
    return {
        "url": url,
        "model": "srv-bool",
        "concurrency": 4,
        "dialect": "vllm",
        "served_model": "chowder-infer-boolean",
        "batch_rows": 4,
        "batch_requests": 2,
        **files,
        **digest,
    }


@contextmanager
def serving(endpoints: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    from chowder.engine._flight import build_flight_server

    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
    )
    try:
        client = flight.FlightClient(f"grpc://127.0.0.1:{server.port}")
        try:
            client.wait_for_available(timeout=5)
        finally:
            client.close()
        monkeypatch.setenv("CHOWDER_REMOTE", "1")
        monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{server.port}")
        yield server
    finally:
        server.shutdown()


def answers() -> list[bool]:
    t = pa.table({"d": DOCUMENTS})  # noqa: F841 - read by name in SQL
    with chowder.Engine(progress=False) as engine:
        return engine.sql(QUERY).to_arrow_table().column("x").to_pylist()


def paths(requests: list[tuple[str, Any]]) -> list[str]:
    return [path for path, _ in requests]


def test_rows_go_as_prompt_lists_after_one_conformance_check(
    model_files: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        fake_vllm() as (url, requests),
        serving({"infer:bool": boolean_lists(url, model_files)}, monkeypatch),
    ):
        # Rows never wait for the check: while one row asks, the others may send chat requests.
        assert answers() == [i % 2 == 1 for i in range(12)]
        first = len(requests)
        assert answers() == [i % 2 == 1 for i in range(12)]
        second = requests[first:]
    assert paths(requests).count("/tokenize") == CANARY_CHECKS, "checked once per server"
    assert "/v1/chat/completions" not in paths(second), "verified: every row goes as a list"
    lists = [body["prompt"] for path, body in second if path == "/v1/completions"]
    assert sum(len(p) for p in lists) == len(DOCUMENTS) and max(len(p) for p in lists) <= 4


def test_model_files_replaced_after_startup_change_nothing(
    model_files: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server reads and verifies the tokenizer and chat template once, at startup; the
    transport renders from those bytes. Files replaced on disk later (a redeploy in place, a
    partial copy) are never read: rows still go as lists rendered exactly as the server's chat
    rendering, which the fake upstream checks against the original template."""
    with (
        fake_vllm() as (url, requests),
        serving({"infer:bool": boolean_lists(url, model_files)}, monkeypatch),
    ):
        Path(model_files["chat_template_path"]).write_text("SWAPPED {{ messages }}")
        Path(model_files["tokenizer_path"]).write_text("{}")
        assert answers() == [i % 2 == 1 for i in range(12)]
        assert answers() == [i % 2 == 1 for i in range(12)]
    assert "/v1/completions" in paths(requests), "lists verified against the startup bytes"
    prompts = [p for path, body in requests if path == "/v1/completions" for p in body["prompt"]]
    assert prompts and not any("SWAPPED" in p for p in prompts)


def test_a_refused_route_keeps_chat_requests_and_says_why(
    model_files: dict[str, Any], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        caplog.at_level(logging.WARNING, logger="chowder.flight"),
        fake_vllm(mismatch=True) as (url, requests),
        serving({"infer:bool": boolean_lists(url, model_files)}, monkeypatch),
    ):
        assert answers() == [i % 2 == 1 for i in range(12)]
        assert answers() == [i % 2 == 1 for i in range(12)]
    sent = paths(requests)
    assert "/v1/completions" not in sent
    assert sent.count("/v1/chat/completions") == 2 * len(DOCUMENTS)
    # The first canary already differs; the refusal is kept, so it is never asked again.
    assert sent.count("/tokenize") == 2
    assert [r.message for r in caplog.records if "prompt lists refused" in r.message] != []


def test_an_unreachable_check_waits_before_asking_again(
    model_files: dict[str, Any], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="chowder.flight")
    with (
        fake_vllm(tokenize_status=503) as (url, requests),
        serving({"infer:bool": boolean_lists(url, model_files)}, monkeypatch) as server,
    ):
        assert answers() == [i % 2 == 1 for i in range(12)]
        assert paths(requests).count("/tokenize") == 1, "one attempt, then a wait, not per row"
        assert any("could not be checked yet" in r.message for r in caplog.records)
        assert "infer:bool" not in server._prompt_list_verdicts
        server._prompt_list_retry_at.clear()  # the wait has passed
        answers()
        assert paths(requests).count("/tokenize") == 2
    assert "/v1/completions" not in paths(requests)


def test_chat_template_must_match_its_hash(model_files: dict[str, Any]) -> None:
    from chowder.engine._flight import build_flight_server

    endpoint = boolean_lists("http://unused", model_files)
    endpoint["chat_template_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="chat template does not match"):
        build_flight_server(
            "grpc://127.0.0.1:0",
            security=SecurityConfig(),
            inference_endpoints={"infer:bool": endpoint},
        )


def test_one_route_s_check_never_delays_another_route_or_its_own_rows(
    model_files: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stalled Boolean upstream's check holds only its own route: a verified `infer` route
    keeps its lists, and the Boolean route's other rows send chat requests meanwhile."""
    import threading
    import time

    from chowder._native import AiServingRuntime

    with (
        fake_vllm(tokenize_delay=1.0) as (stalled, _),
        fake_vllm() as (healthy, _),
        serving(
            {
                "infer:bool": boolean_lists(stalled, model_files),
                "infer": {**boolean_lists(healthy, model_files), "served_model": "chowder-infer"},
            },
            monkeypatch,
        ) as server,
    ):
        runtime = AiServingRuntime()
        endpoints = server._inference_endpoints
        never = lambda: False  # noqa: E731
        assert server._prompt_lists("infer", endpoints["infer"], runtime, never)
        checking = threading.Thread(
            target=server._prompt_lists,
            args=("infer:bool", endpoints["infer:bool"], runtime, never),
        )
        checking.start()
        time.sleep(0.3)  # the Boolean check is now waiting on its upstream
        started = time.monotonic()
        assert server._prompt_lists("infer", endpoints["infer"], runtime, never)
        assert server._prompt_lists("infer:bool", endpoints["infer:bool"], runtime, never) == {}
        assert time.monotonic() - started < 0.5
        checking.join()


def test_the_check_and_the_rows_go_to_the_upstream_the_server_chooses(
    model_files: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chowder.engine._flight import InferenceUpstream

    with (
        fake_vllm() as (configured, configured_requests),
        fake_vllm() as (chosen, chosen_requests),
        serving({"infer:bool": boolean_lists(configured, model_files)}, monkeypatch) as server,
    ):
        server._inference_upstream = lambda route, principal, failed=None, cancelled=None: (
            InferenceUpstream(chosen, None)
        )
        assert answers() == [i % 2 == 1 for i in range(12)]
        assert answers() == [i % 2 == 1 for i in range(12)]
    assert configured_requests == [], "the configured upstream is never asked or sent rows"
    assert paths(chosen_requests).count("/tokenize") == CANARY_CHECKS
    assert "/v1/completions" in paths(chosen_requests)
