"""Deterministic HTTP inference server for hermetic native-operator tests.

Chat completions use keyword matching for Boolean results and response_format for
constrained output. Embeddings have a distinct direction per input to expose pairing
errors. Request counts measure inference work under LIMIT. The native model manager
connects to this mock while the real filter and projection operators execute.

In-process serving is suitable for correctness; throughput benchmarks need a separate
interpreter to avoid sharing the GIL.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import math
import socket
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import gettempdir
from types import SimpleNamespace
from typing import Any

from tests._gguf import write_minimal_gguf

# The generative Boolean fallback user-message content wraps the document after this marker
# (transport.rs
# build_boolean_content), ending with a single trailing "\n".
_DOC_PREFIX = "## Document:\n"
_NATIVE_DIM = 1024  # Native embedding dimension advertised by the mock GGUF.


@dataclass(frozen=True, slots=True)
class BooleanResult:
    """Fixture input for simulated HTTP replies, not a production inference result."""

    answer: bool | None
    confidence: float | None
    raw_token: str | None
    error: str | None = None
    prompt_n: int | None = None
    prompt_ms: float | None = None
    predicted_n: int | None = None
    predicted_ms: float | None = None


class YesAsk:
    """Deterministic positive verdicts; the mock server supplies confidence logprobs."""

    def batch(self, items: list[object]) -> list[SimpleNamespace]:
        return [SimpleNamespace(answer=True, confidence=None) for _ in items]


class _BurstThreadingHTTPServer(http.server.ThreadingHTTPServer):
    """Test server whose accept queue does not throttle scheduler-concurrency probes."""

    request_queue_size = max(128, socket.SOMAXCONN)


def _start_http_server(
    handler: type[http.server.BaseHTTPRequestHandler], thread_name: str
) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, str]:
    """Start a test server on an atomically selected ephemeral port.

    The standard library's default listen backlog is five.  That is appropriate for a tiny
    example server but makes this fixture an accidental throttle when scheduler tests submit a
    64-request burst: the observed server-side concurrency then measures the accept queue rather
    than Chowder's admission window.  Keep the larger queue local to tests; production inference
    servers own their own socket policy.
    """

    server = _BurstThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, name=thread_name, daemon=True)
    try:
        thread.start()
    except BaseException:
        server.server_close()
        raise
    return server, thread, f"http://127.0.0.1:{port}"


def _stop_http_server(
    server: http.server.ThreadingHTTPServer | None,
    thread: threading.Thread | None,
    thread_name: str,
) -> None:
    if server is None:
        return
    try:
        server.shutdown()
    finally:
        server.server_close()
    if thread is not None:
        thread.join(timeout=5)
        if thread.is_alive():
            raise RuntimeError(f"{thread_name} thread did not stop")


def _message_content(req: dict[str, Any]) -> str:
    """The user-turn content of a chat request (``messages[0].content``). The generative Boolean
    fallback and general infer chat paths
    send a single user message."""
    messages = req.get("messages") or [{}]
    return str(messages[0].get("content", ""))


_DEFAULT_COMPLETION_TIMINGS: Mapping[str, int | float] = {
    "prompt_n": 10,
    "prompt_ms": 1.0,
    "predicted_n": 1,
    "predicted_ms": 0.1,
}


def _chat_response(
    content: str,
    *,
    logprob: float | None = None,
    token_logprobs: list[tuple[str, float]] | None = None,
    finish_reason: str | None = None,
    timings: Mapping[str, int | float] | None = _DEFAULT_COMPLETION_TIMINGS,
) -> dict[str, Any]:
    """A minimal ``/v1/chat/completions`` body: ``choices[0].message.content`` = ``content``, plus a
    ``logprobs.content`` entries carrying natural-log probabilities and exact token bytes when
    either one whole-response ``logprob`` or explicit ``token_logprobs`` are given —
    the shape the Rust chat parsers read. ``finish_reason="length"`` is llama.cpp's signal that the
    generation hit the token budget, which the Rust parse reads as ``truncated``."""
    choice: dict[str, Any] = {"message": {"content": content}}
    if logprob is not None and token_logprobs is not None:
        raise ValueError("pass logprob or token_logprobs, not both")
    positions = token_logprobs
    if positions is None and logprob is not None:
        positions = [(content, logprob)]
    if positions is not None:
        choice["logprobs"] = {
            "content": [
                {"token": token, "bytes": list(token.encode()), "logprob": probability}
                for token, probability in positions
            ]
        }
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    response: dict[str, Any] = {"choices": [choice]}
    if timings is not None:
        response["timings"] = dict(timings)
    return response


def _extract_document(content: str) -> str:
    after = content.split(_DOC_PREFIX, 1)
    if len(after) != 2:
        return content
    # build_boolean_content appends exactly one trailing "\n" after the document; strip it back off
    # so the extracted document matches what the caller passed (documents may contain newlines).
    return after[1].removesuffix("\n")


class MockInference:
    """A running mock inference server. ``keyword`` drives infer verdicts (settable per test);
    ``requests`` counts infer inferences (replaces ``ask.rows_classified``)."""

    def __init__(
        self, keyword: str = "", *, delay: float = 0.0, logprob: float | None = -0.1
    ) -> None:
        self.keyword = keyword
        # Real llama.cpp returns this because the Boolean transport requests `logprobs: true`.
        # `None` is the explicit provider-failure seam used to verify confidence-only isolation.
        self.logprob = logprob
        self.requests = 0
        # Last Authorization header observed, or None for an unauthenticated request.
        self.last_authorization: str | None = None
        # Concurrency probe (ThreadingHTTPServer → one thread per request, GIL released during the
        # ``delay`` sleep): the live/peak in-flight counts let a test prove the transport keeps W
        # inferences in flight against this endpoint. ``delay`` widens the window so they overlap.
        self.delay = delay
        self._lock = threading.Lock()
        self.live = 0
        self.peak = 0
        self.at_start: list[int] = []
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url = ""

    def _verdict(self, document: str) -> bool:
        return self.keyword.lower() in document.lower()

    def _enter(self) -> None:
        with self._lock:
            self.live += 1
            self.peak = max(self.peak, self.live)
            self.at_start.append(self.live)

    def _leave(self) -> None:
        with self._lock:
            self.live -= 1

    def start(self) -> None:
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _json(self, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                import time

                outer.last_authorization = self.headers.get("Authorization")
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
                req = json.loads(raw or b"{}")
                if self.path.startswith("/v1/embeddings"):
                    text = str(req.get("input", ""))
                    self._json(
                        {
                            "data": [{"embedding": mock_embedding(text)}],
                            "usage": {"prompt_tokens": 7, "total_tokens": 7},
                        }
                    )
                    return
                with outer._lock:
                    outer.requests += 1
                outer._enter()
                if outer.delay:
                    time.sleep(outer.delay)
                outer._leave()
                verdict = outer._verdict(_extract_document(_message_content(req)))
                self._json(_chat_response("true" if verdict else "false", logprob=outer.logprob))

            def log_message(self, *args: object) -> None:
                pass

        self._server, self._thread, self.url = _start_http_server(Handler, "chowder-mock-inference")

    def stop(self) -> None:
        server, thread = self._server, self._thread
        self._server = None
        self._thread = None
        _stop_http_server(server, thread, "mock inference server")


_Q_PREFIX = "## Question:\n"
_Q_SUFFIX = "\n\n## Document:"


def _extract_question(prompt: str) -> str:
    after = prompt.split(_Q_PREFIX, 1)
    if len(after) != 2:
        return ""
    return after[1].split(_Q_SUFFIX, 1)[0]


def _result_to_response(
    result: Any,
    *,
    default_logprob: float | None = None,
    timings: Mapping[str, int | float] | None = _DEFAULT_COMPLETION_TIMINGS,
) -> dict[str, Any]:
    """Translate a `BooleanResult` (the stub's `.batch` output) into a `/v1/chat/completions`
    response the Rust parse reads faithfully: the token (True → "true", False → "false", None →
    "unknown" → null), plus a `logprobs` entry converting probability `confidence` using math.log to
    natural-log `logprob`
    (the parser does `exp(logprob)`) when the stub set one. Test callbacks that only choose a
    verdict inherit ``default_logprob`` from the mock provider, just as a real llama-server supplies
    the requested emitted-token logprob independently of application-level result construction."""
    token = "true" if result.answer is True else "false" if result.answer is False else "unknown"
    conf = getattr(result, "confidence", None)
    logprob = default_logprob if conf is None else math.log(conf) if conf > 0 else None
    return _chat_response(token, logprob=logprob, timings=timings)


_QWEN_EMBED_PREFIX = "<|im_start|>system\nRepresent the user's input.<|im_end|>\n<|im_start|>user\n"
_QWEN_EMBED_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


def qwen_embedding_user_text(prompt: str) -> str:
    """Recover the user text from the managed embedder's official prompt contract.

    Mock callbacks that reason about their input should consume the same logical user text they did
    before the managed Qwen route became universal. Registered raw-prompt models pass through
    unchanged.
    """
    if prompt.startswith(_QWEN_EMBED_PREFIX) and prompt.endswith(_QWEN_EMBED_SUFFIX):
        return prompt[len(_QWEN_EMBED_PREFIX) : -len(_QWEN_EMBED_SUFFIX)]
    return prompt


def mock_embedding(text: str) -> list[float]:
    """The default mock embed vector: a DISTINCT deterministic direction per text (sha256-seeded).
    The old constant-per-length vector collapsed to ONE unit vector after L2 normalization, so a
    row/result mispairing in the projection scheduler was invisible to every embed test. Distinct
    directions make pairing assertable (see the mispairing test)."""
    import hashlib

    h = hashlib.sha256(qwen_embedding_user_text(text).encode()).digest()
    return [(h[i % len(h)] + 1) / 256.0 for i in range(_NATIVE_DIM)]


def _embedding_input_key(req: dict[str, Any]) -> str:
    """Stable callback key for both OpenAI text and llama.cpp multimodal embed payloads."""
    value = req.get("input", "")
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value and isinstance(value[0], dict):
        item = value[0]
        media = item.get("multimodal_data")
        if isinstance(media, list) and media:
            return f"image:{media[0]}"
        return str(item.get("prompt_string", ""))
    return str(value)


def _completion_transport(req: dict[str, Any]) -> str:
    """Which `infer` decoding mode a `/v1/chat/completions` request is, read off the REQUEST BODY —
    the same three-way split the Rust transport creates. `response_format` is sent only for
    constrained decoding. The Boolean fallback requests one token; free-form TEXT requests
    answer-token logprobs without a grammar."""
    if "response_format" in req:
        return "constrained"
    if req.get("max_tokens") == 1 and "logprobs" in req:
        return "boolean"
    return "free"


def _conforming_json(schema: dict[str, Any]) -> Any:
    """A deterministic minimal instance conforming to a JSON Schema (the one ``infer`` compiles from
    a SQL ``STRUCT`` and sends as the ``json_schema`` request field). Standing in for llama.cpp's
    constrained decoding: the FIRST enum variant; ``"x"`` for a free string; ``0`` / ``0.0`` /
    ``False`` for number/bool; a one-element array; recursively for a nested object. So an infer
    test can assert EXACT decoded struct values without a real model."""
    if "anyOf" in schema:
        # BIGINT's exact full-range schema splits the i64 endpoint constants around a bounded
        # integer alternative for llama.cpp's grammar compiler. Prefer the typed alternative so
        # ordinary inference fixtures retain their minimal `0` value.
        alternatives = schema["anyOf"]
        schema = next((item for item in alternatives if "type" in item), alternatives[0])
    if "enum" in schema:
        return schema["enum"][0]
    t = schema.get("type")
    if t == "string":
        return "x"
    if t == "integer":
        return 0
    if t == "number":
        return 0.0
    if t == "boolean":
        return False
    if t == "array":
        return [
            _conforming_json(schema["items"]) for _ in range(max(1, int(schema.get("minItems", 0))))
        ]
    if t == "object":
        return {k: _conforming_json(v) for k, v in schema.get("properties", {}).items()}
    return None


class _StubBackedServer:
    """A mock server that DELEGATES verdicts to a Python stub classifier — so the existing moat-test
    stubs (KeywordAsk, ProbeAsk, SleepAsk, JitterAsk, _UnknownAsk) drive the REAL Rust operator
    unchanged: their `.batch([(question, document)])` is called once per infer
    `/v1/chat/completions` request (so `rows_classified` / peak-concurrency / latency all behave as
    before), and an optional `embed` callback (text → raw native-dim vector) backs
    `/v1/embeddings`."""

    def __init__(
        self,
        ask: Any = None,
        embed: Any = None,
        *,
        delay: float = 0.0,
        hold_until_inflight: int | None = None,
        boolean_logprob: float | None = -0.1,
        constrained_logprob: float | None = -0.1,
        embed_usage: int | None = 7,
        completion_timings: Mapping[str, int | float] | None = _DEFAULT_COMPLETION_TIMINGS,
        reject_request: Callable[[str, dict[str, Any]], tuple[int, dict[str, Any]] | None]
        | None = None,
    ) -> None:
        # Default embed = the distinct-direction deterministic vector (mispairing-visible);
        # a callback override keeps full control for count/shape probes.
        embed = embed if embed is not None else mock_embedding
        self.ask = ask
        self.embed = embed
        # Record simultaneous infer/embed requests to prove cross-model concurrency.
        # Handler delays release the GIL so independent endpoints can overlap.
        self.delay = delay
        # The specialist requests emitted-token logprobs on every call, so the provider supplies a
        # representative value even when a verdict-only test callback leaves ``confidence`` unset.
        # ``None`` is the explicit provider-failure seam for Boolean confidence tests.
        self.boolean_logprob = boolean_logprob
        # ``None`` simulates a provider that accepts constrained decoding but omits emitted-token
        # logprobs. The structured value must still survive; only confidence becomes unavailable.
        self.constrained_logprob = constrained_logprob
        self.embed_usage = embed_usage
        self.completion_timings = completion_timings
        # Optional wire-level rejection seam. It models llama-server's structured non-2xx response
        # without bypassing Chowder's real Rust transport or envelope construction.
        self.reject_request = reject_request
        self._lock = threading.Lock()
        self._inflight = {"completion": 0, "embed": 0}
        self.cross_overlap = False
        self.peak_inflight = 0
        if hold_until_inflight is not None and hold_until_inflight < 1:
            raise ValueError("hold_until_inflight must be positive")
        # A deterministic scheduler-test gate. A sleep only makes overlap *likely* and produced
        # runner-dependent peaks in CI. For an expected limit N, callers park the initial cohort
        # until the first forbidden request (N + 1) enters. A bounded escape releases a correct or
        # under-admitting scheduler without deadlocking; the final peak distinguishes all cases.
        self._hold_until_inflight = hold_until_inflight
        self._admission_release = threading.Event()
        # Record total in-flight requests at each start. A value of 1 follows a drained
        # feed; continuous scheduling should avoid repeating that at batch seams.
        self.at_start: list[int] = []

        #: Requests seen per TRANSPORT — constrained decoding (a JSON-Schema grammar), the boolean
        #: specialist's logprobs path, and free-form generation (`infer(..., TEXT)`, no grammar).
        #: `infer`'s declared type picks BOTH the model and the transport, and this fork is the only
        #: classification used by these counters; prompts, budgets and other parameters also differ.
        self.constrained_calls = 0
        self.boolean_calls = 0
        self.free_calls = 0

        #: Free-form (`TEXT`) reply for a request's user content. Overridable per test; the default
        #: echoes the extracted document so a test can assert the content arrived VERBATIM — no JSON
        #: quoting, no unescaping, which is the whole reason this mode skips `response_format`.
        self.free_text: Callable[[str], str] = lambda content: (
            f"summary: {_extract_document(content)}"
        )
        #: Report ``finish_reason="length"`` on free-form replies — the ONLY completeness signal a
        #: free-form generation has (unlike cut-off JSON, a truncated answer still parses fine).
        self.truncate_free = False
        self.free_logprob: float | None = -0.2
        #: Report ``finish_reason="length"`` on a still-complete constrained JSON value. This models
        #: a generation that reaches the budget on its final valid token: usable and scoreable, but
        #: conservatively excluded from the persistent cache.
        self.truncate_constrained = False

        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url = ""

    def _enter(self, kind: str, transport: str | None = None) -> None:
        with self._lock:
            if transport == "constrained":
                self.constrained_calls += 1
            elif transport == "boolean":
                self.boolean_calls += 1
            elif transport == "free":
                self.free_calls += 1
            self._inflight[kind] += 1
            total = sum(self._inflight.values())
            self.peak_inflight = max(self.peak_inflight, total)
            if self._hold_until_inflight is not None and total >= self._hold_until_inflight:
                self._admission_release.set()
            self.at_start.append(total)
            other = "embed" if kind == "completion" else "completion"
            if self._inflight[other] > 0:
                self.cross_overlap = True

    def _await_admission_target(self) -> None:
        if self._hold_until_inflight is None or self._admission_release.wait(timeout=2):
            return
        # Release permanently on timeout. If Chowder admitted fewer requests than requested, its
        # stable cap keeps `peak_inflight` below the target and the owning assertion fails.
        self._admission_release.set()

    def _leave(self, kind: str) -> None:
        with self._lock:
            self._inflight[kind] -= 1

    def start(self) -> None:
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _json(self, payload: dict[str, Any], *, status: int = 200) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                import time

                raw = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
                req = json.loads(raw or b"{}")
                # Distinguish chat modes by real wire fields: response_format for constrained,
                # a one-token budget for Boolean, otherwise free-form. Count all as completions
                # and update finer transport counters under the handler lock.
                kind = "embed" if self.path.startswith("/v1/embeddings") else "completion"
                transport = None if kind == "embed" else _completion_transport(req)
                outer._enter(kind, transport)
                outer._await_admission_target()
                if outer.delay:
                    time.sleep(outer.delay)  # widen the in-flight window so overlap is observable
                status = 200
                try:
                    rejected = (
                        outer.reject_request(kind, req)
                        if outer.reject_request is not None
                        else None
                    )
                    if rejected is not None:
                        status, payload = rejected
                    elif kind == "embed":
                        payload = {"data": [{"embedding": outer.embed(_embedding_input_key(req))}]}
                        if outer.embed_usage is not None:
                            payload["usage"] = {
                                "prompt_tokens": outer.embed_usage,
                                "total_tokens": outer.embed_usage,
                            }
                    elif transport == "constrained":
                        # infer(): a chat response whose message content is a deterministic JSON
                        # VALUE conforming to the response_format json_schema (the Rust transport
                        # decodes it into the declared output type). The root may be an object, an
                        # enum, a scalar or an array — `_conforming_json` recurses over all of them.
                        schema = req["response_format"]["json_schema"]["schema"]
                        content = json.dumps(_conforming_json(schema), separators=(",", ":"))
                        token_logprobs = (
                            None
                            if outer.constrained_logprob is None
                            else [
                                (char, outer.constrained_logprob - index * 0.01)
                                for index, char in enumerate(content)
                            ]
                        )
                        payload = _chat_response(
                            content,
                            token_logprobs=token_logprobs,
                            finish_reason="length" if outer.truncate_constrained else None,
                            timings=outer.completion_timings,
                        )
                    elif transport == "free":
                        # infer(..., TEXT): no grammar at all, so the content is prose. Echo the
                        # extracted document with a summary prefix by default; callbacks can inspect
                        # the
                        # full user content. Output arrives verbatim without JSON unquoting.
                        content = _message_content(req)
                        payload = _chat_response(
                            outer.free_text(content),
                            logprob=outer.free_logprob if req.get("logprobs") else None,
                            finish_reason="length" if outer.truncate_free else None,
                            timings=outer.completion_timings,
                        )
                    else:
                        # The boolean route: also a chat request, no response_format but WITH
                        # logprobs — the stub decides the verdict.
                        content = _message_content(req)
                        pair = (_extract_question(content), _extract_document(content))
                        # One pair per handler thread is load-bearing for scheduler gate tests:
                        # blocking row 0 here must not prevent row 1 from entering another handler.
                        [result] = outer.ask.batch([pair])
                        payload = _result_to_response(
                            result,
                            default_logprob=outer.boolean_logprob,
                            timings=outer.completion_timings,
                        )
                finally:
                    outer._leave(kind)
                # Cancellation tests intentionally drop the HTTP client while slow sibling requests
                # are still executing. The server-side write then races a correctly closed socket;
                # that BrokenPipe is expected transport cancellation, not a test-server failure.
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self._json(payload, status=status)

            def log_message(self, *args: object) -> None:
                pass

        self._server, self._thread, self.url = _start_http_server(Handler, "chowder-stub-inference")

    def stop(self) -> None:
        server, thread = self._server, self._thread
        self._server = None
        self._thread = None
        _stop_http_server(server, thread, "stub inference server")


@contextlib.contextmanager
def _isolated_result_cache() -> Iterator[None]:
    """Point the unified result cache (``CHOWDER_CACHE_DIR``) at a fresh cold root for the
    duration — one cache per mock deployment.
    This REFINES the suite's per-test fixture (which already gives a fresh dir per test) for the
    case of a test that spins up SEVERAL independent inference deployments: each
    ``with mock_backed_by(...)`` / ``mock_inference(...)`` gets its OWN cache, so an
    inference-COUNTING test with a fresh context per sub-query isn't confounded by a prior
    context's cached verdicts (every row the operator reaches actually runs the mock). The cache
    stays ON within a context, so within-query dedup (CSE / alias) still holds. ``InferMemo``
    resolves ``CHOWDER_CACHE_DIR`` per engine construction, so setting it here before the engine
    is built is what makes the per-deployment isolation take effect. Restored + the dir removed on
    exit."""
    import os
    import tempfile

    prior = os.environ.get("CHOWDER_CACHE_DIR")
    with tempfile.TemporaryDirectory(prefix="chowder_result_cache_") as cache_dir:
        os.environ["CHOWDER_CACHE_DIR"] = cache_dir
        try:
            yield
        finally:
            if prior is None:
                os.environ.pop("CHOWDER_CACHE_DIR", None)
            else:
                os.environ["CHOWDER_CACHE_DIR"] = prior


@contextlib.contextmanager
def _native_model_mock_env(url: str) -> Iterator[None]:
    """Point every native local-model route at one mock server, restoring process state after."""
    import os

    dummy = Path(gettempdir()) / "chowder_mock_model.gguf"
    write_minimal_gguf(dummy)
    model_keys = (
        "CHOWDER_TEST_BOOLEAN_MODEL_FILE",
        "CHOWDER_TEST_INFER_MAIN_FILE",
        "CHOWDER_TEST_INFER_MMPROJ_FILE",
        "CHOWDER_TEST_EMBED_MAIN_FILE",
        "CHOWDER_TEST_EMBED_MMPROJ_FILE",
    )
    keys = (*model_keys, "CHOWDER_TEST_LLAMA_SERVER_URL")
    prior = {key: os.environ.get(key) for key in keys}
    os.environ.update({key: str(dummy) for key in model_keys})
    os.environ["CHOWDER_TEST_LLAMA_SERVER_URL"] = url
    try:
        yield
    finally:
        for key, value in prior.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextlib.contextmanager
def mock_backed_by(
    ask: Any = None, *, embed: Any = None, server: Any = None, **engine_kwargs: Any
) -> Iterator[Any]:
    """A real-Rust-path `chowder.Engine()` whose inference is driven by the stub `ask` (and optional
    raw-vector `embed` callback) via a delegating mock server. The hermetic replacement for the
    removed `chowder.Engine(ask=...)` seam: the native model manager attaches to the mock URL via a
    test-only environment seam, so the REAL Rust operators / bare UDF hit the mock and exercise its
    counters/latency. Yields the Engine.

    Pass a pre-built `server=` (a `_StubBackedServer`, e.g. with `delay`/concurrency probes) to keep
    a handle on it for assertions; otherwise one is built from `ask`/`embed`."""
    import chowder

    server = server if server is not None else _StubBackedServer(ask=ask, embed=embed)
    server.start()
    try:
        with _native_model_mock_env(server.url), _isolated_result_cache():
            engine = chowder.Engine(**engine_kwargs)
            try:
                yield engine
            finally:
                engine.close()
    finally:
        server.stop()


@contextlib.contextmanager
def mock_inference(keyword: str = "") -> Iterator[MockInference]:
    """Run a `MockInference` and point the native model manager at it for the duration.

    `chowder.Engine()` built inside the `with` runs the real Rust operator against the mock. A
    test-only URL override avoids spawning llama-server, while dummy GGUF paths keep model
    resolution instant. Environment is restored on exit.
    """
    mock = MockInference(keyword)
    mock.start()
    try:
        with _native_model_mock_env(mock.url), _isolated_result_cache():
            yield mock
    finally:
        mock.stop()


class MockTranscriptionServer:
    """A deterministic OpenAI-compatible ``/v1/audio/transcriptions`` server — the stand-in for the
    vLLM (or whisper.cpp-server / faster-whisper) tier a hosted ``chowder.serve()`` proxies
    transcription to via ``CHOWDER_TRANSCRIBE_INFERENCE_URL``.

    It parses the REAL multipart request the Rust adapter sends (form fields + the WAV file part),
    records every request for assertions (``requests``: fields, WAV bytes, ``Authorization``), and
    answers ``verbose_json`` with one segment per whole second of audio — ``(i, i+1, "second i")``
    — so a test can check both the wire (model / language / format / bearer / a decodable 16 kHz
    mono 16-bit WAV) and that segments land in the right ``window_s`` buckets, with no speech and no
    model. ``drop_segments`` models an endpoint that only returns ``text`` (the proxy must refuse
    it); ``reject`` models a structured non-2xx provider response.

    It also serves the speech-planning routes a ``speech_regions`` endpoint declares: raw 16 kHz
    mono f32 PCM to ``/v1/audio/speech-regions`` returns regions found by sample energy (any
    non-silent run, padded 400 ms and split at 30 s, the planning contract), and
    ``/v1/audio/span-transcriptions`` returns one segment per whole second of the span.
    ``span_peak`` records the most span transcriptions it held at once. With ``span_gate=(n, s)``
    each span is held until ``n`` are held together or ``s`` seconds pass, so a client whose window
    is below ``n`` holds exactly its window, and one at or above ``n`` reaches ``n``."""

    def __init__(
        self,
        *,
        drop_segments: bool = False,
        reject: tuple[int, dict[str, Any]] | None = None,
        span_gate: tuple[int, float] | None = None,
    ) -> None:
        self.drop_segments = drop_segments
        self.reject = reject
        self.span_gate = span_gate
        self.span_active = self.span_peak = 0
        self.speech_requests: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._span_changed = threading.Condition(self._lock)
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url = ""

    @staticmethod
    def segments_for(wav: bytes) -> list[tuple[float, float, str]]:
        """The deterministic transcript of a WAV: one segment per whole second of audio."""
        import io
        import wave

        with wave.open(io.BytesIO(wav)) as reader:
            seconds = reader.getnframes() // reader.getframerate()
        return [(float(i), float(i + 1), f"second {i}") for i in range(seconds)]

    @staticmethod
    def _parse_multipart(content_type: str, raw: bytes) -> tuple[dict[str, str], bytes | None]:
        import email.policy
        from email.parser import BytesParser

        message = BytesParser(policy=email.policy.HTTP).parsebytes(
            b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + raw
        )
        fields: dict[str, str] = {}
        wav: bytes | None = None
        assert message.is_multipart(), content_type
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            payload = part.get_payload(decode=True)
            assert isinstance(name, str) and isinstance(payload, bytes)
            if part.get_param("filename", header="content-disposition") is not None:
                wav = payload
            else:
                fields[name] = payload.decode()
        return fields, wav

    def start(self) -> None:
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _json(self, payload: dict[str, Any], *, status: int = 200) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if self.path in ("/v1/audio/speech-regions", "/v1/audio/span-transcriptions"):
                    self._speech()
                    return
                if not self.path.startswith("/v1/audio/transcriptions"):
                    self._json({"error": {"message": f"unknown path {self.path}"}}, status=404)
                    return
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
                fields, wav = outer._parse_multipart(self.headers.get("Content-Type", ""), raw)
                with outer._lock:
                    outer.requests.append(
                        {
                            "fields": fields,
                            "wav": wav,
                            "authorization": self.headers.get("Authorization"),
                        }
                    )
                if outer.reject is not None:
                    status, payload = outer.reject
                    self._json(payload, status=status)
                    return
                assert wav is not None, "the proxy must send the clip as the `file` part"
                segments = outer.segments_for(wav)
                text = " ".join(s[2] for s in segments)
                payload: dict[str, Any] = {"text": text, "language": fields.get("language", "en")}
                if not outer.drop_segments:
                    payload["segments"] = [
                        {"id": i, "start": start, "end": end, "text": f" {seg_text}"}
                        for i, (start, end, seg_text) in enumerate(segments)
                    ]
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self._json(payload)

            def _speech(self) -> None:
                import numpy as np

                raw = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
                pcm = np.frombuffer(raw, dtype="<f4")
                with outer._lock:
                    outer.speech_requests.append(
                        {
                            "path": self.path,
                            "samples": len(pcm),
                            "content_type": self.headers.get("Content-Type"),
                            "model": self.headers.get("x-chowder-model"),
                            "language": self.headers.get("x-chowder-language"),
                            "authorization": self.headers.get("Authorization"),
                        }
                    )
                if self.path.endswith("speech-regions"):
                    voiced = np.flatnonzero(np.abs(pcm) > 1e-4)
                    regions = []
                    if len(voiced):
                        pad, limit = 6_400, 30 * 16_000
                        start = max(0, int(voiced[0]) - pad)
                        end = min(len(pcm), int(voiced[-1]) + 1 + pad)
                        while end - start > limit:
                            regions.append({"start": start, "end": start + limit})
                            start += limit
                        regions.append({"start": start, "end": end})
                    self._json({"regions": regions})
                    return
                seconds = len(pcm) // 16_000
                with outer._span_changed:
                    outer.span_active += 1
                    outer.span_peak = max(outer.span_peak, outer.span_active)
                    outer._span_changed.notify_all()
                    if outer.span_gate is not None:
                        held, timeout_s = outer.span_gate
                        outer._span_changed.wait_for(
                            lambda: outer.span_peak >= held, timeout=timeout_s
                        )
                    outer.span_active -= 1
                self._json(
                    {
                        "segments": [
                            {"start": float(i), "end": float(i + 1), "text": f" second {i}"}
                            for i in range(seconds)
                        ]
                    }
                )

            def log_message(self, *args: object) -> None:
                pass

        self._server, self._thread, self.url = _start_http_server(
            Handler, "chowder-mock-transcription"
        )

    def stop(self) -> None:
        server, thread = self._server, self._thread
        self._server = None
        self._thread = None
        _stop_http_server(server, thread, "mock transcription server")
