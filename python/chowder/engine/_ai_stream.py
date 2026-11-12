"""Bounded completion-order AI serving over one negotiated duplex Flight call.

Only the RPC thread writes Flight results. One background read overlaps bounded
model work. The client must half-close upload on an `ai_abort` frame; successful
completion requires upload EOF, all row replies, and an `ai_complete` receipt.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, NamedTuple

import pyarrow as pa
import pyarrow.flight as flight

FEATURE = "ai_stream"
ROW_ID = "__chowder_row_id"
MAX_WINDOW = 4096


def wire_window(model_window: int) -> int:
    """Permit a bounded ready-input window in addition to active model work.

    Without this transport lookahead, every completion leaves a model slot idle
    for the result's round trip before the client can submit its replacement.
    Up to one model window can be prefetched. The model semaphore stays at
    model_window; this grants no extra model slot, including at batch seams.
    """
    return min(model_window * 2, MAX_WINDOW)


DIALECTS = frozenset({"llama.cpp", "vllm"})


LIST_ROUTES = frozenset({"embed", "infer", "infer:bool"})
PROMPT_LIST_ROUTES = frozenset({"infer", "infer:bool"})


def validate_upstream(route: str, endpoint: dict[str, Any]) -> Any:
    """Normalize one AI endpoint's wire dialect and text-list settings in place, and return the
    snapshot of its model files (``chowder._native.ServedModelFiles``), or ``None``.

    `dialect` names the upstream server's API (`llama.cpp`, the default, or `vllm`); a `vllm`
    endpoint also names its `served_model`. `batch_rows` x `batch_requests` text rows go as lists
    (vllm only): `embed` input lists, and `infer`/`infer:bool` prompt lists rendered with the
    model's own `chat_template_path`. `tokenizer_path` counts each listed row's tokens with the
    model's own tokenizer (and gives prompt lists each token's bytes). The chat template's special
    tokens come from the model's `tokenizer_config.json`: the template file itself when it is one,
    else `tokenizer_config_path` or the `tokenizer_config.json` beside the template.

    A Boolean classifier route (`infer:bool` with `classifier_contract_path`) instead renders and
    tokenizes every row with that contract (the `chowder.classifier.*` keys of a classifier GGUF,
    as JSON) and calls the server's `/classify` with token ids, one row per request or
    `batch_rows` per list.

    Every file is read ONCE, here, and the exact bytes read are checked against its `*_sha256`
    before the snapshot is built from them. Requests use only the snapshot, so a file replaced on
    disk later changes nothing until the server restarts with new pins.
    """
    import hashlib
    import json
    from pathlib import Path

    from chowder._config import positive_int
    from chowder._native import ServedModelFiles

    def pinned(path: str | Path, sha_key: str, name: str) -> bytes:
        data = Path(path).read_bytes()
        expected = endpoint.get(sha_key)
        if expected is None:
            raise ValueError(f"{route} {name} ({path}) needs its {sha_key}")
        if hashlib.sha256(data).hexdigest() != str(expected).lower():
            raise ValueError(f"{route} {name} does not match its {sha_key}")
        return data

    dialect = endpoint.setdefault("dialect", "llama.cpp")
    if dialect not in DIALECTS:
        raise ValueError(f"{route} dialect must be one of {sorted(DIALECTS)}, got {dialect!r}")
    if dialect == "vllm" and not endpoint.get("served_model"):
        raise ValueError(f"{route} on a vllm endpoint requires its served_model")
    for key in ("batch_rows", "batch_requests"):
        positive_int(f"{route} {key}", endpoint.setdefault(key, 1))
    if endpoint["batch_rows"] > 1 and (route not in LIST_ROUTES or dialect != "vllm"):
        raise ValueError(
            f"{route}: lists (batch_rows > 1) are supported for vllm {sorted(LIST_ROUTES)} only"
        )

    contract_path = endpoint.get("classifier_contract_path")
    if contract_path is not None:
        if route != "infer:bool":
            raise ValueError(f"{route}: a classifier contract applies to infer:bool only")
        if dialect != "vllm":
            raise ValueError(f"{route}: a classifier route needs a vllm endpoint (/classify)")
        for key in ("tokenizer_path", "chat_template_path", "tokenizer_config_path"):
            if endpoint.get(key):
                raise ValueError(
                    f"{route}: a classifier route renders with its contract; {key} does not apply"
                )
        raw = pinned(contract_path, "classifier_contract_sha256", "classifier contract")
        contract_sha = hashlib.sha256(raw).hexdigest()
        contract = json.loads(raw)
        if not isinstance(contract, dict):
            raise ValueError(f"{route} classifier contract must be a JSON object")
        return ServedModelFiles(classifier_contract={**contract, "key": contract_sha})

    if endpoint["batch_rows"] > 1 and route in PROMPT_LIST_ROUTES:
        for key in ("tokenizer_path", "chat_template_path"):
            if not endpoint.get(key):
                raise ValueError(f"{route} prompt lists require the model's {key}")

    tokenizer: bytes | None = None
    sha: str | None = None
    if (tokenizer_path := endpoint.get("tokenizer_path")) is not None:
        tokenizer = pinned(tokenizer_path, "tokenizer_sha256", "tokenizer")
        sha = hashlib.sha256(tokenizer).hexdigest()
    template: str | None = None
    config: str | None = None
    template_is_config = False
    if (template_path := endpoint.get("chat_template_path")) is not None:
        template = pinned(template_path, "chat_template_sha256", "chat template").decode()
        template_is_config = Path(template_path).name == "tokenizer_config.json"
        config_path = endpoint.get("tokenizer_config_path")
        if config_path is None and not template_is_config:
            beside = Path(template_path).with_name("tokenizer_config.json")
            config_path = beside if beside.exists() else None
        if config_path is not None and not template_is_config:
            config = pinned(config_path, "tokenizer_config_sha256", "tokenizer config").decode()
    elif endpoint.get("tokenizer_config_path") is not None:
        raise ValueError(f"{route}: tokenizer_config_path needs the chat_template_path it serves")
    if tokenizer is None and template is None:
        return None
    return ServedModelFiles(
        tokenizer=tokenizer,
        tokenizer_sha256=sha,
        chat_template=template,
        template_is_config=template_is_config,
        tokenizer_config=config,
    )


def stream_window(endpoint: dict[str, Any]) -> int:
    """Rows one AI stream keeps in model work: exactly what the upstream takes as text lists when
    they are on, so a wider window never becomes more one-row requests (that overloads vLLM's
    request handling); otherwise the upstream's concurrency."""
    lists = int(endpoint.get("batch_rows", 1)) * int(endpoint.get("batch_requests", 1))
    concurrency = int(endpoint["concurrency"])
    return max(concurrency, lists) if endpoint.get("batch_rows", 1) > 1 else concurrency


class ModelResources:
    """Server-owned connections and model slots, shared across expression streams.

    This contains no result cache. A stream only borrows capacity for actual model
    work; waiting for its next input never holds a model slot.
    """

    def __init__(self, api_key: str | None, concurrency: int, window: int) -> None:
        from chowder._native import AiServingRuntime

        # One-row requests are bounded by the upstream's concurrency; rows waiting for a text
        # list hold a worker but no request, so workers cover the (possibly wider) window.
        self.runtime = AiServingRuntime(api_key, max_inflight=concurrency)
        self.pool = ThreadPoolExecutor(max_workers=window, thread_name_prefix="chowder-ai")

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)


class StreamContext:
    """Cheap exchange-local cancellation; model workers never borrow Flight context.

    `principal` is the exchange's authenticated caller, which chooses its upstream, and
    `cancelled` is the exchange's own cancellation, readable from any thread (choosing an upstream
    may wait while this stream's loop can't run). A model call sees the upstream it runs against as
    `upstream_url` and `ai_serving_runtime`.
    """

    def __init__(
        self,
        stopped: threading.Event,
        runtime: Any = None,
        *,
        principal: Any = None,
        upstream_url: str | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self.stopped = stopped
        self.ai_serving_runtime = runtime
        self.principal = principal
        self.upstream_url = upstream_url
        self._cancelled = cancelled

    def is_cancelled(self) -> bool:
        return self.stopped.is_set() or (self._cancelled is not None and self._cancelled())


class _Choice(NamedTuple):
    """One upstream choice of an exchange: `number` counts choices, so a replacement that keeps
    the same address is still a different choice."""

    number: int
    upstream: Any
    resources: ModelResources


class _ExchangeUpstreams:
    """The upstream one AI exchange sends its rows to, chosen once per exchange, and replaced
    when the connection to it fails. Every upstream's resources are held until the exchange ends,
    since calls already running on a replaced one still finish on it."""

    def __init__(
        self, server: Any, route: str, principal: Any, cancelled: Callable[[], bool]
    ) -> None:
        self._server = server
        self._route = route
        self._principal = principal
        self._cancelled = cancelled
        self._lock = threading.Lock()
        self._held: list[Any] = []
        self._current = self._hold(
            0, server._inference_upstream(route, principal, cancelled=cancelled)
        )

    def _hold(self, number: int, upstream: Any) -> _Choice:
        resources = self._server._ai_model_resources(self._route, upstream)
        self._held.append(upstream)
        return _Choice(number, upstream, resources)

    def current(self) -> _Choice:
        with self._lock:
            return self._current

    def replace(self, failed: _Choice) -> _Choice:
        """The choice to send again to after `failed` lost its connection: the one already made
        if another call replaced `failed` first, otherwise a fresh one."""
        with self._lock:
            if self._current.number == failed.number:
                upstream = self._server._inference_upstream(
                    self._route, self._principal, failed=failed.upstream, cancelled=self._cancelled
                )
                self._current = self._hold(failed.number + 1, upstream)
            return self._current

    def close(self) -> None:
        for upstream in self._held:
            self._server._release_ai_model_resources(self._route, upstream)


class _RowWriter:
    def __init__(self) -> None:
        self.batch: pa.RecordBatch | None = None

    def begin(self, schema: pa.Schema) -> None:
        pass

    def write_batch(self, batch: pa.RecordBatch) -> None:
        if self.batch is not None or batch.num_rows != 1:
            raise ValueError("AI row adapter must return exactly one row")
        self.batch = batch


@contextlib.asynccontextmanager
async def native_compute(
    server: Any, request: dict[str, Any], context: StreamContext, window: int
) -> AsyncIterator[Callable[[pa.RecordBatch], Awaitable[pa.RecordBatch]]]:
    """Reuse native transports, validators and wire encoders, plus one HTTP pool."""
    from chowder._native import UpstreamUnreachableError

    route = request["route"] if request["fn"] == "infer" else "embed"
    upstreams = _ExchangeUpstreams(server, route, context.principal, context.is_cancelled)
    loop = asyncio.get_running_loop()
    jobs: set[Future[pa.RecordBatch]] = set()

    def run(batch: pa.RecordBatch, upstream: Any, resources: ModelResources) -> pa.RecordBatch:
        call_context = StreamContext(
            context.stopped,
            resources.runtime,
            principal=context.principal,
            upstream_url=upstream.url,
            cancelled=context.is_cancelled,
        )
        writer = _RowWriter()
        reader = pa.RecordBatchReader.from_batches(batch.schema, [batch])
        call = server._do_infer if request["fn"] == "infer" else server._do_embed
        call(request, call_context, reader, writer)
        if writer.batch is None:
            raise ValueError("AI row adapter returned no result")
        return writer.batch

    def one(batch: pa.RecordBatch) -> pa.RecordBatch:
        choice = upstreams.current()
        try:
            return run(batch, choice.upstream, choice.resources)
        except UpstreamUnreachableError:
            # The connection failed, not the rows: send them once more, to the upstream the
            # server chooses now.
            if context.is_cancelled():
                raise
            retry = upstreams.replace(choice)
            return run(batch, retry.upstream, retry.resources)

    async def compute(batch: pa.RecordBatch) -> pa.RecordBatch:
        job = upstreams.current().resources.pool.submit(one, batch)
        jobs.add(job)
        try:
            return await asyncio.wrap_future(job, loop=loop)
        finally:
            if job.done():
                jobs.discard(job)

    try:
        yield compute
    finally:
        # asyncio cancellation does not stop an already-running native worker.
        # Join this stream's jobs, not the shared pool or another query's work.
        for job in jobs:
            job.cancel()
        await asyncio.gather(
            *(asyncio.wrap_future(job, loop=loop) for job in jobs), return_exceptions=True
        )
        await asyncio.to_thread(upstreams.close)


def _read_chunk(reader: Any) -> Any:
    try:
        return reader.read_chunk()
    except StopIteration:
        return None


def serve_ai_stream(
    server: Any, request: dict[str, Any], context: Any, reader: Any, writer: Any
) -> None:
    route = request.get("route") if request["fn"] == "infer" else "embed"
    endpoint = server._inference_endpoints.get(route)
    if endpoint is None:
        raise flight.FlightServerError("AI streaming route is not configured")
    window = stream_window(endpoint)
    if not 1 <= window <= MAX_WINDOW:
        raise flight.FlightServerError("invalid AI streaming concurrency")
    stopped = threading.Event()
    row_context = StreamContext(
        stopped, principal=getattr(context, "principal", None), cancelled=context.is_cancelled
    )
    row_timeout_s = float(getattr(server, "request_timeout_s", 600))

    async def run() -> None:
        pending: dict[asyncio.Task[pa.RecordBatch], int] = {}
        buffered: deque[tuple[int, pa.RecordBatch]] = deque()
        reading: asyncio.Task[Any] | None = None
        input_done = False
        output_schema: pa.Schema | None = None
        input_schema: pa.Schema | None = None
        returned = 0
        next_identity = 0
        received_ids: set[int] = set()
        # Refill bounded input independently of backend completion. The adapter
        # owns model admission; up to wire_window(window) callbacks can include
        # queued replacements, but only window actual model calls may run.
        # A read started below that ceiling can add at most one bounded input batch.
        # A serving deployment can tighten message limits without changing the compute adapter.
        max_rows = min(window, getattr(server, "_ai_stream_max_rows", window))
        max_bytes = getattr(server, "_ai_stream_max_bytes", 32 * 1024 * 1024)
        try:
            async with server._ai_stream_compute(request, row_context, window) as compute:

                async def bounded_compute(row: pa.RecordBatch) -> pa.RecordBatch:
                    try:
                        return await asyncio.wait_for(compute(row), timeout=row_timeout_s)
                    except TimeoutError:
                        raise flight.FlightTimedOutError(
                            "AI model request deadline exceeded"
                        ) from None

                try:
                    while not input_done or buffered or pending:
                        if context.is_cancelled():
                            raise flight.FlightCancelledError("AI stream cancelled")
                        # Keep bounded ready work inside the backend's shared
                        # queue too. Its semaphore/pool owns the W model slots;
                        # waiting for a reply to cross back to this RPC loop
                        # before enqueueing a replacement leaves those slots idle.
                        while buffered and len(pending) < wire_window(window):
                            identity, row = buffered.popleft()
                            pending[asyncio.create_task(bounded_compute(row))] = identity
                        if reading is None and not input_done and len(buffered) < window:
                            reading = asyncio.create_task(asyncio.to_thread(_read_chunk, reader))
                        waiting = set(pending)
                        if reading is not None:
                            waiting.add(reading)
                        if not waiting:
                            break
                        done, _ = await asyncio.wait(
                            waiting, timeout=0.05, return_when=asyncio.FIRST_COMPLETED
                        )
                        if reading in done:
                            chunk = reading.result()
                            reading = None
                            if chunk is None:
                                input_done = True
                            else:
                                batch = chunk.data
                                if batch is None or chunk.app_metadata is not None:
                                    raise ValueError("AI input must contain data, not metadata")
                                if not 0 < batch.num_rows <= max_rows or batch.nbytes > max_bytes:
                                    raise ValueError(
                                        "AI stream input batch exceeds configured limits"
                                    )
                                if input_schema is None:
                                    input_schema = batch.schema
                                if (
                                    batch.schema != input_schema
                                    or batch.schema.names.count(ROW_ID) != 1
                                ):
                                    raise ValueError("AI stream input schema changed")
                                index = batch.schema.get_field_index(ROW_ID)
                                if index < 0:
                                    raise ValueError("AI stream input has no row identities")
                                identities = batch.column(index)
                                if identities.type != pa.uint64() or identities.null_count:
                                    raise ValueError("invalid AI stream row identities")
                                payload = batch.select(
                                    [i for i in range(batch.num_columns) if i != index]
                                )
                                for offset, identity in enumerate(identities.to_pylist()):
                                    if (
                                        identity < next_identity
                                        or identity >= next_identity + wire_window(window)
                                        or identity in received_ids
                                    ):
                                        raise ValueError(
                                            "duplicate or out-of-window AI row identity"
                                        )
                                    received_ids.add(identity)
                                    while next_identity in received_ids:
                                        received_ids.remove(next_identity)
                                        next_identity += 1
                                    buffered.append((identity, payload.slice(offset, 1)))
                        for task in done.intersection(pending):
                            identity = pending.pop(task)
                            batch = task.result()
                            if batch.num_rows != 1 or ROW_ID in batch.schema.names:
                                raise ValueError(
                                    "invalid AI adapter output cardinality or identity"
                                )
                            batch = batch.append_column(
                                ROW_ID, pa.array([identity], type=pa.uint64())
                            )
                            if output_schema is None:
                                output_schema = batch.schema
                                writer.begin(output_schema)
                            if batch.schema != output_schema:
                                raise ValueError("AI adapter output schema changed")
                            writer.write_batch(batch)
                            returned += 1
                    if received_ids or returned != next_identity:
                        raise ValueError("AI stream ended with missing row identities")
                    writer.write_metadata(
                        json.dumps({"type": "ai_complete", "rows": returned}).encode()
                    )
                finally:
                    stopped.set()
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
        except BaseException:
            # Wake a client waiting for results before joining its borrowed upload
            # reader. Half-closing input releases the read even if the source is
            # stalled, while preserving the server's authoritative error trailers.
            with contextlib.suppress(Exception):
                writer.write_metadata(b'{"type":"ai_abort"}')
            raise
        finally:
            stopped.set()
            if reading is not None:
                # Never let a reader outlive the native RPC context. Do not cancel
                # the asyncio wrapper: that would detach its still-blocked thread.
                with contextlib.suppress(Exception):
                    await reading

    asyncio.run(run())
