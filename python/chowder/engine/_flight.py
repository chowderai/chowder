"""chowder's Arrow Flight server — the remote/hybrid transport for the DataFusion engine.

A native Rust Arrow Flight endpoint exposing Chowder's operators as ``DoExchange`` ops over
the shared transport-neutral cores, so a remote ``chowder.Engine(location=…)`` can run
parse + inference on a beefier/hosted box while the **AI-aware planner stays
client-side** (the operator short-circuits/reorders in the client; remote only moves
*where* the compute runs):

  - ``parse``  — document ``(name, data)`` blobs in → page rows out (the server never touches the
                 caller's FS). Every other source is read by the client, which sends only the
                 compute (AI calls, media ranges) to the server.
  - ``infer`` / ``embed`` — an AI PROXY: the client ships the distinct
                 ``(document, question)`` (or text) batch, this server calls its configured
                 upstream inference tier, and streams the RAW per-row fields back for the client
                 to build the envelope from.
  - ``media`` — bounded client-owned byte ranges in; this server incrementally decodes audio,
                 extracts video frames and transcribes through the shared media producer —
                 with its in-process whisper.cpp, or, with ``CHOWDER_TRANSCRIBE_INFERENCE_URL``
                 set, by PROXYING speech to an OpenAI-compatible ``/v1/audio/transcriptions``
                 endpoint exactly as the AI faces proxy to theirs. The client cannot tell which.
                 Result credits preserve backpressure across the RPC.

**Inference DOES cross this transport, and that is a trust boundary.** Two consequences worth
stating plainly, because an earlier design advertised the inference URL for the client to dial
directly and this docstring outlived it (see ``do_action`` — that discovery action is retired):

1. **Client prompts and documents transit this server.** They are not opaque to it.
2. **This server forwards its token upstream as a bearer.** ``build_flight_server`` sends
   ``CHOWDER_INFERENCE_API_KEY`` — or, by default, the server's OWN ``CHOWDER_FLIGHT_TOKEN`` — to
   the
   inference endpoint on every proxied call (the documented one-secret deployment). So the Flight
   token and the llama-server API key are the same secret unless an operator separates them.

The faces here are a REFERENCE implementation: negotiated AI streams share a server-owned native
HTTP pool and bounded model capacity. Completion-order replies replenish the client conveyor;
there is no whole-batch wire fallback. A production tier may replace model execution through
the generic compute hook without changing the Flight contract.

The op + projection are carried in the exchange descriptor's command (JSON). Auth is
transport-only (account key + TLS) via :class:`~chowder.serving.SecurityConfig`'s
secure-by-bind model. Native Flight owns network serving, byte transfer and transport lifecycle;
this Python module retains policy and semantic backend integration. PyArrow remains at the
semantic Arrow boundary, not as a second serving endpoint. The module is imported lazily by
``chowder.serving.run_server`` (the registry's lazy-import hop).

Short-circuit: parse uploads follow source admission. Each admitted slot grants
one source; the client sends only granted sources. On an early LIMIT, the server
sends ``parse_upload_stop`` and drains granted input to the client's half-close
before completing the exchange, preserving already-produced rows. Consumer close
and query cancellation retire the exchange and its source work cooperatively.
See ``_parse_stream._await_upload_end`` for the completion-ordering constraint."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import secrets
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import pyarrow as pa
import pyarrow.flight as flight

from chowder._config import positive_int
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder.serving import (
    EMBED_PROMPT_CONTRACT_QWEN3_VL_V1,
    INFERENCE_ENDPOINT_ROUTES,
    SecurityConfig,
)
from chowder.whisper.proxy import WHISPER_CPP_BACKEND, OpenAITranscriptionRoute

from ._data_lease import (
    AI,
    AI_LEASES_FEATURE,
    AI_ROUTES,
    DOCUMENT_LEASES_FEATURE,
    HEARTBEAT_S,
    PARSE,
    DataLeases,
    SessionLeases,
    reservation_stage_key,
)
from ._data_lease import FEATURE as DATA_LEASE_FEATURE
from ._native_flight import SHUTDOWN_GRACE_S, NativeServerOwner, shutdown_grace

# Advertised by a server that grants GPU reservations (src/flight/reservation.rs).
GPU_RESERVATIONS_FEATURE = "gpu_reservations"
# How often a GPU reservation that is still being decided sends the client a heartbeat.
RESERVATION_HEARTBEAT_S = HEARTBEAT_S

if TYPE_CHECKING:
    from chowder.arrow._producer.shared import DemandedSource

_log = logging.getLogger("chowder.flight")
# How long a route whose upstream could not be asked about prompt lists sends chat requests before
# asking again.
_PROMPT_LIST_RETRY_S = 30.0


class InferenceUpstream(NamedTuple):
    """The model server one AI exchange sends a route's rows to, and the bearer it sends."""

    url: str
    api_key: str | None


# Wire version for every DoExchange command. Bump for incompatible command/schema
# changes; dispatch rejects mismatched peers.
_WIRE_V = FLIGHT_WIRE_VERSION


def _endpoint_output_identity(endpoint: dict[str, Any]) -> str | None:
    """Translate the reference proxy's pinned-output policy into the wire contract.

    A configured model hash retains the reference proxy's pinned-model caching
    policy. An explicit output_identity (including None to disable caching)
    overrides that policy. Clients never infer cache identity from provenance.
    """
    return endpoint.get("output_identity", endpoint.get("model_hash"))


_IMAGE_GEOMETRY_KEYS = ("factor", "min_pixels", "max_pixels")


def _endpoint_image_geometry(route: str, endpoint: dict[str, Any]) -> dict[str, int] | None:
    """Validate an endpoint's optional ``image_geometry``, the input geometry its model processor
    resizes images to (``{factor, min_pixels, max_pixels}``, the processor's ``smart_resize``).

    Advertised in the route's capability, it lets clients prepare each image to that exact size
    before sending, so the processor's own resize is a no-op (``src/ai/image_prep.rs``).
    The endpoint's ``output_identity`` must change whenever this geometry or the upstream's own
    image preparation changes. Only an image-capable ``infer`` or ``embed`` endpoint may declare
    one."""
    geometry = endpoint.get("image_geometry")
    if geometry is None:
        return None
    if route not in ("infer", "embed") or not endpoint.get("supports_images"):
        raise ValueError(
            f"{route} image_geometry applies only to an infer or embed endpoint with "
            "supports_images"
        )
    if not isinstance(geometry, Mapping) or set(geometry) != set(_IMAGE_GEOMETRY_KEYS):
        raise ValueError(
            f"{route} image_geometry must be a mapping of exactly {', '.join(_IMAGE_GEOMETRY_KEYS)}"
        )
    for key in _IMAGE_GEOMETRY_KEYS:
        if geometry[key] is None:
            raise ValueError(f"{route} image_geometry {key} must be a positive integer")
        positive_int(f"{route} image_geometry {key}", geometry[key])
    if geometry["min_pixels"] > geometry["max_pixels"]:
        raise ValueError(f"{route} image_geometry min_pixels must not exceed max_pixels")
    return {key: int(geometry[key]) for key in _IMAGE_GEOMETRY_KEYS}


def _drain_join(threads: Iterable[threading.Thread], q: queue.Queue[Any]) -> None:
    """Join ``threads`` (``stop`` already set by the caller), freeing one slot on
    ``q`` each poll so a producer parked in :func:`put_cancelable` returns and the
    thread can exit."""
    for t in threads:
        while t.is_alive():
            with contextlib.suppress(queue.Empty):
                q.get_nowait()
            t.join(timeout=0.1)


def _resolve_whisper_plan(runtime: Any) -> Any:
    """Resolve the server-owned transcription plan with one Flight error boundary."""

    try:
        return runtime.resolve("read_audio")
    except (FileNotFoundError, ImportError, ValueError, RuntimeError) as error:
        raise flight.FlightServerError(str(error)) from error


ACCOUNT_KEY_HEADER = "chowder-account-key"


def _authorize_account_key(token: str, headers: Mapping[str, list[str]]) -> None:
    """Validate the request's account key against the server's configured one.

    The key arrives only as exactly one ``chowder-account-key`` value (header keys arrive
    lowercase). ``authorization`` is never consulted: it carries a front-door credential for a
    proxy in front of this server, not this server's account key."""
    vals = headers.get(ACCOUNT_KEY_HEADER)
    # Constant-time: timing must not reveal how much of a key matched.
    if not vals or len(vals) != 1 or not secrets.compare_digest(vals[0].encode(), token.encode()):
        raise flight.FlightUnauthenticatedError("missing or invalid account key")


class ChowderFlightServer(NativeServerOwner):
    """Serves ``parse``, the three AI faces and ``media`` over ``DoExchange``, plus capability
    discovery over ``DoAction``. The AI faces PROXY to a configured upstream tier (they do not
    merely advertise it — see the module docstring's trust-boundary note), forwarding this
    server's own bearer token. Media transcription proxies the same way when a ``transcribe``
    endpoint is configured, and runs the server-owned whisper.cpp resident otherwise."""

    def __init__(
        self,
        location: str,
        *,
        inference_endpoints: dict[str, Any] | None = None,
        inference_api_key: str | None = None,
        onnx_runtime: Any = None,
        whisper_runtime: Any = None,
        reader_config: Any = None,
        security: SecurityConfig | None = None,
        data_leases: Any = None,
        media_device: str = "local",
        document_lanes: int = 0,
        ai_leases: bool = False,
        gpu_reservations: bool = False,
    ) -> None:
        from chowder.reader_config import normalize_reader_config

        # Validate before binding; all readers share the same normalized policy.
        self._reader_config = normalize_reader_config(reader_config)
        from chowder._native import PipelineAdmission

        self._media_source_limit = self._reader_config.source_concurrency
        # Reuse native cancellable admission; it creates no pool or scheduler.
        self._media_source_admission = PipelineAdmission(self._media_source_limit)
        self._onnx_runtime = onnx_runtime
        self._whisper_runtime = whisper_runtime
        # Upstream inference routes stay server-private. An absent route makes its AI face
        # fail with configuration guidance.
        endpoints = inference_endpoints or {}
        unknown_routes = set(endpoints).difference(INFERENCE_ENDPOINT_ROUTES)
        if unknown_routes:
            known = ", ".join(sorted(INFERENCE_ENDPOINT_ROUTES))
            unknown = ", ".join(sorted(map(repr, unknown_routes)))
            raise ValueError(
                f"unknown inference endpoint route(s): {unknown}; expected one of {known}"
            )
        endpoints = {route: dict(endpoint) for route, endpoint in endpoints.items()}
        # Each AI route's model files, read and verified once, here (see `validate_upstream`).
        self._served_files: dict[str, Any] = {}
        for route, endpoint in endpoints.items():
            concurrency = endpoint.get("concurrency", 1)
            if concurrency is None:
                raise ValueError(f"{route} concurrency must be a positive integer")
            positive_int(f"{route} concurrency", concurrency)
            endpoint["concurrency"] = concurrency
            if (geometry := _endpoint_image_geometry(route, endpoint)) is not None:
                endpoint["image_geometry"] = geometry
            if route != "transcribe":
                from ._ai_stream import validate_upstream

                self._served_files[route] = validate_upstream(route, endpoint)
        self._inference_endpoints = endpoints
        # Prompt-list conformance per route: None once lists are verified, else why they were
        # refused. A route absent here has not been answered conclusively yet.
        self._prompt_list_verdicts: dict[str, str | None] = {}
        # When an upstream that could not be asked yet may be asked again (monotonic seconds).
        self._prompt_list_retry_at: dict[str, float] = {}
        # One check at a time per route; routes never wait for each other.
        self._prompt_list_locks = {route: threading.Lock() for route in endpoints}
        # The hosted transcription arm. Built eagerly so a misconfigured route fails at server
        # build; `None` means media transcription runs the in-process whisper.cpp resident.
        transcribe_endpoint = endpoints.get("transcribe")
        self._transcription_proxy: OpenAITranscriptionRoute | None = (
            OpenAITranscriptionRoute.from_endpoint(transcribe_endpoint)
            if transcribe_endpoint
            else None
        )
        # Keep the proxy bearer separate from capability data; credentials must never be advertised.
        self._inference_api_key = inference_api_key
        self._ai_resources_lock = threading.Lock()
        # One shutdown at a time: a second caller (the serving thread's own `finally` while
        # another thread shuts down) waits for the first to retire every handler, rather than
        # skipping ahead and releasing resources a direct handler still uses.
        self._shutdown_lock = threading.Lock()
        self._transcription_serving: Any = None
        self._ai_resources: dict[Any, Any] = {}
        # Exchanges holding each chosen (non-configured) upstream's resources; at zero they close.
        self._ai_resource_holds: dict[InferenceUpstream, int] = {}
        # Connection/input retention and actual model work are different budgets.
        # Reject excess streams rather than queueing an expression behind its own
        # upstream stream. Hosted servers can tighten this resource budget.
        self._ai_stream_slots = threading.BoundedSemaphore(32)
        # Test counter of DoExchange streams by fn/op. Count once per accepted exchange command to
        # detect
        # regressions to per-row exchanges; tests read after the query drains.
        self.exchange_counts: dict[str, int] = {}
        # Finish semantic configuration before accepting requests. The native
        # endpoint reuses the same secure-bind and bearer/TLS policy owner.
        super().__init__(
            location,
            security=security if security is not None else SecurityConfig(),
        )
        # Every media query holds a data lease (`chowder.engine._data_lease`). Without
        # a direct listener, grants point media at the session connection itself.
        # `media_device` names the hardware class media runs on; it is part of the
        # static media revision, so a control plane and the processing server that
        # share a deployment agree on it (e.g. "NVIDIA L4").
        self._media_device = media_device
        self._data_leases = data_leases if data_leases is not None else SessionLeases()
        # Document lanes on leases: a client leases each lane of a query's document stream
        # (up to this many) and parses there directly. Zero keeps parsing on this server.
        if type(document_lanes) is not int or document_lanes < 0:
            super().shutdown()
            raise ValueError("document_lanes must be a non-negative integer")
        if document_lanes and PARSE not in getattr(self._data_leases, "faces", ()):
            super().shutdown()
            raise ValueError("document lanes need data leases that grant parse lanes")
        self._document_lanes = document_lanes
        # AI routes on leases: a client leases its AI route's processing server and streams
        # rows there directly. Off keeps AI exchanges on this server.
        if ai_leases and AI not in getattr(self._data_leases, "faces", ()):
            super().shutdown()
            raise ValueError("AI leases need data leases that grant AI routes")
        self._ai_leases = ai_leases
        # GPU reservations (src/flight/reservation.rs): every reserved stage gets the
        # query's `num_gpus` units (1 when unset) on this server itself, which has no GPU cap.
        self._gpu_reservations = gpu_reservations
        try:
            self._data_leases.start(self)
        except BaseException:
            super().shutdown()
            raise

    def _media_call_context(self, exchange: Any, headers: Any) -> Any:
        """Every media exchange belongs to a data lease; ending it cancels the exchange."""
        return self._data_leases.bind_session(exchange, headers)

    def do_action(self, context: Any, action: Any) -> Any:
        """Planning and lifecycle actions a remote client uses for capabilities, caching and leases.
        Auth
        flows through the same account credential. (The retired advertised-URL discovery action is
        gone — the client parses + infers over Flight, not by discovering the server's llama-server
        URL.)

        - ``server_capabilities`` — including exact embed dimensions; see
          :meth:`_server_capabilities`.
        - ``release_data_lease`` — end a data lease gracefully by its token, so its
          stream delivers queued reports before it ends. An optional ``reason`` is
          what its cancelled exchanges report to their client; see ``_data_lease``.
        """
        if action.type == "server_capabilities":
            return [flight.Result(json.dumps(self._server_capabilities()).encode())]
        if action.type == "transcription_capability":
            return [flight.Result(json.dumps(self._transcription_capability()).encode())]
        if action.type == "release_data_lease":
            request = json.loads(bytes(action.body))
            if not isinstance(request, dict):
                raise flight.FlightServerError("release_data_lease needs the lease token")
            token, reason = request.get("token"), request.get("reason")
            if not isinstance(token, str) or not (reason is None or isinstance(reason, str)):
                raise flight.FlightServerError("release_data_lease needs the lease token")
            try:
                released = self._data_leases.release(token, reason)
            except ValueError as error:
                raise flight.FlightServerError(str(error)) from None
            return [flight.Result(json.dumps({"released": released}).encode())]
        raise flight.FlightServerError(f"unknown action {action.type!r}")

    def _transcription_capability(self) -> dict[str, Any]:
        """Exact semantic/provenance identity, resolved only when media transcription needs it.

        Both arms answer the same shape. The hosted proxy's identity is static configuration; the
        in-process arm's is the resolved whisper.cpp plan plus its selected resident."""

        if self._transcription_proxy is not None:
            return self._transcription_proxy.capability()
        plan = _resolve_whisper_plan(self._whisper_runtime)
        try:
            output_identity = self._whisper_runtime.cache_output_identity(plan)
            candidate_identities = self._whisper_runtime.cache_candidate_identities(plan)
        except (FileNotFoundError, ImportError, ValueError, RuntimeError) as error:
            raise flight.FlightServerError(str(error)) from error
        return {
            "v": _WIRE_V,
            "backend": WHISPER_CPP_BACKEND,
            "revision": plan.fingerprint,
            "model": plan.resident.artifact.name,
            "model_hash": plan.model_hash,
            "decoder_contract_version": plan.execution.decoder_contract_version,
            "output_equivalence_id": output_identity,
            "output_equivalence_ids": list(candidate_identities),
            # A transport flow-control capability, not the resident's native state slot count.
            # The server still admits every exchange through its private effective plan.
            "max_inflight_transcriptions": plan.scheduling.media_window,
        }

    def _server_capabilities(self) -> dict[str, Any]:
        """Facts about THIS server that a client cannot derive locally but must know at PLAN time.

        Two things depend on it, both previously wrong or absent because the client had to guess:

        - ``models`` — model provenance and explicit ``output_identity`` for each AI face.
          Model/weight identity alone does not establish output equivalence: remote durable
          replay requires the advertised output identity, and a route may explicitly disable
          caching. The structured route's server-side confidence policy also participates
          in that identity; the client's installed scoring package cannot define it.
        - ``max_file_bytes`` — the size cap THIS server applies when parsing shipped blobs. The
          client's ``count(*)`` probe counts files locally, so it must count under the gate that
          will actually apply, not its own — else a mismatched pair makes ``count(*)`` disagree with
          its own scan in either direction.

        Versioned like exchange commands. Required capabilities must be present before execution;
        clients do not downgrade to an obsolete protocol when discovery fails."""
        from chowder._cache._results import SCHEMA_VERSION
        from chowder.arrow._producer.document_remote import FEATURE as document_results_feature
        from chowder.arrow._producer.media_stream import POLICY
        from chowder.arrow._producer.shared import _max_file_bytes

        from ._ai_stream import stream_window, wire_window
        from ._parse_stream import CHUNKS_FEATURE as parse_source_chunks_feature
        from ._parse_stream import FEATURE as parse_source_window_feature

        models: dict[str, dict[str, Any]] = {}
        for fn, ep in self._inference_endpoints.items():
            if fn == "transcribe":
                # Not an AI face: read_audio/read_videos have no model selector, and the media
                # client learns the transcription identity from `transcription_capability`.
                continue
            capability: dict[str, Any] = {
                "model": ep.get("model"),
                "model_hash": ep.get("model_hash"),
                "output_identity": _endpoint_output_identity(ep),
                "ai_stream_window": wire_window(stream_window(ep)),
            }
            if fn == "embed":
                capability.update(
                    dim=ep.get("dim"),
                    prompt_contract=ep.get("prompt_contract", EMBED_PROMPT_CONTRACT_QWEN3_VL_V1),
                )
            if fn == "infer":
                from chowder._native import confidence_method

                capability["confidence_method"] = confidence_method()
            # Clients prepare infer and embed images to this geometry before sending; absent, they
            # send the original bytes (src/ai/image_prep.rs).
            if ep.get("image_geometry") is not None:
                capability["image_geometry"] = dict(ep["image_geometry"])
            models[fn] = capability
        max_file_bytes = _max_file_bytes()
        return {
            "v": _WIRE_V,
            "wire_version": _WIRE_V,
            "faces": {
                # The source kinds this server reads from uploaded blobs (``parse``). Other
                # sources are read by the client; only their compute is sent here.
                "sources": ["document"],
                "ai": sorted(models),
            },
            "limits": {
                "max_file_bytes": max_file_bytes,
                "media_source_window": self._media_source_limit,
                "document_source_window": self._reader_config.source_concurrency,
                **({"document_lanes": self._document_lanes} if self._document_lanes else {}),
            },
            "media_policies": [POLICY],
            "media_transcription": self._media_transcription_capability(),
            "media_revision": self._media_revision(),
            "document_result_version": SCHEMA_VERSION,
            # Named semantic/protocol capabilities only. Deployment topology, provider settings,
            # slot counts, upstream URLs, and credentials are deliberately absent.
            "features": [
                "ai_stream",
                "output_identity",
                parse_source_window_feature,
                parse_source_chunks_feature,
                document_results_feature,
                "media_ranges",
                "media_transcript_stream",
                "media_source_results",
                "embed_prompt_contract",
                "source_manifest_pushdown",
                "structured_confidence_identity",
                *(
                    ["infer_image_input"]
                    if self._inference_endpoints.get("infer", {}).get("supports_images")
                    else []
                ),
                *(
                    ["embed_image_input"]
                    if self._inference_endpoints.get("embed", {}).get("supports_images")
                    else []
                ),
                DATA_LEASE_FEATURE,
                *([DOCUMENT_LEASES_FEATURE] if self._document_lanes else []),
                *([AI_LEASES_FEATURE] if self._ai_leases else []),
                *([GPU_RESERVATIONS_FEATURE] if self._gpu_reservations else []),
            ],
            "models": models,
        }

    def _exchange_request(self, command: bytes) -> dict[str, Any]:
        try:
            req = json.loads(command.decode())
        except Exception as exc:
            raise flight.FlightServerError(f"invalid exchange command: {exc!r}") from exc
        # Require the current wire version on every data-plane command; incompatible
        # clients must fail instead of silently misreading fields.
        if not isinstance(req, dict):
            raise flight.FlightServerError("invalid exchange command: expected an object")
        v = req.get("v")
        if type(v) is not int or v != _WIRE_V:
            raise flight.FlightServerError(
                f"unsupported wire-contract version v={v!r} (this server speaks v={_WIRE_V}); "
                "upgrade the older peer — mixed chowder versions must not silently misparse"
            )
        fn = req.get("fn")
        if not isinstance(fn, str) or fn not in {
            "infer",
            "embed",
            "parse",
            "media",
            "data_lease",
            "gpu_reservation",
        }:
            raise flight.FlightServerError(f"unknown exchange fn {fn!r}")
        # Diagnostic state has only the finite current operations as keys, never
        # arbitrary user-supplied names (or malformed unhashable JSON values).
        self.exchange_counts[fn] = self.exchange_counts.get(fn, 0) + 1
        return req

    def do_exchange(
        self, context: Any, descriptor: flight.FlightDescriptor, reader: Any, writer: Any
    ) -> None:
        req = self._exchange_request(bytes(descriptor.command))
        # NativeHandler is the sole ingress and binds the RPC-owned token.
        # Deployment wrappers can add deadlines through the same context.
        self._dispatch_exchange(req, context, reader, writer, context.is_cancelled)

    def _dispatch_exchange(
        self,
        req: dict[str, Any],
        context: Any,
        reader: Any,
        writer: Any,
        cancel_check: Callable[[], bool] | None,
    ) -> None:
        """Dispatch the current wire contract from native ingress."""
        fn = req.get("fn")
        if fn == "data_lease":
            self._data_leases.serve(
                writer, context.is_cancelled, getattr(context, "principal", None), req
            )
        elif fn == "gpu_reservation":
            self._serve_gpu_reservation(req, context, writer)
        elif fn in {"infer", "embed"}:
            from ._ai_stream import serve_ai_stream

            if not self._ai_stream_slots.acquire(blocking=False):
                raise flight.FlightUnavailableError("AI stream admission is full")
            try:
                serve_ai_stream(self, req, context, reader, writer)
            finally:
                self._ai_stream_slots.release()
        elif fn == "parse":
            self._do_parse(req, reader, writer, context)
        elif fn == "media":
            from ._media import serve_media

            permit = self._media_source_admission.acquire()
            assert permit is not None
            with contextlib.closing(permit):
                serve_media(self, req, reader, writer)
        else:
            raise flight.FlightServerError(f"unknown exchange fn {fn!r}")

    # Boolean-infer wire fields must match src/flight/mod.rs decode_boolean_wire in
    # name, order and type. The client builds the envelope and casts confidence f64→f32.
    _BOOLEAN_WIRE_SCHEMA = pa.schema(
        [
            ("output", pa.bool_()),
            ("confidence", pa.float64()),
            ("confidence_method", pa.string()),
            ("confidence_error", pa.string()),
            ("error", pa.string()),
            ("model", pa.string()),
            ("model_hash", pa.string()),
            ("prompt_n", pa.int64()),
            ("prompt_ms", pa.float64()),
            ("predicted_n", pa.int64()),
            ("predicted_ms", pa.float64()),
            # A three-way classifier's label probabilities; null for a generative model.
            ("probability_true", pa.float64()),
            ("probability_false", pa.float64()),
            ("probability_unknown", pa.float64()),
        ]
    )

    def _do_infer_boolean(
        self, req: dict[str, Any], context: Any, reader: Any, writer: Any
    ) -> None:
        """Run the Boolean infer route over a shipped ``(document, question)`` batch and stream
        the raw per-row fields back. The CLIENT builds the envelope (like
        structured infer/embed), so it owns provenance-broadcast + null-output and this server
        can't diverge from the Local arm. chowder.serve() IS a Local adapter with a Flight skin;
        inference hits the configured upstream directly, so the server never re-enters local/remote
        switch. The streaming coordinator supplies one row and the replica-owned native runtime;
        model admission and the HTTP pool are shared across these adapter calls."""
        from chowder._native import boolean_batch

        endpoint = self._inference_endpoints.get("infer:bool") or {}
        url = getattr(context, "upstream_url", None) or endpoint.get("url")
        if not url:
            raise flight.FlightServerError(
                "this server has no Boolean infer route configured (set "
                "CHOWDER_INFER_BOOLEAN_INFERENCE_URL)"
            )
        self._validate_output_identity(endpoint, req)
        table = reader.read_all()
        documents = table.column("document").to_pylist()
        questions = table.column("question").to_pylist()
        runtime = self._ai_native_runtime(context)
        files = self._served_files.get("infer:bool")
        if files is not None and files.classifies:
            # A classifier route: the transport renders each row from the contract and asks the
            # server's /classify (no prompt-list check: nothing is rendered by the server).
            transport: dict[str, Any] = {
                "dialect": endpoint["dialect"],
                "served_model": endpoint["served_model"],
                "batch_rows": endpoint["batch_rows"],
                "batch_requests": endpoint["batch_requests"],
                "files": files,
            }
        else:
            transport = self._prompt_lists(
                "infer:bool", endpoint, runtime, context.is_cancelled, url
            )
        parsed = boolean_batch(
            url,
            questions,
            documents,
            concurrency=endpoint["concurrency"],
            cancel_check=context.is_cancelled,
            runtime=runtime,
            **transport,
        )
        n = len(documents)
        model = endpoint.get("model")
        model_hash = endpoint.get("model_hash")
        probabilities = parsed.get("probabilities") or [None] * n

        def probability(label: int) -> list[float | None]:
            return [None if p is None else p[label] for p in probabilities]

        # Broadcast model/model_hash to EVERY row (like `_do_infer`), not null-gated — the client
        # reads them as query-constant (first valid) and `build_boolean_envelope` stamps every row,
        # so a null-input row carries the model, matching the Local arm.
        env = pa.record_batch(
            {
                "output": parsed["output"],
                "confidence": parsed["confidence"],
                "confidence_method": parsed["confidence_method"],
                "confidence_error": parsed["confidence_error"],
                "error": parsed["error"],
                "model": [model] * n,
                "model_hash": [model_hash] * n,
                "prompt_n": parsed["prompt_n"],
                "prompt_ms": parsed["prompt_ms"],
                "predicted_n": parsed["predicted_n"],
                "predicted_ms": parsed["predicted_ms"],
                "probability_true": probability(0),
                "probability_false": probability(1),
                "probability_unknown": probability(2),
            },
            schema=self._BOOLEAN_WIRE_SCHEMA,
        )
        writer.begin(env.schema)
        writer.write_batch(env)

    def _do_infer(self, req: dict[str, Any], context: Any, reader: Any, writer: Any) -> None:
        """Proxy structured/free-form inference and return raw per-row results.

        The client builds its declared Arrow output type. Require the configured infer route;
        a Boolean specialist is not a valid fallback merely because a grammar can constrain
        its output shape.
        """
        route = req.get("route")
        if route is None:
            raise flight.FlightServerError("infer request requires an explicit 'route'")
        if route == "infer:bool":
            self._do_infer_boolean(req, context, reader, writer)
            return
        if route != "infer":
            raise flight.FlightServerError(f"unknown infer route {route!r}")

        from chowder._native import infer_batch

        url = getattr(context, "upstream_url", None) or self._inference_endpoints.get(
            "infer", {}
        ).get("url")
        if not url:
            raise flight.FlightServerError(
                "this server has no infer inference tier configured: set "
                "CHOWDER_INFER_INFERENCE_URL"
            )
        endpoint = self._inference_endpoints["infer"]
        self._validate_output_identity(endpoint, req)
        # An absent schema requests free-form decoding. Preserve None: JSON "null" would
        # instead constrain generation to the null value. Match the local InferConstraint arm.
        schema = req.get("schema")
        schema_str = None if schema is None else json.dumps(schema)
        table = reader.read_all()
        input_kind = req.get("input_kind", "text")
        if input_kind not in {"text", "image"}:
            raise flight.FlightServerError("unsupported infer input kind")
        if input_kind == "image" and not endpoint.get("supports_images"):
            raise flight.FlightServerError("server does not support image inference")
        document_type = table.schema.field("document").type
        if input_kind == "image":
            if not pa.types.is_large_binary(document_type):
                raise flight.FlightServerError(
                    "image infer requires a large_binary document column"
                )
        elif not (pa.types.is_string(document_type) or pa.types.is_large_string(document_type)):
            raise flight.FlightServerError("text infer requires a string document column")
        documents = table.column("document").to_pylist()
        questions = table.column("question").to_pylist()
        runtime = self._ai_native_runtime(context)
        parsed = infer_batch(
            url,
            questions,
            documents if input_kind == "text" else [None] * len(documents),
            schema_str,
            concurrency=endpoint["concurrency"],
            cancel_check=context.is_cancelled,
            runtime=runtime,
            image_documents=documents if input_kind == "image" else None,
            **(
                self._prompt_lists("infer", endpoint, runtime, context.is_cancelled, url)
                if input_kind == "text"
                else {}
            ),
        )
        n = len(documents)
        wire = pa.record_batch(
            {
                "output_json": pa.array(parsed["output_json"], pa.string()),
                "confidence_json": pa.array(parsed["confidence_json"], pa.string()),
                "confidence_error": pa.array(parsed["confidence_error"], pa.string()),
                "confidence_method": pa.array(parsed["confidence_method"], pa.string()),
                "truncated": pa.array(parsed["truncated"], pa.bool_()),
                "error": pa.array(parsed["error"], pa.string()),
                "prompt_n": pa.array(parsed["prompt_n"], pa.int64()),
                "prompt_ms": pa.array(parsed["prompt_ms"], pa.float64()),
                "predicted_n": pa.array(parsed["predicted_n"], pa.int64()),
                "predicted_ms": pa.array(parsed["predicted_ms"], pa.float64()),
                "model": pa.array([endpoint.get("model")] * n, pa.string()),
                "model_hash": pa.array([endpoint.get("model_hash")] * n, pa.string()),
            }
        )
        writer.begin(wire.schema)
        writer.write_batch(wire)

    @staticmethod
    def _validate_output_identity(endpoint: dict[str, Any], req: dict[str, Any]) -> None:
        expected = req.get("output_identity")
        if expected is not None and expected != _endpoint_output_identity(endpoint):
            raise flight.FlightServerError(
                "inference output identity changed; reconnect the client"
            )

    def _do_embed(self, req: dict[str, Any], context: Any, reader: Any, writer: Any) -> None:
        """The embed face: run the adapter over shipped text or negotiated encoded-image inputs
        using the configured upstream dialect (including llama.cpp or vllm) and stream the RAW
        vectors back (a List<f32> column) + error +
        provenance. The client builds the FixedSizeList<f32, N> envelope (it resolved N at plan time
        from the cached capability document). A null input is a
        null-output row."""
        from chowder._native import embed_batch

        endpoint = self._inference_endpoints.get("embed") or {}
        url = getattr(context, "upstream_url", None) or endpoint.get("url")
        if not url:
            raise flight.FlightServerError(
                "this server has no embed inference tier configured "
                "(set CHOWDER_EMBED_INFERENCE_URL)"
            )
        self._validate_output_identity(endpoint, req)
        input_kind = req.get("input_kind", "text")
        if input_kind not in ("text", "image"):
            raise flight.FlightServerError("unsupported embed input kind")
        if input_kind == "image" and not endpoint.get("supports_images"):
            raise flight.FlightServerError("server does not support image embeddings")
        normalize = bool(req.get("normalize", True))
        requested_contract = req.get("prompt_contract")
        configured_contract = endpoint.get("prompt_contract", EMBED_PROMPT_CONTRACT_QWEN3_VL_V1)
        if requested_contract != configured_contract:
            raise flight.FlightServerError(
                "embed prompt-contract mismatch: "
                f"client requested {requested_contract!r}, server route is {configured_contract!r}"
            )
        table = reader.read_all()
        column = table.column("image" if input_kind == "image" else "text")
        if input_kind == "image" and not pa.types.is_large_binary(column.type):
            raise flight.FlightServerError("image embed requires a large_binary image column")
        values = column.to_pylist()
        n = len(values)
        parsed = embed_batch(
            url,
            [None] * n if input_kind == "image" else values,
            normalize,
            configured_contract,
            concurrency=endpoint["concurrency"],
            runtime=self._ai_native_runtime(context),
            cancel_check=context.is_cancelled,
            images=values if input_kind == "image" else None,
            dialect=endpoint["dialect"],
            served_model=endpoint.get("served_model"),
            batch_rows=endpoint["batch_rows"],
            batch_requests=endpoint["batch_requests"],
            files=self._served_files.get("embed"),
        )
        wire = pa.record_batch(
            {
                "vector": pa.array(parsed["vector"], pa.list_(pa.float32())),
                # Required wire column; null values represent unavailable provider usage.
                "processed_tokens": pa.array(parsed["processed_tokens"], pa.uint64()),
                "error": pa.array(parsed["error"], pa.string()),
                "model": pa.array([endpoint.get("model")] * n, pa.string()),
                "model_hash": pa.array([endpoint.get("model_hash")] * n, pa.string()),
            }
        )
        writer.begin(wire.schema)
        writer.write_batch(wire)

    # Blob parsing is for documents only. Audio/video use the media range exchange; every other
    # source is read by the client, which sends only its compute here.
    def _parse_schema(self, kind: str, columns: list[str] | None) -> Any:
        """The projected OUTPUT schema for `kind` (validates `columns`; raises loudly on an unknown
        kind or column BEFORE any reader thread starts). Derived from the shared
        `source_kind_schemas` registry."""
        from chowder.arrow.schema import source_kind_schemas

        entry = source_kind_schemas().get(kind) if kind == "document" else None
        if entry is None:
            raise ValueError(
                f"remote parse: source kind {kind!r} is not supported by this server "
                "(supported: document; other sources are read by the client)"
            )
        full, validate = entry
        return pa.schema([full.field(c) for c in validate(columns)])

    def _parse_pages(
        self,
        kind: str,
        blobs: Iterator[DemandedSource | tuple[str, bytes]],
        *,
        columns: list[str] | None,
        limit: int | None,
        filters: list[tuple[str, str, Any]] | None = None,
        reader_config: Any = None,
    ) -> Iterator[Any]:
        """The RecordBatch iterator for document `kind` over the shipped blobs: sources the exchange
        uploads on demand (each received on the reader's admitted slot), or `(name, bytes)`.
        `filters` are the pushed structural predicates (same `(name, op, value)` form every
        producer's `filters=` takes), forwarded so the remote parse skips what a local scan
        would."""
        from chowder.arrow._producer import document

        reader_config = reader_config if reader_config is not None else self._reader_config

        if kind == "document":
            return document.iter_document_batches_from_blobs(
                blobs,
                _cache_results=False,
                columns=columns,
                limit=limit,
                filters=filters,
                _reader_config=reader_config,
                _onnx_runtime=self._onnx_runtime,
                _source_done=True,
            )
        raise ValueError(f"remote parse: unsupported kind {kind!r}")

    def _inference_upstream(
        self,
        route: str,
        principal: Any,
        failed: InferenceUpstream | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> InferenceUpstream:
        """The upstream one AI exchange sends ``route``'s rows to.

        Called once per exchange with its authenticated ``principal``, and again with ``failed``
        when the connection to that upstream failed, so a replacement can be chosen; the rows in
        flight are then sent once more to the returned upstream. The reference server always
        returns the configured route and this server's own bearer. A deployment that gives each
        caller its own model server overrides this; it may be called from several threads at once.
        Every upstream of a route must serve that route's configured model, chat template and
        tokenizer: capabilities, output identity and the prompt-list check are per route.
        ``cancelled`` reports the exchange's cancellation from any thread: an override that waits
        for an upstream (one starting, or queued for a free one) checks it and stops waiting.
        """
        return InferenceUpstream(
            str(self._inference_endpoints[route]["url"]), self._inference_api_key
        )

    def _configured_upstreams(self) -> dict[str, InferenceUpstream]:
        """Each AI route's configured upstream: its URL with this server's own bearer."""
        return {
            name: InferenceUpstream(str(ep["url"]), self._inference_api_key)
            for name, ep in self._inference_endpoints.items()
            if name in {"infer:bool", "infer", "embed"}
        }

    def _ai_model_resources(self, route: str, upstream: InferenceUpstream | None = None) -> Any:
        """Connections and model slots for ``route`` on ``upstream`` (default: the configured one).

        One upstream (URL and bearer) has one set of resources, however a route reached it, so
        routes that send to one replica share its capacity: the smallest concurrency and widest
        window of the routes configured there (or of ``route``'s own configured group, for an
        upstream no route is configured on). A configured upstream's resources live as long as the
        server; any other's are held per exchange and closed when the last exchange releases them
        (`_release_ai_model_resources`)."""
        from ._ai_stream import ModelResources, stream_window

        configured = self._configured_upstreams()
        key = upstream or configured[route]
        sharing = [self._inference_endpoints[name] for name, up in configured.items() if up == key]
        if not sharing:
            sharing = [
                self._inference_endpoints[name]
                for name, up in configured.items()
                if up == configured[route]
            ]
        with self._ai_resources_lock:
            if key not in self._ai_resources:
                self._ai_resources[key] = ModelResources(
                    key.api_key,
                    min(ep["concurrency"] for ep in sharing),
                    max(stream_window(ep) for ep in sharing),
                )
            if key not in configured.values():
                self._ai_resource_holds[key] = self._ai_resource_holds.get(key, 0) + 1
            return self._ai_resources[key]

    def _release_ai_model_resources(self, route: str, upstream: InferenceUpstream) -> None:
        """Release one exchange's hold on ``upstream``; the last release closes its resources."""
        if upstream in self._configured_upstreams().values():
            return
        with self._ai_resources_lock:
            self._ai_resource_holds[upstream] -= 1
            if self._ai_resource_holds[upstream]:
                return
            del self._ai_resource_holds[upstream]
            resources = self._ai_resources.pop(upstream, None)
        if resources is not None:
            resources.close()

    def _media_observer(self, request: dict[str, Any]) -> Any:
        """A deployment's per-exchange media stage observer, ``(stage, seconds, units)``, or None.

        The reference server observes nothing; a serving deployment overrides this to feed its
        telemetry (stage timings, transcribed audio) from the one media face."""
        return None

    def _transcription_runtime(self) -> Any:
        """The pooled serving runtime every transcription-endpoint call shares (connections are
        reused across clips, spans and planning calls; its client carries the bearer)."""
        from chowder._native import AiServingRuntime

        with self._ai_resources_lock:
            if self._transcription_serving is None:
                self._transcription_serving = AiServingRuntime(self._inference_api_key)
            return self._transcription_serving

    def _media_transcription_capability(self) -> Any:
        """The transcription facts media exchanges on this server run under."""
        from ._media import media_capability

        return media_capability(self._transcription_proxy)

    def _media_transcription_facts(self) -> Any:
        """The deployment's transcription facts, independent of the decoder host."""
        from ._media import transcription_facts

        return transcription_facts(self._transcription_proxy)

    def _media_revision(self) -> str:
        """Static identity of this media deployment, advertised to every client.

        It covers what a control plane can know without the processing hardware:
        pipeline, codec builds, transcription facts and the configured device class.
        The processing server's own result identity (which includes its decoder
        driver) arrives in each data lease grant with this same revision.
        """
        from chowder._native import _video_encoder_identity
        from chowder.arrow._producer.media_stream import POLICY, pcm_output_identity
        from chowder.runtime.plan import canonical_fingerprint

        pipeline, jpeg, scaling, host = _video_encoder_identity()
        # A server that processes its own media knows its decoder host; a control
        # plane for other processing servers states their configured device class.
        device = host if self._media_device == "local" else self._media_device
        return str(
            canonical_fingerprint(
                "chowder.media.deployment",
                3,
                {
                    "policy": POLICY,
                    "pcm": pcm_output_identity(),
                    "video": [pipeline, jpeg, scaling],
                    "device": device,
                    # Static facts only: the capability's output identity also
                    # covers the decoder host, which differs between a control plane
                    # and the processing servers it leases.
                    "transcription": self._media_transcription_facts(),
                },
            )
        )

    def _ai_lease_facts(self, route: str) -> dict[str, Any]:
        """What an AI lease grant states about the model it serves ``route`` under: this
        server's own capability entry for the route, which the client checks against the one it
        planned with."""
        if not self._ai_leases:
            raise flight.FlightServerError("this server grants no AI data leases")
        model: dict[str, Any] | None = self._server_capabilities()["models"].get(route)
        if model is None:
            raise flight.FlightServerError(f"AI route {route!r} is not configured here")
        return model

    def _grant_gpu_reservation(
        self, stages: list[dict[str, Any]], num_gpus: int | None
    ) -> tuple[list[int], str | None]:
        """Each requested stage's unit count, and the notice when some stage got fewer than
        asked. This server has no GPU cap: every stage gets ``num_gpus`` units (1 when unset), all
        served by this one process. It refuses a query whose document streams its parse
        admission cannot run at once, before any lease is granted. A serving deployment
        overrides this with its own split, and refuses by raising."""
        from chowder.onnx.planning import read_documents_admission_limit

        units = num_gpus or 1
        for stage in stages:
            if stage.get("face") == "parse":
                streams = units * int(stage.get("scans") or 1)
                admission = read_documents_admission_limit()
                if streams > admission:
                    raise flight.FlightServerError(
                        f"this server parses at most {admission} document streams at once; "
                        f"the query needs {streams} ({units} units for each of its document scans)"
                    )
        return [units] * len(stages), None

    def _serve_gpu_reservation(self, req: dict[str, Any], context: Any, writer: Any) -> None:
        """Grant one query's GPU stages at once (``gpu_reservation``), then hold the exchange open
        with heartbeats for the query's life. Heartbeats also cover a grant that takes a while.
        Every lease opened under the reservation names it and its unit, and ends with it. A
        request naming ``extends`` (the query's live reservation) adds a stage the query first
        needs mid-query, and is granted or refused like any other; it ends with its own exchange
        and with the reservation it extends. An ``extends`` naming no live reservation of the
        caller's is refused UNAVAILABLE, alike for an unknown, an ended or a foreign id."""
        if not self._gpu_reservations:
            raise flight.FlightServerError("this server grants no GPU reservations")
        stages = req.get("stages")
        if (
            not isinstance(stages, list)
            or not stages
            or not all(isinstance(stage, dict) for stage in stages)
        ):
            raise flight.FlightServerError("a GPU reservation lists its stages")
        keys = [reservation_stage_key(stage) for stage in stages]
        if len(set(keys)) != len(keys):
            raise flight.FlightServerError("a GPU reservation lists each stage once")
        for face, route in keys:
            if face not in {PARSE, AI, "media"} or (face == AI and route not in AI_ROUTES):
                raise flight.FlightServerError(f"unknown GPU stage {face!r}")
        num_gpus = req.get("num_gpus")
        if num_gpus is not None and (type(num_gpus) is not int or not 1 <= num_gpus <= 64):
            raise flight.FlightServerError("num_gpus is an integer from 1 to 64")
        extends = None
        if "extends" in req:
            # A stage its query first needs mid-query (documents whose cache entry turned out
            # stale): decided like any reservation, for the same query.
            extends = self._data_leases.reservations.require_live(
                req["extends"], getattr(context, "principal", None)
            )
        decided: queue.Queue[Any] = queue.Queue(maxsize=1)

        def decide() -> None:
            try:
                decided.put(self._grant_gpu_reservation(stages, num_gpus))
            except BaseException as error:  # re-raised on the exchange below
                decided.put(error)

        threading.Thread(target=decide, name="chowder-gpu-reservation", daemon=True).start()
        while True:
            try:
                outcome = decided.get(timeout=RESERVATION_HEARTBEAT_S)
                break
            except queue.Empty:
                if context.is_cancelled():
                    return
                writer.write_metadata(b'{"type":"heartbeat"}')
        if isinstance(outcome, BaseException):
            raise outcome
        units, notice = outcome
        reservations = self._data_leases.reservations
        reservation = reservations.open(
            getattr(context, "principal", None), dict(zip(keys, units, strict=True)), extends
        )
        try:
            granted = [
                {
                    **{key: stage[key] for key in ("face", "route") if key in stage},
                    "units": count,
                    **({"lanes_per_unit": 1} if stage.get("face") == PARSE else {}),
                }
                for stage, count in zip(stages, units, strict=True)
            ]
            writer.write_metadata(
                json.dumps(
                    {
                        "type": "reservation",
                        "id": reservation.id,
                        "stages": granted,
                        **({"notice": notice} if notice else {}),
                    }
                ).encode()
            )
            # Held until the client leaves, or the reservation ends otherwise (the one it
            # extends ended).
            while not context.is_cancelled() and not reservation.ended.is_set():
                beat = time.monotonic() + HEARTBEAT_S
                while time.monotonic() < beat:
                    if context.is_cancelled() or reservation.ended.is_set():
                        return
                    time.sleep(0.05)
                writer.write_metadata(b'{"type":"heartbeat"}')
        finally:
            reservations.end(reservation)

    def _media_lease_facts(self) -> dict[str, str]:
        """What a data lease grant states about the server that processes its media."""
        from chowder.arrow._producer.media_stream import result_output_identity

        return {
            "media_revision": self._media_revision(),
            "media_result_identity": result_output_identity(),
        }

    def shutdown(self, grace_s: float = SHUTDOWN_GRACE_S) -> None:
        # Ending leases cancels direct exchanges; then Flight waits for handlers
        # before releasing their shared model resources. Both endpoints begin closing their
        # connections, and arm the deadline that closes any still open, before either waits
        # for its backend handlers: connections close within one grace however long a
        # handler runs.
        shutdown_grace(grace_s)
        with self._shutdown_lock:
            self._retire_endpoints(grace_s)

    def _retire_endpoints(self, grace_s: float) -> None:
        leases = self._data_leases
        if isinstance(leases, DataLeases):
            leases.begin_shutdown(grace_s)
            self.begin_shutdown(grace_s)
            leases.shutdown(grace_s=grace_s)
        else:
            # A deployment's own lease owner keeps the no-argument shutdown contract.
            leases.shutdown()
        super().shutdown(grace_s=grace_s)
        with self._ai_resources_lock:
            resources, self._ai_resources = self._ai_resources, {}
            # The transcription runtime's worker threads and connection pool end with their owner:
            # dropping the last reference shuts its reactor down (no handler still borrows it).
            self._transcription_serving = None
        for resource in resources.values():
            resource.close()

    def _prompt_lists(
        self,
        route: str,
        endpoint: dict[str, Any],
        runtime: Any,
        cancel_check: Any,
        url: str | None = None,
    ) -> dict[str, Any]:
        """The list settings a text `infer` route's rows go with: its configured prompt lists once
        its upstream has shown that rendered prompts, and the local tokenizer, reproduce its own
        chat requests; otherwise none, so each row is one chat request.

        Rows never wait for the check: while one row asks, the route's other rows send chat
        requests, and each route asks independently. A refusal is kept and logged once; an
        upstream that could not be asked yet (still starting) is asked again after a short wait.
        The check asks the exchange's own upstream (``url``, the configured one by default); its
        verdict holds for the route, since every upstream of a route serves its configured model.
        """
        if endpoint.get("batch_rows", 1) <= 1:
            return {}
        if route not in self._prompt_list_verdicts:
            lock = self._prompt_list_locks[route]
            if not lock.acquire(blocking=False):
                return {}
            try:
                if (
                    route not in self._prompt_list_verdicts
                    and time.monotonic() >= self._prompt_list_retry_at.get(route, 0.0)
                ):
                    self._ask_prompt_lists(
                        route, endpoint, runtime, cancel_check, url or endpoint["url"]
                    )
            finally:
                lock.release()
        if self._prompt_list_verdicts.get(route, "unanswered") is not None:
            return {}
        return {
            "dialect": endpoint["dialect"],
            "served_model": endpoint["served_model"],
            "batch_rows": endpoint["batch_rows"],
            "batch_requests": endpoint["batch_requests"],
            "files": self._served_files[route],
        }

    def _ask_prompt_lists(
        self, route: str, endpoint: dict[str, Any], runtime: Any, cancel_check: Any, url: str
    ) -> None:
        from chowder._native import prompt_list_conformance

        refused = prompt_list_conformance(
            url,
            endpoint["served_model"],
            self._served_files[route],
            cancel_check,
            runtime=runtime,
        )
        if refused is not None and refused[0]:
            self._prompt_list_retry_at[route] = time.monotonic() + _PROMPT_LIST_RETRY_S
            _log.info(
                "%s sends chat requests for now: prompt lists could not be checked yet: %s",
                route,
                refused[1],
            )
            return
        self._prompt_list_verdicts[route] = None if refused is None else refused[1]
        if refused is not None:
            _log.warning(
                "%s sends one chat request per row: prompt lists refused: %s", route, refused[1]
            )

    @staticmethod
    def _ai_native_runtime(context: Any) -> Any:
        runtime = getattr(context, "ai_serving_runtime", None)
        if runtime is None:
            raise flight.FlightServerError(
                "AI callback requires its exchange-owned serving runtime"
            )
        return runtime

    def _ai_stream_compute(self, request: dict[str, Any], context: Any, window: int) -> Any:
        """Backend seam; scheduling and Flight ownership remain shared.

        Callbacks include bounded queued replacements, not only active model
        work. An adapter must enforce its shared replica capacity internally and
        drain this exchange's cancelled work before leaving the context manager.
        """
        from ._ai_stream import native_compute

        return native_compute(self, request, context, window)

    def _do_parse(self, req: dict[str, Any], reader: Any, writer: Any, context: Any = None) -> None:
        from ._parse_stream import serve_parse_stream

        serve_parse_stream(self, req, reader, writer)


def build_flight_server(
    location: str,
    *,
    security: SecurityConfig,
    inference_endpoints: dict[str, Any] | None = None,
    local_runtime: Any = None,
    reader_config: Any = None,
) -> ChowderFlightServer:
    """Build the chowder Flight server: secure-by-bind check, then a server serving the document
    parse exchange, the media exchange and the AI faces.

    ``inference_endpoints`` are the UPSTREAM URL(s) THIS server calls when a client invokes an AI
    face — not URLs handed to the client to dial (that discovery action is retired). Note the
    ``inference_api_key`` default below: absent ``CHOWDER_INFERENCE_API_KEY``, this server forwards
    its OWN bearer token upstream, so one secret authenticates both hops."""
    from chowder.onnx.planning import OnnxRuntimeState
    from chowder.reader_config import normalize_reader_config
    from chowder.whisper.planning import WhisperRuntimeState

    transcription_config = local_runtime.transcription if local_runtime is not None else None
    server_reader = normalize_reader_config(reader_config)
    onnx_runtime = OnnxRuntimeState(
        local_runtime.onnx_runtime if local_runtime is not None else None,
    )
    whisper_runtime = WhisperRuntimeState(
        transcription_config,
        reader_config=server_reader,
    )
    return ChowderFlightServer(
        location,
        security=security,
        inference_endpoints=inference_endpoints,
        onnx_runtime=onnx_runtime,
        whisper_runtime=whisper_runtime,
        reader_config=server_reader,
        # The reference server grants GPU reservations on itself (it has no GPU cap).
        gpu_reservations=True,
        # The one-secret deployment (serving.py's documented shape): the proxy forwards the
        # server's OWN bearer to a protected inference endpoint; CHOWDER_INFERENCE_API_KEY
        # overrides when the inference tier uses a different secret.
        inference_api_key=os.environ.get("CHOWDER_INFERENCE_API_KEY") or security.token,
    )


def build_server(
    location: str,
    security: SecurityConfig,
    *,
    inference_endpoints: dict[str, Any] | None = None,
    local_runtime: Any = None,
    reader_config: Any = None,
) -> Any:
    """``chowder.serving.PROTOCOL_REGISTRY['flight']`` entry — the contract
    ``run_server`` calls (it has already run the secure-by-bind guard).
    ``inference_endpoints`` (from ``inference_endpoints_from_env``) is the UPSTREAM tier this
    server proxies AI calls to — it is never sent to clients."""
    return build_flight_server(
        location,
        security=security,
        inference_endpoints=inference_endpoints,
        local_runtime=local_runtime,
        reader_config=reader_config,
    )


# Rust RemoteConfig owns the authenticated Flight client for remote parse and AI calls.
