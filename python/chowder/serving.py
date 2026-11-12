"""Flight serving entry point for source producers and server-side AI proxies.

Upstream inference URLs and credentials remain private to the server. Clients use
``Engine(location=...)``; the local engine needs no server. ``PROTOCOL_REGISTRY`` holds
the lazy Flight factory so this module stays stdlib-only at import time.

``SecurityConfig`` supplies bind, token and TLS policy. The server factory implements
transport authentication. See ``python/chowder/serving.py``.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import logging
import os
import time
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

from chowder._config import env_flag as _env_flag
from chowder._loopback import is_loopback
from chowder._spawn import DEATH_FD_ENV, watch_parent_death

_log = logging.getLogger(__name__)

DEFAULT_LOCATION = "grpc://127.0.0.1:8816"


# Import protocol implementations lazily so `import chowder` remains lightweight.
PROTOCOL_REGISTRY: dict[str, str] = {
    "flight": "chowder.engine._flight",
}

DEFAULT_PROTOCOL = "flight"

EMBED_PROMPT_CONTRACT_RAW = "raw"
EMBED_PROMPT_CONTRACT_QWEN3_VL_V1 = "qwen3-vl-chat-v1"
_EMBED_PROMPT_CONTRACTS = {
    EMBED_PROMPT_CONTRACT_RAW,
    EMBED_PROMPT_CONTRACT_QWEN3_VL_V1,
}

# Share one route table between endpoint assembly and diagnostics to prevent configuration drift.
_INFERENCE_ENDPOINT_PREFIXES = {
    "infer:bool": "CHOWDER_INFER_BOOLEAN",
    "embed": "CHOWDER_EMBED",
    "infer": "CHOWDER_INFER",
    # The media face's hosted arm: an OpenAI-compatible `/v1/audio/transcriptions` endpoint the
    # server's media transcription proxies to instead of running whisper.cpp in-process.
    "transcribe": "CHOWDER_TRANSCRIBE",
}
INFERENCE_ENDPOINT_ROUTES = frozenset(_INFERENCE_ENDPOINT_PREFIXES)
_SHA256_HEX_LENGTH = 64


def _normalize_model_hash(value: str, env_name: str) -> str:
    if len(value) != _SHA256_HEX_LENGTH or any(
        char not in "0123456789abcdefABCDEF" for char in value
    ):
        raise ValueError(f"{env_name} must be a 64-character hexadecimal SHA-256, got {value!r}")
    return value.lower()


class FlightServer(Protocol):
    """The runnable Flight server type, referenced WITHOUT importing it.

    ``build_server`` returns one. The concrete object is
    ``chowder.engine._flight.ChowderFlightServer`` (a native Rust Flight endpoint),
    whose import drags pyarrow — so this stdlib-only module names it structurally
    (a one-method Protocol) to stay import-light. chowder relies only on the no-arg
    blocking ``.serve()`` the transport owner exposes."""

    def serve(self) -> None:
        """Bind and serve until interrupted (blocking)."""
        ...


def is_loopback_location(location: str) -> bool:
    """True if ``location``'s host is loopback (only local processes can reach a
    server bound there). A missing / ``0.0.0.0`` / external host is not."""
    return is_loopback(urlparse(location).hostname or "")


@dataclass(frozen=True)
class SecurityConfig:
    """Transport-only serving security: secure-by-bind + account key + TLS.

    Holds the FACTS (read from env via :meth:`from_env`); the server's
    ``build_server`` translates them into its framework's auth object. Load-bearing
    for the local-vs-hosted split (a non-loopback/hosted bind serves an arbitrary
    server-side file glob, so it must require a token). The env
    var names are the stable public contract (see
    ``python/chowder/serving.py``): ``CHOWDER_FLIGHT_TOKEN``,
    ``CHOWDER_FLIGHT_TLS_CERT`` / ``_KEY``, ``CHOWDER_ALLOW_INSECURE_BIND``.

    :attr:`token` is the server's account key: every control request must carry it as exactly one
    ``chowder-account-key`` value. It must not contain ``.``, which separates a client's account
    key from the front-door credential a proxy in front of the server may require."""

    token: str | None = field(default=None, repr=False)
    tls_cert_path: str | None = None
    tls_key_path: str | None = None
    allow_insecure_bind: bool = False
    #: Programmatic alternative to :attr:`token` for embedding servers: called with
    #: each request's headers, it returns the caller's principal (an opaque object
    #: the server's exchange handlers see as ``context.principal``) or raises to
    #: refuse the request. Never read from the environment.
    authorizer: Callable[[Mapping[str, list[str]]], Any] | None = field(
        default=None, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.token and self.authorizer is not None:
            raise ValueError("configure either an account key token or an authorizer, not both")
        if self.token and "." in self.token:
            # Never echo the value: it is a secret.
            raise ValueError(
                "the server token (CHOWDER_FLIGHT_TOKEN) is an account key and must not contain "
                "'.': clients send '<account key>.<front-door credential>' split at the first '.'"
            )

    def authenticates(self) -> bool:
        """Whether requests must present credentials."""
        return bool(self.token) or self.authorizer is not None

    @classmethod
    def from_env(cls) -> SecurityConfig:
        return cls(
            token=os.environ.get("CHOWDER_FLIGHT_TOKEN"),
            tls_cert_path=os.environ.get("CHOWDER_FLIGHT_TLS_CERT"),
            tls_key_path=os.environ.get("CHOWDER_FLIGHT_TLS_KEY"),
            allow_insecure_bind=_env_flag("CHOWDER_ALLOW_INSECURE_BIND"),
        )

    def has_tls(self) -> bool:
        return bool(self.tls_cert_path or self.tls_key_path)

    def tls_certificates(self) -> list[tuple[bytes, bytes]] | None:
        """``[(cert_chain, private_key)]`` from the configured PEM paths, or
        ``None`` when neither is set. Both must be set together."""
        if not self.tls_cert_path and not self.tls_key_path:
            return None
        if not (self.tls_cert_path and self.tls_key_path):
            raise ValueError(
                "set BOTH CHOWDER_FLIGHT_TLS_CERT and CHOWDER_FLIGHT_TLS_KEY "
                "(PEM file paths) for TLS"
            )
        return [(Path(self.tls_cert_path).read_bytes(), Path(self.tls_key_path).read_bytes())]

    def require_safe_bind(self, location: str) -> None:
        """Refuse a non-loopback bind unless it's authenticated. A chowder server
        serves an arbitrary server-side file glob, so a publicly-bound
        *anonymous* server is an unauthenticated arbitrary-file-read endpoint. A
        non-loopback bind therefore requires authentication via an account key (:attr:`token`) or
        programmatic
        authorizer — or,
        for an already-trusted network, the explicit :attr:`allow_insecure_bind`
        opt-in. Loopback (the default) is always allowed (only local processes
        can reach it)."""
        if is_loopback_location(location) or self.allow_insecure_bind:
            return
        if not self.authenticates():
            raise ValueError(
                f"refusing to bind a chowder server to a non-loopback address "
                f"({location!r}) without authentication: it serves an arbitrary "
                f"server-side file glob, so an anonymous network bind is an "
                f"unauthenticated file-read risk. Set CHOWDER_FLIGHT_TOKEN to require "
                f"an account key (use a grpc+tls:// location so the key isn't sent "
                f"in cleartext), bind 127.0.0.1 (the default), or set "
                f"CHOWDER_ALLOW_INSECURE_BIND=1 for an already-trusted network."
            )
        if not location.startswith("grpc+tls://"):
            # Match the client policy that refuses credentials over remote plaintext.
            raise ValueError(
                f"refusing to bind a chowder server with an account key on a non-TLS "
                f"non-loopback location ({location!r}): the token would cross the wire in "
                f"cleartext, and chowder clients refuse to send one over plaintext anyway. "
                f"Use a grpc+tls:// location with CHOWDER_FLIGHT_TLS_CERT/_KEY, or set "
                f"CHOWDER_ALLOW_INSECURE_BIND=1 (both sides) for an already-trusted network."
            )


def inference_endpoints_from_env() -> dict[str, dict[str, Any]]:
    """The network-reachable inference endpoint(s) a hosted ``chowder.serve()`` runs its own AI
    faces against, read from env. A remote ``chowder.Engine`` reaches AI over Flight ``DoExchange``
    (it ships the batch; the server's ``infer``/``embed`` faces infer and stream the
    envelope back — see ``hybrid-flight-execution.md``); those faces route to the URLs here. This
    is the server's inference TIER, not a client-side discovery — the old "advertise the URL,
    client dials it directly" action is retired (the client never learns the llama-server URL).

    Because the server PROXIES rather than advertises, client prompts and documents transit it: a
    chowder server is inside the trust boundary for query content, not just for file bytes.

    The inference tier is separate from the SQL/parse tier. The operator runs a network-reachable
    inference server (a llama.cpp or supported vLLM/hosted dialect) and configures the route's
    credentials. By default the proxy forwards ``CHOWDER_FLIGHT_TOKEN``;
    ``CHOWDER_INFERENCE_API_KEY`` supplies a separate upstream key when configured. Set
    ``CHOWDER_INFER_BOOLEAN_INFERENCE_URL`` / ``CHOWDER_INFER_INFERENCE_URL`` /
    ``CHOWDER_EMBED_INFERENCE_URL`` (+ optional ``_MODEL_NAME`` provenance and ``_CONCURRENCY`` for
    the inference tier's bounded batch concurrency). ``_MODEL_HASH`` must be the exact model
    content's 64-character hexadecimal SHA-256 and is normalized to lowercase; when omitted,
    inference still works but persistent result caching is disabled rather than risk a wrong-model
    hit. Transcription joins the same tier through ``CHOWDER_TRANSCRIBE_INFERENCE_URL``, an
    OpenAI-compatible ``/v1/audio/transcriptions`` endpoint (vLLM's Whisper serving, or any server
    returning ``verbose_json`` segment timestamps); with it set, the server's ``transcribe`` face
    proxies each clip there instead of running whisper.cpp in-process. That route REQUIRES
    ``_MODEL_NAME`` (the served model id sent as the request's ``model``) and ``_MODEL_HASH``: the
    transcription protocol hands clients exact provenance, and a transcript is cached under it.
    Embed additionally accepts
    ``CHOWDER_EMBED_INFERENCE_PROMPT_CONTRACT`` (``qwen3-vl-chat-v1`` by default, or ``raw`` for a
    non-chat-template endpoint); this is advertised and enforced because it defines the vector
    space. ``raw`` declares an intentionally incompatible endpoint rather than opting the managed
    client out of its unified Qwen space.
    The proxy faces forward the server's own bearer — or
    ``CHOWDER_INFERENCE_API_KEY`` — to a protected endpoint, the one-secret shape. With NOTHING set,
    no AI route is advertised and an AI call
    against the hosted server errors with a clear message. Zero-config serving covers parse;
    serving AI requires configuring the inference tier."""
    endpoints: dict[str, dict[str, Any]] = {}
    for fn, prefix in _INFERENCE_ENDPOINT_PREFIXES.items():
        url = os.environ.get(f"{prefix}_INFERENCE_URL")
        if not url:
            continue
        ep: dict[str, Any] = {"url": url.rstrip("/")}
        if model := os.environ.get(f"{prefix}_INFERENCE_MODEL_NAME"):
            ep["model"] = model
        model_hash_env = f"{prefix}_INFERENCE_MODEL_HASH"
        if model_hash := os.environ.get(model_hash_env):
            ep["model_hash"] = _normalize_model_hash(model_hash, model_hash_env)
        if raw_concurrency := os.environ.get(f"{prefix}_INFERENCE_CONCURRENCY"):
            try:
                concurrency = int(raw_concurrency)
            except ValueError as e:
                raise ValueError(
                    f"{prefix}_INFERENCE_CONCURRENCY must be a positive integer, "
                    f"got {raw_concurrency!r}"
                ) from e
            if concurrency <= 0:
                raise ValueError(
                    f"{prefix}_INFERENCE_CONCURRENCY must be a positive integer, "
                    f"got {raw_concurrency!r}"
                )
            ep["concurrency"] = concurrency
        # Remote clients need the hosted embedding width to declare a fixed-size Arrow result.
        if fn == "embed" and (dim := os.environ.get(f"{prefix}_INFERENCE_DIM")):
            try:
                ep["dim"] = int(dim)
            except ValueError as e:
                raise ValueError(
                    f"{prefix}_INFERENCE_DIM must be an integer (the hosted embed model's width), "
                    f"got {dim!r}"
                ) from e
        if fn == "embed":
            prompt_contract = os.environ.get(
                f"{prefix}_INFERENCE_PROMPT_CONTRACT", EMBED_PROMPT_CONTRACT_QWEN3_VL_V1
            )
            if prompt_contract not in _EMBED_PROMPT_CONTRACTS:
                known = ", ".join(sorted(_EMBED_PROMPT_CONTRACTS))
                raise ValueError(
                    f"{prefix}_INFERENCE_PROMPT_CONTRACT must be one of {known}, "
                    f"got {prompt_contract!r}"
                )
            ep["prompt_contract"] = prompt_contract
        if fn == "transcribe":
            # The endpoint also plans speech and transcribes planned spans: media is transcribed
            # as speech spans (src/ai/transcription.rs).
            if _env_flag(f"{prefix}_INFERENCE_SPEECH_REGIONS"):
                ep["speech_regions"] = True
            if raw_media := os.environ.get(f"{prefix}_INFERENCE_MEDIA_CONCURRENCY"):
                try:
                    ep["media_concurrency"] = int(raw_media)
                except ValueError as e:
                    from chowder._flight_contract import MEDIA_CHUNK_CONCURRENCY_MAX

                    raise ValueError(
                        f"{prefix}_INFERENCE_MEDIA_CONCURRENCY must be an integer from 0 to "
                        f"{MEDIA_CHUNK_CONCURRENCY_MAX}, "
                        f"got {raw_media!r}"
                    ) from e
            # Provenance is mandatory for this route (the transcription protocol requires exact
            # model/hash strings); validate here so a misconfigured server fails at build with the
            # variable named, not on a client's first media query.
            from chowder.whisper.proxy import OpenAITranscriptionRoute

            OpenAITranscriptionRoute.from_endpoint(ep)
        endpoints[fn] = ep
    return endpoints


def run_server(
    location: str = DEFAULT_LOCATION,
    *,
    protocol: str = DEFAULT_PROTOCOL,
    local_runtime: Any = None,
    reader_config: Any = None,
) -> None:
    """Build and run the chowder Flight server for ``protocol`` over the shared
    cores until interrupted (blocking).

    ``protocol`` is ``flight`` (the only one); :data:`PROTOCOL_REGISTRY` imports
    the protocol module lazily here, so this module stays import-light.
    ``local_runtime`` is this server operator's local parse-runtime request (PDF ONNX sessions and
    Whisper transcription); it is never sourced from or sent to a remote client.
    The secure-by-bind guard runs once, before the server binds;
    the server then translates the :class:`SecurityConfig` into its own auth
    object."""
    try:
        module_path = PROTOCOL_REGISTRY[protocol]
    except KeyError:
        known = ", ".join(sorted(PROTOCOL_REGISTRY))
        raise ValueError(
            f"unknown chowder protocol {protocol!r}; known protocols: {known}"
        ) from None

    security = SecurityConfig.from_env()
    security.require_safe_bind(location)
    if security.token and not security.has_tls() and not is_loopback_location(location):
        # Reachable only via the CHOWDER_ALLOW_INSECURE_BIND opt-in (require_safe_bind refuses the
        # cleartext-token bind otherwise).
        warnings.warn(
            "serving on a non-loopback address with a token but NO TLS — the "
            "account key crosses the wire in cleartext, and chowder clients will REFUSE to send "
            "it unless they also set CHOWDER_ALLOW_INSECURE_BIND=1. Set "
            "CHOWDER_FLIGHT_TLS_CERT/_KEY + a grpc+tls:// location.",
            RuntimeWarning,
            stacklevel=2,
        )

    endpoints = inference_endpoints_from_env()
    for fn, ep in endpoints.items():
        if "model_hash" not in ep:
            _log.warning(
                "%s has no %s_INFERENCE_MODEL_HASH; persistent AI result "
                "caching is disabled for this endpoint. Set it to a stable content hash of the "
                "exact model artifacts to enable caching.",
                fn,
                _INFERENCE_ENDPOINT_PREFIXES[fn],
            )
    if security.token and not is_loopback_location(location):
        for fn, ep in endpoints.items():
            if ep["url"].startswith("http://"):
                warnings.warn(
                    f"proxying to a plain-http inference endpoint for {fn} ({ep['url']}) — "
                    "the server-side api_key goes to that tier in cleartext. Use an https:// "
                    "endpoint URL.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    from chowder.model_runtime import normalize_local_runtime
    from chowder.reader_config import normalize_reader_config

    server_runtime = normalize_local_runtime(local_runtime)
    server_reader = normalize_reader_config(reader_config)
    module = importlib.import_module(module_path)
    server = module.build_server(
        location,
        security,
        inference_endpoints=endpoints,
        local_runtime=server_runtime,
        reader_config=server_reader,
    )
    _log.info(
        "serving protocol=%s on %s (auth=%s, tls=%s, inference_endpoints=%s)",
        protocol,
        location,
        bool(security.token),
        security.has_tls(),
        sorted(endpoints) or "none (AI calls will error — no inference tier configured)",
    )
    _install_parent_death_watch()
    server.serve()


# Framework shutdown can hold the GIL for seconds, so orphan cleanup uses a hard-exit grace.
_PARENT_DEATH_GRACE_S = 1.0


def _install_parent_death_watch() -> None:
    """If explicitly spawned with an inherited death pipe (``CHOWDER_DEATH_FD``),
    watch it: when the parent
    that holds the write end dies — including a hard ``SIGKILL`` / OOM-kill /
    crash, where ``atexit`` never runs — hard-exit so we don't orphan (and so
    any ``llama-server`` we spawned is reaped via *its* own death pipe when our
    fds close).

    No-op when run standalone (an operator's ``python -m chowder.serving`` has no
    death pipe and is meant to outlive any one client)."""
    fd_str = os.environ.get(DEATH_FD_ENV)
    if fd_str is None:
        return
    fd = int(fd_str)

    def on_parent_death() -> None:
        # Logging filters are user code; they must not prevent orphan cleanup.
        with contextlib.suppress(Exception):
            _log.warning("parent process exited — exiting (orphan prevention)")
        time.sleep(_PARENT_DEATH_GRACE_S)
        os._exit(0)

    watch_parent_death(fd, on_parent_death)


def _main(argv: list[str] | None = None) -> None:
    """``python -m chowder.serving`` — the operator entry for a chowder server. An
    operator runs it to host a remote/hosted endpoint that ``chowder.Engine(location=…)``
    connects to; the local ``chowder.Engine()`` is in-process and does not use this."""
    parser = argparse.ArgumentParser(
        prog="python -m chowder.serving",
        description="Run a chowder Flight server over the shared cores.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--protocol", default=DEFAULT_PROTOCOL, help="wire protocol")
    parser.add_argument("--location", default=DEFAULT_LOCATION, help="gRPC bind location")
    parser.add_argument(
        "--local-runtime",
        metavar="JSON",
        help=(
            "server-owned LocalRuntimeConfig as a JSON object; for example "
            '\'{"transcription": {"model": "/models/ggml-base.en.bin"}}\''
        ),
    )
    parser.add_argument(
        "--reader-config",
        metavar="JSON",
        help="server-owned ReaderConfig, e.g. '{\"source_concurrency\": 4}'",
    )
    args = parser.parse_args(argv)

    def config_object(option: str, value: str | None) -> dict[str, Any] | None:
        if value is None:
            return None
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as error:
            parser.error(f"{option} must be valid JSON: {error.msg}")
        if not isinstance(decoded, dict):
            parser.error(f"{option} must decode to a JSON object")
        return decoded

    local_runtime = config_object("--local-runtime", args.local_runtime)
    reader_config = config_object("--reader-config", args.reader_config)

    # Best-effort .env load for local development configuration.
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    # The server is an application entry point, so it owns its console logging configuration.
    logging.basicConfig(level=logging.INFO)
    run_server(
        args.location,
        protocol=args.protocol,
        local_runtime=local_runtime,
        reader_config=reader_config,
    )


if __name__ == "__main__":
    _main()
