"""Control/semantic adaptation for native ingress; no media byte dispatch.

Endpoint construction/security policy remain with the server owner. This module
does not bind another port or proxy to PyArrow's server.
"""

from __future__ import annotations

import json
import math
import signal
import socket
import threading
import weakref
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pyarrow as pa

from chowder._config import env_int

from ._media_exchange import validate_media_request

#: How long shutdown waits for connections to close gracefully before closing them itself.
#: Well-behaved peers close within a round trip; this bounds a peer that is gone without the
#: transport saying so, e.g. behind an intermediary that holds its connection open.
SHUTDOWN_GRACE_S = 10.0


def shutdown_grace(grace_s: float) -> float:
    """``grace_s`` if it is a finite, non-negative number of seconds; validate before any
    shutdown side effect."""
    if not (math.isfinite(grace_s) and grace_s >= 0.0):
        raise ValueError("shutdown grace_s must be a finite, non-negative number of seconds")
    return grace_s


class BatchReader:
    """Existing semantic reader API backed by a native, cancellable batch cursor."""

    def __init__(self, exchange: Any) -> None:
        self.exchange = exchange

    @property
    def schema(self) -> Any:
        return self.exchange.schema

    def read_chunk(self) -> Any:
        data, metadata = self.exchange.read_chunk()
        return SimpleNamespace(data=data, app_metadata=metadata)

    def read_source(self, max_bytes: int) -> Any:
        return self.exchange.read_source(max_bytes)

    def __iter__(self) -> BatchReader:
        return self

    def __next__(self) -> Any:
        return self.read_chunk()

    def read_all(self) -> pa.Table:
        return pa.Table.from_batches(
            [chunk.data for chunk in self if chunk.data is not None], schema=self.schema
        )


class NativeCallContext:
    """Owned RPC cancellation, safe to retain beyond the semantic callback."""

    native_cancellation = True

    def __init__(self, exchange: Any, principal: Any = None) -> None:
        self._exchange = exchange
        #: Who made the request, as the server's authorizer returned it (None when
        #: the server authenticates with a single account key or not at all).
        self.principal = principal

    def is_cancelled(self) -> bool:
        return bool(self._exchange.is_cancelled())


class NativeHandler:
    """One backend-neutral control adapter; authentication is required explicitly."""

    def __init__(self, server: Any, authorize: Callable[[dict[str, list[str]]], Any]) -> None:
        self.server = server
        # Called once per request; whatever it returns (the caller's principal, or
        # None) comes back with that request as prepare_exchange's ``principal``.
        self.authorize = authorize

    def action(self, kind: str, body: bytes) -> Any:
        for result in self.server.do_action(None, SimpleNamespace(type=kind, body=body)):
            yield bytes(result.body)

    def context(self, exchange: Any, headers: Any, principal: Any = None) -> Any:
        """The call context handed to the server; listeners can bind extra cancellation."""
        return NativeCallContext(exchange, principal)

    def media_context(self, exchange: Any, headers: Any) -> Any:
        """A media exchange's context: bound to its data lease where the server leases."""
        bind = getattr(self.server, "_media_call_context", None)
        return bind(exchange, headers) if bind is not None else self.context(exchange, headers)

    def prepare_exchange(self, command: bytes, headers: Any, principal: Any = None) -> Any:
        # Select the wire shape only. Semantic validation/counting and deployment
        # overrides still run exactly once through the server's do_exchange hook.
        request = json.loads(command)
        if not isinstance(request, dict):
            raise ValueError("invalid exchange command: expected an object")
        descriptor = SimpleNamespace(command=command)
        if request.get("fn") == "media":
            _, size, _, _, columns, schema, _ = validate_media_request(request)

            def media(exchange: Any) -> None:
                context = self.media_context(exchange, headers)
                self.server.do_exchange(context, descriptor, None, exchange)

            return (
                "media",
                (size, request["result_credits"], pa.schema([schema.field(c) for c in columns])),
                media,
            )

        def batches(exchange: Any) -> None:
            # The Rust backend boundary already binds its native cancellation
            # token. No thread watches a borrowed PyArrow request context.
            self.server.do_exchange(
                self.context(exchange, headers, principal),
                descriptor,
                BatchReader(exchange),
                exchange,
            )

        return "batches", None, batches


def native_server(location: str, handler: Any, tls_identity: tuple[bytes, bytes] | None) -> Any:
    """Bind one native Flight endpoint; callers own the bind and credential policy."""
    from chowder._native import _NativeFlightServer

    parsed = urlsplit(location)
    if parsed.scheme not in {"grpc", "grpc+tcp", "grpc+tls"} or not parsed.hostname:
        raise ValueError("invalid Flight serving location")
    if parsed.port is None:
        raise ValueError("Flight serving location requires a port")
    if (parsed.scheme == "grpc+tls") != (tls_identity is not None):
        raise ValueError("TLS serving requires both grpc+tls:// and a certificate/key pair")
    addresses = socket.getaddrinfo(
        parsed.hostname, parsed.port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
    )
    host = str(addresses[0][4][0])
    address = f"[{host}]:{parsed.port}" if ":" in host else f"{host}:{parsed.port}"
    # A deployment framing budget, not a source-file or model-upload limit.
    # The native constructor validates the finite upper bound before bind.
    max_message_bytes = env_int("CHOWDER_FLIGHT_MAX_MESSAGE_BYTES", 64 * 1024 * 1024)
    return _NativeFlightServer(
        address,
        handler,
        tls_identity=tls_identity,
        allow_network=True,
        max_message_bytes=max_message_bytes,
    )


class NativeServerOwner:
    """One native endpoint behind the existing server's security and policy hooks."""

    def __init__(
        self,
        location: str,
        *,
        security: Any,
    ) -> None:
        from ._flight import _authorize_account_key

        token = security.token
        security.require_safe_bind(location)
        certificates = security.tls_certificates() or []
        if len(certificates) > 1:
            raise ValueError("native serving requires one TLS certificate chain/key pair")

        authorizer = security.authorizer

        def authorize(headers: dict[str, list[str]]) -> Any:
            if authorizer is not None:
                return authorizer(headers)
            if token:
                _authorize_account_key(token, headers)
            return None

        # Avoid a Rust-held Python callback cycle that would keep the server and
        # its model resources alive after the explicit owner is released.
        handler = NativeHandler(weakref.proxy(self), authorize)
        self._native_server = native_server(
            location, handler, certificates[0] if certificates else None
        )

    @property
    def port(self) -> int:
        return int(self._native_server.port)

    def serve(self) -> None:
        # Embedded callers retain their installed signal policy. The operator
        # entry point needs graceful SIGTERM as well as Python's default SIGINT.
        install_term = (
            threading.current_thread() is threading.main_thread()
            and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        )

        def terminate(signum: int, _frame: Any) -> None:
            raise SystemExit(128 + signum)

        if install_term:
            signal.signal(signal.SIGTERM, terminate)
        try:
            self.wait()
        finally:
            try:
                self.shutdown()
            finally:
                if install_term:
                    signal.signal(signal.SIGTERM, signal.SIG_DFL)

    def wait(self) -> None:
        # Serve until retired or interrupted; this owner's `shutdown` (which subclasses
        # extend) then retires everything under one grace.
        try:
            self._native_server.wait(retire=False)
        finally:
            self.shutdown()

    def begin_shutdown(self, grace_s: float | None = None) -> None:
        """Stop accepting and ask every connection to close, without waiting. With
        ``grace_s``, connections still open that long from now are closed by the server."""
        self._native_server.begin_shutdown(
            grace_s=None if grace_s is None else shutdown_grace(grace_s)
        )

    def shutdown(self, grace_s: float = SHUTDOWN_GRACE_S) -> None:
        """Stop serving and retire RPC/backend work. Connections a peer has not let close
        within ``grace_s`` seconds are closed by the server."""
        self._native_server.shutdown(grace_s=shutdown_grace(grace_s))
