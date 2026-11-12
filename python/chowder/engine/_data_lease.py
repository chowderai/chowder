"""Direct data endpoints leased over the control connection (``data_lease``).

A server behind an HTTP/2 front end (for example a hosting provider's proxy) can
also listen on a directly reachable port. A client holds one ``data_lease``
exchange open on the ordinary control endpoint; the grant names the direct
location, the only CA and server name to trust there, and a bearer accepted
there for this lease alone. Media exchanges then go straight to this process.

The lease exchange is the unit of ownership: while it stays open its token is
valid; when it ends, the token is revoked and every exchange admitted with it is
cancelled. Heartbeats keep proxies from idling the lease out. Keys and tokens
live in memory only. See ``src/flight/mod.rs``.

A lease request names its ``face``: ``"media"`` (the default) admits media exchanges,
``"parse"`` admits one document lane's parse exchanges, and ``"ai"`` admits one AI
route's exchanges (``route``: ``infer``, ``infer:bool`` or ``embed``). The grant echoes
the face (and an AI lease's route, with the model facts the processing server serves it
under), and an exchange of another face or route is refused on that lease's token.

Releasing a lease first cancels its exchanges and waits briefly for them to end, so
the usage they report on the way out reaches the holder before the lease stream ends.

A lease request may name a GPU reservation (``reservation``) and the ``unit`` it binds to (see
``GpuReservations`` and src/flight/reservation.rs): it is granted only for a unit the
reservation holds, and it ends when the reservation does. A lease naming an unknown, ended or
another caller's reservation is refused alike.
"""

from __future__ import annotations

import hashlib
import json
import queue
import secrets
import threading
import time
import weakref
from typing import Any
from urllib.parse import urlsplit

import pyarrow.flight as flight

from chowder.arrow._producer.document_remote import LEASES_FEATURE

from ._native_flight import (
    SHUTDOWN_GRACE_S,
    NativeCallContext,
    NativeHandler,
    native_server,
    shutdown_grace,
)

FEATURE = "data_lease"
# A server that grants document lanes on leases advertises this feature and
# ``limits.document_lanes`` (the most lanes one query stream may lease).
DOCUMENT_LEASES_FEATURE = LEASES_FEATURE
# A server that grants AI routes on leases advertises this feature.
AI_LEASES_FEATURE = "ai_leases"
MEDIA, PARSE, AI = "media", "parse", "ai"
FACES = frozenset({MEDIA, PARSE, AI})
AI_ROUTES = frozenset({"infer", "infer:bool", "embed"})
# How long a released lease waits for its cancelled exchanges to end and report.
RELEASE_DRAIN_S = 2.0
# Session-routed media exchanges name their lease in this header.
SESSION_LEASE_HEADER = "x-chowder-data-lease"
HEARTBEAT_S = 20.0
DEFAULT_REASON = "data lease released"
MAX_REASON_CHARS = 512


class _Lease:
    def __init__(
        self,
        principal: Any = None,
        face: str = MEDIA,
        route: str | None = None,
    ) -> None:
        # The exchanges this lease admits: their face, and for an AI lease its one route.
        self.face = face
        self.route = route
        self.exchanges: weakref.WeakSet[Any] = weakref.WeakSet()
        self.revoked = False
        # Set while a release cancels the lease's exchanges: new ones are refused, but
        # reports are still accepted, so the cancelled exchanges' final usage arrives.
        self.closing = False
        # Exchanges admitted on the data listener and still running.
        self.active = 0
        self.ended = threading.Condition()
        # Who requested the lease; every media exchange on it acts for them.
        self.principal = principal
        # Reports from the lease's exchanges, written on the lease stream.
        # Serialized lease-stream messages: fixed when reported.
        self.reports: queue.SimpleQueue[bytes] = queue.SimpleQueue()
        # Accepting a report and closing the queue are one step under this lock,
        # so every accepted report is written before a released lease ends.
        self.reports_lock = threading.Lock()
        self.reports_closed = False
        # Set when the holder releases the lease; its reports are written before it ends.
        self.releasing = threading.Event()
        # Why the lease ended, as its cancelled exchanges report it to their client.
        self.reason = DEFAULT_REASON


# The one reply to a lease, or an ``extends``, naming no live reservation of the caller's: an
# unknown, an ended and another caller's reservation get the same status and message, so a reply
# never confirms that a reservation id exists. UNAVAILABLE, with no code: running the query again
# reserves afresh.
RESERVATION_ENDED = "the query's GPU reservation has ended; run the query again"
EXTENDS_ENDED = "the GPU reservation this query extends has ended; run the query again"


class _Reservation:
    """One granted GPU reservation: its stages' unit counts, live until its exchange ends, or until
    the reservation it extends (``extends``) ends."""

    def __init__(
        self,
        principal: Any,
        units: dict[tuple[str, Any], int],
        extends: _Reservation | None = None,
    ) -> None:
        self.id = secrets.token_urlsafe(16)
        self.principal = principal
        self.units = units
        self.extends = extends
        self.ended = threading.Event()


def reservation_stage_key(stage: dict[str, Any]) -> tuple[str, Any]:
    """A stage's identity in a reservation: its face, and an AI stage's route."""
    return (str(stage.get("face")), stage.get("route"))


class GpuReservations:
    """The GPU reservations a server granted, by id. A lease naming one binds to one of its units,
    and ends with it. A reservation extending another ends with it too."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live: dict[str, _Reservation] = {}

    def open(
        self,
        principal: Any,
        units: dict[tuple[str, Any], int],
        extends: _Reservation | None = None,
    ) -> _Reservation:
        """Record a granted reservation; one extending a reservation that ended meanwhile is
        refused, since nothing would then end it."""
        reservation = _Reservation(principal, units, extends)
        with self._lock:
            if extends is not None and self._live.get(extends.id) is not extends:
                raise flight.FlightUnavailableError(EXTENDS_ENDED)
            self._live[reservation.id] = reservation
        return reservation

    def end(self, reservation: _Reservation) -> None:
        """End ``reservation`` (its leases watch ``ended``) and every reservation extending it,
        however deep the chain: a worklist, not recursion, and each reservation visited once."""
        with self._lock:
            extending: dict[int, list[_Reservation]] = {}
            for other in self._live.values():
                if other.extends is not None:
                    extending.setdefault(id(other.extends), []).append(other)
            pending, visited = [reservation], set()
            while pending:
                current = pending.pop()
                if id(current) in visited:
                    continue
                visited.add(id(current))
                current.ended.set()
                if self._live.get(current.id) is current:
                    del self._live[current.id]
                pending.extend(extending.get(id(current), ()))

    def _owned(self, reservation_id: str, principal: Any) -> _Reservation | None:
        """The live reservation ``reservation_id`` names if it is ``principal``'s, else ``None``:
        unknown, ended and foreign ids are not told apart."""
        with self._lock:
            reservation = self._live.get(reservation_id)
        if reservation is None or reservation.ended.is_set():
            return None
        if principal is not None and reservation.principal not in (None, principal):
            return None
        return reservation

    def require_live(self, reservation_id: Any, principal: Any = None) -> _Reservation:
        """The live reservation of ``principal`` that ``reservation_id`` names: the one a
        reservation for a stage its query first needs mid-query extends (``extends``)."""
        if type(reservation_id) is not str:
            raise flight.FlightServerError("extends names a GPU reservation by its id")
        reservation = self._owned(reservation_id, principal)
        if reservation is None:
            raise flight.FlightUnavailableError(EXTENDS_ENDED)
        return reservation

    def bind(
        self, request: dict[str, Any] | None, face: str, principal: Any = None
    ) -> _Reservation | None:
        """The live reservation a lease request names, after checking the unit it asks for is
        one the reservation holds for that stage; ``None`` for a lease outside a reservation."""
        request = request or {}
        reserved = request.get("reservation")
        if reserved is None:
            return None
        unit = request.get("unit")
        if type(reserved) is not str or type(unit) is not int or unit < 0:
            raise flight.FlightServerError("a reserved lease names its reservation and unit")
        reservation = self._owned(reserved, principal)
        if reservation is None:
            raise flight.FlightUnavailableError(RESERVATION_ENDED)
        key: tuple[str, Any] = (face, None)
        if face == AI:
            key = (face, request.get("route"))
        if unit >= reservation.units.get(key, 0):
            raise flight.FlightServerError(f"unit {unit} of the {face} stage is not reserved")
        return reservation


class LeaseCallContext(NativeCallContext):
    """A data-plane call that is also cancelled when its lease ends. It acts for
    the caller who requested the lease, whatever credential admitted the call."""

    def __init__(self, exchange: Any, lease: _Lease) -> None:
        super().__init__(exchange, lease.principal)
        self._lease = lease

    def is_cancelled(self) -> bool:
        return self._lease.revoked or super().is_cancelled()

    def report(self, payload: dict[str, Any]) -> bool:
        """Send ``payload`` to whoever holds the lease, on the lease stream, as
        ``{"type": "report", "report": payload}`` (for example a processing
        server's usage, which a relaying control plane accounts for). Clients
        that do not expect reports ignore them. True when accepted: a released
        lease writes every accepted report before it ends. Once the lease is
        ending, reports are refused. The payload is serialized here: a later
        change to it cannot alter the report, and a payload that is not JSON
        raises ``TypeError`` or ``ValueError`` to the caller, never on the lease stream."""
        message = json.dumps({"type": "report", "report": payload}, allow_nan=False).encode()
        lease = self._lease
        with lease.reports_lock:
            if lease.reports_closed or lease.revoked:
                return False
            lease.reports.put(message)
            return True


# What a data endpoint serves: the data plane (media, document parse streams and AI routes),
# plus the read-only capability document so a lease holder can check the exact server it reached.
_DATA_EXCHANGES = frozenset({"media", "parse", "infer", "embed"})


def exchange_face(request: dict[str, Any]) -> str:
    """The lease face an exchange belongs to: AI exchanges belong to ``"ai"`` leases."""
    return AI if request.get("fn") in {"infer", "embed"} else str(request.get("fn"))


def exchange_route(request: dict[str, Any]) -> Any:
    """An AI exchange's route: its ``route`` for ``infer``, ``"embed"`` for embed."""
    return request.get("route") if request.get("fn") == "infer" else "embed"


_DATA_ACTIONS = frozenset({"server_capabilities"})


class _LeaseHandler(NativeHandler):
    """Data listener ingress: lease bearers only; data-plane exchanges and capabilities."""

    def __init__(self, server: Any, leases: DataLeases) -> None:
        super().__init__(server, leases.authorize)
        self.leases = leases

    def action(self, kind: str, body: bytes) -> Any:
        if kind not in _DATA_ACTIONS:
            raise flight.FlightServerError("actions are served on the control endpoint")
        return super().action(kind, body)

    def context(self, exchange: Any, headers: Any, principal: Any = None) -> Any:
        return self.leases.bind(exchange, headers)

    def media_context(self, exchange: Any, headers: Any) -> Any:
        return self.leases.bind(exchange, headers)

    def prepare_exchange(self, command: bytes, headers: Any, principal: Any = None) -> Any:
        request = json.loads(command)
        if not isinstance(request, dict) or request.get("fn") not in _DATA_EXCHANGES:
            raise flight.FlightServerError(
                "the data endpoint serves media, parse and AI exchanges only"
            )
        if request.get("fn") == "parse" and request.get("kind", "document") != "document":
            raise flight.FlightServerError("the data endpoint parses documents only")
        lease = self.leases._lookup(headers)
        if lease is not None and exchange_face(request) != lease.face:
            raise flight.FlightServerError(
                f"this data lease admits {lease.face} exchanges, not {request['fn']}"
            )
        if lease is not None and lease.face == AI and exchange_route(request) != lease.route:
            raise flight.FlightServerError(
                f"this data lease admits the {lease.route!r} AI route only"
            )
        kind, shape, run = super().prepare_exchange(command, headers, principal)
        leases = self.leases

        def tracked(exchange: Any) -> None:
            try:
                run(exchange)
            finally:
                # The exchange ended: a release waiting for its final reports may finish.
                leases._unbind(exchange)

        return kind, shape, tracked


def lease_face(request: dict[str, Any] | None) -> str:
    """The face a ``data_lease`` request asks for: ``"media"`` unless it names another."""
    face = (request or {}).get("face", MEDIA)
    if face not in FACES:
        raise flight.FlightServerError(f"unknown data lease face {face!r}")
    lane = (request or {}).get("lane")
    if lane is not None and (type(lane) is not int or lane < 0):
        raise flight.FlightServerError("a data lease lane hint is a non-negative integer")
    if face == AI:
        lease_route(request)
    return str(face)


def lease_route(request: dict[str, Any] | None) -> str:
    """An AI lease request's route."""
    route = (request or {}).get("route")
    if route not in AI_ROUTES:
        raise flight.FlightServerError(
            f"an AI data lease names its route ({', '.join(sorted(AI_ROUTES))}), not {route!r}"
        )
    return str(route)


class DataLeases:
    """Issue and enforce leases for one directly reachable TLS listener.

    ``location`` is what clients dial (``grpc+tls://host:port``). It differs from
    ``listen`` behind a port forward and defaults to the bound listener address.
    The listener's CA and server key are generated per instance and never
    written to disk.
    """

    def __init__(
        self,
        listen: str,
        *,
        location: str | None = None,
        connections: int = 4,
        max_leases: int = 64,
    ) -> None:
        from chowder._native import data_lease_identity

        if location is not None:
            _require_location(location)
        if not 1 <= connections <= 16 or max_leases < 1:
            raise ValueError("invalid data lease limits")
        self.listen, self.location = listen, location
        self.connections, self.max_leases = connections, max_leases
        self.server_name = f"{secrets.token_hex(8)}.data.chowder.invalid"
        ca, certificate, key = data_lease_identity(self.server_name)
        self.ca_pem = ca
        self._identity = (certificate.encode(), key.encode())
        self._leases: dict[bytes, _Lease] = {}
        # Running data-listener exchanges and the lease each was admitted on.
        self._bound: dict[int, _Lease] = {}
        self._lock = threading.Lock()
        self._endpoint: Any = None
        self._server: Any = None
        self._granted = self._exchanges = 0
        self.reservations = GpuReservations()

    def start(self, server: Any) -> None:
        """Bind the direct listener for ``server``'s exchanges."""
        # Weak references keep the Rust-held handler and the lease table from
        # pinning the server.
        self._server = weakref.ref(server)
        handler = _LeaseHandler(weakref.proxy(server), self)
        self._endpoint = native_server(self.listen, handler, self._identity)
        if self.location is None:
            host = urlsplit(self.listen).hostname or ""
            # urlsplit drops an IPv6 literal's brackets; a URL needs them back.
            authority = f"[{host}]" if ":" in host else host
            self.location = f"grpc+tls://{authority}:{self.port}"
            _require_location(self.location)

    def statistics(self) -> dict[str, int]:
        with self._lock:
            return {
                "active": len(self._leases),
                "granted": self._granted,
                "exchanges": self._exchanges,
            }

    @property
    def port(self) -> int:
        return int(self._endpoint.port)

    def begin_shutdown(self, grace_s: float | None = None) -> None:
        """End every lease and ask the direct listener's connections to close, without
        waiting for them; with ``grace_s``, those still open then are closed."""
        if grace_s is not None:
            shutdown_grace(grace_s)
        with self._lock:
            leases, self._leases = list(self._leases.values()), {}
        for lease in leases:
            self._revoke(lease)
        endpoint = self._endpoint
        if endpoint is not None:
            endpoint.begin_shutdown(grace_s=grace_s)

    def shutdown(self, grace_s: float = SHUTDOWN_GRACE_S) -> None:
        self.begin_shutdown(shutdown_grace(grace_s))
        endpoint, self._endpoint = self._endpoint, None
        if endpoint is not None:
            endpoint.shutdown(grace_s=grace_s)

    def _lookup(self, headers: dict[str, list[str]]) -> _Lease | None:
        values = headers.get("authorization") or headers.get("Authorization") or []
        if not values or not values[0].startswith("Bearer "):
            return None
        return self._live(values[0][len("Bearer ") :])

    def _live(self, token: str) -> _Lease | None:
        with self._lock:
            # Keyed by the token's digest: lookup timing depends on a hash, not the bearer.
            lease = self._leases.get(_key(token))
        return lease if lease is not None and not lease.revoked else None

    def release(self, token: str, reason: str | None = None) -> bool:
        """End the lease ``token`` names gracefully: the lease stream delivers the
        reports its exchanges made, then ends (cancelling the lease stream instead
        loses reports still queued). ``reason`` is what the lease's still-running
        exchanges report to their client when they are cancelled, for example a
        relaying control plane's "credits exhausted". False when no such lease is live."""
        if reason is not None:
            if not 0 < len(reason) <= MAX_REASON_CHARS:
                raise ValueError(f"a release reason is 1 to {MAX_REASON_CHARS} characters")
            try:
                # Exchanges are cancelled natively with it, as UTF-8; a reason that
                # cannot encode (a lone surrogate) would fail mid-cancellation.
                reason.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError("a release reason must be valid UTF-8 text") from None
        lease = self._live(token)
        if lease is None:
            return False
        if reason is not None:
            lease.reason = reason
        lease.releasing.set()
        return True

    def authorize(self, headers: dict[str, list[str]]) -> None:
        if self._lookup(headers) is None:
            raise flight.FlightUnauthenticatedError("missing or invalid data lease")

    def bind(self, exchange: Any, headers: Any) -> LeaseCallContext:
        return self._bind(exchange, self._lookup(headers), tracked=True)

    def bind_session(self, exchange: Any, headers: Any) -> LeaseCallContext:
        """A media exchange on the control connection: this server leases a data endpoint."""
        raise flight.FlightUnauthenticatedError("media is served on the leased data endpoint")

    def _bind(
        self, exchange: Any, lease: _Lease | None, *, tracked: bool = False
    ) -> LeaseCallContext:
        if lease is None:
            raise flight.FlightUnauthenticatedError("missing or invalid data lease")
        with self._lock:
            lease.exchanges.add(exchange)
            self._exchanges += 1
            revoked = lease.revoked or lease.closing
            if tracked:
                self._bound[id(exchange)] = lease
                with lease.ended:
                    lease.active += 1
        if revoked:
            exchange.revoke(lease.reason)
        return LeaseCallContext(exchange, lease)

    def _unbind(self, exchange: Any) -> None:
        with self._lock:
            lease = self._bound.pop(id(exchange), None)
        if lease is not None:
            with lease.ended:
                lease.active -= 1
                lease.ended.notify_all()

    def _grant(self, token: str) -> dict[str, Any]:
        return {
            "location": self.location,
            "server_name": self.server_name,
            "ca_pem": self.ca_pem,
            "token": token,
            "connections": self.connections,
        }

    # The faces this server's leases may admit.
    faces = FACES

    def serve(
        self,
        writer: Any,
        is_cancelled: Any,
        principal: Any = None,
        request: dict[str, Any] | None = None,
    ) -> None:
        """Run one lease exchange on the control endpoint until the client leaves.
        ``principal`` is the caller requesting the lease; its exchanges act for them.
        ``request`` is the ``data_lease`` command: its ``face`` picks what the lease admits."""
        server = self._server() if self._server is not None else None
        if server is None:
            raise flight.FlightServerError("data leases are not being served")
        face = lease_face(request)
        if face not in self.faces:
            raise flight.FlightServerError(f"this server grants no {face} data leases")
        route = lease_route(request) if face == AI else None
        reservation = self.reservations.bind(request, face, principal)
        facts: dict[str, Any] = {}
        if face == MEDIA:
            facts = server._media_lease_facts()
        elif face == AI:
            facts = {"route": route, "ai": server._ai_lease_facts(route)}
        grant = {
            "type": "lease",
            "face": face,
            **facts,
            **self._grant(secrets.token_urlsafe(32)),
        }
        token = grant["token"]
        lease = _Lease(principal, face, route)
        with self._lock:
            if len(self._leases) >= self.max_leases:
                raise flight.FlightUnavailableError("data lease capacity is full")
            self._leases[_key(token)] = lease
            self._granted += 1
        try:
            writer.write_metadata(json.dumps(grant).encode())
            while True:
                # Poll cancellation often; send a heartbeat every HEARTBEAT_S.
                beat = time.monotonic() + HEARTBEAT_S
                while time.monotonic() < beat:
                    # Shutdown revokes leases; it must not wait on their clients. A reserved
                    # lease ends with its reservation.
                    if (
                        lease.revoked
                        or is_cancelled()
                        or (reservation is not None and reservation.ended.is_set())
                    ):
                        return
                    _write_reports(writer, lease)
                    if lease.releasing.wait(0.25):
                        # Released by its holder: cancel the lease's exchanges and let
                        # them report on the way out, then refuse further reports,
                        # deliver every accepted one and end the stream.
                        self._drain(writer, lease, is_cancelled)
                        _close_reports(lease)
                        _write_reports(writer, lease)
                        return
                writer.write_metadata(b'{"type":"heartbeat"}')
        finally:
            _close_reports(lease)
            with self._lock:
                self._leases.pop(_key(token), None)
            self._revoke(lease)

    def _drain(self, writer: Any, lease: _Lease, is_cancelled: Any) -> None:
        """Cancel a released lease's exchanges and wait (at most ``RELEASE_DRAIN_S``) for
        them to end, writing their reports meanwhile: an exchange cancelled mid-work
        reports its last usage as it ends, and that usage must reach the holder."""
        with self._lock:
            lease.closing = True
            exchanges = list(lease.exchanges)
        for exchange in exchanges:
            exchange.revoke(lease.reason)
        deadline = time.monotonic() + RELEASE_DRAIN_S
        while not is_cancelled():
            _write_reports(writer, lease)
            remaining = deadline - time.monotonic()
            with lease.ended:
                if lease.active == 0 or remaining <= 0:
                    return
                lease.ended.wait(min(remaining, 0.05))

    def _revoke(self, lease: _Lease) -> None:
        with self._lock:
            lease.revoked = True
            # A drained lease already cancelled its exchanges (later ones at admission).
            exchanges = [] if lease.closing else list(lease.exchanges)
        for exchange in exchanges:
            exchange.revoke(lease.reason)


def _close_reports(lease: _Lease) -> None:
    with lease.reports_lock:
        lease.reports_closed = True


def _write_reports(writer: Any, lease: _Lease) -> None:
    while True:
        try:
            report = lease.reports.get_nowait()
        except queue.Empty:
            return
        writer.write_metadata(report)


def _key(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def _require_location(location: str) -> None:
    parts = urlsplit(location)
    if parts.scheme != "grpc+tls" or not parts.hostname or parts.port is None or parts.path:
        raise ValueError("data lease location must be grpc+tls://host:port")


class SessionLeases(DataLeases):
    """Leases for a server clients reach directly: media uses the session connection.

    Every media query still holds a lease, which carries the server's media facts;
    the grant's location is ``"session"``, so there is no second listener or token.
    A document lane is another server, so session leases are media only.
    """

    faces = frozenset({MEDIA})

    def __init__(self, *, max_leases: int = 64) -> None:
        if max_leases < 1:
            raise ValueError("invalid data lease limits")
        self.location, self.connections, self.max_leases = "session", 1, max_leases
        self._leases: dict[bytes, _Lease] = {}
        self._bound: dict[int, _Lease] = {}
        self._lock = threading.Lock()
        self._endpoint: Any = None
        self._server: Any = None
        self._granted = self._exchanges = 0
        self.reservations = GpuReservations()

    def start(self, server: Any) -> None:
        self._server = weakref.ref(server)

    def _grant(self, token: str) -> dict[str, Any]:
        return {"location": "session", "token": token, "connections": 1}

    def bind_session(self, exchange: Any, headers: Any) -> LeaseCallContext:
        """Bind a session-routed media exchange to the lease it names, so ending
        the lease cancels it; media without a live lease is refused."""
        values = headers.get(SESSION_LEASE_HEADER) or []
        return self._bind(exchange, self._live(values[0]) if values else None)
