"""Remote compute port for the shared document source reader.

Source acquisition, scheduling and durable caching remain with the caller. The
session's native Flight owner handles bounded upload frames and terminal status.

Under a GPU reservation (src/flight/reservation.rs, "Documents") a query's scans share
its document stage: the granted lanes, leased once, each with its source window, and each scan's
own exchanges on them, so its predicates and limit reach only its own pages. Without one, a server
that advertises ``document_leases`` grants document lanes on data leases: a query stream leases
its first lane (and any further ones, up to ``limits.document_lanes``) and parses there directly;
the control server only grants. A query whose documents all replay from the cache leases nothing.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

from chowder._cache import _results as cache
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder.arrow.schema import PAGE_SCHEMA

FEATURE = "document_source_results"
# Advertised by a server that grants document lanes on data leases (with ``limits.document_lanes``).
LEASES_FEATURE = "document_leases"


def document_contract(transport: Any) -> tuple[int, int]:
    """Check a document server's result contract; return its ``(max_file_bytes, window)``."""
    return _contract(json.loads(transport.capabilities()))


def _contract(caps: Any) -> tuple[int, int]:
    if (
        not isinstance(caps, dict)
        or caps.get("wire_version") != FLIGHT_WIRE_VERSION
        or FEATURE not in caps.get("features", [])
        or "document" not in caps.get("faces", {}).get("sources", [])
        or caps.get("document_result_version") != cache.SCHEMA_VERSION
    ):
        raise RuntimeError(
            "remote document result contract is incompatible; upgrade the client and server "
            "together before retrying. No document was uploaded."
        )
    limit = caps.get("limits", {}).get("max_file_bytes")
    if type(limit) is not int or limit <= 0:
        raise RuntimeError("invalid remote document source-size limit")
    window = caps.get("limits", {}).get("document_source_window")
    if type(window) is not int or window <= 0:
        raise RuntimeError("invalid remote document source-concurrency limit")
    return limit, window


class DocumentLane(Protocol):
    """One more server for a query stream: its connection, released when the stream ends."""

    transport: Any

    def release(self) -> None: ...


class DocumentLanes(Protocol):
    """Where a query stream finds more servers. ``limit`` is the most lanes one stream may use,
    its first included; ``acquire`` returns a ready lane, or ``None`` when none is available now
    (the stream asks again later while its backlog lasts). A raised error ends the stream's
    growth; the stream continues on the lanes it has."""

    limit: int

    def acquire(self) -> DocumentLane | None: ...


class LeasedDocumentLanes:
    """Document lanes leased from the control server, which grants them and parses nothing.
    A lane's index is the server's placement hint, and it sets how long the lease waits for its
    grant: lane 0 carries a stream, a required lease that waits through a starting server's
    heartbeats; ``acquire`` leases further lanes (1, 2, ...), optional parallelism that fails fast
    and leaves the stream on the lanes it has."""

    def __init__(self, transport: Any, limit: int) -> None:
        self._transport = transport
        self.limit = limit
        self._further = 0

    def first(self) -> DocumentLane:
        """The lane a stream is opened on: always lane 0, however many attempts came before."""
        return self._transport.document_lane(0)  # type: ignore[no-any-return]

    def acquire(self) -> DocumentLane:
        self._further += 1
        return self._transport.document_lane(self._further)  # type: ignore[no-any-return]


class RemoteDocumentCompute:
    def __init__(self, transport: Any, lanes: DocumentLanes | None = None) -> None:
        if transport is None:
            raise RuntimeError("remote documents require session-owned native transport")
        caps = json.loads(transport.capabilities())
        self.max_file_bytes, self.source_concurrency = _contract(caps)
        self.transport = transport
        # With document leases, every lane is leased, the first included.
        self._leased = lanes is None and LEASES_FEATURE in caps.get("features", [])
        if self._leased:
            limit = caps.get("limits", {}).get("document_lanes")
            if type(limit) is not int or limit < 1:
                raise RuntimeError("invalid remote document lane limit")
            lanes = LeasedDocumentLanes(transport, limit)
        self.lanes = lanes
        if lanes is not None and (type(lanes.limit) is not int or lanes.limit < 1):
            raise ValueError("document lanes need a positive limit")
        # The most documents one stream may keep in flight: every lane's window.
        self.stream_window = self.source_concurrency * (lanes.limit if lanes is not None else 1)
        self._first_lane: DocumentLane | None = None
        # The stream runs on its query's document stage (a GPU reservation's lanes).
        self.staged = False

    def live_window(self) -> int:
        """The most documents the query's scans may keep in flight right now: the document
        stage's window (every granted lane's) under a GPU reservation, else ``stream_window``."""
        window = getattr(self.transport, "document_window", None)
        staged = window() if window is not None else None
        return int(staged) if staged else self.stream_window

    def open_stream(
        self,
        *,
        window: int,
        limit: int | None,
        filters: list[tuple[str, str, Any]] | None,
    ) -> Any:
        """Open one exchange for a stream of documents; the caller sends each with
        ``send_source`` as it is found and ends the stream with ``finish_sources``."""
        command = json.dumps(
            {
                "v": FLIGHT_WIRE_VERSION,
                "fn": "parse",
                "kind": "document",
                "columns": None,
                "limit": limit,
                "filters": filters,
                "source_concurrency": window,
                "document_result_version": cache.SCHEMA_VERSION,
            }
        )
        # Under a GPU reservation the scan runs on its query's document stage: lanes come from
        # the grant, so the stream adds none.
        scan = getattr(self.transport, "document_scan", None)
        staged = scan(command, PAGE_SCHEMA) if scan is not None else None
        if staged is not None:
            self.staged = True
            return staged
        if not self._leased:
            return self.transport.parse(command, PAGE_SCHEMA)
        # The stream's first lane is leased too; without it there is nowhere to parse.
        assert isinstance(self.lanes, LeasedDocumentLanes)
        lane = self.lanes.first()
        if lane is None:
            raise RuntimeError("no remote document lane is available")
        try:
            if document_contract(lane.transport) != (self.max_file_bytes, self.source_concurrency):
                raise RuntimeError("a document lane's server has a different contract")
            exchange = lane.transport.parse(command, PAGE_SCHEMA)
        except BaseException:
            lane.release()
            raise
        self._first_lane = lane
        return exchange

    def release(self) -> None:
        """The stream ended: release its leased first lane, if it has one."""
        lane, self._first_lane = self._first_lane, None
        if lane is not None:
            lane.release()
