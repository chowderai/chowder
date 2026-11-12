"""Document lanes on data leases: the control server grants lanes and parses nothing.

A server that advertises ``document_leases`` grants each lane of a query's document stream on a
data lease; the client parses there directly, with results identical to parsing on the session
connection. The control and data endpoints here dispatch into one in-process server, so each
parse exchange is told apart by its call context: leased exchanges carry their lease.
"""

import re
import time

import chowder
import pyarrow.flight as flight
import pytest
from chowder.engine._data_lease import DataLeases, LeaseCallContext
from chowder.engine._flight import ChowderFlightServer

from tests.engine.test_data_lease import _heartbeat_then_grant
from tests.engine.test_parse_source_window import _stub_documents

LANES = 2
QUERY = (
    "SELECT source, page_number, content FROM read_documents('{glob}') ORDER BY source, page_number"
)


def _wait(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.05)


class _Observed:
    """Record each parse exchange's endpoint: the lease it runs on, or ``None`` for control."""

    def __init__(self, server, monkeypatch, before=None):
        self.parses: list[object] = []
        dispatch = server._dispatch_exchange

        def observe(req, context, *args, **kwargs):
            if req.get("fn") == "parse":
                lease = context._lease if isinstance(context, LeaseCallContext) else None
                self.parses.append(lease)
                if before is not None:
                    before(lease)
            return dispatch(req, context, *args, **kwargs)

        monkeypatch.setattr(server, "_dispatch_exchange", observe)

    @property
    def control(self):
        return sum(1 for lease in self.parses if lease is None)

    @property
    def lanes(self):
        return {id(lease) for lease in self.parses if lease is not None}


def _servers():
    leases = DataLeases("grpc+tls://127.0.0.1:0")
    leased = ChowderFlightServer(
        "grpc://127.0.0.1:0",
        data_leases=leases,
        document_lanes=LANES,
        reader_config={"source_concurrency": 2},
    )
    session = ChowderFlightServer("grpc://127.0.0.1:0", reader_config={"source_concurrency": 2})
    return leases, leased, session


def _query(server, sql, cache):
    with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(cache)) as engine:
        return engine.sql(sql).to_arrow_table().to_pylist()


def _stable(rows):
    """Rows without the stub parser's per-run document tag (its pipeline unit ID), which
    differs between any two parses of the same document, wherever they run."""
    return [{**row, "content": re.sub(r" d\d+ ", " d ", row["content"])} for row in rows]


def test_documents_parse_on_leased_lanes_with_session_results(tmp_path, monkeypatch):
    glob, pages = _stub_documents(monkeypatch, tmp_path, 6)
    leases, leased, session = _servers()
    try:
        on_leases = _Observed(leased, monkeypatch)
        on_session = _Observed(session, monkeypatch)
        rows = _query(leased, QUERY.format(glob=glob), tmp_path / "leased-cache")
        reference = _query(session, QUERY.format(glob=glob), tmp_path / "session-cache")
        assert len(rows) == 6 * pages > 0
        assert _stable(rows) == _stable(reference)
        # Every parse ran on a leased lane, within the advertised limit; the control server
        # only granted. A server without document leases keeps parsing on the session.
        assert on_leases.control == 0 and 1 <= len(on_leases.lanes) <= LANES
        assert leases.statistics()["granted"] >= 1
        assert on_session.control >= 1 and not on_session.lanes
        # The stream released its lanes when it ended.
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        leased.shutdown()
        session.shutdown()


def test_cached_documents_lease_nothing(tmp_path, monkeypatch):
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 2)
    leases, leased, session = _servers()
    session.shutdown()
    try:
        cache = tmp_path / "cache"
        first = _query(leased, QUERY.format(glob=glob), cache)
        _wait(lambda: leases.statistics()["active"] == 0)
        granted = leases.statistics()["granted"]
        assert granted >= 1
        assert _query(leased, QUERY.format(glob=glob), cache) == first
        assert leases.statistics()["granted"] == granted, "a full cache replay leased a lane"
    finally:
        leased.shutdown()


def test_a_limited_query_releases_its_lanes(tmp_path, monkeypatch):
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 4)
    leases, leased, session = _servers()
    session.shutdown()
    try:
        rows = _query(
            leased, f"SELECT source, page_number FROM read_documents('{glob}') LIMIT 1", tmp_path
        )
        assert len(rows) == 1
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        leased.shutdown()


def test_a_revoked_lane_fails_the_query_with_its_reason(tmp_path, monkeypatch):
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 2)
    leases, leased, session = _servers()
    session.shutdown()
    reason = "CHOWDER_CREDITS_EXHAUSTED: no credits left for this account"

    def revoke(lease):
        if lease is not None:
            lease.reason = reason
            leases._revoke(lease)

    try:
        _Observed(leased, monkeypatch, before=revoke)
        with pytest.raises(chowder.SQLExecutionError) as raised:
            _query(leased, QUERY.format(glob=glob), tmp_path / "cache")
        # The server's reason is the error; its code is an attribute, not buried text.
        assert str(raised.value) == "no credits left for this account"
        assert raised.value.code == "CHOWDER_CREDITS_EXHAUSTED"
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        leased.shutdown()


def test_a_refused_first_lane_fails_the_query(tmp_path, monkeypatch):
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 2)
    leases, leased, session = _servers()
    session.shutdown()
    serve = leases.serve

    def refuse_lanes(writer, is_cancelled, principal=None, request=None):
        if (request or {}).get("face") == "parse":
            raise flight.FlightUnavailableError("document lane capacity is full")
        return serve(writer, is_cancelled, principal, request)

    monkeypatch.setattr(leases, "serve", refuse_lanes)
    observed = _Observed(leased, monkeypatch)
    try:
        # With document leases advertised there is no other route: the query fails, at once,
        # with the server's reason — a server-sent Unavailable is a refusal, not "starting".
        started = time.monotonic()
        with pytest.raises(chowder.SQLExecutionError) as raised:
            _query(leased, QUERY.format(glob=glob), tmp_path / "cache")
        assert time.monotonic() - started < 5
        assert str(raised.value) == "document lane capacity is full"
        assert raised.value.status == "UNAVAILABLE"
        assert observed.parses == []
    finally:
        leased.shutdown()


def test_a_refused_further_lane_leaves_the_query_on_its_granted_lane(tmp_path, monkeypatch, caplog):
    glob, pages = _stub_documents(monkeypatch, tmp_path, 6)
    leases, leased, session = _servers()
    session.shutdown()
    serve = leases.serve
    asked: list[int] = []

    def refuse_further_lanes(writer, is_cancelled, principal=None, request=None):
        lane = (request or {}).get("lane")
        if (request or {}).get("face") == "parse" and lane is not None:
            asked.append(lane)
            if lane > 0:
                raise flight.FlightUnavailableError("CHOWDER_LANE_CAP: account lane cap reached")
        return serve(writer, is_cancelled, principal, request)

    monkeypatch.setattr(leases, "serve", refuse_further_lanes)
    # The first lane's parses wait briefly, so its backlog asks for a further lane.
    observed = _Observed(leased, monkeypatch, before=lambda lease: time.sleep(0.2))
    caplog.set_level("DEBUG", logger="chowder.arrow._producer.document")
    try:
        # An optional lane's refusal, Unavailable included, is final and not the query's: the
        # stream continues at once on the lane it has, and the reason is only a debug record.
        started = time.monotonic()
        rows = _query(leased, QUERY.format(glob=glob), tmp_path / "cache")
        assert time.monotonic() - started < 5
        assert len(rows) == 6 * pages > 0
        assert 0 in asked and 1 in asked
        assert observed.control == 0 and len(observed.lanes) == 1
        refused = [r for r in caplog.records if "account lane cap reached" in r.getMessage()]
        assert refused and all(r.levelname == "DEBUG" for r in refused)
        assert not [r for r in caplog.records if r.levelno >= 30]
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        leased.shutdown()


def test_a_further_lane_that_never_starts_is_a_warning(tmp_path, monkeypatch, caplog):
    """Unlike a server's refusal, a further lane whose server never starts within the readiness
    budget is the client's own failure: still not the query's, but worth a warning."""
    monkeypatch.setenv("CHOWDER_FLIGHT_READY_TIMEOUT_S", "1")
    glob, pages = _stub_documents(monkeypatch, tmp_path, 6)
    leases, leased, session = _servers()
    session.shutdown()
    serve = leases.serve
    asked: list[int] = []

    def front_end_stops_after_lane_zero(writer, is_cancelled, principal=None, request=None):
        lane = (request or {}).get("lane")
        if (request or {}).get("face") == "parse" and lane is not None:
            asked.append(lane)
            if lane == 0:
                # Lane 0 is granted; every later request meets a front end answering 503.
                leased._native_server.front_end_refusals(10**6)
        return serve(writer, is_cancelled, principal, request)

    monkeypatch.setattr(leases, "serve", front_end_stops_after_lane_zero)
    # A slow lane 0 keeps the stream going past the further lane's readiness budget.
    observed = _Observed(leased, monkeypatch, before=lambda lease: time.sleep(2.5))
    caplog.set_level("DEBUG", logger="chowder.arrow._producer.document")
    try:
        rows = _query(leased, QUERY.format(glob=glob), tmp_path / "cache")
        assert len(rows) == 6 * pages > 0
        assert observed.control == 0 and len(observed.lanes) == 1
        assert leased._native_server.front_end_refused > 0, "no further lane was asked for"
        unstarted = [r for r in caplog.records if "server unavailable" in r.getMessage()]
        assert unstarted and all(r.levelname == "WARNING" for r in unstarted)
    finally:
        leased._native_server.front_end_refusals(0)
        leased.shutdown()


def test_a_first_lane_waits_through_heartbeats_for_its_grant(tmp_path, monkeypatch):
    """A stream's first lane is a required lease: it waits through heartbeats for its grant
    (a starting processing server), and the query returns the session path's results."""
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 2)
    leases, leased, session = _servers()
    _heartbeat_then_grant(leases, monkeypatch, "parse", 1.5)
    try:
        expected = _query(session, QUERY.format(glob=glob), tmp_path / "session-cache")
        started = time.monotonic()
        actual = _query(leased, QUERY.format(glob=glob), tmp_path / "leased-cache")
        assert time.monotonic() - started >= 1.5
        assert expected and _stable(actual) == _stable(expected)
    finally:
        leased.shutdown()
        session.shutdown()


def test_a_first_lane_without_a_grant_times_out_at_the_lease_budget(tmp_path, monkeypatch):
    """Heartbeats alone never grant a lane: the first lane gives up at the lease budget, and with
    no lane the query fails."""
    monkeypatch.setenv("CHOWDER_FLIGHT_LEASE_TIMEOUT_S", "1")
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 2)
    leases, leased, session = _servers()
    session.shutdown()
    _heartbeat_then_grant(leases, monkeypatch, "parse", None)
    try:
        started = time.monotonic()
        with pytest.raises(Exception, match="timed out"):
            _query(leased, QUERY.format(glob=glob), tmp_path / "cache")
        assert time.monotonic() - started < 15
    finally:
        leased.shutdown()


def test_a_stream_always_opens_on_lane_zero_and_further_lanes_count_from_one():
    """Lane 0 is the required lease a stream is opened on (it waits for a starting server);
    further lanes are optional and fail fast. A failed first attempt must not turn the next
    attempt into an optional lane."""
    from chowder.arrow._producer.document_remote import LeasedDocumentLanes

    requested: list[int] = []

    class Transport:
        def document_lane(self, lane):
            requested.append(lane)
            return lane

    lanes = LeasedDocumentLanes(Transport(), limit=3)
    assert [lanes.first(), lanes.first(), lanes.acquire(), lanes.acquire(), lanes.first()] == [
        0,
        0,
        1,
        2,
        0,
    ]
