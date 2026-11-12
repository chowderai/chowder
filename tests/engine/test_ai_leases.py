"""AI routes on data leases: the control server grants each AI stream its route and runs none.

A server that advertises ``ai_leases`` grants each AI expression's stream a lease on its route;
the client streams rows to the leased processing server, with results identical to streaming on
the session connection. The control and data endpoints here dispatch into one in-process server,
so each AI exchange is told apart by its call context: leased exchanges carry their lease.
"""

import json
import threading
import time

import chowder
import pyarrow as pa
import pytest
from chowder.engine._data_lease import DataLeases, LeaseCallContext
from chowder.engine._flight import ChowderFlightServer

from tests.engine._mock_inference import _NATIVE_DIM, MockInference

QUERIES = {
    "infer:bool": "SELECT infer(text, 'firm?', BOOL)['output'] AS out FROM data ORDER BY text",
    "infer": "SELECT infer(text, 'q', VARCHAR)['output'] AS out FROM data ORDER BY text",
    "embed": "SELECT embed(text)['output'] AS out FROM data ORDER BY text",
}
TEXTS = [f"a firm row {i}" if i % 2 else f"row {i}" for i in range(12)]


def _wait(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.05)


class _Observed:
    """Record each AI exchange's endpoint: the lease it runs on, or ``None`` for control."""

    def __init__(self, server, monkeypatch):
        self.exchanges: list[object] = []
        dispatch = server._dispatch_exchange

        def observe(req, context, *args, **kwargs):
            if req.get("fn") in {"infer", "embed"}:
                self.exchanges.append(
                    context._lease if isinstance(context, LeaseCallContext) else None
                )
            return dispatch(req, context, *args, **kwargs)

        monkeypatch.setattr(server, "_dispatch_exchange", observe)

    @property
    def control(self):
        return sum(1 for lease in self.exchanges if lease is None)

    @property
    def leased(self):
        return [lease for lease in self.exchanges if lease is not None]


@pytest.fixture
def mock():
    mock = MockInference(keyword="firm")
    mock.start()
    yield mock
    mock.stop()


def _endpoints(mock):
    return {
        "infer:bool": {"url": mock.url, "model": "mock-bool"},
        "infer": {"url": mock.url, "model": "mock-infer"},
        # A pinned model hash makes embeddings cacheable (the output identity).
        "embed": {
            "url": mock.url,
            "model": "mock-embed",
            "model_hash": "e" * 64,
            "dim": _NATIVE_DIM,
        },
    }


def _servers(mock, **leased):
    leases = DataLeases("grpc+tls://127.0.0.1:0")
    granting = ChowderFlightServer(
        "grpc://127.0.0.1:0",
        inference_endpoints=_endpoints(mock),
        data_leases=leases,
        ai_leases=True,
        **leased,
    )
    session = ChowderFlightServer("grpc://127.0.0.1:0", inference_endpoints=_endpoints(mock))
    return leases, granting, session


def _query(server, sql, cache):
    data = pa.table({"text": TEXTS})  # noqa: F841 — autocaptured by the engine
    with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(cache)) as engine:
        return engine.sql(sql).to_arrow_table().column("out").to_pylist()


@pytest.mark.parametrize("route", sorted(QUERIES))
def test_ai_routes_stream_on_leased_servers_with_session_results(
    route, mock, tmp_path, monkeypatch
):
    leases, granting, session = _servers(mock)
    try:
        on_leases = _Observed(granting, monkeypatch)
        on_session = _Observed(session, monkeypatch)
        rows = _query(granting, QUERIES[route], tmp_path / "leased")
        reference = _query(session, QUERIES[route], tmp_path / "session")
        assert len(rows) == len(TEXTS) > 0
        assert rows == reference
        if route == "infer:bool":
            assert sum(1 for row in rows if row) == len(TEXTS) // 2 > 0
        # Every AI exchange ran on a lease for its route; the control server only granted.
        # One AI expression is one stream, so one lease.
        assert on_leases.control == 0
        assert len(on_leases.leased) == 1
        assert {(lease.face, lease.route) for lease in on_leases.leased} == {("ai", route)}
        assert leases.statistics()["granted"] == 1
        # A server without AI leases keeps AI on the session connection.
        assert on_session.control >= 1 and not on_session.leased
        # The stream released its lease when it ended.
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        granting.shutdown()
        session.shutdown()


def test_a_cached_query_leases_nothing(mock, tmp_path):
    leases, granting, session = _servers(mock)
    session.shutdown()
    try:
        cache = tmp_path / "cache"
        first = _query(granting, QUERIES["embed"], cache)
        _wait(lambda: leases.statistics()["active"] == 0)
        granted = leases.statistics()["granted"]
        assert granted == 1
        assert _query(granting, QUERIES["embed"], cache) == first
        assert leases.statistics()["granted"] == granted, "a full cache replay leased its route"
    finally:
        granting.shutdown()


def test_model_facts_that_differ_from_planning_fail_the_query(mock, tmp_path, monkeypatch):
    leases, granting, session = _servers(mock)
    session.shutdown()
    facts = granting._ai_lease_facts

    def redeployed(route):
        return {**facts(route), "model_hash": "f" * 64}

    monkeypatch.setattr(granting, "_ai_lease_facts", redeployed)
    try:
        with pytest.raises(Exception, match="AI deployment changed since planning"):
            _query(granting, QUERIES["infer:bool"], tmp_path)
        assert granting.exchange_counts.get("infer", 0) == 0
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        granting.shutdown()


def test_a_revoked_lease_fails_the_stream_with_its_reason(mock, tmp_path, monkeypatch):
    mock.delay = 0.2
    leases, granting, session = _servers(mock)
    session.shutdown()
    reason = "CHOWDER_CREDITS_EXHAUSTED: no credits left for this account"
    dispatch = granting._dispatch_exchange

    def revoke_on_first_row(req, context, *args, **kwargs):
        if isinstance(context, LeaseCallContext):
            lease = context._lease
            token = next(t for t, live in leases._leases.items() if live is lease)
            leases._leases[token].reason = reason
            threading.Timer(0.3, lambda: leases._revoke(lease)).start()
        return dispatch(req, context, *args, **kwargs)

    monkeypatch.setattr(granting, "_dispatch_exchange", revoke_on_first_row)
    try:
        with pytest.raises(chowder.SQLError) as raised:
            _query(granting, QUERIES["infer:bool"], tmp_path)
        assert raised.value.code == "CHOWDER_CREDITS_EXHAUSTED"
        assert str(raised.value) == "no credits left for this account"
    finally:
        granting.shutdown()


def test_a_lease_admits_only_its_own_route(mock):
    import pyarrow.flight as flight
    from chowder._flight_contract import FLIGHT_WIRE_VERSION
    from chowder.engine._data_lease import _key, _Lease, _LeaseHandler, lease_face

    leases, granting, session = _servers(mock)
    session.shutdown()
    try:
        # The grant states the route's model facts, as planning read them.
        facts = granting._ai_lease_facts("embed")
        assert facts == granting._server_capabilities()["models"]["embed"]
        assert facts["model"] == "mock-embed" and facts["dim"] == _NATIVE_DIM
        lease = _Lease(None, "ai", "embed")
        leases._leases[_key("token")] = lease
        handler = _LeaseHandler(granting, leases)
        headers = {"authorization": ["Bearer token"]}

        def prepare(**request):
            command = json.dumps({"v": FLIGHT_WIRE_VERSION, **request}).encode()
            return handler.prepare_exchange(command, headers)

        assert prepare(fn="embed")[0] == "batches"
        with pytest.raises(flight.FlightServerError, match="'embed' AI route only"):
            prepare(fn="infer", route="infer")
        with pytest.raises(flight.FlightServerError, match="admits ai exchanges, not parse"):
            prepare(fn="parse", kind="document")
        # A request names a known route.
        for bad in ({"route": "transcribe"}, {"route": None}):
            with pytest.raises(flight.FlightServerError):
                lease_face({"face": "ai", **bad})
        assert lease_face({"face": "ai", "route": "infer:bool"}) == "ai"
    finally:
        granting.shutdown()


def test_a_server_without_ai_leases_refuses_them(mock):
    import pyarrow.flight as flight
    from chowder.engine._data_lease import SessionLeases

    leases = DataLeases("grpc+tls://127.0.0.1:0")
    server = ChowderFlightServer(
        "grpc://127.0.0.1:0", inference_endpoints=_endpoints(mock), data_leases=leases
    )
    try:
        assert "ai_leases" not in server._server_capabilities()["features"]
        with pytest.raises(flight.FlightServerError, match="grants no AI data leases"):
            server._ai_lease_facts("embed")
    finally:
        server.shutdown()
    with pytest.raises(ValueError, match="grant AI routes"):
        ChowderFlightServer("grpc://127.0.0.1:0", data_leases=SessionLeases(), ai_leases=True)


def test_a_released_lease_delivers_its_cancelled_exchanges_final_reports():
    """Releasing a lease cancels its exchanges and waits up to its drain bound for retirement; for
    cooperative exchanges, an exchange that
    reports its usage on the way out still reaches the holder before the lease stream ends."""
    from chowder.engine._data_lease import _Lease

    leases = DataLeases("grpc+tls://127.0.0.1:0")
    lease = _Lease(None, "ai", "embed")
    written: list[bytes] = []

    class Exchange:
        def __init__(self):
            self.revoked = threading.Event()

        def revoke(self, reason):
            self.revoked.set()

    exchange = Exchange()
    context = leases._bind(exchange, lease, tracked=True)

    def run():
        # The exchange learns it was cancelled, then reports its last usage and ends.
        assert exchange.revoked.wait(5)
        time.sleep(0.2)
        assert context.report({"usage": [{"unit": "embed_token", "quantity": 7}]})
        leases._unbind(exchange)

    worker = threading.Thread(target=run)
    worker.start()
    writer = type("Writer", (), {"write_metadata": lambda self, data: written.append(data)})()
    started = time.monotonic()
    leases._drain(writer, lease, lambda: False)
    worker.join(5)
    assert time.monotonic() - started < 2.0, "the drain waited past its exchange's end"
    reports = [json.loads(data) for data in written]
    assert reports == [
        {"type": "report", "report": {"usage": [{"unit": "embed_token", "quantity": 7}]}}
    ]
    # A lease whose exchanges never end is released after the drain bound, not held forever.
    stuck = _Lease(None, "ai", "embed")
    leases._bind(Exchange(), stuck, tracked=True)
    started = time.monotonic()
    leases._drain(writer, stuck, lambda: False)
    assert 1.5 < time.monotonic() - started < 4.0


def test_an_ai_grant_wait_is_bounded_by_the_lease_budget_not_the_row_deadline(
    mock, tmp_path, monkeypatch
):
    """A row's AI deadline starts once its stream holds the processing server: waiting for the
    grant is bounded by the lease budget alone. A row deadline shorter than the grant wait must
    not fail the query."""
    from tests.engine.test_data_lease import _heartbeat_then_grant

    monkeypatch.setenv("CHOWDER_FLIGHT_LEASE_TIMEOUT_S", "5")
    monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "1")
    leases, granting, session = _servers(mock)
    session.shutdown()
    _heartbeat_then_grant(leases, monkeypatch, "ai", 1.5)
    try:
        started = time.monotonic()
        rows = _query(granting, QUERIES["infer:bool"], tmp_path)
        assert len(rows) == len(TEXTS) > 0
        assert time.monotonic() - started >= 1.5
        assert leases.statistics()["granted"] == 1
    finally:
        granting.shutdown()


def test_an_ai_lease_never_granted_fails_at_the_lease_budget(mock, tmp_path, monkeypatch):
    """Heartbeats alone never grant: the stream gives up at the lease budget, with the lease's
    timeout, not a row deadline."""
    from tests.engine.test_data_lease import _heartbeat_then_grant

    monkeypatch.setenv("CHOWDER_FLIGHT_LEASE_TIMEOUT_S", "2")
    monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "1")
    leases, granting, session = _servers(mock)
    session.shutdown()
    _heartbeat_then_grant(leases, monkeypatch, "ai", None)
    try:
        started = time.monotonic()
        with pytest.raises(Exception) as raised:
            _query(granting, QUERIES["infer:bool"], tmp_path)
        assert "row deadline" not in str(raised.value)
        assert "timed out" in str(raised.value)
        assert 2 <= time.monotonic() - started < 15
        assert leases.statistics()["granted"] == 0
    finally:
        granting.shutdown()
