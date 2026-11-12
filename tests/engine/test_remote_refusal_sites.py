"""Every remote call reaches the caller with the same typed refusal.

One table injects a server's refusal at each place a query talks to a remote server: capability
discovery, each lease's opening, each exchange, a lease revoked mid-stream, and the Python
document source that re-raises a native refusal. Each must surface as one ``SQLExecutionError``
whose text is the server's message, with the server's ``code`` and gRPC ``status``.
"""

import threading
from dataclasses import dataclass
from typing import Any

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._native import _NativeFlightConnection
from chowder.engine._data_lease import DataLeases, LeaseCallContext
from chowder.engine._flight import ChowderFlightServer

from tests.arrow.test_media_stream import wav_bytes
from tests.engine._mock_inference import MockInference
from tests.engine.test_parse_source_window import _stub_documents

CODE = "PLAN_INACTIVE"
MESSAGE = "subscribe to continue"
REFUSAL = f"{CODE}: {MESSAGE}"

AUDIO = "SELECT window_number FROM read_audio('{path}', 5)"
DOCUMENTS = "SELECT source, page_number, content FROM read_documents('{path}')"
AI = "SELECT infer(text, 'firm?', BOOL)['output'] AS out FROM data"


def _refused():
    return flight.FlightUnauthorizedError(REFUSAL)


@dataclass
class Site:
    name: str
    query: str
    leases: str | None  # the lease faces the server grants, if any
    status: str = "PERMISSION_DENIED"
    before_connect: bool = False  # refuse from the start, so planning meets the refusal


def _refuse_capabilities(server, leases, monkeypatch):
    def refuse():
        raise _refused()

    monkeypatch.setattr(server, "_server_capabilities", refuse)


def _refuse_lease(face):
    def inject(server, leases, monkeypatch):
        serve = leases.serve

        def refuse(writer, is_cancelled, principal=None, request=None):
            if (request or {}).get("face", "media") == face:
                raise _refused()
            return serve(writer, is_cancelled, principal, request)

        monkeypatch.setattr(leases, "serve", refuse)

    return inject


def _refuse_exchange(fn):
    def inject(server, leases, monkeypatch):
        dispatch = server._dispatch_exchange

        def refuse(req, context, *args, **kwargs):
            if req.get("fn") == fn:
                raise _refused()
            return dispatch(req, context, *args, **kwargs)

        monkeypatch.setattr(server, "_dispatch_exchange", refuse)

    return inject


def _revoke_mid_stream(fn, delay):
    """Grant the lease, start the exchange, then revoke the lease with the server's reason."""

    def inject(server, leases, monkeypatch):
        dispatch = server._dispatch_exchange

        def revoke(req, context, *args, **kwargs):
            if req.get("fn") == fn and isinstance(context, LeaseCallContext):
                lease = context._lease
                lease.reason = REFUSAL
                threading.Timer(delay, lambda: leases._revoke(lease)).start()
            return dispatch(req, context, *args, **kwargs)

        monkeypatch.setattr(server, "_dispatch_exchange", revoke)

    return inject


SITES: list[tuple[Site, Any]] = [
    (
        Site("AI planning capability discovery", AI, None, before_connect=True),
        _refuse_capabilities,
    ),
    (Site("media capability discovery", AUDIO, None), _refuse_capabilities),
    (Site("document capability discovery", DOCUMENTS, None), _refuse_capabilities),
    (Site("media lease", AUDIO, "media"), _refuse_lease("media")),
    (Site("document lane lease", DOCUMENTS, "parse"), _refuse_lease("parse")),
    (Site("AI route lease", AI, "ai"), _refuse_lease("ai")),
    (Site("media exchange", AUDIO, None), _refuse_exchange("media")),
    (Site("document exchange", DOCUMENTS, None), _refuse_exchange("parse")),
    (Site("AI exchange", AI, None), _refuse_exchange("infer")),
    # A revoked lease ends its exchanges with the server's reason under status CANCELLED.
    (
        Site("document lane revoked mid-stream", DOCUMENTS, "parse", "CANCELLED"),
        _revoke_mid_stream("parse", 0),
    ),
    (Site("AI route revoked mid-stream", AI, "ai", "CANCELLED"), _revoke_mid_stream("infer", 0.3)),
    (
        Site("media lease revoked mid-stream", AUDIO, "media", "CANCELLED"),
        _revoke_mid_stream("media", 0),
    ),
]


@pytest.fixture
def mock():
    mock = MockInference(keyword="firm")
    mock.delay = 0.2
    mock.start()
    yield mock
    mock.stop()


def _server(site, mock):
    options: dict[str, Any] = {"reader_config": {"source_concurrency": 2}}
    if site.query == AI:
        options["inference_endpoints"] = {"infer:bool": {"url": mock.url, "model": "mock-bool"}}
    leases = None
    if site.leases is not None:
        leases = DataLeases("grpc+tls://127.0.0.1:0")
        options["data_leases"] = leases
        if site.leases == "parse":
            options["document_lanes"] = 2
        if site.leases == "ai":
            options["ai_leases"] = True
    return ChowderFlightServer("grpc://127.0.0.1:0", **options), leases


@pytest.mark.parametrize(("site", "inject"), SITES, ids=[site.name for site, _ in SITES])
def test_a_refusal_at_every_remote_site_is_one_typed_error(
    site, inject, mock, tmp_path, monkeypatch
):
    if site.query == AUDIO:
        path = tmp_path / "query.wav"
        path.write_bytes(wav_bytes(10))
    elif site.query == DOCUMENTS:
        path, _pages = _stub_documents(monkeypatch, tmp_path, 2)
    else:
        path = None
    data = pa.table({"text": ["a firm row", "row"]})  # noqa: F841 — autocaptured by the engine
    server, leases = _server(site, mock)
    if site.before_connect:
        inject(server, leases, monkeypatch)
    try:
        location = f"grpc://127.0.0.1:{server.port}"
        with chowder.Engine(location=location, cache_dir=str(tmp_path / "cache")) as engine:
            if not site.before_connect:
                # The engine is constructed; inject the refusal before this query begins.
                inject(server, leases, monkeypatch)
            with pytest.raises(chowder.SQLExecutionError) as raised:
                engine.sql(site.query.format(path=path)).to_arrow_table()
    finally:
        server.shutdown()
    refusal = raised.value
    assert str(refusal) == MESSAGE
    assert refusal.code == CODE
    assert refusal.status == site.status
    assert isinstance(refusal.__cause__, RuntimeError)
    assert MESSAGE in str(refusal.__cause__)


def test_a_refused_capability_call_on_a_connection_is_one_typed_error(monkeypatch):
    """Called directly, outside any query, capability discovery refuses the same way."""
    server = ChowderFlightServer("grpc://127.0.0.1:0")
    _refuse_capabilities(server, None, monkeypatch)
    try:
        location = f"grpc://127.0.0.1:{server.port}"
        connection = _NativeFlightConnection(location)
        with pytest.raises(chowder.SQLExecutionError) as on_connection:
            connection.capabilities()
        with chowder.Engine(location=location) as engine:
            transport = engine._session.media_flight_transport()
            with pytest.raises(chowder.SQLExecutionError) as on_session:
                transport.capabilities()
    finally:
        server.shutdown()
    for raised in (on_connection, on_session):
        assert str(raised.value) == MESSAGE
        assert raised.value.code == CODE
        assert raised.value.status == "PERMISSION_DENIED"


# The client's own failures are not refusals: a transport failure or a readiness budget that runs
# out raises an ordinary execution error, with no `status` or `code`, that says where it happened.

READY_BUDGET_S = 2


def _never_starts_again(server, leases, monkeypatch):
    """The server answers its next capability read, then its front end answers 503 for good:
    the query's next request finds the endpoint starting until the readiness budget runs out."""
    answer = server._server_capabilities

    def answer_then_stop():
        try:
            return answer()
        finally:
            server._native_server.front_end_refusals(10**6)

    monkeypatch.setattr(server, "_server_capabilities", answer_then_stop)


def _gone(server, leases, monkeypatch):
    """The server is gone after the engine connected: every request's connection is refused."""
    server.shutdown()


UNSTARTED: list[tuple[Site, Any]] = [
    (Site("media lease readiness", AUDIO, "media"), _never_starts_again),
    (Site("document lane readiness", DOCUMENTS, "parse"), _never_starts_again),
    (Site("AI route readiness", AI, "ai"), _never_starts_again),
    (Site("media endpoint gone", AUDIO, None), _gone),
    (Site("document endpoint gone", DOCUMENTS, None), _gone),
]


@pytest.mark.parametrize(("site", "inject"), UNSTARTED, ids=[site.name for site, _ in UNSTARTED])
def test_a_server_that_never_starts_is_the_clients_own_error(
    site, inject, mock, tmp_path, monkeypatch
):
    import time

    monkeypatch.setenv("CHOWDER_FLIGHT_READY_TIMEOUT_S", str(READY_BUDGET_S))
    path = _inputs(site, tmp_path, monkeypatch)
    data = pa.table({"text": ["a firm row", "row"]})  # noqa: F841 — autocaptured by the engine
    server, leases = _server(site, mock)
    endpoint = f"127.0.0.1:{server.port}"
    try:
        with chowder.Engine(location=f"grpc://{endpoint}", cache_dir=str(tmp_path / "c")) as engine:
            inject(server, leases, monkeypatch)
            started = time.monotonic()
            with pytest.raises(chowder.SQLError) as raised:
                engine.sql(site.query.format(path=path)).to_arrow_table()
            elapsed = time.monotonic() - started
    finally:
        server.shutdown()
    error = raised.value
    assert error.status is None and error.code is None, str(error)
    assert endpoint in str(error)
    assert elapsed < READY_BUDGET_S + 5


def _inputs(site, tmp_path, monkeypatch):
    if site.query == AUDIO:
        path = tmp_path / "query.wav"
        path.write_bytes(wav_bytes(10))
        return path
    if site.query == DOCUMENTS:
        return _stub_documents(monkeypatch, tmp_path, 2)[0]
    return None


_STALLING_SERVER = """
import json, pathlib, sys, threading, time
from chowder.engine._flight import ChowderFlightServer

fn, marker, options = sys.argv[1], pathlib.Path(sys.argv[2]), json.loads(sys.argv[3])
server = ChowderFlightServer("grpc://127.0.0.1:0", **options)
dispatch = server._dispatch_exchange

def stall(req, context, *args, **kwargs):
    if req.get("fn") == fn:
        marker.write_text("reached")
        time.sleep(60)
    return dispatch(req, context, *args, **kwargs)

server._dispatch_exchange = stall
print(server.port, flush=True)
threading.Event().wait()
"""


# (site, query, exchange, where the error says it happened)
KILLED = [
    ("media exchange", AUDIO, "media", "media exchange: "),
    ("document exchange", DOCUMENTS, "parse", "Flight parse stream: "),
    ("AI exchange", AI, "infer", "Flight AI stream: "),
]


@pytest.mark.parametrize(
    ("name", "query", "fn", "where"), KILLED, ids=[name for name, *_ in KILLED]
)
def test_a_server_killed_mid_exchange_is_the_clients_own_error(
    name, query, fn, where, mock, tmp_path, monkeypatch
):
    import json
    import os
    import signal
    import subprocess
    import sys
    import time

    monkeypatch.setenv("CHOWDER_FLIGHT_READY_TIMEOUT_S", str(READY_BUDGET_S))
    site = Site(name, query, None)
    path = _inputs(site, tmp_path, monkeypatch)
    data = pa.table({"text": ["a firm row", "row"]})  # noqa: F841 — autocaptured by the engine
    options: dict[str, Any] = {"reader_config": {"source_concurrency": 2}}
    if query == AI:
        options["inference_endpoints"] = {"infer:bool": {"url": mock.url, "model": "mock-bool"}}
    marker = tmp_path / "reached"
    server = subprocess.Popen(
        [sys.executable, "-c", _STALLING_SERVER, fn, str(marker), json.dumps(options)],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": os.getcwd()},
    )
    try:
        assert server.stdout is not None
        endpoint = f"127.0.0.1:{int(server.stdout.readline())}"

        def kill_when_reached():
            deadline = time.monotonic() + 30
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            server.send_signal(signal.SIGKILL)

        killer = threading.Thread(target=kill_when_reached, daemon=True)
        killer.start()
        with (
            chowder.Engine(location=f"grpc://{endpoint}", cache_dir=str(tmp_path / "c")) as engine,
            pytest.raises(chowder.SQLError) as raised,
        ):
            engine.sql(query.format(path=path)).to_arrow_table()
        killer.join(timeout=35)
        assert marker.exists(), "the exchange never reached the server"
    finally:
        server.kill()
        server.wait(timeout=10)
    error = raised.value
    assert error.status is None and error.code is None, str(error)
    assert where in str(error), str(error)


# Wire provenance: a status is a refusal only when the server put a `grpc-status` on the wire.
# The server's front end answers one request with a response written at the HTTP/2 layer.

# (fault, expected status, code, message) — None: the client's own failure, no status.
WIRE_FAULTS = [
    ("truncated", None, None, None),
    ("trailers_without_status", None, None, None),
    ("not_grpc", None, None, None),
    ("garbage", None, None, None),
    ("reset", None, None, None),
    ("ok_with_error_message", None, None, None),
    ("trailers_only_unavailable", "UNAVAILABLE", "CAPACITY_FULL", "capacity is full"),
    ("trailers_permission_denied", "PERMISSION_DENIED", "PLAN_INACTIVE", MESSAGE),
    # A peer cannot forge Chowder's internal markers: a forged starting marker beside a real
    # status leaves the refusal final; a forged wire marker without a status is no refusal.
    ("forged_starting", "UNAVAILABLE", "CAPACITY_FULL", "capacity is full"),
    ("forged_wire_status", None, None, None),
]

# (site, query, lease faces, gRPC method the fault answers)
WIRE_SITES = [
    ("capability discovery", AUDIO, None, "DoAction"),
    ("lease opening", AUDIO, "media", "DoExchange"),
    ("media exchange", AUDIO, None, "DoExchange"),
    ("document exchange", DOCUMENTS, None, "DoExchange"),
    ("AI exchange", AI, None, "DoExchange"),
]


@pytest.mark.parametrize(
    ("site", "query", "faces", "method"), WIRE_SITES, ids=[site for site, *_ in WIRE_SITES]
)
@pytest.mark.parametrize(
    ("fault", "status", "code", "message"), WIRE_FAULTS, ids=[fault for fault, *_ in WIRE_FAULTS]
)
def test_only_a_grpc_status_on_the_wire_is_a_refusal(
    site, query, faces, method, fault, status, code, message, mock, tmp_path, monkeypatch
):
    import time

    monkeypatch.setenv("CHOWDER_FLIGHT_READY_TIMEOUT_S", str(READY_BUDGET_S))
    shape = Site(site, query, faces)
    path = _inputs(shape, tmp_path, monkeypatch)
    data = pa.table({"text": ["a firm row", "row"]})  # noqa: F841 — autocaptured by the engine
    server, _leases = _server(shape, mock)
    try:
        location = f"grpc://127.0.0.1:{server.port}"
        with chowder.Engine(location=location, cache_dir=str(tmp_path / "c")) as engine:
            server._native_server.front_end_fault(method, fault)
            started = time.monotonic()
            with pytest.raises(chowder.SQLError) as raised:
                engine.sql(query.format(path=path)).to_arrow_table()
            elapsed = time.monotonic() - started
    finally:
        server.shutdown()
    error = raised.value
    assert (error.status, error.code) == (status, code), str(error)
    if message is not None:
        assert str(error) == message
    assert elapsed < READY_BUDGET_S + 10
