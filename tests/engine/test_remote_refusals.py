"""A remote server's refusal reaches the caller as one typed error carrying the server's message.

The server's gRPC status names `status`; a `CODE: message` status message gives `code` and the
message; the chain Chowder received stays available as `__cause__`.
"""

import chowder
import pyarrow.flight as flight
import pytest
from chowder.engine._data_lease import DataLeases
from chowder.engine._flight import ChowderFlightServer

from tests.arrow.test_media_stream import wav_bytes

QUERY = "SELECT window_number FROM read_audio('{path}', 5)"
MESSAGE = "this account has no active plan; subscribe to continue"


def _run(server, path, cache):
    with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(cache)) as engine:
        return engine.sql(QUERY.format(path=path)).to_arrow_table()


def _refusing_lease(monkeypatch, leases, error):
    def refuse(writer, is_cancelled, principal=None, request=None):
        raise error

    monkeypatch.setattr(leases, "serve", refuse)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (flight.FlightUnauthorizedError, "PERMISSION_DENIED"),
        (flight.FlightUnauthenticatedError, "UNAUTHENTICATED"),
        (flight.FlightInternalError, "INTERNAL"),
    ],
)
def test_a_refused_lease_is_one_typed_error_with_the_servers_message(
    tmp_path, monkeypatch, error, status
):
    path = tmp_path / "query.wav"
    path.write_bytes(wav_bytes(10))
    leases = DataLeases("grpc+tls://127.0.0.1:0")
    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    _refusing_lease(monkeypatch, leases, error(f"PLAN_INACTIVE: {MESSAGE}"))
    try:
        with pytest.raises(chowder.SQLExecutionError) as raised:
            _run(server, path, tmp_path / "cache")
    finally:
        server.shutdown()
    refusal = raised.value
    assert str(refusal) == MESSAGE
    assert refusal.code == "PLAN_INACTIVE"
    assert refusal.status == status
    assert isinstance(refusal.__cause__, RuntimeError)
    assert "data lease refused" in str(refusal.__cause__)
    assert MESSAGE in str(refusal.__cause__)


def test_a_message_without_a_code_is_the_message(tmp_path, monkeypatch):
    path = tmp_path / "query.wav"
    path.write_bytes(wav_bytes(10))
    leases = DataLeases("grpc+tls://127.0.0.1:0")
    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    _refusing_lease(monkeypatch, leases, flight.FlightUnauthorizedError("access revoked"))
    try:
        with pytest.raises(chowder.SQLExecutionError) as raised:
            _run(server, path, tmp_path / "cache")
    finally:
        server.shutdown()
    assert str(raised.value) == "access revoked"
    assert raised.value.code is None
    assert raised.value.status == "PERMISSION_DENIED"


def test_a_refused_exchange_after_the_grant_is_one_typed_error(tmp_path, monkeypatch):
    """The lease is granted; the media exchange itself is then refused by the server."""
    path = tmp_path / "query.wav"
    path.write_bytes(wav_bytes(10))
    server = ChowderFlightServer("grpc://127.0.0.1:0")
    dispatch = server._dispatch_exchange

    def refuse_media(req, context, reader, writer, cancel_check):
        if req.get("fn") == "media":
            raise flight.FlightUnauthorizedError("CREDITS_EXHAUSTED: no credits left")
        return dispatch(req, context, reader, writer, cancel_check)

    monkeypatch.setattr(server, "_dispatch_exchange", refuse_media)
    try:
        with pytest.raises(chowder.SQLExecutionError) as raised:
            _run(server, path, tmp_path / "cache")
    finally:
        server.shutdown()
    assert str(raised.value) == "no credits left"
    assert raised.value.code == "CREDITS_EXHAUSTED"
    assert raised.value.status == "PERMISSION_DENIED"
    assert isinstance(raised.value.__cause__, RuntimeError)


def test_ordinary_sql_errors_carry_no_remote_status():
    with pytest.raises(chowder.SQLPlanningError) as planning:
        chowder.sql("SELECT nope FROM (SELECT 1 AS a)").to_arrow_table()
    assert planning.value.status is None and planning.value.code is None
    assert planning.value.__cause__ is None
    assert chowder.SQLError.status is None and chowder.SQLError.code is None


def test_a_server_sent_unavailable_with_a_reason_fails_at_once(tmp_path, monkeypatch):
    """A server's own Unavailable is its answer, not "still starting": no readiness wait."""
    import time

    path = tmp_path / "query.wav"
    path.write_bytes(wav_bytes(10))
    leases = DataLeases("grpc+tls://127.0.0.1:0")
    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    _refusing_lease(
        monkeypatch, leases, flight.FlightUnavailableError("CAPACITY_FULL: media capacity is full")
    )
    try:
        started = time.monotonic()
        with pytest.raises(chowder.SQLExecutionError) as raised:
            _run(server, path, tmp_path / "cache")
        elapsed = time.monotonic() - started
    finally:
        server.shutdown()
    assert elapsed < 5, f"retried a server's refusal for {elapsed:.1f}s"
    assert str(raised.value) == "media capacity is full"
    assert raised.value.code == "CAPACITY_FULL"
    assert raised.value.status == "UNAVAILABLE"
