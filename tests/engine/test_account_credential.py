"""The account-credential contract between a Chowder client and a server's control endpoint.

A configured client credential is ``<account key>`` or ``<account key>.<front-door credential>``,
split at the first ``.``. Control calls carry the key as ``chowder-account-key`` and the front-door
credential (for a proxy in front of the server) as ``authorization: Bearer``. A lease grant's
bearer is a different kind: it rides ``authorization: Bearer`` unchanged and never as an account
key.
"""

import json
import shutil
import subprocess

import chowder
import pyarrow.flight as flight
import pytest
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder._native import (
    _ByteSource,
    _NativeFlightConnection,
    _NativeFlightServer,
    remote_whisper_capability,
)
from chowder.engine._data_lease import SESSION_LEASE_HEADER, DataLeases
from chowder.engine._flight import ChowderFlightServer
from chowder.serving import SecurityConfig

from tests._media_lease import SessionLeasing, leased
from tests.engine._mock_inference import MockInference


class _Recorder:
    """A raw native handler that admits every request and records its headers."""

    def __init__(self):
        self.headers = []

    def authorize(self, headers):
        self.headers.append(dict(headers))

    def prepare_exchange(self, command, headers):  # pragma: no cover - leases only
        raise AssertionError("no exchange expected")


def _recording_server():
    recorder = _Recorder()
    server = _NativeFlightServer("127.0.0.1:0", SessionLeasing(recorder))
    return recorder, server


@pytest.mark.parametrize(
    ("token", "account_key", "front_door"),
    [
        ("acct-key", "acct-key", None),
        ("acct-key.front", "acct-key", "front"),
        # Split at the FIRST '.': the front-door credential is opaque and may contain '.'.
        ("acct-key.front.door.jwt", "acct-key", "front.door.jwt"),
    ],
)
def test_control_calls_send_the_account_key_and_front_door(token, account_key, front_door):
    recorder, server = _recording_server()
    try:
        connection = _NativeFlightConnection(f"grpc://127.0.0.1:{server.port}", token)
        try:
            assert json.loads(connection.capabilities())["media_revision"]
        finally:
            connection.close()
    finally:
        server.shutdown()
    assert recorder.headers, "the server saw no control call"
    for headers in recorder.headers:
        assert headers.get("chowder-account-key") == [account_key]
        if front_door is None:
            assert "authorization" not in headers
        else:
            assert headers.get("authorization") == [f"Bearer {front_door}"]


def test_engine_control_and_session_lease_calls_carry_the_account_credential(monkeypatch):
    monkeypatch.delenv("CHOWDER_API_TOKEN", raising=False)
    recorder, server = _recording_server()
    try:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", token="acct.front.door"
        ) as engine:
            transport = engine._session.media_flight_transport()
            assert json.loads(transport.capabilities())["media_revision"]
            # The session-lease grant is opened on the control endpoint too.
            leased(transport)
    finally:
        server.shutdown()
    assert len(recorder.headers) >= 2
    for headers in recorder.headers:
        assert headers.get("chowder-account-key") == ["acct"]
        assert headers.get("authorization") == ["Bearer front.door"]


@pytest.mark.parametrize("token", [".zq9front", "zq9acct.", "."])
def test_empty_credential_parts_are_refused_without_echoing_them(token, monkeypatch):
    monkeypatch.delenv("CHOWDER_API_TOKEN", raising=False)
    location = "grpc://127.0.0.1:1"
    with pytest.raises(ValueError, match="invalid Flight credential") as connection_error:
        _NativeFlightConnection(location, token)
    with pytest.raises(ValueError, match="invalid Flight credential") as engine_error:
        chowder.Engine(location=location, token=token)
    for error in (connection_error.value, engine_error.value):
        assert "empty" in str(error)
        assert "zq9" not in str(error)


def test_env_credential_is_parsed_the_same_way(monkeypatch):
    monkeypatch.setenv("CHOWDER_API_TOKEN", "env-key.env-front")
    recorder, server = _recording_server()
    try:
        with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine:
            engine._session.media_flight_transport().capabilities()
    finally:
        server.shutdown()
    assert recorder.headers[0].get("chowder-account-key") == ["env-key"]
    assert recorder.headers[0].get("authorization") == ["Bearer env-front"]


def test_plaintext_refusal_applies_to_an_account_key_alone(monkeypatch):
    monkeypatch.delenv("CHOWDER_ALLOW_INSECURE_BIND", raising=False)
    connection = _NativeFlightConnection("grpc://example.com:50051", "acct-only")
    try:
        with pytest.raises(Exception, match="refusing to send a credential in cleartext") as error:
            connection.capabilities()
        assert "acct-only" not in str(error.value)
    finally:
        connection.close()


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl")
def test_a_lease_bearer_is_sent_unchanged_and_never_as_an_account_key(tmp_path):
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-keyout", str(key), "-out", str(cert),
         "-days", "1", "-nodes", "-subj", "/CN=lease.test", "-addext",
         "subjectAltName=DNS:lease.test", "-addext", "basicConstraints=critical,CA:FALSE"],
        check=True,
        capture_output=True,
    )  # fmt: skip
    recorder = _Recorder()
    server = _NativeFlightServer(
        "127.0.0.1:0",
        SessionLeasing(recorder),
        tls_identity=(cert.read_bytes(), key.read_bytes()),
    )
    try:
        # Pinned trust states a lease grant's direct endpoint: the token is that lease's bearer.
        connection = _NativeFlightConnection(
            f"grpc+tls://127.0.0.1:{server.port}",
            "lease.token.with.dots",
            ca_pem=cert.read_text(),
            server_name="lease.test",
        )
        try:
            assert json.loads(connection.capabilities())["media_revision"]
        finally:
            connection.close()
    finally:
        server.shutdown()
    assert recorder.headers
    for headers in recorder.headers:
        assert headers.get("authorization") == ["Bearer lease.token.with.dots"]
        assert "chowder-account-key" not in headers


def _capabilities(port, headers):
    with flight.FlightClient(f"grpc://127.0.0.1:{port}") as client:
        options = flight.FlightCallOptions(timeout=5, headers=headers)
        return list(client.do_action(flight.Action("server_capabilities", b""), options))


def test_server_reads_the_account_key_only_from_its_header():
    server = ChowderFlightServer("grpc://127.0.0.1:0", security=SecurityConfig(token="srv-key"))
    try:
        assert _capabilities(server.port, [(b"chowder-account-key", b"srv-key")])
        # A front-door credential alongside the key is not this server's concern.
        assert _capabilities(
            server.port,
            [(b"chowder-account-key", b"srv-key"), (b"authorization", b"Bearer front")],
        )
        refused = [
            # The key in `authorization` alone is not an account key.
            [(b"authorization", b"Bearer srv-key")],
            [(b"authorization", b"srv-key")],
            [(b"chowder-account-key", b"wrong")],
            [(b"chowder-account-key", b"srv-key.front")],
            # Exactly one value: an ambiguous pair is refused.
            [(b"chowder-account-key", b"srv-key"), (b"chowder-account-key", b"other")],
            [],
        ]
        for headers in refused:
            with pytest.raises(flight.FlightUnauthenticatedError, match="invalid credentials"):
                _capabilities(server.port, headers)
    finally:
        server.shutdown()


def test_engine_authenticates_end_to_end_with_a_front_door_credential(monkeypatch):
    monkeypatch.delenv("CHOWDER_API_TOKEN", raising=False)
    server = ChowderFlightServer("grpc://127.0.0.1:0", security=SecurityConfig(token="srv-key"))
    try:
        location = f"grpc://127.0.0.1:{server.port}"
        for token in ("srv-key", "srv-key.front.door"):
            connection = _NativeFlightConnection(location, token)
            try:
                assert json.loads(connection.capabilities())["wire_version"] == FLIGHT_WIRE_VERSION
            finally:
                connection.close()
        connection = _NativeFlightConnection(location, "wrong.srv-key")
        try:
            with pytest.raises(Exception, match="invalid credentials"):
                connection.capabilities()
        finally:
            connection.close()
    finally:
        server.shutdown()


def test_server_token_is_an_account_key_without_dots():
    with pytest.raises(ValueError, match="must not contain") as error:
        SecurityConfig(token="key.secret-part")
    assert "secret-part" not in str(error.value)
    assert "key.secret-part" not in str(error.value)


def test_server_token_never_appears_in_repr():
    assert "hidden-key" not in repr(SecurityConfig(token="hidden-key"))


def test_remote_whisper_capability_refuses_a_malformed_credential_as_configuration():
    with pytest.raises(ValueError, match="invalid Flight credential") as error:
        remote_whisper_capability("grpc://127.0.0.1:1", "zq9key.")
    assert "zq9" not in str(error.value)


def test_a_malformed_env_credential_is_ignored_by_a_local_engine(monkeypatch):
    monkeypatch.delenv("CHOWDER_REMOTE", raising=False)
    monkeypatch.setenv("CHOWDER_API_URL", "grpc://127.0.0.1:1")
    monkeypatch.setenv("CHOWDER_API_TOKEN", "zq9key.")
    # A configured endpoint without the opt-in: the engine is local and never reads the credential.
    with chowder.Engine() as engine:
        assert engine.sql("SELECT 1 AS one").to_arrow_table().column("one").to_pylist() == [1]
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    with pytest.raises(ValueError, match="invalid Flight credential") as error:
        chowder.Engine()
    assert "zq9" not in str(error.value)


def test_session_lease_media_calls_carry_the_account_credential_and_the_lease(
    tmp_path, monkeypatch
):
    import pyarrow as pa

    monkeypatch.delenv("CHOWDER_API_TOKEN", raising=False)
    schema = pa.schema([("value", pa.int64())])

    class Media(_Recorder):
        def prepare_exchange(self, command, headers):
            def execute(exchange):
                assert exchange.source().read_at(0, 4) == b"test"
                exchange.write_batch(pa.record_batch([[42]], schema=schema))
                exchange.finish()

            return "media", (4, 1, schema), execute

    recorder = Media()
    server = _NativeFlightServer("127.0.0.1:0", SessionLeasing(recorder))
    path = tmp_path / "source.bin"
    path.write_bytes(b"test")
    command = json.dumps({"fn": "media", "size": 4, "result_credits": 1})
    try:
        with (
            chowder.Engine(
                location=f"grpc://127.0.0.1:{server.port}", token="acct.front"
            ) as engine,
            path.open("rb") as file,
        ):
            transport = engine._session.media_flight_transport()
            exchange = leased(transport).exchange(
                _ByteSource.from_fd(file.fileno()), command, schema
            )
            try:
                batch, _ = exchange.read_chunk()
                assert batch.column(0).to_pylist() == [42]
            finally:
                exchange.close()
    finally:
        server.shutdown()
    on_lease = [headers for headers in recorder.headers if SESSION_LEASE_HEADER in headers]
    assert on_lease, "no media call ran on the session lease"
    for headers in on_lease:
        assert headers[SESSION_LEASE_HEADER] == ["t"]
        assert headers.get("chowder-account-key") == ["acct"]
        assert headers.get("authorization") == ["Bearer front"]


def test_an_ai_lease_sends_its_bearer_and_no_account_key(tmp_path, monkeypatch):
    import pyarrow as pa

    monkeypatch.delenv("CHOWDER_API_TOKEN", raising=False)
    seen = []
    authorize = DataLeases.authorize

    def recording(self, headers):
        values = headers.get("authorization") or []
        seen.append(
            {
                "account_key": "chowder-account-key" in headers,
                "authorization": values,
                "live": len(values) == 1
                and values[0].startswith("Bearer ")
                and self._live(values[0][len("Bearer ") :]) is not None,
            }
        )
        return authorize(self, headers)

    # The data listener binds `authorize` when it starts, so patch before the server exists.
    monkeypatch.setattr(DataLeases, "authorize", recording)
    mock = MockInference(keyword="firm")
    mock.start()
    leases = DataLeases("grpc+tls://127.0.0.1:0")
    server = ChowderFlightServer(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(token="acct"),
        inference_endpoints={"infer:bool": {"url": mock.url, "model": "mock-bool"}},
        data_leases=leases,
        ai_leases=True,
    )
    try:
        data = pa.table({"text": ["a firm row", "row"]})  # noqa: F841 — autocaptured
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}",
            token="acct.front-door",
            cache_dir=str(tmp_path / "cache"),
        ) as engine:
            rows = engine.sql(
                "SELECT infer(text, 'firm?', BOOL)['output'] AS out FROM data ORDER BY text"
            ).to_arrow_table()
        assert rows.column("out").to_pylist() == [True, False]
        assert leases.statistics()["granted"] == 1
    finally:
        server.shutdown()
        mock.stop()
    assert seen, "no call reached the leased unit endpoint"
    for call in seen:
        assert not call["account_key"]
        assert call["live"], "the unit endpoint must see the live lease bearer"
        assert call["authorization"] != ["Bearer front-door"]
