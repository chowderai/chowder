"""Native ingress uses authenticated TLS without bypassing peer verification."""

import json
import shutil
import subprocess

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._native import _ByteSource, _NativeFlightServer
from chowder.engine._flight import ChowderFlightServer, _authorize_account_key
from chowder.serving import SecurityConfig

from tests._media_lease import SessionLeasing, leased


@pytest.mark.parametrize(
    ("location", "token", "message"),
    [
        ("grpc://0.0.0.0:0", None, "without authentication"),
        ("grpc://0.0.0.0:0", "secret", "non-TLS"),
        ("grpc+tls://0.0.0.0:0", "secret", "certificate/key"),
    ],
)
def test_public_native_owner_rejects_unsafe_bind_before_opening_socket(location, token, message):
    with pytest.raises(ValueError, match=message):
        ChowderFlightServer(location, security=SecurityConfig(token=token))


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl")
def test_native_tls_requires_trust_and_matching_account_key(tmp_path, monkeypatch):
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-addext",
            "basicConstraints=critical,CA:FALSE",
        ],
        check=True,
        capture_output=True,
    )
    schema = pa.schema([("value", pa.int64())])

    class Handler:
        def authorize(self, headers):
            _authorize_account_key("qualification", headers)

        def action(self, kind, body):
            return [b"authorized"]

        def prepare_exchange(self, command, headers):
            def execute(exchange):
                assert exchange.source().read_at(0, 4) == b"test"
                exchange.write_batch(pa.record_batch([[42]], schema=schema))
                exchange.finish()

            return "media", (4, 1, schema), execute

    server = _NativeFlightServer(
        "127.0.0.1:0",
        SessionLeasing(Handler()),
        tls_identity=(cert.read_bytes(), key.read_bytes()),
    )
    endpoint = f"grpc+tls://127.0.0.1:{server.port}"
    options = flight.FlightCallOptions(
        timeout=3, headers=[(b"chowder-account-key", b"qualification")]
    )
    try:
        with flight.FlightClient(endpoint, tls_root_certs=cert.read_bytes()) as client:
            assert [
                bytes(result.body) for result in client.do_action("probe", options=options)
            ] == [b"authorized"]
            with pytest.raises(flight.FlightUnauthenticatedError):
                list(client.do_action("probe", options=flight.FlightCallOptions(timeout=3)))
        with flight.FlightClient(endpoint) as client, pytest.raises(flight.FlightError):
            list(client.do_action("probe", options=options))
        path = tmp_path / "source.bin"
        path.write_bytes(b"test")
        with path.open("rb") as file:
            source = _ByteSource.from_fd(file.fileno())
        command = json.dumps({"fn": "media", "size": 4, "result_credits": 1})
        for trusted, token in [(True, "qualification"), (True, "wrong"), (False, "qualification")]:
            if trusted:
                monkeypatch.setenv("CHOWDER_FLIGHT_TLS_ROOT", str(cert))
            else:
                monkeypatch.delenv("CHOWDER_FLIGHT_TLS_ROOT", raising=False)
            with chowder.Engine(location=endpoint, token=token) as engine:
                transport = engine._session.media_flight_transport()
                if trusted and token == "qualification":
                    assert json.loads(transport.capabilities())["media_revision"]
                else:
                    with pytest.raises(RuntimeError):
                        transport.capabilities()
                if not (trusted and token == "qualification"):
                    # Every media exchange needs a lease, and an untrusted endpoint
                    # or a wrong bearer is refused one: no exchange ever starts,
                    # so the source is never read.
                    with pytest.raises(RuntimeError):
                        leased(transport)
                    continue
                exchange = leased(transport).exchange(source, command, schema)
                try:
                    batch, _ = exchange.read_chunk()
                    assert batch.column(0).to_pylist() == [42]
                    exchange.acknowledge()
                    with pytest.raises(StopIteration):
                        exchange.read_chunk()
                finally:
                    exchange.close()
    finally:
        server.shutdown()
