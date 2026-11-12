"""Minimal native handlers grant the one data lease every media exchange holds."""

import contextlib
import json
import time

FACTS = {"media_revision": "test-media-revision", "media_result_identity": "test-media-identity"}


class SessionLeasing:
    """Wrap a raw native handler so ``data_lease`` exchanges get a session-location grant."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def action(self, kind, body):
        if kind == "server_capabilities":
            # The one media fact a lease is checked against.
            return [json.dumps({"media_revision": FACTS["media_revision"]}).encode()]
        return self._inner.action(kind, body)

    def prepare_exchange(self, command, headers):
        if is_lease(command):
            return "batches", None, _serve
        return self._inner.prepare_exchange(command, headers)


def is_lease(command):
    try:
        request = json.loads(command)
    except ValueError:
        return False  # Some fixtures deliberately send non-JSON commands.
    return isinstance(request, dict) and request.get("fn") == "data_lease"


def grant():
    return json.dumps(
        {
            "type": "lease",
            "face": "media",
            "location": "session",
            "token": "t",
            "connections": 1,
            **FACTS,
        }
    ).encode()


def _serve(exchange):
    exchange.write_metadata(grant())
    while not exchange.is_cancelled():
        time.sleep(0.02)


@contextlib.contextmanager
def session_lease(client, options=None):
    """Hold a real session lease on a ``ChowderFlightServer`` through a raw PyArrow
    client; yield the ``(header, token)`` its media exchanges must carry."""
    import pyarrow as pa
    import pyarrow.flight as flight
    from chowder._flight_contract import FLIGHT_WIRE_VERSION
    from chowder.engine._data_lease import SESSION_LEASE_HEADER

    command = json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "data_lease"}).encode()
    args = (flight.FlightDescriptor.for_command(command),) + ((options,) if options else ())
    writer, reader = client.do_exchange(*args)
    try:
        grant = json.loads(reader.read_chunk().app_metadata.to_pybytes())
        assert grant["location"] == "session"
        yield SESSION_LEASE_HEADER.encode(), grant["token"].encode()
    finally:
        reader.cancel()
        with contextlib.suppress(flight.FlightError, pa.ArrowInvalid):
            writer.close()


def leased(transport):
    """The session transport with its media exchanges on one held lease, as the
    production media path runs them."""
    from chowder.arrow._producer.media_replay import _Leased

    return _Leased(transport, transport.media_lease())
