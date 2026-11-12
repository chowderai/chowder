"""Leased direct data endpoints carry media bytes without changing results."""

import json
import time

import chowder
import pyarrow.flight as flight
import pytest
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder.engine._data_lease import (
    DOCUMENT_LEASES_FEATURE,
    FEATURE,
    SESSION_LEASE_HEADER,
    DataLeases,
    SessionLeases,
)
from chowder.engine._flight import ChowderFlightServer

from tests.arrow.test_media_stream import wav_bytes

QUERY = "SELECT window_number, start_s, end_s FROM read_audio('{path}', 5)"


def _run(server, path, cache):
    with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(cache)) as engine:
        return engine.sql(QUERY.format(path=path)).to_arrow_table()


def _wait(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.05)


def test_media_uses_the_leased_endpoint_and_matches_the_session_channel(tmp_path):
    path = tmp_path / "query.wav"
    path.write_bytes(wav_bytes(90))
    control = ChowderFlightServer("grpc://127.0.0.1:0")
    leases = DataLeases("grpc+tls://127.0.0.1:0")
    leased = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    try:
        expected = _run(control, path, tmp_path / "control-cache")
        actual = _run(leased, path, tmp_path / "leased-cache")
        assert expected.num_rows == 18
        assert actual.equals(expected)
        # The media exchange went to the direct listener under one lease, and
        # closing the session released it.
        assert leases.statistics()["granted"] == 1
        assert leases.statistics()["exchanges"] == 1
        assert leased.exchange_counts["media"] == 1
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        leased.shutdown()
        control.shutdown()


def _heartbeat_then_grant(leases, monkeypatch, face, seconds):
    """Make ``leases`` send heartbeats for ``seconds`` before granting a ``face`` lease, or
    forever (until the client leaves) when ``seconds`` is None: a processing server that is
    starting, or waiting for capacity."""
    serve = leases.serve

    def slow(writer, is_cancelled, principal=None, request=None):
        if (request or {}).get("face", "media") == face:
            until = None if seconds is None else time.monotonic() + seconds
            while until is None or time.monotonic() < until:
                if is_cancelled():
                    return None
                writer.write_metadata(b'{"type":"heartbeat"}')
                time.sleep(0.1)
        return serve(writer, is_cancelled, principal, request)

    monkeypatch.setattr(leases, "serve", slow)


def test_a_media_lease_waits_through_heartbeats_for_its_grant(tmp_path, monkeypatch):
    """Every required lease waits for its grant the same way: heartbeats keep a media lease
    open while its processing server starts, and the query then runs as usual."""
    path = tmp_path / "query.wav"
    path.write_bytes(wav_bytes(90))
    leases = DataLeases("grpc+tls://127.0.0.1:0")
    leased = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    _heartbeat_then_grant(leases, monkeypatch, "media", 1.5)
    try:
        started = time.monotonic()
        assert _run(leased, path, tmp_path / "cache").num_rows == 18
        assert time.monotonic() - started >= 1.5
        assert leases.statistics()["granted"] == 1
    finally:
        leased.shutdown()


def test_a_media_lease_without_a_grant_times_out_at_the_lease_budget(tmp_path, monkeypatch):
    """Heartbeats alone never grant: a required lease gives up at CHOWDER_FLIGHT_LEASE_TIMEOUT_S."""
    monkeypatch.setenv("CHOWDER_FLIGHT_LEASE_TIMEOUT_S", "1")
    path = tmp_path / "query.wav"
    path.write_bytes(wav_bytes(90))
    leases = DataLeases("grpc+tls://127.0.0.1:0")
    leased = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    _heartbeat_then_grant(leases, monkeypatch, "media", None)
    try:
        started = time.monotonic()
        with pytest.raises(Exception, match="timed out"):
            _run(leased, path, tmp_path / "cache")
        assert time.monotonic() - started < 15
        assert leases.statistics()["granted"] == 0
    finally:
        leased.shutdown()


@pytest.mark.parametrize("fault", ["unreachable", "untrusted"])
def test_an_unusable_data_endpoint_fails_the_media_query(tmp_path, fault):
    path = tmp_path / "query.wav"
    path.write_bytes(wav_bytes(30))
    location = "grpc+tls://127.0.0.1:1" if fault == "unreachable" else None
    leases = DataLeases("grpc+tls://127.0.0.1:0", location=location)
    if fault == "untrusted":
        # Advertise a CA that did not sign the listener's certificate.
        leases.ca_pem = DataLeases("grpc+tls://127.0.0.1:0").ca_pem
    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    try:
        # One media path: there is no silent alternate route.
        with pytest.raises(chowder.SQLExecutionError, match="cannot reach the media data endpoint"):
            _run(server, path, tmp_path / "cache")
        assert leases.statistics()["exchanges"] == 0
    finally:
        server.shutdown()


def test_a_server_without_a_direct_listener_leases_the_session(tmp_path):
    path = tmp_path / "query.wav"
    path.write_bytes(wav_bytes(30))
    server = ChowderFlightServer("grpc://127.0.0.1:0")
    try:
        assert _run(server, path, tmp_path / "cache").num_rows == 6
        assert server._data_leases.statistics()["granted"] == 1
        assert server.exchange_counts["data_lease"] == 1
        assert server.exchange_counts["media"] == 1
    finally:
        server.shutdown()


def test_cached_media_replays_without_a_lease_and_recomputes_under_the_live_identity(
    tmp_path, monkeypatch
):
    from tests.arrow.test_media_stream import make_video

    path = tmp_path / "query.mp4"
    make_video(path, seconds=20)
    server = ChowderFlightServer("grpc://127.0.0.1:0")
    cache = tmp_path / "cache"
    frames = "SELECT window_number, image FROM read_videos('{path}', 5)"

    def run(source):
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(cache), progress=False
        ) as engine:
            return engine.sql(frames.format(path=source)).to_arrow_table()

    try:
        first = run(path)
        assert first.num_rows == 4
        # The complete result is cached under the recorded identity: replaying it
        # needs neither a lease nor the processing server.
        assert run(path).equals(first)
        assert server.exchange_counts["data_lease"] == 1
        assert server.exchange_counts["media"] == 1
        # The processing server's identity changes on the same revision (as a GPU
        # driver differs across a pool): a new source computes under the live identity.
        from chowder.arrow._producer import media_stream

        revision = server._media_revision()
        monkeypatch.setattr(server, "_media_revision", lambda: revision)
        monkeypatch.setattr(media_stream, "result_output_identity", lambda: "updated-decoder")
        other = tmp_path / "other.mp4"
        make_video(other, seconds=10)
        run(other)
        assert server.exchange_counts["media"] == 2
        # Both identities stay recorded for this deployment, so neither source's
        # complete result is evicted by the other's: both replay without a lease.
        assert run(path).equals(first)
        run(other)
        assert server.exchange_counts["media"] == 2
        assert server.exchange_counts["data_lease"] == 2
    finally:
        server.shutdown()


def test_replay_identities_are_recorded_per_endpoint(tmp_path):
    from tests.arrow.test_media_stream import make_video

    path = tmp_path / "query.mp4"
    make_video(path, seconds=10)
    first, second = (ChowderFlightServer("grpc://127.0.0.1:0") for _ in range(2))
    cache = tmp_path / "cache"
    sql = f"SELECT window_number, image FROM read_videos('{path}', 5)"

    def run(server):
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(cache), progress=False
        ) as engine:
            return engine.sql(sql).to_arrow_table()

    try:
        assert run(first).num_rows == 2
        assert run(first).num_rows == 2
        assert first.exchange_counts["data_lease"] == 1
        # The same revision on another endpoint may decode on another host: its first
        # query asks its own server for the identity (a lease) instead of replaying
        # under the first endpoint's record. Here both identities agree, so the
        # complete result then replays without computing.
        assert run(second).num_rows == 2
        assert second.exchange_counts["data_lease"] == 1
        assert "media" not in second.exchange_counts
        assert first.exchange_counts["media"] == 1
    finally:
        first.shutdown()
        second.shutdown()


def test_an_unusable_identity_record_is_a_miss(tmp_path, monkeypatch):
    from chowder._cache import _results as cache_results

    from tests.arrow.test_media_stream import make_video

    path = tmp_path / "query.mp4"
    make_video(path, seconds=10)
    server = ChowderFlightServer("grpc://127.0.0.1:0")

    def unavailable(*_args, **_kwargs):
        raise OSError("read-only cache catalog")

    monkeypatch.setattr(cache_results, "hint_get", unavailable)
    monkeypatch.setattr(cache_results, "hint_put", unavailable)
    try:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}",
            cache_dir=str(tmp_path / "cache"),
            progress=False,
        ) as engine:
            sql = f"SELECT window_number, image FROM read_videos('{path}', 5)"
            assert engine.sql(sql).to_arrow_table().num_rows == 2
        assert server.exchange_counts["media"] == 1
    finally:
        server.shutdown()


def test_a_grant_for_another_media_revision_fails(tmp_path, monkeypatch):
    path = tmp_path / "query.wav"
    path.write_bytes(wav_bytes(30))
    server = ChowderFlightServer("grpc://127.0.0.1:0")
    facts = server._media_lease_facts
    monkeypatch.setattr(
        server, "_media_lease_facts", lambda: {**facts(), "media_revision": "redeployed"}
    )
    try:
        with pytest.raises(chowder.SQLExecutionError, match="media deployment changed"):
            _run(server, path, tmp_path / "cache")
        assert "media" not in server.exchange_counts
    finally:
        server.shutdown()


def test_data_endpoint_accepts_only_live_lease_bearers_for_the_data_plane(tmp_path):
    leases = DataLeases("grpc+tls://127.0.0.1:0")
    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    control = flight.FlightClient(f"grpc://127.0.0.1:{server.port}")
    data = flight.FlightClient(
        leases.location,
        tls_root_certs=leases.ca_pem.encode(),
        override_hostname=leases.server_name,
    )
    try:
        action = flight.Action("server_capabilities", b"")
        capabilities = json.loads(next(iter(control.do_action(action))).body.to_pybytes())
        assert FEATURE in capabilities["features"]
        descriptor = flight.FlightDescriptor.for_command(
            json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "data_lease"}).encode()
        )
        _lease_upload, reader = control.do_exchange(descriptor)
        grant = json.loads(reader.read_chunk().app_metadata.to_pybytes())
        assert grant["type"] == "lease"
        assert grant["location"] == leases.location
        assert grant["server_name"] == leases.server_name
        assert grant["connections"] == 4

        def exchange(token, fn, **fields):
            options = flight.FlightCallOptions(
                headers=[(b"authorization", f"Bearer {token}".encode())]
            )
            command = flight.FlightDescriptor.for_command(
                json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": fn, **fields}).encode()
            )
            upload, results = data.do_exchange(command, options=options)
            upload.done_writing()
            results.read_chunk()

        with pytest.raises(flight.FlightUnauthenticatedError):
            exchange("not-a-lease", "media")
        with pytest.raises(flight.FlightServerError, match="media, parse and AI exchanges only"):
            exchange(grant["token"], "data_lease")
        # A media lease admits media only: AI exchanges need an AI lease for their route.
        with pytest.raises(flight.FlightServerError, match="admits media exchanges, not embed"):
            exchange(grant["token"], "embed")
        with pytest.raises(flight.FlightServerError, match="parses documents only"):
            exchange(grant["token"], "parse", kind="image")
        bearer = flight.FlightCallOptions(
            headers=[(b"authorization", f"Bearer {grant['token']}".encode())]
        )
        # A lease holder may read the exact server's capabilities there; nothing else.
        served = next(iter(data.do_action(flight.Action("server_capabilities", b""), bearer)))
        assert json.loads(served.body.to_pybytes()) == capabilities
        with pytest.raises(flight.FlightServerError, match="control endpoint"):
            next(iter(data.do_action(flight.Action("list_models", b""), bearer)))
        # Ending the lease revokes its token.
        reader.cancel()
        _wait(lambda: leases.statistics()["active"] == 0)
        with pytest.raises(flight.FlightUnauthenticatedError):
            exchange(grant["token"], "media")
    finally:
        data.close()
        control.close()
        server.shutdown()


def _lease(control, **fields):
    """Open a ``data_lease`` exchange on ``control``; return its upload, reader and grant.
    Keep the upload while the lease is held: a collected upload writer closes, which waits
    for the server to end the exchange, and a held lease never does."""
    descriptor = flight.FlightDescriptor.for_command(
        json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "data_lease", **fields}).encode()
    )
    upload, reader = control.do_exchange(descriptor)
    return upload, reader, json.loads(reader.read_chunk().app_metadata.to_pybytes())


def test_a_lease_admits_only_the_exchanges_of_its_face(tmp_path):
    """A document-lane lease admits parse exchanges and a media lease media ones; each
    refuses the other on its token. Only media leases carry media facts."""
    leases = DataLeases("grpc+tls://127.0.0.1:0")
    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases, document_lanes=2)
    control = flight.FlightClient(f"grpc://127.0.0.1:{server.port}")
    data = flight.FlightClient(
        leases.location,
        tls_root_certs=leases.ca_pem.encode(),
        override_hostname=leases.server_name,
    )

    def exchange(token, fn, **fields):
        options = flight.FlightCallOptions(headers=[(b"authorization", f"Bearer {token}".encode())])
        command = flight.FlightDescriptor.for_command(
            json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": fn, **fields}).encode()
        )
        upload, results = data.do_exchange(command, options=options)
        upload.done_writing()
        results.read_chunk()

    try:
        media_upload, media_reader, media = _lease(control)
        parse_upload, parse_reader, parse = _lease(control, face="parse", lane=1)
        assert media["face"] == "media" and media["media_revision"]
        assert parse["face"] == "parse" and "media_revision" not in parse
        assert parse["location"] == leases.location and parse["token"] != media["token"]
        with pytest.raises(flight.FlightServerError, match="admits parse exchanges, not media"):
            exchange(parse["token"], "media")
        with pytest.raises(flight.FlightServerError, match="admits media exchanges, not parse"):
            exchange(media["token"], "parse", kind="document")
        with pytest.raises(flight.FlightServerError, match="unknown data lease face"):
            _lease(control, face="image")
        with pytest.raises(flight.FlightServerError, match="lane hint"):
            _lease(control, face="parse", lane=-1)
        media_reader.cancel()
        parse_reader.cancel()
        _wait(lambda: leases.statistics()["active"] == 0)
        del media_upload, parse_upload
    finally:
        data.close()
        control.close()
        server.shutdown()


def test_document_lanes_are_advertised_only_when_configured():
    def capabilities(server):
        client = flight.FlightClient(f"grpc://127.0.0.1:{server.port}")
        try:
            action = flight.Action("server_capabilities", b"")
            return json.loads(next(iter(client.do_action(action))).body.to_pybytes())
        finally:
            client.close()

    plain = ChowderFlightServer(
        "grpc://127.0.0.1:0", data_leases=DataLeases("grpc+tls://127.0.0.1:0")
    )
    lanes = ChowderFlightServer(
        "grpc://127.0.0.1:0", data_leases=DataLeases("grpc+tls://127.0.0.1:0"), document_lanes=3
    )
    try:
        assert DOCUMENT_LEASES_FEATURE not in capabilities(plain)["features"]
        assert "document_lanes" not in capabilities(plain)["limits"]
        advertised = capabilities(lanes)
        assert DOCUMENT_LEASES_FEATURE in advertised["features"]
        assert advertised["limits"]["document_lanes"] == 3
    finally:
        plain.shutdown()
        lanes.shutdown()
    # Session leases are media only: a document lane is another server.
    with pytest.raises(ValueError, match="grant parse lanes"):
        ChowderFlightServer("grpc://127.0.0.1:0", document_lanes=1)


def test_session_leases_refuse_document_lanes():
    server = ChowderFlightServer("grpc://127.0.0.1:0")
    control = flight.FlightClient(f"grpc://127.0.0.1:{server.port}")
    try:
        with pytest.raises(flight.FlightServerError, match="grants no parse data leases"):
            _lease(control, face="parse")
        upload, reader, grant = _lease(control)
        assert grant["face"] == "media" and grant["location"] == "session"
        reader.cancel()
        del upload
    finally:
        control.close()
        server.shutdown()


def test_ending_a_lease_cancels_the_exchanges_it_admitted():
    leases = DataLeases("grpc+tls://127.0.0.1:0")

    class Exchange:
        def __init__(self):
            self.cancelled = False
            self.revoked = []

        def is_cancelled(self):
            return self.cancelled

        def revoke(self, reason):
            self.revoked.append(reason)

    class Writer:
        def __init__(self):
            self.messages = []

        def write_metadata(self, message):
            self.messages.append(json.loads(message))

    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    try:
        writer, done = Writer(), []
        exchange = Exchange()
        contexts = []

        def stop():
            if not contexts and writer.messages:
                token = writer.messages[0]["token"]
                contexts.append(leases.bind(exchange, {"authorization": [f"Bearer {token}"]}))
                assert not contexts[0].is_cancelled()
            done.append(None)
            return len(done) > 3

        leases.serve(writer, stop)
        assert exchange.revoked == ["data lease released"]
        assert contexts[0].is_cancelled()
        assert leases.statistics() == {"active": 0, "granted": 1, "exchanges": 1}
    finally:
        server.shutdown()


def test_ending_a_session_lease_cancels_its_media_and_unleased_media_is_refused():
    leases = SessionLeases()

    class Exchange:
        def __init__(self):
            self.revoked = []

        def is_cancelled(self):
            return False

        def revoke(self, reason):
            self.revoked.append(reason)

    class Writer:
        def __init__(self):
            self.messages = []

        def write_metadata(self, message):
            self.messages.append(json.loads(message))

    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    try:
        # Media on the control connection must name a live session lease.
        for headers in ({}, {SESSION_LEASE_HEADER: ["not-a-lease"]}):
            with pytest.raises(flight.FlightUnauthenticatedError):
                server._media_call_context(Exchange(), headers)
        writer, polls = Writer(), []
        exchange = Exchange()
        contexts = []

        def stop():
            if not contexts and writer.messages:
                grant = writer.messages[0]
                assert grant["location"] == "session"
                headers = {SESSION_LEASE_HEADER: [grant["token"]]}
                contexts.append(server._media_call_context(exchange, headers))
                assert not contexts[0].is_cancelled()
            polls.append(None)
            return len(polls) > 3

        leases.serve(writer, stop)
        # Ending the lease cancels the session-routed media it admitted.
        assert exchange.revoked == ["data lease released"]
        assert contexts[0].is_cancelled()
    finally:
        server.shutdown()


def test_a_server_with_a_data_endpoint_refuses_media_on_the_control_connection():
    leases = DataLeases("grpc+tls://127.0.0.1:0")
    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    try:
        with pytest.raises(flight.FlightUnauthenticatedError, match="leased data endpoint"):
            server._media_call_context(object(), {SESSION_LEASE_HEADER: ["anything"]})
    finally:
        server.shutdown()


def test_the_media_revision_does_not_depend_on_the_decoder(monkeypatch):
    from chowder.arrow._producer import media_stream

    # A control plane and its processing servers share a revision for a device
    # class, whatever decoder each of them would use itself.
    server = ChowderFlightServer("grpc://127.0.0.1:0", media_device="NVIDIA L4")
    try:
        before = server._media_revision()
        monkeypatch.setattr(media_stream, "result_output_identity", lambda: "another-decoder")
        assert server._media_revision() == before
        # The live identity still changes, and travels in the lease grant.
        assert server._media_lease_facts()["media_result_identity"] == "another-decoder"
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    ("listen", "advertised"),
    [
        ("grpc+tls://127.0.0.1:0", "grpc+tls://127.0.0.1:"),
        ("grpc+tls://[::1]:0", "grpc+tls://[::1]:"),
    ],
)
def test_a_direct_listener_advertises_a_valid_location(listen, advertised):
    import socket

    if "[" in listen and not socket.has_ipv6:
        pytest.skip("no IPv6")
    leases = DataLeases(listen)
    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    try:
        assert leases.location == f"{advertised}{leases.port}"
    finally:
        server.shutdown()


def test_transcription_receipts_do_not_depend_on_the_decoder(monkeypatch):
    from chowder.arrow._producer import media_stream
    from chowder.engine._media import media_capability

    # A control plane advertises this identity and processing servers put it in
    # their receipts: it must agree whatever video decoder either side has.
    before = media_capability(None)["output_equivalence_id"]
    monkeypatch.setattr(media_stream, "result_output_identity", lambda: "another-decoder")
    assert media_capability(None)["output_equivalence_id"] == before


def test_exchanges_report_to_the_lease_holder_on_the_lease_stream():
    leases = SessionLeases()

    class Exchange:
        def is_cancelled(self):
            return False

        def revoke(self, reason):
            pass

    class Writer:
        def __init__(self):
            self.messages = []

        def write_metadata(self, message):
            self.messages.append(json.loads(message))

    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    try:
        writer, contexts = Writer(), []

        def stop():
            if not contexts and writer.messages:
                headers = {SESSION_LEASE_HEADER: [writer.messages[0]["token"]]}
                contexts.append(server._media_call_context(Exchange(), headers))
                contexts[0].report({"media_s": 5})
                contexts[0].report({"media_s": 7})
            # Keep the lease until both reports reach the stream.
            return len(writer.messages) >= 3

        leases.serve(writer, stop)
        assert writer.messages[1:] == [
            {"type": "report", "report": {"media_s": 5}},
            {"type": "report", "report": {"media_s": 7}},
        ]
        # Once the lease has ended, its exchanges report nothing.
        contexts[0].report({"media_s": 9})
        assert len(writer.messages) == 3
    finally:
        server.shutdown()


def test_releasing_a_lease_delivers_its_reports_before_it_ends():
    from types import SimpleNamespace

    leases = SessionLeases()

    class Exchange:
        def revoke(self, reason):
            pass

    class Writer:
        def __init__(self):
            self.messages = []

        def write_metadata(self, message):
            self.messages.append(json.loads(message))

    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    try:
        writer = Writer()

        def never_cancelled():
            if len(writer.messages) == 1 and leases.statistics()["exchanges"] == 0:
                token = writer.messages[0]["token"]
                context = server._media_call_context(Exchange(), {SESSION_LEASE_HEADER: [token]})
                # The exchange's last report races its holder's release; it must arrive.
                context.report({"media_s": 5})
                action = SimpleNamespace(
                    type="release_data_lease", body=json.dumps({"token": token}).encode()
                )
                [result] = server.do_action(None, action)
                assert json.loads(result.body.to_pybytes()) == {"released": True}
            return False

        leases.serve(writer, never_cancelled)
        assert writer.messages[1:] == [{"type": "report", "report": {"media_s": 5}}]
        assert leases.statistics()["active"] == 0
        # The released lease is gone: releasing it again names nothing.
        action = SimpleNamespace(
            type="release_data_lease",
            body=json.dumps({"token": writer.messages[0]["token"]}).encode(),
        )
        [result] = server.do_action(None, action)
        assert json.loads(result.body.to_pybytes()) == {"released": False}
    finally:
        server.shutdown()


def test_a_report_racing_the_final_drain_is_delivered_or_refused(monkeypatch):
    from chowder.engine import _data_lease

    leases = SessionLeases()

    class Exchange:
        def revoke(self, reason):
            pass

    class Writer:
        def __init__(self):
            self.messages = []

        def write_metadata(self, message):
            self.messages.append(json.loads(message))

    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    writer, contexts, accepted, drains = Writer(), [], [], []
    drain = _data_lease._write_reports

    def drain_then_report(stream, lease):
        drain(stream, lease)
        if lease.releasing.is_set():
            drains.append(True)
            if len(drains) == 2:
                # The interleaving under test: an exchange reports after the
                # release's final drain found the queue empty, before the lease ended.
                accepted.append(contexts[0].report({"media_s": 5}))

    monkeypatch.setattr(_data_lease, "_write_reports", drain_then_report)
    try:

        def start():
            if not contexts and writer.messages:
                token = writer.messages[0]["token"]
                contexts.append(
                    server._media_call_context(Exchange(), {SESSION_LEASE_HEADER: [token]})
                )
                leases.release(token)
            return False

        leases.serve(writer, start)
        delivered = [message for message in writer.messages if message["type"] == "report"]
        # Accepted means delivered; a report the stream can no longer carry is refused.
        assert len(accepted) == 1
        assert len(delivered) == sum(accepted)
    finally:
        server.shutdown()


def test_reports_are_fixed_when_made_and_invalid_ones_fail_the_caller_not_the_lease():
    leases = SessionLeases()

    class Exchange:
        def revoke(self, reason):
            pass

    class Writer:
        def __init__(self):
            self.messages = []

        def write_metadata(self, message):
            self.messages.append(json.loads(message))

    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    try:
        writer, contexts, refused = Writer(), [], []

        def start():
            if not contexts and writer.messages:
                token = writer.messages[0]["token"]
                context = server._media_call_context(Exchange(), {SESSION_LEASE_HEADER: [token]})
                contexts.append(context)
                usage = {"usage": {"media_s": 5}}
                assert context.report(usage)
                # A change after reporting does not reach the delivered report.
                usage["usage"]["media_s"] = 500
                for invalid in ({"usage": b"bytes"}, {"usage": float("nan")}):
                    with pytest.raises((TypeError, ValueError)):
                        context.report(invalid)
                    refused.append(invalid)
                # The lease survives invalid reports and still carries valid ones.
                assert context.report({"usage": {"media_s": 7}})
                leases.release(token)
            return False

        leases.serve(writer, start)
        assert len(refused) == 2
        assert writer.messages[1:] == [
            {"type": "report", "report": {"usage": {"media_s": 5}}},
            {"type": "report", "report": {"usage": {"media_s": 7}}},
        ]
    finally:
        server.shutdown()


def test_a_release_reason_is_what_its_cancelled_exchanges_report():
    from types import SimpleNamespace

    leases = SessionLeases()

    class Exchange:
        def __init__(self):
            self.revoked = []

        def revoke(self, reason):
            self.revoked.append(reason)

    class Writer:
        def __init__(self):
            self.messages = []

        def write_metadata(self, message):
            self.messages.append(json.loads(message))

    def release(body):
        action = SimpleNamespace(type="release_data_lease", body=json.dumps(body).encode())
        [result] = server.do_action(None, action)
        return json.loads(result.body.to_pybytes())

    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    try:
        writer, exchange = Writer(), Exchange()

        def start():
            if not exchange.revoked and len(writer.messages) == 1 and not leases._exchanges:
                token = writer.messages[0]["token"]
                server._media_call_context(exchange, {SESSION_LEASE_HEADER: [token]})
                for invalid in ("", "x" * 513, "\ud800"):
                    with pytest.raises(flight.FlightServerError):
                        release({"token": token, "reason": invalid})
                for body in (None, [], 42, {"token": token, "reason": 7}):
                    with pytest.raises(flight.FlightServerError):
                        release(body)
                assert release({"token": token, "reason": "CHOWDER_CREDITS_EXHAUSTED: top up"}) == {
                    "released": True
                }
            return False

        leases.serve(writer, start)
        # The running exchange is cancelled with the holder's reason.
        assert exchange.revoked == ["CHOWDER_CREDITS_EXHAUSTED: top up"]
    finally:
        server.shutdown()


def test_the_generated_lease_identity_verifies_under_strict_x509(tmp_path):
    """Clients may verify the lease endpoint with strict RFC 5280 checks (Python 3.13's ssl
    default): the generated CA and server certificate carry what those checks require."""
    import socket
    import ssl
    import threading

    from chowder._native import data_lease_identity

    name = "strict.data.chowder.invalid"
    ca, certificate, key = data_lease_identity(name)
    (tmp_path / "server.pem").write_text(certificate)
    (tmp_path / "server.key").write_text(key)
    served = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    served.load_cert_chain(tmp_path / "server.pem", tmp_path / "server.key")
    listener = socket.create_server(("127.0.0.1", 0))
    failures = []

    def accept():
        connection, _ = listener.accept()
        try:
            with served.wrap_socket(connection, server_side=True) as tls:
                tls.recv(1)
        except (ssl.SSLError, OSError) as error:
            failures.append(error)

    server = threading.Thread(target=accept)
    server.start()
    try:
        client = ssl.create_default_context(cadata=ca)
        # Set explicitly: strict verification is the default only from Python 3.13.
        client.verify_flags |= ssl.VERIFY_X509_STRICT
        with (
            socket.create_connection(listener.getsockname()) as raw,
            client.wrap_socket(raw, server_hostname=name) as tls,
        ):
            assert tls.getpeercert()["subject"] == ((("commonName", name),),)
            tls.sendall(b"x")
    finally:
        server.join(timeout=10)
        listener.close()
    assert not failures
