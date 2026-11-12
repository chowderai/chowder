"""Media discovery uses the session transport and validates complete actions."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import chowder
import pyarrow.flight as flight
import pytest
from chowder._native import _NativeFlightServer
from chowder.arrow._producer.media_wire import media_capabilities


def test_native_media_discovery_reuses_connection_across_transport_handles():
    peers = []

    class Server(flight.FlightServerBase):
        def do_action(self, context, action):
            peers.append(context.peer())
            yield flight.Result(b"{}")

    server = Server("grpc://127.0.0.1:0")
    try:
        with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine:
            for _ in range(4):
                assert media_capabilities(engine._session.media_flight_transport()) == {}
        assert len(peers) == 4
        assert len(set(peers)) == 1
    finally:
        server.shutdown()


@pytest.mark.parametrize("mode", ["fresh", "empty", "multiple", "late_error", "stalled"])
def test_native_media_capability_completion(mode):
    release = threading.Event()
    calls = []

    class Handler:
        def authorize(self, headers):
            pass

        def action(self, kind, body):
            assert kind == "server_capabilities"
            calls.append(kind)
            if mode == "empty":
                return
            yield json.dumps({"media_policies": [str(len(calls))]}).encode()
            if mode == "multiple":
                yield b"{}"
            if mode == "late_error":
                raise flight.FlightUnavailableError("late capability failure")
            if mode == "stalled":
                release.wait(15)

    server = _NativeFlightServer("127.0.0.1:0", Handler())
    try:
        with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine:
            transport = engine._session.media_flight_transport()
            if mode == "fresh":
                assert media_capabilities(transport) == {"media_policies": ["1"]}
                assert media_capabilities(transport) == {"media_policies": ["2"]}
            else:
                start = time.monotonic()
                with pytest.raises(
                    RuntimeError,
                    match={
                        "empty": "response count",
                        "multiple": "response count",
                        "late_error": "late capability failure",
                        "stalled": "timed out",
                    }[mode],
                ):
                    media_capabilities(transport)
                assert time.monotonic() - start < 13
    finally:
        release.set()
        server.shutdown()


def test_native_media_discovery_cancellation_and_recovery():
    from chowder._cancel import bind_cancel_token, reset_cancel_token
    from chowder._native import _SourceStopToken

    entered, release = threading.Event(), threading.Event()

    class Handler:
        def authorize(self, headers):
            pass

        def action(self, kind, body):
            entered.set()
            release.wait(5)
            return [b"{}"]

    stop = _SourceStopToken()
    server = _NativeFlightServer("127.0.0.1:0", Handler())
    try:
        with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine:
            transport = engine._session.media_flight_transport()

            def discover():
                binding = bind_cancel_token(stop)
                try:
                    return media_capabilities(transport)
                finally:
                    reset_cancel_token(binding)

            with ThreadPoolExecutor(1) as pool:
                future = pool.submit(discover)
                assert entered.wait(3)
                stop.set()
                with pytest.raises(RuntimeError, match="cancelled"):
                    future.result(timeout=2)
                release.set()
            assert media_capabilities(transport) == {}
    finally:
        release.set()
        server.shutdown()


def test_a_starting_server_is_waited_for_on_first_contact():

    calls = []

    class Handler:
        def authorize(self, headers):
            pass

        def action(self, kind, body):
            calls.append(kind)
            yield json.dumps({"media_policies": ["ready"]}).encode()

    server = _NativeFlightServer("127.0.0.1:0", Handler())
    # A scaled-to-zero server's front end answers HTTP 503 (no gRPC status) while it starts.
    server.front_end_refusals(2)
    try:
        with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine:
            transport = engine._session.media_flight_transport()
            # A fresh session has not reached the endpoint: it waits instead of failing.
            assert media_capabilities(transport) == {"media_policies": ["ready"]}
            assert len(calls) == 1
            # An already healthy endpoint answers this next call in one attempt.
            assert media_capabilities(transport) == {"media_policies": ["ready"]}
            assert len(calls) == 2
    finally:
        server.shutdown()
