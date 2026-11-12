"""Server shutdown is bounded by its grace, even when a peer never lets its connection close.

HTTP/2 graceful shutdown sends GOAWAY while tonic/hyper waits for connection retirement
(including its ping-acknowledgement mechanism). A silent intermediary can prevent retirement: here,
a TCP front end that,
like an intermediary that does not pass on a client's disconnect, keeps its connection to the
server open after the client's own connection closes.
"""

import contextlib
import json
import selectors
import signal
import socket
import subprocess
import sys
import threading
import time

import pyarrow.flight as flight
import pytest
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder.engine._native_flight import SHUTDOWN_GRACE_S

# Room for process start-up and polling on a loaded machine.
SLACK_S = 8.0


@contextlib.contextmanager
def _holding_front_end(port):
    """A TCP front end to ``port`` that never tells the server its client left. Yields the port
    clients dial; on exit, closes every connection it holds."""
    listener = socket.create_server(("127.0.0.1", 0))
    sockets = [listener]
    stopped = threading.Event()

    def pump(client):
        upstream = socket.create_connection(("127.0.0.1", port))
        sockets.extend((client, upstream))
        peers = {client: upstream, upstream: client}
        selector = selectors.DefaultSelector()
        for sock in peers:
            selector.register(sock, selectors.EVENT_READ)
        while not stopped.is_set():
            for key, _ in selector.select(timeout=0.2):
                try:
                    data = key.fileobj.recv(65536)
                except OSError:
                    data = b""
                if data:
                    with contextlib.suppress(OSError):
                        peers[key.fileobj].sendall(data)
                elif key.fileobj is client:
                    # The client left: the server is never told.
                    selector.unregister(client)
                else:
                    return

    def accept():
        with contextlib.suppress(OSError):
            while True:
                client, _ = listener.accept()
                threading.Thread(target=pump, args=(client,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    try:
        yield listener.getsockname()[1]
    finally:
        stopped.set()
        for sock in sockets:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            sock.close()


def _lease_exchange(client):
    """Open a data-lease exchange: a stream that stays in flight until the server ends it."""
    command = json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "data_lease"}).encode()
    writer, reader = client.do_exchange(flight.FlightDescriptor.for_command(command))
    reader.read_chunk()
    return writer, reader


CLIENT = """
import json, sys
import pyarrow.flight as flight
from chowder._flight_contract import FLIGHT_WIRE_VERSION

client = flight.FlightClient(sys.argv[1])
list(client.do_action(flight.Action("server_capabilities", b"")))
if sys.argv[2] == "exchange":
    command = json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "data_lease"}).encode()
    writer, reader = client.do_exchange(flight.FlightDescriptor.for_command(command))
    reader.read_chunk()
print("CONNECTED", flush=True)
sys.stdin.readline()
"""


def _leave(client_port, *, exchange):
    """A client connects through the front end, uses the connection (leaving an exchange in
    flight if asked), then is killed: the server is never told it left."""
    client = subprocess.Popen(
        [
            sys.executable,
            "-c",
            CLIENT,
            f"grpc://127.0.0.1:{client_port}",
            "exchange" if exchange else "idle",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert client.stdout.readline().strip() == "CONNECTED"
    finally:
        client.kill()
        client.wait()
    # Let the front end see the client's connection close.
    time.sleep(0.5)


SERVE = """
import sys
from chowder.engine._flight import build_flight_server
from chowder.serving import SecurityConfig

server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
print(server.port, flush=True)
server.serve()
"""


def test_sigterm_shutdown_ends_within_the_default_grace_when_a_peer_is_gone():
    """The operator path: ``serve()`` under SIGTERM. Before the bound, it waited forever."""
    process = subprocess.Popen(
        [sys.executable, "-c", SERVE], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        port = int(process.stdout.readline())
        with _holding_front_end(port) as front_end:
            _leave(front_end, exchange=False)
            process.send_signal(signal.SIGTERM)
            started = time.monotonic()
            try:
                process.wait(timeout=SHUTDOWN_GRACE_S + SLACK_S)
            except subprocess.TimeoutExpired:
                pytest.fail("shutdown waited on a peer that is gone past its grace")
            elapsed = time.monotonic() - started
        assert process.returncode == 128 + signal.SIGTERM, process.stderr.read()
        # The grace is waited for: the connection was not closed early.
        assert elapsed >= SHUTDOWN_GRACE_S - 1.0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


SHUTDOWN = """
import json, sys, threading, time
from chowder.engine._flight import build_flight_server
from chowder.serving import SecurityConfig

server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
print(server.port, flush=True)
sys.stdin.readline()
started = time.monotonic()
server.shutdown(grace_s=float(sys.argv[1]))
print(json.dumps({"elapsed": time.monotonic() - started}), flush=True)
"""


def _shutdown(grace_s, use):
    """Run ``use(port)``, then shut the server down with ``grace_s``; returns how long it took.
    The server runs in its own process so that a shutdown that never returns fails the test
    instead of hanging it."""
    process = subprocess.Popen(
        [sys.executable, "-c", SHUTDOWN, str(grace_s)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        port = int(process.stdout.readline())
        with use(port):
            process.stdin.write("\n")
            process.stdin.flush()
            try:
                process.wait(timeout=grace_s + SLACK_S)
            except subprocess.TimeoutExpired:
                pytest.fail(f"shutdown did not end within its {grace_s} s grace")
        assert process.returncode == 0, process.stderr.read()
        return json.loads(process.stdout.readline())["elapsed"]
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


@pytest.mark.parametrize("exchange", [False, True], ids=["idle", "in_flight_exchange"])
def test_shutdown_closes_a_held_connection_after_its_grace(exchange):
    @contextlib.contextmanager
    def gone(port):
        with _holding_front_end(port) as front_end:
            _leave(front_end, exchange=exchange)
            yield

    elapsed = _shutdown(1.0, gone)
    assert 1.0 - 0.2 <= elapsed <= 1.0 + SLACK_S


@pytest.mark.parametrize("exchange", [False, True], ids=["idle", "in_flight_exchange"])
def test_shutdown_with_well_behaved_peers_does_not_wait_for_the_grace(exchange):
    """Live peers retire their connections during graceful shutdown, so shutdown ends promptly."""

    @contextlib.contextmanager
    def live(port):
        with flight.FlightClient(f"grpc://127.0.0.1:{port}") as client:
            list(client.do_action(flight.Action("server_capabilities", b"")))
            if exchange:
                _writer, reader = _lease_exchange(client)
            yield
            if exchange:
                # The server ended the in-flight stream.
                with pytest.raises((flight.FlightError, StopIteration)):
                    while True:
                        reader.read_chunk()

    assert _shutdown(60.0, live) < 5.0


@pytest.mark.parametrize("grace_s", [-1.0, float("nan"), float("inf")])
def test_shutdown_refuses_a_grace_that_is_not_a_finite_duration(grace_s):
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    try:
        with pytest.raises(ValueError, match="grace_s"):
            server.shutdown(grace_s=grace_s)
    finally:
        server.shutdown()


SERVE_LEASED = """
import json
from chowder.engine._data_lease import DataLeases
from chowder.engine._flight import ChowderFlightServer

leases = DataLeases("grpc+tls://127.0.0.1:0")
server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
print(json.dumps({"control": server.port, "data": leases.port, "ca": leases.ca_pem,
                  "name": leases.server_name}), flush=True)
server.serve()
"""

# An HTTP/2 client preface and an empty SETTINGS frame.
H2_OPENING = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\0\0\0\x04\0\0\0\0\0"


def _silent_peer(port, *, tls=None):
    """A peer that opens HTTP/2 (over TLS when ``tls`` is ``(ca_pem, server_name)``) and then
    never reads or answers again, as one that is gone behind a holding intermediary."""
    import ssl

    sock = socket.create_connection(("127.0.0.1", port))
    if tls is not None:
        ca, name = tls
        context = ssl.create_default_context(cadata=ca)
        context.set_alpn_protocols(["h2"])
        sock = context.wrap_socket(sock, server_hostname=name)
    sock.sendall(H2_OPENING)
    return sock


def test_sigterm_shares_one_grace_between_the_control_and_data_endpoints():
    """Gone peers on both endpoints: serve()'s shutdown waits one grace, not one per endpoint."""
    process = subprocess.Popen(
        [sys.executable, "-c", SERVE_LEASED],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peers = []
    try:
        ports = json.loads(process.stdout.readline())
        peers.append(_silent_peer(ports["control"]))
        peers.append(_silent_peer(ports["data"], tls=(ports["ca"], ports["name"])))
        time.sleep(0.5)
        process.send_signal(signal.SIGTERM)
        started = time.monotonic()
        try:
            process.wait(timeout=2 * SHUTDOWN_GRACE_S + SLACK_S)
        except subprocess.TimeoutExpired:
            pytest.fail("shutdown waited on peers that are gone past its grace")
        elapsed = time.monotonic() - started
        assert process.returncode == 128 + signal.SIGTERM, process.stderr.read()
        assert SHUTDOWN_GRACE_S - 1.0 <= elapsed < 2 * SHUTDOWN_GRACE_S - 1.0
    finally:
        for peer in peers:
            peer.close()
        if process.poll() is None:
            process.kill()
            process.wait()


BEGIN_THEN_WAIT = """
import sys, threading, time
from chowder._native import _NativeFlightServer

server = _NativeFlightServer("127.0.0.1:0", object())
print(server.port, flush=True)
sys.stdin.readline()
waiter = threading.Thread(target=server.wait, kwargs={"grace_s": float(sys.argv[1])})
waiter.start()
time.sleep(0.2)
started = time.monotonic()
server.begin_shutdown()
waiter.join()
print(time.monotonic() - started, flush=True)
"""


def test_a_wait_returns_within_the_grace_when_shutdown_begins_elsewhere():
    """``begin_shutdown()`` on one thread ends a ``wait()`` on another within its grace,
    even while a silent peer holds a connection the serve task would wait on forever."""
    grace_s = 1.0
    process = subprocess.Popen(
        [sys.executable, "-c", BEGIN_THEN_WAIT, str(grace_s)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peer = None
    try:
        peer = _silent_peer(int(process.stdout.readline()))
        time.sleep(0.3)
        process.stdin.write("\n")
        process.stdin.flush()
        try:
            process.wait(timeout=grace_s + SLACK_S)
        except subprocess.TimeoutExpired:
            pytest.fail("wait() never entered the bounded retirement")
        assert process.returncode == 0, process.stderr.read()
        assert float(process.stdout.readline()) <= grace_s + SLACK_S
    finally:
        if peer is not None:
            peer.close()
        if process.poll() is None:
            process.kill()
            process.wait()


SLOW_DIRECT_HANDLER = """
import json, sys, threading, time
import pyarrow.flight as flight
from chowder.engine._data_lease import DataLeases
from chowder.engine._flight import ChowderFlightServer

HANDLER_S = float(sys.argv[2])
running = threading.Event()


class SlowLeases(DataLeases):
    def authorize(self, headers):
        # A direct-endpoint handler that runs past the grace, ignoring cancellation.
        running.set()
        time.sleep(HANDLER_S)
        return super().authorize(headers)


leases = SlowLeases("grpc+tls://127.0.0.1:0")
server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
print(server.port, flush=True)
sys.stdin.readline()


def call():
    ca = leases.ca_pem
    client = flight.FlightClient(
        leases.location,
        tls_root_certs=ca if isinstance(ca, bytes) else ca.encode(),
        override_hostname=leases.server_name,
    )
    options = flight.FlightCallOptions(headers=[(b"authorization", b"Bearer gone")])
    try:
        list(client.do_action(flight.Action("server_capabilities", b""), options))
    except flight.FlightError:
        pass


threading.Thread(target=call, daemon=True).start()
running.wait(10)
print("RUNNING", flush=True)
sys.stdin.readline()
server.shutdown(grace_s=float(sys.argv[1]))
print("DONE", flush=True)
"""


def test_a_slow_direct_handler_does_not_delay_closing_a_held_control_connection():
    """Backend retirement may take as long as a handler runs; the control endpoint's held
    connection is still closed when the grace ends."""
    grace_s, handler_s = 1.0, 6.0
    process = subprocess.Popen(
        [sys.executable, "-c", SLOW_DIRECT_HANDLER, str(grace_s), str(handler_s)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peer = None
    try:
        peer = _silent_peer(int(process.stdout.readline()))
        process.stdin.write("\n")
        process.stdin.flush()
        assert process.stdout.readline().strip() == "RUNNING"
        process.stdin.write("\n")
        process.stdin.flush()
        started = time.monotonic()
        # The server's frames (SETTINGS, GOAWAY, PING) arrive; the end of the stream is the
        # server closing the connection.
        peer.settimeout(handler_s + SLACK_S)
        with contextlib.suppress(ConnectionError, TimeoutError):
            while peer.recv(65536):
                pass
        closed = time.monotonic() - started
        assert closed <= grace_s + 2.0, f"held connection closed after {closed:.1f} s"
        process.wait(timeout=handler_s + SLACK_S)
        assert process.returncode == 0, process.stderr.read()
    finally:
        if peer is not None:
            peer.close()
        if process.poll() is None:
            process.kill()
            process.wait()


CONCURRENT_SHUTDOWN = """
import json, sys, threading, time
import pyarrow.flight as flight
from chowder.engine._data_lease import DataLeases
from chowder.engine._flight import ChowderFlightServer

running = threading.Event()


class SlowLeases(DataLeases):
    def authorize(self, headers):
        running.set()
        time.sleep(3.0)
        return super().authorize(headers)


leases = SlowLeases("grpc+tls://127.0.0.1:0")
server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
ended = {}


def serve():
    server.serve()
    ended["serve"] = time.monotonic()


def call():
    ca = leases.ca_pem
    client = flight.FlightClient(
        leases.location,
        tls_root_certs=ca if isinstance(ca, bytes) else ca.encode(),
        override_hostname=leases.server_name,
    )
    options = flight.FlightCallOptions(headers=[(b"authorization", b"Bearer gone")])
    try:
        list(client.do_action(flight.Action("server_capabilities", b""), options))
    except flight.FlightError:
        pass


serving = threading.Thread(target=serve)
serving.start()
threading.Thread(target=call, daemon=True).start()
running.wait(10)
server.shutdown(grace_s=1.0)
ended["shutdown"] = time.monotonic()
serving.join()
print(json.dumps({"lead": ended["shutdown"] - ended["serve"]}), flush=True)
"""


def test_the_serving_threads_shutdown_waits_for_a_concurrent_shutdown_to_finish():
    """``serve()`` ends in its own ``shutdown()`` once another thread begins one. It must wait
    for that shutdown to retire every handler (here a slow direct one), not skip ahead."""
    result = subprocess.run(
        [sys.executable, "-c", CONCURRENT_SHUTDOWN],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    # serve() returned no earlier than the shutdown that was retiring the slow handler.
    assert json.loads(result.stdout)["lead"] <= 0.5
