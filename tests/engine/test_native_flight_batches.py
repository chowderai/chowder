"""Non-media semantic handlers retain bounded native RPC I/O on the same ingress."""

import contextlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder._native import _NativeFlightServer
from chowder.engine._flight import ChowderFlightServer
from chowder.engine._native_flight import NativeHandler


def test_native_action_streams_before_completion_and_preserves_late_error():
    release = threading.Event()
    closed = threading.Event()

    class Handler:
        def authorize(self, headers):
            pass

        def action(self, kind, body):
            try:
                yield b"first"
                if not release.wait(3):
                    raise RuntimeError("action was eagerly drained before first result")
                for _ in range(10):
                    yield b"next"
                raise flight.FlightUnavailableError("late action failure")
            finally:
                closed.set()

    server = _NativeFlightServer("127.0.0.1:0", Handler())
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            results = client.do_action("stream", options=flight.FlightCallOptions(timeout=5))
            assert bytes(next(results).body) == b"first"
            release.set()
            assert [bytes(next(results).body) for _ in range(10)] == [b"next"] * 10
            with pytest.raises(flight.FlightUnavailableError, match="late action failure"):
                next(results)
            assert closed.wait(1)
    finally:
        release.set()
        server.shutdown()


def test_native_action_respects_configured_message_limit_and_recovers():
    class Handler:
        def authorize(self, headers):
            pass

        def action(self, kind, body):
            yield b"x" * (2 * 1024 * 1024) if kind == "oversized" else b"ok"

    server = _NativeFlightServer("127.0.0.1:0", Handler(), max_message_bytes=1024 * 1024)
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            with pytest.raises(pa.ArrowException, match="configured message limit"):
                list(client.do_action("oversized"))
            assert [bytes(result.body) for result in client.do_action("recover")] == [b"ok"]
    finally:
        server.shutdown()


@pytest.mark.parametrize("iteration", range(8))
def test_native_action_shutdown_closes_retained_iterator(iteration):
    # Repeated independent endpoints exercise cancellation both between polls
    # and while a completed blocking task still owns the next iterator state.
    release = threading.Event()
    closed = threading.Event()
    retained = []

    def values():
        try:
            yield b"first"
            assert release.wait(3)
            while True:
                yield b"x" * 65536
        finally:
            closed.set()

    class Handler:
        def authorize(self, headers):
            pass

        def action(self, kind, body):
            iterator = values()
            retained.append(iterator)  # Decref alone cannot run finally.
            return iterator

    server = _NativeFlightServer("127.0.0.1:0", Handler())
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            results = client.do_action("abandon", options=flight.FlightCallOptions(timeout=5))
            assert bytes(next(results).body) == b"first"
            release.set()
            results.close()
            server.shutdown()
            assert closed.is_set()
            assert len(retained) == 1
    finally:
        release.set()
        server.shutdown()


def test_native_action_eof_closes_iterator_before_server_shutdown():
    closed = threading.Event()

    class Values:
        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

        def close(self):
            closed.set()

    retained = Values()

    class Handler:
        def authorize(self, headers):
            pass

        def action(self, kind, body):
            return retained

    server = _NativeFlightServer("127.0.0.1:0", Handler())
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            assert list(client.do_action("empty")) == []
            assert closed.is_set()
    finally:
        server.shutdown()


@pytest.mark.parametrize("direction", ["upload", "download"])
def test_native_framing_limit_rejects_oversize_and_recovers(direction):
    schema = pa.schema([("payload", pa.large_binary())])
    small = pa.record_batch([[b"ok"]], schema=schema)
    large = pa.record_batch([[b"x" * (2 * 1024 * 1024)]], schema=schema)

    class Handler:
        def authorize(self, headers):
            pass

        def prepare_exchange(self, command, headers):
            def execute(exchange):
                exchange.begin(schema)
                batch, _ = exchange.read_chunk()
                exchange.write_batch(large if command == b"download" else batch)

            return "batches", None, execute

    server = _NativeFlightServer("127.0.0.1:0", Handler(), max_message_bytes=1024 * 1024)
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:

            def call(command, batch):
                writer, reader = client.do_exchange(
                    flight.FlightDescriptor.for_command(command),
                    options=flight.FlightCallOptions(timeout=5),
                )
                try:
                    writer.begin(schema)
                    writer.write_batch(batch)
                    writer.done_writing()
                    return reader.read_all()
                finally:
                    with contextlib.suppress(flight.FlightError, pa.ArrowInvalid):
                        writer.close()

            error_type = pa.ArrowInvalid
            with pytest.raises(error_type, match=r"message.*(large|limit)"):
                call(direction.encode(), large if direction == "upload" else small)
            assert call(b"recover", small).equals(pa.Table.from_batches([small]))
    finally:
        server.shutdown()


@pytest.mark.parametrize("limit", [0, 1024 * 1024 * 1024 + 1])
def test_native_framing_limit_must_remain_finite(limit):
    with pytest.raises(ValueError, match="max_message_bytes"):
        _NativeFlightServer("127.0.0.1:0", object(), max_message_bytes=limit)


def test_public_native_owner_reads_deployment_framing_limit(monkeypatch):
    monkeypatch.setenv("CHOWDER_FLIGHT_MAX_MESSAGE_BYTES", str(1024 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="max_message_bytes"):
        ChowderFlightServer("grpc://127.0.0.1:0")


@pytest.mark.parametrize("native", [False, True])
def test_native_ingress_preserves_existing_large_batch_contract(native):
    schema = pa.schema([("payload", pa.large_binary())])
    batch = pa.record_batch([[b"x" * (5 * 1024 * 1024)]], schema=schema)

    class Handler:
        def authorize(self, headers):
            pass

        def prepare_exchange(self, command, headers):
            return "batches", None, self.execute

        def execute(self, exchange):
            exchange.begin(schema)
            data, _ = exchange.read_chunk()
            exchange.write_batch(data)

    class ExistingPeer(flight.FlightServerBase):
        def do_exchange(self, context, descriptor, reader, writer):
            writer.begin(schema)
            writer.write_batch(reader.read_chunk().data)

    server = (
        _NativeFlightServer("127.0.0.1:0", Handler())
        if native
        else ExistingPeer("grpc://127.0.0.1:0")
    )
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            writer, reader = client.do_exchange(
                flight.FlightDescriptor.for_command(b"large-batch"),
                options=flight.FlightCallOptions(timeout=5),
            )
            try:
                writer.begin(schema)
                writer.write_batch(batch)
                writer.done_writing()
                assert reader.read_all().equals(pa.Table.from_batches([batch]))
            finally:
                with contextlib.suppress(flight.FlightError):
                    writer.close()
    finally:
        server.shutdown()


@pytest.mark.parametrize("stage", ["prepare", "backend", "action"])
@pytest.mark.parametrize(
    "error_type",
    [
        flight.FlightUnavailableError,
        flight.FlightTimedOutError,
        flight.FlightCancelledError,
        flight.FlightUnauthenticatedError,
        flight.FlightUnauthorizedError,
        flight.FlightInternalError,
        flight.FlightServerError,
    ],
)
def test_native_ingress_preserves_backend_status_codes(stage, error_type):
    schema = pa.schema([("value", pa.int64())])

    class Handler:
        def authorize(self, headers):
            pass

        def action(self, kind, body):
            # Raise during iterator consumption, not just callback invocation.
            raise error_type("expected policy rejection")
            yield b"unreachable"

        def prepare_exchange(self, command, headers):
            if stage == "prepare":
                raise error_type("expected policy rejection")
            return "batches", None, self.execute

        def execute(self, exchange):
            exchange.begin(schema)
            raise error_type("expected policy rejection")

    server = _NativeFlightServer("127.0.0.1:0", Handler())
    writer = None
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            options = flight.FlightCallOptions(timeout=3)
            with pytest.raises(error_type, match="expected policy rejection"):
                if stage == "action":
                    list(client.do_action("policy", options=options))
                else:
                    writer, reader = client.do_exchange(
                        flight.FlightDescriptor.for_command(b"policy"), options=options
                    )
                    writer.begin(schema)
                    writer.done_writing()
                    list(reader)
    finally:
        if writer is not None:
            with contextlib.suppress(flight.FlightError):
                writer.close()
        server.shutdown()


def test_native_empty_batch_retains_its_control_metadata():
    schema = pa.schema([("value", pa.int64())])
    empty = pa.RecordBatch.from_pylist([], schema=schema)

    class Handler:
        def authorize(self, headers):
            pass

        def prepare_exchange(self, command, headers):
            return "batches", None, self.execute

        def execute(self, exchange):
            exchange.begin(schema)
            exchange.write_with_metadata(empty, b"source-admission")

    server = _NativeFlightServer("127.0.0.1:0", Handler())
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            writer, reader = client.do_exchange(
                flight.FlightDescriptor.for_command(b"empty-control"),
                options=flight.FlightCallOptions(timeout=3),
            )
            try:
                writer.begin(schema)
                writer.done_writing()
                chunks = list(reader)
                assert len(chunks) == 1
                assert chunks[0].data == empty
                assert bytes(chunks[0].app_metadata) == b"source-admission"
            finally:
                with contextlib.suppress(flight.FlightError):
                    writer.close()
    finally:
        server.shutdown()


def test_public_native_server_preserves_deployment_hook_and_read_all():
    schema = pa.schema([("value", pa.int64())])
    batch = pa.record_batch([[4, 5]], schema=schema)
    called = []

    class Server(ChowderFlightServer):
        def do_exchange(self, context, descriptor, reader, writer):
            assert context.native_cancellation
            called.append(bytes(descriptor.command))
            super().do_exchange(context, descriptor, reader, writer)

        def _do_parse(self, request, reader, writer, context):
            table = reader.read_all()
            assert table == pa.Table.from_batches([batch])
            writer.begin(table.schema)
            for result in table.to_batches():
                writer.write_batch(result)

    server = Server("grpc://127.0.0.1:0")
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            command = json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "parse"}).encode()
            writer, reader = client.do_exchange(
                flight.FlightDescriptor.for_command(command),
                options=flight.FlightCallOptions(timeout=5),
            )
            try:
                writer.begin(schema)
                writer.write_batch(batch)
                writer.done_writing()
                assert reader.read_all() == pa.Table.from_batches([batch])
                assert called == [command]
                assert server.exchange_counts == {"parse": 1}
            finally:
                with contextlib.suppress(flight.FlightError):
                    writer.close()
    finally:
        server.shutdown()


@pytest.mark.parametrize("fail", [False, True])
def test_native_batch_handler_schema_metadata_rows_and_trailers(fail):
    schema = pa.schema([("value", pa.int64())])
    batch = pa.record_batch([[1, 2]], schema=schema)

    class Handler:
        def authorize(self, headers):
            assert headers.get("chowder-account-key") == ["qualification"]

        def prepare_exchange(self, command, headers):
            return "batches", None, self.execute

        def execute(self, exchange):
            assert exchange.schema == schema
            data, metadata = exchange.read_chunk()
            assert data == batch and metadata == b"paired-input"
            with pytest.raises(StopIteration):
                exchange.read_chunk()
            exchange.begin(schema)
            exchange.write_metadata(b"semantic-progress")
            exchange.write_with_metadata(data, b"paired-output")
            if fail:
                raise RuntimeError("semantic backend failed")

    server = _NativeFlightServer("127.0.0.1:0", Handler())
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            writer, reader = client.do_exchange(
                flight.FlightDescriptor.for_command(b"batch-probe"),
                options=flight.FlightCallOptions(
                    timeout=5, headers=[(b"chowder-account-key", b"qualification")]
                ),
            )
            try:
                writer.begin(schema)
                writer.write_with_metadata(batch, b"paired-input")
                writer.done_writing()
                if fail:
                    # A terminal failure may legitimately preempt provisional
                    # queued rows; it must never become successful EOF.
                    with pytest.raises(flight.FlightError, match="semantic backend failed"):
                        list(reader)
                else:
                    chunks = list(reader)
                    assert bytes(chunks[0].app_metadata) == b"semantic-progress"
                    assert chunks[1].data == batch
                    assert bytes(chunks[1].app_metadata) == b"paired-output"
                    assert len(chunks) == 2
            finally:
                with contextlib.suppress(flight.FlightError):
                    writer.close()
    finally:
        server.shutdown()


def test_native_handler_uses_shared_request_validation_and_dispatch():
    schema = pa.schema([("value", pa.int64())])
    batch = pa.record_batch([[8, 9]], schema=schema)

    class Backend:
        _exchange_request = ChowderFlightServer._exchange_request
        _dispatch_exchange = ChowderFlightServer._dispatch_exchange
        do_exchange = ChowderFlightServer.do_exchange

        def __init__(self):
            self.exchange_counts = {}

        def _do_parse(self, request, reader, writer, context):
            assert not context.is_cancelled()
            writer.begin(reader.schema)
            for chunk in reader:
                writer.write_batch(chunk.data)

    def authorize(headers):
        assert headers.get("chowder-account-key") == ["qualification"]

    backend = Backend()
    server = _NativeFlightServer("127.0.0.1:0", NativeHandler(backend, authorize))
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            options = flight.FlightCallOptions(
                timeout=5, headers=[(b"chowder-account-key", b"qualification")]
            )
            writer, reader = client.do_exchange(
                flight.FlightDescriptor.for_command(
                    json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "parse"}).encode()
                ),
                options=options,
            )
            try:
                writer.begin(schema)
                writer.write_batch(batch)
                writer.done_writing()
                assert reader.read_all().to_batches() == [batch]
            finally:
                writer.close()
    finally:
        server.shutdown()
    assert backend.exchange_counts == {"parse": 1}


def test_shutdown_waits_for_cancelled_backend_not_just_rpc_completion():
    started, cancelled, release, closed = (threading.Event() for _ in range(4))

    class Handler:
        def authorize(self, headers):
            assert headers.get("chowder-account-key") == ["qualification"]

        def prepare_exchange(self, command, headers):
            return "batches", None, self.execute

        def execute(self, exchange):
            started.set()
            while not exchange.is_cancelled():
                if release.wait(0.01):
                    return
            cancelled.set()
            assert release.wait(5), "test did not release its backend"

    server = _NativeFlightServer("127.0.0.1:0", Handler())

    def shutdown():
        server.shutdown()
        closed.set()

    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            writer, reader = client.do_exchange(
                flight.FlightDescriptor.for_command(b"retirement"),
                options=flight.FlightCallOptions(
                    timeout=5, headers=[(b"chowder-account-key", b"qualification")]
                ),
            )
            try:
                writer.begin(pa.schema([("value", pa.int64())]))
                assert started.wait(2)
                reader.cancel()
                assert cancelled.wait(2)
                with ThreadPoolExecutor(max_workers=1) as pool:
                    stopping = pool.submit(shutdown)
                    try:
                        assert not closed.wait(0.2), "shutdown abandoned a running backend"
                    finally:
                        release.set()
                    stopping.result(timeout=5)
                assert closed.is_set()
            finally:
                release.set()
                with contextlib.suppress(flight.FlightError):
                    writer.close()
    finally:
        release.set()
        server.shutdown()


def test_an_authorizer_identifies_each_exchange_caller():
    from chowder.serving import SecurityConfig

    schema = pa.schema([("value", pa.int64())])
    batch = pa.record_batch([[1]], schema=schema)
    customers = {"alice-token": "alice", "bob-token": "bob"}
    calls = []

    def authorizer(headers):
        values = headers.get("chowder-account-key") or []
        calls.append(values)
        if len(values) != 1 or values[0] not in customers:
            raise flight.FlightUnauthenticatedError("unknown customer token")
        return {"customer": customers[values[0]]}

    server = ChowderFlightServer(
        "grpc://127.0.0.1:0", security=SecurityConfig(authorizer=authorizer)
    )
    seen = []

    def parse(request, reader, writer, context):
        seen.append(context.principal)
        writer.begin(reader.schema)
        for chunk in reader:
            writer.write_batch(chunk.data)

    server._do_parse = parse
    command = json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "parse"}).encode()
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            for token in ("alice-token", "bob-token"):
                options = flight.FlightCallOptions(
                    timeout=5, headers=[(b"chowder-account-key", token.encode())]
                )
                writer, reader = client.do_exchange(
                    flight.FlightDescriptor.for_command(command), options=options
                )
                try:
                    writer.begin(schema)
                    writer.write_batch(batch)
                    writer.done_writing()
                    assert reader.read_all().to_batches() == [batch]
                finally:
                    writer.close()
            refused = flight.FlightCallOptions(
                timeout=5, headers=[(b"chowder-account-key", b"mallory")]
            )
            with pytest.raises(flight.FlightUnauthenticatedError):
                list(client.do_action(flight.Action("server_capabilities", b""), refused))
    finally:
        server.shutdown()
    assert seen == [{"customer": "alice"}, {"customer": "bob"}]
    # Once per request: an authorizer that consumes or reserves is never run twice.
    assert calls == [["alice-token"], ["bob-token"], ["mallory"]]


def test_media_on_a_lease_acts_for_the_caller_who_requested_it():
    from chowder.engine._data_lease import SESSION_LEASE_HEADER, SessionLeases

    leases = SessionLeases()

    class Writer:
        def __init__(self):
            self.messages = []

        def write_metadata(self, message):
            self.messages.append(json.loads(message))

    class Exchange:
        def is_cancelled(self):
            return False

        def revoke(self, reason):
            pass

    server = ChowderFlightServer("grpc://127.0.0.1:0", data_leases=leases)
    try:
        writer, contexts = Writer(), []

        def stop():
            if not contexts and writer.messages:
                headers = {SESSION_LEASE_HEADER: [writer.messages[0]["token"]]}
                contexts.append(server._media_call_context(Exchange(), headers))
            return bool(contexts)

        leases.serve(writer, stop, {"customer": "alice"})
        assert contexts[0].principal == {"customer": "alice"}
    finally:
        server.shutdown()


def test_an_authorizer_replaces_the_account_key():
    from chowder.serving import SecurityConfig

    with pytest.raises(ValueError, match="either an account key token or an authorizer"):
        SecurityConfig(token="shared", authorizer=lambda headers: None)
    # An authorizer authenticates a non-loopback bind just as a token does, and
    # like a token its bearers must not cross the network in cleartext.
    SecurityConfig(authorizer=lambda headers: None).require_safe_bind("grpc+tls://0.0.0.0:8815")
    with pytest.raises(ValueError, match="non-TLS"):
        SecurityConfig(authorizer=lambda headers: None).require_safe_bind("grpc://0.0.0.0:8815")
    with pytest.raises(ValueError, match="without authentication"):
        SecurityConfig().require_safe_bind("grpc+tls://0.0.0.0:8815")


def test_completed_requests_release_their_principals_while_serving():
    import gc
    import weakref

    from chowder.serving import SecurityConfig

    class Principal:
        pass

    issued = []

    def authorizer(headers):
        principal = Principal()
        issued.append(weakref.ref(principal))
        return principal

    schema = pa.schema([("value", pa.int64())])
    batch = pa.record_batch([[1]], schema=schema)
    server = ChowderFlightServer(
        "grpc://127.0.0.1:0", security=SecurityConfig(authorizer=authorizer)
    )

    def parse(request, reader, writer, context):
        writer.begin(reader.schema)
        for chunk in reader:
            writer.write_batch(chunk.data)

    server._do_parse = parse
    options = flight.FlightCallOptions(timeout=5, headers=[(b"chowder-account-key", b"any")])
    command = json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "parse"}).encode()
    try:
        with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
            for _ in range(50):
                list(client.do_action(flight.Action("server_capabilities", b""), options))
            for _ in range(5):
                writer, reader = client.do_exchange(
                    flight.FlightDescriptor.for_command(command), options=options
                )
                try:
                    writer.begin(schema)
                    writer.write_batch(batch)
                    writer.done_writing()
                    assert reader.read_all().to_batches() == [batch]
                finally:
                    writer.close()
        gc.collect()
        # Still serving: nothing waits for shutdown to release a finished request.
        assert len(issued) == 55
        assert [ref for ref in issued if ref() is not None] == []
    finally:
        server.shutdown()
