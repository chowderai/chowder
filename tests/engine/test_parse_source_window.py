"""Negotiated parse upload admission over the real Flight server and shared readers."""

import io
import json
import queue
import threading
from pathlib import Path

import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder.engine._flight import build_flight_server
from chowder.engine._parse_stream import CHUNKED_INPUT_SCHEMA as PARSE_INPUT_SCHEMA
from chowder.serving import SecurityConfig
from PIL import Image


def png(index):
    output = io.BytesIO()
    Image.new("RGB", (index + 1, 2), (30, 40, 50)).save(output, format="PNG")
    return output.getvalue()


@pytest.mark.parametrize("kind", ["audio", "video"])
def test_blob_parse_rejects_media_before_consuming_upload(kind):
    from chowder.engine._flight import ChowderFlightServer
    from chowder.engine._parse_stream import serve_parse_stream
    from chowder.reader_config import ReaderConfig

    class UntouchedTransport:
        def __getattr__(self, name):
            pytest.fail(f"rejected media parse touched transport: {name}")

    instance = object.__new__(ChowderFlightServer)
    instance._reader_config = ReaderConfig(source_concurrency=2)
    with pytest.raises(ValueError, match=f"source kind '{kind}' is not supported"):
        serve_parse_stream(
            instance,
            {
                "source_window_v": 1,
                "source_chunks_v": 1,
                "source_concurrency": 1,
                "kind": kind,
            },
            UntouchedTransport(),
            UntouchedTransport(),
        )


def _with_test_image_parse(instance):
    """The parse exchange's admission protocol is kind-agnostic, and images are its cheapest
    vehicle. Servers parse only documents (clients read images themselves), so this test server
    alone also parses images."""
    from chowder.arrow._producer import image
    from chowder.arrow.image_schema import IMAGE_SCHEMA

    parse_schema, parse_pages = instance._parse_schema, instance._parse_pages

    def schema(kind, columns):
        if kind != "image":
            return parse_schema(kind, columns)
        return pa.schema([IMAGE_SCHEMA.field(c) for c in columns or IMAGE_SCHEMA.names])

    def pages(kind, blobs, *, columns, limit, filters=None, reader_config=None):
        if kind != "image":
            return parse_pages(
                kind,
                blobs,
                columns=columns,
                limit=limit,
                filters=filters,
                reader_config=reader_config,
            )
        return image.iter_image_batches_from_blobs(
            blobs,
            columns=columns,
            limit=limit,
            filters=filters,
            _reader_config=reader_config if reader_config is not None else instance._reader_config,
        )

    instance._parse_schema, instance._parse_pages = schema, pages
    return instance


def _stub_documents(monkeypatch, tmp_path, count):
    """`count` distinct small PDFs, parsed by the stub pipeline; returns (glob, pages per PDF)."""
    from chowder.arrow._producer import document

    from tests.engine.test_engine_df import _PDF_10P, _mini_parse_pipeline, _page_count

    monkeypatch.setattr(document, "get_pipeline", lambda **kwargs: _mini_parse_pipeline({}))
    payload = Path(_PDF_10P).read_bytes()
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    for index in range(count):
        (docs / f"{index}.pdf").write_bytes(payload + f"\n% source-{index}\n".encode())
    return f"{docs}/*.pdf", _page_count(_PDF_10P)


@pytest.fixture
def server():
    instance = _with_test_image_parse(
        build_flight_server(
            "grpc://127.0.0.1:0",
            security=SecurityConfig(),
            reader_config={"source_concurrency": 2},
        )
    )
    assert "parse_source_window" in instance._server_capabilities()["features"]
    thread = threading.Thread(target=instance.serve, daemon=True)
    thread.start()
    try:
        yield instance
    finally:
        instance.shutdown()
        thread.join(timeout=5)
        assert not thread.is_alive()


def command(**kwargs):
    return flight.FlightDescriptor.for_command(
        json.dumps(
            {
                "v": FLIGHT_WIRE_VERSION,
                "fn": "parse",
                "kind": "image",
                "source_window_v": 1,
                "source_chunks_v": 1,
                "source_concurrency": 4,
                "columns": ["source", "width"],
                **kwargs,
            }
        ).encode()
    )


def upload(writer, index):
    payload = png(index)
    writer.write_batch(
        pa.record_batch(
            [[f"{index}.png"], [payload], [len(payload)], [0]],
            schema=PARSE_INPUT_SCHEMA,
        )
    )


@pytest.mark.parametrize("count", [0, 1, 8])
def test_negotiated_parse_is_demand_driven_and_ends_at_the_senders_eof(server, count):
    """No source is read before its grant, and the stream ends when the sender half-closes
    after its last source: a grant after it finds the end (no count is ever declared). Each
    admitted slot grants on its own, so at most the window (2) of grants passes the end."""
    with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
        writer, reader = client.do_exchange(command())
        writer.begin(PARSE_INPUT_SCHEMA)
        if not count:
            writer.done_writing()
        grants = []
        rows = []
        for chunk in reader:
            if chunk.app_metadata:
                assert chunk.data.num_rows == 0
                grant = json.loads(bytes(chunk.app_metadata))
                assert grant == {
                    "type": "parse_source",
                    "v": 1,
                    "index": len(grants),
                    "max_file_bytes": 500 * 1024 * 1024,
                }
                grants.append(grant["index"])
                if grant["index"] < count:
                    upload(writer, grant["index"])
                    if grant["index"] == count - 1:
                        writer.done_writing()
            else:
                rows.extend(chunk.data.to_pylist())
        assert grants == list(range(len(grants)))
        assert count < len(grants) <= count + 2
        assert sorted(rows, key=lambda row: row["width"]) == [
            {"source": f"{index}.png", "width": index + 1} for index in range(count)
        ]


def test_each_admitted_slot_has_its_own_grant_in_flight(server):
    """A window of sources is granted before any arrives: sources travel together instead of
    one network round trip apart. The window (the server's 2) still bounds grants in flight."""
    with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
        writer, reader = client.do_exchange(command())
        writer.begin(PARSE_INPUT_SCHEMA)
        chunks = iter(reader)
        grants = [json.loads(bytes(next(chunks).app_metadata))["index"] for _ in range(2)]
        assert grants == [0, 1]
        # Nothing was uploaded, so no slot is free for a third grant.
        upload(writer, 0)
        upload(writer, 1)
        writer.done_writing()
        rows, later = [], []
        for chunk in chunks:
            if chunk.app_metadata:
                later.append(json.loads(bytes(chunk.app_metadata))["index"])
            else:
                rows.extend(chunk.data.to_pylist())
        assert later and later == list(range(2, 2 + len(later))) and len(later) <= 2
        assert sorted(row["width"] for row in rows) == [1, 2]


def test_a_parse_stopped_with_a_grant_outstanding_reads_the_upload_to_its_end():
    """A LIMIT can be met while a later source's grant is still outstanding (the reader pulls
    ahead), so the sender may still be uploading when the parse stops. The server must not
    complete the exchange until the sender, told to stop, has ended its upload: completing with
    client data still arriving resets the call, and the sender's client then discards the
    response it had not read yet (the rows). Deterministic: the parse returns with grant 1
    outstanding, and the sender ends its upload only on parse_upload_stop."""
    from chowder.engine._parse_stream import INPUT_SCHEMA, serve_parse_stream
    from chowder.reader_config import ReaderConfig

    granted_ahead = threading.Event()
    uploads: queue.Queue = queue.Queue()
    read_to_end = threading.Event()

    class Sender:
        """The client: uploads each granted source, half-closes on parse_upload_stop."""

        def begin(self, schema):
            pass

        def write_batch(self, batch):
            pass

        def write_with_metadata(self, batch, metadata):
            message = json.loads(metadata)
            if message["type"] == "parse_source":
                index = message["index"]
                uploads.put(pa.record_batch([[f"{index}.png"], [b"x"], [1]], schema=INPUT_SCHEMA))
                if index == 1:
                    granted_ahead.set()
            elif message["type"] == "parse_upload_stop":
                uploads.put(None)

        def read_source(self, max_bytes):
            batch = uploads.get(timeout=10)
            if batch is None:
                read_to_end.set()
                raise StopIteration
            return batch

    def pages(kind, blobs, *, columns, limit, filters=None, reader_config=None):
        first = next(blobs)
        ahead = next(blobs)
        # The pull-ahead: its grant goes out, and the parse meets its LIMIT without waiting
        # for that source's upload.
        threading.Thread(target=ahead.receive, daemon=True).start()
        assert first.receive() is not None
        assert granted_ahead.wait(timeout=10)
        yield pa.record_batch([["0.png"]], names=["source"])

    server = type(
        "Server",
        (),
        {
            "_reader_config": ReaderConfig(source_concurrency=2),
            "_parse_schema": staticmethod(
                lambda kind, columns: pa.schema([("source", pa.string())])
            ),
            "_parse_pages": staticmethod(pages),
        },
    )()
    sender = Sender()
    serve_parse_stream(
        server,
        {"source_window_v": 1, "source_chunks_v": 1, "source_concurrency": 2, "limit": 1},
        sender,
        sender,
    )
    assert read_to_end.is_set(), "the exchange completed while the sender was still uploading"


def test_a_parse_stopped_after_its_upload_reader_left_still_waits_for_the_sender(monkeypatch):
    """Review of the drain: after ``stopped`` is set, the upload reader may exit (setting
    upload_done) before cleanup decides whether to ask the sender to stop. The decision must
    follow the sender's state, not the reader's: force the reader to finish first, and the
    exchange must still wait for the sender's upload to end."""
    import threading as real_threading
    import types

    from chowder.engine import _parse_stream

    created: list[real_threading.Event] = []

    class OrderedEvent(real_threading.Event):
        """The function's first Event is ``stopped``, its second ``upload_done``: setting
        ``stopped`` waits until the upload reader has left."""

        def __init__(self) -> None:
            super().__init__()
            created.append(self)

        def set(self) -> None:
            super().set()
            if len(created) >= 2 and self is created[0]:
                created[1].wait(timeout=5)

    shim = types.ModuleType("threading")
    shim.__dict__.update(real_threading.__dict__)
    shim.Event = OrderedEvent
    monkeypatch.setattr(_parse_stream, "threading", shim)
    test_a_parse_stopped_with_a_grant_outstanding_reads_the_upload_to_its_end()
    assert len(created) >= 2 and created[1].is_set(), "the upload reader had not left first"


def test_a_rejected_upload_is_reported_without_waiting_for_the_upload_to_end():
    """Review of the drain: when the upload reader rejects malformed input, no
    parse_upload_stop is sent, so the sender won't half-close on its own. The server must report
    the rejection rather than wait for an upload end that never comes."""
    from chowder.engine._parse_stream import serve_parse_stream
    from chowder.reader_config import ReaderConfig

    uploads: queue.Queue = queue.Queue()

    class Sender:
        """The client: answers the first grant with a malformed batch, then waits for a reply."""

        def begin(self, schema):
            pass

        def write_batch(self, batch):
            pass

        def write_with_metadata(self, batch, metadata):
            if json.loads(metadata)["type"] == "parse_source":
                uploads.put(pa.record_batch([[1]], names=["not_a_source"]))

        def read_source(self, max_bytes):
            return uploads.get()  # never ends by itself: only a stop would half-close it

    def pages(kind, blobs, *, columns, limit, filters=None, reader_config=None):
        next(blobs).receive()
        yield pa.record_batch([["0.png"]], names=["source"])

    server = type(
        "Server",
        (),
        {
            "_reader_config": ReaderConfig(source_concurrency=1),
            "_parse_schema": staticmethod(
                lambda kind, columns: pa.schema([("source", pa.string())])
            ),
            "_parse_pages": staticmethod(pages),
        },
    )()
    sender = Sender()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            serve_parse_stream(
                server,
                {"source_window_v": 1, "source_chunks_v": 1, "source_concurrency": 1, "limit": 1},
                sender,
                sender,
            )
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive(), "a rejected upload hung waiting for the upload to end"
    assert errors, "the malformed upload must be rejected"


@pytest.mark.parametrize("limit", [0, 1])
def test_negotiated_parse_limit_stops_without_draining_parked_upload_reader(server, limit):
    with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
        writer, reader = client.do_exchange(command(limit=limit, source_concurrency=1))
        writer.begin(PARSE_INPUT_SCHEMA)
        grants = []
        rows = []
        half_closed = False
        for chunk in reader:
            if chunk.app_metadata:
                grant = json.loads(bytes(chunk.app_metadata))
                if grant["type"] == "parse_upload_stop":
                    assert not half_closed
                    writer.done_writing()
                    half_closed = True
                    continue
                assert grant["index"] == len(grants)
                grants.append(grant["index"])
                upload(writer, grant["index"])
            else:
                rows.extend(chunk.data.to_pylist())
        assert len(rows) == limit
        assert len(grants) <= (0 if limit == 0 else 3)
        # No unrequested files are sent. The server can explicitly stop upload
        # when its downstream limit retires processing before source exhaustion.
        if not half_closed:
            writer.done_writing()


@pytest.mark.parametrize("fault", ["two_rows", "null"])
def test_negotiated_parse_rejects_invalid_or_incomplete_upload(server, fault):
    with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
        writer, reader = client.do_exchange(command())
        writer.begin(PARSE_INPUT_SCHEMA)
        grant = reader.read_chunk()
        assert json.loads(bytes(grant.app_metadata))["index"] == 0
        if fault == "two_rows":
            writer.write_batch(
                pa.record_batch(
                    [["a", "b"], [png(0), png(1)], [len(png(0)), len(png(1))], [0, 0]],
                    schema=PARSE_INPUT_SCHEMA,
                )
            )
        else:
            writer.write_batch(
                pa.record_batch([["a"], [None], [0], [0]], schema=PARSE_INPUT_SCHEMA)
            )
        writer.done_writing()
        with pytest.raises(pa.ArrowInvalid):
            list(reader)


def test_final_payload_can_stream_rows_but_success_waits_for_upload_eof(server):
    grants = queue.Queue()
    rows_received = threading.Event()
    completed = threading.Event()
    errors = []
    rows = []
    with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
        writer, reader = client.do_exchange(command(), options=flight.FlightCallOptions(timeout=5))
        writer.begin(PARSE_INPUT_SCHEMA)

        def receive():
            try:
                for chunk in reader:
                    if chunk.app_metadata:
                        grants.put(json.loads(bytes(chunk.app_metadata))["index"], timeout=1)
                    else:
                        rows.extend(chunk.data.to_pylist())
                        rows_received.set()
            except BaseException as error:
                errors.append(error)
            finally:
                completed.set()

        receiver = threading.Thread(target=receive, daemon=True)
        receiver.start()
        try:
            assert grants.get(timeout=2) == 0
            upload(writer, 0)
            assert rows_received.wait(2), "output waited for upload EOF instead of streaming"
            assert not completed.wait(0.1), "last payload was mistaken for successful EOF"
        finally:
            writer.done_writing()
            receiver.join(timeout=5)
        assert not receiver.is_alive()
        assert not errors
        assert rows == [{"source": "0.png", "width": 1}]


def test_blocked_second_upload_does_not_hold_first_result_and_flight_owners_stay_single(
    server, monkeypatch
):
    """Exercise the blocked-input case across transport, not just the image mapper."""
    read_threads = set()
    write_threads = set()
    original = server._do_parse

    class Reader:
        def __init__(self, inner):
            self.inner = inner

        def read_chunk(self):
            read_threads.add(threading.get_ident())
            return self.inner.read_chunk()

        def read_source(self, max_bytes):
            read_threads.add(threading.get_ident())
            return self.inner.read_source(max_bytes)

    class Writer:
        def __init__(self, inner):
            self.inner = inner

        def begin(self, schema):
            write_threads.add(threading.get_ident())
            self.inner.begin(schema)

        def write_batch(self, batch):
            write_threads.add(threading.get_ident())
            self.inner.write_batch(batch)

        def write_with_metadata(self, batch, metadata):
            write_threads.add(threading.get_ident())
            self.inner.write_with_metadata(batch, metadata)

    monkeypatch.setattr(
        server,
        "_do_parse",
        lambda req, reader, writer, context: original(req, Reader(reader), Writer(writer), context),
    )
    pending = queue.Queue()
    release_second = threading.Event()
    stop = threading.Event()
    ready = threading.Event()
    errors = []
    rows = []
    with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
        writer, reader = client.do_exchange(command(), options=flight.FlightCallOptions(timeout=5))

        def send():
            try:
                writer.begin(PARSE_INPUT_SCHEMA)
                ready.set()
                for _ in range(4):
                    while True:
                        if stop.is_set():
                            return
                        try:
                            index = pending.get(timeout=0.05)
                            break
                        except queue.Empty:
                            pass
                    if index == 1:
                        assert release_second.wait(3), "first result waited for second source input"
                    upload(writer, index)
                writer.done_writing()
            except BaseException as error:
                errors.append(error)

        sender = threading.Thread(target=send, daemon=True)
        sender.start()
        try:
            assert ready.wait(2)
            for chunk in reader:
                if chunk.app_metadata:
                    pending.put(json.loads(bytes(chunk.app_metadata))["index"], timeout=1)
                else:
                    if not rows:
                        assert chunk.data.column("source").to_pylist() == ["0.png"]
                        release_second.set()
                    rows.extend(chunk.data.to_pylist())
        finally:
            release_second.set()
            stop.set()
            sender.join(timeout=5)
        assert not sender.is_alive()
        assert not errors
    assert len(rows) == 4
    assert len(read_threads) == len(write_threads) == 1
    assert read_threads.isdisjoint(write_threads)


def test_processing_failure_stops_a_granted_but_stalled_upload_and_recovers(server, monkeypatch):
    """Failure must wake the client before the server joins its borrowed reader."""
    from chowder import _native

    second_granted = threading.Event()
    original_probe = _native.probe_images

    def fail_after_next_admission(*args, **kwargs):
        assert second_granted.wait(2), "reader did not replenish the source window"
        raise RuntimeError("injected image processing failure")

    monkeypatch.setattr(_native, "probe_images", fail_after_next_admission)
    with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
        writer, reader = client.do_exchange(command(), options=flight.FlightCallOptions(timeout=5))
        writer.begin(PARSE_INPUT_SCHEMA)
        grants = []
        stopped = False
        with pytest.raises(flight.FlightServerError, match="injected image processing failure"):
            for chunk in reader:
                assert chunk.app_metadata, "failing processing unexpectedly published a row"
                control = json.loads(bytes(chunk.app_metadata))
                if control["type"] == "parse_upload_stop":
                    assert not stopped
                    stopped = True
                    writer.done_writing()
                else:
                    assert control["index"] == len(grants)
                    grants.append(control["index"])
                    if control["index"] == 0:
                        upload(writer, 0)
                    elif control["index"] == 1:
                        # The native server reader now waits for this payload.
                        # Do not send it: processing failure must interrupt upload.
                        second_granted.set()
                    else:
                        pytest.fail("admitted another source while upload was stalled")
        assert stopped and grants == [0, 1]
        monkeypatch.setattr(_native, "probe_images", original_probe)
        writer, reader = client.do_exchange(command(), options=flight.FlightCallOptions(timeout=5))
        writer.begin(PARSE_INPUT_SCHEMA)
        rows = []
        for chunk in reader:
            if chunk.app_metadata:
                control = json.loads(bytes(chunk.app_metadata))
                assert control["type"] == "parse_source"
                if control["index"] == 0:
                    upload(writer, 0)
                    writer.done_writing()
            else:
                rows.extend(chunk.data.to_pylist())
        assert rows == [{"source": "0.png", "width": 1}]


@pytest.mark.parametrize("limit", [None, 0, 1])
def test_native_engine_negotiates_source_demand_and_preserves_sql_order(
    server, tmp_path, monkeypatch, limit
):
    import chowder

    requests = []
    original = server._do_parse

    def observe(req, reader, writer, context):
        requests.append(req)
        return original(req, reader, writer, context)

    monkeypatch.setattr(server, "_do_parse", observe)
    glob, pages = _stub_documents(monkeypatch, tmp_path, 3)
    with chowder.Engine(
        location=f"grpc://127.0.0.1:{server.port}",
        cache_dir=str(tmp_path / "cache"),
        reader_config={"source_concurrency": 1},
    ) as engine:
        sql = (
            f"SELECT source, page_number, content FROM read_documents('{glob}') "
            "ORDER BY source DESC, page_number"
        )
        if limit is not None:
            sql += f" LIMIT {limit}"
        rows = [
            (r["source"].rsplit("/", 1)[-1], r["page_number"])
            for r in engine.sql(sql).to_arrow_table().to_pylist()
        ]
    expected = [(f"{i}.pdf", page) for i in (2, 1, 0) for page in range(1, pages + 1)]
    assert rows == expected[:limit]
    if limit != 0:
        assert requests and all(request["source_window_v"] == 1 for request in requests)
        assert all(request["source_concurrency"] == 1 for request in requests)


@pytest.mark.parametrize("kind,extension", [("documents", "pdf")])
@pytest.mark.parametrize("negotiation_failed", [False, True])
def test_native_client_rejects_unbounded_peer_before_parse_exchange(
    server, tmp_path, monkeypatch, kind, extension, negotiation_failed
):
    import chowder

    capabilities = server._server_capabilities()
    capabilities["features"].remove("parse_source_window")

    def discover():
        if negotiation_failed:
            raise flight.FlightUnauthenticatedError("test capability authentication failure")
        return capabilities

    monkeypatch.setattr(server, "_server_capabilities", discover)
    requests = []
    original = server._do_parse

    def parse(req, reader, writer, context):
        requests.append(req)
        return original(req, reader, writer, context)

    monkeypatch.setattr(server, "_do_parse", parse)
    path = tmp_path / f"source.{extension}"
    # Rejection must precede parsing, so the PDF intentionally is not decodable.
    path.write_bytes(b"not a PDF")
    with chowder.Engine(
        location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
    ) as engine:
        expected = r"parse_source_window.*upgrade the remote Chowder server"
        if negotiation_failed:
            expected = "test capability authentication failure"
        with pytest.raises(chowder.SQLExecutionError, match=expected):
            engine.sql(f"SELECT * FROM read_{kind}('{path}')").to_arrow_table()
        assert engine.sql("SELECT 1 AS recovered").to_arrow_table().to_pylist() == [
            {"recovered": 1}
        ]
    assert requests == [], "an unsupported peer must never receive a parse exchange"


@pytest.mark.parametrize("kind,extension", [("documents", "pdf")])
def test_legacy_capabilities_never_allow_unbounded_uploads(
    server, tmp_path, monkeypatch, kind, extension
):
    import chowder

    attempts = []

    def discover():
        attempts.append(1)
        raise NotImplementedError("legacy peer has no capabilities action")

    monkeypatch.setattr(server, "_server_capabilities", discover)
    monkeypatch.setattr(server, "_do_parse", lambda *args: pytest.fail("legacy upload"))
    with chowder.Engine(
        location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
    ) as engine:
        for _ in range(3):
            expected = "legacy peer has no capabilities action"
            with pytest.raises(chowder.SQLExecutionError, match=expected):
                engine.sql(
                    f"SELECT * FROM read_{kind}('{tmp_path}/*.{extension}')"
                ).to_arrow_table()
    # Complete-source documents require fresh result-version metadata through the
    # session transport on each query.
    assert len(attempts) == 3


@pytest.mark.parametrize("kind,extension", [("documents", "pdf")])
def test_native_client_retries_unavailable_capabilities_on_same_engine(
    server, tmp_path, monkeypatch, kind, extension
):
    import chowder

    # The server's own Unavailable is its answer, raised at once (never waited for); the
    # bound only keeps a regression from waiting long.
    monkeypatch.setenv("CHOWDER_FLIGHT_READY_TIMEOUT_S", "1")
    original = server._server_capabilities
    unavailable = True
    attempts = []

    def discover():
        attempts.append(unavailable)
        if unavailable:
            raise flight.FlightUnavailableError("temporary discovery outage")
        return original()

    monkeypatch.setattr(server, "_server_capabilities", discover)
    # Empty globs test the complete negotiation/exchange lifecycle without model work.
    query = f"SELECT * FROM read_{kind}('{tmp_path}/*.{extension}')"
    with chowder.Engine(
        location=f"grpc://127.0.0.1:{server.port}",
        progress=False,
        cache_dir=str(tmp_path / "cache"),
    ) as engine:
        with pytest.raises(chowder.SQLExecutionError, match="temporary discovery outage"):
            engine.sql(query).to_arrow_table()
        unavailable = False
        assert engine.sql(query).to_arrow_table().num_rows == 0
        successful = len(attempts)
        assert engine.sql(query).to_arrow_table().num_rows == 0
        assert len(attempts) == successful + 1, "document result metadata was not refreshed"
    assert True in attempts and False in attempts


@pytest.mark.parametrize(
    "grant",
    [
        {"type": "parse_source", "v": True, "index": 0},
        {"type": "parse_source", "v": 1, "index": 1},
        {"type": "parse_source", "v": 1, "index": -1},
        {"type": "parse_source", "v": 1, "index": True},
        {"type": "unknown", "v": 1, "index": 0},
    ],
)
def test_native_client_rejects_malformed_source_grants_and_recovers(
    server, tmp_path, monkeypatch, grant
):
    import chowder

    glob, pages = _stub_documents(monkeypatch, tmp_path, 1)
    original = server._do_parse

    def malformed(req, reader, writer, context):
        schema = server._parse_schema(req["kind"], req["columns"])
        writer.begin(schema)
        writer.write_with_metadata(
            pa.RecordBatch.from_pylist([], schema=schema), json.dumps(grant).encode()
        )

    monkeypatch.setattr(server, "_do_parse", malformed)
    with chowder.Engine(
        location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
    ) as engine:
        # `content` needs the parse; page numbers alone come from the page tree.
        sql = f"SELECT page_number, content FROM read_documents('{glob}')"
        with pytest.raises(chowder.SQLExecutionError, match="parse source demand"):
            engine.sql(sql).to_arrow_table()
        monkeypatch.setattr(server, "_do_parse", original)
        assert engine.sql(sql).to_arrow_table().num_rows == pages > 0


def test_native_client_half_closes_upload_on_server_stop_before_trailers(
    server, tmp_path, monkeypatch
):
    import chowder

    glob, pages = _stub_documents(monkeypatch, tmp_path, 4)
    upload_retired = threading.Event()
    original = server._do_parse

    def fail_after_stop(req, reader, writer, context):
        schema = server._parse_schema(req["kind"], req["columns"])
        empty = pa.RecordBatch.from_pylist([], schema=schema)
        writer.begin(schema)
        writer.write_with_metadata(
            empty,
            json.dumps(
                {
                    "type": "parse_source",
                    "v": 1,
                    "index": 0,
                    "max_file_bytes": 64 * 1024 * 1024,
                }
            ).encode(),
        )
        assert reader.read_chunk().data.num_rows >= 1
        writer.write_with_metadata(
            empty, json.dumps({"type": "parse_upload_stop", "v": 1}).encode()
        )
        # A client that only stops upon trailers deadlocks here: the upload must
        # terminate independently while its response stream is still being read.
        with pytest.raises(StopIteration):
            reader.read_chunk()
        upload_retired.set()
        raise RuntimeError("processing failed after upload stop")

    monkeypatch.setattr(server, "_do_parse", fail_after_stop)
    with chowder.Engine(
        location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
    ) as engine:
        # `content` needs the parse; page numbers alone come from the page tree.
        sql = f"SELECT page_number, content FROM read_documents('{glob}')"
        with pytest.raises(chowder.SQLExecutionError, match="processing failed after upload stop"):
            engine.sql(sql).to_arrow_table()
        assert upload_retired.is_set()
        monkeypatch.setattr(server, "_do_parse", original)
        assert engine.sql(sql).to_arrow_table().num_rows == 4 * pages > 0


@pytest.mark.parametrize(
    "size,payload,error",
    [
        (1, None, "payload"),
        (None, b"", "source identity"),
        (2, b"x", "before source completion"),
        (2048, b"x" * 2048, "chunk length or byte limit"),
    ],
)
def test_source_size_declaration_is_validated(server, monkeypatch, size, payload, error):
    monkeypatch.setenv("CHOWDER_MAX_FILE_MB", str(1024 / (1024 * 1024)))
    with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
        writer, reader = client.do_exchange(command(), options=flight.FlightCallOptions(timeout=5))
        writer.begin(PARSE_INPUT_SCHEMA)
        control = json.loads(bytes(reader.read_chunk().app_metadata))
        assert control["max_file_bytes"] == 1024
        writer.write_batch(
            pa.record_batch([["a.png"], [payload], [size], [0]], schema=PARSE_INPUT_SCHEMA)
        )
        writer.done_writing()
        with pytest.raises(pa.ArrowInvalid, match=error):
            list(reader)


def test_oversized_source_is_skipped_without_blocking_next_source(server, monkeypatch):
    monkeypatch.setenv("CHOWDER_MAX_FILE_MB", str(1024 / (1024 * 1024)))
    with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
        writer, reader = client.do_exchange(command(), options=flight.FlightCallOptions(timeout=5))
        writer.begin(PARSE_INPUT_SCHEMA)
        rows = []
        with pytest.warns(RuntimeWarning, match="skipping huge.png"):
            for chunk in reader:
                if chunk.app_metadata:
                    control = json.loads(bytes(chunk.app_metadata))
                    if control["index"] >= 2:
                        continue  # the grant that finds the stream ended
                    if control["index"] == 0:
                        writer.write_batch(
                            pa.record_batch(
                                [["huge.png"], [None], [2**40], [0]],
                                schema=PARSE_INPUT_SCHEMA,
                            )
                        )
                    else:
                        upload(writer, 1)
                        writer.done_writing()
                else:
                    rows.extend(chunk.data.to_pylist())
        assert rows == [{"source": "1.png", "width": 2}]


def test_native_client_does_not_upload_oversized_source(server, tmp_path, monkeypatch):
    import chowder

    glob, pages = _stub_documents(monkeypatch, tmp_path, 2)
    huge = tmp_path / "docs" / "0.pdf"
    monkeypatch.setenv("CHOWDER_MAX_FILE_MB", "1")
    with huge.open("r+b") as source:
        source.truncate(2**30)  # sparse: large source without a large fixture allocation
    with (
        chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
        ) as engine,
        pytest.warns(RuntimeWarning, match="skipping .*0.pdf"),
    ):
        rows = engine.sql(f"SELECT source, content FROM read_documents('{glob}')").to_arrow_table()
    assert rows.num_rows == pages > 0
    assert set(rows.column("source").to_pylist()) == {str(tmp_path / "docs" / "1.pdf")}


@pytest.mark.parametrize("cap", [None, True, 0, -1, 1.5, "1024", 2**64])
def test_native_client_rejects_invalid_grant_byte_limits(server, tmp_path, monkeypatch, cap):
    test_native_client_rejects_malformed_source_grants_and_recovers(
        server,
        tmp_path,
        monkeypatch,
        {"type": "parse_source", "v": 1, "index": 0, "max_file_bytes": cap},
    )


@pytest.mark.parametrize("window", [1, 2, 4])
@pytest.mark.parametrize("limit", [None, 2])
def test_negotiated_documents_keep_one_native_dag_and_page_budget(
    server, tmp_path, monkeypatch, window, limit
):
    from chowder.arrow._producer import document

    from tests.engine.test_engine_df import _PDF_10P, _mini_parse_pipeline, _page_count

    exploded = {}
    pipelines = []

    def pipeline(**kwargs):
        result = _mini_parse_pipeline(exploded)
        pipelines.append(result)
        return result

    monkeypatch.setattr(document, "get_pipeline", pipeline)
    payload = Path(_PDF_10P).read_bytes()
    for index in range(5):
        # Distinct valid inputs keep this a five-source cold parse, not a cache-hit test.
        (tmp_path / f"{index}.pdf").write_bytes(payload + f"\n% source-{index}\n".encode())
    # Exercise one multi-source parse exchange directly: every document of the stream
    # runs in one native DAG with its page budget, whatever the document window.
    with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
        request = command(
            kind="document",
            columns=["source", "page_number", "incomplete"],
            source_concurrency=window,
            **({"limit": limit} if limit is not None else {}),
        )
        writer, reader = client.do_exchange(request)
        writer.begin(PARSE_INPUT_SCHEMA)
        rows = []
        half_closed = False
        for chunk in reader:
            if chunk.app_metadata:
                control = json.loads(bytes(chunk.app_metadata))
                if control["type"] == "parse_upload_stop":
                    writer.done_writing()
                    half_closed = True
                    continue
                if control["type"] == "parse_source_done" or control["index"] >= 5:
                    continue  # a document's completion, or the grant that finds the end
                assert control["type"] == "parse_source"
                path = tmp_path / f"{control['index']}.pdf"
                data = path.read_bytes()
                writer.write_batch(
                    pa.record_batch(
                        [[str(path)], [data], [len(data)], [0]], schema=PARSE_INPUT_SCHEMA
                    )
                )
                if control["index"] == 4:
                    writer.done_writing()
                    half_closed = True
            else:
                rows.extend(chunk.data.to_pylist())
        if not half_closed:
            writer.done_writing()
    assert len(pipelines) == 1, "source concurrency must not multiply document pipelines"
    if limit is not None:
        assert len(rows) == sum(exploded.values()) == limit
        assert all(row["incomplete"] for row in rows)
    else:
        count = _page_count(_PDF_10P)
        assert len(rows) == sum(exploded.values()) == 5 * count
        for index in range(5):
            assert [
                row["page_number"]
                for row in rows
                if row["source"] == str(tmp_path / f"{index}.pdf")
            ] == list(range(1, count + 1))


def test_filtered_documents_retire_while_the_stream_runs(server, tmp_path, monkeypatch):
    """`WHERE page_number <= 1` never delivers a multi-page document's other pages. Each document
    must still be reported done once it retires from the pipeline, not only at the end of the
    exchange: the sender holds every unfinished document (and its cache staging) until then."""
    from chowder.arrow._producer import document

    from tests.engine.test_engine_df import _PDF_10P, _mini_parse_pipeline

    monkeypatch.setattr(document, "get_pipeline", lambda **kwargs: _mini_parse_pipeline({}))
    payload = Path(_PDF_10P).read_bytes()
    names = [str(tmp_path / f"{index}.pdf") for index in range(4)]
    for index, name in enumerate(names):
        Path(name).write_bytes(payload + f"\n% source-{index}\n".encode())
    events = []
    with flight.FlightClient(f"grpc://127.0.0.1:{server.port}") as client:
        request = command(
            kind="document",
            columns=["source", "page_number", "content"],  # content: parsed, not metadata-only
            source_concurrency=1,
            filters=[["page_number", "<=", 1]],
        )
        writer, reader = client.do_exchange(request)
        writer.begin(PARSE_INPUT_SCHEMA)
        half_closed = False
        for chunk in reader:
            if not chunk.app_metadata:
                events.extend(("page", row["source"]) for row in chunk.data.to_pylist())
                continue
            control = json.loads(bytes(chunk.app_metadata))
            if control["type"] == "parse_source_done":
                events.append(("done", control["source"]))
            elif control["type"] == "parse_upload_stop":
                writer.done_writing()
                half_closed = True
            elif control["index"] < len(names):
                data = Path(names[control["index"]]).read_bytes()
                writer.write_batch(
                    pa.record_batch(
                        [[names[control["index"]]], [data], [len(data)], [0]],
                        schema=PARSE_INPUT_SCHEMA,
                    )
                )
                if control["index"] == len(names) - 1:
                    writer.done_writing()
                    half_closed = True
        if not half_closed:
            writer.done_writing()
    assert sorted(events) == sorted([("page", n) for n in names] + [("done", n) for n in names])
    for name in names:
        assert events.index(("page", name)) < events.index(("done", name))
    # With one document admitted at a time, each retires before the one after next starts.
    for earlier, later in zip(names, names[2:], strict=False):
        assert events.index(("done", earlier)) < events.index(("page", later))


def test_a_document_that_fails_to_decompose_still_retires(monkeypatch):
    """A failure row precedes retirement, and the next source still gets its admission slot."""
    from chowder.arrow._producer import document
    from chowder.arrow._producer.shared import SourceDone
    from chowder.reader_config import ReaderConfig

    from tests.engine.test_engine_df import _PDF_10P, _mini_parse_pipeline

    monkeypatch.setattr(document, "get_pipeline", lambda **kwargs: _mini_parse_pipeline({}))
    items = list(
        document.iter_document_batches_from_blobs(
            [("bad.pdf", b"not a pdf"), ("good.pdf", Path(_PDF_10P).read_bytes())],
            columns=["source", "content"],
            filters=[("page_number", "<=", 1)],
            _cache_results=False,
            _source_done=True,
            _reader_config=ReaderConfig(source_concurrency=1),
        )
    )
    done = [item.source for item in items if isinstance(item, SourceDone)]
    rows = [r["source"] for i in items if not isinstance(i, SourceDone) for r in i.to_pylist()]
    assert sorted(done) == ["bad.pdf", "good.pdf"]
    assert rows == ["bad.pdf", "good.pdf"]
    bad_batch = next(i for i in items if not isinstance(i, SourceDone))
    assert bad_batch.to_pylist() == [{"source": "bad.pdf", "content": ""}]
    assert items.index(bad_batch) < next(
        j for j, i in enumerate(items) if isinstance(i, SourceDone) and i.source == "bad.pdf"
    )
