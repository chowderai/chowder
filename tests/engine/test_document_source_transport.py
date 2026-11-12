"""Prepared client-owned sources use the existing native parse exchange."""

import contextlib
import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import chowder
import pyarrow as pa
import pytest
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder.arrow._producer.shared import SourceDone
from chowder.arrow.schema import PAGE_SCHEMA
from chowder.engine._flight import build_flight_server
from chowder.engine._parse_stream import INPUT_SCHEMA
from chowder.serving import SecurityConfig


def _arrivals(sources):
    """``(name, bytes)`` of a served parse's demanded sources, received one after another."""
    from chowder.arrow._producer.shared import _arrived

    for source in sources:
        blob = _arrived(source)
        if blob is not None:
            yield blob.name, blob.read()


@pytest.mark.parametrize("readiness", [False, True])
def test_standalone_connection_close_wakes_capability_wait_and_rejects_reuse(readiness):
    from chowder._native import _NativeFlightConnection

    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    entered, release = threading.Event(), threading.Event()
    original = server.do_action

    def stalled(context, action):
        if action.type == "server_capabilities":
            entered.set()
            assert release.wait(10)
        yield from original(context, action)

    server.do_action = stalled
    worker = threading.Thread(target=server.serve, daemon=True)
    worker.start()
    connection = _NativeFlightConnection(f"grpc://127.0.0.1:{server.port}")
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = (
                pool.submit(connection.wait_ready, 10)
                if readiness
                else pool.submit(connection.capabilities)
            )
            try:
                assert entered.wait(5)
                pool.submit(connection.close).result(timeout=3)
                with pytest.raises(RuntimeError, match="connection closed"):
                    pending.result(timeout=3)
                connection.close()
                with pytest.raises(RuntimeError, match="connection closed"):
                    connection.capabilities()
            finally:
                release.set()
    finally:
        release.set()
        connection.close()
        server.shutdown()
        worker.join(timeout=5)
        assert not worker.is_alive()


@pytest.mark.parametrize("failure", ["unavailable", "authentication", "timeout", "malformed"])
def test_standalone_readiness_only_retries_unavailable(failure):
    import pyarrow.flight as flight
    from chowder._native import _NativeFlightConnection

    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    original = server.do_action
    calls = []

    def readiness(context, action):
        calls.append(action.type)
        if failure == "authentication":
            raise flight.FlightUnauthenticatedError("bad worker credential")
        if failure == "malformed":
            yield flight.Result(b"{}")
            yield flight.Result(b"{}")
            return
        yield from original(context, action)

    server.do_action = readiness
    # A starting server's front end answers HTTP 503 without a gRPC status: the one signal
    # that is retried. It never reaches the handler.
    if failure == "unavailable":
        server._native_server.front_end_refusals(1)
    elif failure == "timeout":
        server._native_server.front_end_refusals(1_000_000)
    worker = threading.Thread(target=server.serve, daemon=True)
    worker.start()
    connection = _NativeFlightConnection(f"grpc://127.0.0.1:{server.port}")
    try:
        if failure == "unavailable":
            result = json.loads(connection.wait_ready(5))
            assert result["wire_version"] == FLIGHT_WIRE_VERSION
            assert len(calls) == 1
        else:
            expected = {
                "authentication": "bad worker credential",
                "timeout": "timed out",
                "malformed": "response count",
            }[failure]
            with pytest.raises(RuntimeError, match=expected):
                connection.wait_ready(0.1 if failure == "timeout" else 5)
            assert len(calls) == (0 if failure == "timeout" else 1)
        server._native_server.front_end_refusals(0)
        for invalid in (-1, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="invalid readiness timeout"):
                connection.wait_ready(invalid)
    finally:
        connection.close()
        server.shutdown()
        worker.join(timeout=5)
        assert not worker.is_alive()


@pytest.mark.parametrize("outcome", ["recovers", "stays_unavailable"])
def test_capabilities_wait_out_unavailable_just_after_the_endpoint_was_reached(
    monkeypatch, outcome
):
    """A serverless front end can answer 503 in the moment after another request reached the
    replica (measured on Modal: a cold documents unit's concurrent exchanges). HTTP 503 without a
    server gRPC status
    is the tested starting signal (explicit server Unavailable refusals are terminal): wait it out
    within the
    readiness budget instead of failing the exchange."""
    from chowder._native import _NativeFlightConnection

    monkeypatch.setenv("CHOWDER_FLIGHT_READY_TIMEOUT_S", "2")
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    original = server.do_action
    calls = []

    def counted(context, action):
        calls.append(action.type)
        yield from original(context, action)

    server.do_action = counted
    worker = threading.Thread(target=server.serve, daemon=True)
    worker.start()
    connection = _NativeFlightConnection(f"grpc://127.0.0.1:{server.port}")
    try:
        connection.wait_ready(5)  # the endpoint is reached
        # The front end then answers 503 (no gRPC status) while the replica registers.
        server._native_server.front_end_refusals(1 if outcome == "recovers" else 1_000_000)
        if outcome == "recovers":
            assert json.loads(connection.capabilities())["wire_version"] == FLIGHT_WIRE_VERSION
            assert len(calls) == 2
        else:
            with pytest.raises(RuntimeError, match="timed out waiting for the remote endpoint"):
                connection.capabilities()
        server._native_server.front_end_refusals(0)
    finally:
        connection.close()
        server.shutdown()
        worker.join(timeout=5)
        assert not worker.is_alive()


def test_standalone_close_retires_retained_parse_exchange():
    from chowder._native import _NativeFlightConnection

    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    release = threading.Event()

    def pages(kind, sources, **kwargs):
        for name, _ in _arrivals(sources):
            yield pa.record_batch([[name]], names=["source"])
        assert release.wait(10)

    server._parse_pages = pages
    worker = threading.Thread(target=server.serve, daemon=True)
    worker.start()
    connection = _NativeFlightConnection(f"grpc://127.0.0.1:{server.port}")
    batch = pa.record_batch([["test.pdf"], [b"pdf"], [3]], schema=INPUT_SCHEMA)
    command = json.dumps(
        dict(
            v=FLIGHT_WIRE_VERSION,
            fn="parse",
            kind="document",
            columns=["source"],
            source_concurrency=1,
        )
    )
    exchange = None
    try:
        exchange = connection.parse(command, pa.schema([("source", pa.string())]))
        exchange.send_source(batch)
        assert exchange.read().to_pylist() == [{"source": "test.pdf"}]
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(connection.close).result(timeout=3)
        # Keeping this handle alive must not keep its transport stream alive, and the
        # retired exchange must fail rather than end as if every page arrived.
        with pytest.raises(RuntimeError, match="Flight connection closed"):
            exchange.read()
        exchange.close()
    finally:
        release.set()
        if exchange is not None:
            exchange.close()
        connection.close()
        server.shutdown()
        worker.join(timeout=5)
        assert not worker.is_alive()


@pytest.mark.parametrize("fail_after_row", [False, True])
@pytest.mark.parametrize("deadline", [None, -1.0, float("nan"), float("inf"), 0.0])
@pytest.mark.parametrize("standalone", [False, True])
def test_prepared_document_source_preserves_terminal_status(
    tmp_path, fail_after_row, deadline, standalone
):
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    payload = b"document source" * 40000  # Multiple bounded wire chunks.
    received = []
    first_row_received = threading.Event()

    def pages(kind, sources, **kwargs):
        assert kind == "document"
        for name, data in _arrivals(sources):
            received.append((name, data))
            yield pa.record_batch([[name]], names=["source"])
        if fail_after_row:
            assert first_row_received.wait(5)
            raise RuntimeError("document terminal failure")

    server._parse_pages = pages
    dispatch = server.do_exchange

    def with_deadline(context, descriptor, reader, writer):
        if deadline is not None and deadline != 0:
            with pytest.raises(ValueError, match="invalid exchange remaining deadline"):
                writer.configure_deadline(deadline)
        writer.configure_deadline(0.0 if deadline == 0 else 30.0)
        dispatch(context, descriptor, reader, writer)

    server.do_exchange = with_deadline
    worker = threading.Thread(target=server.serve, daemon=True)
    worker.start()
    owner = None
    try:
        location = f"grpc://127.0.0.1:{server.port}"
        if standalone:
            from chowder._native import _NativeFlightConnection

            owner = _NativeFlightConnection(location)
            transport = owner
            assert not (tmp_path / "cache").exists()
        else:
            owner = chowder.Engine(location=location, cache_dir=str(tmp_path / "cache"))
            transport = owner._session.media_flight_transport()
        batch = pa.record_batch(
            [["hf://client/source.pdf"], [payload], [len(payload)]], schema=INPUT_SCHEMA
        )
        command = json.dumps(
            {
                "v": FLIGHT_WIRE_VERSION,
                "fn": "parse",
                "kind": "document",
                "columns": ["source"],
                "source_concurrency": 1,
            }
        )
        with contextlib.closing(
            transport.parse(command, pa.schema([("source", pa.string())]))
        ) as exchange:
            if deadline == 0:
                with pytest.raises(RuntimeError, match=r"(?i)deadline"):
                    exchange.read()
                return
            exchange.send_source(batch)
            exchange.finish_sources()  # the upload ends after this one source
            assert exchange.read().to_pylist() == [{"source": "hf://client/source.pdf"}]
            first_row_received.set()
            if fail_after_row:
                with pytest.raises(RuntimeError, match="document terminal failure"):
                    exchange.read()
            else:
                with pytest.raises(StopIteration):
                    exchange.read()
        assert received == [("hf://client/source.pdf", payload)]
    finally:
        first_row_received.set()
        if owner is not None:
            owner.close()
        server.shutdown()
        worker.join(timeout=5)
        assert not worker.is_alive()


def test_remote_local_glob_warns_when_empty(tmp_path):
    from chowder.arrow._producer.document import local_document_blobs

    with pytest.warns(RuntimeWarning, match="matched no files"):
        assert list(local_document_blobs(str(tmp_path / "*.pdf"))) == []


def test_document_coverage_merges_ranges_and_bounds_fragmentation():
    from chowder.arrow._producer.document import _PageCoverage

    coverage = _PageCoverage()
    for page in range(1, 10_001):
        assert coverage.add(page)
    assert coverage.ranges == [(1, 10_000)]
    fragmented = _PageCoverage()
    for page in range(1, 2 * fragmented.MAX_RANGES, 2):
        assert fragmented.add(page)
    assert not fragmented.add(2 * fragmented.MAX_RANGES + 1)
    assert len(fragmented.ranges) == fragmented.MAX_RANGES


@pytest.mark.parametrize("source_kind", ["local", "hf"])
def test_remote_documents_share_client_source_cache(tmp_path, monkeypatch, source_kind):
    from chowder.arrow._producer.shared import BlobSource
    from chowder.engine import _backends

    path = tmp_path / "source.pdf"
    path.write_bytes(b"test document")
    name = str(path) if source_kind == "local" else "hf://buckets/test/documents/source.pdf"
    reads = []

    def read():
        reads.append(name)
        return path.read_bytes()

    if source_kind == "hf":
        monkeypatch.setattr(
            _backends,
            "_hf_blobs",
            lambda *args: iter([BlobSource(name, read, version="pinned-v1", size=13)]),
        )
    uploads = []
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())

    def pages(kind, sources, **kwargs):
        for source, payload in _arrivals(sources):
            uploads.append((source, payload))
            yield pa.RecordBatch.from_pylist(
                [
                    {
                        "source": source,
                        "page_number": 1,
                        "page_count": 1,
                        "content": "parsed",
                        "incomplete": False,
                        "metadata": {"cached": False, "error": None},
                    }
                ],
                schema=PAGE_SCHEMA,
            )
            yield SourceDone(source)  # the real server confirms each finished document

    monkeypatch.setattr(server, "_parse_pages", pages)
    worker = threading.Thread(target=server.serve, daemon=True)
    worker.start()
    try:
        engine = chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
        )
        sql = f"SELECT * FROM '{name}'"
        cold = engine.sql(sql).to_arrow_table().to_pylist()
        warm = engine.sql(sql).to_arrow_table().to_pylist()
        assert len(uploads) == 1
        assert cold[0]["content"] == warm[0]["content"] == "parsed"
        assert cold[0]["metadata"]["cached"] is False
        assert warm[0]["metadata"]["cached"] is True
        if source_kind == "hf":
            metadata = (
                engine.sql(f"SELECT source, page_number FROM '{name}'").to_arrow_table().to_pylist()
            )
            assert metadata == [{"source": name, "page_number": 1}]
            assert reads == [name]
        else:
            from chowder.pdf import _pdfium

            monkeypatch.setattr(_pdfium, "page_count_path", lambda path: 1)
            assert engine.sql(
                f"SELECT count(*) AS n FROM '{name}'"
            ).to_arrow_table().to_pylist() == [{"n": 1}]
            assert len(uploads) == 1
    finally:
        server.shutdown()
        worker.join(timeout=5)
        assert not worker.is_alive()


@pytest.mark.parametrize("columns", [[], ["source", "page_number", "page_count"]])
@pytest.mark.parametrize("count", [7, None])
def test_blob_metadata_reuses_skeleton_without_models_or_cache(
    tmp_path, monkeypatch, columns, count
):
    from chowder.arrow._producer import document
    from chowder.pdf import _pdfium
    from chowder.reader_config import ReaderConfig

    monkeypatch.setattr(_pdfium, "page_count", lambda payload: count)

    def unexpected(*args, **kwargs):
        raise AssertionError(
            "metadata-only reads must not initialize models or access result cache"
        )

    monkeypatch.setattr(document, "get_pipeline", unexpected)
    monkeypatch.setattr(document._cache, "open_verified_reader", unexpected)
    monkeypatch.setattr(document._cache, "sha256_of_bytes", unexpected)
    batches = list(
        document.iter_document_batches_from_blobs(
            [("first.pdf", b"pdf"), ("second.pdf", b"pdf")],
            columns=columns,
            limit=3,
            cache_dir=tmp_path,
            max_batch_rows=2,
            _reader_config=ReaderConfig(source_concurrency=2),
        )
    )
    assert sum(batch.num_rows for batch in batches) == (3 if count is not None else 2)
    assert all(batch.num_rows <= 2 for batch in batches)
    if columns and count:
        assert [row["page_number"] for batch in batches for row in batch.to_pylist()] == [1, 2, 3]
    elif columns:
        assert sorted(row["source"] for batch in batches for row in batch.to_pylist()) == [
            "first.pdf",
            "second.pdf",
        ]
        assert all(
            row["page_number"] is None and row["page_count"] is None
            for batch in batches
            for row in batch.to_pylist()
        )


def test_local_blob_metadata_replays_versioned_cache_without_read(tmp_path):
    from chowder._cache import _results as cache
    from chowder.arrow._producer import document
    from chowder.arrow._producer.shared import BlobSource

    name = "hf://buckets/test/source.pdf"
    digest = cache.sha256_of_bytes(b"source")
    batch = pa.RecordBatch.from_pylist(
        [{"source": name, "page_number": 1, "page_count": 1, "incomplete": False}],
        schema=PAGE_SCHEMA,
    )
    cache.write(digest, [batch], cache_dir=tmp_path)
    cache.uri_index_put(name, "version", digest, cache_dir=tmp_path)

    def unexpected():
        raise AssertionError("warm metadata must not download the source")

    batches = list(
        document.iter_document_batches_from_blobs(
            [BlobSource(name, unexpected, version="version", size=6)],
            columns=["source", "page_number"],
            cache_dir=tmp_path,
        )
    )
    assert pa.Table.from_batches(batches).to_pylist() == [{"source": name, "page_number": 1}]


def test_remote_limit_accounts_for_emitted_pages(tmp_path, monkeypatch):
    from chowder.arrow._producer import document, document_remote

    events = []
    monkeypatch.setattr(
        document, "_parse_progress", lambda *a, **k: lambda *a, **k: events.append((a, k))
    )

    def respond(name):
        for page in (1, 2):
            yield _page(name, number=page, count=2)
        yield name

    class Remote(_FakeRemote):
        max_file_bytes = 1024
        source_concurrency = 1

    monkeypatch.setattr(
        document_remote, "RemoteDocumentCompute", lambda transport, lanes: Remote(respond)
    )
    batches = list(
        document.iter_document_batches_from_blobs(
            [("source.pdf", b"source")],
            limit=1,
            cache_dir=tmp_path,
            _remote_transport=object(),
        )
    )
    assert sum(batch.num_rows for batch in batches) == 1
    assert events == [(("source.pdf", 1), {})]


@pytest.mark.parametrize("change", ["before_stat", "before_open", "oversize"])
def test_local_document_disappearance_and_growth_skip_source(tmp_path, monkeypatch, change):
    from chowder.arrow._producer import document

    path = tmp_path / "changing.pdf"
    path.write_bytes(b"pdf")
    monkeypatch.setattr(document, "_expand_source_glob", lambda *a: [path])
    monkeypatch.setattr(document, "_max_file_bytes", lambda: 8)
    if change == "before_stat":
        path.unlink()
        assert list(document.local_document_blobs(str(path))) == []
        return
    source = next(document.local_document_blobs(str(path)))
    if change == "before_open":
        path.unlink()
    else:
        path.write_bytes(b"x" * 9)
    assert source.read() == b""
    assert list(document.iter_document_batches_from_blobs([source], cache_dir=tmp_path)) == []


def test_remote_document_window_replenishes_before_slowest_source_finishes(tmp_path, monkeypatch):
    from chowder.reader_config import ReaderConfig

    for index in range(4):
        (tmp_path / f"source-{index}.pdf").write_bytes(f"source {index}".encode())
    release = threading.Event()
    replenished = threading.Event()
    lock = threading.Lock()
    started = active = peak = 0
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        reader_config=ReaderConfig(source_concurrency=2),
    )

    def parse_one(name, payload):
        nonlocal started, active, peak
        with lock:
            started += 1
            position = started
            active += 1
            peak = max(peak, active)
        try:
            if position == 1:
                assert release.wait(15), "test did not release the slow source"
            elif position == 3:
                replenished.set()
            return pa.RecordBatch.from_pylist(
                [
                    {
                        "source": name,
                        "page_number": 1,
                        "page_count": 1,
                        "content": payload.decode(),
                        "incomplete": False,
                        "metadata": {"cached": False, "error": None},
                    }
                ],
                schema=PAGE_SCHEMA,
            )
        finally:
            with lock:
                active -= 1

    def receive_and_parse(source):
        from chowder.arrow._producer.shared import _arrived

        blob = _arrived(source)  # on the slot's own worker, like the real pipeline
        return None if blob is None else parse_one(blob.name, blob.read())

    def pages(kind, sources, reader_config, **kwargs):
        # Like the real pipeline: one query's documents run concurrently up to the server's
        # document window, each slot receiving its own source as it frees.
        from concurrent.futures import FIRST_COMPLETED, wait

        def finished(futures):
            for future in futures:
                batch = future.result()
                if batch is not None:
                    yield batch
                    yield SourceDone(batch.column("source")[0].as_py())

        with ThreadPoolExecutor(max_workers=reader_config.source_concurrency) as pool:
            running: set = set()
            for source in sources:
                running.add(pool.submit(receive_and_parse, source))
                while len(running) >= reader_config.source_concurrency:
                    done, running = wait(running, return_when=FIRST_COMPLETED)
                    yield from finished(done)
            yield from finished(running)

    monkeypatch.setattr(server, "_parse_pages", pages)
    worker = threading.Thread(target=server.serve, daemon=True)
    worker.start()
    try:
        engine = chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}",
            cache_dir=str(tmp_path / "cache"),
            reader_config=ReaderConfig(source_concurrency=4),
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            result = executor.submit(
                lambda: engine.sql(f"SELECT * FROM '{tmp_path}/*.pdf'").to_arrow_table()
            )
            try:
                assert replenished.wait(10), "source window waited for its slowest member"
                assert not result.done()
                assert peak == 2  # Server ceiling, despite the client's request for four.
            finally:
                release.set()
            assert result.result(timeout=10).num_rows == 4
        assert started == 4
        assert active == 0
    finally:
        release.set()
        server.shutdown()
        worker.join(timeout=5)
        assert not worker.is_alive()


@pytest.mark.parametrize("requested", [None, 3])
def test_unconfigured_remote_documents_fill_the_servers_window(tmp_path, requested):
    """The local reader default (4) is sized for local reads. Without an explicit request, a
    remote document read asks for the server's advertised window, so every admitted slot fills;
    an explicit request still caps it."""
    from chowder.reader_config import ReaderConfig

    (tmp_path / "a.pdf").write_bytes(b"a")
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        reader_config=ReaderConfig(source_concurrency=12),
    )
    windows = []

    def pages(kind, sources, reader_config, **kwargs):
        windows.append(reader_config.source_concurrency)
        for name, _payload in _arrivals(sources):
            yield _page(name)
            yield SourceDone(name)

    server._parse_pages = pages
    worker = threading.Thread(target=server.serve, daemon=True)
    worker.start()
    try:
        options = {} if requested is None else {"reader_config": ReaderConfig(source_concurrency=3)}
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache"), **options
        ) as engine:
            table = engine.sql(f"SELECT content FROM '{tmp_path}/*.pdf'").to_arrow_table()
        assert table.num_rows == 1
        assert windows == [12 if requested is None else 3]
    finally:
        server.shutdown()
        worker.join(timeout=5)
        assert not worker.is_alive()


def test_remote_document_close_retires_server_and_does_not_cache_partial_source(
    tmp_path, monkeypatch
):
    from chowder._cancel import capture_cancel_check

    path = tmp_path / "source.pdf"
    path.write_bytes(b"controlled document")
    retired = threading.Event()
    calls = []
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())

    def pages(kind, sources, **kwargs):
        cancelled = capture_cancel_check()
        for name, _payload in _arrivals(sources):
            calls.append(name)
            try:
                yield pa.RecordBatch.from_pylist(
                    [
                        {
                            "source": name,
                            "page_number": 1,
                            "page_count": 1,
                            "content": "parsed",
                            "incomplete": False,
                            "metadata": {"cached": False, "error": None},
                        }
                    ],
                    schema=PAGE_SCHEMA,
                )
                if len(calls) == 1:
                    # Deliberately withhold successful completion after returning
                    # all claimed rows. Closing must cancel, not publish them.
                    for _ in range(1000):
                        if cancelled():
                            break
                        retired.wait(0.01)
                    else:
                        raise AssertionError("server did not observe consumer cancellation")
                else:
                    yield SourceDone(name)
            finally:
                retired.set()

    monkeypatch.setattr(server, "_parse_pages", pages)
    worker = threading.Thread(target=server.serve, daemon=True)
    worker.start()
    try:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
        ) as engine:
            sql = f"SELECT * FROM '{path}'"
            with contextlib.closing(iter(engine.sql(sql))) as reader:
                assert next(reader).num_rows == 1
            assert retired.wait(5)
            assert engine.sql(sql).to_arrow_table().num_rows == 1
            assert len(calls) == 2
            assert engine.sql(sql).to_arrow_table().to_pylist()[0]["metadata"]["cached"] is True
            assert len(calls) == 2
    finally:
        server.shutdown()
        worker.join(timeout=5)
        assert not worker.is_alive()


class _FakeExchange:
    """A parse exchange whose server answers each sent source with ``respond(name)``: page
    batches, ``str`` completions, or an exception, queued in order when the source arrives."""

    def __init__(self, respond):
        self.respond = respond
        self.events: queue.Queue = queue.Queue()

    def send_source(self, batch):
        try:
            for event in self.respond(batch.column(0)[0].as_py()):
                self.events.put(event)
        except Exception as error:  # delivered to the reader like a terminal status
            self.events.put(error)

    def finish_sources(self):
        self.events.put(StopIteration)

    def read(self):
        event = self.events.get(timeout=10)
        if event is StopIteration:
            self.events.put(StopIteration)
            raise StopIteration
        if isinstance(event, BaseException):
            raise event
        return event

    def close(self):
        self.events.put(StopIteration)


class _FakeRemote:
    lanes = None
    source_concurrency = 4

    def __init__(self, respond):
        self.respond = respond
        self.stream_window = self.source_concurrency

    def live_window(self):
        return self.stream_window

    def open_stream(self, **kwargs):
        return _FakeExchange(self.respond)

    def release(self):
        pass


def _page(name, number=1, count=1, incomplete=False, source=None):
    return pa.RecordBatch.from_pylist(
        [
            {
                "source": source or name,
                "page_number": number,
                "page_count": count,
                "content": "parsed",
                "incomplete": incomplete,
                "metadata": {"cached": False, "error": None},
            }
        ],
        schema=PAGE_SCHEMA,
    )


def _run_stream(
    respond,
    sources,
    *,
    cache_dir=None,
    cache_results=True,
    keep_going=None,
    limit=None,
    remote=None,
):
    """Submit (name, payload, digest) ``sources`` through one stream -> (pages, done, error)."""
    from chowder.arrow._producer.document import _RemoteDocumentStream

    pages, done = [], []

    def on_pages(name, batch):
        pages.append(batch)
        return keep_going is None or keep_going(len(pages))

    stream = _RemoteDocumentStream(
        remote or _FakeRemote(respond),
        window=4,
        limit=limit,
        filters=None,
        cache_dir=cache_dir,
        cache_results=cache_results,
        pages=on_pages,
        done=lambda name, rows, confirmed: done.append((name, rows, confirmed)),
    )
    error = None
    try:
        for source in sources:
            stream.submit(*source)
        stream.finish()
    except Exception as caught:
        error = caught
    finally:
        stream.close()
    return pages, done, error


@pytest.mark.parametrize(
    "outcome",
    ["complete", "incomplete", "short", "unconfirmed", "failure", "failure_after_done", "close"],
)
def test_document_cache_publication_requires_confirmed_complete_pages(tmp_path, outcome):
    from chowder._cache import _results as cache

    def respond(name):
        yield _page(name, count=2 if outcome == "short" else 1, incomplete=outcome == "incomplete")
        if outcome == "failure":
            raise RuntimeError("failed trailers")
        if outcome != "unconfirmed":
            yield name
        if outcome == "failure_after_done":
            raise RuntimeError("a later document failed")

    digest = cache.sha256_of_bytes(b"source")
    pages, _, error = _run_stream(
        respond,
        [("source.pdf", b"source", digest)],
        cache_dir=tmp_path,
        keep_going=(lambda count: False) if outcome == "close" else None,
    )
    assert sum(batch.num_rows for batch in pages) == 1
    if outcome in {"failure", "failure_after_done"}:
        assert isinstance(error, RuntimeError)
    else:
        assert error is None
    reader = cache.open_reader(digest, cache_dir=tmp_path)
    # Only the server's confirmation of a complete, exactly covered document publishes it;
    # a failure after that confirmation concerns other documents.
    if outcome in {"complete", "failure_after_done"}:
        assert reader is not None
        with contextlib.closing(reader):
            assert sum(batch.num_rows for batch in reader) == 1
    else:
        assert reader is None


def test_one_stream_routes_pages_and_completions_to_each_document(tmp_path):
    from chowder._cache import _results as cache

    def respond(name):
        count = 2 if name == "b.pdf" else 1
        for number in range(1, count + 1):
            yield _page(name, number=number, count=count)
        yield name

    sources = [
        (name, name.encode(), cache.sha256_of_bytes(name.encode())) for name in ("a.pdf", "b.pdf")
    ]
    pages, done, error = _run_stream(respond, sources, cache_dir=tmp_path)
    assert error is None
    assert sorted(row["source"] for batch in pages for row in batch.to_pylist()) == [
        "a.pdf",
        "b.pdf",
        "b.pdf",
    ]
    assert sorted(done) == [("a.pdf", 1, True), ("b.pdf", 2, True)]
    for _, _, digest in sources:
        reader = cache.open_reader(digest, cache_dir=tmp_path)
        assert reader is not None
        reader.close()


class _EndingExchange(_FakeExchange):
    """The receiver answers the first source, then ends the stream normally (it reached the
    query's LIMIT) while the second source's upload is pending: that send fails because the
    upload closed. Later sources find the stream already ended."""

    sent = 0

    def send_source(self, batch):
        self.sent += 1
        if self.sent == 1:
            name = batch.column(0)[0].as_py()
            self.events.put(_page(name))
            self.events.put(name)
            return
        if self.sent == 2:
            self.events.put(StopIteration)
        raise RuntimeError("parse upload closed")


@pytest.mark.parametrize("limit", [1, None])
def test_normal_end_at_limit_is_not_an_upload_failure(limit):
    class Remote:
        lanes = None
        source_concurrency = 4

        def open_stream(self, **kwargs):
            return _EndingExchange(None)

        def release(self):
            pass

    sources = [(name, b"x", name) for name in ("a.pdf", "b.pdf", "c.pdf")]
    pages, done, error = _run_stream(
        None, sources, cache_results=False, limit=limit, remote=Remote()
    )
    assert sum(batch.num_rows for batch in pages) == 1
    if limit is None:
        # Without a LIMIT the receiver has no reason to end early: that is a failure.
        assert isinstance(error, RuntimeError)
        assert "ended before its sources" in str(error)
    else:
        assert error is None
        # b.pdf was pending when the stream ended: done, but unconfirmed and uncached.
        assert sorted(done) == [("a.pdf", 1, True), ("b.pdf", 0, False)]


def test_a_failed_stream_fails_the_next_submission_instead_of_skipping_it():
    """A compute failure stops the stream; the next source worker must see that failure rather
    than a quiet skip, so the query's remaining sources are not fetched and hashed for nothing."""
    import time

    from chowder.arrow._producer.document import _RemoteDocumentStream

    def respond(name):
        raise RuntimeError("compute failed")
        yield  # pragma: no cover

    stream = _RemoteDocumentStream(
        _FakeRemote(respond),
        window=4,
        limit=None,
        filters=None,
        cache_dir=None,
        cache_results=False,
        pages=lambda name, batch: True,
        done=lambda name, rows, confirmed: None,
    )
    try:
        stream.submit("a.pdf", b"a", "a")
        deadline = time.monotonic() + 5
        while not stream.stopping and time.monotonic() < deadline:
            time.sleep(0.01)
        assert stream.stopping
        with pytest.raises(RuntimeError, match="compute failed"):
            stream.submit("b.pdf", b"b", "b")
    finally:
        stream.close()


@pytest.mark.parametrize("duplicate", [False, True])
def test_cache_free_remote_documents_never_stage_but_still_validate(monkeypatch, duplicate):
    from chowder._cache import _results as cache

    def forbidden_writer(**kwargs):
        raise AssertionError("gateway must not create a result cache writer")

    def respond(name):
        yield _page(name)
        if duplicate:
            yield _page(name)
        yield name

    monkeypatch.setattr(cache, "ExternalStreamWriter", forbidden_writer)
    pages, done, error = _run_stream(respond, [("source.pdf", b"source", "")], cache_results=False)
    assert pages[0].num_rows == 1
    if duplicate:
        assert isinstance(error, ValueError) and "duplicate" in str(error)
    else:
        assert error is None and done == [("source.pdf", 1, True)]


@pytest.mark.parametrize("outcome", ["write", "complete", "processing_error", "close"])
def test_document_cache_cleanup_failure_preserves_query_outcome(tmp_path, monkeypatch, outcome):
    from chowder._cache import _results as cache

    closed = []

    class BrokenWriter:
        def __init__(self, **kwargs):
            pass

        def write_batch(self, batch):
            if outcome == "write":
                raise OSError("cache write failed")

        def commit(self, digest):
            raise OSError("cache publication failed")

        def close(self):
            closed.append(True)
            raise OSError("cache close failed")

    def respond(name):
        yield _page(name)
        if outcome == "processing_error":
            raise RuntimeError("original processing failure")
        yield name

    monkeypatch.setattr(cache, "ExternalStreamWriter", BrokenWriter)
    pages, _, error = _run_stream(
        respond,
        [("source.pdf", b"source", "a" * 64)],
        cache_dir=tmp_path,
        keep_going=(lambda count: False) if outcome == "close" else None,
    )
    assert pages[0].num_rows == 1
    if outcome == "processing_error":
        assert isinstance(error, RuntimeError) and "original processing failure" in str(error)
    else:
        assert error is None
    assert closed == [True]


@pytest.mark.parametrize("pages", [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [1, 1, 3, 4]])
@pytest.mark.parametrize("cache_failure", [None, "open", "write"])
def test_document_cache_requires_exact_page_coverage(tmp_path, monkeypatch, pages, cache_failure):
    from chowder._cache import _results as cache

    original_writer = cache.ExternalStreamWriter

    class FailedWriter(original_writer):
        def __init__(self, **kwargs):
            assert "max_bytes" not in kwargs  # Adopt the persisted cache policy.
            if cache_failure == "open":
                raise OSError("unavailable cache")
            super().__init__(**kwargs)

        def write_batch(self, batch):
            if cache_failure == "write":
                raise OSError("unwritable cache")
            return super().write_batch(batch)

    monkeypatch.setattr(cache, "ExternalStreamWriter", FailedWriter)

    def respond(name):
        for number in pages:
            yield _page(name, number=number, count=4)
        yield name

    digest = cache.sha256_of_bytes(b"coverage")
    emitted, _, error = _run_stream(
        respond, [("source.pdf", b"coverage", digest)], cache_dir=tmp_path
    )
    duplicate = len(set(pages)) != len(pages)
    if duplicate:
        assert isinstance(error, ValueError) and "duplicate remote document page" in str(error)
    else:
        assert error is None and sum(batch.num_rows for batch in emitted) == 4
    reader = cache.open_reader(digest, cache_dir=tmp_path)
    if duplicate or cache_failure:
        assert reader is None
    else:
        assert reader is not None
        reader.close()


def test_fragmented_page_coverage_forfeits_cache_without_changing_output(tmp_path, monkeypatch):
    from chowder._cache import _results as cache
    from chowder.arrow._producer.document import _PageCoverage

    monkeypatch.setattr(_PageCoverage, "MAX_RANGES", 2)
    order = [1, 3, 5, 2, 4, 6]

    def respond(name):
        for number in order:
            yield _page(name, number=number, count=len(order))
        yield name

    digest = cache.sha256_of_bytes(b"fragmented")
    pages, _, error = _run_stream(
        respond, [("source.pdf", b"fragmented", digest)], cache_dir=tmp_path
    )
    assert error is None
    assert [row["page_number"] for batch in pages for row in batch.to_pylist()] == order
    assert cache.open_reader(digest, cache_dir=tmp_path) is None


@pytest.mark.parametrize("invalid", ["source", "completion"])
def test_forwarded_documents_do_not_cache_but_validate(monkeypatch, invalid):
    from chowder._cache import _results as cache

    def forbidden(*args, **kwargs):
        raise AssertionError("forwarding gateway must not own a durable result cache")

    monkeypatch.setattr(cache, "ExternalStreamWriter", forbidden)

    def respond(name):
        yield _page(name, source="wrong.pdf" if invalid == "source" else None)
        yield "wrong.pdf" if invalid == "completion" else name

    _, _, error = _run_stream(respond, [("source.pdf", b"source", "")], cache_results=False)
    assert isinstance(error, ValueError)
    assert "invalid remote document" in str(error)


def _lane_server(parse_s=0.05, fail_after=None, data_leases=None, never_grant=None):
    """A reference server whose fake parser receives each demanded source on its own admitted
    slot (like the real pipeline, up to its window of 2) and records what it parsed."""
    from concurrent.futures import FIRST_COMPLETED, wait

    from chowder.arrow._producer.shared import _arrived
    from chowder.engine._flight import ChowderFlightServer
    from chowder.reader_config import ReaderConfig

    server = ChowderFlightServer(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        reader_config=ReaderConfig(source_concurrency=2),
        data_leases=data_leases,
    )
    parsed = []

    def parse(source):
        blob = _arrived(source)
        if blob is None:
            return None
        if fail_after is not None and len(parsed) >= fail_after:
            raise RuntimeError("lane server failed")
        parsed.append(blob.name)
        time.sleep(parse_s)
        return blob.name

    def pages(kind, sources, reader_config, **kwargs):
        if never_grant is not None:
            # Like a server still starting, or queued behind other queries: it never asks
            # for a source, so this lane takes none.
            assert never_grant.wait(30)
            return

        def finished(futures):
            for future in futures:
                name = future.result()
                if name is not None:
                    yield _page(name)
                    yield SourceDone(name)

        with ThreadPoolExecutor(max_workers=reader_config.source_concurrency) as pool:
            running: set = set()
            for source in sources:
                running.add(pool.submit(parse, source))
                while len(running) >= reader_config.source_concurrency:
                    done, running = wait(running, return_when=FIRST_COMPLETED)
                    yield from finished(done)
            yield from finished(running)

    server._parse_pages = pages
    worker = threading.Thread(target=server.serve, daemon=True)
    worker.start()
    return server, worker, parsed


class _Lanes:
    """Lanes to further servers, handed out in order; records acquisitions and releases."""

    def __init__(self, connections, limit):
        self.limit = limit
        self._connections = list(connections)
        self.acquired = []
        self.released = []

    def acquire(self):
        self.attempts = getattr(self, "attempts", 0) + 1
        if not self._connections:
            return None
        connection = self._connections.pop(0)
        if connection is None:
            return None  # none available this time
        lanes = self

        class Lane:
            transport = connection

            def release(self):
                lanes.released.append(connection)

        self.acquired.append(connection)
        return Lane()


@contextlib.contextmanager
def _lane_servers(*servers):
    from chowder._native import _NativeFlightConnection

    connections = [_NativeFlightConnection(f"grpc://127.0.0.1:{s.port}") for s, _, _ in servers]
    try:
        yield connections
    finally:
        for connection in connections:
            connection.close()
        for server, worker, _ in servers:
            server.shutdown()
            worker.join(timeout=5)
            assert not worker.is_alive()


def _lane_query(connections, lanes, count):
    from chowder.arrow._producer import document

    names = [f"{index}.pdf" for index in range(count)]
    items = list(
        document.iter_document_batches_from_blobs(
            [(name, name.encode()) for name in names],
            columns=["source", "content"],  # content: uploaded and parsed, not metadata-only
            _cache_results=False,
            _remote_transport=connections[0],
            _remote_lanes=lanes,
        )
    )
    return names, sorted(row["source"] for batch in items for row in batch.to_pylist())


def test_one_query_spreads_over_added_lanes_and_releases_them():
    """A backlog beyond the first server's window adds a lane; documents go to whichever lane
    grants next, every page returns exactly once, and the lane is released at the end."""
    a, b = _lane_server(), _lane_server()
    with _lane_servers(a, b) as (first, second):
        lanes = _Lanes([second], limit=2)
        names, rows = _lane_query([first], lanes, 24)
    assert rows == sorted(names)
    assert sorted(a[2] + b[2]) == sorted(names), "each document parsed exactly once"
    assert a[2] and b[2], "both servers parsed part of the query"
    assert lanes.acquired == [second] and lanes.released == [second]


def test_a_query_that_fits_one_server_adds_no_lane():
    a, b = _lane_server(), _lane_server()
    with _lane_servers(a, b) as (first, second):
        lanes = _Lanes([second], limit=2)
        names, rows = _lane_query([first], lanes, 3)
    assert rows == sorted(names)
    assert lanes.acquired == [] and b[2] == []


def test_no_available_lane_leaves_the_query_on_its_first_server():
    a = _lane_server()
    with _lane_servers(a) as (first,):
        lanes = _Lanes([], limit=4)
        names, rows = _lane_query([first], lanes, 12)
    assert rows == sorted(names)
    assert sorted(a[2]) == sorted(names)


def test_a_failed_lane_fails_the_query_and_releases_every_lane():
    a, b = _lane_server(), _lane_server(fail_after=1)
    with _lane_servers(a, b) as (first, second):
        lanes = _Lanes([second], limit=2)
        with pytest.raises(RuntimeError, match="lane server failed"):
            _lane_query([first], lanes, 40)
    assert lanes.released == lanes.acquired


class _LeasedLanes:
    """Lanes reached through data leases, as a forwarding server leases compute units: hold a
    ``data_lease`` exchange on the unit's control endpoint, then parse on the granted direct
    endpoint, trusting only the identity the grant names. Ending the lease releases the lane."""

    def __init__(self, control_locations, limit):
        self.limit = limit
        self._locations = list(control_locations)
        self.grants = []
        self.released = 0

    def acquire(self):
        import pyarrow.flight as flight
        from chowder._native import _NativeFlightConnection

        if not self._locations:
            return None
        control = flight.FlightClient(self._locations.pop(0))
        descriptor = flight.FlightDescriptor.for_command(
            # A lane's lease admits parse exchanges only: it names the parse face.
            json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "data_lease", "face": "parse"}).encode()
        )
        upload, reader = control.do_exchange(descriptor)
        grant = json.loads(reader.read_chunk().app_metadata.to_pybytes())
        assert grant["face"] == "parse"
        self.grants.append(grant)
        connection = _NativeFlightConnection(
            grant["location"],
            grant["token"],
            ca_pem=grant["ca_pem"],
            server_name=grant["server_name"],
        )
        lanes = self

        class Lane:
            transport = connection

            def release(self):
                connection.close()
                reader.cancel()  # ending the lease exchange ends the lease
                with contextlib.suppress(flight.FlightCancelledError):
                    upload.close()
                control.close()
                lanes.released += 1

        return Lane()


def test_a_lane_reaches_its_server_through_a_data_lease():
    """The second server is reached only on its leased direct endpoint: its capabilities and
    its parse exchange both go there, bound to the lease, and the lease ends with the lane."""
    from chowder.engine._data_lease import DataLeases

    leases = DataLeases("grpc+tls://127.0.0.1:0")
    a, b = _lane_server(), _lane_server(data_leases=leases)
    with _lane_servers(a, b) as (first, _unused):
        lanes = _LeasedLanes([f"grpc://127.0.0.1:{b[0].port}"], limit=2)
        names, rows = _lane_query([first], lanes, 24)
    assert rows == sorted(names)
    assert sorted(a[2] + b[2]) == sorted(names)
    assert b[2], "the leased server parsed part of the query"
    assert [grant["location"] for grant in lanes.grants] == [leases.location]
    assert lanes.released == 1
    _wait_until(lambda: leases.statistics()["active"] == 0)


def _wait_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.02)


def test_a_lane_whose_server_never_grants_does_not_hold_up_the_query():
    """A lane whose server never asks for a source (still starting, or queued behind other
    queries on its unit) takes nothing; once every document was sent and taken, the query ends
    without waiting for that server, and the lane is released."""
    stalled = threading.Event()
    a, b = _lane_server(), _lane_server(never_grant=stalled)
    try:
        with _lane_servers(a, b) as (first, second):
            lanes = _Lanes([second], limit=2)
            with ThreadPoolExecutor(max_workers=1) as pool:
                query = pool.submit(_lane_query, [first], lanes, 24)
                names, rows = query.result(timeout=20)
    finally:
        stalled.set()
    assert rows == sorted(names)
    assert sorted(a[2]) == sorted(names) and b[2] == []
    assert lanes.acquired == [second] and lanes.released == [second]


def test_none_available_is_asked_again_while_the_backlog_lasts(monkeypatch):
    """A lane source with none available now (for example every lease landed on a server the
    stream already uses) is asked again later, not given up on."""
    from chowder.arrow._producer import document

    monkeypatch.setattr(document, "LANE_RETRY_S", 0.1)
    a, b = _lane_server(parse_s=0.1), _lane_server(parse_s=0.1)
    with _lane_servers(a, b) as (first, second):
        lanes = _Lanes([None, second], limit=2)
        names, rows = _lane_query([first], lanes, 40)
    assert rows == sorted(names)
    assert lanes.attempts >= 2
    assert lanes.acquired == [second] and b[2], "the lane offered on a later attempt was used"


def test_senders_waiting_for_room_wake_when_the_server_ends_early():
    """The server stops after one document (as at the query's LIMIT) while other uploads wait
    for room in the stream's sources. Its end must wake them: the query finishes instead of
    its source workers waiting forever on sources nobody takes."""
    from chowder._native import _NativeFlightConnection
    from chowder.arrow._producer import document
    from chowder.arrow._producer.shared import _arrived
    from chowder.reader_config import ReaderConfig

    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        reader_config=ReaderConfig(source_concurrency=4),
    )

    def pages(kind, sources, **kwargs):
        for source in sources:
            blob = _arrived(source)
            if blob is not None:
                yield _page(blob.name)
                yield SourceDone(blob.name)
                return  # done early: the remaining sources are never taken

    server._parse_pages = pages
    worker = threading.Thread(target=server.serve, daemon=True)
    worker.start()
    connection = _NativeFlightConnection(f"grpc://127.0.0.1:{server.port}")
    result = {}

    def query():
        result["batches"] = list(
            document.iter_document_batches_from_blobs(
                [(f"{index}.pdf", b"pdf") for index in range(20)],
                columns=["source", "content"],
                limit=1,
                _cache_results=False,
                _remote_transport=connection,
            )
        )

    # A daemon thread, so a regression fails here instead of hanging the test run.
    running = threading.Thread(target=query, daemon=True)
    try:
        running.start()
        running.join(20)
        assert not running.is_alive(), "a source worker stayed blocked after the server ended"
        assert sum(batch.num_rows for batch in result["batches"]) == 1
    finally:
        connection.close()
        server.shutdown()
        worker.join(timeout=5)
        assert not worker.is_alive()


def test_an_explicit_source_window_bounds_every_lane_together():
    """An explicit ReaderConfig window is one bound across a stream's lanes: each added lane
    asks only for what is left, so no more documents are in process than requested."""
    from chowder.arrow._producer import document
    from chowder.arrow._producer.shared import DemandedSource
    from chowder.reader_config import ReaderConfig

    active = peak = 0
    lock = threading.Lock()
    a, b = _lane_server(), _lane_server()

    def counted(original):
        def pages(kind, sources, **kwargs):
            def received():
                for source in sources:

                    def receive(inner=source.receive):
                        nonlocal active, peak
                        blob = inner()
                        if blob is not None:
                            with lock:
                                active += 1
                                peak = max(peak, active)
                        return blob

                    yield DemandedSource(receive)

            for item in original(kind, received(), **kwargs):
                if isinstance(item, SourceDone):
                    nonlocal active
                    with lock:
                        active -= 1
                yield item

        return pages

    for server, _, _ in (a, b):
        server._parse_pages = counted(server._parse_pages)
    with _lane_servers(a, b) as (first, second):
        lanes = _Lanes([second], limit=2)
        items = list(
            document.iter_document_batches_from_blobs(
                [(f"{index}.pdf", b"pdf") for index in range(24)],
                columns=["source", "content"],
                _cache_results=False,
                _remote_transport=first,
                _remote_lanes=lanes,
                _reader_config=ReaderConfig(source_concurrency=2),
            )
        )
    assert sum(item.num_rows for item in items) == 24
    assert peak <= 2
    # The first lane takes the whole window of 2: nothing is left for another lane.
    assert lanes.acquired == []


def test_closing_a_stream_cancels_a_lane_added_but_not_yet_read():
    from chowder._cancel import capture_cancel_check
    from chowder.arrow._producer.document_remote import RemoteDocumentCompute

    started = [threading.Event(), threading.Event()]
    ended = [threading.Event(), threading.Event()]
    a, b = _lane_server(), _lane_server()

    def waits_for_cancellation(index):
        def pages(*args, **kwargs):
            cancelled = capture_cancel_check()
            started[index].set()
            try:
                while not cancelled():
                    time.sleep(0.01)
            finally:
                ended[index].set()
            yield from ()

        return pages

    for index, (server, _, _) in enumerate((a, b)):
        server._parse_pages = waits_for_cancellation(index)
    with _lane_servers(a, b) as (first, second):
        exchange = RemoteDocumentCompute(first).open_stream(window=2, limit=None, filters=None)
        exchange.add_lane(second, 2)
        assert all(event.wait(5) for event in started)
        exchange.close()
        # Both lanes' servers see cancellation on close, while Python still holds the handle.
        assert ended[0].wait(5) and ended[1].wait(5)
        with pytest.raises(RuntimeError, match="no more lanes"):
            exchange.add_lane(second, 2)


def test_a_lane_is_retried_while_every_sender_waits_on_a_stalled_server(monkeypatch):
    """The first server stops granting, so every source worker blocks and none submits again.
    The retry of an unavailable lane must not wait for a submission: the next attempt finds the
    second server, and the query finishes there while the first server is still stalled."""
    from chowder.arrow._producer import document

    monkeypatch.setattr(document, "LANE_RETRY_S", 0.1)
    stalled = threading.Event()
    a, b = _lane_server(never_grant=stalled), _lane_server()
    result = {}
    try:
        with _lane_servers(a, b) as (first, second):
            lanes = _Lanes([None, second], limit=2)

            def query():
                result["value"] = _lane_query([first], lanes, 24)

            running = threading.Thread(target=query, daemon=True)
            running.start()
            running.join(20)
            assert not running.is_alive(), "the query waited on the stalled server"
    finally:
        stalled.set()
    names, rows = result["value"]
    assert rows == sorted(names)
    assert lanes.attempts >= 2 and lanes.acquired == [second]
    assert sorted(b[2]) == sorted(names) and a[2] == []


def test_growth_continues_after_an_added_lane_also_stalls():
    """Every source worker blocks on the first server, which grants nothing, and the second
    lane's server grants nothing either. No submission will come, so growth must continue from
    the added lane itself: the third server is requested and the query finishes there."""
    stalled = threading.Event()
    a = _lane_server(never_grant=stalled)
    b = _lane_server(never_grant=stalled)
    c = _lane_server()
    result = {}
    try:
        with _lane_servers(a, b, c) as (first, second, third):
            lanes = _Lanes([second, third], limit=3)
            acquire = lanes.acquire

            def slow_acquire():
                # Every source worker submits and blocks before the second lane arrives, so
                # no later submission can be what asks for the third.
                time.sleep(1.0)
                return acquire()

            lanes.acquire = slow_acquire

            def query():
                result["value"] = _lane_query([first], lanes, 24)

            running = threading.Thread(target=query, daemon=True)
            running.start()
            running.join(20)
            assert not running.is_alive(), "growth stopped after the second lane"
    finally:
        stalled.set()
    names, rows = result["value"]
    assert rows == sorted(names)
    assert lanes.acquired == [second, third]
    assert sorted(c[2]) == sorted(names)


@pytest.mark.parametrize(
    "extra", [None, "duplicate_failure", "page_after_failure", "failure_after_page"]
)
def test_remote_document_failure_is_visible_uncached_and_terminal(tmp_path, extra):
    from chowder._cache import _results as cache
    from chowder.arrow._producer.document import _document_failure_batches

    def respond(name):
        failure = _document_failure_batches(source=name, error="decompose: PdfiumError: bad PDF")[0]
        if extra == "failure_after_page":
            yield _page(name)
        yield failure
        if extra == "duplicate_failure":
            yield failure
        if extra == "page_after_failure":
            yield _page(name)
        yield name

    digest = cache.sha256_of_bytes(b"bad PDF")
    batches, done, error = _run_stream(
        respond, [("bad.pdf", b"bad PDF", digest)], cache_dir=tmp_path
    )
    if extra is None:
        assert error is None
        assert len(batches) == 1 and batches[0].num_rows == 1
        assert batches[0].to_pylist()[0]["metadata"]["cached"] is False
        assert done == [("bad.pdf", 1, True)]
    else:
        assert isinstance(error, ValueError)
        assert "invalid remote document" in str(error)
    assert cache.open_reader(digest, cache_dir=tmp_path) is None
