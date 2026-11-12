"""Bounded source conveyor and cancellation; no media/model or batch ABI required."""

import io
import threading
import time
import wave

import pyarrow as pa
import pytest
from chowder._cancel import is_cancelled
from chowder.arrow._producer.shared import _BLOB_OUT_QUEUE_MAX, _parallel_source_stream
from chowder.reader_config import ReaderConfig


def test_projected_blob_sources_use_reader_source_window(monkeypatch):
    from chowder.arrow._producer import media_stream
    from chowder.arrow._producer.shared import BlobSource

    payload = io.BytesIO()
    with wave.open(payload, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0" * 3200)
    data = payload.getvalue()
    second = threading.Event()

    def first_open():
        assert second.wait(3), "projected blob reads were serialized"
        return io.BytesIO(data)

    def second_open():
        second.set()
        return io.BytesIO(data)

    def forbidden(*_args, **_kwargs):
        pytest.fail("projected read must not load Whisper or fetch the whole object")

    monkeypatch.setattr(media_stream, "local_transcriber", forbidden)
    sources = [
        BlobSource("one.wav", forbidden, open_handle=first_open),
        BlobSource("two.wav", forbidden, open_handle=second_open),
    ]
    rows = pa.Table.from_batches(
        list(
            media_stream.iter_blob_sources(
                sources,
                "audio",
                columns=["window_number"],
                _reader_config=ReaderConfig(source_concurrency=2),
            )
        )
    )
    assert rows.num_rows == 2


@pytest.mark.parametrize(
    "requested,limit,expected", [(None, None, 4), (8, None, 8), (8, 2, 2), (1, None, 1)]
)
def test_source_window_honors_explicit_capacity(monkeypatch, requested, limit, expected):
    from types import SimpleNamespace

    from chowder.arrow._producer import media_stream, shared

    seen = []

    def inspect(_sources, _per_source, *, window, **_kwargs):
        seen.append(window() if callable(window) else window)
        yield from ()

    monkeypatch.setattr(shared, "_parallel_source_stream", inspect)
    runtime = SimpleNamespace(media_window=1, effective_media_window=lambda _: 1)
    list(
        media_stream.iter_sources(
            [],
            "audio",
            limit=limit,
            _whisper_runtime=runtime,
            _reader_config=ReaderConfig(source_concurrency=requested) if requested else None,
        )
    )
    assert seen == [expected]


def test_effective_capacity_widens_before_first_source_finishes():
    proven = threading.Event()
    second_started = threading.Event()

    def source(value):
        if value == 1:
            proven.set()
            assert second_started.wait(3), "capacity widening waited for source completion"
        else:
            second_started.set()
        for index in range(2):
            yield pa.record_batch({"source": [value], "index": [index]})

    batches = list(
        _parallel_source_stream(
            [1, 2, 3],
            source,
            window=lambda: 2 if proven.is_set() else 1,
        )
    )
    rows = pa.Table.from_batches(batches).to_pylist()
    assert len(rows) == 6
    for value in (1, 2, 3):
        assert [r["index"] for r in rows if r["source"] == value] == [0, 1]


def test_consumer_close_reaches_an_active_source_cancel_check():
    blocked = threading.Event()
    acknowledged = threading.Event()

    def source(_value):
        yield pa.record_batch({"value": [1]})
        blocked.set()
        deadline = time.monotonic() + 3
        while not is_cancelled() and time.monotonic() < deadline:
            time.sleep(0.01)
        if is_cancelled():
            acknowledged.set()

    reader = _parallel_source_stream([1], source, window=lambda: 1)
    assert next(reader).num_rows == 1
    assert blocked.wait(1)
    reader.close()
    assert acknowledged.is_set(), "consumer close did not reach the active work"


def test_slow_consumer_bounds_source_read_ahead_independent_of_corpus_size():
    lock = threading.Lock()
    filled = threading.Event()
    produced = 0
    # One batch delivered, the fixed queue, one un-emitted batch per worker.
    bound = 1 + _BLOB_OUT_QUEUE_MAX + 4

    def source(value):
        nonlocal produced
        for index in range(10000):
            with lock:
                produced += 1
                if produced >= bound:
                    filled.set()
            yield pa.record_batch({"source": [value], "index": [index]})

    reader = _parallel_source_stream(range(10000), source, window=lambda: 4)
    assert next(reader).num_rows == 1
    try:
        assert filled.wait(2), "test did not fill the bounded conveyor"
        # Producers cannot advance again until the consumer drains the queue.
        time.sleep(0.1)
        with lock:
            assert produced == bound
    finally:
        reader.close()


def test_source_failure_cancels_native_checks_in_sibling_workers():
    started = threading.Event()
    acknowledged = threading.Event()

    def source(value):
        if value == 0:
            started.set()
            deadline = time.monotonic() + 3
            while not is_cancelled() and time.monotonic() < deadline:
                time.sleep(0.01)
            if is_cancelled():
                acknowledged.set()
        else:
            assert started.wait(1)
            raise ValueError("broken media source")
        yield pa.record_batch({"value": [value]})

    with pytest.raises(ValueError, match="broken media source"):
        list(_parallel_source_stream([0, 1], source, window=lambda: 2))
    assert acknowledged.is_set(), "sibling failure did not reach an active native cancel check"


@pytest.mark.parametrize("kind", ["audio", "video"])
@pytest.mark.parametrize(
    "requested,backend,limit,expected", [(4, 8, None, 4), (8, 2, None, 8), (4, 8, 1, 1)]
)
def test_reader_window_is_independent_of_model_window_and_preserves_limit(
    monkeypatch, kind, requested, backend, limit, expected
):
    from types import SimpleNamespace

    from chowder.arrow._producer import media_stream, shared

    seen = []

    def inspect(_sources, _per_source, *, window, **_kwargs):
        seen.append(window() if callable(window) else window)
        yield from ()

    monkeypatch.setattr(shared, "_parallel_source_stream", inspect)
    runtime = SimpleNamespace(media_window=backend, effective_media_window=lambda _: backend)
    list(
        media_stream.iter_sources(
            [],
            kind,
            limit=limit,
            _whisper_runtime=runtime,
            _reader_config=ReaderConfig(source_concurrency=requested),
        )
    )
    assert seen == [expected]


@pytest.mark.parametrize("kind", ["audio", "video"])
@pytest.mark.parametrize("server_limit,expected", [(None, 8), (1, 1), (3, 3), (16, 8)])
def test_remote_reader_uses_independent_server_source_ceiling_once(
    monkeypatch, kind, server_limit, expected
):
    from chowder.arrow._producer import media_stream, media_wire, shared

    snapshots, seen = [], []
    snapshot = {"limits": {} if server_limit is None else {"media_source_window": server_limit}}

    def discover(*args):
        snapshots.append(snapshot)
        return snapshot

    def inspect(_sources, _per_source, *, window, **kwargs):
        seen.append(window() if callable(window) else window)
        yield from ()

    monkeypatch.setattr(media_wire, "media_capabilities", discover)
    monkeypatch.setattr(shared, "_parallel_source_stream", inspect)
    list(
        media_stream.iter_sources(
            [],
            kind,
            columns=["source"],
            compute_endpoint="unused",
            _reader_config=ReaderConfig(source_concurrency=8),
        )
    )
    assert seen == [expected]
    assert snapshots == [snapshot]


@pytest.mark.parametrize("kind", ["audio", "video"])
@pytest.mark.parametrize(
    "server_limit,limit,expected",
    [(None, None, 4), (1, None, 1), (64, None, 64), (64, 3, 3), (1000, None, 64)],
)
def test_unconfigured_remote_reader_admits_the_server_source_window(
    monkeypatch, kind, server_limit, limit, expected
):
    """Without a ReaderConfig the server's advertised window is the request, not the local four,
    up to the client's own ceiling; a server that advertises none keeps the default, and LIMIT
    still bounds admission."""
    from chowder.arrow._producer import media_stream, media_wire, shared

    snapshot = {"limits": {} if server_limit is None else {"media_source_window": server_limit}}
    seen = []

    def inspect(_sources, _per_source, *, window, **kwargs):
        seen.append(window() if callable(window) else window)
        yield from ()

    monkeypatch.setattr(media_wire, "media_capabilities", lambda *_args: snapshot)
    monkeypatch.setattr(shared, "_parallel_source_stream", inspect)
    list(
        media_stream.iter_sources(
            [], kind, columns=["source"], compute_endpoint="unused", limit=limit
        )
    )
    assert seen == [expected]


@pytest.mark.parametrize("kind", ["audio", "video"])
@pytest.mark.parametrize("blob", [False, True])
def test_projected_reader_window_does_not_resolve_whisper_or_inherit_fetch_window(
    monkeypatch, kind, blob
):
    from chowder.arrow._producer import media_stream, shared

    seen = []

    def inspect(_sources, _per_source, *, window, **_kwargs):
        seen.append(window() if callable(window) else window)
        yield from ()

    class ForbiddenRuntime:
        def __getattr__(self, name):
            pytest.fail(f"projected scan accessed Whisper: {name}")

    monkeypatch.setenv("CHOWDER_REMOTE_PREFETCH", "1")
    monkeypatch.setattr(shared, "_parallel_source_stream", inspect)
    read = media_stream.iter_blob_sources if blob else media_stream.iter_sources
    list(
        read(
            [],
            kind,
            columns=["source"],
            _whisper_runtime=ForbiddenRuntime(),
            _reader_config=ReaderConfig(source_concurrency=4),
        )
    )
    assert seen == [4]


def test_source_replenishes_without_waiting_for_another_sources_retirement():
    retiring = threading.Event()
    replacement = threading.Event()
    release = threading.Event()
    errors = []

    def source(value):
        try:
            if value == 1:
                assert retiring.wait(2)
            if value == 2:
                replacement.set()
            yield pa.record_batch({"value": [value]})
        finally:
            if value == 0:
                retiring.set()
                assert release.wait(3), "test did not release retirement gate"

    def consume():
        try:
            rows = pa.Table.from_batches(list(_parallel_source_stream(range(3), source, window=2)))
            assert sorted(rows.column("value").to_pylist()) == [0, 1, 2]
        except BaseException as error:
            errors.append(error)

    consumer = threading.Thread(target=consume)
    consumer.start()
    try:
        assert replacement.wait(2), "one retiring source imposed a group barrier"
    finally:
        release.set()
        consumer.join(3)
    assert not consumer.is_alive()
    assert not errors


@pytest.mark.parametrize("window", [1, 2, 8])
def test_source_slot_stays_owned_until_iterator_cleanup_finishes(window):
    lock = threading.Lock()
    full = threading.Event()
    release = threading.Event()
    admitted = []
    errors = []

    def source(value):
        with lock:
            admitted.append(value)
            if len(admitted) == window:
                full.set()
        try:
            yield pa.record_batch({"value": [value]})
        finally:
            assert release.wait(3), "test did not release resource retirement"

    def consume():
        try:
            list(_parallel_source_stream(range(window + 1), source, window=window))
        except BaseException as error:
            errors.append(error)

    consumer = threading.Thread(target=consume)
    consumer.start()
    try:
        assert full.wait(2)
        with lock:
            assert len(admitted) == window
    finally:
        release.set()
        consumer.join(3)
    assert not consumer.is_alive()
    assert not errors
    assert len(admitted) == window + 1


def test_native_query_token_is_captured_before_thread_transfer(monkeypatch):
    from chowder._cancel import _token

    owner = threading.get_ident()
    token = threading.Event()
    acknowledged = threading.Event()

    # A native query scope is thread-local; copying Python ContextVars alone
    # cannot find it on the new producer thread.
    monkeypatch.setattr(
        _token,
        "_capture_current_cancel_token",
        lambda: token if threading.get_ident() == owner else None,
    )

    def source(_value):
        yield pa.record_batch({"value": [1]})
        deadline = time.monotonic() + 2
        while not is_cancelled() and time.monotonic() < deadline:
            time.sleep(0.01)
        if is_cancelled():
            acknowledged.set()

    reader = _parallel_source_stream([1], source, window=1)
    assert next(reader).num_rows == 1
    try:
        token.set()
        assert acknowledged.wait(1), "native query cancellation was lost at the thread boundary"
    finally:
        reader.close()


@pytest.mark.parametrize("window", [1, 4])
def test_close_retires_source_listing_after_active_iterators(window):
    events = []
    all_started = threading.Event()
    lock = threading.Lock()
    started = 0

    def sources():
        try:
            yield from range(1000)
        finally:
            events.append("listing_closed")

    def source(value):
        nonlocal started
        with lock:
            started += 1
            if started == window:
                all_started.set()
        try:
            yield pa.record_batch({"value": [value]})
            deadline = time.monotonic() + 3
            while not is_cancelled() and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            events.append("source_closed")

    listing = sources()  # Retain it: finalization must not depend on refcount/GC.
    reader = _parallel_source_stream(listing, source, window=window)
    assert next(reader).num_rows == 1
    try:
        assert all_started.wait(2)
        reader.close()
        assert events == ["source_closed"] * window + ["listing_closed"]
    finally:
        reader.close()
        listing.close()


def test_late_source_retirement_closes_listing_without_reusing_its_slot(monkeypatch):
    from chowder.arrow._producer import shared

    monkeypatch.setattr(shared, "_TEARDOWN_JOIN_S", 0.05)
    monkeypatch.setattr(shared, "_TEARDOWN_POLL_S", 0.01)
    release = threading.Event()
    blocked = threading.Event()
    listing_closed = threading.Event()
    admitted = []

    def sources():
        try:
            for value in range(3):
                admitted.append(value)
                yield value
        finally:
            listing_closed.set()

    def source(value):
        try:
            yield pa.record_batch({"value": [value]})
        finally:
            blocked.set()
            assert release.wait(3), "test did not release uncooperative cleanup"

    listing = sources()
    reader = _parallel_source_stream(listing, source, window=lambda: 1)
    assert next(reader).num_rows == 1
    try:
        assert blocked.wait(1)
        reader.close()
        assert not listing_closed.is_set(), "listing closed while source still owned its resources"
        assert admitted == [0], "retiring source slot was reused"
        release.set()
        assert listing_closed.wait(1), "last worker did not retire its listing"
    finally:
        release.set()
        reader.close()
        assert listing_closed.wait(2)
        listing.close()


@pytest.mark.parametrize("window", [1, 4])
@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt, SystemExit])
def test_worker_failures_and_control_flow_reach_the_consumer(window, error_type):
    def source(_value):
        raise error_type("source stopped")
        yield  # Make this a generator so failure happens during the source poll.

    with pytest.raises(error_type, match="source stopped"):
        list(_parallel_source_stream([1], source, window=window))
