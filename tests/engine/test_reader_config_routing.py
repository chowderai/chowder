"""The backend must bind source policy, not reinterpret it as a model knob.

These are routing tests; producer lifecycle tests exercise actual W admission.
Keep the provider factory boundary so planning cannot accidentally execute reads.
"""

from types import SimpleNamespace

import pytest
from chowder import _native
from chowder.arrow._producer import document, image, media
from chowder.engine import _backends
from chowder.reader_config import ReaderConfig


@pytest.mark.parametrize("width", [None, 1, 4, 8])
def test_engine_routes_canonical_reader_request(tmp_path, monkeypatch, width):
    import chowder

    monkeypatch.delenv("CHOWDER_REMOTE", raising=False)
    request = None if width is None else chowder.ReaderConfig(source_concurrency=width)
    with chowder.Engine(
        cache_dir=str(tmp_path / "cache"),
        reader_config=request,
        progress=False,
    ) as engine:
        expected = width or 4
        assert engine._whisper_runtime_state.media_window == expected
        expected_reader = request or ReaderConfig()
        assert engine._backend._reader_config == expected_reader
        assert engine._whisper_runtime_state._reader_config == expected_reader
        # Construction and status must stay model-lazy, even with a wider request.
        assert engine._whisper_runtime_state._plans == {}
        assert engine._host.runtime_status() == {}
        assert engine.status()["reader_config"] == {"requested": {"source_concurrency": width or 4}}
        assert engine._whisper_runtime_state._plans == {}


@pytest.mark.parametrize("width", [None, 1, 4, 8])
def test_remote_engine_routes_canonical_reader_request(tmp_path, width):
    import chowder
    from chowder.whisper.planning import RemoteWhisperRuntimeState

    with chowder.Engine(
        location="grpc://127.0.0.1:1",
        cache_dir=str(tmp_path / "cache"),
        reader_config=None if width is None else {"source_concurrency": width},
        progress=False,
    ) as engine:
        assert engine._reader_config == ReaderConfig(source_concurrency=width or 4)
        # The remote backend carries only an explicit request: an unconfigured remote document
        # or media read uses the server's advertised window, not the local default.
        expected = None if width is None else ReaderConfig(source_concurrency=width)
        assert engine._backend._reader_config == expected
        assert isinstance(engine._whisper_runtime_state, RemoteWhisperRuntimeState)
        assert engine._host is None


def test_invalid_engine_reader_request_fails_before_creating_cache(tmp_path):
    import chowder

    root = tmp_path / "cache"
    with pytest.raises(ValueError, match=r"reader\.source_concurrency"):
        chowder.Engine(cache_dir=str(root), reader_config={"source_concurrency": 0})
    assert not root.exists()


@pytest.mark.parametrize("width", [None, 1, 4, 8])
def test_reference_server_uses_engine_source_policy(tmp_path, width):
    from chowder.engine._flight import build_flight_server
    from chowder.model_runtime import normalize_local_runtime
    from chowder.serving import SecurityConfig

    request = None if width is None else {"source_concurrency": width}
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        reader_config=request,
        local_runtime=normalize_local_runtime(None),
    )
    try:
        expected = width or 4
        assert server._whisper_runtime.media_window == expected
        expected_reader = ReaderConfig(source_concurrency=width or 4)
        assert server._reader_config == expected_reader
        assert server._whisper_runtime._reader_config == expected_reader
        assert server._whisper_runtime._plans == {}, "configuration must not resolve a model"
        assert not (tmp_path / "cache").exists()
    finally:
        server.shutdown()


@pytest.mark.parametrize("kind", ["document"])
@pytest.mark.parametrize("width", [1, 4, 8])
def test_reference_server_forwards_source_policy_to_shared_reader(monkeypatch, kind, width):
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    calls = []

    def producer(sources, **kwargs):
        calls.append((list(sources), kwargs))
        return iter(())

    module = {"document": document, "image": image, "audio": media, "video": media}[kind]
    monkeypatch.setattr(module, f"iter_{kind}_batches_from_blobs", producer)
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        reader_config={"source_concurrency": width},
    )
    try:
        assert (
            list(
                server._parse_pages(kind, iter([("source", b"bytes")]), columns=["source"], limit=2)
            )
            == []
        )
        assert calls[0][0] == [("source", b"bytes")]
        assert calls[0][1]["_reader_config"] == ReaderConfig(source_concurrency=width)
        assert "prefetch" not in calls[0][1], "fetch lookahead must not override source policy"
        assert calls[0][1]["limit"] == 2
    finally:
        server.shutdown()


def test_invalid_reference_server_policy_fails_before_binding():
    from chowder.engine._flight import ChowderFlightServer

    # An invalid location would raise a Flight/URI error if native construction ran first.
    with pytest.raises(ValueError, match=r"reader\.source_concurrency"):
        ChowderFlightServer("not-a-flight-location", reader_config={"source_concurrency": 0})


@pytest.mark.parametrize("width", [1, 2, 4])
def test_image_reader_bounds_processing_and_replenishes_a_freed_slot(monkeypatch, width):
    """The image producer admits at most `source_concurrency` sources at once and refills a freed
    slot at once (clients read images in every execution mode)."""
    import io
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    payloads = []
    for index in range(width + 2):
        buffer = io.BytesIO()
        Image.new("RGB", (2, 3), (index, 40, 80)).save(buffer, format="PNG")
        payloads.append(buffer.getvalue())
    identities = {payload: index for index, payload in enumerate(payloads)}
    started = [threading.Event() for _ in payloads]
    release = [threading.Event() for _ in payloads]
    lock = threading.Condition()
    active = peak = 0
    native_probe = _native.probe_images

    def probe(values, transcode):
        nonlocal active, peak
        assert len(values) == 1
        index = identities[values[0]]
        with lock:
            active += 1
            peak = max(peak, active)
        started[index].set()
        try:
            assert release[index].wait(5), "test did not release the native-probe boundary"
            return native_probe(values, transcode)
        finally:
            with lock:
                active -= 1
                lock.notify_all()

    monkeypatch.setattr(_native, "probe_images", probe)
    pages = image.iter_image_batches_from_blobs(
        iter((f"{i}.png", data) for i, data in enumerate(payloads)),
        columns=["source", "image", "width"],
        limit=None,
        _reader_config=ReaderConfig(source_concurrency=width),
    )
    with ThreadPoolExecutor(max_workers=1) as consumer:
        first = consumer.submit(next, pages)
        try:
            assert all(event.wait(2) for event in started[:width])
            assert not started[width].is_set(), "reader exceeded its source window"
            release[width - 1].set()
            batch = first.result(timeout=2)
            assert batch.column("source").to_pylist() == [f"{width - 1}.png"]
            assert batch.column("width").to_pylist() == [2]
            assert started[width].wait(2), "free slot waited for the other sources"
            assert peak == width
        finally:
            for event in release:
                event.set()
            first.result(timeout=2)
            pages.close()
    # Closing cancels admission, but an already-running native call retires
    # cooperatively. Observe retirement rather than requiring synchronous close.
    with lock:
        assert lock.wait_for(lambda: active == 0, timeout=3), "image workers did not retire"


@pytest.mark.parametrize("width", [None, 1, 4, 8])
@pytest.mark.parametrize("scheme", ["local", "hf", "s3"])
@pytest.mark.parametrize("kind", ["document", "image", "audio", "video"])
def test_local_backend_preserves_reader_request_at_every_source_route(
    monkeypatch, width, scheme, kind
):
    _assert_routing(monkeypatch, width, scheme, kind, remote=False)


@pytest.mark.parametrize("width", [None, 1, 4, 8])
@pytest.mark.parametrize("scheme", ["local", "hf", "s3"])
@pytest.mark.parametrize("kind", ["audio", "video"])
def test_remote_media_backend_preserves_reader_request_without_local_model_config(
    monkeypatch, width, scheme, kind
):
    _assert_routing(monkeypatch, width, scheme, kind, remote=True)


def _assert_routing(monkeypatch, width, scheme, kind, *, remote):
    request = None if width is None else ReaderConfig(source_concurrency=width)
    calls = []
    listings = []
    runtime = object()
    suffix = {"document": "pdf", "image": "png", "audio": "wav", "video": "mp4"}[kind]
    path = {
        "local": f"/tmp/reader-routing/*.{suffix}",
        "hf": f"hf://buckets/test/readers/*.{suffix}",
        "s3": f"s3://test/readers/*.{suffix}",
    }[scheme]

    def provider(_schema, factory, *_args):
        return factory

    def listing(*_args):
        listings.append(scheme)
        return iter(())

    def producer(source, **kwargs):
        calls.append((source, kwargs))
        return iter(())

    monkeypatch.setattr(_native, "PyGenProvider", provider)
    monkeypatch.setattr(_backends, "_resolve_remote_config", lambda _glob: {})
    monkeypatch.setattr(_backends, "_remote_blobs", listing)
    monkeypatch.setattr(_backends, "_hf_blobs", listing)
    module = {"document": document, "image": image, "audio": media, "video": media}[kind]
    name = f"iter_{kind}_batches"
    monkeypatch.setattr(module, name, producer)
    monkeypatch.setattr(module, name + "_from_blobs", producer)

    options = dict(cache_dir=None, whisper_runtime=runtime, reader_config=request)
    backend = (
        _backends.RemoteBackend("https://test.invalid:8815", token="test-token", **options)
        if remote
        else _backends.LocalBackend(**options)
    )
    factory = backend.make_provider(kind, path, window_s=7)
    assert calls == []
    assert listings == []
    hints = SimpleNamespace(columns=["source"], limit=3, budget=None, filters=[], progress=None)
    for _ in range(2):
        reader = factory(hints)
        before = len(calls)
        assert list(reader) == []
        assert len(calls) == before + 1
        source, kwargs = calls[-1]
        assert kwargs["_reader_config"] is request
        assert kwargs["columns"] == ["source"]
        assert kwargs["limit"] == 3
        if scheme == "local":
            assert source == path
        if kind in {"audio", "video"}:
            assert kwargs["_whisper_runtime"] is runtime
            assert kwargs["window_s"] == 7
            assert kwargs["compute_endpoint"] == ("https://test.invalid:8815" if remote else None)
            assert kwargs["compute_token"] == ("test-token" if remote else None)
    assert len(listings) == (0 if scheme == "local" else 2)
