"""Strong identities for whole sources and ranges; no object-store credentials."""

import http.server
import os
import threading
from functools import partial
from types import SimpleNamespace

import pytest
from chowder._native import RemoteSource
from chowder.arrow._producer.shared import _ObjectStoreReader
from chowder.reader_config import ReaderConfig


@pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_HF_NETWORK") != "1",
    reason="set CHOWDER_TEST_HF_NETWORK=1 for the public HF revision gate",
)
def test_hf_encoded_revision_reads_native_parquet_and_complete_payload(tmp_path):
    import chowder
    from chowder.engine._backends import _hf_blobs

    uri = "hf://datasets/google/boolq@refs/convert/parquet/default/validation/0000.parquet"
    blobs = list(_hf_blobs(uri, frozenset({"parquet"})))
    assert len(blobs) == 1
    payload = blobs[0].read()
    assert len(payload) == 1_257_630
    assert payload[:4] == payload[-4:] == b"PAR1"
    with chowder.Engine(cache_dir=str(tmp_path / "cache"), progress=False) as engine:
        for _ in range(2):
            result = engine.sql(
                f"SELECT passage, question, answer FROM read_parquet('{uri}')"
            ).to_arrow_table()
            assert result.num_rows == 3_270
            assert all(result.column(name).null_count == 0 for name in result.column_names)


def test_local_ranges_do_not_move_a_shared_descriptor(monkeypatch, tmp_path):
    from chowder.arrow._producer import media_stream
    from chowder.arrow._producer.shared import BlobSource

    path = tmp_path / "clip.mp4"
    path.write_bytes(b"0123456789")
    checked = []
    handles = []

    def open_handle():
        handle = path.open("rb")
        handles.append(handle)
        return handle

    def inspect(read_at, _size, _name, _kind, _scan, _transcriber, **kwargs):
        fd = os.dup(handles[-1].fileno())
        try:
            os.lseek(fd, 7, os.SEEK_SET)
            assert read_at(1, 3) == b"123"
            assert os.lseek(fd, 0, os.SEEK_CUR) == 7
            assert os.read(fd, 2) == b"78"
            checked.append(True)
        finally:
            os.close(fd)
        yield from ()

    monkeypatch.setattr(media_stream, "source_batches", inspect)
    monkeypatch.setattr(os, "pread", lambda *_: pytest.fail("Python local byte-read hot path"))
    source = BlobSource(str(path), lambda: pytest.fail("whole file read"), open_handle=open_handle)
    assert list(media_stream.iter_sources([source], "video", columns=["image"])) == []
    assert checked == [True]


def test_cloud_upload_reads_local_bytes_through_the_same_native_source(monkeypatch, tmp_path):
    from chowder.arrow._producer import media_replay, media_stream, media_wire
    from chowder.arrow._producer.shared import BlobSource

    path = tmp_path / "clip.mp4"
    path.write_bytes(b"0123456789")
    checked = []

    def upload(read_at, size, *_args, **kwargs):
        assert size == 10 and read_at(2, 3) == b"234"
        kwargs["validate_source"]()
        checked.append(True)
        yield from ()

    monkeypatch.setattr(os, "pread", lambda *_: pytest.fail("Python local byte-read hot path"))
    monkeypatch.setattr(media_wire, "media_capabilities", lambda *_: {})
    monkeypatch.setattr(media_replay, "cached_complete_remote_batches", upload)
    source = BlobSource(
        str(path), lambda: pytest.fail("whole file read"), open_handle=lambda: path.open("rb")
    )
    assert (
        list(
            media_stream.iter_sources(
                [source],
                "video",
                columns=["image"],
                compute_endpoint="unused",
                _reader_config=ReaderConfig(source_concurrency=1),
            )
        )
        == []
    )
    assert checked == [True]


@pytest.mark.parametrize(
    "etag,version,cacheable",
    [
        ('"strong"', None, True),
        ('W/"weak"', None, False),
        (None, "immutable-version", True),
        (None, None, False),
    ],
)
def test_reader_only_exposes_strong_cache_identity(etag, version, cacheable):
    calls = []
    remote = SimpleNamespace(
        open_byte_source=lambda listed: (
            calls.append(listed) or SimpleNamespace(read_at=lambda *_: b"abc")
        ),
        get_range=lambda *args: b"abc",
    )
    with _ObjectStoreReader(remote, "s3://b/clip", 3, etag=etag, version=version) as reader:
        assert bool(reader.cache_identity) == cacheable
        assert reader.read(3) == b"abc"
    assert calls == [("s3://b/clip", 3, etag, version, None)]


@pytest.mark.parametrize("etag", [None, '"v1"'])
def test_native_mismatch_never_silently_downgrades_to_unpinned_reads(etag):
    with pytest.raises(AttributeError, match="open_byte_source"):
        _ObjectStoreReader(SimpleNamespace(get_range=lambda *_: b"bad"), "uri", 3, etag=etag)


def test_hf_media_opener_uses_fresh_response_identity_and_shared_reader(monkeypatch):
    import chowder._native
    from chowder.engine._backends import _open_hf_media

    calls = []
    url = "https://huggingface.co/buckets/test/media/resolve/clip.wav"

    class Source:
        def head(self, selected_url):
            assert selected_url == url
            return url, 3, '"fresh-content"', None, None

        def open_byte_source(self, listed):
            calls.append(listed)
            return SimpleNamespace(read_at=lambda *_: b"abc")

    monkeypatch.setattr(chowder._native, "RemoteSource", lambda *_: pytest.fail("per-file client"))
    with _open_hf_media(Source(), url) as reader:
        assert isinstance(reader, _ObjectStoreReader)
        assert reader._readahead == 5 * 1024 * 1024
        assert reader.cache_identity and reader.read(3) == b"abc"
    assert calls == [(url, 3, '"fresh-content"', None, None)]


def test_hf_sources_share_client_preserve_fresh_opens_and_encode_keys_once(monkeypatch):
    import urllib.parse

    import chowder._native
    import huggingface_hub
    from chowder.engine._backends import _hf_blobs

    names = ["a[ b%20.wav", "c#d+.wav"]
    payloads = dict.fromkeys(names, b"abc")
    requests, heads, clients = [], [], []
    etag = '"old"'

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_HEAD(self):
            heads.append(self.path)
            assert urllib.parse.unquote(self.path[1:]) in payloads
            self.send_response(200)
            self.send_header("Content-Length", "3")
            self.send_header("ETag", etag)
            self.end_headers()

        def do_GET(self):
            requests.append(self.path)
            payload = payloads[urllib.parse.unquote(self.path[1:])]
            assert self.headers.get("If-Match") == etag
            ranged = self.headers.get("Range") is not None
            if ranged:
                assert self.headers["Range"] == "bytes=0-2"
            self.send_response(206 if ranged else 200)
            if ranged:
                self.send_header("Content-Range", "bytes 0-2/3")
            self.send_header("Content-Length", "3")
            self.send_header("ETag", etag)
            self.end_headers()
            self.wfile.write(payload)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}"

        class HF:
            def glob(self, _glob, detail):
                return {name: {"type": "file", "size": 3, "xet_hash": "old"} for name in names}

            def url(self, path):
                return f"{base}/{urllib.parse.quote(path)}"

        native_source = chowder._native.RemoteSource

        def source(url, config):
            client = native_source.from_url(url, config)
            clients.append(client)
            return client

        from tests._hf_source_stubs import install_inline_hf_worker

        install_inline_hf_worker(monkeypatch)
        monkeypatch.setattr(huggingface_hub, "HfFileSystem", HF)
        monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
        monkeypatch.setattr(chowder._native, "RemoteSource", SimpleNamespace(from_url=source))
        try:
            blobs = list(_hf_blobs("hf://buckets/test/media/*.wav", frozenset({"wav"})))
            assert len(clients) == 1 and not heads and not requests
            assert [blob.read() for blob in blobs] == [b"abc", b"abc"]
            assert not heads  # Complete-object reads use the existing listing identity.
            etag = '"fresh"'
            for blob in blobs:
                assert blob.open_handle is not None
                with blob.open_handle() as reader:
                    assert reader.read(3) == b"abc"
            assert len(clients) == 1
            assert [urllib.parse.unquote(path[1:]) for path in heads] == names
            assert [urllib.parse.unquote(path[1:]) for path in requests] == names * 2
            with pytest.raises(ValueError, match="not under"):
                clients[0].uri_from_url("https://elsewhere.invalid/secret")
            with pytest.raises(ValueError, match="not under"):
                clients[0].head("https://elsewhere.invalid/secret")
            assert len(heads) == 2  # Rejected authorities made no requests.
            # Fresh HEADs do not consume the source's independent literal listing.
            assert next(clients[0])[0] == f"{base}/{names[0]}"
            assert [urllib.parse.unquote(path[1:]) for path in heads] == [*names, names[0]]
        finally:
            server.shutdown()
            worker.join(timeout=2)


@pytest.mark.parametrize("honor_condition", [True, False])
@pytest.mark.parametrize("source_form", ["retained_client", "owned_native"])
def test_native_ranges_reject_an_object_changed_since_listing(honor_condition, source_form):
    etag = '"v1"'
    requests = []
    heads = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_HEAD(self):
            heads.append(True)
            self.send_response(200)
            self.send_header("Content-Length", "6")
            self.send_header("ETag", etag)
            self.end_headers()

        def do_GET(self):
            requests.append(dict(self.headers))
            if honor_condition and self.headers.get("If-Match") != etag:
                self.send_response(412)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            assert self.headers["Range"] == "bytes=0-2"
            self.send_response(206)
            self.send_header("Content-Range", "bytes 0-2/6")
            self.send_header("Content-Length", "3")
            self.send_header("ETag", etag)
            self.end_headers()
            self.wfile.write(b"abc")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        uri = f"http://127.0.0.1:{server.server_port}/clip.wav"
        source = RemoteSource(uri)
        listed = next(source)
        _, size, listed_etag, _version, _modified = listed
        assert listed_etag == '"v1"'
        if source_form == "owned_native":
            owned = source.open_byte_source(listed)
            assert owned.size == size
            del source  # Byte ownership must not depend on the listing object's lifetime.
            read = partial(owned.read_at, 0, 3)
            with pytest.raises(ValueError, match="range exceeds pinned"):
                owned.read_at(size, 1)
        else:
            read = partial(source.open_byte_source(listed).read_at, 0, 3)
        assert read() == b"abc"
        etag = '"v2"'
        with pytest.raises(OSError, match=r"(?i)(412|precondition|pinned identity)"):
            read()
        assert len(requests) == 2
        assert len(heads) == 1, "source retention/range reads must not add HEAD requests"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


@pytest.mark.parametrize("extension", ["pdf", "png"])
@pytest.mark.parametrize("honor_condition", [True, False])
@pytest.mark.parametrize("source_kind", ["http", "hf_repo", "hf_bucket"])
def test_complete_blob_reads_pin_identity_without_requiring_http_ranges(
    extension, honor_condition, source_kind, monkeypatch
):
    import huggingface_hub
    from chowder.engine._backends import _hf_blobs, _remote_blobs

    etag = '"v1"'
    heads = []
    requests = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_HEAD(self):
            heads.append(True)
            self.send_response(200)
            self.send_header("Content-Length", "3")
            self.send_header("ETag", etag)
            self.end_headers()

        def do_GET(self):
            requests.append(dict(self.headers))
            assert "Range" not in self.headers, "whole-source reads need no range support"
            rejected = honor_condition and self.headers.get("If-Match") != etag
            self.send_response(412 if rejected else 200)
            self.send_header("Content-Length", "0" if rejected else "3")
            self.send_header("ETag", etag)
            self.end_headers()
            if not rejected:
                self.wfile.write(b"abc")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        uri = f"http://127.0.0.1:{server.server_port}/source.{extension}"
        if source_kind == "http":
            blobs = list(_remote_blobs(uri, {}, lambda name: name, frozenset({extension})))
        else:

            class HF:
                def info(self, path):
                    return {
                        "name": path.removeprefix("hf://"),
                        "type": "file",
                        "size": 3,
                        "xet_hash": "v1",
                    }

                def url(self, _path):
                    return uri

                def read_bytes(self, _path):
                    pytest.fail("HF payload must use native I/O")

            from tests._hf_source_stubs import install_inline_hf_worker

            install_inline_hf_worker(monkeypatch)
            monkeypatch.setattr(huggingface_hub, "HfFileSystem", HF)
            monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
            namespace = "datasets" if source_kind == "hf_repo" else "buckets"
            blobs = list(
                _hf_blobs(f"hf://{namespace}/org/data/source.{extension}", frozenset({extension}))
            )
        assert len(blobs) == 1 and not requests, "listing must not acquire payloads"
        assert blobs[0].read() == b"abc"
        assert requests[0].get("if-match", requests[0].get("If-Match")) == '"v1"'
        etag = '"v2"'
        with pytest.raises(OSError, match=r"(?i)(412|precondition|pinned identity)"):
            blobs[0].read()
        assert len(requests) == 2
        assert len(heads) == (1 if source_kind == "http" else 0)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


@pytest.mark.skipif(
    not (os.environ.get("CHOWDER_TEST_HF_NETWORK") == "1" and os.environ.get("HF_TOKEN")),
    reason="set CHOWDER_TEST_HF_NETWORK=1 and HF_TOKEN for the approved private HF sources",
)
@pytest.mark.parametrize(
    "pattern,extension",
    [
        ("hf://datasets/chowderai/test-pdfs/doclaynet*.pdf", "pdf"),
        ("hf://buckets/chowderai/test-videos/youtube_XEorvtt7bXs.mp4", "mp4"),
    ],
)
def test_native_complete_hf_payload_matches_upstream(pattern, extension):
    from chowder.engine._backends import _hf_blobs
    from huggingface_hub import HfFileSystem

    blob = next(_hf_blobs(pattern, frozenset({extension})))
    native = blob.read()
    reference = HfFileSystem().read_bytes(blob.name.removeprefix("hf://"))
    assert native and native == reference
