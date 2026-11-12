"""Native seek buffering over real version-pinned HTTP ranges, without codecs."""

import contextlib
import hashlib
import http.server
import threading

import pytest
from chowder._cancel import (
    QueryCancelledError,
    QueryCancelToken,
    bind_cancel_token,
    reset_cancel_token,
)
from chowder._native import RemoteSource, _SourceDigest


@pytest.fixture
def native_source(request):
    # Keep payload and validator independent: codec tests reuse this fixture with
    # media bytes, while source-contract tests vary the HTTP identity.
    options = getattr(request, "param", {})
    data = options.get("data")
    if data is None:
        data = b"x" * options["size"] if "size" in options else bytes(range(128))
    state = {
        "ranges": [],
        "etag": options.get("etag", '"v1"'),
        "short": False,
        "block": False,
        "pause_after": options.get("pause_after"),
        "wrong_resume": options.get("wrong_resume", False),
    }
    entered = threading.Event()
    release = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            if state["etag"] is not None:
                self.send_header("ETag", state["etag"])
            self.end_headers()

        def do_GET(self):
            start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            state["ranges"].append((start, end + 1))
            if options.get("wrong_resume") and len(state["ranges"]) > 1:
                end -= start
                start = 0
            strong = state["etag"] and not state["etag"].startswith("W/")
            if self.headers.get("If-Match") != (state["etag"] if strong else None):
                self.send_response(412)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            block = data[start : end + 1]
            if state["short"]:
                block = block[:-1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(len(block)))
            if state["etag"] is not None:
                self.send_header("ETag", state["etag"])
            self.end_headers()
            if state["block"] and start == 0:
                entered.set()
                release.wait(5)
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                if options.get("disconnect_once") and len(state["ranges"]) == 1:
                    self.wfile.write(block[:8])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                if state["pause_after"] is not None:
                    head, block = block[: state["pause_after"]], block[state["pause_after"] :]
                    self.wfile.write(head)
                    self.wfile.flush()
                    entered.set()
                    release.wait(options.get("pause_timeout", 5))
                self.wfile.write(block)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        remote = RemoteSource(f"http://127.0.0.1:{server.server_port}/source")
        listed = next(remote)
        source = remote.open_byte_source(listed)
        state.update(remote=remote, listed=listed)
        yield source, state, entered, release, data
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(3)


def test_remote_source_exposes_only_pinned_byte_access(native_source):
    source, state, _entered, _release, data = native_source
    remote = state["remote"]
    assert not any(hasattr(remote, name) for name in ("get", "get_range", "size"))
    with pytest.raises(ValueError, match="overflow"):
        source.read_at(2**64 - 1, 1)
    with pytest.raises(ValueError, match="exceeds pinned source size"):
        source.read_at(0, len(data) + 1)
    assert state["ranges"] == [], "invalid ranges must fail before network I/O"
    assert source.read_at(0, 3) == data[:3]


@pytest.mark.parametrize(
    "native_source", [{"etag": etag} for etag in (None, 'W/"weak"', '"v1"')], indirect=True
)
def test_builtin_media_is_native_independently_of_cache_validators(native_source, monkeypatch):
    from chowder.arrow._producer import media_stream
    from chowder.arrow._producer.shared import BlobSource, _ObjectStoreReader

    _source, state, _entered, _release, data = native_source
    uri, size, etag, version, modified = state["listed"]
    target = _ObjectStoreReader(
        state["remote"],
        uri,
        size,
        etag=etag,
        version=version,
        last_modified_ns=modified,
        readahead=8,
    )
    assert target.native_source is not None, "missing validators selected Python decoding"
    assert bool(target.cache_identity) == (etag == '"v1"')
    checked = []

    def process(_read_at, _size, _name, _kind, _scan, _transcriber, **kwargs):
        native = kwargs["native_media"]
        assert native.source is target.native_source
        with contextlib.closing(native.source.open_reader(native.readahead)) as cursor:
            assert cursor.read(1) == data[:1]
            assert state["ranges"] == [(0, len(data))]
        checked.append(True)
        yield from ()

    monkeypatch.setattr(media_stream, "source_batches", process)
    monkeypatch.setattr(
        _ObjectStoreReader, "_fetch_range", lambda *_: pytest.fail("Python decoder byte callback")
    )
    blob = BlobSource(uri, lambda: pytest.fail("whole-source read"), open_handle=lambda: target)
    assert list(media_stream.iter_sources([blob], "video", columns=["image"])) == []
    assert checked == [True]


def test_native_seeks_preserve_read_ahead_and_size_probes(native_source):
    source, state, _entered, _release, data = native_source
    with contextlib.closing(source.open_reader(8)) as reader:
        assert reader.tell() == 0
        assert reader.read(1) == data[:1]
        assert state["ranges"] == [(0, len(data))]
        assert reader.seek(5) == 5
        assert reader.read(2) == data[5:7]
        assert reader.seek(0, 2) == len(data)
        assert reader.read(1) == b""
        assert reader.seek(2) == 2
        assert reader.read(3) == data[2:5]
        assert state["ranges"] == [(0, len(data))], "seek-away/back discarded useful bytes"
        assert reader.seek(20) == 20
        assert reader.read(2) == data[20:22]
        assert state["ranges"] == [(0, len(data)), (20, len(data))]


@pytest.mark.parametrize(
    "native_source", [{"etag": etag} for etag in (None, 'W/"weak"', '"v1"')], indirect=True
)
def test_python_transport_refills_reuse_the_native_authority(native_source):
    from types import SimpleNamespace

    from chowder.arrow._producer.shared import _ObjectStoreReader

    _source, state, _entered, _release, data = native_source
    uri, size, etag, version, modified = state["listed"]
    opens = []

    def open_native(listed):
        opens.append(listed)
        return state["remote"].open_byte_source(listed)

    def old_range(*_args, **_kwargs):
        pytest.fail("range refill rebuilt/bypassed the retained native source")

    remote = SimpleNamespace(open_byte_source=open_native, get_range=old_range)
    with _ObjectStoreReader(
        remote, uri, size, etag=etag, version=version, last_modified_ns=modified, readahead=8
    ) as reader:
        assert reader.read(1) == data[:1]
        reader.seek(16)
        assert reader.read(1) == data[16:17]
        state["short"] = True
        reader.seek(32)
        with pytest.raises(OSError):
            reader.read(1)
    assert opens == [state["listed"]]
    assert state["ranges"] == [(0, 8), (16, 24), (32, 40)]


def test_native_output_blocks_are_bounded_while_http_response_continues(native_source):
    source, state, _entered, _release, data = native_source
    with contextlib.closing(source.open_reader(8)) as reader:
        assert reader.read(0) == b"" and state["ranges"] == []
        blocks = []
        while block := reader.read(2**63):
            assert len(block) <= 8
            blocks.append(block)
        assert b"".join(blocks) == data
        # One bounded HTTP response, consumed in caller-sized blocks. Response
        # span is no longer the output-buffer size; no whole-source collection.
        assert state["ranges"] == [(0, len(data))]
        assert reader.tell() == len(data)


@pytest.mark.parametrize("native_source", [{"pause_after": 8}], indirect=True)
def test_native_response_returns_prefix_and_closes_without_waiting_for_tail(native_source):
    source, state, entered, release, data = native_source
    reader = source.open_reader(8)
    received = []

    def consume_prefix():
        received.append(reader.read(8))
        reader.close()

    worker = threading.Thread(target=consume_prefix, daemon=True)
    worker.start()
    try:
        assert entered.wait(3)
        worker.join(1)
        assert not worker.is_alive(), "prefix delivery or close waited for the whole response"
        assert received == [data[:8]]
        assert state["ranges"] == [(0, len(data))]
    finally:
        release.set()
        worker.join(3)
        reader.close()


@pytest.mark.parametrize(
    "native_source",
    [{"disconnect_once": True}, {"disconnect_once": True, "wrong_resume": True}],
    indirect=True,
)
def test_native_response_reuses_upstream_resume_and_validates_its_range(native_source):
    source, state, _, _, data = native_source
    blocks = []
    expected = (
        pytest.raises(OSError, match="unexpected HTTP range")
        if state["wrong_resume"]
        else contextlib.nullcontext()
    )
    with contextlib.closing(source.open_reader(8)) as reader, expected:
        while block := reader.read(8):
            blocks.append(block)
    assert state["ranges"][0] == (0, len(data))
    assert state["ranges"][1] == (8, len(data)), "upstream did not resume at the consumed offset"
    if not state["wrong_resume"]:
        assert b"".join(blocks) == data


@pytest.mark.parametrize("native_source", [{"size": 64 * 1024 * 1024 + 17}], indirect=True)
def test_native_continuation_reopens_at_the_bounded_response_end(native_source):
    source, state, _, _, data = native_source
    digest = hashlib.sha256()
    with contextlib.closing(source.open_reader(1024 * 1024)) as reader:
        while block := reader.read(1024 * 1024):
            assert len(block) <= 1024 * 1024
            digest.update(block)
    assert digest.digest() == hashlib.sha256(data).digest()
    assert state["ranges"] == [(0, 64 * 1024 * 1024), (64 * 1024 * 1024, len(data))]


def test_native_cursors_share_constant_space_hash_coverage_without_extra_reads(native_source):
    source, state, _entered, _release, data = native_source
    digest = _SourceDigest(len(data))
    with (
        contextlib.closing(source.open_reader(8, digest=digest)) as first,
        contextlib.closing(source.open_reader(8, digest=digest)) as second,
    ):
        assert first.read(1) == data[:1]
        assert digest.covered == 8
        first.seek(0)
        assert first.read(1) == data[:1]
        assert state["ranges"] == [(0, len(data))], "hash observation caused additional I/O"
        second.seek(40)
        second.read(1)
        assert digest.covered == 8 and digest.observed() is None
        for offset in range(8, len(data), 8):
            first.seek(offset)
            assert first.read(8) == data[offset : offset + 8]
    assert digest.observed() == hashlib.sha256(data).hexdigest()
    assert digest.verified() is None, "cold coverage was incorrectly called fresh verification"


def test_native_hash_does_not_count_a_failed_range_or_read_for_a_size_mismatch(native_source):
    source, state, _entered, _release, data = native_source
    with pytest.raises(OSError, match="size mismatch"):
        source.open_reader(8, digest=_SourceDigest(len(data) + 1))
    assert state["ranges"] == []
    digest = _SourceDigest(len(data))
    state["short"] = True
    # Valid prefixes can stream before a later truncated-body failure. The
    # incomplete source must never become a complete cached digest.
    with (
        contextlib.closing(source.open_reader(8, digest=digest)) as reader,
        pytest.raises(OSError),
    ):
        while reader.read(8):
            pass
    assert digest.covered < len(data) and digest.observed() is None


def test_native_cursor_and_existing_cache_layers_share_one_digest(native_source):
    from chowder.arrow._producer.media_cache import SourceDigest

    source, _state, _entered, _release, data = native_source
    calls = []

    def read_at(offset, length):
        calls.append((offset, length))
        return source.read_at(offset, length)

    digest = SourceDigest(read_at, len(data), source.validate)
    with contextlib.closing(source.open_reader(8, digest=digest.native_state)) as reader:
        while reader.read(8):
            pass
    expected = hashlib.sha256(data).hexdigest()
    assert digest.observed() == expected
    assert digest.finish() == expected and calls == [], "native cold reads were not observed"
    assert digest.verify() == expected
    assert calls == [(0, len(data))], "warm verification must still do its own fresh pass"
    calls.clear()
    assert digest.verify() == expected and calls == []


def test_native_seek_and_closed_cursor_errors_preserve_state(native_source):
    source, state, _entered, _release, _data = native_source
    reader = source.open_reader(8)
    try:
        assert reader.seek(5) == 5
        for offset, whence in [(-1, 0), (-6, 1), (-129, 2), (0, 4)]:
            with pytest.raises((OSError, ValueError)):
                reader.seek(offset, whence)
            assert reader.tell() == 5
        assert reader.seek(200) == 200
        assert reader.read(1) == b""
        assert state["ranges"] == []
    finally:
        reader.close()
    reader.close()
    with pytest.raises(ValueError, match="closed"):
        reader.read(1)
    with pytest.raises(OSError, match="positive"):
        source.open_reader(0)


@pytest.mark.parametrize("failure", ["changed", "short"])
def test_native_buffer_does_not_hide_source_failure(native_source, failure):
    source, state, _entered, _release, data = native_source
    with contextlib.closing(source.open_reader(8)) as reader:
        assert reader.read(1) == data[:1]
        if failure == "changed":
            state["etag"] = '"v2"'
        else:
            state["short"] = True
        # Force a new response whose requested tail must be validated before
        # returning this block (rather than asking a valid prefix to predict EOF).
        reader.seek(len(data) - 8)
        with pytest.raises(OSError):
            reader.read(2)
        assert reader.tell() == len(data) - 8


@pytest.mark.parametrize("stop_owner", ["query", "cursor"])
def test_native_close_interrupts_read_and_does_not_serialize_other_cursors(
    native_source, stop_owner
):
    source, state, entered, release, data = native_source
    query = QueryCancelToken()
    binding = bind_cancel_token(query)
    try:
        reader = source.open_reader(8)
    finally:
        reset_cancel_token(binding)
    other = source.open_reader(8)
    state["block"] = True
    errors = []

    def read():
        try:
            reader.read(1)
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    try:
        assert entered.wait(3)
        other.seek(16)
        assert other.read(1) == data[16:17]
        if stop_owner == "query":
            query.cancel()
        else:
            reader.close()
        worker.join(1)
        assert not worker.is_alive(), "cursor close waited for stalled source bytes"
        assert len(errors) == 1 and isinstance(errors[0], QueryCancelledError)
        assert query.is_set() == (stop_owner == "query")
        assert other.read(1) == data[17:18]
    finally:
        release.set()
        worker.join(3)
        reader.close()
        other.close()
