"""Custom source callbacks and native Flight share native buffers and decoders."""

import contextlib
import hashlib
import weakref

import pytest
from chowder._cancel import (
    QueryCancelledError,
    QueryCancelToken,
    bind_cancel_token,
    reset_cancel_token,
)
from chowder._native import _ByteSource, _SourceDigest

from tests.arrow._range_handoff import range_handoff
from tests.arrow.test_media_stream import make_video, wav_bytes


def test_transport_refill_is_bounded_and_handles_partial_ranges():
    raw = bytes(range(128))
    calls = []

    def read_at(offset, length):
        calls.append((offset, length))
        return raw[offset : offset + min(length, 3)]

    source = _ByteSource._from_range_transport(len(raw), read_at)
    digest = _SourceDigest(len(raw))
    with contextlib.closing(source.open_reader(8, digest=digest)) as reader:
        assert reader.read(1) == raw[:1]
        first_calls = list(calls)
        reader.seek(6)
        assert reader.read(1) == raw[6:7]
        assert calls == first_calls, "in-buffer read entered Python transport"
        reader.seek(0)
        result = bytearray()
        while block := reader.read(2**20):
            assert len(block) <= 8
            result.extend(block)
        assert bytes(result) == raw
    assert max(length for _, length in calls) <= 8
    assert digest.observed() == hashlib.sha256(raw).hexdigest()
    assert source.read_at(0, len(raw)) == raw
    source.close()


@pytest.mark.parametrize("reply", [b"", b"too long", "not bytes", None])
def test_transport_invalid_response_cannot_become_eof(reply):
    source = _ByteSource._from_range_transport(4, lambda *_: reply)
    with contextlib.closing(source.open_reader(4)) as reader, pytest.raises((OSError, TypeError)):
        reader.read(1)


@pytest.mark.parametrize("method", ["read", "audio", "video"])
@pytest.mark.parametrize("error_type", [QueryCancelledError, PermissionError, RuntimeError])
def test_transport_preserves_exact_terminal_exception(method, error_type):
    error = error_type("transport failed")

    def read_at(*_):
        raise error

    source = _ByteSource._from_range_transport(100000, read_at)
    with pytest.raises(error_type) as caught:
        if method == "read":
            with contextlib.closing(source.open_reader(4096)) as reader:
                reader.read(1)
        elif method == "audio":
            source.open_audio(0, 4096)
        else:
            source.open_video(5, 4096)
    assert caught.value is error
    source.close()


def test_transport_cancellation_prevents_buffered_delivery_and_keeps_other_cursor():
    calls = []

    def read_at(offset, length):
        calls.append((offset, length))
        return bytes(range(64))[offset : offset + length]

    source = _ByteSource._from_range_transport(64, read_at)
    query = QueryCancelToken()
    binding = bind_cancel_token(query)
    try:
        reader = source.open_reader(8)
    finally:
        reset_cancel_token(binding)
    with contextlib.closing(reader), contextlib.closing(source.open_reader(8)) as other:
        assert reader.read(1) == b"\0"
        query.cancel()
        with pytest.raises(QueryCancelledError):
            reader.read(1)
        assert len(calls) == 1
        source.close()  # Existing cursor still owns the transport snapshot.
        assert other.read(1) == b"\0"


def test_transport_owner_retires_callback_without_a_following_sql_query():
    def read_at(offset, length):
        return b"x" * length

    reference = weakref.ref(read_at)
    source = _ByteSource._from_range_transport(64, read_at)
    del read_at
    assert reference() is not None
    with contextlib.closing(source.open_reader(8)) as reader:
        assert reader.read(1) == b"x"
    source._retire_transport()
    assert reference() is None


def test_builtin_flight_media_uses_native_codecs_and_matching_cache_identity(tmp_path, monkeypatch):
    import chowder
    from chowder.arrow._producer import media_stream
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    from tests._media_guards import forbid_pyav

    path = tmp_path / "clip.mp4"
    make_video(path, seconds=19)

    forbid_pyav(monkeypatch)
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    try:
        capabilities = server._server_capabilities()
        # Planning facts are static; the result identity comes with the data lease.
        assert "media_result_output_identity" not in capabilities
        assert server._media_lease_facts() == {
            "media_revision": capabilities["media_revision"],
            "media_result_identity": media_stream.result_output_identity(),
        }
        with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine:
            result = (
                engine.sql(f"SELECT window_number, image FROM read_videos('{path}', 5)")
                .to_arrow_table()
                .to_pylist()
            )
        assert len(result) == 4
        assert all(row["image"] for row in result)
    finally:
        server.shutdown()


def test_native_transport_pcm_matches_native_file_with_early_output(tmp_path):
    raw = wav_bytes(180)
    path = tmp_path / "audio.wav"
    path.write_bytes(raw)
    calls = []

    def read_at(offset, length):
        calls.append((offset, length))
        return raw[offset : offset + length]

    source = _ByteSource._from_range_transport(len(raw), read_at)
    with path.open("rb") as file:
        local = _ByteSource.from_fd(file.fileno())
    with contextlib.closing(source.open_audio(0, 4096)) as reader:
        first = next(reader)
        assert len(first) == 64000
        assert sum(length for _, length in calls) < len(raw) // 2
        actual = [first, *reader]
    with contextlib.closing(local.open_audio(0, 4096)) as reader:
        assert actual == list(reader)


def test_native_transport_video_matches_native_file(tmp_path):
    path = tmp_path / "clip.mp4"
    make_video(path, seconds=19)
    raw = path.read_bytes()
    source = _ByteSource._from_range_transport(
        len(raw), lambda offset, length: raw[offset : offset + length]
    )
    with path.open("rb") as file:
        local = _ByteSource.from_fd(file.fileno())
    with contextlib.closing(source.open_video(5, 4096)) as reader:
        actual = list(reader)
    with contextlib.closing(local.open_video(5, 4096)) as reader:
        assert actual == list(reader)


@pytest.mark.parametrize("consumer", ["direct", "buffered"])
def test_real_flight_range_handoff_probe(consumer):
    result = range_handoff(consumer)
    assert result["transport"] == "native"
    assert len(result["results"]) == 2
    assert len({item["sha256"] for item in result["results"]}) == 1
    for item in result["results"]:
        assert item["consumer_calls"] == 32
        if item["mode"] != "memory":
            # Under push this counts decoder reads that waited for bytes; it can
            # only fall below the pull model's one round trip per refill.
            assert 1 <= item["range_requests"] <= 4
