"""Count optimizations share native source ownership, not Python codec loops."""

import io
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import chowder
import pytest
from chowder._cancel import (
    QueryCancelledError,
    QueryCancelToken,
    bind_cancel_token,
    reset_cancel_token,
)
from chowder.arrow._producer import media_stream
from chowder.arrow._producer.media import _audio, _decode
from chowder.arrow._producer.shared import BlobSource

from tests._media_guards import forbid_pyav
from tests.arrow.test_media_stream import make_video, wav_bytes
from tests.arrow.test_native_source_buffer import native_source as native_source


@pytest.mark.parametrize("kind", ["audio", "video"])
def test_sql_count_uses_native_metadata_without_scan_or_pyav(tmp_path, monkeypatch, kind):
    path = tmp_path / ("clip.wav" if kind == "audio" else "clip.mp4")
    if kind == "audio":
        path.write_bytes(wav_bytes(19))
    else:
        make_video(path, seconds=19)
    forbid_pyav(monkeypatch)
    monkeypatch.setattr(
        media_stream, "source_batches", lambda *_a, **_k: pytest.fail("count ran scan")
    )
    function = "read_audio" if kind == "audio" else "read_videos"
    with chowder.Engine(cache_dir=str(tmp_path / "cache"), progress=False) as engine:
        result = engine.sql(f"SELECT COUNT(*) AS n FROM {function}('{path}', 5)").to_arrow_table()
    assert result.to_pylist() == [{"n": 4}]


@pytest.mark.parametrize(
    "native_source",
    [{"data": wav_bytes(180), "pause_after": 256 * 1024, "pause_timeout": None}],
    indirect=True,
    ids=["wav"],
)
def test_remote_native_count_reuses_source_and_bounded_reads(native_source, monkeypatch):
    source, state, entered, release, data = native_source

    class Handle(io.BytesIO):
        native_source = source
        _readahead = 4096

        def read(self, *_):
            pytest.fail("native count read Python handle")

    handle = Handle()
    blob = BlobSource(
        "remote.wav", lambda: pytest.fail("whole download"), open_handle=lambda: handle
    )
    forbid_pyav(monkeypatch)
    # The HTTP response span is independent of the decoder's 4 KiB buffer.
    # Prove bounded streaming behavior by withholding most response bytes until
    # the count has returned, rather than constraining the requested range span.
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_audio._count_one_blob, "audio", blob, 5)
        try:
            assert entered.wait(5), "count did not reach the gated source"
            assert future.result(timeout=5) == 36
            assert not release.is_set()
        finally:
            release.set()
    assert handle.closed
    assert state["ranges"]
    assert all(0 <= start < end <= len(data) for start, end in state["ranges"])
    assert max(end - start for start, end in state["ranges"]) <= 64 * 1024 * 1024
    assert len(data) > state["pause_after"]


def test_count_source_failure_is_not_zero_and_closes_handle(monkeypatch):
    handle = io.BytesIO()

    def failed(_):
        raise OSError("pinned source changed")

    closed = []
    source = SimpleNamespace(probe_audio=failed, close=lambda: closed.append(True))
    monkeypatch.setattr(media_stream, "native_source_for_handle", lambda *_: (source, None))
    blob = BlobSource("remote.wav", lambda: pytest.fail("whole read"), open_handle=lambda: handle)
    assert _audio._count_one_blob("audio", blob, 5) is None
    assert closed == [True]
    assert handle.closed


def test_native_count_cancellation_never_becomes_unknown_or_zero(tmp_path):
    path = tmp_path / "clip.wav"
    path.write_bytes(wav_bytes(1))
    query = QueryCancelToken()
    binding = bind_cancel_token(query)
    try:
        query.cancel()
        with path.open("rb") as handle, pytest.raises(QueryCancelledError):
            _decode._count_source_handle(handle, "audio", 5)
    finally:
        reset_cancel_token(binding)


def test_count_propagates_cancellation_raised_by_source_without_reclassifying(monkeypatch):
    def cancelled(_):
        raise QueryCancelledError("source cancelled independently")

    closed = []
    source = SimpleNamespace(probe_audio=cancelled, close=lambda: closed.append(True))
    monkeypatch.setattr(media_stream, "native_source_for_handle", lambda *_: (source, None))
    handle = io.BytesIO()
    blob = BlobSource("remote.wav", lambda: pytest.fail("whole read"), open_handle=lambda: handle)
    with pytest.raises(QueryCancelledError, match="independently"):
        _audio._count_one_blob("audio", blob, 5)
    assert closed == [True]
    assert handle.closed


@pytest.mark.parametrize("kind", ["audio", "video"])
def test_native_count_invalid_media_and_absent_stream(tmp_path, kind):
    path = tmp_path / "broken"
    path.write_bytes(b"not media")
    with path.open("rb") as handle:
        assert _decode._count_source_handle(handle, kind, 5) == 0
    if kind == "video":
        path.write_bytes(wav_bytes(1))
    else:
        path.write_bytes(b"P6\n16 16\n255\n" + bytes(768))
    with path.open("rb") as handle:
        assert _decode._count_source_handle(handle, kind, 5) == 0


def test_unknown_video_duration_declines_count_without_frame_iteration(tmp_path):
    path = tmp_path / "unknown.mp4"
    path.write_bytes(b"P6\n16 16\n255\n" + bytes(768))
    assert _decode.count_video_frames(str(path), 5) is None
