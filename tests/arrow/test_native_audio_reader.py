"""Production native PCM/source integration; model behavior is deterministic here."""

import contextlib
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import chowder
import numpy as np
import pyarrow as pa
import pytest
from chowder._cancel import (
    QueryCancelledError,
    QueryCancelToken,
    bind_cancel_token,
    reset_cancel_token,
)
from chowder._native import _AudioCodecError, _ByteSource, _SourceDigest
from chowder.arrow._producer import media_stream
from chowder.arrow._producer.shared import BlobSource
from chowder.reader_config import ReaderConfig

from tests._media_fixtures import ffmpeg
from tests._media_guards import forbid_pyav
from tests.arrow.test_media_cache import pipeline as pipeline
from tests.arrow.test_media_cache import texts
from tests.arrow.test_media_stream import make_video, wav_bytes
from tests.arrow.test_native_source_buffer import native_source as native_source


@pytest.fixture(autouse=True)
def native_media_only(monkeypatch):
    forbid_pyav(monkeypatch)


@pytest.mark.parametrize("video", [False, True])
def test_native_pcm_preserves_fixture_silence_and_updates_shared_digest(tmp_path, video):
    path = tmp_path / ("clip.mp4" if video else "clip.wav")
    if video:
        make_video(path, seconds=9)
    else:
        path.write_bytes(wav_bytes(9))
    raw = path.read_bytes()
    with path.open("rb") as stream:
        source = _ByteSource.from_fd(stream.fileno())
    digest = _SourceDigest(len(raw))
    with contextlib.closing(source.open_audio(0, 4096, digest=digest)) as reader:
        actual = list(reader)
    samples = np.frombuffer(b"".join(actual), dtype="<f4")
    # FFmpeg's MP4 timing excludes AAC priming; the final AAC frame still pads
    # to 1024 samples. PCM WAV has exactly nine seconds of samples.
    expected_samples = ((9 * 16000 + 1023) // 1024) * 1024 if video else 9 * 16000
    assert len(samples) == expected_samples
    assert not samples.any()
    assert all(len(block) <= 64000 for block in actual)
    if not video:  # MP4 seeks may leave legitimate unobserved hash gaps.
        assert digest.observed() == hashlib.sha256(raw).hexdigest()
        assert digest.verified() is None


def test_native_reader_has_early_pcm_cancellation_and_recovery(tmp_path):
    path = tmp_path / "clip.wav"
    data = wav_bytes(180)
    path.write_bytes(data)
    with path.open("rb") as original:
        source = _ByteSource.from_fd(original.fileno())
    digest = _SourceDigest(len(data))
    query = QueryCancelToken()
    binding = bind_cancel_token(query)
    try:
        with contextlib.closing(source.open_audio(0, 4096, digest=digest)) as reader:
            assert len(next(reader)) == 64000
            assert digest.covered < len(data) // 2
            query.cancel()
            with pytest.raises(QueryCancelledError):
                next(reader)
    finally:
        reset_cancel_token(binding)
    with contextlib.closing(source.open_audio(0, 4096)) as reader:
        assert len(next(reader)) == 64000


def test_native_mutation_is_source_failure_not_codec_or_silence(tmp_path):
    path = tmp_path / "clip.wav"
    path.write_bytes(wav_bytes(180))
    with path.open("rb") as original:
        source = _ByteSource.from_fd(original.fileno())
    with contextlib.closing(source.open_audio(0, 4096)) as reader:
        next(reader)
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        with pytest.raises(OSError, match="source changed"):
            # FFmpeg may retain some packet bytes, but cannot turn its next
            # changed-source read into codec EOF or an unknown transcript row.
            list(reader)


def test_native_invalid_container_is_distinct_codec_failure(tmp_path):
    path = tmp_path / "broken"
    path.write_bytes(b"not media")
    with path.open("rb") as original:
        source = _ByteSource.from_fd(original.fileno())
    with pytest.raises(_AudioCodecError) as failure:
        source.open_audio(0, 4096)
    assert str(failure.value).strip(), "native codec diagnostics must not be empty"


@pytest.mark.parametrize(
    "native_source", [{"data": wav_bytes(180)}], indirect=True, ids=["wav180s"]
)
def test_native_http_pcm_uses_bounded_pinned_ranges(native_source):
    source, state, _entered, _release, data = native_source
    digest = _SourceDigest(len(data))
    with contextlib.closing(source.open_audio(0, 4096, digest=digest)) as reader:
        assert len(next(reader)) == 64000
        assert digest.covered < len(data) // 2
        assert sum(len(block) for block in reader) == 179 * 64000
    assert digest.observed() == hashlib.sha256(data).hexdigest()
    # Codec buffers remain 4 KiB, but the HTTP response continues across them.
    # The early digest assertion above proves we did not collect it eagerly.
    # FFmpeg may seek back to PCM offset 44 after probing beyond the 4 KiB
    # cursor buffer. That opens a second response, not one GET per PCM block.
    assert state["ranges"][0] == (0, len(data))
    assert len(state["ranges"]) <= 2
    assert all(0 < end - start <= 64 * 1024 * 1024 for start, end in state["ranges"])


@pytest.mark.parametrize("native_source", [{"data": wav_bytes(65)}], indirect=True, ids=["wav65s"])
def test_native_http_decoder_open_can_cancel_a_stalled_body(native_source):
    source, state, entered, release, _data = native_source
    query = QueryCancelToken()
    state["block"] = True

    def opened():
        binding = bind_cancel_token(query)
        try:
            with contextlib.closing(source.open_audio(0, 4096)):
                pytest.fail("stalled source opened successfully")
        finally:
            reset_cancel_token(binding)

    with ThreadPoolExecutor(max_workers=1) as workers:
        pending = workers.submit(opened)
        try:
            assert entered.wait(3)
            query.cancel()
            with pytest.raises(QueryCancelledError):
                pending.result(timeout=2)
        finally:
            query.cancel()
            release.set()
    state["block"] = False
    with contextlib.closing(source.open_audio(0, 4096)) as reader:
        assert len(next(reader)) == 64000


@pytest.mark.parametrize("kind", ["audio", "video"])
def test_sql_selects_native_audio_and_metadata_without_pyav(tmp_path, monkeypatch, kind):
    path = tmp_path / ("clip.wav" if kind == "audio" else "clip.mp4")
    if kind == "audio":
        path.write_bytes(wav_bytes(65))
    else:
        make_video(path, seconds=65)
    calls = []
    forbid_pyav(monkeypatch)
    monkeypatch.setattr(
        media_stream,
        "local_transcriber",
        lambda *_: lambda pcm: calls.append(len(pcm)) or [(1, 2, "speech")],
    )
    with chowder.Engine(progress=False, cache_dir=str(tmp_path / "cache")) as engine:
        result = engine.sql(
            f"SELECT window_number, transcript FROM read_{kind}('{path}', 5) LIMIT 2"
            if kind == "audio"
            else f"SELECT window_number, transcript FROM read_videos('{path}', 5) LIMIT 2"
        ).to_arrow_table()
    assert result.num_rows == 2
    assert len(calls) == 1 and calls[0] <= 27 * 64000
    assert result.column("transcript").to_pylist()[0][0]["text"] == "speech"


def test_native_transcript_cache_replays_and_rebuckets_without_decode(pipeline, monkeypatch):
    run, calls, _ = pipeline
    expected = texts(run(native=True))
    count = len(calls)
    assert count > 0 and expected
    monkeypatch.setattr(
        media_stream.NativeMediaSource, "blocks", lambda *_: pytest.fail("warm replay decoded PCM")
    )
    assert texts(run(window=7, native=True)) == expected
    assert len(calls) == count


def test_native_partial_stream_does_not_publish_complete_cache(pipeline):
    run, calls, root = pipeline
    reader = run(native=True)
    assert next(reader).num_rows > 0
    reader.close()
    partial_calls = len(calls)
    assert not list(root.rglob("*.arrow"))
    assert texts(run(native=True))
    assert len(calls) > partial_calls


def test_pcm_runtime_identity_isolates_transcript_cache(pipeline, monkeypatch):
    import chowder._native as native

    run, calls, _ = pipeline
    expected = texts(run())
    count = len(calls)
    assert texts(run(native=True)) == expected
    assert len(calls) == count, "equivalent source adapters should share native PCM identity"
    try:
        monkeypatch.setattr(native, "_audio_decoder_identity", lambda: ("changed-native-codec",))
        media_stream.pcm_output_identity.cache_clear()
        assert texts(run()) == expected
        assert len(calls) > count, "changed codec reused another PCM implementation's cache"
    finally:
        media_stream.pcm_output_identity.cache_clear()


def test_native_complete_source_cache_skips_entire_reader_on_replay(pipeline, monkeypatch):
    run, calls, root = pipeline
    path = root / "whole-source.wav"
    path.write_bytes(run.data)
    blob = BlobSource(
        str(path), lambda: pytest.fail("whole file read"), open_handle=lambda: path.open("rb")
    )
    monkeypatch.setattr(
        media_stream, "local_transcriber", lambda *_: SimpleNamespace(native_windows=run.session)
    )

    def execute():
        return pa.Table.from_batches(
            media_stream.iter_sources(
                [blob],
                "audio",
                columns=["window_number", "transcript"],
                window_s=5,
                cache_dir=root,
                _whisper_runtime=run.runtime,
                _reader_config=ReaderConfig(source_concurrency=1),
            )
        ).to_pylist()

    expected = execute()
    cold_calls = len(calls)
    assert expected and cold_calls
    monkeypatch.setattr(
        media_stream,
        "source_batches",
        lambda *_a, **_k: pytest.fail("complete hit reprocessed media"),
    )
    assert execute() == expected
    assert len(calls) == cold_calls


def test_source_results_track_native_codec_identity(monkeypatch):
    import chowder._native as native

    media_stream.pcm_output_identity.cache_clear()
    before = media_stream.result_output_identity()
    try:
        monkeypatch.setattr(native, "_audio_decoder_identity", lambda: ("changed-native-codec",))
        media_stream.pcm_output_identity.cache_clear()
        assert media_stream.result_output_identity() != before
    finally:
        media_stream.pcm_output_identity.cache_clear()


@pytest.mark.parametrize("video", [False, True])
def test_native_audio_probe_matches_fixture_duration(tmp_path, video):
    path = tmp_path / ("clip.mp4" if video else "clip.wav")
    if video:
        make_video(path, seconds=9)
    else:
        path.write_bytes(wav_bytes(9))
    with path.open("rb") as stream:
        source = _ByteSource.from_fd(stream.fileno())
    assert source.probe_audio(4096) == (9.0, 0.0)


def test_native_audio_probe_preserves_audio_origin_and_video_duration_priority(tmp_path):
    path = tmp_path / "offset-streams.mp4"
    ffmpeg(
        [
            "-copyts",
            "-itsoffset",
            "2",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=16x16:r=2:d=1",
            "-itsoffset",
            "1",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=4",
            "-c:v",
            "mpeg4",
            "-fps_mode",
            "passthrough",
            "-c:a",
            "aac",
            "-threads",
            "1",
            str(path),
        ]
    )
    with path.open("rb") as stream:
        source = _ByteSource.from_fd(stream.fileno())
    # One-second video duration takes precedence; AAC begins one priming
    # packet (1024 / 16000 s) before the first supplied audio timestamp.
    assert source.probe_audio(4096) == pytest.approx((1.0, 1.0 - 1024 / 16000))
