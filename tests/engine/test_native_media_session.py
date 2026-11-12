"""Opt-in real native-window tests; cached fixture/model and ABI v1 required."""

import os
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chowder
import chowder._native as native
import numpy as np
import pytest
from chowder.whisper import planning

pytestmark = pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_NATIVE_WINDOW_E2E") != "1",
    reason="requires isolated ABI v1 runtime",
)


@pytest.fixture
def settings(monkeypatch, tmp_path):
    # Window support is a property of the resolved runtime, which nothing resolves until asked.
    planning._runtime_identity()
    assert native.native_media_window_supported()
    model = Path(os.environ["CHOWDER_TEST_NATIVE_WINDOW_MODEL"])
    audio = Path(os.environ["CHOWDER_TEST_NATIVE_WINDOW_AUDIO"])
    assert model.is_file() and audio.is_file()
    monkeypatch.setenv("CHOWDER_MEDIA_CACHE", "0")
    runtime = chowder.LocalRuntimeConfig(
        transcription=chowder.LocalTranscriptionConfig(
            model=str(model),
            whisper_cpp=chowder.WhisperCppConfig(
                use_gpu=os.environ.get("CHOWDER_TEST_NATIVE_WINDOW_GPU") == "1"
            ),
        )
    )
    return dict(local_runtime=runtime, progress=False, cache_dir=str(tmp_path)), str(audio)


@pytest.fixture
def session_args(settings, monkeypatch):
    profile, audio = settings
    captured = []
    original = native.NativeMediaSession

    def capture(*args):
        captured.append(args)
        return original(*args)

    monkeypatch.setattr(native, "NativeMediaSession", capture)
    with chowder.Engine(**profile) as engine:
        result = engine.sql(f"SELECT * FROM read_audio('{audio}', 5) LIMIT 1").to_arrow_table()
        assert result.num_rows == 1
    assert len(captured) == 1
    return original, captured[0]


@pytest.mark.parametrize(
    "pcm,offset,eof",
    [
        (b"x", 0, True),
        (b"\0" * 4, 1600, True),
        (b"\0" * 4, 0, False),
        (b"\0" * (484801 * 4), 0, True),
    ],
    ids=["partial-float", "wrong-offset", "short-nonfinal", "oversized"],
)
def test_invalid_input_closes_session(session_args, pcm, offset, eof):
    constructor, args = session_args
    session = constructor(*args)
    with pytest.raises(RuntimeError, match="invalid bounded"):
        session.run(pcm, offset, eof)
    with pytest.raises(RuntimeError, match="closed"):
        session.run(b"\0" * 640, 0, True)


@pytest.mark.parametrize("samples", [1, 1599, 1600, 1601, 1700, 1799, 1800, 2000])
@pytest.mark.parametrize("continuation", [False, True])
def test_valid_short_eof_does_not_require_a_decoder_pass(session_args, samples, continuation):
    constructor, args = session_args
    session = constructor(*args)
    try:
        left = 0
        if continuation:
            _, previous_advance = session.run(b"\0" * (483200 * 4), 0, False)
            assert 0 < previous_advance <= 480000
            left = min(previous_advance, 1600)
        segments, advance = session.run(b"\0" * ((left + samples) * 4), left, True)
        assert segments == []
        assert 0 < advance <= samples
    finally:
        session.close()


def test_precancel_and_callback_exception_are_preserved_and_close(session_args):
    constructor, args = session_args
    session = constructor(*args)
    with pytest.raises(native.QueryCancelledError):
        session.run(b"\0" * 3200, 0, True, lambda: True)
    with pytest.raises(RuntimeError, match="closed"):
        session.run(b"\0" * 3200, 0, True)

    def abort():
        raise ValueError("custom window cancellation")

    session = constructor(*args)
    with pytest.raises(ValueError, match="custom window cancellation"):
        session.run(b"\0" * 3200, 0, True, abort)
    with pytest.raises(RuntimeError, match="closed"):
        session.run(b"\0" * 3200, 0, True)


def test_paused_reader_does_not_hold_native_admission(settings):
    profile, audio = settings
    with chowder.Engine(**profile) as engine, ThreadPoolExecutor(max_workers=1) as executor:
        reader = iter(engine.sql(f"SELECT * FROM read_audio('{audio}', 5)"))
        first = next(reader)
        assert first.num_rows > 0

        def other_query():
            return engine.sql(f"SELECT * FROM read_audio('{audio}', 5) LIMIT 1").to_arrow_table()

        future = executor.submit(other_query)
        try:
            assert future.result(timeout=15).num_rows == 1
        finally:
            reader.close()
        # Cancellation/close of one source must not poison the shared model.
        assert other_query().num_rows == 1


def test_complete_native_cache_replays_across_engines_and_row_grids(
    settings, tmp_path, monkeypatch
):
    from chowder.arrow._producer import media_stream

    profile, audio = settings
    short = tmp_path / "forty-seconds.wav"
    with wave.open(audio) as source, wave.open(str(short), "wb") as target:
        target.setparams(source.getparams())
        target.writeframes(source.readframes(40 * 16000))
    monkeypatch.setenv("CHOWDER_MEDIA_CACHE", "1")
    with chowder.Engine(**profile) as engine:
        cold = engine.sql(f"SELECT * FROM read_audio('{short}', 5)").to_arrow_table().to_pylist()
    assert len(cold) == 8
    cold_segments = [segment for row in cold for segment in row["transcript"]]
    assert cold_segments

    def forbidden(*_args, **_kwargs):
        pytest.fail("completed transcript replay must not decode or create a native session")

    monkeypatch.setattr(media_stream.NativeMediaSource, "blocks", forbidden)
    monkeypatch.setattr(native, "NativeMediaSession", forbidden)
    with chowder.Engine(**profile) as engine:
        warm = engine.sql(f"SELECT * FROM read_audio('{short}', 7)").to_arrow_table().to_pylist()
    assert len(warm) == 6
    assert [segment for row in warm for segment in row["transcript"]] == cold_segments


def test_inflight_cancel_aborts_native_work_and_recovers(session_args, settings):
    constructor, args = session_args
    with wave.open(settings[1]) as source:
        assert source.getframerate() == 16000 and source.getsampwidth() == 2
        pcm = (
            np.frombuffer(source.readframes(483200), dtype="<i2").astype("<f4") / 32768
        ).tobytes()
    assert len(pcm) == 483200 * 4
    polls = 0

    def cancel_after_start():
        nonlocal polls
        polls += 1
        return polls >= 2

    session = constructor(*args)
    assert session.detected_language is None
    with pytest.raises(native.QueryCancelledError):
        session.run(pcm, 0, False, cancel_after_start)
    assert polls >= 2
    with pytest.raises(RuntimeError, match="closed"):
        session.run(pcm, 0, False)
    recovery = constructor(*args)
    try:
        assert recovery.detected_language is None
        with pytest.raises(AttributeError):
            recovery.detected_language = "es"
        segments, advance = recovery.run(pcm, 0, False)
        assert segments and 0 < advance <= 480000
        assert recovery.detected_language == "en"
    finally:
        recovery.close()
    assert recovery.detected_language is None
