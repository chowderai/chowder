"""Real local-output contract using cached tiny.en and an existing PCM fixture."""

import hashlib
import os
import wave
from pathlib import Path

import chowder
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_NATIVE_WINDOW_E2E") != "1",
    reason="requires cached tiny.en, PCM fixture and optional window runtime",
)


@pytest.mark.parametrize("silent", [False, True])
def test_local_segments_exclude_padding_and_exact_non_speech_marker(tmp_path, monkeypatch, silent):
    model = Path(os.environ["CHOWDER_TEST_NATIVE_WINDOW_MODEL"])
    assert hashlib.sha256(model.read_bytes()).hexdigest() == (
        "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f"
    )
    frames = 93680  # 5.855 seconds: native legacy previously reported up to 10 seconds.
    if silent:
        pcm = bytes(frames * 2)
    else:
        with wave.open(os.environ["CHOWDER_TEST_NATIVE_WINDOW_AUDIO"]) as source:
            assert source.getparams()[:3] == (1, 2, 16000)
            pcm = source.readframes(frames)
        assert len(pcm) == frames * 2
    audio = tmp_path / "short.wav"
    with wave.open(str(audio), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(pcm)
    monkeypatch.setenv("CHOWDER_MEDIA_CACHE", "0")
    runtime = chowder.LocalRuntimeConfig(
        transcription=chowder.LocalTranscriptionConfig(
            model=str(model), whisper_cpp=chowder.WhisperCppConfig(use_gpu=False, threads=6)
        )
    )
    with chowder.Engine(
        local_runtime=runtime, progress=False, cache_dir=str(tmp_path / "cache")
    ) as engine:
        rows = engine.sql(f"SELECT * FROM read_audio('{audio}', 5)").to_arrow_table().to_pylist()
    assert len(rows) == 2
    assert all(r["transcript"] is not None and not r["metadata"].get("error") for r in rows)
    segments = [s for r in rows for s in r["transcript"]]
    assert all(0 <= s["start_s"] < s["end_s"] <= frames / 16000 for s in segments)
    assert all(s["text"].strip() != "[BLANK_AUDIO]" for s in segments)
    if silent:
        assert segments == []
    else:
        assert segments
