"""Real native regression: a quiet tail must not forget preceding mel energy.

Uses a frozen synthetic waveform, not regenerated voices. The model still
misrecognizes code-switching; this checks the incremental regression, not accuracy.
"""

import gzip
import hashlib
import os
from pathlib import Path

import chowder
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_NATIVE_WINDOW_E2E") != "1",
    reason="requires the optional checkpoint runtime and cached multilingual weights",
)


def test_speech_then_silence_preserves_normalization(tmp_path, monkeypatch):
    model = Path(os.environ["CHOWDER_TEST_NATIVE_WINDOW_MULTILINGUAL_MODEL"])
    assert hashlib.sha256(model.read_bytes()).hexdigest() == (
        "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21"
    )
    fixture = Path(__file__).parents[1] / "fixtures/media/mixed-en-es-80s.wav.gz"
    wav = gzip.decompress(fixture.read_bytes())
    assert hashlib.sha256(wav).hexdigest() == (
        "a9225123d47af7ef771268bb98a99606ec76445545077712149949b0bcab4f07"
    )
    audio = tmp_path / "mixed.wav"
    audio.write_bytes(wav)
    monkeypatch.setenv("CHOWDER_MEDIA_CACHE", "0")
    runtime = chowder.LocalRuntimeConfig(
        transcription=chowder.LocalTranscriptionConfig(
            model=str(model), whisper_cpp=chowder.WhisperCppConfig(use_gpu=False)
        )
    )
    texts = []
    for run in range(2):
        with chowder.Engine(
            local_runtime=runtime, progress=False, cache_dir=str(tmp_path / str(run))
        ) as engine:
            rows = (
                engine.sql(f"SELECT * FROM read_audio('{audio}', 5)").to_arrow_table().to_pylist()
            )
        assert len(rows) == 16
        assert all(not row["metadata"].get("error") for row in rows)
        segments = [segment for row in rows for segment in row["transcript"]]
        assert all(0 <= s["start_s"] < s["end_s"] <= 80 for s in segments)
        # The former incremental bug added three 14-word repetitions at 63–80s.
        assert max(s["end_s"] for s in segments) <= 63
        texts.append(" ".join(s["text"].strip() for s in segments).split())
    assert texts[0] == texts[1]
    assert len(texts[1]) == 53  # baseline includes existing model errors, not 95
