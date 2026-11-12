"""Opt-in automatic-default SQL coverage on an actual Apple Silicon Metal host."""

from __future__ import annotations

import os
import platform

import chowder
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_WHISPER_METAL") != "1",
    reason="set CHOWDER_TEST_WHISPER_METAL=1 on a GPU-capable Apple Silicon host",
)


@pytest.mark.parametrize("kind", ["audio", "videos"])
def test_automatic_metal_defaults_transcribe_through_sql(tmp_path, monkeypatch, kind):
    from tests.engine.test_read_audio import _jfk_wav
    from tests.engine.test_read_videos import _write_speech_mp4

    assert platform.system() == "Darwin" and platform.machine() in {"arm64", "aarch64"}
    model = os.environ.get("CHOWDER_TEST_WHISPER_MODEL")
    assert model, "the Metal gate requires CHOWDER_TEST_WHISPER_MODEL to name a real model"
    monkeypatch.delenv("CHOWDER_REMOTE", raising=False)
    monkeypatch.setenv("CHOWDER_TEST_EXPECT_AUDIO", "1")
    monkeypatch.setenv("CHOWDER_WHISPER_LANG", "en")
    clip = _jfk_wav()
    if kind == "videos":
        clip = tmp_path / "speech.mp4"
        _write_speech_mp4(clip)
    # Only the artifact is supplied: accelerator, attention, threads and scheduling are automatic.
    runtime = chowder.LocalRuntimeConfig(
        transcription=chowder.LocalTranscriptionConfig(model=model)
    )
    with chowder.Engine(
        local_runtime=runtime, cache_dir=str(tmp_path / "cache"), progress=False
    ) as engine:
        rows = (
            engine.sql(f"SELECT transcript FROM read_{kind}('{clip}')").to_arrow_table().to_pylist()
        )
        assert rows and all(row["transcript"] is not None for row in rows)
        text = " ".join(segment["text"] for row in rows for segment in row["transcript"]).lower()
        assert "country" in text and "fellow americans" in text, text
        status = engine.status()["local_runtime"]["transcription"]["operations"][f"read_{kind}"]
        assert status["explanation"]["flash_attn_source"] == "apple_silicon_metal_default"
        assert status["resident"]["context"]["use_gpu"] is True
        assert status["resident"]["context"]["flash_attn"] is True
        assert status["scheduling"]["media_window"] == 4
        assert status["scheduling"]["state_concurrency"] == 1
        assert status["effective"]["media_window"] == 4
        assert status["effective"]["use_gpu"] is True
        assert status["effective"]["flash_attn"] is True
        assert not status["effective"].get("fallback_reason")
