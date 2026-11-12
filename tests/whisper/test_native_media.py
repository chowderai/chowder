"""Opt-in native capability check using an existing English-only model, no download."""

import os
from pathlib import Path

import chowder
import pytest
from chowder._native import NativeMediaSession
from chowder.arrow._producer.media._scan import _media_scan
from chowder.arrow._producer.media._transcript import _preload_whisper, _require_whisper
from chowder.whisper.planning import WhisperRuntimeState


def test_english_only_capability_skips_detection():
    model = os.environ.get("CHOWDER_TEST_ENGLISH_WHISPER_MODEL")
    if not model:
        pytest.skip("set CHOWDER_TEST_ENGLISH_WHISPER_MODEL to existing English-only weights")
    assert Path(model).is_file()
    runtime = WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(
            model=model, whisper_cpp=chowder.WhisperCppConfig(use_gpu=False)
        )
    )
    scan = _media_scan(
        "audio",
        columns=["transcript"],
        whisper_runtime=runtime,
        limit=None,
        filters=None,
        window_s=5,
        max_batch_rows=32,
    )
    plan = scan.whisper_plan_pin.resolve()
    native_plan = _preload_whisper(_require_whisper(), plan, None)
    session = NativeMediaSession(plan.model_path, native_plan)
    try:
        segments, advance = session.run(bytes(2 * 16000 * 4), 0, True)
        assert isinstance(segments, list)
        assert 0 < advance <= 2 * 16000
        assert session.detected_language == "en"
    finally:
        session.close()
