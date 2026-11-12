"""Bounded backend-selected spans and exact native frame publication."""

import io
import threading
import wave

import numpy as np
import pytest
from chowder.arrow._producer import media_stream
from chowder.arrow._producer.media._scan import _media_scan
from chowder.arrow._producer.media_planned import RATE, planned_audio_chunks
from chowder.arrow._producer.media_stream import FinalizedTranscript, TranscriptWindows


def blocks(samples):
    return (samples[i : i + RATE] for i in range(0, len(samples), RATE))


def test_planned_cursor_preserves_pcm_and_owns_yielded_storage():
    samples = np.arange(70 * RATE + 37, dtype="<f4")

    def plan(audio, eof):
        count = min(13 * RATE, len(audio))
        return 0, count, count

    values = list(planned_audio_chunks(blocks(samples), plan, buffer_samples=31 * RATE))
    np.testing.assert_array_equal(np.concatenate([v[3] for v in values]), samples)
    assert values[0][:3] == (0, 13, 0)
    assert values[-1][1] == len(samples) / RATE
    assert all(v[3].flags.owndata for v in values)


def test_empty_nonspeech_advancement_is_a_bounded_progress_item():
    read = 0

    def source():
        nonlocal read
        for _ in range(1000):
            read += 1
            yield np.zeros(RATE, dtype="<f4")

    iterator = planned_audio_chunks(
        source(), lambda a, eof: (0, 0, len(a)), buffer_samples=31 * RATE
    )
    assert next(iterator)[:3] == (0, 31, 0)
    assert read <= 32
    iterator.close()
    assert read <= 32


@pytest.mark.parametrize("value", [(0, 1, 0), (0, 1, True), (-1, 1, 2), (0, 2, 1), (1, 1, 2)])
def test_invalid_plan_is_not_silently_reinterpreted(value):
    iterator = planned_audio_chunks(
        blocks(np.zeros(3, dtype="<f4")), lambda a, eof: value, buffer_samples=RATE
    )
    with pytest.raises(ValueError, match="plan"):
        next(iterator)


def test_native_endpoints_and_genuine_repetition_survive_start_frame_assignment():
    source = iter(
        [
            (0, 5, 0, FinalizedTranscript([(4.8, 7.4, "Please listen.")])),
            (5, 10, 5, FinalizedTranscript([(0, 2.4, "Please listen.")])),
        ]
    )
    windows = TranscriptWindows(source, lambda v: v, 5)
    assert windows.get(0, 5) == [dict(start_s=4.8, end_s=7.4, text="Please listen.")]
    assert windows.get(1, 10) == [dict(start_s=5, end_s=7.4, text="Please listen.")]
    assert windows.get(2, 15) == []


def test_streaming_assignment_replaces_retired_whole_transcript_bucketing():
    from chowder import _native
    from chowder.arrow._producer.media import _transcript

    assert not hasattr(_native, "bucket_segments")
    assert not hasattr(_transcript, "_bucket_segments")
    source = iter(
        [
            (
                0,
                10,
                0,
                FinalizedTranscript(
                    [
                        (0.0, 6.0, "spans windows"),
                        (4.999, 5.2, "before boundary"),
                        (5.0, 7.0, "at boundary"),
                        (5.1, 8.0, "same bucket"),
                    ]
                ),
            )
        ]
    )
    windows = TranscriptWindows(source, lambda value: value, 5)
    assert [s["text"] for s in windows.get(0, 5)] == ["spans windows", "before boundary"]
    assert [s["text"] for s in windows.get(1, 10)] == ["at boundary", "same bucket"]
    assert windows.get(2, 15) == []
    assert windows.buckets == {}


def test_filtered_frames_can_skip_earlier_finalized_segments():
    source = iter((i, i + 5, i, FinalizedTranscript([(0.2, 1, str(i))])) for i in (0, 5, 10))
    windows = TranscriptWindows(source, lambda v: v, 5)
    assert windows.get(2, 15) == [dict(start_s=10.2, end_s=11, text="10")]
    assert windows.buckets == {}


@pytest.mark.parametrize(
    "item",
    [
        (0, 5, 0, FinalizedTranscript([(5, 6, "belongs to next interval")])),
        (1, 5, 1, FinalizedTranscript([(0, 1, "unsettled gap")])),
        (0, 5, 0, FinalizedTranscript([(0, float("nan"), "invalid")])),
        (0, 5, 0, FinalizedTranscript([(2, 3, "later"), (1, 2, "earlier")])),
    ],
)
def test_invalid_publication_never_silently_drops_or_clips_text(item):
    with pytest.raises(ValueError, match="finalized media"):
        TranscriptWindows(iter([item]), lambda v: v, 5).get(0, 5)


def test_shared_real_decoder_uses_planner_and_yields_before_eof(monkeypatch):
    owner = threading.get_ident()
    original_pcm = media_stream.NativeMediaSource.blocks

    def checked_pcm(*args, **kwargs):
        assert threading.get_ident() == owner, "planned decode must retain its container owner"
        yield from original_pcm(*args, **kwargs)

    monkeypatch.setattr(media_stream.NativeMediaSource, "blocks", checked_pcm)
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        writer.writeframes(np.zeros(600 * RATE, dtype="<i2").tobytes())
    data = output.getvalue()
    read = calls = 0

    def read_at(offset, length):
        nonlocal read
        value = data[offset : offset + length]
        read += len(value)
        return value

    def transcribe(pcm):
        nonlocal calls
        calls += 1
        assert len(pcm) <= 10 * RATE * 4
        return [(4.8, 10.3, "native endpoint")]

    scan = _media_scan(
        "audio",
        columns=["window_number", "transcript"],
        limit=None,
        filters=None,
        window_s=5,
        max_batch_rows=32,
    )
    iterator = media_stream.source_batches(
        read_at,
        len(data),
        "test.wav",
        "audio",
        scan,
        transcribe,
        plan_audio=lambda a, eof: (0, min(len(a), 10 * RATE), min(len(a), 10 * RATE)),
        concurrency=2,
    )
    try:
        first = next(iterator)
        assert first.to_pylist()[0]["transcript"] == [
            dict(start_s=4.8, end_s=10.3, text="native endpoint")
        ]
        assert read < len(data) // 2
        assert calls <= 2
    finally:
        iterator.close()
