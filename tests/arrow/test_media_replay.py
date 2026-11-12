"""Bounded finalized transcript events reuse the existing client result catalog."""

from types import SimpleNamespace

import chowder
import pytest
from chowder.arrow._producer.media_cache import SourceDigest, TranscriptStreamCache
from chowder.arrow._producer.media_replay import TranscriptRecording, output_key


@pytest.fixture
def recording(tmp_path):
    with chowder.Engine(cache_dir=str(tmp_path), progress=False):
        source = SourceDigest(
            lambda offset, length: b"source"[offset : offset + length], 6, lambda: None
        )
        source.read_at(0, 6)
        scan = SimpleNamespace(
            whisper_language=None,
            whisper_plan_pin=SimpleNamespace(cache_request_identity=lambda: "service"),
        )
        cache = TranscriptStreamCache(
            "name",
            lambda: None,
            scan,
            tmp_path,
            origin=0,
            kind="audio",
            source=source,
            finalized=True,
            candidate_identities=lambda: (output_key("media", "model"),),
            output_identity=lambda: recorder.effective,
        )
        recorder = TranscriptRecording(cache)
        try:
            yield recorder, cache
        finally:
            cache.close()


def window(**over):
    return {
        "type": "transcript_window",
        "start": 0.0,
        "stop": 3.0,
        "origin": 0.0,
        "segments": [[1.0, 3.5, "boundary speech"]],
        **over,
    }


def receipt():
    return {
        "type": "transcription",
        "media_output_equivalence_id": "media",
        "output_equivalence_id": "model",
    }


def test_record_replay_preserves_native_endpoint_and_authenticated_duration(recording):
    recorder, cache = recording
    recorder.event({"type": "media_info", "duration_s": 3.0})
    recorder.event(window())
    recorder.event({"type": "transcript_complete", "stop": 3.0})
    recorder.event(receipt())  # A final pending row may carry the first output receipt.
    assert recorder.complete
    cache.complete()
    replay = cache.read()
    assert replay is not None
    assert list(replay) == [(0.0, 3.0, 0.0, [(1.0, 3.5, "boundary speech")])]
    assert cache.duration == 3.0


def test_one_source_cannot_mix_effective_output_identities(recording):
    recorder, cache = recording
    recorder.event({"type": "media_info", "duration_s": 3})
    recorder.event(window())
    recorder.event(receipt())
    recorder.event(receipt())  # Identical receipts are harmless.
    with pytest.raises(RuntimeError, match="output identity changed"):
        recorder.event({**receipt(), "output_equivalence_id": "another-allowed-output"})
    assert not recorder.complete and cache.read() is None


@pytest.mark.parametrize(
    "event",
    [
        window(start=1.0),
        window(stop=float("nan")),
        window(origin=-1),
        window(segments=None),
        window(segments=[[2, 1, "bad"]]),
        window(segments=[[1, 2, None]]),
        window(segments=[[3, 4, "unowned"]]),
        window(segments=[[2, 3, "two"], [1, 2, "one"]]),
        {"type": "transcript_complete", "stop": 3},
    ],
)
def test_invalid_event_cannot_become_a_cache_entry(recording, event):
    recorder, cache = recording
    recorder.event({"type": "media_info", "duration_s": 3.0})
    with pytest.raises(RuntimeError, match="invalid media"):
        recorder.event(event)
    assert not recorder.complete
    assert cache.read() is None


def test_event_order_requires_source_info_and_no_post_completion_windows(recording):
    recorder, _ = recording
    with pytest.raises(RuntimeError, match="precedes"):
        recorder.event(window())
    recorder.event({"type": "media_info", "duration_s": 3})
    with pytest.raises(RuntimeError, match="duplicate"):
        recorder.event({"type": "media_info", "duration_s": 3})
    recorder.event(window())
    recorder.event({"type": "transcript_complete", "stop": 3})
    with pytest.raises(RuntimeError, match="after completion"):
        recorder.event(window(start=3, stop=6))


def test_cache_admission_failure_does_not_fail_transcript_transport(recording, monkeypatch):
    from chowder.arrow._producer import media_cache

    recorder, cache = recording
    monkeypatch.setattr(media_cache, "MAX_WINDOW_BYTES", 1)
    recorder.event({"type": "media_info", "duration_s": 3})
    recorder.event(window())
    recorder.event(receipt())
    recorder.event({"type": "transcript_complete", "stop": 3})
    cache.complete()
    assert cache.disabled and cache.read() is None


def test_unavailable_stream_discards_staging_without_discarding_query(recording):
    recorder, cache = recording
    recorder.event({"type": "media_info", "duration_s": 3})
    recorder.event(window())
    recorder.event({"type": "transcript_unavailable"})
    assert cache.disabled
    cache.complete()
    assert cache.read() is None


@pytest.mark.parametrize("duration", [None, 0.0])
def test_unknown_or_empty_duration_declines_cache(recording, duration):
    recorder, cache = recording
    recorder.event({"type": "media_info", "duration_s": duration})
    recorder.event(window())
    recorder.event(receipt())
    recorder.event({"type": "transcript_complete", "stop": 3})
    cache.complete()
    assert cache.disabled and cache.read() is None


def test_unpinned_source_uses_transport_without_cache_or_capability_probe(monkeypatch):
    from chowder.arrow._producer import media_replay

    monkeypatch.setattr(
        media_replay.media_wire, "media_capabilities", lambda *_: pytest.fail("cache probe")
    )
    calls = []

    def transport(*_args, **kwargs):
        calls.append(kwargs)
        yield "row"

    monkeypatch.setattr(media_replay.media_wire, "remote_batches", transport)
    released = []
    hold = SimpleNamespace(close=lambda: released.append(True))
    result = list(
        media_replay.cached_remote_batches(
            lambda *_: b"source",
            6,
            "mutable-url",
            "audio",
            SimpleNamespace(need_transcript=True),
            "endpoint",
            None,
            cache_dir=None,
            source_id=None,
            validate_source=lambda: None,
            transport=SimpleNamespace(media_lease=lambda: hold),
        )
    )
    assert result == ["row"] and "on_event" not in calls[0]
    # The source's exchanges run on the lease it holds, released afterwards.
    assert isinstance(calls[0]["transport"], media_replay._Leased)
    assert released == [True]
