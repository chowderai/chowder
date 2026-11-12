"""Independent-review regressions: assertions precede implementation fixes."""

import pytest
from chowder.arrow._producer import media_stream


@pytest.mark.parametrize("midpoint", [0.5, 0.99, 1.0, 1.01, 1.5])
def test_reconciliation_preserves_exact_phrase_across_ownership_threshold(midpoint):
    old = media_stream.ChunkTranscript([(21, 26, "intro please leave it")], right_context=True)
    new = media_stream.ChunkTranscript([(0, midpoint * 2, "please leave it")], right_context=False)
    windows = media_stream.TranscriptWindows(
        iter([(0, 25, 0, old), (25, 30, 24, new)]), lambda value: value, 30
    )
    text = " ".join(row["text"] for row in windows.get(0, 30))
    assert text == "intro please leave it"


@pytest.mark.parametrize("start,end", [(0.2, 1.3), (0.1, 1.5), (0.0, 1.1)])
def test_reconciliation_cannot_replace_text_with_unowned_segment(start, end):
    current = media_stream.ChunkTranscript(
        [(21, 26, "this belongs to my sister please leave it")], right_context=True
    )
    following = media_stream.ChunkTranscript(
        [(start, end, "please leave it"), (1.5, 5, "beside the door")], right_context=False
    )
    windows = media_stream.TranscriptWindows(
        iter([(0, 25, 0, current), (25, 30, 24, following)]), lambda value: value, 30
    )
    assert [row["text"] for row in windows.get(0, 30)] == [
        "this belongs to my sister please leave it",
        "beside the door",
    ]


@pytest.mark.parametrize("scheme", ["http", "grpc"])
@pytest.mark.parametrize(
    "host", ["192.0.2.1", "localhost.example.org", "127.0.0.1.example.org", "[::2]"]
)
@pytest.mark.parametrize("flag", ["0", "false", "off", "no", "misspelled"])
def test_media_rejects_plaintext_bearer_before_constructing_client(monkeypatch, scheme, host, flag):
    import chowder

    monkeypatch.setenv("CHOWDER_ALLOW_INSECURE_BIND", flag)
    with (
        chowder.Engine(location=f"{scheme}://{host}:8815", token="dummy-review-token") as engine,
        pytest.raises((ValueError, RuntimeError), match=r"cleartext|TLS|insecure"),
    ):
        engine._session.media_flight_transport().capabilities()


def test_video_limit_zero_does_not_expand_sources(monkeypatch):
    from chowder.arrow._producer import shared
    from chowder.arrow._producer.media import _video

    monkeypatch.setenv("CHOWDER_MEDIA_STREAMING", "1")
    monkeypatch.setattr(shared, "_expand_source_glob", lambda *_: pytest.fail("source expanded"))
    assert list(_video.iter_video_batches("/nonexistent/*.mp4", columns=["source"], limit=0)) == []
