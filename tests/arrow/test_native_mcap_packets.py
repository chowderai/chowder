"""Pinned packet fixtures: upstream presentation order, never a legacy decoder oracle."""

import base64
import io
import json
from pathlib import Path

import pytest
from chowder._native import _McapPacketDecoder
from chowder.arrow.mcap_media import _McapVideoDecoder
from PIL import Image

from tests._media_guards import forbid_pyav

FIXTURES = json.loads((Path(__file__).parents[1] / "data/mcap_packet_fixtures.json").read_text())[
    "fixtures"
]


@pytest.fixture(autouse=True)
def native_only(monkeypatch):
    forbid_pyav(monkeypatch)


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda fixture: fixture["codec"])
def test_native_packets_preserve_upstream_delayed_frame_attribution(fixture):
    decoder = _McapPacketDecoder(fixture["codec"])
    frames = []
    for token, packet in enumerate(fixture["packets"]):
        ready, error = decoder.decode_message(base64.b64decode(packet), token)
        assert error is None
        frames.extend(ready)
    assert 0 < len(frames) < len(fixture["packets"]), "must exercise early output and delayed tail"
    tail, error = decoder.finish()
    assert error is None
    assert tail
    frames.extend(tail)
    assert [frame.pts for frame in frames] == fixture["presentation_tokens"]
    for frame in frames:
        assert (frame.width, frame.height) == (fixture["width"], fixture["height"])
        image = frame.encode_jpeg()
        assert image == frame.encode_jpeg()
        with Image.open(io.BytesIO(image)) as decoded:
            assert decoded.format == "JPEG"
            assert decoded.size == (fixture["width"], fixture["height"])
    assert decoder.finish() == ([], None)
    assert decoder.decode_message(base64.b64decode(fixture["packets"][0]), 8)[1] is not None


@pytest.mark.parametrize("content", [False, True])
def test_native_channel_workers_keep_independent_codec_state(content):
    decoder = _McapVideoDecoder()
    outcomes, errors = [], []
    try:
        for token in range(8):
            for channel, fixture in enumerate(FIXTURES):
                ready, failed = decoder.decode(
                    channel,
                    token,
                    fixture["codec"],
                    base64.b64decode(fixture["packets"][token]),
                    content,
                    True,
                )
                outcomes.extend(ready)
                errors.extend(failed)
        ready, failed, finish_errors = decoder.finish(content)
        outcomes.extend(ready)
        errors.extend(failed)
        assert not errors and not finish_errors
        assert len(outcomes) == 16
        assert {(row[0], row[1]) for row in outcomes} == {
            (channel, token) for channel in range(2) for token in range(8)
        }
        for _, _, image, format_, width, height, count in outcomes:
            assert (format_, width, height, count) == ("jpeg", 64, 48, 1)
            assert (image is not None) == content
    finally:
        decoder.close()
