"""Canonical native decoding preserves streaming over custom positional I/O."""

import contextlib

import pytest
from chowder._native import _ByteSource
from chowder.arrow._producer import media_stream

from tests.arrow import test_media_stream as contracts


@pytest.fixture(autouse=True)
def native_custom_source(monkeypatch):
    original = media_stream.source_batches

    def batches(read_at, size, *args, **kwargs):
        assert "native_media" not in kwargs
        with contextlib.closing(_ByteSource._from_range_transport(size, read_at)) as source:
            yield from original(
                read_at,
                size,
                *args,
                native_media=media_stream.NativeMediaSource(source, media_stream.READ_SIZE),
                **kwargs,
            )

    monkeypatch.setattr(media_stream, "source_batches", batches)


def test_early_audio_and_bounded_ranges():
    contracts.test_audio_first_batch_before_eof_and_bounded_requests()


def test_audio_limit():
    contracts.test_limit_stops_audio_decode_and_inference()


def test_cancellation_before_more_source_reads():
    contracts.test_cancellation_stops_before_next_audio_chunk()


def test_replenishment_order_and_backpressure(monkeypatch):
    contracts.test_chunk_conveyor_overlaps_orders_and_bounds_lookahead(monkeypatch)


def test_video_frames_and_transcripts(tmp_path):
    contracts.test_video_frames_and_transcript_rows_are_incremental(tmp_path)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("window_number", [1, 6, 7, 11])
@pytest.mark.parametrize("limit", [None, 1])
def test_filter_and_limit_preserve_boundary_speech(native, window_number, limit):
    contracts.test_filtered_transcripts_match_unfiltered_windows(native, window_number, limit)
