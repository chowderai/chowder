"""Bounded exact-advance adapter contracts; no model/runtime dependency."""

import numpy as np
import pytest
from chowder.arrow._producer.media_native import LEFT, RATE, RIGHT, WINDOW, window_results


class Session:
    def __init__(self, duration, *, advance=25 * RATE, invalid=None):
        self.duration = duration
        self.cursor = self.calls = 0
        self.closed = False
        self.advance = advance
        self.invalid = invalid

    def run(self, data, left, eof, cancel_check):
        assert not self.closed
        pcm = np.frombuffer(data, dtype="<f4")
        origin = self.cursor - left
        np.testing.assert_array_equal(pcm, np.arange(origin, origin + len(pcm), dtype="<f4"))
        assert len(pcm) <= WINDOW + LEFT + RIGHT
        assert left == min(self.cursor, LEFT)
        # A exactly-full window may reach source end before the decoder has
        # been pulled again to observe EOF. Never read ahead solely to know it.
        if eof:
            assert origin + len(pcm) == self.duration
        else:
            assert len(pcm) == left + WINDOW + RIGHT
        self.calls += 1
        advance = min(self.advance, len(pcm) - left)
        self.cursor += advance
        if self.invalid is not None:
            advance = self.invalid
        return [(left / RATE, (left + advance) / RATE, "same words same words")], advance

    def close(self):
        self.closed = True


def source(duration, counters):
    try:
        for start in range(0, duration, RATE):
            counters["blocks"] += 1
            yield np.arange(start, min(start + RATE, duration), dtype="<f4")
    finally:
        counters["closed"] = True


@pytest.mark.parametrize("duration", [800, 1600, 1601, 30 * RATE + 800, 61 * RATE, 125 * RATE])
@pytest.mark.parametrize("advance", [800, 25 * RATE, 30 * RATE])
def test_exact_sample_feedback_and_cleanup(duration, advance):
    counters = dict(blocks=0, closed=False)
    session = Session(duration, advance=advance)
    results = list(window_results(source(duration, counters), lambda: session))
    assert results
    assert session.closed and counters["closed"]
    assert duration - 1600 <= round(results[-1][1] * RATE) <= duration
    assert all(row[3].left_reconciled for row in results)


def test_backpressure_and_limit_do_not_start_another_native_call():
    counters = dict(blocks=0, closed=False)
    session = Session(120 * RATE)
    iterator = window_results(source(session.duration, counters), lambda: session, required_end=5)
    first = next(iterator)
    assert first[1] == 25
    assert session.calls == 1 and counters["blocks"] == 31
    assert not session.closed  # only the small session checkpoint may remain live
    assert list(iterator) == []
    assert session.calls == 1 and session.closed and counters["closed"]


def test_close_and_stop_release_session_and_decoder():
    counters = dict(blocks=0, closed=False)
    session = Session(120 * RATE)
    stopped = False
    iterator = window_results(
        source(session.duration, counters), lambda: session, stop=lambda: stopped
    )
    next(iterator)
    stopped = True
    assert list(iterator) == []
    assert session.calls == 1 and session.closed and counters["closed"]


@pytest.mark.parametrize("invalid", [0, -1, WINDOW + 1, True, 1.2])
def test_invalid_advance_fails_closed(invalid):
    counters = dict(blocks=0, closed=False)
    session = Session(120 * RATE, invalid=invalid)
    with pytest.raises(ValueError):
        list(window_results(source(session.duration, counters), lambda: session))
    assert session.closed and counters["closed"]


def test_source_pipeline_publishes_before_eof_and_closes_native_session():
    from chowder.arrow._producer import media_stream

    from tests.arrow.test_media_stream import CountingSource, scan, wav_bytes

    opened = []

    class Native:
        calls = 0
        closed = False

        def __init__(self):
            opened.append(self)

        def run(self, pcm, offset, eof, cancel):
            self.calls += 1
            start = offset / RATE
            return [(start + 1, start + 2, "repeat repeat")], min(25 * RATE, len(pcm) // 4 - offset)

        def close(self):
            self.closed = True

    def unused(_pcm):
        raise AssertionError("independent chunk path must not run")

    unused.native_windows = Native
    source = CountingSource(wav_bytes(180))
    iterator = media_stream.source_batches(
        source.read_at, len(source.data), "test.wav", "audio", scan(), unused
    )
    first = next(iterator)
    assert first.num_rows == 5 and opened[0].calls == 1
    assert first.column("transcript")[0].as_py()[0]["text"] == "repeat repeat"
    assert source.bytes < len(source.data)
    iterator.close()
    assert opened[0].closed
