"""Frame lookahead preserves bounded streaming and native-cursor retirement."""

import threading
import time

import pytest
from chowder.arrow._producer.media_stream import _prefetched_video_rows


def test_paused_consumer_has_bounded_lookahead_and_resumes_in_order():
    full = threading.Event()
    excess = threading.Event()
    retired = threading.Event()
    closed = threading.Event()
    produced = []

    class Video:
        def close(self):
            closed.set()

    def rows():
        try:
            for index in range(100):
                if closed.is_set():
                    return
                produced.append(index)
                if len(produced) == 10:
                    full.set()
                if len(produced) > 10:
                    excess.set()
                yield index
        finally:
            retired.set()

    stream = _prefetched_video_rows(Video(), rows())
    try:
        assert next(stream) == 0
        assert full.wait(2), "decode did not progress while consumer held its row"
        assert not excess.wait(0.1), "lookahead grew beyond queue, producer and consumer rows"
        assert list(stream) == list(range(1, 100))
        assert closed.is_set() and retired.is_set()
    finally:
        stream.close()


def test_close_interrupts_pending_native_read_before_join():
    entered = threading.Event()
    interrupted = threading.Event()
    retired = threading.Event()

    class Video:
        def close(self):
            interrupted.set()

    def rows():
        try:
            yield 0
            entered.set()
            assert interrupted.wait(2), "producer join happened before native read cancellation"
        finally:
            retired.set()

    stream = _prefetched_video_rows(Video(), rows())
    try:
        assert next(stream) == 0
        assert entered.wait(2)
        began = time.monotonic()
        stream.close()
        assert time.monotonic() - began < 1
        assert interrupted.is_set() and retired.is_set()
    finally:
        interrupted.set()
        stream.close()


def test_decode_failure_surfaces_after_delivered_prefix_and_closes_cursor():
    closed = threading.Event()
    retired = threading.Event()

    class Video:
        def close(self):
            closed.set()

    def rows():
        try:
            yield 0
            yield 1
            raise ValueError("source changed")
        finally:
            retired.set()

    stream = _prefetched_video_rows(Video(), rows())
    assert next(stream) == 0
    assert next(stream) == 1
    with pytest.raises(ValueError, match="source changed"):
        next(stream)
    assert closed.is_set() and retired.is_set()
