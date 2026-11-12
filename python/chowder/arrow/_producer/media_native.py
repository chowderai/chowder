"""Exact native-window feedback over bounded incremental PCM.

The Local transcription adapter uses this feedback policy inside the shared media
pipeline. Cloud supplies independently scheduled bounded chunks instead. Native
state is released after every session.run(); there is no batch ABI dependency.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import numpy as np

from chowder._cancel import capture_cancel_check, raise_if_cancelled

RATE = 16000
WINDOW = 480000
LEFT = 1600
RIGHT = 3200
POLICY = "media-native-window-v2-exact-seek-checkpoint-eof"


class NativeTranscript(list[tuple[float, float, str]]):
    # Native history/advancement already owns these words. Never apply arbitrary
    # fixed-chunk suffix deduplication to a legitimate repeated phrase.
    left_reconciled = True


def window_results(
    blocks: Any,
    session_factory: Any,
    *,
    required_end: float = math.inf,
    stop: Any = lambda: False,
    on_complete: Any = lambda: None,
) -> Any:
    """Pull one native window at a time; completed yields retain no owned PCM copy.

    The fixed pending buffer is <=30.3 s. One decoder-produced block can also be
    live; no queue grows with source duration. The consumer's pull
    is backpressure: neither another decode window nor native call runs at yield.
    """
    pending = np.empty(WINDOW + LEFT + RIGHT, dtype="<f4")
    filled = cursor = 0
    block = np.empty(0, dtype="<f4")
    block_at = 0
    eof = False
    blocks = iter(blocks)
    session = None
    try:
        while cursor / RATE < required_end:
            if stop():
                return
            raise_if_cancelled()
            left = min(cursor, LEFT)
            target = left + WINDOW + RIGHT
            while filled < target and not eof:
                if stop():
                    return
                raise_if_cancelled()
                if block_at == len(block):
                    try:
                        block = next(blocks)
                    except StopIteration:
                        eof = True
                        break
                    if not isinstance(block, np.ndarray) or block.ndim != 1:
                        raise ValueError("native media requires one-dimensional PCM blocks")
                    block_at = 0
                count = min(target - filled, len(block) - block_at)
                pending[filled : filled + count] = block[block_at : block_at + count]
                filled += count
                block_at += count
            if filled <= left:
                if eof:
                    on_complete()
                return
            if session is None:
                session = session_factory()
            segments, advance = session.run(
                pending[:filled].tobytes(), left, eof, capture_cancel_check()
            )
            if isinstance(advance, bool) or not isinstance(advance, int):
                raise ValueError("native media returned a non-integer advance")
            if not 0 < advance <= min(WINDOW, filled - left):
                raise ValueError("native media returned invalid sample advancement")
            start, end, origin = cursor / RATE, (cursor + advance) / RATE, (cursor - left) / RATE
            cursor += advance
            discard = advance + left - min(cursor, LEFT)
            # copyto handles overlapping storage; no source-duration accumulation.
            np.copyto(pending[: filled - discard], pending[discard:filled])
            filled -= discard
            complete = eof and filled - min(cursor, LEFT) <= 1600
            if complete:
                on_complete()
            yield start, end, origin, NativeTranscript(segments)
            if complete:
                return
    finally:
        if session is not None:
            session.close()
        if hasattr(blocks, "close"):
            with contextlib.suppress(Exception):
                blocks.close()
