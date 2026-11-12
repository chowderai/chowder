"""Backend-selected audio spans within the shared bounded media scheduler.

This module owns only PCM buffering and source advancement, not VAD, inference,
or text reconciliation. Local's native continuation path is unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator
from typing import Any

import numpy as np

from chowder._cancel import raise_if_cancelled

RATE = 16000


def planned_audio_chunks(
    blocks: Iterator[np.ndarray],
    plan: Callable[[np.ndarray, bool], tuple[int, int, int]],
    *,
    buffer_samples: int,
    stop: Callable[[], bool] = lambda: False,
    on_complete: Callable[[float], Any] = lambda _end: None,
) -> Generator[tuple[float, float, float, np.ndarray], None, None]:
    """Yield (publication_start, publication_end, input_start, independent PCM).

    A plan returns (input_start, input_end, advance) in relative sample indices.
    An empty input advances known nonspeech but still yields a progress item:
    scheduler prefill must not scan an unlimited silent tail before publishing
    earlier completed speech. Pending storage is fixed; only yielded work owns
    copied PCM. The caller's existing work/result window supplies queue bounds.
    """
    if type(buffer_samples) is not int or not 0 < buffer_samples <= 32 * RATE:
        raise ValueError("invalid bounded media planning capacity")
    pending = np.empty(buffer_samples, dtype="<f4")
    filled = position = block_at = 0
    block = np.empty(0, dtype="<f4")
    eof = False
    blocks = iter(blocks)

    def next_block() -> bool:
        nonlocal block, block_at
        try:
            block = next(blocks)
        except StopIteration:
            return False
        if (
            not isinstance(block, np.ndarray)
            or block.dtype != np.dtype("<f4")
            or block.ndim != 1
            or not 0 < len(block) <= RATE
            or not np.isfinite(block).all()
        ):
            raise ValueError("planned media requires finite mono float32 blocks of at most 1s")
        block_at = 0
        return True

    try:
        while True:
            if stop():
                return
            raise_if_cancelled()
            while filled < buffer_samples and not eof:
                if stop():
                    return
                raise_if_cancelled()
                if block_at == len(block):
                    eof = not next_block()
                    if eof:
                        break
                take = min(buffer_samples - filled, len(block) - block_at)
                pending[filled : filled + take] = block[block_at : block_at + take]
                filled += take
                block_at += take
            if not eof and filled == buffer_samples and block_at == len(block):
                eof = not next_block()
            if not filled:
                return
            view = pending[:filled].view()
            view.flags.writeable = False
            start, end, advance = plan(view, eof)
            if (
                any(type(v) is not int for v in (start, end, advance))
                or not 0 < advance <= filled
                or not 0 <= start <= end <= advance
                or end - start > 30 * RATE
                or (start == end and start != 0)
            ):
                raise ValueError("invalid media speech plan")
            pcm = pending[start:end].copy()
            origin = position
            position += advance
            np.copyto(pending[: filled - advance], pending[advance:filled])
            filled -= advance
            if eof and filled == 0:
                on_complete(position / RATE)
            yield origin / RATE, position / RATE, (origin + start) / RATE, pcm
    finally:
        close = getattr(blocks, "close", None)
        if close is not None:
            close()


# The speech-planning contract a `speech_regions` transcription endpoint declares: its VAD splits
# continuous speech at 30 s (`max_speech_duration_s=30`) and pads each region by 400 ms, so 31 s of
# lookahead always finalizes at least one region. A planner with other values must not use these.
SPEECH_MAX_SAMPLES = 30 * RATE
SPEECH_PADDING_SAMPLES = 400 * RATE // 1000
SPEECH_LOOKAHEAD_SAMPLES = 31 * RATE


def next_speech_span(regions: list[tuple[int, int]], size: int, eof: bool) -> tuple[int, int, int]:
    """Return (model_start, model_end, source_advance) in input samples for `planned_audio_chunks`.

    `regions` are the endpoint's ordered speech regions within the buffer. A region ending at the
    input edge is not evidence that speech ended: it is retained and refilled after discarding
    only its leading nonspeech. An empty span advances nonspeech without inference. A nonempty span
    holds whole completed regions, keeps internal pauses and never exceeds the model's 30 s. This
    is bounded-input VAD, not bit-identical whole-file VAD state.
    """
    if not 0 < size <= SPEECH_LOOKAHEAD_SAMPLES or (not eof and size != SPEECH_LOOKAHEAD_SAMPLES):
        raise ValueError("speech planner requires a full bounded buffer or EOF")
    previous = 0
    for start, end in regions:
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= previous <= start < end <= size
        ):
            raise ValueError("invalid ordered speech regions")
        previous = end
    if not regions:
        # Keep enough nonspeech to supply the leading speech padding when speech starts in the
        # next decoder block.
        return 0, 0, size if eof else size - SPEECH_PADDING_SAMPLES
    start = end = regions[0][0]
    for _, region_end in regions:
        if not eof and region_end == size:
            break
        if region_end - start > SPEECH_MAX_SAMPLES:
            break
        end = region_end
    if end > start:
        return start, end, end
    if start > 0:
        return 0, 0, start
    # Never turn a VAD contract failure into a hard cut: a correctly configured endpoint splits
    # continuous speech before this 31 s buffer fills.
    raise ValueError("the speech-planning endpoint did not finalize a bounded speech region")
