"""Stateful video decoding for the Rust-native MCAP reader.

Foxglove ``CompressedVideo`` specifies one encoded image per message and no B-frames, but real
producers can violate the latter. Codec contexts therefore live for the complete ordered file scan
so reference frames survive message boundaries, and every parsed access unit from one message
shares an opaque PTS token so delayed frames return to the correct MCAP row. The native FFmpeg
parser splits Annex-B messages into access units before decoding.

The native scan owns row ordering and Arrow construction. Independent channels share a bounded
process-wide pool, while packets within one channel remain serial. FFmpeg frame threading stays off
because its additional delayed releases would undermine exact message attribution; concurrency is
taken only across channels. A token producing anything other than one frame remains an explicit
row-local cardinality error and skips JPEG encoding.
"""

from __future__ import annotations

import platform
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Condition, Lock

from chowder._cancel import CANCEL_POLL_S, capture_cancel_check
from chowder._native import _McapPacketDecoder, _McapPacketFrame, _VideoCodecError
from chowder.runtime.hardware import _effective_cpu_count

_VIDEO_CODECS = {"h264": "h264", "avc": "h264", "h265": "hevc", "hevc": "hevc"}
_VIDEO_WORKERS = min(4, _effective_cpu_count(platform.system().lower()) or 1)
_WORK_QUANTUM = 8
_VIDEO_PAYLOAD_BUDGET_BYTES = 64 * 1024 * 1024
_EXECUTOR: ThreadPoolExecutor | None = None
_EXECUTOR_LOCK = Lock()

type _VideoOutcome = tuple[int, int, bytes | None, str | None, int | None, int | None, int]
type _PacketError = tuple[int, int, str]
type _ProjectedOutcome = tuple[int, bytes | None, str | None, int | None, int | None, int]
type _ProjectedError = tuple[int, str]
type _VideoBatch = tuple[list[_VideoOutcome], list[_PacketError]]


class _PayloadBudget:
    """One process-wide byte admission bound across all MCAP scan partitions."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._condition = Condition()
        self._used = 0

    def acquire(self, amount: int, cancelled: Callable[[], bool]) -> bool:
        with self._condition:
            while self._used > 0 and self._used + amount > self.limit:
                if cancelled():
                    return False
                self._condition.wait(timeout=CANCEL_POLL_S)
            if cancelled():
                return False
            self._used += amount
            return True

    def release(self, amount: int) -> None:
        with self._condition:
            self._used = max(0, self._used - amount)
            self._condition.notify_all()


_VIDEO_PAYLOAD_BUDGET = _PayloadBudget(_VIDEO_PAYLOAD_BUDGET_BYTES)


def _video_executor() -> ThreadPoolExecutor:
    global _EXECUTOR
    with _EXECUTOR_LOCK:
        if _EXECUTOR is None:
            _EXECUTOR = ThreadPoolExecutor(
                max_workers=_VIDEO_WORKERS,
                thread_name_prefix="chowder-mcap-video",
            )
        return _EXECUTOR


@dataclass(frozen=True)
class _PacketWork:
    token: int
    codec_name: str
    codec_label: str
    payload: bytes
    content: bool
    report_error: bool


@dataclass(frozen=True)
class _FinishWork:
    content: bool


@dataclass
class _ChannelState:
    queue: deque[_PacketWork | _FinishWork] = field(default_factory=deque)
    decoder: tuple[str, _McapPacketDecoder] | None = None
    running: bool = False
    future: Future[None] | None = None
    completed_token: int = -1
    finished: bool = False


class _McapVideoDecoder:
    """Decode ordered packets per channel while overlapping independent channels."""

    def __init__(self, *, _payload_budget: _PayloadBudget | None = None) -> None:
        self._cancel_check = capture_cancel_check()
        self._payload_budget = _payload_budget or _VIDEO_PAYLOAD_BUDGET
        self._condition = Condition()
        self._channels: dict[int, _ChannelState] = {}
        self._wanted: set[tuple[int, int]] = set()
        self._outcomes: deque[_VideoOutcome] = deque()
        self._packet_errors: deque[_PacketError] = deque()
        self._finish_errors: deque[tuple[int, str]] = deque()
        self._closed = False
        self._cancelled = False

    def decode(
        self,
        channel_id: int,
        token: int,
        codec: str,
        payload: bytes,
        content: bool,
        wanted: bool,
    ) -> _VideoBatch:
        codec_name = _VIDEO_CODECS.get(codec)
        if codec_name is None:
            return [], [(channel_id, token, f"unsupported MCAP video codec {codec!r}")]
        with self._condition:
            submission_error = self._submission_error_locked(channel_id)
            if submission_error is not None:
                return [], [(channel_id, token, submission_error)]
        if not self._payload_budget.acquire(len(payload), self._submission_stopped):
            message = (
                "MCAP video decoder is closed"
                if self._closed
                else "MCAP video decoder was cancelled"
            )
            self.cancel()
            return [], [(channel_id, token, message)]
        with self._condition:
            if self._closed:
                self._payload_budget.release(len(payload))
                return [], [(channel_id, token, "MCAP video decoder is closed")]
            state = self._channels.setdefault(channel_id, _ChannelState())
            if state.finished:
                self._payload_budget.release(len(payload))
                return [], [(channel_id, token, "MCAP video decoder channel is closed")]
            if wanted:
                self._wanted.add((channel_id, token))
            state.queue.append(_PacketWork(token, codec_name, codec, payload, content, wanted))
            self._schedule_locked(channel_id, state)
            return self._drain_locked()

    def wait(self, channel_id: int, token: int) -> _VideoBatch:
        """Wait until one channel has processed through ``token`` and return ready results."""
        with self._condition:
            state = self._channels.get(channel_id)
            while (
                state is not None
                and state.completed_token < token
                and not state.finished
                and not self._cancelled
            ):
                if self._cancel_check():
                    self._cancel_locked()
                    break
                self._condition.wait(timeout=CANCEL_POLL_S)
            return self._drain_locked()

    def discard(self, channel_id: int, token: int) -> None:
        with self._condition:
            self._wanted.discard((channel_id, token))

    def finish(
        self, content: bool
    ) -> tuple[list[_VideoOutcome], list[_PacketError], list[tuple[int, str]]]:
        """Drain every channel independently after all queued packets complete."""
        with self._condition:
            if self._cancelled:
                return [], [], []
            if not self._closed:
                self._closed = True
                for channel_id, state in self._channels.items():
                    if state.finished:
                        continue
                    state.queue.append(_FinishWork(content))
                    self._schedule_locked(channel_id, state)
            while any(state.running or not state.finished for state in self._channels.values()):
                if self._cancel_check():
                    self._cancel_locked()
                    return [], [], []
                self._condition.wait(timeout=CANCEL_POLL_S)
            outcomes, packet_errors = self._drain_locked()
            finish_errors = list(self._finish_errors)
            self._finish_errors.clear()
            self._wanted.clear()
            self._channels.clear()
            return outcomes, packet_errors, finish_errors

    def cancel(self) -> None:
        """Discard queued work without joining an active FFmpeg call."""
        with self._condition:
            self._cancel_locked()

    def close(self) -> None:
        """Cancel without blocking the GIL-held native graveyard flush."""
        self.cancel()

    def _submission_stopped(self) -> bool:
        return self._closed or self._cancel_check()

    def _submission_error_locked(self, channel_id: int) -> str | None:
        if self._closed:
            return "MCAP video decoder is closed"
        state = self._channels.get(channel_id)
        if state is not None and state.finished:
            return "MCAP video decoder channel is closed"
        return None

    def _cancel_locked(self) -> None:
        self._closed = True
        self._cancelled = True
        self._wanted.clear()
        for channel_id, state in list(self._channels.items()):
            self._discard_queue_locked(state)
            if state.future is not None and state.future.cancel():
                state.running = False
                state.future = None
            if not state.running:
                self._channels.pop(channel_id, None)
        self._outcomes.clear()
        self._packet_errors.clear()
        self._finish_errors.clear()
        self._condition.notify_all()

    def _schedule_locked(self, channel_id: int, state: _ChannelState) -> None:
        if state.running or state.finished or not state.queue or self._cancelled:
            return
        state.running = True
        try:
            state.future = _video_executor().submit(self._run_channel, channel_id)
        except RuntimeError as error:
            state.running = False
            self._discard_queue_locked(state)
            state.finished = True
            self._finish_errors.append(
                (channel_id, f"could not schedule MCAP video decoder: {error}")
            )
            self._condition.notify_all()

    def _run_channel(self, channel_id: int) -> None:
        try:
            for _ in range(_WORK_QUANTUM):
                with self._condition:
                    if self._cancel_check():
                        self._cancel_locked()
                    state = self._channels.get(channel_id)
                    if state is None or self._cancelled or not state.queue:
                        break
                    work = state.queue.popleft()
                if isinstance(work, _PacketWork):
                    worker_failure: str | None = None
                    try:
                        outcomes, errors = self._decode_packet(channel_id, state, work)
                    # Unexpected bridge defects are channel-fatal, not row-retryable.
                    except Exception as error:
                        outcomes = []
                        errors = (
                            [(work.token, f"MCAP video worker failed: {error}")]
                            if work.report_error
                            else []
                        )
                        worker_failure = f"MCAP video worker failed: {error}"
                    finally:
                        self._payload_budget.release(len(work.payload))
                    with self._condition:
                        if not self._cancelled:
                            self._outcomes.extend((channel_id, *row) for row in outcomes)
                            self._packet_errors.extend(
                                (channel_id, token, error) for token, error in errors
                            )
                        state.completed_token = max(state.completed_token, work.token)
                        if worker_failure is not None:
                            self._finish_errors.append((channel_id, worker_failure))
                            self._discard_queue_locked(state)
                            state.finished = True
                        self._condition.notify_all()
                    if worker_failure is not None:
                        break
                else:
                    try:
                        outcomes, errors, finish_error = self._drain_channel(
                            channel_id, state, work.content
                        )
                    # As above, this is the terminal worker boundary rather than a row-level catch.
                    except Exception as error:
                        outcomes = []
                        errors = []
                        finish_error = f"MCAP video worker failed while draining: {error}"
                    with self._condition:
                        if not self._cancelled:
                            self._outcomes.extend((channel_id, *row) for row in outcomes)
                            self._packet_errors.extend(
                                (channel_id, token, error) for token, error in errors
                            )
                            if finish_error is not None:
                                self._finish_errors.append((channel_id, finish_error))
                        state.finished = True
                        state.decoder = None
                        self._condition.notify_all()
                    break
        finally:
            with self._condition:
                state = self._channels.get(channel_id)
                if state is not None:
                    state.running = False
                    state.future = None
                    if self._cancelled:
                        self._channels.pop(channel_id, None)
                    elif not state.finished:
                        self._schedule_locked(channel_id, state)
                self._condition.notify_all()

    def _decode_packet(
        self, channel_id: int, state: _ChannelState, work: _PacketWork
    ) -> tuple[list[_ProjectedOutcome], list[_ProjectedError]]:
        current = state.decoder
        if current is None or current[0] != work.codec_name:
            context = _McapPacketDecoder(work.codec_name)
            current = (work.codec_name, context)
            state.decoder = current
        context = current[1]
        frames, error = context.decode_message(work.payload, work.token)
        if error is not None:
            with self._condition:
                self._wanted.discard((channel_id, work.token))
            outcomes, errors = self._project_frames(channel_id, frames, work.content)
            if work.report_error:
                errors.append((work.token, f"could not decode {work.codec_label} packet: {error}"))
            return outcomes, errors
        return self._project_frames(channel_id, frames, work.content)

    def _drain_channel(
        self, channel_id: int, state: _ChannelState, content: bool
    ) -> tuple[list[_ProjectedOutcome], list[_ProjectedError], str | None]:
        if state.decoder is None:
            return [], [], None
        codec, context = state.decoder
        frames, error = context.finish()
        outcomes, errors = self._project_frames(channel_id, frames, content)
        return (
            outcomes,
            errors,
            None if error is None else f"could not drain {codec} decoder: {error}",
        )

    def _project_frames(
        self, channel_id: int, frames: list[_McapPacketFrame], content: bool
    ) -> tuple[list[_ProjectedOutcome], list[_ProjectedError]]:
        selected: dict[int, list[_McapPacketFrame]] = {}
        with self._condition:
            for frame in frames:
                token = frame.pts
                if token is not None and (channel_id, token) in self._wanted:
                    selected.setdefault(token, []).append(frame)
        output: list[_ProjectedOutcome] = []
        errors: list[_ProjectedError] = []
        for token, token_frames in selected.items():
            frame_count = len(token_frames)
            if frame_count != 1:
                output.append((token, None, None, None, None, frame_count))
                continue
            frame = token_frames[0]
            try:
                image = frame.encode_jpeg() if content else None
                output.append((token, image, "jpeg", int(frame.width), int(frame.height), 1))
            except (_VideoCodecError, OSError, ValueError, OverflowError) as error:
                with self._condition:
                    self._wanted.discard((channel_id, token))
                errors.append((token, f"could not project video frame: {error}"))
        return output, errors

    def _discard_queue_locked(self, state: _ChannelState) -> None:
        released = sum(len(work.payload) for work in state.queue if isinstance(work, _PacketWork))
        state.queue.clear()
        self._payload_budget.release(released)

    def _drain_locked(self) -> _VideoBatch:
        outcomes = list(self._outcomes)
        errors = list(self._packet_errors)
        self._outcomes.clear()
        self._packet_errors.clear()
        return outcomes, errors
