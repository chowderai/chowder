"""Bounded media pipeline shared by Local and Cloud execution.

A seekable byte source is the decoder boundary. Backend-specific transcription
windows feed common frame extraction, ordered row assembly and backpressure.
"""

from __future__ import annotations

import contextlib
import io
import math
import re
import threading
import time
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, BinaryIO, cast

import numpy as np
import pyarrow as pa

from chowder._cancel import QueryCancelledError, capture_cancel_check, raise_if_cancelled
from chowder._config import env_int, env_opt_out
from chowder._flight_contract import MEDIA_CHUNK_CONCURRENCY_MAX
from chowder._native import _MEDIA_READ_SIZE

from .media import _audio, _decode, _transcript
from .media import _scan as scan_impl
from .shared import _failure_message, _warn_result_change

if TYPE_CHECKING:
    from chowder._native import _ByteSource
    from chowder.reader_config import ReaderConfig

    from .media_cache import SourceDigest

RATE = 16000
READ_SIZE = _MEDIA_READ_SIZE
CORE_S = 25
CONTEXT_S = 1
POLICY = "media-stream-pcm-v5-quiet20to25-adaptive-context1-owned-boundary"


def native_source_for_handle(
    target: Any, *, strict_identity: bool = True
) -> tuple[_ByteSource, int | None]:
    """Pin a native source, adapting only custom Python I/O through the range boundary.

    The optional descriptor remains borrowed from target; only the returned
    native source owns a duplicate. Callers must keep target open while using fd.
    """
    from chowder._native import _ByteSource

    fd = None
    try:
        fd = target.fileno()
    except QueryCancelledError:
        raise
    except (AttributeError, OSError, io.UnsupportedOperation):
        pass
    source = (
        _ByteSource.from_fd(fd, strict_identity=strict_identity)
        if fd is not None
        else getattr(target, "native_source", None)
    )
    if source is None:
        # Custom handles and in-memory feeds keep Python I/O, not a second decoder.
        # Audio/video cursors are independent; serialize their seek/read pair on
        # this one borrowed handle even when its read implementation releases the GIL.
        position = target.tell()
        target.seek(0, io.SEEK_END)
        size = target.tell()
        target.seek(position)
        lock = threading.Lock()

        def read_at(offset: int, length: int) -> bytes:
            with lock:
                target.seek(offset)
                return bytes(target.read(length))

        source = _ByteSource._from_range_transport(size, read_at)
    return source, fd


@lru_cache(maxsize=1)
def pcm_output_identity() -> Any:
    from chowder._native import _audio_decoder_identity

    return _audio_decoder_identity()


@dataclass(frozen=True)
class NativeMediaSource:
    """Source and byte-bound control plane; reuses native cursor/codec ownership."""

    source: _ByteSource
    readahead: int

    def blocks(self, origin: float, digest: SourceDigest | None) -> Iterator[np.ndarray]:
        from chowder._native import _AudioCodecError

        try:
            with contextlib.closing(
                self.source.open_audio(
                    origin, self.readahead, digest=digest.native_state if digest else None
                )
            ) as reader:
                for block in reader:
                    raise_if_cancelled()
                    yield np.frombuffer(block, dtype=np.float32).astype("<f4", copy=False)
        except _AudioCodecError as error:
            # Only codec failures become unknown-transcript rows. Source errors,
            # changed objects, and cancellation preserve their fatal contracts.
            raise AudioDecodeError(_failure_message("transcribe", error)) from error


def _prefetched_video_rows(video: Any, rows: Any) -> Generator[Any, None, None]:
    """Overlap frame decode with transcript waits using the shared bounded producer.

    One producer retains at most the existing eight queued rows, its current row,
    and the consumer's row. The native cursor remains the sole decoder owner.
    """
    from .shared import _threaded_batch_stream

    def produce(emit: Any, stopped: Any) -> None:
        with contextlib.closing(rows):
            for row in rows:
                if stopped.is_set():
                    return
                emit(row)

    stream = _threaded_batch_stream(produce)
    try:
        for row in stream:  # noqa: UP028 — cancel the cursor before closing the delegate
            yield row
    finally:
        # Cancel a pending native read before joining its producer. Explicit
        # iteration avoids yield-from closing the stream before this interrupt.
        try:
            video.close()
        finally:
            stream.close()


def result_output_identity() -> str:
    """Decoded result equivalence, including current native device selection.

    Host discovery is shared/cached below; do not cache this without its inputs,
    since a changed device mask must not retain the previous result identity.
    """
    from chowder._native import _video_encoder_identity
    from chowder.runtime.plan import canonical_fingerprint

    return canonical_fingerprint(
        "chowder.media.source-results",
        2,
        {
            "pipeline": POLICY,
            "processing": {
                "pcm": pcm_output_identity(),
                "video": _video_encoder_identity(),
            },
        },
    )


class AudioDecodeError(Exception):
    """A codec failure, distinct from transport, source mutation, or ASR failure."""


def quiet_cut(samples: np.ndarray) -> int:
    """Prefer a 200ms quiet interval in the last 5s; cap continuous speech at 25s.

    This is a deterministic boundary heuristic, not a replacement for backend VAD.
    Context overlap remains necessary at a forced continuous-speech boundary.
    """
    step = RATE // 5
    end = min(len(samples), CORE_S * RATE)
    for stop in range(end, max(0, end - 5 * RATE), -step):
        block = samples[stop - step : stop]
        if len(block) and float(np.sqrt(np.mean(block * block))) < 0.003:
            return stop
    return end


def audio_chunks(
    blocks: Iterator[np.ndarray],
    *,
    on_complete: Callable[[float], Any] = lambda _end: None,
) -> Generator[tuple[float, float, float, np.ndarray], None, None]:
    """Up to 25s ownership intervals, retaining context only at forced speech cuts.

    Each result carries (core_start, core_end, input_start, PCM). Inference outputs
    belong to the interval containing their midpoint; context is never emitted twice
    simply because the same audio was submitted twice. ASR wording is not guaranteed
    identical across independently decoded contexts. Quiet cuts omit overlap;
    forced cuts retain 1s on either side, at most 27s total.
    """
    core, context = CORE_S * RATE, CONTEXT_S * RATE
    pending = np.empty(core + context, dtype="<f4")
    used = 0
    left = np.empty(0, dtype="<f4")
    start = 0
    for block in blocks:
        # A codec may hand us a large frame: split it before copying into pending.
        cursor = 0
        while cursor < len(block):
            take = min(len(pending) - used, len(block) - cursor)
            pending[used : used + take] = block[cursor : cursor + take]
            used += take
            cursor += take
            if used == len(pending):
                cut = quiet_cut(pending[:core])
                quiet = pending[max(0, cut - RATE // 5) : cut]
                soft = len(quiet) == RATE // 5 and float(np.sqrt(np.mean(quiet * quiet))) < 0.003
                right = 0 if soft else context
                pcm = np.concatenate((left, pending[: cut + right]))
                yield start / RATE, (start + cut) / RATE, (start - len(left)) / RATE, pcm
                left = np.empty(0, dtype="<f4") if soft else pending[cut - context : cut].copy()
                # Compact once per window, not once per decoder block. Yielded PCM
                # owns its storage and cannot be mutated by this reusable buffer.
                remaining = used - cut
                pending[:remaining] = pending[cut:used].copy()
                used = remaining
                start += cut
    if used:
        on_complete((start + used) / RATE)
        yield (
            start / RATE,
            (start + used) / RATE,
            (start - len(left)) / RATE,
            np.concatenate((left, pending[:used])),
        )


def local_transcriber(scan: Any, progress: Any) -> Callable[[bytes], Any]:
    """Local adapter: bounded continuation, never independent/whole-file fallback.

    Only the approved window ABI is required, not the experimental batch ABI.
    Text-only chunk caches cannot replay native continuation and are not used.
    """

    language = scan.whisper_language
    if language in {"", "auto"}:
        language = None

    def native_session() -> Any:
        from chowder._native import NativeMediaSession

        plan = scan.whisper_plan_pin.resolve()
        native_plan = _transcript._preload_whisper(_transcript._require_whisper(), plan, progress)
        return NativeMediaSession(plan.model_path, native_plan, language, plan.execution.threads)

    class NativeOnly:
        native_windows = staticmethod(native_session)

        def __call__(self, _pcm: bytes) -> Any:
            raise RuntimeError("native windows require sample-advance feedback")

    return NativeOnly()


class ChunkTranscript(list[tuple[float, float, str]]):
    """Text-only worker result carrying the right-context ownership contract."""

    def __init__(self, segments: Any, *, right_context: bool) -> None:
        super().__init__(segments)
        self.right_context = right_context
        self.left_reconciled = False


def _one_word_edit(left: list[str], right: list[str]) -> int:
    """Return 0/1 edit, or 2 when the bounded overlap is not a near-exact match."""
    if abs(len(left) - len(right)) > 1:
        return 2
    i = j = edits = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            i += 1
            j += 1
            continue
        edits += 1
        if edits > 1:
            return 2
        if len(left) >= len(right):
            i += 1
        if len(right) >= len(left):
            j += 1
    return edits + (i < len(left) or j < len(right))


def _owns_segment(start: float, stop: float, origin: float, a: float, b: float) -> bool:
    """One timestamp/ownership rule for both repair and eventual publication."""
    a, b = float(a) + origin, float(b) + origin
    if not math.isfinite(a) or not math.isfinite(b) or b < a:
        raise ValueError("invalid transcription timestamps")
    return start <= (a + b) / 2 < stop


def reconcile_boundary(current: Any, following: Any) -> None:
    """Repair only a held, temporally overlapping suffix/prefix before publishing.

    A hard cut can make one ASR call guess a truncated word differently. Permit
    one word edit only with a three-word exact leading anchor and >=80% agreement.
    A five-word exact anchor may also identify a truncated ending (at most two
    uncertain words). Prefer the following call's continuation in its own interval
    rather than assigning corrected words an invented pre-boundary timestamp.
    Quiet/nonoverlapping intervals and already published rows are never rewritten.
    """
    start, boundary, origin, segments = current
    next_start, next_end, next_origin, next_segments = following
    if next_start != boundary or next_origin >= boundary:
        return
    old_index = next(
        (
            i
            for i in reversed(range(len(segments)))
            if segments[i][2].strip()
            and origin + segments[i][1] > boundary
            and _owns_segment(start, boundary, origin, *segments[i][:2])
        ),
        None,
    )
    new_index = next(
        (
            i
            for i, (a, b, text) in enumerate(next_segments)
            if text.strip()
            and next_origin + a < boundary < next_origin + b
            and _owns_segment(next_start, next_end, next_origin, a, b)
        ),
        None,
    )
    if old_index is None or new_index is None:
        return
    old_text, new_text = segments[old_index][2], next_segments[new_index][2]
    pattern = r"\w+(?:['’]\w+)*"
    old_matches, new_matches = (
        list(re.finditer(pattern, old_text)),
        list(re.finditer(pattern, new_text)),
    )
    old_words = [m.group().casefold() for m in old_matches]
    new_words = [m.group().casefold() for m in new_matches]
    choices = []
    for n in range(2, min(32, len(old_words)) + 1):
        left = old_words[-n:]
        anchor = 0
        for a, b in zip(left, new_words, strict=False):
            if a != b:
                break
            anchor += 1
        if anchor >= 5 and n - anchor <= 2 and anchor / n >= 0.8:
            choices.append((anchor, 0, n + anchor, n, anchor))
        for m in range(max(2, n - 1), min(n + 1, len(new_words)) + 1):
            left, right = old_words[-n:], new_words[:m]
            edits = _one_word_edit(left, right)
            if edits == 0 or (edits == 1 and min(n, m) >= 5 and left[:3] == right[:3]):
                choices.append((min(n, m) - edits, -edits, n + m, n, m))
    if not choices:
        return
    *_, n, _m = max(choices)
    segments[old_index] = (
        *segments[old_index][:2],
        old_text[: old_matches[-n].start()].rstrip(),
    )
    if isinstance(next_segments, ChunkTranscript):
        next_segments.left_reconciled = True


class FinalizedTranscript(list[tuple[float, float, str]]):
    """Independent backend-finalized segments; no overlap ownership or text edits.

    Segment starts must belong to the item's publication interval. Their native
    ends may extend beyond it: publication readiness is not an endpoint clamp.
    """


class TranscriptWindows:
    """Advance transcription only far enough to finalize the requested row window."""

    def __init__(
        self,
        chunks: Any,
        transcribe: Any,
        window_s: float,
        *,
        on_finalized: Callable[[Any], None] | None = None,
    ) -> None:
        self.chunks, self.transcribe, self.window_s = chunks, transcribe, window_s
        self.ready = 0.0
        self.buckets: dict[int, list[dict[str, Any]]] = {}
        self.done = False
        self.previous_words: list[str] = []
        self.previous_end = -math.inf
        self.pending: Any = None
        self.on_finalized = on_finalized

    def next_chunk(self) -> Any:
        if self.pending is not None:
            result, self.pending = self.pending, None
            return result
        start, stop, origin, value = next(self.chunks)
        segments = self.transcribe(value.tobytes() if isinstance(value, np.ndarray) else value)
        return start, stop, origin, segments

    def get(self, index: int, end: float) -> list[dict[str, Any]]:
        while not self.done and self.ready < end:
            raise_if_cancelled()
            try:
                current = self.next_chunk()
            except StopIteration:
                self.done = True
                break
            start, stop, input_start, segments = current
            if isinstance(segments, FinalizedTranscript) and (
                start != self.ready
                or not math.isfinite(stop)
                or not start < stop
                or not 0 <= input_start <= stop
            ):
                raise ValueError("finalized media publication intervals must advance contiguously")
            if (
                isinstance(segments, ChunkTranscript)
                and segments.right_context
                and any(
                    text.strip()
                    and input_start + b > stop
                    and _owns_segment(start, stop, input_start, a, b)
                    for a, b, text in segments
                )
            ):
                with contextlib.suppress(StopIteration):
                    self.pending = self.next_chunk()
                    reconcile_boundary(current, self.pending)
            first_owned = True
            previous_start = start
            finalized: list[tuple[float, float, str]] = []
            for a, b, text in segments:
                if isinstance(segments, FinalizedTranscript):
                    a, b = float(a) + input_start, float(b) + input_start
                    if (
                        not math.isfinite(a)
                        or not math.isfinite(b)
                        or not previous_start <= a < stop
                        or b <= a
                        or not isinstance(text, str)
                    ):
                        raise ValueError("finalized media segment violates publication ownership")
                    previous_start = a
                    if text.strip():
                        finalized.append((a, b, text))
                    bucket = int(a // self.window_s)
                    if bucket >= index and text.strip():
                        self.buckets.setdefault(bucket, []).append(
                            {"start_s": a, "end_s": b, "text": text}
                        )
                    continue
                owned = _owns_segment(start, stop, input_start, a, b)
                a, b = float(a) + input_start, float(b) + input_start
                if owned:
                    a, b = max(start, a), min(stop, b)
                    matches = list(re.finditer(r"\w+(?:['’]\w+)*", text))
                    words = [match.group().casefold() for match in matches]
                    if (
                        first_owned
                        and not getattr(segments, "left_reconciled", False)
                        and start > 0
                        and input_start < start
                        and a <= start + CONTEXT_S
                        and self.previous_end >= start - CONTEXT_S
                    ):
                        # Plain-text ASR backends can return the entire overlapped
                        # input as one segment. Midpoint ownership alone then repeats
                        # context words. Remove only exact multi-word overlap, bounded
                        # to the adjacent contexts; never edit an already-emitted row.
                        shared = max(
                            [0]
                            + [
                                n
                                for n in range(2, min(32, len(words), len(self.previous_words)) + 1)
                                if self.previous_words[-n:] == words[:n]
                            ]
                        )
                        if shared:
                            text = text[matches[shared].start() :] if shared < len(matches) else ""
                            words = words[shared:]
                    first_owned = False
                    if not text.strip():
                        continue
                    self.previous_words = (self.previous_words + words)[-32:]
                    self.previous_end = b
                    finalized.append((a, b, text))
                    bucket = int(a // self.window_s)
                    if bucket >= index:
                        self.buckets.setdefault(bucket, []).append(
                            {"start_s": a, "end_s": b, "text": text}
                        )
            if self.on_finalized is not None:
                self.on_finalized((start, stop, 0.0, finalized))
            self.ready = stop
        # Filter pushdowns may skip windows, so retire all earlier buckets too.
        for old in [key for key in self.buckets if key < index]:
            del self.buckets[old]
        return self.buckets.pop(index, [])


def source_batches(
    read_at: Callable[[int, int], bytes],
    size: int,
    name: str,
    kind: str,
    scan: Any,
    transcribe: Any,
    *,
    stop: Callable[[], bool] = lambda: False,
    concurrency: int | Callable[[], int] = 1,
    source_identity: str | None = None,
    validate_source: Callable[[], None] = lambda: None,
    cache_dir: Any = None,
    plan_audio: Callable[[np.ndarray, bool], tuple[int, int, int]] | None = None,
    plan_buffer_samples: int = 31 * RATE,
    transcript_events: Callable[[dict[str, Any]], None] | None = None,
    on_stage: Callable[[str, float, int], None] | None = None,
    on_complete: Callable[[dict[str, Any]], None] | None = None,
    source_digest: SourceDigest | None = None,
    native_media: NativeMediaSource | None = None,
) -> Generator[pa.RecordBatch, None, None]:
    """Decode one source with independent audio/video cursors and bounded row assembly."""

    if (
        source_digest is None
        and source_identity is not None
        and getattr(transcribe, "native_windows", None) is not None
        and env_opt_out("CHOWDER_MEDIA_CACHE")
    ):
        from .media_cache import SourceDigest

        source_digest = SourceDigest(read_at, size, validate_source)
    if source_digest is not None:
        read_at = source_digest.read_at

    def observed(items: Any, stage: str) -> Any:
        if on_stage is None:
            yield from items
            return
        with contextlib.closing(items):
            while True:
                started = time.monotonic()
                try:
                    item = next(items)
                except StopIteration:
                    on_stage(stage, time.monotonic() - started, 0)
                    return
                on_stage(
                    stage, time.monotonic() - started, len(item) if stage == "audio_decode" else 1
                )
                yield item

    with contextlib.ExitStack() as stack:
        if native_media is None:
            from chowder._native import _ByteSource

            source = _ByteSource._from_range_transport(size, read_at)
            stack.callback(source.close)
            native_media = NativeMediaSource(source, READ_SIZE)
        video = None
        from chowder._native import _AudioCodecError, _VideoCodecError

        codec_errors = (_AudioCodecError, _VideoCodecError)
        try:
            digest = source_digest.native_state if source_digest else None
            if kind == "video":
                import sys

                from chowder.runtime.hardware import _effective_cpu_count

                video = stack.enter_context(
                    contextlib.closing(
                        native_media.source.open_video(
                            scan.window_s,
                            native_media.readahead,
                            threads=min(
                                _decode._VIDEO_DECODE_THREADS,
                                _effective_cpu_count(sys.platform) or 1,
                            ),
                            content=scan.need_frames,
                            grid_range=scan.grid_range,
                            limit=scan.remaining(),
                            digest=digest,
                            # Transcription reads the same file in step with
                            # the frames; it keeps one decoder.
                            lanes=not scan.need_transcript,
                            # A transcript adds a sequential audio cursor on the
                            # same source; seek advice is for the video cursor alone.
                            range_hints=not scan.need_transcript,
                        )
                    )
                )
                present = video.has_video
                audio_present = video.audio_present
                duration, origin = video.duration_s, video.origin_s
            else:
                info = native_media.source.probe_audio(native_media.readahead, digest=digest)
                present = audio_present = info is not None
                duration, origin = info if info is not None else (None, None)
        except codec_errors as error:
            _warn_result_change("skipping %s %s (open failed): %r", kind, name, error)
            scan.settle_source("skipped")
            return
        if not present:
            scan.settle_source("skipped")
            return
        if not scan.source_may_match(duration):
            scan.settle_source("filtered")
            return
        if kind == "audio" and duration is None:
            # Preserve read_audio's existing unknown-duration contract.
            _warn_result_change("skipping audio %s (no duration → can't window)", name)
            scan.settle_source("skipped")
            return
        transcripts = None
        transcript_cache = None
        transcription_complete = threading.Event()
        transcription_end: list[float] = []
        if transcript_events is not None:
            transcript_events({"type": "media_info", "duration_s": duration})
        if scan.need_transcript and audio_present:
            assert origin is not None
            from chowder._cancel import bind_cancel_token, reset_cancel_token

            from .shared import _concurrent_map

            native_factory = getattr(transcribe, "native_windows", None)
            if native_factory and plan_audio is not None:
                raise ValueError("native continuation and independent audio planning are exclusive")

            def audio_complete(end: float) -> None:
                transcription_end.append(end)
                transcription_complete.set()

            def pcm_blocks() -> Any:
                blocks = native_media.blocks(origin, source_digest)
                return observed(blocks, "audio_decode")

            if native_factory:
                chunks = None
            elif plan_audio is not None:
                from .media_planned import planned_audio_chunks

                chunks = planned_audio_chunks(
                    pcm_blocks(),
                    plan_audio,
                    buffer_samples=plan_buffer_samples,
                    stop=stop,
                    on_complete=audio_complete,
                )
            else:
                chunks = audio_chunks(pcm_blocks(), on_complete=audio_complete)
            if chunks is not None:
                stack.callback(chunks.close)
            # Bound decode/ASR lookahead by the pushed quota/grid too. Keep the
            # context required for the final owned core, but don't submit later cores.
            # grid_range is inclusive; quotas count rows and already produce an
            # exclusive stop. Normalize before combining them, or a filter can
            # stop ASR at the *start* of the last requested display window.
            high = scan.grid_range[1]
            high = high + 1 if high is not None else None
            remaining = scan.remaining()
            if remaining is not None:
                quota_high = scan.grid_range[0] + remaining
                high = min(high, quota_high) if high is not None else quota_high
            required_end = high * scan.window_s if high is not None else math.inf

            def inputs() -> Any:
                assert chunks is not None
                for chunk in chunks:
                    yield chunk
                    if chunk[1] >= required_end:
                        return

            stopped = threading.Event()
            cancelled = capture_cancel_check()

            class Token:
                def is_set(self) -> bool:
                    return bool(stopped.is_set() or stop() or cancelled())

            def run(chunk: Any) -> Any:
                token = bind_cancel_token(Token())
                try:
                    raise_if_cancelled()
                    start, end, input_start, pcm = chunk
                    # Completed futures retain text, not their PCM inputs.
                    segments = transcribe(pcm.tobytes()) if len(pcm) else []
                    if plan_audio is not None:
                        segments = FinalizedTranscript(segments)
                    else:
                        segments = ChunkTranscript(
                            segments, right_context=input_start + len(pcm) / RATE > end + 0.5 / RATE
                        )
                    return start, end, input_start, segments
                finally:
                    reset_cancel_token(token)

            def capacity() -> int:
                configured = concurrency() if callable(concurrency) else concurrency
                cap = env_int("CHOWDER_MEDIA_CHUNK_CONCURRENCY", MEDIA_CHUNK_CONCURRENCY_MAX)
                return max(1, min(MEDIA_CHUNK_CONCURRENCY_MAX, cap, configured))

            if native_factory:
                from .media_native import window_results

                if source_digest is not None:
                    from .media_cache import TranscriptStreamCache

                    assert source_identity is not None
                    transcript_cache = TranscriptStreamCache(
                        source_identity,
                        validate_source,
                        scan,
                        cache_dir,
                        origin=origin,
                        kind=kind,
                        source=source_digest,
                        pcm_identity=pcm_output_identity(),
                    )
                    stack.callback(transcript_cache.close)

                class NativeSession:
                    def __init__(self) -> None:
                        assert native_factory is not None
                        self.inner = native_factory()

                    def run(self, pcm: bytes, left: int, eof: bool, _check: Any) -> Any:
                        token = bind_cancel_token(Token())
                        try:
                            return self.inner.run(pcm, left, eof, capture_cancel_check())
                        finally:
                            reset_cancel_token(token)

                    def close(self) -> None:
                        self.inner.close()

                cached = transcript_cache.read() if transcript_cache is not None else None
                if cached is not None:
                    results = cached
                    # A validated transcript entry already proves actual decode/
                    # transcription EOF. Re-bucketing its complete output must be
                    # eligible to populate the new sampling's complete-result entry.
                    transcription_complete.set()
                    scan.record_cache_hit()
                else:
                    results = window_results(
                        pcm_blocks(),
                        NativeSession,
                        required_end=required_end,
                        stop=Token().is_set,
                        on_complete=transcription_complete.set,
                    )
                    if transcript_cache is not None:
                        results = transcript_cache.record(results)
            else:
                results = _concurrent_map(
                    inputs(),
                    run,
                    window=capacity,
                    stop=stopped,
                    thread_name_prefix="chowder-media-asr",
                    refill_before_yield=False,
                )
            stack.callback(results.close)
            stack.callback(stopped.set)

            # Context ownership/stitching stay in input order even when ASR
            # completes out of order.
            def finalized_event(result: Any) -> None:
                if transcript_events is not None:
                    start, end, origin, segments = result
                    transcript_events(
                        {
                            "type": "transcript_window",
                            "start": start,
                            "stop": end,
                            "origin": origin,
                            "segments": segments,
                        }
                    )

            transcripts = TranscriptWindows(
                results,
                lambda result: result,
                scan.window_s,
                on_finalized=finalized_event if transcript_events is not None else None,
            )
        rows: Any
        if kind == "video":
            if video is not None:

                def native_frames() -> Any:
                    assert video is not None
                    try:
                        yield from video
                    finally:
                        warning = video.take_warning()
                        if warning:
                            _warn_result_change("video %s decode incomplete: %s", name, warning)

                rows = native_frames()
            if on_stage is not None:
                rows = observed(rows, "frame_decode")
            if scan.need_frames and video is not None and transcripts is not None:
                rows = _prefetched_video_rows(video, rows)
        else:
            assert duration is not None
            rows = _audio._audio_windows(duration, scan.window_s, name, None, scan.grid_range)
        stack.callback(rows.close)
        processed = 0.0
        transcript_error = None
        frame_error = False
        for row in rows:
            if stop():
                return
            raise_if_cancelled()
            index = row[1]
            end = (index + 1) * scan.window_s
            if duration is not None:
                end = min(end, duration)
            if transcripts is not None and transcripts.ready > 0 and end > transcripts.ready:
                # Quiet-point cuts need not align to the row grid. Publish already
                # complete rows BEFORE waiting for the next transcription chunk.
                pending = scan.flush()
                if pending is not None:
                    yield pending
            try:
                segments = transcripts.get(index, end) if transcripts else []
            except AudioDecodeError as error:
                # Preserve already-delivered rows. The current and remaining
                # windows are explicitly unknown, never disguised as silence.
                # Source I/O, cancellation and backend errors still fail loudly.
                transcript_error = str(error)
                _warn_result_change("audio decode failed for %s: %s", name, error)
                results.close()
                transcripts = None
                segments = None
            if transcript_error is not None:
                segments = None
            if kind == "video":
                jpeg, index, count, timestamp, frame_duration = row
                frame_error |= scan.need_frames and not jpeg
                batch, done = scan.add(
                    source=name,
                    jpeg=jpeg,
                    grid_index=index,
                    window_count=count,
                    frame_timestamp_s=timestamp,
                    duration=frame_duration,
                    transcript=segments if scan.need_transcript else None,
                    error=transcript_error,
                )
            else:
                batch, done = scan.add(
                    *row[:6], segments if scan.need_transcript else None, transcript_error
                )
            processed += _decode._media_span_s(index, scan.window_s, duration)
            if done:
                scan.mark_parallel_quota_stop()
                scan.settle_source(media_seconds=processed)
            if batch is not None:
                yield batch
            if done:
                return
            # Publish at a finalized transcription boundary, not only after 32/64 rows.
            if transcripts is not None and end >= transcripts.ready:
                batch = scan.flush()
                if batch is not None:
                    yield batch
        # A decoded EOF alone is not finalized transcription: all admitted
        # audio must also have passed through ordered result assembly. Reuse
        # this authority for transcript recording and source completion.
        transcript_finalized = (
            transcripts is not None
            and transcription_complete.is_set()
            and (not transcription_end or transcripts.ready >= transcription_end[-1])
        )
        if transcript_cache is not None and transcript_finalized and not stop():
            transcript_cache.complete()
        if (
            transcript_events is not None
            and transcripts is not None
            and transcript_finalized
            and not stop()
        ):
            transcript_events({"type": "transcript_complete", "stop": transcripts.ready})
        batch = scan.flush()
        if batch is not None:
            yield batch
        if (
            on_complete is not None
            and not stop()
            and not scan.filters
            and scan.grid_range == (0, None)
            and transcript_error is None
            and not frame_error
            and (not scan.need_transcript or not audio_present or transcript_finalized)
        ):
            on_complete(
                {
                    "type": "media_complete",
                    "audio_present": audio_present,
                    "output_equivalence_id": result_output_identity(),
                    # Re-bucketing historical text does not execute the current
                    # resident. Preserve the replay's identity for result publication.
                    "replayed_transcript_identity": (
                        transcript_cache.output_used if transcript_cache is not None else None
                    ),
                }
            )
        scan.settle_source(media_seconds=processed)


# The most sources an unconfigured remote media read admits per server (per granted unit under a
# GPU reservation), whatever the server advertises.
REMOTE_SOURCE_WINDOW_MAX = 64


def iter_sources(
    sources: Any,
    kind: str,
    *,
    window_s: Any = None,
    cache_dir: Any = None,
    compute_endpoint: Any = None,
    compute_token: Any = None,
    _media_transport: Any = None,
    columns: Any = None,
    limit: Any = None,
    filters: Any = None,
    progress: Any = None,
    max_batch_rows: int = 32,
    _whisper_runtime: Any = None,
    _reader_config: ReaderConfig | None = None,
    _scan_progress: Any = None,
    progress_total: int | None = None,
    _scan: Any = None,
    _defer_credit: bool = False,
) -> Iterator[pa.RecordBatch]:
    """Client source ownership for both locations; warm cache hits verify content."""
    from .shared import _as_blob_source, _skip_oversize

    scan = (
        _scan
        if _scan is not None
        else scan_impl._media_scan(
            kind,
            columns=columns,
            limit=limit,
            filters=filters,
            window_s=window_s,
            max_batch_rows=max_batch_rows,
            progress=progress,
            progress_total=progress_total,
            whisper_runtime=_whisper_runtime,
            compute_endpoint=compute_endpoint,
            compute_token=compute_token,
            scan_progress=_scan_progress,
        )
    )
    if scan is None:
        return
    if _scan is None:
        from dataclasses import replace

        from chowder.reader_config import normalize_reader_config

        from .shared import _parallel_source_stream

        server_limit = None
        staged = False
        if compute_endpoint:
            from . import media_wire

            capabilities = media_wire.media_capabilities(_media_transport)
            server_limit = media_wire.source_window_limit(capabilities)
            scan = replace(scan, remote_capabilities=capabilities)
            # Under a GPU reservation the server's window is one unit's: the media stage admits
            # the sum of its granted units' windows (each unit's own share still bounds it). Only
            # a server that grants reservations has a stage; any other keeps its admission,
            # serial mode included, exactly as before.
            staged = "gpu_reservations" in capabilities.get("features", []) and bool(
                getattr(_media_transport, "media_staged", lambda: False)()
            )
        configured = (
            None
            if _reader_config is None
            else (normalize_reader_config(_reader_config).source_concurrency)
        )

        def server_window() -> int | None:
            if staged:
                window = _media_transport.media_window()
                if window:
                    return int(window)
            return server_limit

        def granted_units() -> int:
            units = _media_transport.media_units() if staged else None
            return int(units) if units else 1

        def requested() -> int:
            window = server_window()
            if configured is None and window is not None:
                # Offloaded media, as for documents: the server's advertised window is its
                # capacity. The local default is sized for local reads. Remotely, a source's
                # lifetime adds network round trips and a model batch, so four short sources
                # leave most of the server's slots, and its batches across files, empty. The
                # client still bounds what it admits: each source holds threads, push buffers
                # and unacknowledged results, so the bound is per server: under a reservation, per
                # granted unit, so that each unit's share of the stage can be its whole window.
                return min(window, REMOTE_SOURCE_WINDOW_MAX * granted_units())
            return (
                configured
                if configured is not None
                else (normalize_reader_config(None).source_concurrency)
            )

        # A reservation's window is known only once granted (at the first source's hold), so a
        # staged scan widens as its units are granted rather than running serially.
        serial = configured == 1 or (not staged and (requested() == 1 or server_limit == 1))

        def capacity() -> int:
            # Reader admission is independent of model/chunk concurrency.
            bounds = [requested()]
            window = server_window()
            if window is not None:
                bounds.append(window)
            if limit is not None:
                bounds.append(limit)
            return max(1, min(bounds))

        def per_source(raw: Any) -> Iterator[pa.RecordBatch]:
            if serial:
                # One source at a time can use the existing global quota, so
                # a later file prepares only the rows still owed by the query.
                child = scan
            else:
                spec = scan_impl._MEDIA_KINDS_SPEC[kind]
                add, flush, remaining = spec.accumulator(
                    scan.proj, max_batch_rows, limit, lambda _n: None, scan.window_s
                )
                child = replace(
                    scan, add=add, flush=flush, remaining=remaining, advance=lambda _n: None
                )
            yield from iter_sources(
                (raw,),
                kind,
                cache_dir=cache_dir,
                progress=progress,
                limit=child.remaining(),
                compute_endpoint=compute_endpoint,
                compute_token=compute_token,
                _media_transport=_media_transport,
                _scan=child,
                _defer_credit=bool(compute_endpoint),
            )

        def admitted_sources() -> Iterator[Any]:
            # In serial mode source workers share the exact query quota. Check
            # it before pulling the next listing item, not only after admission:
            # the output queue may let the worker finish ahead of the consumer.
            iterator = iter(sources)
            try:
                while not serial or scan.remaining() != 0:
                    try:
                        raw = next(iterator)
                    except StopIteration:
                        return
                    yield raw
                scan.mark_parallel_quota_stop()
            finally:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()

        batches = _parallel_source_stream(
            admitted_sources(),
            per_source,
            window=1 if serial else capacity,
            advance=None if serial else lambda batch: scan.advance(batch.num_rows),
            on_exhausted=scan.finish_after_parallel_exhaustion,
        )
        remaining = limit
        with contextlib.closing(batches):
            for batch in batches:
                from .media_wire import PendingMediaBatch

                delivery = batch if isinstance(batch, PendingMediaBatch) else None
                if delivery is not None:
                    batch = delivery.batch
                if remaining is not None:
                    batch = batch.slice(0, remaining)
                    remaining -= batch.num_rows
                    if remaining == 0:
                        scan.mark_parallel_quota_stop()
                yield batch
                if delivery is not None:
                    delivery.acknowledge()
                if remaining == 0:
                    return
        return
    remote_remaining = limit
    # A remote media server refuses a source above its own cap, so the client sends none: it
    # skips the source, as it would one above its local cap, and the rest of the query runs.
    from . import media_wire

    max_bytes, remedy = media_wire.file_limit(getattr(scan, "remote_capabilities", None))
    for raw in sources:
        raise_if_cancelled()
        if scan.remaining() == 0 or remote_remaining == 0:
            return
        blob = _as_blob_source(raw)
        if blob.size is not None and _skip_oversize(blob.name, blob.size, max_bytes, remedy=remedy):
            scan.settle_source("skipped")
            continue
        if blob.open_handle is None:
            raise ValueError(
                "incremental media requires a seekable source opener; "
                "whole-object fetching is not supported"
            )
        try:
            target = blob.open_handle()
        except OSError as error:
            _warn_result_change("skipping %s %s (open failed): %r", kind, blob.name, error)
            scan.settle_source("skipped")
            continue
        with target, contextlib.ExitStack() as owned_source:
            target.seek(0, 2)
            size = target.tell()
            if _skip_oversize(blob.name, size, max_bytes, remedy=remedy):
                scan.settle_source("skipped")
                continue
            try:
                native_source, local_source_fd = native_source_for_handle(
                    target, strict_identity=scan.need_transcript
                )
            except QueryCancelledError:
                raise
            except OSError as error:
                _warn_result_change(
                    "skipping %s %s (source admission failed): %r", kind, blob.name, error
                )
                scan.settle_source("skipped")
                continue
            if native_source is not getattr(target, "native_source", None):
                owned_source.callback(native_source.close)
            if native_source.size != size:
                raise OSError("media source changed during incremental processing")

            def validate_source(source: Any = native_source) -> None:
                raise_if_cancelled()
                source.validate()

            media_source = NativeMediaSource(
                native_source, getattr(target, "_readahead", READ_SIZE)
            )
            cache_reader: Any = None
            cache_read_lock = threading.Lock()

            def read_at(
                offset: int,
                length: int,
                native: Any = native_source,
                readahead: int = media_source.readahead,
                lock: Any = cache_read_lock,
            ) -> bytes:
                nonlocal cache_reader
                raise_if_cancelled()
                # Hashing consumes small blocks too. Preserve upstream coalescing
                # independently of the decoder/upload cursors and their seeks.
                # Allocate only when verification/completion actually reads bytes.
                # This callback is positional: cursor creation, seek and read
                # must be one operation, including when called concurrently.
                with lock:
                    if cache_reader is None:
                        cache_reader = owned_source.enter_context(
                            contextlib.closing(native.open_reader(readahead))
                        )
                    native.validate()
                    cache_reader.seek(offset)
                    return cast(bytes, cache_reader.read(length))

            iterator: Generator[Any, None, None]
            complete_cache = (
                env_opt_out("CHOWDER_MEDIA_CACHE")
                and not scan.filters
                and (scan.need_frames or scan.need_transcript)
                and (
                    local_source_fd is not None
                    or getattr(target, "cache_identity", None) is not None
                )
            )

            completion_receipt: dict[str, Any] = {}

            def produce(
                source_digest: SourceDigest | None = None,
                complete: Any = None,
                source_read: Any = read_at,
                source_size: int = size,
                source_name: str = blob.name,
                transcript_identity: str | None = (
                    blob.name
                    if local_source_fd is not None
                    else getattr(target, "cache_identity", None)
                ),
                receipt: dict[str, Any] = completion_receipt,
                media_source: NativeMediaSource | None = media_source,
            ) -> Any:
                def completed(value: dict[str, Any]) -> None:
                    receipt.update(value)
                    if complete is not None:
                        complete(value)

                return source_batches(
                    source_read,
                    source_size,
                    source_name,
                    kind,
                    scan,
                    local_transcriber(scan, progress) if scan.need_transcript else None,
                    concurrency=scan.transcribe_window,
                    source_identity=transcript_identity,
                    cache_dir=cache_dir,
                    validate_source=validate_source,
                    on_complete=completed if complete is not None else None,
                    source_digest=source_digest,
                    native_media=media_source,
                )

            if compute_endpoint and complete_cache:
                from .media_replay import cached_complete_remote_batches

                iterator = cached_complete_remote_batches(
                    read_at,
                    size,
                    blob.name,
                    kind,
                    scan,
                    compute_endpoint,
                    compute_token,
                    limit=remote_remaining,
                    defer_credit=_defer_credit,
                    cache_dir=cache_dir,
                    source_version=getattr(target, "cache_identity", None),
                    validate_source=validate_source,
                    native_source=native_source,
                    source_readahead=media_source.readahead,
                    transport=_media_transport,
                )
            elif compute_endpoint:
                from .media_replay import cached_remote_batches

                iterator = cached_remote_batches(
                    read_at,
                    size,
                    blob.name,
                    kind,
                    scan,
                    compute_endpoint,
                    compute_token,
                    limit=remote_remaining,
                    defer_credit=_defer_credit,
                    cache_dir=cache_dir,
                    source_id=(
                        blob.name
                        if local_source_fd is not None
                        else getattr(target, "cache_identity", None)
                    ),
                    validate_source=validate_source,
                    native_source=native_source,
                    source_readahead=media_source.readahead,
                    transport=_media_transport,
                )
            elif complete_cache:
                from .media_results import cached_batches

                def candidates() -> tuple[str, ...]:
                    pin = scan.whisper_plan_pin
                    assert pin is not None
                    return cast(
                        tuple[str, ...], pin.runtime.cache_candidate_identities(pin.resolve())
                    )

                def effective(receipt: dict[str, Any] = completion_receipt) -> str | None:
                    replayed = receipt.get("replayed_transcript_identity")
                    if isinstance(replayed, str):
                        return replayed
                    pin = scan.whisper_plan_pin
                    assert pin is not None
                    return cast(str | None, pin.runtime.output_identity(pin.resolve()))

                iterator = cached_batches(
                    read_at,
                    size,
                    blob.name,
                    kind,
                    scan,
                    produce,
                    source_version=getattr(target, "cache_identity", None),
                    validate_source=validate_source,
                    cache_dir=cache_dir,
                    processing_identity=result_output_identity(),
                    candidates=candidates,
                    effective=effective,
                    limit=remote_remaining,
                )
            else:
                iterator = produce()
            with contextlib.closing(iterator):
                for batch in iterator:
                    if compute_endpoint and remote_remaining is not None:
                        remote_remaining -= batch.num_rows
                    yield batch
                    if compute_endpoint and remote_remaining == 0:
                        return


def iter_local_sources(pattern: str, kind: str, **options: Any) -> Iterator[pa.RecordBatch]:
    """Enumerate only local names for a known progress total, never file contents."""

    scan_impl._MEDIA_KINDS_SPEC[kind].validate_columns(options.get("columns"))
    limit = options.get("limit")
    if limit is not None and limit <= 0:
        return
    _decode._window_s(options.get("window_s"))
    sources = list(local_sources(pattern, kind))
    if not sources:
        _warn_result_change("%s glob matched no files: %s", kind, pattern)
    yield from iter_sources(sources, kind, progress_total=len(sources), **options)


def local_sources(pattern: str, kind: str) -> Any:
    from chowder.arrow._source_kinds import AUDIO_EXTS, VIDEO_EXTS

    from .shared import BlobSource, _expand_source_glob

    for path in _expand_source_glob(pattern, VIDEO_EXTS if kind == "video" else AUDIO_EXTS):

        def open_handle(p: Any = path) -> BinaryIO:
            return open(p, "rb")

        yield BlobSource(
            str(path),
            path.read_bytes,
            open_handle=open_handle,
        )


def iter_blob_sources(sources: Any, kind: str, **options: Any) -> Iterator[pa.RecordBatch]:
    """Source workers already keep object-store I/O off the native poll thread."""
    yield from iter_sources(sources, kind, **options)
