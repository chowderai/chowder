"""Bounded real decoding with deterministic ASR; no downloads or model startup."""

import io
import threading
import time
import wave
from itertools import pairwise

import chowder
import numpy as np
import pyarrow as pa
import pytest
from chowder.arrow._producer import media, media_stream
from chowder.arrow._producer.media._scan import _media_scan
from chowder.arrow._producer.shared import BlobSource

from tests._media_fixtures import ffmpeg
from tests._media_guards import forbid_pyav


@pytest.fixture(autouse=True)
def native_media_only(monkeypatch):
    forbid_pyav(monkeypatch)


def wav_bytes(seconds):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(np.zeros(seconds * 16000, dtype="<i2").tobytes())
    return buffer.getvalue()


class CountingSource:
    def __init__(self, data):
        self.data = data
        self.bytes = 0
        self.reads = []

    def read_at(self, offset, length):
        result = self.data[offset : offset + length]
        self.bytes += len(result)
        self.reads.append((offset, len(result)))
        return result


def scan(kind="audio", **kwargs):
    return _media_scan(
        kind,
        columns=kwargs.pop("columns", ["window_number", "transcript"]),
        limit=kwargs.pop("limit", None),
        filters=kwargs.pop("filters", None),
        window_s=5,
        max_batch_rows=32,
        **kwargs,
    )


@pytest.mark.parametrize("option", ["overlap_silence", "repair_boundaries"])
def test_source_batches_rejects_retired_policy_switches(option):
    with pytest.raises(TypeError, match=option):
        media_stream.source_batches(
            lambda _offset, _length: b"", 0, "clip", "audio", scan(), None, **{option: True}
        )


def test_audio_first_batch_before_eof_and_bounded_requests():
    source = CountingSource(wav_bytes(180))
    calls = []

    def transcribe(pcm):
        calls.append(len(pcm))
        return [(1, 2, "hello")]

    iterator = media_stream.source_batches(
        source.read_at, len(source.data), "clip", "audio", scan(), transcribe
    )
    first = next(iterator)
    assert first.num_rows == 5
    assert first.to_pylist()[0]["transcript"][0]["text"] == "hello"
    assert source.bytes < len(source.data) // 2
    assert len(calls) == 1
    iterator.close()
    assert max(length for _, length in source.reads) <= media_stream.READ_SIZE
    assert calls[0] <= 27 * 16000 * 4


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("window_number", [1, 6, 7, 11])
@pytest.mark.parametrize("limit", [None, 1])
def test_filtered_transcripts_match_unfiltered_windows(native, window_number, limit):
    """Inclusive pushed grid bounds must retain the final window's speech."""
    from types import SimpleNamespace

    source = CountingSource(wav_bytes(80))

    def transcribe(pcm):
        return [(i + 0.1, i + 0.5, "speech") for i in range(len(pcm) // 64000)]

    class Native:
        def run(self, pcm, left, eof, cancel):
            return transcribe(pcm), min(25 * 16000, len(pcm) // 4 - left)

        def close(self):
            pass

    adapter = SimpleNamespace(native_windows=Native) if native else transcribe

    def run(filters=None, quota=None):
        return pa.Table.from_batches(
            list(
                media_stream.source_batches(
                    source.read_at,
                    len(source.data),
                    "clip.wav",
                    "audio",
                    scan(filters=filters, limit=quota),
                    adapter,
                )
            )
        ).to_pylist()

    expected = run()[window_number - 1]
    assert expected["transcript"]
    assert run([("window_number", "=", window_number)], limit) == [expected]


def test_codec_failure_preserves_rows_as_unknown_not_silence(monkeypatch):
    source = CountingSource(wav_bytes(60))

    def broken_decode(*args):
        raise media_stream.AudioDecodeError("transcribe: InvalidDataError: broken codec")
        yield  # pragma: no cover

    monkeypatch.setattr(media_stream.NativeMediaSource, "blocks", broken_decode)
    with pytest.warns(RuntimeWarning, match="broken codec"):
        batches = list(
            media_stream.source_batches(
                source.read_at,
                len(source.data),
                "clip",
                "audio",
                scan(columns=["window_number", "transcript", "metadata"]),
                lambda _: pytest.fail("failed decode must not run inference"),
            )
        )
    rows = pa.Table.from_batches(batches).to_pylist()
    assert len(rows) == 12
    assert all(row["transcript"] is None for row in rows)
    assert all("broken codec" in row["metadata"]["error"] for row in rows)


@pytest.mark.parametrize("error", [OSError("source changed"), RuntimeError("backend failed")])
def test_noncodec_failure_is_never_disguised_as_silence(error):
    source = CountingSource(wav_bytes(60))

    def transcribe(_pcm):
        raise error

    with pytest.raises(type(error), match=str(error)):
        list(
            media_stream.source_batches(
                source.read_at,
                len(source.data),
                "clip",
                "audio",
                scan(),
                transcribe,
            )
        )


@pytest.mark.parametrize("seconds", [1, 25, 26, 50, 51, 180])
def test_audio_chunk_ownership_covers_exactly_once(seconds):
    data = np.arange(seconds * 16000, dtype=np.float32)
    chunks = list(media_stream.audio_chunks(iter([data])))
    assert chunks[0][0] == 0 and chunks[-1][1] == seconds
    for left, right in pairwise(chunks):
        assert left[1] == right[0]
    for start, end, input_start, pcm in chunks:
        assert len(pcm) <= 27 * 16000
        assert end > start >= input_start
        np.testing.assert_array_equal(
            pcm, data[int(input_start * 16000) : int(input_start * 16000) + len(pcm)]
        )


@pytest.mark.parametrize("block_size", [257, 1024, 65537])
def test_audio_chunk_accumulation_is_linear_and_independent_of_decoder_blocks(
    monkeypatch, block_size
):
    samples = np.ones(83 * 16000 + 17, dtype="<f4")
    samples[24 * 16000 : 25 * 16000] = 0
    samples[46 * 16000 : 47 * 16000] = 0
    expected = list(media_stream.audio_chunks(iter([samples])))
    concatenate = np.concatenate
    copied = []

    def tracked(arrays):
        copied.append(sum(len(array) for array in arrays))
        return concatenate(arrays)

    monkeypatch.setattr(media_stream.np, "concatenate", tracked)
    blocks = (samples[i : i + block_size] for i in range(0, len(samples), block_size))
    actual = list(media_stream.audio_chunks(blocks))
    assert len(actual) == len(expected) == len(copied)
    assert sum(copied) < len(samples) * 1.1
    for result, reference in zip(actual, expected, strict=True):
        assert result[:3] == reference[:3]
        np.testing.assert_array_equal(result[3], reference[3])
    for left, right in pairwise(actual):
        assert not np.shares_memory(left[3], right[3])


def test_local_quiet_cuts_do_not_duplicate_audio_but_forced_cuts_keep_context():
    samples = np.ones(80 * 16000, dtype=np.float32)
    samples[24 * 16000 : 25 * 16000] = 0
    chunks = list(media_stream.audio_chunks(iter([samples])))
    first, second, third = chunks[:3]
    assert len(first[3]) == 25 * 16000
    assert second[2] == second[0] == 25
    assert len(second[3]) == 26 * 16000, "continuous-speech end retains right context"
    assert third[2] == third[0] - 1
    for start, end, origin, pcm in chunks:
        np.testing.assert_array_equal(
            pcm, samples[round(origin * 16000) : round(origin * 16000) + len(pcm)]
        )
        assert end > start and len(pcm) <= 27 * 16000


def test_nonoverlapping_boundary_does_not_deduplicate_real_repetition():
    replies = iter([[(23, 25, "please listen")], [(0, 1, "please listen")]])
    chunks = iter([(0, 25, 0, np.zeros(25 * 16000)), (25, 50, 25, np.zeros(25 * 16000))])
    windows = media_stream.TranscriptWindows(chunks, lambda _: next(replies), 5)
    assert windows.get(4, 25)[0]["text"] == "please listen"
    assert windows.get(5, 30)[0]["text"] == "please listen"


def test_limit_stops_audio_decode_and_inference():
    source = CountingSource(wav_bytes(180))
    calls = []
    batches = list(
        media_stream.source_batches(
            source.read_at,
            len(source.data),
            "clip",
            "audio",
            scan(limit=1),
            lambda pcm: calls.append(len(pcm)) or [],
            concurrency=4,
        )
    )
    assert sum(batch.num_rows for batch in batches) == 1
    assert len(calls) == 1
    assert source.bytes < len(source.data) // 2


@pytest.mark.parametrize("language", [None, "auto", "fr"])
@pytest.mark.parametrize("old_switch", [None, "0", "1"])
def test_local_adapter_only_uses_native_sessions(monkeypatch, language, old_switch):
    from types import SimpleNamespace

    import chowder._native as native

    if old_switch is None:
        monkeypatch.delenv("CHOWDER_MEDIA_NATIVE_WINDOWS", raising=False)
    else:
        monkeypatch.setenv("CHOWDER_MEDIA_NATIVE_WINDOWS", old_switch)
    constructed = []

    class Session:
        def __init__(self, *args):
            constructed.append(args)

    plan = SimpleNamespace(model_path="test-model", execution=SimpleNamespace(threads=1))
    value = SimpleNamespace(
        whisper_language=language,
        whisper_plan_pin=SimpleNamespace(resolve=lambda: plan),
    )
    monkeypatch.setattr(native, "NativeMediaSession", Session)
    monkeypatch.setattr(media._transcript, "_require_whisper", lambda: object())
    monkeypatch.setattr(media._transcript, "_preload_whisper", lambda *args: "frozen-plan")

    def forbidden(*args, **kwargs):
        pytest.fail("Local streaming must not use independent chunk calls or text-only caches")

    assert not hasattr(native, "transcribe_media")
    monkeypatch.setattr(native, "transcribe", forbidden)
    from chowder._cache import _results

    monkeypatch.setattr(_results, "open_reader", forbidden)
    adapter = media_stream.local_transcriber(value, None)
    first, second = adapter.native_windows(), adapter.native_windows()
    assert first is not second
    expected = None if language in (None, "auto") else language
    assert constructed == [("test-model", "frozen-plan", expected, 1)] * 2
    with pytest.raises(RuntimeError, match="sample-advance"):
        adapter(b"pcm")


def test_chunk_conveyor_overlaps_orders_and_bounds_lookahead(monkeypatch):
    source = CountingSource(wav_bytes(240))
    original = media_stream.audio_chunks
    decoded = []
    active = peak = 0
    lock = threading.Lock()
    first_wave = threading.Barrier(3)
    owner = threading.get_ident()

    def chunks(blocks, **kwargs):
        assert threading.get_ident() == owner, "decoder input must stay with its container owner"
        for index, (start, end, origin, pcm) in enumerate(original(blocks, **kwargs)):
            decoded.append(index)
            pcm[0] = index
            yield start, end, origin, pcm

    def transcribe(pcm):
        nonlocal active, peak
        index = int(np.frombuffer(pcm, dtype=np.float32)[0])
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            if index < 3:
                first_wave.wait(timeout=2)
            time.sleep(0.04 if index == 0 else 0.001)
            return [(2, 3, f"chunk-{index}")]
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(media_stream, "audio_chunks", chunks)
    iterator = media_stream.source_batches(
        source.read_at, len(source.data), "clip", "audio", scan(), transcribe, concurrency=3
    )
    first = next(iterator)
    assert peak == 3 and len(decoded) == 3
    assert source.bytes < len(source.data) // 2
    time.sleep(0.03)
    assert len(decoded) == 3, "a paused consumer cannot drain decode input"
    rows = [row for batch in [first, *iterator] for row in batch.to_pylist()]
    texts = [segment["text"] for row in rows for segment in row["transcript"]]
    assert texts == [f"chunk-{i}" for i in range(len(decoded))]
    assert peak <= 3 and active == 0


def test_closing_conveyor_cancels_running_asr(monkeypatch):
    from chowder._cancel import capture_cancel_check

    source = CountingSource(wav_bytes(180))
    started = threading.Event()
    cancelled = threading.Event()
    lock = threading.Lock()
    calls = 0
    owner = threading.get_ident()
    original_pcm = media_stream.NativeMediaSource.blocks
    decoded = []

    def checked_pcm(*args, **kwargs):
        # Assert before entering native code: a regression must be a deterministic test failure,
        # not a probabilistic use-after-close crash during the caller's ExitStack cleanup.
        assert threading.get_ident() == owner, "decoder input outlived its caller-owned container"
        decoded.append(True)
        yield from original_pcm(*args, **kwargs)

    monkeypatch.setattr(media_stream.NativeMediaSource, "blocks", checked_pcm)

    def transcribe(_pcm):
        nonlocal calls
        with lock:
            calls += 1
            index = calls
        if index == 1:
            assert started.wait(2)
            return []
        started.set()
        check = capture_cancel_check()
        deadline = time.monotonic() + 2
        while not check() and time.monotonic() < deadline:
            time.sleep(0.005)
        if check():
            cancelled.set()
        return []

    iterator = media_stream.source_batches(
        source.read_at, len(source.data), "clip", "audio", scan(), transcribe, concurrency=2
    )
    next(iterator)
    iterator.close()
    assert cancelled.wait(1)
    assert calls == 2
    assert decoded


def test_metadata_does_not_decode_audio(monkeypatch):
    source = CountingSource(wav_bytes(180))
    monkeypatch.setattr(
        media_stream.NativeMediaSource, "blocks", lambda *_: pytest.fail("audio decoded")
    )
    batches = list(
        media_stream.source_batches(
            source.read_at,
            len(source.data),
            "clip",
            "audio",
            scan(columns=["window_number"], limit=2),
            None,
        )
    )
    assert sum(batch.num_rows for batch in batches) == 2
    assert source.bytes < len(source.data) // 2


def test_local_engine_uses_incremental_path(monkeypatch, tmp_path):
    path = tmp_path / "clip.wav"
    path.write_bytes(wav_bytes(65))
    calls = []
    monkeypatch.setattr(
        media_stream,
        "local_transcriber",
        lambda *_: lambda pcm: calls.append(len(pcm)) or [(1, 2, "hello")],
    )
    assert not hasattr(media, "_transcribe_and_bucket")
    with chowder.Engine(progress=False, cache_dir=str(tmp_path / "cache")) as engine:
        result = engine.sql(f"SELECT * FROM read_audio('{path}', 5) LIMIT 2").to_arrow_table()
    assert result.num_rows == 2 and len(calls) == 1


def make_video(path, seconds=65):
    # FFmpeg interleaves the streams; the audio is exactly silent by construction.
    ffmpeg(
        [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "64x48",
            "-r",
            "2",
            "-i",
            "pipe:0",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            str(seconds),
            "-c:v",
            "mpeg4",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            str(path),
        ],
        (
            np.full((48, 64, 3), (second * 3 + index) % 255, dtype=np.uint8).tobytes()
            for second in range(seconds)
            for index in range(2)
        ),
    )


def test_video_frames_and_transcript_rows_are_incremental(tmp_path):
    path = tmp_path / "clip.mp4"
    make_video(path)
    source = CountingSource(path.read_bytes())
    calls = []
    iterator = media_stream.source_batches(
        source.read_at,
        len(source.data),
        "clip.mp4",
        "video",
        scan("video", columns=["image", "window_number", "transcript"]),
        lambda pcm: calls.append(len(pcm)) or [(1, 2, "hello")],
    )
    first = next(iterator)
    assert first.num_rows == 5 and len(calls) == 1
    rows = pa.Table.from_batches([first, *iterator]).to_pylist()
    assert len(rows) == 13 and len(calls) == 3
    assert all(row["image"] for row in rows)
    assert [row["window_number"] for row in rows] == list(range(1, 14))


def test_blob_stream_does_not_use_whole_object_reader(monkeypatch):
    monkeypatch.setattr(media_stream, "local_transcriber", lambda *_: lambda _pcm: [])
    data = wav_bytes(180)
    blob = BlobSource(
        "clip.wav", lambda: pytest.fail("whole-object read"), open_handle=lambda: io.BytesIO(data)
    )
    result = list(media_stream.iter_sources([blob], "audio", limit=1))
    assert sum(batch.num_rows for batch in result) == 1


@pytest.mark.parametrize("operation", ["verify", "finish"])
def test_remote_media_hash_reads_preserve_source_readahead(monkeypatch, operation):
    from chowder._native import _ByteSource
    from chowder.arrow._producer import media_cache, media_replay

    data = wav_bytes(90)
    calls = []

    def fetch(offset, length):
        calls.append((offset, length))
        return data[offset : offset + length]

    native = _ByteSource._from_range_transport(len(data), fetch)

    def open_source():
        handle = io.BytesIO(data)
        handle.native_source = native
        handle._readahead = 5 * 1024 * 1024
        return handle

    def remote(read_at, size, *args, **kwargs):
        import hashlib

        assert kwargs["source_readahead"] == 5 * 1024 * 1024
        digest = media_cache.SourceDigest(read_at, size, kwargs["validate_source"])
        assert getattr(digest, operation)() == hashlib.sha256(data).hexdigest()
        yield from ()

    monkeypatch.setattr(media_replay, "cached_remote_batches", remote)
    blob = BlobSource("clip.wav", lambda: pytest.fail("whole-object read"), open_handle=open_source)
    try:
        assert (
            list(
                media_stream.iter_sources(
                    [blob],
                    "audio",
                    compute_endpoint="grpc://unused:1",
                    _scan=scan("audio", columns=["window_number"]),
                )
            )
            == []
        )
        assert calls == [(0, len(data))]
    finally:
        native.close()


def test_remote_cache_positional_reads_are_atomic(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from chowder.arrow._producer import media_replay

    data = bytes(range(251)) * 10

    class Cursor(io.BytesIO):
        def seek(self, offset, whence=0):
            result = super().seek(offset, whence)
            # Yield after moving the shared cursor, before the subsequent read.
            time.sleep(0.001)
            return result

    class Source:
        size = len(data)

        def validate(self):
            pass

        def open_reader(self, readahead):
            return Cursor(data)

        def close(self):
            pass

    source = Source()
    monkeypatch.setattr(media_stream, "native_source_for_handle", lambda *a, **kw: (source, None))

    def remote(read_at, size, *args, **kwargs):
        offsets = list(range(100))
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda offset: read_at(offset, 8), offsets))
        assert results == [data[offset : offset + 8] for offset in offsets]
        yield from ()

    monkeypatch.setattr(media_replay, "cached_remote_batches", remote)
    blob = BlobSource("clip.wav", lambda: data, open_handle=lambda: io.BytesIO(data))
    assert (
        list(
            media_stream.iter_sources(
                [blob],
                "audio",
                compute_endpoint="grpc://unused:1",
                _scan=scan("audio", columns=["window_number"]),
            )
        )
        == []
    )


def test_quiet_boundary_and_midpoint_ownership():
    samples = np.ones(26 * 16000, dtype=np.float32)
    samples[22 * 16000 : 23 * 16000] = 0
    first = next(media_stream.audio_chunks(iter([samples])))
    assert first[1] == 23
    chunks = iter(
        [
            (0, 25, 0, np.zeros(26 * 16000, dtype=np.float32)),
            (25, 50, 24, np.zeros(27 * 16000, dtype=np.float32)),
        ]
    )
    # The same boundary segment is seen in both overlap contexts. It belongs to
    # the second core and must appear only once, in the second core's first row.
    replies = iter([[(24.8, 25.8, "boundary")], [(0.8, 1.8, "boundary")]])
    windows = media_stream.TranscriptWindows(chunks, lambda _: next(replies), 5)
    assert windows.get(4, 25) == []
    assert windows.get(5, 30) == [{"start_s": 25, "end_s": 25.8, "text": "boundary"}]


def test_plain_text_overlap_dedup_preserves_nonboundary_repetition():
    chunks = iter(
        [
            (0, 25, 0, np.zeros(26 * 16000, dtype=np.float32)),
            (25, 50, 24, np.zeros(27 * 16000, dtype=np.float32)),
        ]
    )
    replies = iter(
        [
            [(0, 26, "The orange suitcase belongs to my sister.")],
            [(0, 10, "To my sister. Please leave it here."), (15, 20, "Please leave it here.")],
        ]
    )
    windows = media_stream.TranscriptWindows(chunks, lambda _: next(replies), 5)
    assert windows.get(0, 5)[0]["text"].endswith("my sister.")
    assert windows.get(5, 30)[0]["text"] == "Please leave it here."
    assert windows.get(7, 40)[0]["text"] == "Please leave it here."


@pytest.mark.parametrize(
    ("old_text", "new_text", "prefix"),
    [
        (
            "The orange suitcase belongs to my sister, please leave it beside the door.",
            "Please leave it beside the blue door.",
            "The orange suitcase belongs to my sister,",
        ),
        (
            "The orange suitcase belongs to my sister. Please leave it beside me.",
            "sister please leave it beside the blue door our meeting begins tomorrow morning",
            "The orange suitcase belongs to my",
        ),
        (
            "Before the cut. The next phrase starts here.",
            "The next phrase starts here. Then ends.",
            "Before the cut.",
        ),
    ],
)
def test_held_boundary_prefers_following_continuation(old_text, new_text, prefix):
    old = media_stream.ChunkTranscript([(21, 26, old_text)], right_context=True)
    new = media_stream.ChunkTranscript([(0, 10, new_text)], right_context=False)
    calls = []

    def chunks():
        calls.append(1)
        yield 0, 25, 0, old
        calls.append(2)
        yield 25, 50, 24, new
        calls.append(3)
        yield 50, 75, 50, media_stream.ChunkTranscript([], right_context=False)

    windows = media_stream.TranscriptWindows(chunks(), lambda result: result, 5)
    assert windows.get(4, 25)[0]["text"] == prefix
    assert calls == [1, 2], "only one text-result lookahead is allowed"
    following = windows.get(5, 30)
    assert following == [{"start_s": 25, "end_s": 34, "text": new_text}]
    assert calls == [1, 2], "the pending result must not trigger another inference"


@pytest.mark.parametrize(
    ("origin", "old_end", "new_begin", "old_text", "new_text"),
    [
        (25, 26, 0, "please leave it beside the door", "please leave it beside the door"),
        (24, 25, 0, "please leave it beside the door", "please leave it beside the door"),
        (24, 26, 1, "please leave it beside the door", "please leave it beside the door"),
        (24, 26, 0, "we will meet tomorrow", "we will meet next week"),
        (
            24,
            26,
            0,
            "please leave it beside the blue door today",
            "please leave it beside another entrance",
        ),
    ],
)
def test_held_boundary_does_not_rewrite_without_temporal_and_text_agreement(
    origin, old_end, new_begin, old_text, new_text
):
    old = media_stream.ChunkTranscript([(21, old_end, old_text)], right_context=True)
    new = media_stream.ChunkTranscript([(new_begin, 10, new_text)], right_context=False)
    media_stream.reconcile_boundary((0, 25, 0, old), (25, 50, origin, new))
    assert old[0][2] == old_text and new[0][2] == new_text
    assert not new.left_reconciled


def test_held_boundary_limit_does_not_request_another_core(monkeypatch):
    monkeypatch.setattr(media_stream, "quiet_cut", lambda _: 25 * 16000)
    source = CountingSource(wav_bytes(180))
    calls = []
    batches = list(
        media_stream.source_batches(
            source.read_at,
            len(source.data),
            "clip",
            "audio",
            scan(limit=1),
            lambda pcm: calls.append(len(pcm)) or [(0, 26, "please leave it beside the door")],
        )
    )
    assert sum(batch.num_rows for batch in batches) == 1
    assert len(calls) == 1


def test_held_boundary_result_does_not_mutate_cached_segments():
    cached = [(21, 26, "please leave it beside the door")]
    old = media_stream.ChunkTranscript(cached, right_context=True)
    new = media_stream.ChunkTranscript(
        [(0, 10, "please leave it beside the blue door")], right_context=False
    )
    media_stream.reconcile_boundary((0, 25, 0, old), (25, 50, 24, new))
    assert cached == [(21, 26, "please leave it beside the door")]
    assert not old[0][2] and new.left_reconciled


def test_audio_timestamp_gap_is_bounded(tmp_path):
    from tests.engine.test_read_audio import _native_pcm

    path = tmp_path / "gap.mkv"
    ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5:s=16000:d=2",
            "-af",
            "asetnsamples=n=16000,asetpts='PTS+gte(N,16000)*2/TB'",
            "-c:a",
            "pcm_s16le",
            "-threads",
            "1",
            str(path),
        ]
    )
    blocks = list(_native_pcm(path))
    assert all(0 < len(block) <= 16000 for block in blocks)
    actual = np.concatenate(blocks)
    expected = np.concatenate([np.full(16000, 0.5), np.zeros(32000), np.full(16000, 0.5)]).astype(
        "<f4"
    )
    np.testing.assert_array_equal(actual, expected)


def test_non_grid_chunk_boundary_publishes_before_next_inference(monkeypatch):
    monkeypatch.setattr(media_stream, "quiet_cut", lambda _: int(24.8 * 16000))
    source = CountingSource(wav_bytes(180))
    calls = []
    iterator = media_stream.source_batches(
        source.read_at,
        len(source.data),
        "clip",
        "audio",
        scan(),
        lambda pcm: calls.append(len(pcm)) or [],
    )
    assert next(iterator).num_rows == 4
    assert len(calls) == 1
    iterator.close()


def test_cancellation_stops_before_next_audio_chunk():
    import threading

    from chowder._cancel import QueryCancelledError, bind_cancel_token, reset_cancel_token

    stop = threading.Event()
    binding = bind_cancel_token(stop)
    source = CountingSource(wav_bytes(180))
    iterator = media_stream.source_batches(
        source.read_at, len(source.data), "clip", "audio", scan(), lambda _: []
    )
    try:
        next(iterator)
        before = source.bytes
        stop.set()
        with pytest.raises(QueryCancelledError):
            next(iterator)
        assert source.bytes == before
    finally:
        iterator.close()
        reset_cancel_token(binding)


@pytest.mark.parametrize("source_window", [1, 4])
def test_streaming_blob_entrypoint_and_multiple_file_limit(monkeypatch, source_window):
    from chowder.reader_config import ReaderConfig

    calls = []
    monkeypatch.setattr(
        media_stream, "local_transcriber", lambda *_: lambda _pcm: calls.append(1) or []
    )
    blobs = [BlobSource.eager(f"{index}.wav", wav_bytes(10)) for index in range(3)]
    rows = pa.Table.from_batches(
        media.iter_audio_batches_from_blobs(
            blobs,
            limit=3,
            window_s=5,
            _reader_config=ReaderConfig(source_concurrency=source_window),
        )
    ).to_pylist()
    assert len(rows) == 3
    if source_window == 1:
        assert len(calls) == 2
        assert [row["source"] for row in rows] == ["0.wav", "0.wav", "1.wav"]
    else:
        # Concurrent admission may start the third source before LIMIT is met.
        # Scheduling order is not a SQL ordering guarantee.
        assert 2 <= len(calls) <= 3
        assert all(row["source"] in {"0.wav", "1.wav", "2.wav"} for row in rows)
