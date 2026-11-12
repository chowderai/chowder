"""``read_audio('glob'[, window_s])`` — audio files as window-grain rows.

A row is a ``window_s``-second window of a file's timeline (the SAME knob ``read_videos`` samples
frames with), carrying the ``transcript`` (whisper) segments that start in it. ``count(*)`` is cheap
(the duration header, no transcription); ``UNNEST(transcript)`` gives the segment grain. The
metadata/window/count tests need no model (synthetic tone WAVs). The transcription-correctness test
uses the test-only ``CHOWDER_TEST_WHISPER_MODEL`` artifact gate."""

from __future__ import annotations

import gc
import io
import os
import struct
import urllib.error
import urllib.request
import wave
import weakref
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import chowder
import numpy as np
import pyarrow as pa
import pytest
from chowder._cache import _results as result_cache
from chowder._native import audio_windows
from chowder._progress import ProgressSink
from chowder.arrow._producer import media as producer
from chowder.arrow._producer import media_stream
from chowder.arrow._producer.media._audio import _remote_count_probe
from chowder.arrow._producer.media._scan import _media_scan
from chowder.arrow._producer.media._transcript import _local_whisper_plan, _Whisper
from chowder.arrow._producer.shared import BlobSource
from chowder.arrow.audio_schema import AUDIO_SCHEMA
from chowder.reader_config import ReaderConfig
from chowder.runtime.artifact_reference import ResolvedArtifact

from tests._progress_stubs import recording_reporter
from tests.engine._range_reader import CountingReader

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_JFK_URL = "https://github.com/ggml-org/whisper.cpp/raw/master/samples/jfk.wav"


def _native_pcm(path):
    with path.open("rb") as handle:
        source, _ = media_stream.native_source_for_handle(handle)
        with closing(source):
            info = source.probe_audio(media_stream.READ_SIZE)
            assert info is not None
            yield from media_stream.NativeMediaSource(source, media_stream.READ_SIZE).blocks(
                info[1], None
            )


def _whisper_model() -> str | None:
    p = os.environ.get("CHOWDER_TEST_WHISPER_MODEL")
    return p if p and Path(p).exists() else None


_needs_model = pytest.mark.skipif(
    _whisper_model() is None,
    reason="set CHOWDER_TEST_WHISPER_MODEL to a whisper ggml model to run the transcription test",
)
_needs_managed_default = pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_MANAGED_WHISPER_DEFAULT") != "1",
    reason="set CHOWDER_TEST_MANAGED_WHISPER_DEFAULT=1 to exercise managed acquisition",
)


def _local_transcription_runtime(
    model: str | Path,
    *,
    use_gpu: bool | None = None,
) -> chowder.LocalRuntimeConfig:
    return chowder.LocalRuntimeConfig(
        transcription=chowder.LocalTranscriptionConfig(
            model=str(model),
            whisper_cpp=chowder.WhisperCppConfig(use_gpu=use_gpu),
        )
    )


def _whisper_state(
    model: str | Path,
    *,
    use_gpu: bool | None = None,
) -> Any:
    from chowder.whisper.planning import WhisperRuntimeState

    return WhisperRuntimeState(
        _local_transcription_runtime(
            model,
            use_gpu=use_gpu,
        ).transcription
    )


def _required_whisper_model() -> str:
    model = _whisper_model()
    assert model is not None
    return model


def _write_tone_wav(path: Path, *, seconds: float = 12, rate: int = 16000) -> None:
    """A tiny synthetic mono PCM WAV (a 220 Hz tone). No speech — enough for window/count/metadata
    tests that never transcribe. PCM in a WAV needs no special codec (unlike aac in mp4)."""
    t = np.arange(seconds * rate) / rate
    samples = (0.1 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(samples.tobytes())


def test_native_audio_windows_allocate_only_consumed_rows() -> None:
    from chowder import _native

    calls = []

    class Buckets(dict):
        def get(self, key, default=None):
            calls.append(key)
            return super().get(key, default)

    buckets = Buckets({0: [{"start_s": 0.0, "end_s": 0.001, "text": "hello"}]})
    rows = _native.audio_windows(86.147, 0.001, "recording.wav", buckets, (0, None))
    assert type(rows) is _native.AudioWindows
    assert calls == [], "constructing the grid must not enumerate the recording"
    assert iter(rows) is rows
    first = next(rows)
    assert first == ("recording.wav", 0, 86147, 0.0, 0.001, 86.147, buckets[0])
    assert calls == [0]
    del rows
    assert calls == [0], "dropping the iterator must not build the tail"


def test_native_audio_windows_participate_in_cycle_collection() -> None:
    from chowder import _native

    class Marker:
        pass

    marker = Marker()
    marker_ref = weakref.ref(marker)
    buckets: dict[Any, Any] = {"marker": marker}
    rows = _native.audio_windows(1.0, 1.0, "recording.wav", buckets, (0, None))
    buckets["rows"] = rows
    del marker, rows, buckets
    gc.collect()
    assert marker_ref() is None


@pytest.mark.parametrize("grid_range", [(0, None), (1, 2), (-2, 1), (5, None), (2, 0)])
def test_lazy_audio_windows_preserve_grid_and_partial_tail(grid_range) -> None:
    from chowder._native import audio_windows

    rows = list(audio_windows(2.25, 1.0, "clip", None, grid_range))
    expected = [
        ("clip", 0, 3, 0.0, 1.0, 2.25, None),
        ("clip", 1, 3, 1.0, 2.0, 2.25, None),
        ("clip", 2, 3, 2.0, 2.25, 2.25, None),
    ]
    low, high = grid_range
    assert rows == [r for r in expected if r[1] >= low and (high is None or r[1] <= high)]


@pytest.mark.parametrize("remote", [False, True], ids=["local", "blob"])
def test_audio_dense_grid_limit_only_pulls_one_window(tmp_path, monkeypatch, remote) -> None:
    path = tmp_path / "clip.wav"
    _write_tone_wav(path, seconds=2)
    native_windows = audio_windows
    pulled = []

    def observed(*args, **kwargs):
        for row in native_windows(*args, **kwargs):
            pulled.append(row[1])
            yield row

    monkeypatch.setattr(producer._audio, "audio_windows", observed)
    kwargs = dict(columns=["source", "window_number"], window_s=0.001, limit=1)
    batches = list(
        producer.iter_audio_batches_from_blobs(
            [(str(path), path.read_bytes())],
            _reader_config=ReaderConfig(source_concurrency=1),
            **kwargs,
        )
        if remote
        else producer.iter_audio_batches(str(path), **kwargs)
    )
    assert sum(batch.num_rows for batch in batches) == 1
    assert pulled == [0]


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
def test_batched_pcm_preserves_tone_duration_and_resampler_tail(tmp_path, rate) -> None:
    path = tmp_path / "tone.wav"
    _write_tone_wav(path, seconds=2.25, rate=rate)
    blocks = list(_native_pcm(path))
    assert all(0 < len(block) <= 16000 for block in blocks)
    actual = np.concatenate(blocks)
    assert actual.dtype == np.float32
    assert actual.shape == (36000,)
    # Independent signal contract, not a maintained copy of the retired decoder.
    # Exclude the resampling filter's boundary transient; include the flushed tail
    # in the exact length check above. Quantization/filter error is below 0.2% of
    # this tone's amplitude.
    expected = 0.1 * (32767 / 32768) * np.sin(2 * np.pi * 220 * np.arange(36000) / 16000)
    np.testing.assert_allclose(actual[128:-128], expected[128:-128], atol=0.0002, rtol=0)


def test_conformant_float_mono_audio_stays_exact_and_bounded(tmp_path) -> None:
    path = tmp_path / "tone.wav"
    rate = 16000
    samples = np.linspace(-0.25, 0.25, rate, dtype="<f4").reshape(1, -1)
    # Minimal RIFF/WAVE with IEEE-float format (3); stdlib wave writes integer PCM only.
    payload = samples.tobytes()
    path.write_bytes(
        b"RIFF"
        + struct.pack("<I", 36 + len(payload))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 3, 1, rate, rate * 4, 4, 32)
        + b"data"
        + struct.pack("<I", len(payload))
        + payload
    )

    blocks = list(_native_pcm(path))
    actual = np.concatenate(blocks)
    # Retain bounded output even when the input codec could return a large float frame.
    assert all(0 < len(block) <= rate for block in blocks)
    assert actual.shape == (rate,)
    assert actual.tobytes() == samples.tobytes()


def test_audio_resampler_bounds_output_allocations_and_flushes_tail(tmp_path) -> None:
    path = tmp_path / "tone.wav"
    _write_tone_wav(path, seconds=2.25, rate=44100)
    sizes = [len(block) for block in _native_pcm(path)]
    assert sizes == [16000, 16000, 4000]


@pytest.mark.parametrize("seconds", [0.25, 2])
def test_audio_preprocessing_observes_cancellation(tmp_path, monkeypatch, seconds) -> None:
    from chowder._cancel import QueryCancelledError

    path = tmp_path / "tone.wav"
    _write_tone_wav(path, seconds=seconds)

    def cancelled():
        raise QueryCancelledError("cancelled")

    monkeypatch.setattr(media_stream, "raise_if_cancelled", cancelled)
    with pytest.raises(QueryCancelledError):
        list(_native_pcm(path))


def test_transcription_does_not_treat_cancelled_pcm_decode_as_bad_audio(tmp_path, monkeypatch):
    from chowder._cancel import QueryCancelledError
    from chowder.arrow._producer.shared import BlobSource

    path = tmp_path / "tone.wav"
    _write_tone_wav(path, seconds=2)
    handle = path.open("rb")

    def cancelled(*args):
        raise QueryCancelledError("cancelled")
        yield  # make the failure occur when decoding is pulled, after the handle opens

    monkeypatch.setattr(media_stream.NativeMediaSource, "blocks", cancelled)
    with pytest.raises(QueryCancelledError):
        list(
            producer.iter_audio_batches_from_blobs(
                [
                    BlobSource(
                        name=str(path),
                        read=lambda: pytest.fail("whole read"),
                        open_handle=lambda: handle,
                    )
                ],
                columns=["transcript"],
                _reader_config=ReaderConfig(source_concurrency=1),
                cache_dir=tmp_path / "cache",
            )
        )
    assert handle.closed
    assert not list((tmp_path / "cache").rglob("*.arrow"))


def test_read_audio_progress_is_file_grained_with_window_and_duration_work(tmp_path: Path) -> None:
    _write_tone_wav(tmp_path / "a.wav", seconds=6)
    _write_tone_wav(tmp_path / "b.wav", seconds=6)
    reporter, events = recording_reporter()

    batches = list(
        producer.iter_audio_batches(
            f"{tmp_path}/*.wav",
            window_s=2,
            columns=["source", "window_number", "start_s", "end_s"],
            progress=reporter,
        )
    )
    reporter.close()

    rows = sum(batch.num_rows for batch in batches)
    updates = [e for e in events if e.kind == "read" and e.event == "updated"]
    final = updates[-1]
    assert final.label == "Read audio"
    assert final.phase_id == "source.read.audio"
    assert final.unit == "audio file"
    assert final.completed == final.total == 2
    assert final.metrics["windows"] == final.metrics["rows_read"] == rows
    assert 11.0 <= float(final.metrics["media_seconds"]) <= 13.0


def test_read_audio_remote_progress_uses_the_same_source_contract(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    _write_tone_wav(path, seconds=6)
    reporter, events = recording_reporter()

    batches = list(
        producer.iter_audio_batches_from_blobs(
            [BlobSource.eager("s3://bucket/a.wav", path.read_bytes())],
            window_s=2,
            columns=["source", "window_number", "start_s", "end_s"],
            progress=reporter,
            _reader_config=ReaderConfig(source_concurrency=1),
        )
    )
    reporter.close()

    rows = sum(batch.num_rows for batch in batches)
    final = [e for e in events if e.kind == "read" and e.event == "updated"][-1]
    assert final.label == "Read audio" and final.unit == "audio file"
    assert final.phase_id == "source.read.audio"
    assert final.completed == 1 and final.total is None
    assert final.metrics["windows"] == final.metrics["rows_read"] == rows
    assert 5.0 <= float(final.metrics["media_seconds"]) <= 7.0


@pytest.mark.parametrize("prefetch", [1, 2])
def test_read_audio_parallel_quota_stop_does_not_claim_natural_exhaustion(
    tmp_path: Path, prefetch: int
) -> None:
    """A per-file quota can stop every worker without exhausting the files' remaining rows."""
    wav = tmp_path / "clip.wav"
    _write_tone_wav(wav, seconds=3)
    payload = wav.read_bytes()
    blobs = [
        BlobSource.eager("s3://b/a.wav", payload),
        BlobSource.eager("s3://b/b.wav", payload),
    ]
    reporter, events = recording_reporter()

    batches = list(
        producer.iter_audio_batches_from_blobs(
            blobs,
            window_s=1,
            columns=["window_number"],
            limit=1,
            progress=reporter,
            _reader_config=ReaderConfig(source_concurrency=prefetch),
        )
    )

    assert sum(batch.num_rows for batch in batches) == 1
    finished = [event for event in events if event.kind == "read" and event.event == "finished"]
    assert not finished
    reporter.close()
    finished = [event for event in events if event.kind == "read" and event.event == "finished"]
    assert len(finished) == 1
    assert finished[0].completed == 1 and finished[0].total is None


def _count(engine: chowder.Engine, sql: str) -> int:
    return engine.sql(sql).to_arrow_table().to_pylist()[0]["n"]


def _jfk_wav() -> Path:
    jfk = _DATA_DIR / "jfk.wav"
    if not jfk.exists():
        try:
            urllib.request.urlretrieve(_JFK_URL, jfk)  # fixed, trusted URL
        except (urllib.error.URLError, OSError) as exc:
            if os.environ.get("CHOWDER_TEST_EXPECT_AUDIO") == "1":
                raise RuntimeError(
                    f"CHOWDER_TEST_EXPECT_AUDIO=1 requires the JFK speech fixture: {exc}"
                ) from exc
            pytest.skip(f"could not fetch the JFK speech sample (offline?): {exc}")
    return jfk


def test_read_audio_windows_and_fields(tmp_path: Path) -> None:
    """A file → ceil(duration/window_s) window rows, each with its span. 12s at window_s=5 → 3
    windows: [0,5)/[5,10)/[10,12]."""
    _write_tone_wav(tmp_path / "a.wav", seconds=12)
    with chowder.Engine() as engine:
        q = (
            "SELECT source, window_number, window_count, start_s, end_s, duration_s "
            f"FROM read_audio('{tmp_path}/*.wav', 5) ORDER BY window_number"
        )
        rows = engine.sql(q).to_arrow_table().to_pylist()
    assert [r["window_number"] for r in rows] == [1, 2, 3]
    assert all(r["window_count"] == 3 for r in rows)
    assert [round(r["start_s"], 1) for r in rows] == [0.0, 5.0, 10.0]
    assert [round(r["end_s"], 1) for r in rows] == [5.0, 10.0, 12.0]
    assert all(abs(r["duration_s"] - 12.0) < 0.2 for r in rows)
    assert all(r["source"].endswith("a.wav") for r in rows)


def test_read_audio_full_schema(tmp_path: Path) -> None:
    _write_tone_wav(tmp_path / "a.wav", seconds=6)
    with chowder.Engine() as engine:
        q = f"SELECT * FROM read_audio('{tmp_path}/*.wav', 5) LIMIT 0"
        tbl = engine.sql(q).to_arrow_table()
    assert tbl.schema.names == list(AUDIO_SCHEMA.names)


def test_read_audio_remote_metadata_uses_handle_not_whole_read(tmp_path: Path) -> None:
    """A metadata-only read (the window grid, no ``transcript``) takes the STREAMING
    path: it reads the duration header over the blob's seekable ``open_handle`` and NEVER calls
    ``read`` (the whole-file download)."""
    wav = tmp_path / "a.wav"
    _write_tone_wav(wav, seconds=6)
    payload = wav.read_bytes()
    used = {"read": False, "handle": False}

    def _read() -> bytes:
        used["read"] = True
        return payload

    def _handle() -> io.RawIOBase:
        used["handle"] = True
        return CountingReader(payload)

    blob = BlobSource("s3://b/a.wav", read=_read, open_handle=_handle)
    batches = list(
        producer.iter_audio_batches_from_blobs(
            [blob], window_s=2, columns=["window_number", "start_s", "end_s"]
        )
    )
    rows = [r for b in batches for r in b.to_pylist()]
    assert [r["window_number"] for r in rows] == [1, 2, 3], "3 windows over a 6s clip at window_s=2"
    assert used["handle"] and not used["read"], "read the header via open_handle, never downloaded"


def test_read_audio_remote_metadata_reads_only_header(tmp_path: Path) -> None:
    """The streaming win for audio: a metadata-only projection reads only the DURATION header via
    the handle — a FRACTION of a big recording, never the whole PCM payload."""
    wav = tmp_path / "a.wav"
    _write_tone_wav(wav, seconds=30)  # ~960 KB of PCM; the header is tiny
    payload = wav.read_bytes()
    readers: list[CountingReader] = []

    def _handle() -> io.RawIOBase:
        r = CountingReader(payload)
        readers.append(r)
        return r

    def _read() -> bytes:
        raise AssertionError("metadata-only read must not download the whole recording")

    blob = BlobSource("s3://b/a.wav", read=_read, open_handle=_handle)
    batches = list(
        producer.iter_audio_batches_from_blobs([blob], window_s=5, columns=["window_number"])
    )
    rows = [r for b in batches for r in b.to_pylist()]
    assert len(rows) == 6, "ceil(30/5) windows enumerated from the header"
    total = sum(r.bytes_read for r in readers)
    assert 0 < total < len(payload), f"read {total} of {len(payload)} B — the header, not the whole"


def test_read_audio_count_star_from_duration_no_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """count(*) is answered from the duration→window probe — no transcription. Proven by exploding
    the transcribe path if it runs."""
    for i in range(2):
        _write_tone_wav(tmp_path / f"a{i}.wav", seconds=12)
    monkeypatch.setattr(
        media_stream, "local_transcriber", lambda *a, **k: pytest.fail("count(*) transcribed")
    )
    with chowder.Engine() as engine:
        n = _count(engine, f"SELECT count(*) AS n FROM read_audio('{tmp_path}/*.wav', 5)")
    assert n == 2 * 3, "2 files × ceil(12/5) windows, from the header (no decode/whisper)"


def test_read_audio_metadata_projection_never_transcribes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A projection without `transcript` enumerates windows from the duration — never whisper."""
    _write_tone_wav(tmp_path / "a.wav", seconds=12)
    monkeypatch.setattr(
        media_stream,
        "local_transcriber",
        lambda *a, **k: pytest.fail("transcribed without a transcript projection"),
    )
    with chowder.Engine() as engine:
        q = f"SELECT source, start_s FROM read_audio('{tmp_path}/*.wav', 5)"
        assert engine.sql(q).to_arrow_table().num_rows == 3


def test_zero_sample_audio_needs_no_whisper_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An audio stream with no decodable samples preserves totality before model resolution."""
    import wave

    import chowder.whisper.planning as planning

    monkeypatch.setattr(
        planning,
        "resolve_default_whisper_resource",
        lambda: pytest.fail("zero-sample audio resolved the managed artifact"),
    )

    wav = tmp_path / "empty.wav"
    with wave.open(str(wav), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
    assert list(producer.iter_audio_batches(str(wav), columns=["transcript"])) == []


def test_read_audio_transcription_oserror_is_not_mislabeled_as_open_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once the container is open and probed, transcription failures are query failures. In
    particular, an ``OSError`` from a compute transport must not silently turn a valid file into
    zero rows and make the content scan disagree with the duration-backed ``count(*)`` probe."""
    wav = tmp_path / "a.wav"
    _write_tone_wav(wav, seconds=1)

    def _fail_transcription(*args: object, **kwargs: object) -> object:
        raise OSError("synthetic transcription failure")

    monkeypatch.setattr(media_stream, "local_transcriber", lambda *_: _fail_transcription)
    with pytest.raises(OSError, match="synthetic transcription failure"):
        list(producer.iter_audio_batches(str(wav), columns=["transcript"]))


def test_read_audio_never_hashes_whole_source_before_transcribing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Incremental processing must not depend on the removed up-front content hash."""
    wav = tmp_path / "a.wav"
    _write_tone_wav(wav, seconds=1)

    def _fail_hash(_stream: object) -> str:
        pytest.fail("incremental audio hashed the whole source")

    monkeypatch.setattr(result_cache, "sha256_of_open_file", _fail_hash)
    monkeypatch.setattr(media_stream, "local_transcriber", lambda *_: lambda pcm: [])
    rows = pa.Table.from_batches(
        list(producer.iter_audio_batches(str(wav), columns=["transcript"]))
    ).to_pylist()
    assert rows == [{"transcript": []}]


def test_read_audio_window_s_controls_windows(tmp_path: Path) -> None:
    """A smaller window → more rows (the inverse story of a bigger fps)."""
    _write_tone_wav(tmp_path / "a.wav", seconds=12)
    with chowder.Engine() as engine:
        n5 = _count(engine, f"SELECT count(*) AS n FROM read_audio('{tmp_path}/*.wav', 5)")
        n2 = _count(engine, f"SELECT count(*) AS n FROM read_audio('{tmp_path}/*.wav', 2)")
    assert n2 > n5, "2s windows (ceil(12/2)=6) > 5s windows (ceil(12/5)=3)"


def test_read_audio_bare_path_routes_audio(tmp_path: Path) -> None:
    """`FROM '.../*.wav'` routes to read_audio by extension at the default 5s window. Checked
    whisper-free: `LIMIT 0` gives the AUDIO_SCHEMA (limit=0 short-circuits before transcribe) and
    `count(*)` uses the duration→window probe (a bare audio SELECT * otherwise transcribes → needs a
    model, since a real audio file always has audio)."""
    _write_tone_wav(tmp_path / "a.wav", seconds=12)
    with chowder.Engine() as engine:
        empty = engine.sql(f"SELECT * FROM '{tmp_path}/*.wav' LIMIT 0").to_arrow_table()
        n = _count(engine, f"SELECT count(*) AS n FROM '{tmp_path}/*.wav'")
    assert empty.schema.names == list(AUDIO_SCHEMA.names)
    assert n == 3, "default window_s=5 (12s → 3 windows)"


def test_read_audio_limit_short_circuits(tmp_path: Path) -> None:
    _write_tone_wav(tmp_path / "a.wav", seconds=60)
    with chowder.Engine() as engine:
        q = f"SELECT window_number FROM read_audio('{tmp_path}/*.wav', 1) LIMIT 4"
        assert engine.sql(q).to_arrow_table().num_rows == 4


def test_read_audio_no_match_is_empty(tmp_path: Path) -> None:
    with chowder.Engine() as engine, pytest.warns(RuntimeWarning, match="matched no files"):
        tbl = engine.sql(f"SELECT * FROM read_audio('{tmp_path}/*.wav', 5)").to_arrow_table()
    assert tbl.num_rows == 0
    assert tbl.schema.names == list(AUDIO_SCHEMA.names)


def test_read_audio_bad_window_s_raises_for_empty_glob(tmp_path: Path) -> None:
    with chowder.Engine() as engine, pytest.raises(Exception, match="window_s must be positive"):
        engine.sql(f"SELECT * FROM read_audio('{tmp_path}/*.wav', -1)").to_arrow_table()


def test_read_audio_without_model_uses_managed_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The package default resolves lazily without explicit runtime configuration."""
    import chowder.whisper.planning as planning

    _write_tone_wav(tmp_path / "a.wav", seconds=6)
    model = tmp_path / "ggml-tiny.en.bin"
    model.write_bytes(b"managed fake whisper artifact")
    monkeypatch.setattr(
        planning, "resolve_default_whisper_resource", lambda: ResolvedArtifact.local(model)
    )
    fake = _CountingTranscribe([(0.0, 1.0, "managed default")])
    _stub_whisper(monkeypatch, fake)
    runtime = chowder.LocalRuntimeConfig(
        transcription=chowder.LocalTranscriptionConfig(
            whisper_cpp=chowder.WhisperCppConfig(use_gpu=False)
        )
    )

    with chowder.Engine(
        cache_dir=str(tmp_path / "cache"), local_runtime=runtime, progress=False
    ) as engine:
        rows = engine.sql(
            f"SELECT transcript FROM read_audio('{tmp_path}/*.wav', 5)"
        ).to_arrow_table()

    assert fake.calls == 1
    assert rows.column("transcript").to_pylist()[0][0]["text"] == "managed default"


def test_read_audio_configured_missing_model_fails_loudly(tmp_path: Path) -> None:
    """A bad configured artifact is not a corrupt-media condition and must abort the query."""
    wav = tmp_path / "a.wav"
    _write_tone_wav(wav, seconds=1)
    missing = tmp_path / "missing-whisper.bin"
    runtime = chowder.LocalRuntimeConfig(
        transcription=chowder.LocalTranscriptionConfig(model=str(missing))
    )

    with (
        chowder.Engine(local_runtime=runtime) as engine,
        pytest.raises(Exception, match="Whisper model file does not exist"),
    ):
        engine.sql(f"SELECT transcript FROM read_audio('{wav}', 5)").to_arrow_table()


@_needs_model
def test_read_audio_transcribes_speech(tmp_path: Path) -> None:
    """End-to-end: read_audio transcribes speech into per-window segments; UNNEST recovers the
    segment grain; each segment anchors to the window containing its start."""
    jfk = _jfk_wav()
    # Real-model CI is a semantic gate, not a hardware-profile benchmark. Pin CPU so hosted macOS
    # does not exercise its paravirtual Metal device; automatic/GPU planning has hermetic coverage.
    runtime = _local_transcription_runtime(_required_whisper_model(), use_gpu=False)
    q = f"SELECT window_number, transcript FROM read_audio('{jfk}', 5) ORDER BY window_number"
    with chowder.Engine(cache_dir=str(tmp_path / "cache"), local_runtime=runtime) as engine:
        rows = engine.sql(q).to_arrow_table().to_pylist()
        runtime_status = engine.status()["local_runtime"]["transcription"]
    effective = runtime_status["operations"]["read_audio"]
    assert effective["state"] == "effective"
    assert effective["effective"]["model_hash"] == effective["resident"]["artifact"]["sha256"]
    segs = [s for r in rows for s in r["transcript"]]
    assert segs, "the speech clip produced transcript segments"
    text = " ".join(s["text"] for s in segs).lower()
    assert "country" in text, f"expected the JFK phrase, got: {text!r}"
    last = max(r["window_number"] for r in rows)
    for r in rows:  # anchored by floor(start_s / window_s), clamped to the last window
        for s in r["transcript"]:
            assert r["window_number"] == min(int(s["start_s"] / 5) + 1, last)

    with chowder.Engine(local_runtime=runtime) as engine:
        n = (
            engine.sql(f"SELECT UNNEST(transcript) AS s FROM read_audio('{jfk}', 5)")
            .to_arrow_table()
            .num_rows
        )
    assert n == len(segs)


@_needs_managed_default
def test_read_audio_managed_default_transcribes_speech(tmp_path: Path) -> None:
    """Release CI exercises the implicit managed resolver, not only an equivalent explicit path."""

    jfk = _jfk_wav()
    runtime = chowder.LocalRuntimeConfig(
        transcription=chowder.LocalTranscriptionConfig(
            whisper_cpp=chowder.WhisperCppConfig(use_gpu=False)
        )
    )
    with chowder.Engine(
        cache_dir=str(tmp_path / "managed-cache"), local_runtime=runtime, progress=False
    ) as engine:
        rows = engine.sql(f"SELECT transcript FROM read_audio('{jfk}', 5)").to_arrow_table()

    text = " ".join(
        segment["text"] for row in rows.column("transcript").to_pylist() for segment in row
    ).lower()
    assert "country" in text, f"managed Whisper default produced: {text!r}"


class _CountingTranscribe:
    """Stand-in for the Rust ``transcribe`` that records how many times it ran and returns fixed
    segments — lets the cache tests prove 'whisper ran once' without downloading a model."""

    def __init__(self, segments: list[tuple[float, float, str]]) -> None:
        self._segments = segments
        self.calls = 0

    def __call__(
        self,
        pcm: bytes,
        model: str,
        language: str | None = None,
        n_threads: object = None,
        compute_endpoint: str | None = None,
        compute_token: str | None = None,
        launch_plan: str | None = None,
        remote_revision: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list:
        # Compatibility fake accepts legacy offload parameters as well as the managed launch
        # decision; it is not an exact mirror of the current local native binding.
        assert cancel_check is None or callable(cancel_check)
        self.calls += 1
        return list(self._segments)


def test_local_whisper_requires_a_frozen_native_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    with pytest.raises(TypeError, match="requires a frozen launch plan"):
        _local_whisper_plan(SimpleNamespace(native_json=None))

    from chowder.whisper.planning import WhisperLaunchPlan

    broken = object.__new__(WhisperLaunchPlan)

    def broken_native_json(_plan: object) -> str:
        raise AttributeError("resident contract drifted")

    monkeypatch.setattr(WhisperLaunchPlan, "native_json", property(broken_native_json))
    with pytest.raises(AttributeError, match="resident contract drifted"):
        _ = _local_whisper_plan(broken).native_json


def _stub_whisper(monkeypatch: pytest.MonkeyPatch, fake: _CountingTranscribe) -> None:
    """Stand in for the whole whisper binding, not just ``transcribe``.

    A substituted whisper has to cover the LOAD too. Its callers pin CPU in typed configuration
    because this fake has no native effective-state registry for automatic GPU fallback identity."""
    monkeypatch.setattr(
        producer._transcript,
        "_require_whisper",
        lambda: _Whisper(
            resident=lambda _plan: True,
            preload=lambda _path, _plan: None,
        ),
    )
    # The production adapter now exclusively constructs bounded native sessions.
    # Stub model preparation above; exercise the real streaming scheduler, cache,
    # plan and assembly with a fake native session below.
    from dataclasses import replace

    import chowder._native as native
    import chowder.whisper.planning as planning

    identity = planning._runtime_identity
    monkeypatch.setattr(
        planning,
        "_runtime_identity",
        lambda: replace(identity(), binary_fingerprint="deterministic-test-runtime"),
    )

    class Session:
        def __init__(self, model, plan, language, threads):
            self.model, self.plan, self.language, self.threads = model, plan, language, threads

        def run(self, pcm, left, eof, cancel):
            result = fake(
                pcm,
                self.model,
                self.language,
                self.threads,
                launch_plan=self.plan,
                cancel_check=cancel,
            )
            return result, min(480000, len(pcm) // 4 - left)

        def close(self):
            pass

    monkeypatch.setattr(native, "NativeMediaSession", Session)


def _transcript_texts(sql: str, runtime: chowder.LocalRuntimeConfig) -> list[str]:
    """Flatten a read_audio ``transcript`` query to the segment texts (fresh Engine each call, so
    the cache is exercised across engine lifetimes — the transcript cache lives on disk)."""
    with chowder.Engine(local_runtime=runtime) as engine:
        rows = engine.sql(sql).to_arrow_table().column("transcript").to_pylist()
    return [seg["text"] for row in rows for seg in (row or [])]


def test_read_audio_transcript_cache_skips_repeat_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeat read_audio(transcript) is served from the persistent transcript cache: whisper runs
    ONCE across two reads (complete native window results are keyed by source digest plus
    output/policy identity). Hermetic — the Rust
    ``transcribe`` is a counting fake, so no real model is needed."""
    wav = tmp_path / "tone.wav"
    _write_tone_wav(wav)
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    model = tmp_path / "dummy-model.bin"
    model.write_bytes(b"stable fake whisper artifact")
    runtime = _local_transcription_runtime(model, use_gpu=False)
    fake = _CountingTranscribe([(0.0, 2.0, "synthetic speech")])
    _stub_whisper(monkeypatch, fake)
    required_plans: list[object] = []
    require_plan = _local_whisper_plan

    def observed_require_plan(plan: object) -> object:
        required_plans.append(plan)
        return require_plan(plan)

    monkeypatch.setattr(producer._transcript, "_local_whisper_plan", observed_require_plan)

    sql = f"SELECT transcript FROM read_audio('{wav}')"
    first = _transcript_texts(sql, runtime)
    assert "synthetic speech" in first, first
    assert fake.calls == 1, "the cold read transcribes once"
    assert required_plans, "the local producer must validate its plan before native execution"

    second = _transcript_texts(sql, runtime)
    assert second == first, "the cached transcript matches the cold read"
    assert fake.calls == 1, "the warm read must NOT re-run whisper (transcript cache hit)"


def test_managed_default_warm_cache_skips_decode_without_supplied_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ordinary read_videos path supplies no manifest duration; its warm default must still
    use the transcript locator before decoding the whole audio track."""
    import chowder.whisper.planning as planning

    wav = tmp_path / "tone.wav"
    _write_tone_wav(wav, seconds=6)
    model = tmp_path / "ggml-tiny.en.bin"
    model.write_bytes(b"managed fake whisper artifact")
    monkeypatch.setattr(
        planning, "resolve_default_whisper_resource", lambda: ResolvedArtifact.local(model)
    )
    fake = _CountingTranscribe([(0.0, 1.0, "managed default")])
    _stub_whisper(monkeypatch, fake)
    decode = media_stream.NativeMediaSource.blocks
    decode_calls = 0

    def counted_decode(self, origin_s, digest):
        nonlocal decode_calls
        decode_calls += 1
        yield from decode(self, origin_s, digest)

    monkeypatch.setattr(media_stream.NativeMediaSource, "blocks", counted_decode)
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    config = chowder.LocalRuntimeConfig(
        transcription=chowder.LocalTranscriptionConfig(
            whisper_cpp=chowder.WhisperCppConfig(use_gpu=False)
        )
    )
    sql = f"SELECT transcript FROM read_audio('{wav}')"
    cold = _transcript_texts(sql, config)
    warm = _transcript_texts(sql, config)

    assert cold == warm == ["managed default"]
    assert fake.calls == 1
    assert decode_calls == 1, "the warm hit decoded audio"


@pytest.mark.parametrize("missing", ["model", "runtime"])
def test_warm_stream_cache_requires_verifiable_model_and_runtime(tmp_path, monkeypatch, missing):
    """A locator alone cannot authorize replay after its model/runtime contract disappears."""
    import chowder.whisper.planning as planning

    wav = tmp_path / "tone.wav"
    _write_tone_wav(wav, seconds=2)
    model = tmp_path / "model.bin"
    model.write_bytes(b"stable fake model")
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    fake = _CountingTranscribe([(0, 1, "cached speech")])
    _stub_whisper(monkeypatch, fake)
    runtime = _local_transcription_runtime(model, use_gpu=False)
    sql = f"SELECT transcript FROM read_audio('{wav}')"
    assert _transcript_texts(sql, runtime) == ["cached speech"]
    assert fake.calls == 1
    if missing == "model":
        model.unlink()
    else:

        def unavailable():
            raise ModuleNotFoundError("no audio feature")

        monkeypatch.setattr(planning, "_runtime_identity", unavailable)
    with pytest.raises(chowder.SQLExecutionError):
        _transcript_texts(sql, runtime)
    assert fake.calls == 1


def test_read_audio_progress_reports_warm_transcript_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A warm transcript increments canonical ``cache_hits`` once without inflating row work."""
    wav = tmp_path / "tone.wav"
    _write_tone_wav(wav, seconds=6)
    model = tmp_path / "dummy-model.bin"
    model.write_bytes(b"stable fake whisper artifact")
    whisper_runtime = _whisper_state(model, use_gpu=False)
    fake = _CountingTranscribe([(0.0, 1.0, "synthetic speech")])
    _stub_whisper(monkeypatch, fake)
    cache_dir = tmp_path / "cache"

    def _read(progress: ProgressSink | None = None) -> list[object]:
        return list(
            producer.iter_audio_batches(
                str(wav),
                window_s=2,
                columns=["transcript"],
                cache_dir=cache_dir,
                progress=progress,
                _whisper_runtime=whisper_runtime,
            )
        )

    with chowder.Engine(cache_dir=str(cache_dir), progress=False):
        _read()
        reporter, events = recording_reporter()
        batches = _read(reporter)
        reporter.close()

    final = [e for e in events if e.kind == "read" and e.event == "updated"][-1]
    rows = sum(batch.num_rows for batch in batches)
    assert fake.calls == 1, "the observed warm read must not re-run Whisper"
    assert final.metrics["cache_hits"] == 1
    assert final.metrics["windows"] == final.metrics["rows_read"] == rows


def test_whisper_language_is_frozen_once_per_media_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    languages = iter(("en", "fr"))
    monkeypatch.setattr(producer._scan, "_whisper_language", lambda: next(languages))
    runtime = object()

    first = _media_scan(
        "audio",
        columns=["transcript"],
        limit=None,
        filters=None,
        window_s=5.0,
        max_batch_rows=32,
        whisper_runtime=runtime,
    )
    second = _media_scan(
        "audio",
        columns=["transcript"],
        limit=None,
        filters=None,
        window_s=5.0,
        max_batch_rows=32,
        whisper_runtime=runtime,
    )

    assert first is not None and first.whisper_language == "en"
    assert second is not None and second.whisper_language == "fr"


def test_read_audio_transcript_cache_is_window_independent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transcript replay is independent of SQL output window_s: complete native window results
    under source digest and output/policy identity can be rebucketed without repeating inference."""
    wav = tmp_path / "tone.wav"
    _write_tone_wav(wav, seconds=12)
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    model = tmp_path / "dummy-model.bin"
    model.write_bytes(b"stable fake whisper artifact")
    runtime = _local_transcription_runtime(model, use_gpu=False)
    fake = _CountingTranscribe([(0.5, 2.0, "one"), (7.0, 8.0, "two")])
    _stub_whisper(monkeypatch, fake)

    from chowder.arrow._producer.media_cache import SourceDigest

    sources = []
    initialize = SourceDigest.__init__

    def initialized(self: Any, *args: Any, **kwargs: Any) -> None:
        initialize(self, *args, **kwargs)
        sources.append(self)

    monkeypatch.setattr(SourceDigest, "__init__", initialized)

    cold = _transcript_texts(f"SELECT transcript FROM read_audio('{wav}', 5)", runtime)
    assert len(sources) == 1, "Local cache layers must share one hash observer"
    sources.clear()
    assert fake.calls == 1
    assert sorted(cold) == ["one", "two"], cold
    # Different window → a cache HIT that must still SERVE the segments (re-bucketed), not just skip
    # whisper: assert the warm read's non-zero output, so a re-bucketing drop can't pass silently.
    warm = _transcript_texts(f"SELECT transcript FROM read_audio('{wav}', 1)", runtime)
    assert len(sources) == 1 and sources[0].native_state.verified() is not None
    assert fake.calls == 1, "a different window_s reuses the cached raw segments (no re-transcribe)"
    assert sorted(warm) == ["one", "two"], warm
    monkeypatch.setattr(
        media_stream, "source_batches", lambda *_a, **_kw: pytest.fail("complete-result decode")
    )
    assert sorted(_transcript_texts(f"SELECT transcript FROM read_audio('{wav}', 1)", runtime)) == [
        "one",
        "two",
    ]


@pytest.mark.parametrize("current_output", ["primary", None])
@pytest.mark.parametrize("kind", ["audio", "video"])
def test_rebucketed_fallback_transcript_keeps_its_output_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, current_output: str | None, kind: str
) -> None:
    from chowder.whisper.planning import WhisperRuntimeState

    if kind == "audio":
        source = tmp_path / "tone.wav"
        _write_tone_wav(source, seconds=12)
        function = "read_audio"
    else:
        from tests.engine.test_read_videos import _write_mp4

        source = tmp_path / "tone.mp4"
        _write_mp4(source, seconds=12, with_audio=True)
        function = "read_videos"
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    model = tmp_path / "dummy-model.bin"
    model.write_bytes(b"stable fake whisper artifact")
    runtime = _local_transcription_runtime(model, use_gpu=False)
    fake = _CountingTranscribe([(0.5, 2.0, "fallback speech")])
    _stub_whisper(monkeypatch, fake)
    effective: str | None = "fallback"
    allowed = ("primary", "fallback")
    monkeypatch.setattr(WhisperRuntimeState, "output_identity", lambda *_: effective)
    monkeypatch.setattr(WhisperRuntimeState, "cache_candidate_identities", lambda *_: allowed)

    cold_sql = f"SELECT transcript FROM {function}('{source}', 5)"
    changed_sql = f"SELECT transcript FROM {function}('{source}', 1)"
    assert _transcript_texts(cold_sql, runtime) == ["fallback speech"]
    assert fake.calls == 1

    # A fresh runtime may select the primary, or have no execution receipt yet.
    # Neither changes the provenance of the historical fallback being replayed.
    effective = current_output
    assert _transcript_texts(changed_sql, runtime) == ["fallback speech"]
    assert fake.calls == 1
    produced = []
    source_batches = media_stream.source_batches

    def produce(*args: Any, **kwargs: Any) -> Any:
        produced.append(True)
        return source_batches(*args, **kwargs)

    with monkeypatch.context() as warm:
        warm.setattr(media_stream, "source_batches", produce)
        assert _transcript_texts(changed_sql, runtime) == ["fallback speech"]
        assert not produced, "the re-bucketed result must be reusable without decode"

    # With fallback disallowed, neither cache layer may return its historical text.
    allowed = ("primary",)
    effective = "primary"
    fake._segments = [(0.5, 2.0, "primary speech")]
    assert _transcript_texts(changed_sql, runtime) == ["primary speech"]
    assert fake.calls == 2


def test_read_audio_remote_count_probe_reads_header_not_whole(tmp_path: Path) -> None:
    """The internal remote count(*) probe counts
    windows
    from the DURATION HEADER over the blob's seekable ``open_handle`` — it returns
    ``ceil(duration/window_s)`` and NEVER downloads the whole recording (the ``read`` path). This is
    what lets ``count(*)`` over a big remote audio corpus read only headers. Runs the feed on a
    worker thread (the lister's block_on is illegal on the tokio poll thread)."""
    wav = tmp_path / "a.wav"
    _write_tone_wav(wav, seconds=12)
    payload = wav.read_bytes()
    readers: list[CountingReader] = []

    def _handle() -> io.RawIOBase:
        r = CountingReader(payload)
        readers.append(r)
        return r

    def _read() -> bytes:
        raise AssertionError("the count probe must not download the whole recording")

    blob = BlobSource("s3://b/a.wav", read=_read, open_handle=_handle)
    probe = _remote_count_probe("audio", lambda: [blob], window_s=5)
    assert probe() == 3, "ceil(12/5) = 3 windows counted from the header"
    total = sum(r.bytes_read for r in readers)
    assert 0 < total < len(payload), f"read {total} of {len(payload)} B — the header, not the whole"


def _distinct_speech_clips(dir_: Path, n: int) -> None:
    """`n` DISTINCT speech WAVs (the JFK clip + i·0.1s leading silence → distinct content hash, so
    each really transcribes rather than hitting the cache)."""
    with wave.open(str(_jfk_wav()), "rb") as source:
        assert (source.getnchannels(), source.getsampwidth(), source.getframerate()) == (
            1,
            2,
            16000,
        )
        body = source.readframes(source.getnframes())
    for i in range(n):
        with wave.open(str(dir_ / f"clip_{i}.wav"), "wb") as output:
            output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            output.writeframes(bytes(int(0.1 * i * 16000) * 2) + body)


def test_distinct_speech_fixture_preserves_pcm_and_adds_only_silence(tmp_path, monkeypatch):
    original = tmp_path / "original.wav"
    _write_tone_wav(original, seconds=0.25)
    monkeypatch.setitem(_distinct_speech_clips.__globals__, "_jfk_wav", lambda: original)
    with wave.open(str(original), "rb") as source:
        body = source.readframes(source.getnframes())
    _distinct_speech_clips(tmp_path, 3)
    for index in range(3):
        with wave.open(str(tmp_path / f"clip_{index}.wav"), "rb") as source:
            assert (source.getnchannels(), source.getsampwidth(), source.getframerate()) == (
                1,
                2,
                16000,
            )
            assert source.readframes(source.getnframes()) == bytes(index * 3200) + body


@_needs_model
def test_native_complete_source_cache_replays_across_engine_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real upstream-backed Local output persists without a second decode/session."""
    query = f"SELECT * FROM read_audio('{_jfk_wav()}', 5)"
    runtime = _local_transcription_runtime(_required_whisper_model(), use_gpu=False)
    cache_dir = str(tmp_path / "cache")
    with chowder.Engine(cache_dir=cache_dir, local_runtime=runtime, progress=False) as engine:
        cold = engine.sql(query).to_arrow_table()
        assert engine.status()["cache"]["kinds"]["media"]["entries"] == 1
    text = " ".join(s["text"] for row in cold["transcript"].to_pylist() for s in row)
    assert "country" in text.lower()

    def no_decode(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("complete-source replay must not decode or create a native session")

    monkeypatch.setattr(media_stream, "source_batches", no_decode)
    with chowder.Engine(cache_dir=cache_dir, local_runtime=runtime, progress=False) as engine:
        assert engine.sql(query).to_arrow_table().equals(cold)


@_needs_model
def test_transcribe_concurrency_is_deterministic(tmp_path: Path) -> None:
    """Real whisper over several files gives IDENTICAL transcript rows at concurrency 1 and 4 — the
    concurrent decode+transcribe changes throughput, never the result (ordered consumer)."""
    clips = tmp_path / "clips"
    clips.mkdir()
    _distinct_speech_clips(clips, 4)
    model = _required_whisper_model()

    def _rows(k: int) -> list[tuple[str, str]]:
        cache = tmp_path / f"cache_{k}"  # cold cache each run → whisper actually runs
        q = f"SELECT source, UNNEST(transcript) AS s FROM read_audio('{clips}/*.wav')"
        with chowder.Engine(
            cache_dir=str(cache),
            local_runtime=_local_transcription_runtime(model, use_gpu=False),
            reader_config=chowder.ReaderConfig(source_concurrency=k),
        ) as engine:
            tbl = engine.sql(q).to_arrow_table()
        srcs = tbl.column("source").to_pylist()
        segs = tbl.column("s").to_pylist()
        # SQL without ORDER BY has no cross-source order. Normalize that only:
        # stable sorting by source preserves each source's native segment order.
        return sorted(
            [(Path(src).name, seg["text"]) for src, seg in zip(srcs, segs, strict=True)],
            key=lambda item: item[0],
        )

    serial = _rows(1)
    assert serial, "the speech clips produced transcript rows"
    assert _rows(4) == serial, "concurrency must not change the result"


@_needs_model
def test_transcribe_concurrency_respects_limit(tmp_path: Path) -> None:
    """A LIMIT still returns EXACTLY the quota under concurrency (over-compute is internal, output
    is exact) — the shared accumulator enforces it in the serial consumer."""
    clips = tmp_path / "clips"
    clips.mkdir()
    _distinct_speech_clips(clips, 4)
    with chowder.Engine(
        cache_dir=str(tmp_path / "cache"),
        local_runtime=_local_transcription_runtime(_required_whisper_model(), use_gpu=False),
        reader_config=chowder.ReaderConfig(source_concurrency=4),
    ) as engine:
        n = (
            engine.sql(f"SELECT transcript FROM read_audio('{clips}/*.wav') LIMIT 2")
            .to_arrow_table()
            .num_rows
        )
    assert n == 2


def test_read_audio_decode_failure_publishes_null_transcript_and_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An audio decode failure keeps every window row (``count(*)`` stays exact) but publishes
    ``transcript = NULL`` with the reason in ``metadata.error`` — distinct from a silent window's
    ``[]`` with a NULL error. The message uses the one ``<step>: <ExceptionType>: <message>``
    form shared with ``read_documents``."""
    wav = tmp_path / "a.wav"
    _write_tone_wav(wav, seconds=3)

    def _boom(*_args: object) -> object:
        yield from ()  # Match the decoder's lazy failure on iteration, not construction.
        raise media_stream.AudioDecodeError(
            "transcribe: InvalidDataError: synthetic decode failure"
        )

    monkeypatch.setattr(media_stream.NativeMediaSource, "blocks", _boom)
    monkeypatch.setattr(media_stream, "local_transcriber", lambda *_: lambda pcm: [])
    with pytest.warns(RuntimeWarning, match="synthetic decode failure"):
        rows = pa.Table.from_batches(
            list(
                producer.iter_audio_batches(
                    str(wav), columns=["window_number", "transcript", "metadata"], window_s=1
                )
            )
        ).to_pylist()
    assert [r["window_number"] for r in rows] == [1, 2, 3]
    assert all(r["transcript"] is None for r in rows), "a failed transcript is NULL, not []"
    assert all(
        r["metadata"]["error"] == "transcribe: InvalidDataError: synthetic decode failure"
        for r in rows
    )


def test_read_audio_silent_window_is_empty_with_null_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other half of the contract: when transcription ran and found no speech (the
    transcriber's ``[]`` outcome), every window is ``[]`` with a NULL error — so
    ``WHERE transcript = [] AND metadata['error'] IS NULL`` is the "genuinely silent" idiom."""
    wav = tmp_path / "a.wav"
    _write_tone_wav(wav, seconds=2)
    monkeypatch.setattr(media_stream, "local_transcriber", lambda *_: lambda pcm: [])
    batches = producer.iter_audio_batches(
        str(wav), columns=["window_number", "transcript", "metadata"], window_s=1
    )
    rows = pa.Table.from_batches(list(batches)).to_pylist()
    assert [r["window_number"] for r in rows] == [1, 2]
    assert all(r["transcript"] == [] for r in rows)
    assert all(r["metadata"]["error"] is None for r in rows)


def test_read_audio_metadata_projection_reports_no_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``metadata.error`` is NULL iff every PROJECTED payload was produced: asking for ``metadata``
    without ``transcript`` runs no transcription and reports no error."""
    wav = tmp_path / "a.wav"
    _write_tone_wav(wav, seconds=2)
    monkeypatch.setattr(
        media_stream,
        "local_transcriber",
        lambda *_a, **_kw: pytest.fail("a metadata-only projection must not transcribe"),
    )
    rows = pa.Table.from_batches(
        list(
            producer.iter_audio_batches(str(wav), columns=["window_number", "metadata"], window_s=1)
        )
    ).to_pylist()
    assert [r["window_number"] for r in rows] == [1, 2]
    assert all(r["metadata"]["error"] is None for r in rows)
