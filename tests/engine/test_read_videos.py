"""``read_videos('glob'[, window_s])`` — sampled video windows.

End-to-end over the local engine: each window yields a JPEG row of ``VIDEO_SCHEMA``
(``window_number``/``frame_timestamp_s`` locate it), it
composes in SQL like any table, projects + LIMIT-short-circuits, and routes from a bare
``FROM '.../*.mp4'``
path. Plus the mandatory unconsumed→abandoned→GC lifecycle guard for the video source generator.

Videos are synthesized with the FFmpeg CLI — tiny MPEG-4 clips, with no Python decoder."""

from __future__ import annotations

import gc
import http.server
import io
import json
import os
import re
import threading
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import chowder
import pyarrow as pa
import pytest
from chowder._progress import ProgressSink
from chowder.arrow._producer import media as producer
from chowder.arrow._producer.image import _build_image_batch
from chowder.arrow._producer.media._decode import _window_count
from chowder.arrow._producer.shared import BlobSource, _expand_source_glob
from chowder.arrow.image_schema import TRANSCRIPT_SEGMENT_TYPE, VIDEO_SCHEMA
from chowder.reader_config import ReaderConfig

from tests._media_fixtures import ffmpeg
from tests._media_fixtures import write_video as _write_mp4
from tests._media_guards import forbid_pyav
from tests._progress_stubs import recording_reporter
from tests.engine._range_reader import CountingReader

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_JFK_URL = "https://github.com/ggml-org/whisper.cpp/raw/master/samples/jfk.wav"
_HF_VIDEO_E2E = "hf://buckets/chowderai/test-videos/youtube_XEorvtt7bXs.mp4"


@pytest.fixture(autouse=True)
def native_media_only(monkeypatch):
    forbid_pyav(monkeypatch)


def _observe_native_readers(monkeypatch):
    """Observe real native rows/options/lifetimes without substituting decoding."""
    from chowder.arrow._producer import media_stream

    factory = media_stream.native_source_for_handle
    opened = []

    class Reader:
        def __init__(self, inner, options):
            self.inner, self.options = inner, options
            self.encoded = 0
            self.closed = False

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def __iter__(self):
            return self

        def __next__(self):
            row = next(self.inner)
            self.encoded += bool(row[0])
            return row

        def close(self):
            self.inner.close()
            self.closed = True

    class Source:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def open_video(self, *args, **kwargs):
            reader = Reader(self.inner.open_video(*args, **kwargs), kwargs)
            opened.append(reader)
            return reader

    def observed(*args, **kwargs):
        source, fd = factory(*args, **kwargs)
        return (Source(source) if source is not None else None), fd

    monkeypatch.setattr(media_stream, "native_source_for_handle", observed)
    return opened


def _whisper_model() -> str | None:
    """The whisper model path if the test-only gate points at an existing file, else ``None``
    (the end-to-end transcription test then skips, like the HF_TOKEN-gated tests)."""
    p = os.environ.get("CHOWDER_TEST_WHISPER_MODEL")
    return p if p and Path(p).exists() else None


_needs_model = pytest.mark.skipif(
    _whisper_model() is None,
    reason="set CHOWDER_TEST_WHISPER_MODEL to a whisper ggml model to run the transcription test",
)


def _required_whisper_model() -> str:
    model = _whisper_model()
    assert model is not None
    return model


def _local_transcription_runtime(
    model: str | Path, *, use_gpu: bool | None = None
) -> chowder.LocalRuntimeConfig:
    return chowder.LocalRuntimeConfig(
        transcription=chowder.LocalTranscriptionConfig(
            model=str(model),
            whisper_cpp=chowder.WhisperCppConfig(use_gpu=use_gpu),
        )
    )


def _whisper_state(model: str | Path, *, use_gpu: bool | None = None) -> Any:
    from chowder.whisper.planning import WhisperRuntimeState

    return WhisperRuntimeState(_local_transcription_runtime(model, use_gpu=use_gpu).transcription)


_needs_hf_network = pytest.mark.skipif(
    not os.environ.get("CHOWDER_TEST_HF_NETWORK"),
    reason="set CHOWDER_TEST_HF_NETWORK=1 to run the private-Hub video E2E test",
)


def _write_speech_mp4(path: Path) -> None:
    """Synthesize an mp4 = synthetic video + PUBLIC-DOMAIN JFK speech audio (aac), so whisper
    transcribes a KNOWN phrase deterministically. Fetches + caches ``jfk.wav`` (gitignored); an
    ordinary offline run skips, while an expected-audio CI run fails closed."""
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
    ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=48x32:r=5:d=11",
            "-i",
            str(jfk),
            "-c:v",
            "mpeg4",
            "-threads",
            "1",
            "-c:a",
            "aac",
            "-ar",
            "16000",
            "-ac",
            "2",
            str(path),
        ]
    )


def test_read_videos_progress_is_video_grained_with_frame_and_duration_work(
    tmp_path: Path,
) -> None:
    _write_mp4(tmp_path / "a.mp4", seconds=3)
    _write_mp4(tmp_path / "b.mp4", seconds=3)
    reporter, events = recording_reporter()

    batches = list(
        producer.iter_video_batches(
            f"{tmp_path}/*.mp4",
            window_s=2,
            columns=["source", "window_number", "duration_s"],
            progress=reporter,
        )
    )
    reporter.close()

    rows = sum(batch.num_rows for batch in batches)
    updates = [e for e in events if e.kind == "read" and e.event == "updated"]
    final = updates[-1]
    assert final.label == "Read videos"
    assert final.phase_id == "source.read.video"
    assert final.unit == "video"
    assert final.completed == final.total == 2
    assert final.metrics["frames"] == final.metrics["rows_read"] == rows
    assert 5.0 <= float(final.metrics["media_seconds"]) <= 7.0


def test_read_videos_remote_progress_settles_manifest_filtered_video(tmp_path: Path) -> None:
    path = tmp_path / "a.mp4"
    _write_mp4(path, seconds=3)
    reporter, events = recording_reporter()

    batches = list(
        producer.iter_video_batches_from_blobs(
            [BlobSource.eager("s3://bucket/a.mp4", path.read_bytes())],
            window_s=2,
            columns=["source"],
            filters=[("duration_s", ">", 100.0)],
            progress=reporter,
            _reader_config=ReaderConfig(source_concurrency=1),
        )
    )
    reporter.close()

    assert batches == []
    final = [e for e in events if e.kind == "read" and e.event == "updated"][-1]
    assert final.label == "Read videos" and final.unit == "video"
    assert final.phase_id == "source.read.video"
    assert final.completed == 1 and final.total is None
    assert final.metrics["filtered_sources"] == 1
    assert final.metrics.get("frames", 0) == 0


@pytest.mark.parametrize("verified", [False, True])
def test_read_videos_remote_progress_reports_warm_transcript_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verified: bool
) -> None:
    """Only a version-validated blob reports a durable transcript cache hit."""
    from tests.engine.test_read_audio import _stub_whisper

    path = tmp_path / "clip.mp4"
    _write_mp4(path, seconds=2, with_audio=True)
    payload = path.read_bytes()
    model = tmp_path / "dummy-model.bin"
    model.write_bytes(b"stable fake whisper artifact")
    whisper_runtime = _whisper_state(model, use_gpu=False)
    calls = 0

    def _transcribe(*_args: object, **_kwargs: object) -> list[tuple[float, float, str]]:
        nonlocal calls
        calls += 1
        return [(0.0, 1.0, "synthetic speech")]

    _stub_whisper(monkeypatch, _transcribe)
    cache_dir = tmp_path / "cache"

    def _read(progress: ProgressSink | None = None) -> list[object]:
        blob = (
            BlobSource(
                "s3://bucket/clip.mp4",
                read=lambda: pytest.fail("whole source read"),
                open_handle=lambda: path.open("rb"),
            )
            if verified
            else BlobSource.eager("hf://buckets/ns/clip.mp4", payload)
        )
        return list(
            producer.iter_video_batches_from_blobs(
                [blob],
                window_s=1,
                columns=["transcript"],
                cache_dir=cache_dir,
                progress=progress,
                _reader_config=ReaderConfig(source_concurrency=1),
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
    assert calls == (1 if verified else 2)
    assert final.metrics.get("cache_hits", 0) == int(verified)
    assert final.metrics["frames"] == final.metrics["rows_read"] == rows


@contextmanager
def _serve_range_file(
    path: Path, requests: list[tuple[str, str]] | None = None, *, target: str | None = None
) -> Iterator[str]:
    """Serve one test-owned file with the standard HTTP byte-range contract."""
    payload = path.read_bytes()
    target = target or f"/{path.name}"
    expected = urlsplit(target)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def _matches_file(self) -> bool:
            request = urlsplit(self.path)
            requested = unquote(request.path)
            if requests is not None:
                requests.append((self.command, requested))
            if requested == unquote(expected.path) and request.query == expected.query:
                return True
            self.send_error(404)
            return False

        def do_PROPFIND(self) -> None:
            if self._matches_file():
                self.send_error(405)

        def do_HEAD(self) -> None:
            if not self._matches_file():
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Last-Modified", self.date_time_string(path.stat().st_mtime))
            self.end_headers()

        def do_GET(self) -> None:
            if not self._matches_file():
                return
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
            if match is None:
                body = payload
                self.send_response(200)
            else:
                start = int(match.group(1))
                if start >= len(payload):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(payload)}")
                    self.end_headers()
                    return
                requested_end = int(match.group(2)) if match.group(2) else len(payload) - 1
                end = min(requested_end, len(payload) - 1)
                body = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}{target}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _write_torn_mp4(path: Path, *, with_audio: bool = False) -> None:
    """A truncated faststart MP4 — the standard partial-download shape: the header (moov, with the
    duration) intact, the stream tail gone, so the known grid outlives the decodable frames."""
    _write_mp4(path, seconds=6, src_fps=10, faststart=True, noise=True, with_audio=with_audio)
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * 0.5)])


def _count(engine: chowder.Engine, sql: str) -> int:
    return engine.sql(sql).to_arrow_table().to_pylist()[0]["n"]


def test_read_videos_local_nonzero_and_frame_fields(tmp_path: Path) -> None:
    """The core count test (a stage that extracts frames needs a NON-ZERO-count assertion) + the
    per-frame fields that make a video frame an addressable image."""
    _write_mp4(tmp_path / "clip.mp4", seconds=3, src_fps=10)
    with chowder.Engine() as engine:
        q = f"SELECT * FROM read_videos('{tmp_path}/*.mp4', 1) ORDER BY frame_timestamp_s"
        tbl = engine.sql(q).to_arrow_table()

    assert tbl.num_rows >= 2, "a 3s clip sampled at 1 fps yields multiple frames"
    assert tbl.schema.names == list(VIDEO_SCHEMA.names)
    rows = tbl.to_pylist()
    assert [r["window_number"] for r in rows] == list(range(1, len(rows) + 1))
    assert all(r["format"] == "jpeg" for r in rows), "frames are re-encoded to JPEG"
    assert all(r["image"][:2] == b"\xff\xd8" for r in rows), "JPEG SOI magic in the bytes"
    assert all(r["source"].endswith("clip.mp4") for r in rows)
    assert all((r["width"], r["height"]) == (64, 48) for r in rows)
    ts = [r["frame_timestamp_s"] for r in rows]
    assert ts == sorted(ts) and ts[0] < 0.5, "timestamps increase, first frame near t=0"
    assert all(r["window_count"] == rows[0]["window_count"] for r in rows)


def test_read_videos_image_content_id_is_per_frame(tmp_path: Path) -> None:
    """``image_content_id`` identifies the representative encoded image, not the whole video.

    A truncated clip's backfilled placeholder frames carry a NULL id, so uniqueness is scoped
    to cleanly decoded frames, asserted here via ``metadata['error'] IS NULL``.
    """
    mp4 = tmp_path / "clip.mp4"
    _write_mp4(mp4, seconds=3, src_fps=10)
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                "SELECT source, image_content_id, window_number, metadata "
                f"FROM read_videos('{mp4}', 1)"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert len(rows) >= 2
    assert all(r["metadata"]["error"] is None for r in rows), "the synthetic clip decodes cleanly"
    image_content_ids = {r["image_content_id"] for r in rows}
    assert {r["source"] for r in rows} == {str(mp4)}
    assert len(image_content_ids) == len(rows), (
        "image_content_id is per-DECODED-frame — distinct per row"
    )


def test_read_videos_remote_seek_uses_handle_not_whole_read(tmp_path: Path) -> None:
    """A frame/metadata read over the remote blob feed takes the STREAMING path: it seek-samples
    over the blob's seekable ``open_handle`` and NEVER calls ``read`` (the whole-file download). The
    gate is projection — no ``transcript`` here."""
    mp4 = tmp_path / "clip.mp4"
    _write_mp4(mp4, seconds=4, src_fps=10)
    payload = mp4.read_bytes()
    used = {"read": False, "handle": False}

    def _read() -> bytes:
        used["read"] = True
        return payload

    def _handle() -> io.RawIOBase:
        used["handle"] = True
        return CountingReader(payload)

    blob = BlobSource("s3://b/clip.mp4", read=_read, open_handle=_handle)
    batches = list(
        producer.iter_video_batches_from_blobs(
            [blob], window_s=1, columns=["window_number", "frame_timestamp_s"]
        )
    )
    rows = [r for b in batches for r in b.to_pylist()]
    assert rows, "frames stream from the seekable handle"
    assert used["handle"] and not used["read"], "streamed via open_handle, never downloaded whole"


def test_read_videos_remote_seek_reads_fraction_under_limit(tmp_path: Path) -> None:
    """The headline streaming win: ``SELECT image … LIMIT 1`` over a remote video seek-samples and
    so fetches only a FRACTION of the file through its handle — never the whole download."""
    mp4 = tmp_path / "clip.mp4"
    # faststart (moov at the front) + noisy frames (a large mdat) → header ≪ whole, the real shape
    # of a streamable video; otherwise probing must seek to the trailer.
    # Exceed the native bounded input buffer; tiny files legitimately fit in one read.
    _write_mp4(mp4, seconds=10, src_fps=10, width=256, height=192, faststart=True, noise=True)
    payload = mp4.read_bytes()
    readers: list[CountingReader] = []

    def _handle() -> io.RawIOBase:
        r = CountingReader(payload)
        readers.append(r)
        return r

    def _read() -> bytes:
        raise AssertionError("LIMIT-bounded seek path must not download the whole file")

    blob = BlobSource("s3://b/clip.mp4", read=_read, open_handle=_handle)
    batches = list(
        producer.iter_video_batches_from_blobs(
            [blob],
            window_s=1,
            columns=["image"],
            limit=1,
        )
    )
    rows = [r for b in batches for r in b.to_pylist()]
    assert len(rows) == 1 and rows[0]["image"], "one decoded frame returned"
    total = sum(r.bytes_read for r in readers)
    assert 0 < total < len(payload), f"read {total} of {len(payload)} B — a fraction, not the whole"


@pytest.mark.parametrize("prefetch, delayed_delivery", [(1, False), (2, False), (2, True)])
def test_read_videos_parallel_quota_stop_does_not_claim_natural_exhaustion(
    tmp_path: Path, monkeypatch, prefetch: int, delayed_delivery: bool
) -> None:
    """A per-file quota can stop every worker without exhausting the files' remaining rows."""
    mp4 = tmp_path / "clip.mp4"
    _write_mp4(mp4, seconds=3, src_fps=5, faststart=True)
    payload = mp4.read_bytes()
    blobs = [
        BlobSource.eager("s3://b/a.mp4", payload),
        BlobSource.eager("s3://b/b.mp4", payload),
    ]
    reporter, events = recording_reporter()
    if delayed_delivery:
        # Force the valid schedule where both per-file quotas settle before the
        # consumer receives its first row. Source progress counts settled work,
        # not the rows that survive the downstream LIMIT.
        from chowder.arrow._producer import shared

        settled = threading.Event()
        original_settle = shared._SourceProgress.settle
        original_stream = shared._parallel_source_stream

        def observe_settle(progress, *args, **kwargs):
            original_settle(progress, *args, **kwargs)
            if progress.settled == len(blobs):
                settled.set()

        def delay_first_delivery(*args, **kwargs):
            with closing(original_stream(*args, **kwargs)) as stream:
                first = next(stream)
                assert settled.wait(5), "prefetch did not settle its bounded queued work"
                yield first
                yield from stream

        monkeypatch.setattr(shared._SourceProgress, "settle", observe_settle)
        monkeypatch.setattr(shared, "_parallel_source_stream", delay_first_delivery)

    batches = list(
        producer.iter_video_batches_from_blobs(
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
    assert finished[0].total is None
    assert 1 <= finished[0].completed <= len(blobs)
    if delayed_delivery:
        assert finished[0].completed == len(blobs)
    elif prefetch == 1:
        assert finished[0].completed == 1


def test_read_videos_parallel_limit_above_corpus_still_finishes_naturally(
    tmp_path: Path,
) -> None:
    """A pushed limit alone does not forfeit early finish when no worker reaches its quota."""
    mp4 = tmp_path / "clip.mp4"
    _write_mp4(mp4, seconds=3, src_fps=5, faststart=True)
    payload = mp4.read_bytes()
    reporter, events = recording_reporter()

    batches = list(
        producer.iter_video_batches_from_blobs(
            [
                BlobSource.eager("s3://b/a.mp4", payload),
                BlobSource.eager("s3://b/b.mp4", payload),
            ],
            window_s=1,
            columns=["window_number"],
            limit=10,
            progress=reporter,
            _reader_config=ReaderConfig(source_concurrency=2),
        )
    )

    assert sum(batch.num_rows for batch in batches) == 6
    finished = [event for event in events if event.kind == "read" and event.event == "finished"]
    assert len(finished) == 1
    assert finished[0].completed == 2
    assert finished[0].termination_reason == "completed"


def test_read_videos_sql_limit_inside_one_source_uses_physical_termination(
    tmp_path: Path, capsys
) -> None:
    path = tmp_path / "clip.mp4"
    _write_mp4(path, seconds=3, src_fps=5, faststart=True)

    with chowder.Engine(progress="json") as engine:
        table = engine.sql(
            f"SELECT window_number FROM read_videos('{path}', 1) LIMIT 1"
        ).to_arrow_table()
        assert table.num_rows == 1

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    final = [
        event
        for event in events
        if event.get("phase_id") == "source.read.video" and event["event"] == "finished"
    ][-1]
    assert final["completed"] == final["total"] == 1
    assert final["termination_reason"] == "limit_reached"


def test_read_videos_native_s3_seek_streams(moto_s3: Any, tmp_path: Path) -> None:
    """End-to-end over a REAL (moto) S3 server: ``read_videos('s3://…')`` seek-samples over
    ``_ObjectStoreReader`` (the Rust ``RemoteSource`` range GETs), decoding frames off the wire —
    the whole streaming stack, not a fake handle. Frame + metadata projections both work over s3."""
    s3, _s3fs = moto_s3
    mp4 = tmp_path / "clip.mp4"
    _write_mp4(mp4, seconds=4, src_fps=10, faststart=True, noise=True)
    s3.put_object(Bucket="docs", Key="vids/clip.mp4", Body=mp4.read_bytes())
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                "SELECT window_number, frame_timestamp_s "
                "FROM read_videos('s3://docs/vids/clip.mp4', 1) ORDER BY window_number"
            )
            .to_arrow_table()
            .to_pylist()
        )
        assert len(rows) >= 3, "a 4s clip at window_s=1 yields several frames"
        assert [r["window_number"] for r in rows] == list(range(1, len(rows) + 1))
        one = (
            engine.sql("SELECT image FROM read_videos('s3://docs/vids/clip.mp4', 1) LIMIT 1")
            .to_arrow_table()
            .to_pylist()
        )
        assert one and one[0]["image"][:2] == b"\xff\xd8", "JPEG frame decoded over the s3 wire"


@_needs_hf_network
def test_read_videos_private_hf_range_e2e() -> None:
    """Real network/auth/range/decode path over a Chowder-owned CC BY MP4 fixture.

    The 9.4 MB source exercises authenticated Hub resolution and the remote seek/decode path while
    ``LIMIT 2`` keeps the required E2E bounded. Dedicated hermetic tests separately account for
    bytes read and prove the remote path does not download the whole file. The larger videos in the
    same bucket remain available for heavier manual range-read tests.
    """
    if not os.environ.get("HF_TOKEN"):
        pytest.fail("CHOWDER_TEST_HF_NETWORK=1 requires HF_TOKEN for the private test bucket")

    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                "SELECT source, format, width, height, window_number, window_count, image "
                f"FROM read_videos('{_HF_VIDEO_E2E}', 1) LIMIT 2"
            )
            .to_arrow_table()
            .to_pylist()
        )

    assert len(rows) == 2
    assert all(row["source"] == _HF_VIDEO_E2E for row in rows)
    assert [row["window_number"] for row in rows] == [1, 2]
    assert all(row["window_count"] >= 2 for row in rows)
    assert all(row["format"] == "jpeg" for row in rows)
    assert all((row["width"], row["height"]) == (1920, 1080) for row in rows)
    assert all(row["image"][:2] == b"\xff\xd8" for row in rows)


def test_read_videos_direct_http_range_e2e(tmp_path: Path) -> None:
    """A stable direct MP4 URL remains a first-class video file source.

    This is deliberately ``read_videos``, not page-URL acquisition: the URL identifies a concrete
    media object with a recognized extension, and the object-store transport reads it by range.
    """
    video = tmp_path / "direct.mp4"
    _write_mp4(video, seconds=4, src_fps=10, faststart=True, noise=True)
    with _serve_range_file(video) as url, chowder.Engine() as engine:
        rows = (
            engine.sql(f"SELECT source, format, image FROM read_videos('{url}', 1) LIMIT 2")
            .to_arrow_table()
            .to_pylist()
        )

    assert len(rows) == 2
    assert all(row["source"] == url for row in rows)
    assert all(row["format"] == "jpeg" for row in rows)
    assert all(row["image"][:2] == b"\xff\xd8" for row in rows)


def test_read_videos_window_s_controls_sampling(tmp_path: Path) -> None:
    """A SMALLER window samples more frames (one frame per window); window_s=1 tracks the clip's
    duration in seconds."""
    _write_mp4(tmp_path / "clip.mp4", seconds=4, src_fps=12)
    with chowder.Engine() as engine:
        n1 = _count(engine, f"SELECT count(*) AS n FROM read_videos('{tmp_path}/*.mp4', 1)")
        n2 = _count(engine, f"SELECT count(*) AS n FROM read_videos('{tmp_path}/*.mp4', 2)")
    assert n1 > n2, "1s windows sample more frames than 2s windows"
    assert abs(n1 - 4) <= 1, "≈1 frame/sec (window_s=1) over a 4s clip"


def test_read_videos_projection_omits_image(tmp_path: Path) -> None:
    _write_mp4(tmp_path / "clip.mp4", seconds=2, src_fps=10)
    with chowder.Engine() as engine:
        q = f"SELECT window_number, frame_timestamp_s FROM read_videos('{tmp_path}/*.mp4', 1)"
        tbl = engine.sql(q).to_arrow_table()
    assert tbl.schema.names == ["window_number", "frame_timestamp_s"]
    assert tbl.num_rows >= 1


def test_read_videos_limit_short_circuits(tmp_path: Path) -> None:
    _write_mp4(tmp_path / "clip.mp4", seconds=10, src_fps=10)
    with chowder.Engine() as engine:
        q = f"SELECT window_number FROM read_videos('{tmp_path}/*.mp4', 1) LIMIT 3"
        tbl = engine.sql(q).to_arrow_table()
    assert tbl.num_rows == 3


def test_read_videos_bare_path_uses_default_window(tmp_path: Path) -> None:
    """`SELECT * FROM '.../*.mp4'` routes to read_videos by extension at the default 5s window."""
    _write_mp4(tmp_path / "clip.mp4", seconds=12, src_fps=10)
    with chowder.Engine() as engine:
        bare = _count(engine, f"SELECT count(*) AS n FROM '{tmp_path}/*.mp4'")
        fn = _count(engine, f"SELECT count(*) AS n FROM read_videos('{tmp_path}/*.mp4', 5)")
    assert bare == fn and bare >= 2, "bare path uses the default window_s=5 (12s → 3 frames)"


def test_read_videos_composes_in_aggregation(tmp_path: Path) -> None:
    _write_mp4(tmp_path / "a.mp4", seconds=2, src_fps=10)
    _write_mp4(tmp_path / "b.mp4", seconds=2, src_fps=10)
    with chowder.Engine() as engine:
        q = (
            f"SELECT source, count(*) AS n FROM read_videos('{tmp_path}/*.mp4', 1) "
            f"GROUP BY source ORDER BY source"
        )
        rows = engine.sql(q).to_arrow_table().to_pylist()
    assert len(rows) == 2 and all(r["n"] >= 1 for r in rows)


def test_engine_read_videos_method(tmp_path: Path) -> None:
    _write_mp4(tmp_path / "clip.mp4", seconds=2, src_fps=10)
    with chowder.Engine() as engine:
        tbl = engine.read_videos(f"{tmp_path}/*.mp4", window_s=1).to_arrow_table()
    assert tbl.num_rows >= 1
    assert tbl.schema.names == list(VIDEO_SCHEMA.names)


def test_read_videos_bad_window_s_raises(tmp_path: Path) -> None:
    _write_mp4(tmp_path / "clip.mp4", seconds=1, src_fps=10)
    with chowder.Engine() as engine, pytest.raises(Exception, match="window_s must be positive"):
        engine.sql(f"SELECT * FROM read_videos('{tmp_path}/*.mp4', 0)").to_arrow_table()


def test_read_videos_bad_window_s_raises_for_empty_glob(tmp_path: Path) -> None:
    with chowder.Engine() as engine, pytest.raises(Exception, match="window_s must be positive"):
        engine.sql(f"SELECT * FROM read_videos('{tmp_path}/*.mp4', 0)").to_arrow_table()


def test_read_videos_no_match_is_empty(tmp_path: Path) -> None:
    with chowder.Engine() as engine, pytest.warns(RuntimeWarning, match="matched no files"):
        tbl = engine.sql(f"SELECT * FROM read_videos('{tmp_path}/*.mp4', 1)").to_arrow_table()
    assert tbl.num_rows == 0
    assert tbl.schema.names == list(VIDEO_SCHEMA.names)


def test_read_videos_abandoned_reader_survives_gc(tmp_path: Path) -> None:
    """Mandatory lifecycle guard: a partially consumed read_videos scan abandoned to cyclic GC must
    tear
    down its worker thread + source generator safely — no crash, and the engine keeps working. Uses
    a clip long enough that 1 fps yields > IMAGE_MAX_BATCH_ROWS frames (multi-batch, suspended)."""
    _write_mp4(tmp_path / "clip.mp4", seconds=40, src_fps=5)  # ~40 frames at 1 fps → 2+ batches
    with chowder.Engine() as engine:
        res = engine.sql(f"SELECT * FROM read_videos('{tmp_path}/*.mp4', 1)")
        reader = pa.RecordBatchReader.from_stream(res)  # C-stream: no drain wrapper
        reader.read_next_batch()
        del reader, res
        gc.collect()
        again = _count(engine, f"SELECT count(*) AS n FROM read_videos('{tmp_path}/*.mp4', 1)")
    assert again >= 30, "the engine still reads after the abandoned scan was collected"


# The duration probe and scan must agree on ceil(duration/window_s) rows,
# including placeholders for grid points without decodable frames.


def test_window_count_formula() -> None:
    """The shared grid-count formula ceil(duration / window_s) — the ONE definition the count probe
    and both producers (video frames, audio windows) call, so the row count and the advertised count
    can't diverge. The epsilon keeps an exact multiple robust to float noise."""
    assert _window_count(3.0, 1) == 3
    assert _window_count(10.0, 5) == 2
    assert _window_count(3.0, 5) == 1
    assert _window_count(0.0, 5) == 0
    assert _window_count(2.5, 1) == 3  # ceil — the 0.5s tail still gets a window
    assert _window_count(9.9999999, 5) == 2, "float jitter below a multiple → 2, not 3"


def test_read_videos_count_star_exact_and_matches_scan(tmp_path: Path) -> None:
    """Soundness by construction: count(*) (the duration probe) == the real scanned row count == the
    per-video window_count manifest, all equal — because read_videos is TOTAL over its sampling
    grid, the probe can't over/under-count relative to what the scan emits."""
    _write_mp4(tmp_path / "a.mp4", seconds=3, src_fps=10)
    _write_mp4(tmp_path / "b.mp4", seconds=2, src_fps=12)
    with chowder.Engine() as engine:
        n = _count(engine, f"SELECT count(*) AS n FROM read_videos('{tmp_path}/*.mp4', 1)")
        rows = (
            engine.sql(f"SELECT source, window_count FROM read_videos('{tmp_path}/*.mp4', 1)")
            .to_arrow_table()
            .to_pylist()
        )
    assert n == len(rows), "count(*) equals the actual scanned row count"
    per_source = Counter(r["source"] for r in rows)
    for r in rows:
        assert per_source[r["source"]] == r["window_count"], "each clip emits window_count rows"
    assert n == 3 + 2, "3s + 2s at 1 fps → 3 + 2 frames"


def test_read_videos_count_star_uses_duration_probe_not_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """count(*) is answered by the header duration probe via CountStarProbeRule — the decode scan
    (iter_video_batches) never runs. Proven by exploding the scan if it executes."""
    _write_mp4(tmp_path / "a.mp4", seconds=3, src_fps=10)
    _write_mp4(tmp_path / "b.mp4", seconds=2, src_fps=10)

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("count(*) ran the decode scan instead of the duration probe")

    monkeypatch.setattr(producer, "iter_video_batches", _boom)
    with chowder.Engine() as engine:
        n = _count(engine, f"SELECT count(*) AS n FROM read_videos('{tmp_path}/*.mp4', 1)")
    assert n == 3 + 2, "3s + 2s at 1 fps, counted from the container header (no frame decode)"


def test_read_videos_select_star_does_not_trigger_duration_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The duration probe must NOT run while PLANNING a non-count query — the rule fires only on
    count(*). Checked via .explain() (plan, no exec) for SELECT * and LIMIT."""
    _write_mp4(tmp_path / "clip.mp4", seconds=2, src_fps=10)
    called: list[object] = []
    monkeypatch.setattr(producer, "count_video_frames", lambda *a, **k: called.append(a) or 0)
    with chowder.Engine() as engine:
        engine.sql(f"SELECT * FROM read_videos('{tmp_path}/*.mp4', 1)").explain()
        engine.sql(f"SELECT * FROM read_videos('{tmp_path}/*.mp4', 1) LIMIT 2").explain()
    assert called == [], "duration probe ran while planning a non-count query"


def test_count_video_frames_none_when_duration_unknown(tmp_path: Path) -> None:
    """A container with no readable duration can't be counted cheaply, so the probe returns None —
    and CountStarProbeRule then falls back to a real decode scan (never a wrong count).
    A PPM stream has no duration header; use real bytes rather than a PyAV-only stub."""
    (tmp_path / "clip.mp4").write_bytes(b"P6\n16 16\n255\n" + bytes(16 * 16 * 3))
    assert producer.count_video_frames(f"{tmp_path}/*.mp4", 1) is None


def test_read_videos_metadata_only_projection_never_decodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enumerate the grid from duration without decoding for a metadata-only projection.

    Observe native content options and emitted image payloads, not the retired PyAV loop.
    """
    _write_mp4(tmp_path / "a.mp4", seconds=3, src_fps=10)
    _write_mp4(tmp_path / "b.mp4", seconds=2, src_fps=12)

    readers = _observe_native_readers(monkeypatch)
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                "SELECT source, window_number, window_count "
                f"FROM read_videos('{tmp_path}/*.mp4', 1) "
                f"ORDER BY source, window_number"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert len(rows) == 3 + 2, "grid enumerated without decode"
    assert len(readers) == 2
    assert all(not reader.options["content"] for reader in readers)
    assert all(reader.encoded == 0 and reader.closed for reader in readers)
    per_source = Counter(r["source"] for r in rows)
    for r in rows:
        assert per_source[r["source"]] == r["window_count"], "each clip emits window_count rows"


def test_read_videos_metadata_only_matches_content_scan(tmp_path: Path) -> None:
    """The frames a metadata-only scan enumerates match, one-for-one, what a content scan emits —
    same (source, window_number, window_count) — so those columns are projection-independent."""
    _write_mp4(tmp_path / "clip.mp4", seconds=3, src_fps=10)
    fields = "source, window_number, window_count"
    glob = f"{tmp_path}/*.mp4"
    with chowder.Engine() as engine:
        meta = (
            engine.sql(f"SELECT {fields} FROM read_videos('{glob}', 1) ORDER BY window_number")
            .to_arrow_table()
            .to_pylist()
        )
        content = (
            engine.sql(
                f"SELECT {fields}, image FROM read_videos('{glob}', 1) ORDER BY window_number"
            )
            .to_arrow_table()
            .to_pylist()
        )
    key = lambda r: (r["source"], r["window_number"], r["window_count"])  # noqa: E731
    assert [key(r) for r in meta] == [key(r) for r in content]
    assert all(len(r["image"]) > 0 for r in content), "the content scan carries real JPEG bytes"


def test_read_videos_frame_timestamp_s_is_content_and_forces_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """frame_timestamp_s is the decoded frame's REAL presentation time, so it's a content column: a
    projection that includes it must decode (it can't come from the duration grid), unlike
    window_number. A decode counter proves the split."""
    _write_mp4(tmp_path / "clip.mp4", seconds=2, src_fps=10)
    readers = _observe_native_readers(monkeypatch)
    with chowder.Engine() as engine:
        engine.sql(
            f"SELECT window_number, window_count FROM read_videos('{tmp_path}/*.mp4', 1)"
        ).to_arrow_table()
        assert len(readers) == 1 and not readers[0].options["content"]
        assert readers[0].encoded == 0, "metadata must not require a decoded frame"
        engine.sql(
            f"SELECT frame_timestamp_s FROM read_videos('{tmp_path}/*.mp4', 1)"
        ).to_arrow_table()
    assert len(readers) == 2 and readers[1].options["content"]
    assert readers[1].encoded > 0, "real presentation times must come from decoded frames"


def test_video_schema_transcript_is_list_of_struct() -> None:
    """transcript is list<struct{start_s:f64, end_s:f64, text:utf8}> — the page→blocks shape, so
    UNNEST recovers the segment grain."""
    t = VIDEO_SCHEMA.field("transcript").type
    assert pa.types.is_list(t) and t.value_type == TRANSCRIPT_SEGMENT_TYPE
    assert [f.name for f in TRANSCRIPT_SEGMENT_TYPE] == ["start_s", "end_s", "text"]


def test_build_frame_batch_transcript_guard() -> None:
    """Projecting `transcript` without its segments is a caller bug, caught loudly (the same
    content/metadata split contract as the data/sizes guards)."""
    with pytest.raises(AssertionError, match="transcript"):
        _build_image_batch(["a.mp4"], ["transcript"], schema=VIDEO_SCHEMA, transcript=None)
    batch = _build_image_batch(
        ["a.mp4"],
        ["window_number", "transcript"],
        schema=VIDEO_SCHEMA,
        window_number=[1],
        transcript=[[{"start_s": 0.1, "end_s": 0.5, "text": "hi"}]],
    )
    assert batch.to_pylist() == [
        {"window_number": 1, "transcript": [{"start_s": 0.1, "end_s": 0.5, "text": "hi"}]}
    ]


def test_read_videos_silent_clip_empty_transcript_needs_no_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SELECT * / SELECT transcript on a SILENT clip fills transcript with empty lists and consults
    NO model — a video with no audio has nothing to transcribe. Proven by exploding the model lookup
    (the synthetic clips have no audio stream)."""
    _write_mp4(tmp_path / "clip.mp4", seconds=2, src_fps=10)
    from chowder.whisper.planning import WhisperRuntimeState

    monkeypatch.setattr(
        WhisperRuntimeState,
        "resolve",
        lambda *_args: pytest.fail("model plan consulted for a silent clip"),
    )
    with chowder.Engine() as engine:
        rows = (
            engine.sql(f"SELECT window_number, transcript FROM read_videos('{tmp_path}/*.mp4', 1)")
            .to_arrow_table()
            .to_pylist()
        )
    assert rows and all(r["transcript"] == [] for r in rows), "silent clip → every frame empty []"


def test_transcript_projection_does_not_change_representative_frames(
    tmp_path: Path,
) -> None:
    """Path-native and version-pinned file-object opens must select identical video frames."""
    clip = tmp_path / "clip.mp4"
    _write_mp4(clip, seconds=3, src_fps=10)

    def _frames(select: str) -> list[dict[str, Any]]:
        with chowder.Engine() as engine:
            return (
                engine.sql(f"SELECT {select} FROM read_videos('{clip}', 1) ORDER BY window_number")
                .to_arrow_table()
                .to_pylist()
            )

    without_transcript = _frames("window_number, frame_timestamp_s, image")
    with_transcript = _frames("window_number, frame_timestamp_s, image, transcript")

    assert [
        (row["window_number"], row["frame_timestamp_s"], row["image"]) for row in with_transcript
    ] == [
        (row["window_number"], row["frame_timestamp_s"], row["image"]) for row in without_transcript
    ]
    assert all(row["transcript"] == [] for row in with_transcript)


def test_frame_only_local_video_uses_native_source_and_decoder(tmp_path, monkeypatch) -> None:
    clip = tmp_path / "clip.mp4"
    _write_mp4(clip, seconds=3, src_fps=10)
    readers = _observe_native_readers(monkeypatch)
    from tests._media_guards import forbid_pyav

    forbid_pyav(monkeypatch)
    monkeypatch.setattr(os, "pread", lambda *_: pytest.fail("frame scan used Python file I/O"))
    batches = list(producer.iter_video_batches(str(clip), columns=["image"], limit=1))
    assert sum(batch.num_rows for batch in batches) == 1
    assert len(readers) == 1 and readers[0].encoded == 1
    assert readers[0].closed


def test_read_videos_frame_projection_never_transcribes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A projection without `transcript` never runs whisper (mechanism #2) — proven by exploding the
    transcription path."""
    from chowder.arrow._producer import media_stream

    _write_mp4(tmp_path / "clip.mp4", seconds=2, src_fps=10)
    monkeypatch.setattr(
        media_stream,
        "local_transcriber",
        lambda *a, **k: pytest.fail("transcribed without a transcript projection"),
    )
    with chowder.Engine() as engine:
        q = f"SELECT window_number, image FROM read_videos('{tmp_path}/*.mp4', 1)"
        engine.sql(q).to_arrow_table()


@_needs_model
def test_read_videos_transcribes_speech(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end: read_videos transcribes a clip's speech into timestamped segments on frame rows;
    UNNEST recovers the segment grain; and SELECT transcript skips frame decode (mechanism #2)."""
    clip = tmp_path / "speech.mp4"
    _write_speech_mp4(clip)
    # The real-model gate proves media semantics. Keep it deterministic and leave automatic/GPU
    # selection to the hermetic planner tests and dedicated hardware validation.
    runtime = _local_transcription_runtime(_required_whisper_model(), use_gpu=False)
    q = f"SELECT window_number, transcript FROM read_videos('{clip}', 1) ORDER BY window_number"
    with chowder.Engine(local_runtime=runtime) as engine:
        rows = engine.sql(q).to_arrow_table().to_pylist()
    segs = [s for r in rows for s in r["transcript"]]
    assert segs, "the speech clip produced transcript segments"
    text = " ".join(s["text"] for s in segs).lower()
    assert "country" in text, f"expected the JFK phrase, got: {text!r}"
    last = max(r["window_number"] for r in rows)
    for r in rows:  # Anchor by floor(start_s/window_s), clamped to the last frame.
        for s in r["transcript"]:
            assert r["window_number"] == min(int(s["start_s"]) + 1, last)

    with chowder.Engine(local_runtime=runtime) as engine:
        n = (
            engine.sql(f"SELECT UNNEST(transcript) AS s FROM read_videos('{clip}', 1)")
            .to_arrow_table()
            .num_rows
        )
    assert n == len(segs)

    readers = _observe_native_readers(monkeypatch)
    with chowder.Engine(
        local_runtime=runtime, cache_dir=str(tmp_path / "projection-cache")
    ) as engine:
        engine.sql(f"SELECT transcript FROM read_videos('{clip}', 1)").to_arrow_table()
    assert readers, "a fresh result cache must exercise the native reader"
    assert all(not reader.options["content"] for reader in readers)
    assert all(reader.encoded == 0 and reader.closed for reader in readers)


def test_expand_source_glob_reads_directory_by_extension(tmp_path: Path) -> None:
    """A bare DIRECTORY (no glob) reads the ext-matching files anywhere UNDER it, RECURSIVELY and
    case-insensitively — but hidden dirs/files are skipped and symlinks are not followed (no loops).
    An explicit glob / file path falls through to normal expansion (verbatim, no ext filter)."""
    from chowder.arrow._source_kinds import VIDEO_EXTS

    (tmp_path / "a.mp4").write_bytes(b"x")
    (tmp_path / "b.MP4").write_bytes(b"x")
    (tmp_path / "c.txt").write_bytes(b"x")
    deep = tmp_path / "sub" / "deep"
    deep.mkdir(parents=True)
    (deep / "d.mp4").write_bytes(b"x")
    hidden = tmp_path / ".cache"
    hidden.mkdir()
    (hidden / "h.mp4").write_bytes(b"x")
    (tmp_path / ".dot.mp4").write_bytes(b"x")
    loop = tmp_path / "loop"
    loop.mkdir()
    os.symlink(str(tmp_path), str(loop / "back"))  # dir symlink back to root → must not loop
    (loop / "inloop.mp4").write_bytes(b"x")

    bare = {p.name for p in _expand_source_glob(str(tmp_path), VIDEO_EXTS)}
    assert bare == {"a.mp4", "b.MP4", "d.mp4", "inloop.mp4"}, (
        "recursive + case-insensitive; hidden .cache/.dot.mp4 and the symlink loop all skipped"
    )
    explicit = _expand_source_glob(str(tmp_path / "*.txt"), VIDEO_EXTS)
    assert [p.name for p in explicit] == ["c.txt"], "an explicit glob is verbatim (no ext filter)"


def test_read_videos_bare_folder_reads_folder_videos(tmp_path: Path) -> None:
    """`read_videos('/folder/')` (explicit function + bare folder, no glob) reads the videos under
    the folder RECURSIVELY — the function is the intent. A non-video file is excluded, a nested
    video is picked up, and count(*) matches."""
    _write_mp4(tmp_path / "a.mp4", seconds=3, src_fps=10)
    _write_mp4(tmp_path / "b.mp4", seconds=3, src_fps=10)
    (tmp_path / "clips").mkdir()
    _write_mp4(tmp_path / "clips" / "c.mp4", seconds=3, src_fps=10)
    (tmp_path / "notes.txt").write_text("ignore me")
    folder = str(tmp_path)
    with chowder.Engine() as engine:
        q = (
            f"SELECT source, count(*) AS n FROM read_videos('{folder}', 1) "
            f"GROUP BY source ORDER BY source"
        )
        rows = engine.sql(q).to_arrow_table().to_pylist()
        total = _count(engine, f"SELECT count(*) AS n FROM read_videos('{folder}', 1)")
    names = [Path(r["source"]).name for r in rows]
    assert names == ["a.mp4", "b.mp4", "c.mp4"], "all videos read recursively, the .txt excluded"
    assert total == sum(r["n"] for r in rows), "the count(*) probe matches the scan for a folder"


def test_read_videos_native_s3_count_star_uses_header_probe(
    moto_s3: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """count(*) over a REMOTE video glob is answered from the duration-HEADER probe
    (internal remote count probe → ``CountStarProbeRule``): it equals the
    real
    emitted frame count WITHOUT running the seek-decode scan. The header is a range-GET over
    ``open_handle`` (no whole download) — proven by exploding the remote scan once the real count is
    known, so a probe that fell back to scanning would fail."""
    s3, _s3fs = moto_s3
    mp4 = tmp_path / "clip.mp4"
    _write_mp4(mp4, seconds=4, src_fps=10, faststart=True, noise=True)
    s3.put_object(Bucket="docs", Key="vids/clip.mp4", Body=mp4.read_bytes())
    from chowder.arrow._producer import media as producer

    with chowder.Engine() as engine:
        real = (
            engine.sql("SELECT window_number FROM read_videos('s3://docs/vids/clip.mp4', 1)")
            .to_arrow_table()
            .num_rows
        )

        def _boom(*args: object, **kwargs: object) -> object:
            raise AssertionError("count(*) ran the seek-decode scan instead of the header probe")

        monkeypatch.setattr(producer, "iter_video_batches_from_blobs", _boom)
        probed = _count(
            engine, "SELECT count(*) AS n FROM read_videos('s3://docs/vids/clip.mp4', 1)"
        )
    assert probed == real >= 3, "the duration-header probe equals the real emitted frame count"


@pytest.mark.parametrize("window_s", [1, 5])
def test_read_videos_truncated_clip_count_matches_scan(tmp_path: Path, window_s: int) -> None:
    """A truncated faststart MP4 — the standard partial-download shape,
    header (moov, with the duration) intact, mdat torn — must be projection-INVARIANT:
    count(*) == the metadata grid == the content scan, with the undecodable tail as flagged
    placeholder rows rather than dropped ones."""
    mp4 = tmp_path / "torn.mp4"
    _write_torn_mp4(mp4)
    with chowder.Engine() as engine:
        n = _count(engine, f"SELECT count(*) AS n FROM read_videos('{tmp_path}/*.mp4', {window_s})")
        meta = (
            engine.sql(f"SELECT window_number FROM read_videos('{tmp_path}/*.mp4', {window_s})")
            .to_arrow_table()
            .num_rows
        )
        content = (
            engine.sql(f"SELECT image FROM read_videos('{tmp_path}/*.mp4', {window_s})")
            .to_arrow_table()
            .num_rows
        )
    assert n == meta == content, f"projections disagree: count={n} meta={meta} content={content}"
    assert n > 0, "the intact header must still yield the duration grid"


@pytest.mark.parametrize("max_batch_rows", [1, 32], ids=["flushed", "buffered"])
def test_local_video_policy_uses_remaining_cross_file_quota(tmp_path, monkeypatch, max_batch_rows):
    from chowder.reader_config import ReaderConfig

    _write_mp4(tmp_path / "a.mp4", seconds=6)
    _write_mp4(tmp_path / "b.mp4", seconds=12)
    readers = _observe_native_readers(monkeypatch)
    batches = list(
        producer.iter_video_batches(
            str(tmp_path),
            columns=["image"],
            limit=3,
            max_batch_rows=max_batch_rows,
            _reader_config=ReaderConfig(source_concurrency=1),
        )
    )
    assert sum(batch.num_rows for batch in batches) == 3
    assert [reader.options["limit"] for reader in readers] == [3, 1]
    assert all(
        1 <= reader.options["threads"] <= producer._decode._VIDEO_DECODE_THREADS
        for reader in readers
    )
    assert all(reader.closed for reader in readers)


@pytest.mark.parametrize("finish", ["limit", "close", "cancel"])
def test_local_video_releases_pinned_files_on_early_exit(tmp_path, monkeypatch, finish):
    from chowder._cancel import (
        QueryCancelledError,
        QueryCancelToken,
        bind_cancel_token,
        reset_cancel_token,
    )
    from chowder.arrow._producer import media_stream

    path = tmp_path / "clip.mp4"
    _write_mp4(path, seconds=12)
    handles = []
    native_open = open

    def tracked_open(*args, **kwargs):
        result = native_open(*args, **kwargs)
        handles.append(result)
        return result

    monkeypatch.setattr(media_stream, "open", tracked_open, raising=False)
    query = QueryCancelToken()
    binding = bind_cancel_token(query)
    batches = producer.iter_video_batches(
        str(path),
        columns=["image"],
        window_s=5,
        max_batch_rows=1,
        limit=1 if finish == "limit" else None,
    )
    try:
        assert next(batches).num_rows == 1
        if finish == "cancel":
            query.cancel()
            with pytest.raises(QueryCancelledError):
                next(batches)
        elif finish == "limit":
            assert list(batches) == []
        else:
            batches.close()
    finally:
        batches.close()
        reset_cancel_token(binding)
    assert handles and all(handle.closed for handle in handles)


def test_placeholder_windows_say_so_and_carry_no_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A torn clip still emits its full duration grid; the undecodable tail rows are PLACEHOLDERS
    whose ``metadata.error`` is Chowder's own words — not the image probe's complaint about empty
    bytes — and whose ``image_content_id`` is NULL (no payload, no identity), so placeholders never
    collapse into one hash group. With the clip's transcript ALSO failing, a placeholder reports
    the frame problem and a decoded frame reports the transcript problem: frame error first."""
    from chowder.arrow._producer import media_stream

    mp4 = tmp_path / "torn.mp4"
    _write_torn_mp4(mp4, with_audio=True)

    def failed_decode(*_args):
        yield from ()
        raise media_stream.AudioDecodeError("transcribe: InvalidDataError: synthetic")

    monkeypatch.setattr(media_stream.NativeMediaSource, "blocks", failed_decode)
    monkeypatch.setattr(media_stream, "local_transcriber", lambda *_: lambda pcm: [])
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                "SELECT window_number, image, image_content_id, format, transcript, metadata "
                f"FROM read_videos('{mp4}', 1) ORDER BY window_number"
            )
            .to_arrow_table()
            .to_pylist()
        )
    placeholders = [r for r in rows if not r["image"]]
    decoded = [r for r in rows if r["image"]]
    assert placeholders and decoded, "a half-truncated clip has both kinds of window"
    assert all(r["transcript"] is None for r in rows)
    for r in placeholders:
        assert r["metadata"]["error"] == "decode: no decodable frame at this grid point"
        assert r["image_content_id"] is None and r["format"] is None
    for r in decoded:
        assert r["metadata"]["error"] == "transcribe: InvalidDataError: synthetic"
        assert r["image_content_id"] and r["format"] == "jpeg"


def test_failed_video_transcript_is_null_with_error_and_frames_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the audio of a clip cannot be transcribed, the frames still emit, ``transcript`` is
    NULL (not the ``[]`` of a silent window), and ``metadata.error`` carries the reason."""
    from chowder.arrow._producer import media_stream

    clip = tmp_path / "clip.mp4"
    _write_mp4(clip, seconds=2, src_fps=10, with_audio=True)

    def failed_decode(*_args):
        yield from ()
        raise media_stream.AudioDecodeError("transcribe: InvalidDataError: synthetic")

    monkeypatch.setattr(media_stream.NativeMediaSource, "blocks", failed_decode)
    monkeypatch.setattr(media_stream, "local_transcriber", lambda *_: lambda pcm: [])
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                "SELECT window_number, image, transcript, metadata "
                f"FROM read_videos('{clip}', 1) ORDER BY window_number"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert [r["window_number"] for r in rows] == [1, 2]
    assert all(r["image"] for r in rows), "frames still emit"
    assert all(r["transcript"] is None for r in rows)
    assert all(r["metadata"]["error"] == "transcribe: InvalidDataError: synthetic" for r in rows)
