"""Native frame/source boundary, without transcription models or deployment."""

import contextlib
import io
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import chowder
import numpy as np
import pyarrow as pa
import pytest
from chowder._cancel import (
    QueryCancelledError,
    QueryCancelToken,
    bind_cancel_token,
    reset_cancel_token,
)
from chowder._native import _ByteSource, _SourceDigest, _VideoCodecError
from chowder.arrow._producer import media_stream

from tests._media_fixtures import ffmpeg
from tests._media_guards import forbid_pyav
from tests.arrow.test_media_stream import make_video, scan
from tests.arrow.test_native_local_source import matching_descriptors
from tests.arrow.test_native_source_buffer import native_source as native_source


def test_video_policy_is_native_owned_without_retired_python_decoder_exports():
    from chowder import _native

    for name in (
        "_VIDEO_JPEG_QUALITY",
        "_VIDEO_JPEG_SUBSAMPLING",
        "_VIDEO_SEEK_BUDGET_FRACTION",
        "_VIDEO_SAME_START_LIMIT",
        "_VIDEO_TIME_EPSILON",
    ):
        assert not hasattr(_native, name)
    assert _native._video_encoder_identity()[0] == "native-video-rgb-bilinear-jpeg85-420-v4"


@pytest.mark.parametrize("accelerator", ["cpu", "cuda"])
def test_video_identity_retains_execution_platform(monkeypatch, accelerator):
    from dataclasses import replace

    from chowder import _native
    from chowder.runtime import hardware

    profile = replace(hardware.planning_hardware(), accelerator=accelerator)
    monkeypatch.setattr(hardware, "planning_hardware", lambda: profile)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    os_name = {"darwin": "macos", "win32": "windows"}.get(sys.platform, sys.platform)
    machine = platform.machine().lower()
    arch = {"arm64": "aarch64", "amd64": "x86_64"}.get(machine, machine)
    assert _native._video_encoder_identity()[3].endswith(f":{os_name}:{arch}")


def test_result_identity_changes_with_device_selection_and_driver(monkeypatch):
    from dataclasses import replace

    from chowder.runtime import hardware

    profile = replace(hardware.planning_hardware(), accelerator="cuda")
    monkeypatch.setattr(hardware, "planning_hardware", lambda: profile)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    first = media_stream.result_output_identity()
    assert media_stream.result_output_identity() == first
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert media_stream.result_output_identity() != first
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    cpu = media_stream.result_output_identity()
    assert cpu != first
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    profile = replace(profile, accelerator_backend_version="changed-driver")
    assert media_stream.result_output_identity() != first


@pytest.mark.parametrize("accelerator", ["cpu", "metal", "cuda"])
def test_result_identity_ignores_host_and_resource_planning_changes(monkeypatch, accelerator):
    from dataclasses import replace

    from chowder.runtime import hardware

    profile = replace(hardware.planning_hardware(), accelerator=accelerator)
    monkeypatch.setattr(hardware, "planning_hardware", lambda: profile)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    before = media_stream.result_output_identity()
    profile = replace(
        profile,
        host_signature="different-host",
        cpu_count=2,
        cpu_performance_core_count=1,
        ram_bytes=1 << 30,
        available_ram_bytes=1 << 29,
        host_ram_bytes=1 << 35,
        accelerator_memory_bytes=1 << 30,
        hardware_model="different-host-model",
    )
    assert media_stream.result_output_identity() == before
    if accelerator != "cuda":
        profile = replace(
            profile,
            accelerator_backend_version="unrelated-driver",
            accelerator_devices=("different-non-decoding-device",),
        )
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
        assert media_stream.result_output_identity() == before


def test_result_identity_distinguishes_gpu_implementations(monkeypatch):
    from dataclasses import replace

    from chowder.runtime import hardware

    profile = replace(
        hardware.planning_hardware(), accelerator="cuda", accelerator_devices=("GPU A",)
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(hardware, "planning_hardware", lambda: profile)
    before = media_stream.result_output_identity()
    profile = replace(profile, accelerator_devices=("GPU B",))
    assert media_stream.result_output_identity() != before


def source_for(path):
    with path.open("rb") as stream:
        return _ByteSource.from_fd(stream.fileno())


@pytest.mark.parametrize("origin", [0, 10])
def test_native_sparse_timestamps_preserve_windows_and_normalize_origin(tmp_path, origin):
    path = tmp_path / "sparse.mkv"
    ffmpeg(
        [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "16x16",
            "-r",
            "10",
            "-i",
            "pipe:0",
            "-vf",
            f"setpts='if(eq(N,0),0,if(eq(N,1),52,61))+{origin * 10}'",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ffv1",
            "-bsf:v",
            "setts=duration=1",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            str(path),
        ],
        [bytes([80]) * (16 * 16 * 3)] * 3,
    )
    with (
        contextlib.closing(source_for(path)) as source,
        contextlib.closing(source.open_video(1, 4096)) as reader,
    ):
        assert reader.origin_s == origin
        rows = list(reader)
    populated = [row for row in rows if row[0]]
    assert [row[1] for row in populated] == [0, 5, 6]
    assert [row[3] for row in populated] == pytest.approx([0, 5.2, 6.1])
    assert all(index <= timestamp < index + 1 for _, index, _, timestamp, _ in rows)
    assert [row[1] for row in rows] == list(range(len(rows)))


def test_native_unknown_duration_grid_is_monotonic_and_bounded(tmp_path):
    path = tmp_path / "frames.ppm"
    frame = b"P6\n16 16\n255\n" + bytes([80] * (16 * 16 * 3))
    path.write_bytes(frame * 100)
    with (
        contextlib.closing(source_for(path)) as source,
        contextlib.closing(source.open_video(1, 4096)) as reader,
    ):
        assert reader.duration_s is None
        rows = list(reader)
    assert [row[1] for row in rows] == [0, 1, 2, 3]
    assert all(row[0] and row[2] is None and row[4] is None for row in rows)
    assert all(index <= timestamp < index + 1 for _, index, _, timestamp, _ in rows)


@pytest.mark.parametrize("content", [False, True])
@pytest.mark.parametrize("bounds", [(0, None), (2, 7)])
@pytest.mark.parametrize("threads", [1, 4])
def test_native_frame_rows_match_fixture_grid_and_pixels(tmp_path, content, bounds, threads):
    from PIL import Image

    path = tmp_path / "clip.mp4"
    make_video(path, seconds=19)
    with contextlib.closing(
        source_for(path).open_video(1, 4096, threads=threads, content=content, grid_range=bounds)
    ) as reader:
        assert reader.has_video and reader.dimensions == (64, 48)
        assert reader.audio_present
        assert reader.duration_s == 19.0
        rows = list(reader)
        indices = list(range(bounds[0], 19 if bounds[1] is None else bounds[1] + 1))
        assert [row[1] for row in rows] == indices
        for jpeg, index, count, timestamp, duration in rows:
            assert (count, timestamp, duration) == (19, float(index), 19.0)
            if content:
                with Image.open(io.BytesIO(jpeg)) as image:
                    assert image.size == (64, 48)
                    # make_video encodes a uniform grayscale frame at each second.
                    np.testing.assert_allclose(np.asarray(image), index * 3, atol=4)
            else:
                assert jpeg == b""
        assert reader.take_warning() is None


def _lane_threads() -> int:
    # Linux truncates thread names to 15 bytes; codec workers a lane starts
    # inherit its name, so this counts threads, not lanes.
    tasks = "/proc/self/task"
    return sum(
        open(f"{tasks}/{task}/comm").read().strip() == "chowder-video-l"
        for task in os.listdir(tasks)
    )


@pytest.mark.parametrize("bounds", [{}, {"grid_range": (7, 140)}, {"limit": 100}])
def test_native_video_decoder_lanes_return_the_inline_rows(tmp_path, monkeypatch, bounds):
    path = tmp_path / "clip.mp4"
    make_video(path, seconds=150)
    source = source_for(path)

    def read(sessions):
        monkeypatch.setenv("CHOWDER_VIDEO_DECODE_SESSIONS", str(sessions))
        with contextlib.closing(source.open_video(1, 4096, lanes=True, **bounds)) as reader:
            rows = [next(reader)]
            lanes = _lane_threads() if sys.platform == "linux" else None
            rows.extend(reader)
            return rows, lanes, reader.take_warning()

    expected, lanes, warning = read(1)
    assert warning is None and lanes in (0, None)
    assert len(expected) >= 100 and all(row[0] for row in expected)
    for sessions in (2, 3, 7):
        rows, lanes, warning = read(sessions)
        assert rows == expected and warning is None
        assert lanes is None or lanes > 0
    # Without the caller's consent, as with a transcript projected, one decoder.
    with contextlib.closing(source.open_video(1, 4096, **bounds)) as reader:
        next(reader)
        assert sys.platform != "linux" or _lane_threads() == 0


def test_native_video_decoder_sessions_are_shared_by_every_reader(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    # 25 frames a second for 150 s, sampled at every frame: 3,750 rows in
    # three chunks of a minute, each still decoding when the reader looks at
    # its lanes.
    ffmpeg(
        [
            *("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25", "-t", "150"),
            *("-c:v", "mpeg4", "-g", "50", "-pix_fmt", "yuv420p", str(path)),
        ]
    )
    source = source_for(path)
    window = 0.04
    rows: list = []

    def opened(lanes=1):
        # Lanes join one at a time, each once the last has returned a row, as
        # the reader pulls.
        reader = source.open_video(window, 4096, lanes=True)
        rows.append(next(reader))
        deadline = time.monotonic() + 10
        while reader.decoder_lanes < lanes and time.monotonic() < deadline:
            time.sleep(0.01)
            row = next(reader, None)
            if row is None:
                break
            rows.append(row)
        return reader

    def held():
        # Sessions held process-wide, less this probe's own.
        monkeypatch.setenv("CHOWDER_VIDEO_DECODE_SESSIONS", "1")
        with contextlib.closing(source.open_video(window, 4096, lanes=True)) as probe:
            assert probe.decoder_lanes == 1
            sessions = probe.decoder_sessions
            assert sessions is not None and sessions[0] == 1
            return sessions[1] - 1

    others = held()
    with contextlib.closing(opened()) as inline:
        expected = [*rows, *inline]
    assert len(expected) == 3750 and sum(bool(row[0]) for row in expected) > 3000
    monkeypatch.setenv("CHOWDER_VIDEO_DECODE_SESSIONS", "3")
    lanes = min(3, max(1, 3 - others))
    rows.clear()
    with contextlib.closing(opened(lanes)) as first:
        assert first.decoder_lanes == lanes
        assert first.decoder_sessions == (3, others + lanes)
        # A second reader starts on its own decoder and takes lanes as the
        # first returns its sessions; both return the inline reader's rows.
        mine, rows[:] = list(rows), []
        with contextlib.closing(opened()) as second:
            mine.extend(first)
            first.close()
            rows.extend(second)
            assert mine == expected and rows == expected
    # Closed readers returned every session.
    assert held() == others
    # Cancelled lanes return them too.
    monkeypatch.setenv("CHOWDER_VIDEO_DECODE_SESSIONS", "3")
    query = QueryCancelToken()
    binding = bind_cancel_token(query)
    try:
        with contextlib.closing(opened(lanes)) as cancelled:
            assert cancelled.decoder_lanes == lanes
            query.cancel()
            with pytest.raises(QueryCancelledError):
                next(cancelled)
    finally:
        reset_cancel_token(binding)
    assert held() == others
    # Unset, lanes are on wherever the host has capacity for a second decoder.
    monkeypatch.delenv("CHOWDER_VIDEO_DECODE_SESSIONS")
    with contextlib.closing(opened(2)) as default:
        capacity, _ = default.decoder_sessions
        assert (default.decoder_lanes > 1) == (capacity - others >= 2)


def test_native_video_close_does_not_cancel_an_independent_reader(tmp_path):
    path = tmp_path / "clip.mp4"
    make_video(path, seconds=19)
    source = source_for(path)
    query = QueryCancelToken()
    binding = bind_cancel_token(query)
    try:
        with (
            contextlib.closing(source.open_video(1, 4096)) as first,
            contextlib.closing(source.open_video(1, 4096)) as second,
        ):
            assert next(first)[1] == 0
            first.close()
            assert next(second)[1] == 0
            query.cancel()
            with pytest.raises(QueryCancelledError):
                next(second)
    finally:
        reset_cancel_token(binding)
    with contextlib.closing(source.open_video(1, 4096)) as recovered:
        assert next(recovered)[1] == 0


def test_native_video_reader_is_movable_between_python_workers(tmp_path):
    path = tmp_path / "clip.mp4"
    make_video(path, seconds=19)
    with contextlib.closing(source_for(path).open_video(1, 4096)) as reader:
        expected = next(reader)
        for k in range(1, 9):
            with ThreadPoolExecutor(max_workers=1) as pool:
                row = pool.submit(next, reader).result(timeout=5)
            assert row[1] == k and row[0] and row[2] == expected[2]


def test_native_video_mutation_cannot_become_successful_placeholders(tmp_path):
    path = tmp_path / "clip.mp4"
    make_video(path, seconds=180)
    with contextlib.closing(source_for(path).open_video(1, 4096)) as reader:
        assert next(reader)[0]
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        with pytest.raises(OSError, match="source changed"):
            list(reader)


@pytest.mark.parametrize(
    "native_source", [{"data": b"P6\n16 16\n255\n" + bytes([31]) * 768}], indirect=True, ids=["ppm"]
)
def test_native_http_video_uses_same_bounded_range_source(native_source):
    source, state, _entered, _release, data = native_source
    digest = _SourceDigest(len(data))
    with contextlib.closing(source.open_video(0.1, 64, digest=digest)) as reader:
        rows = list(reader)
    assert rows and rows[0][0] and rows[0][1] == 0
    assert state["ranges"] == [(0, len(data))]
    assert digest.covered == len(data) and digest.verified() is None


def test_native_video_invalid_container_and_options_are_errors(tmp_path):
    path = tmp_path / "broken"
    path.write_bytes(b"not video")
    source = source_for(path)
    with pytest.raises(_VideoCodecError) as failure:
        source.open_video(1, 4096)
    assert str(failure.value).strip(), "native codec diagnostics must not be empty"
    with pytest.raises(ValueError):
        source.open_video(float("nan"), 4096)
    with pytest.raises(_VideoCodecError):
        source.open_video(1, 4096, threads=0)


@pytest.mark.parametrize(
    "columns",
    [
        ["window_number", "frame_timestamp_s"],
        ["window_number", "image"],
        ["window_number", "image", "transcript"],
    ],
)
def test_sql_native_frames_and_metadata_match_callback_reader(tmp_path, monkeypatch, columns):
    # The fake transcriber has no model identity for the transcript cache.
    monkeypatch.setenv("CHOWDER_MEDIA_CACHE", "0")
    path = tmp_path / "clip.mp4"
    make_video(path, seconds=19)
    source = source_for(path)

    def transcribe(_):
        return [(1, 2, "speech")]

    expected = pa.Table.from_batches(
        list(
            media_stream.source_batches(
                source.read_at,
                source.size,
                str(path),
                "video",
                scan("video", columns=columns),
                transcribe,
            )
        )
    )
    monkeypatch.setattr(media_stream, "local_transcriber", lambda *_: transcribe)
    forbid_pyav(monkeypatch)
    with chowder.Engine(progress=False, cache_dir=str(tmp_path / "cache")) as engine:
        result = engine.sql(
            f"SELECT {', '.join(columns)} FROM read_videos('{path}', 5)"
        ).to_arrow_table()
    assert result.to_pylist() == expected.select(columns).to_pylist()


def test_native_result_identity_tracks_encoder_without_pyav(monkeypatch):
    import chowder._native as native

    forbid_pyav(monkeypatch)
    before = media_stream.result_output_identity()
    monkeypatch.setattr(native, "_video_encoder_identity", lambda: ("changed-jpeg",))
    assert media_stream.result_output_identity() != before


def test_native_video_complete_result_cache_replays_without_reader(tmp_path, monkeypatch):
    from chowder.arrow._producer.media_results import SourceResultCache

    path = tmp_path / "clip.mp4"
    make_video(path, seconds=19)
    forbid_pyav(monkeypatch)
    published = []
    complete = SourceResultCache.complete

    def record_complete(self):
        assert not self.disabled
        assert self.writer is not None
        assert self.writer.path is not None, self.writer.catalog.status_json()
        result = complete(self)
        published.append(result)
        return result

    monkeypatch.setattr(SourceResultCache, "complete", record_complete)
    with chowder.Engine(progress=False, cache_dir=str(tmp_path / "cache")) as engine:
        sql = f"SELECT window_number, image FROM read_videos('{path}', 5)"
        expected = engine.sql(sql).to_arrow_table().to_pylist()
        assert len(expected) == 4
        assert published == [True]
        monkeypatch.setattr(
            media_stream,
            "source_batches",
            lambda *_a, **_k: pytest.fail("complete result hit reopened the decoder"),
        )
        assert engine.sql(sql).to_arrow_table().to_pylist() == expected


def test_native_source_released_with_retained_row_assembly_traceback(tmp_path, monkeypatch):
    from chowder.arrow._producer import media

    path = tmp_path / "clip.mp4"
    make_video(path, seconds=19)
    identity = path.stat()

    def fail(*_a, **_k):
        raise RuntimeError("assembly failed")

    monkeypatch.setattr(media._scan, "_build_image_batch", fail)
    batches = media.iter_video_batches(str(path), columns=["image"], max_batch_rows=1)
    with pytest.raises(RuntimeError, match="assembly failed") as retained:
        next(batches)
    assert retained.value.__traceback__ is not None
    assert matching_descriptors(identity) == 0
