"""Synthetic media encoding for tests; no Python decoder or runtime fallback."""

import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np


def ffmpeg(arguments: list[str], frames: Iterable[bytes] = ()) -> None:
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("media fixture generation requires the FFmpeg CLI")
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            [executable, "-hide_banner", "-loglevel", "error", "-y", *arguments],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=log,
        )
        try:
            assert process.stdin is not None
            try:
                for frame in frames:
                    process.stdin.write(frame)
                process.stdin.close()
            except BrokenPipeError:
                pass  # Report the encoder diagnostic below.
            if process.wait(timeout=60):
                log.seek(0)
                raise RuntimeError(log.read(8192).decode(errors="replace"))
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            if process.stdin is not None:
                process.stdin.close()


def write_video(
    path: Path,
    *,
    seconds: int = 3,
    src_fps: int = 10,
    width: int = 64,
    height: int = 48,
    faststart: bool = False,
    noise: bool = False,
    with_audio: bool = False,
    codec: str = "mpeg4",
    b_frames: int = 0,
    codec_options: dict[str, str] | None = None,
) -> None:
    """Bounded raw-frame input, with the same deterministic pixels for every run."""
    arguments = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(src_fps),
        "-i",
        "pipe:0",
    ]
    if with_audio:
        arguments += [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=16000",
            "-af",
            "volume=0.8",
            "-c:a",
            "aac",
            "-ac",
            "1",
        ]
    arguments += [
        "-t",
        str(seconds),
        "-c:v",
        codec,
        "-pix_fmt",
        "yuv420p",
        "-bf",
        str(b_frames),
        "-threads",
        "1",
        "-filter_threads",
        "1",
    ]
    for key, value in (codec_options or {}).items():
        arguments += [f"-{key}", value]
    if faststart:
        arguments += ["-movflags", "+faststart"]
    arguments += [str(path)]

    def frames():
        rng = np.random.default_rng(0)
        for index in range(seconds * src_fps):
            pixels = (
                rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
                if noise
                else np.full((height, width, 3), ((index * 7) % 256, 80, 160), dtype=np.uint8)
            )
            yield pixels.tobytes()

    ffmpeg(arguments, frames())
