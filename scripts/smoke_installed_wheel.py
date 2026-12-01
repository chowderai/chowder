#!/usr/bin/env python3
"""Smoke-test an installed Chowder wheel on the current host: native readers, no LLM/ASR models.

Run on Linux or macOS in a clean environment where only the wheel (and its dependencies) is
installed, with no FFMPEG_DIR or loader overrides. It checks that the bundled
FFmpeg/dav1d/TurboJPEG libraries load from the wheel, then reads an image and the video frames and
audio windows of a two-second clip. Pass a PDF to also check content extraction, which can resolve
model artifacts. Use --skip-pdf to check the wheel without downloading models.
The media fixture needs an ffmpeg CLI to encode it.

    python scripts/smoke_installed_wheel.py tests/data/synthetic-text-one-page.pdf
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import pathlib
import platform
import subprocess
import sys
import tempfile
from contextlib import closing


def _rows(engine, query: str) -> list[dict]:
    return engine.sql(query).to_arrow_table().to_pylist()


def _loaded_libraries() -> set[str]:
    """Paths of the shared libraries this process has loaded, from the platform's loader."""
    if sys.platform == "darwin":
        dyld = ctypes.CDLL(None)
        dyld._dyld_image_count.restype = ctypes.c_uint32
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        return {
            dyld._dyld_get_image_name(index).decode() for index in range(dyld._dyld_image_count())
        }
    return {
        line.split(maxsplit=5)[-1].strip()
        for line in pathlib.Path("/proc/self/maps").read_text().splitlines()
        if ".so" in line
    }


def _cli_and_mcp() -> None:
    executable = pathlib.Path(sys.executable).parent / "chowder"
    result = subprocess.run(
        [str(executable), "sql", "SELECT 42 AS answer", "--format", "json"],
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    assert json.loads(result.stdout) == [{"answer": 42}]

    async def check_mcp() -> None:
        from mcp import Client, StdioServerParameters

        async with Client(
            StdioServerParameters(command=str(executable), args=["mcp"]),
            read_timeout_seconds=60,
        ) as client:
            tools = await client.list_tools()
            assert [tool.name for tool in tools.tools] == ["query"]
            response = await client.call_tool("query", {"sql": "SELECT 42 AS answer"})
            assert not response.is_error
            assert response.structured_content["rows"] == [[42]]

    asyncio.run(check_mcp())
    print("Installed CLI and stdio MCP query passed")


def _check_audio_pcm(clip: pathlib.Path) -> None:
    import numpy as np
    from chowder.arrow._producer.media_stream import (
        READ_SIZE,
        NativeMediaSource,
        native_source_for_handle,
    )

    with clip.open("rb") as handle:
        source, _ = native_source_for_handle(handle)
        with closing(source):
            audio_info = source.probe_audio(READ_SIZE)
            assert audio_info is not None, "no audio track in the AAC fixture"
            _, origin = audio_info
            blocks = list(NativeMediaSource(source, READ_SIZE).blocks(origin, None))

    assert blocks, "the native AAC decoder returned no PCM"
    pcm = np.concatenate(blocks)
    assert np.isfinite(pcm).all() and np.any(pcm != 0), "expected finite, nonzero PCM from the tone"
    print(f"Native AAC decoder produced {pcm.size} PCM samples")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    pdf_check = parser.add_mutually_exclusive_group(required=True)
    pdf_check.add_argument("pdf", type=pathlib.Path, nargs="?")
    pdf_check.add_argument("--skip-pdf", action="store_true")
    args = parser.parse_args()
    for key in ("FFMPEG_DIR", "LD_LIBRARY_PATH", "LD_PRELOAD", "DYLD_LIBRARY_PATH"):
        if os.environ.get(key):
            raise SystemExit(f"{key} is set; installed-wheel checks must not use build overrides")

    _cli_and_mcp()

    import chowder
    import chowder._native

    host = " ".join(platform.libc_ver()) if sys.platform != "darwin" else platform.mac_ver()[0]
    python = sys.version.split()[0]
    print(f"chowder {chowder.__version__} on {sys.platform} {host}, Python {python}")
    package = pathlib.Path(chowder.__file__).resolve().parent
    mapped = _loaded_libraries()
    for name in ("libavcodec", "libavformat", "libdav1d", "libturbojpeg"):
        paths = [path for path in mapped if pathlib.Path(path).name.startswith(name)]
        if not paths:
            continue  # loaded on first use below; checked again afterwards
        outside = [path for path in paths if package.parent not in pathlib.Path(path).parents]
        if outside:
            raise SystemExit(f"{name} loaded from outside the wheel: {outside}")

    with tempfile.TemporaryDirectory(prefix="chowder-smoke-") as temporary:
        root = pathlib.Path(temporary)
        from PIL import Image

        Image.new("RGB", (32, 24), (200, 40, 40)).save(root / "red.png")
        Image.new("RGB", (16, 16), (40, 200, 40)).save(root / "green.jpg", quality=90)
        clip = root / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10",
                "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=16000",
                "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ac", "1", "-shortest", str(clip),
            ],
            check=True,
        )  # fmt: skip

        engine = chowder.Engine()
        try:
            images = _rows(engine, f"SELECT * FROM read_images('{root}/*.png')")
            images += _rows(engine, f"SELECT * FROM read_images('{root}/*.jpg')")
            assert len(images) == 2, images
            frames = _rows(engine, f"SELECT window_number, image FROM read_videos('{clip}', 1)")
            assert frames and all(row["image"] for row in frames), "no decoded video frames"
            audio = _rows(engine, f"SELECT source, start_s FROM read_audio('{clip}', 1)")
            assert audio, "no audio windows"
            _check_audio_pcm(clip)
            if args.pdf is not None:
                pages = _rows(
                    engine, f"SELECT content FROM read_documents('{args.pdf.resolve()}') LIMIT 1"
                )
                assert pages and pages[0]["content"].strip(), "no parsed PDF content"
                print(f"PDF page chars {len(pages[0]['content'])}")
        finally:
            engine.close()
        print(f"images {len(images)}, video windows {len(frames)}, audio windows {len(audio)}")

    mapped = _loaded_libraries()
    for name in ("libavcodec", "libavformat", "libdav1d", "libturbojpeg"):
        paths = [path for path in mapped if pathlib.Path(path).name.startswith(name)]
        if not paths:
            raise SystemExit(f"{name} was never loaded")
        outside = [path for path in paths if package.parent not in pathlib.Path(path).parents]
        if outside:
            raise SystemExit(f"{name} loaded from outside the wheel: {outside}")
    print("bundled reader libraries loaded from the wheel")


if __name__ == "__main__":
    main()
