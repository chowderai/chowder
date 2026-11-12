"""Native decoder range refills progress while another thread holds Python's GIL."""

import contextlib
import ctypes
import json
import os
import select
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from chowder._cancel import QueryCancelToken, bind_cancel_token, reset_cancel_token
from chowder._native import RemoteSource, _ByteSource

from tests.arrow.test_media_stream import make_video, wav_bytes


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX usleep and pipe select")
@pytest.mark.parametrize("kind", ["audio", "video"])
@pytest.mark.parametrize("callback", [False, True], ids=["native", "python-control"])
def test_native_decoder_refills_progress_during_gil_hold(tmp_path, kind, callback):
    path = tmp_path / ("clip.wav" if kind == "audio" else "clip.mp4")
    if kind == "audio":
        path.write_bytes(wav_bytes(180))
    else:
        make_video(path, seconds=65)
    assert path.stat().st_size > 8192
    events = tmp_path / "ranges.jsonl"
    # PyDLL deliberately retains the GIL, unlike CDLL. The external server is
    # the observer: returning a Python result necessarily waits for the GIL,
    # whereas requesting another native range need not do so.
    sleep_with_gil = ctypes.PyDLL(None).usleep
    sleep_with_gil.argtypes = [ctypes.c_uint]
    sleep_with_gil.restype = ctypes.c_int
    server = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).with_name("_native_gil_server.py")),
            str(path),
            str(events),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert server.stdin is not None and server.stdout is not None
    try:
        assert select.select([server.stdout], [], [], 5)[0], "range server failed to start"
        remote = RemoteSource(server.stdout.readline().decode().strip())
        with contextlib.ExitStack() as stack:
            native = remote.open_byte_source(next(remote))
            stack.callback(native.close)
            source = native
            if callback:
                source = _ByteSource._from_range_transport(native.size, native.read_at)
                stack.callback(source.close)
            stop = QueryCancelToken()

            def decode():
                binding = bind_cancel_token(stop)
                try:
                    reader = (
                        source.open_audio(0, 4096)
                        if kind == "audio"
                        else source.open_video(5, 4096, threads=1)
                    )
                    with contextlib.closing(reader):
                        return next(reader)
                finally:
                    reset_cancel_token(binding)

            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(decode)
                try:
                    assert select.select([server.stdout], [], [], 5)[0], (
                        "decoder never requested bytes"
                    )
                    assert server.stdout.readline().strip() == b"held"
                    server.stdin.write(b"x")
                    server.stdin.flush()
                    before = time.monotonic_ns()
                    assert sleep_with_gil(1_000_000) == 0
                    after = time.monotonic_ns()
                    assert future.result(timeout=5)
                finally:
                    # Retire stalled native I/O before the executor joins, even
                    # if an assertion fails; do not wait for HTTP retry expiry.
                    stop.cancel()
            during = [
                event
                for line in events.read_text().splitlines()
                if before < (event := json.loads(line))["at"] < after
            ]
            if callback:
                assert not during, "negative control did not actually require Python between ranges"
            else:
                assert during, "native decoding needed the GIL to advance past the held response"
    finally:
        server.terminate()
        try:
            server.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.communicate(timeout=5)
