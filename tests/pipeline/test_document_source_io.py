"""The native document feeder must not monopolize the GIL during source I/O."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from chowder import _native
from chowder.arrow._producer import document, shared


def test_native_page_count_uses_source_stop_and_recovers_without_changing_counts():
    from pathlib import Path

    from chowder._cancel import bind_cancel_token, reset_cancel_token
    from chowder._native import _SourceStopToken
    from chowder.pdf._pdfium import page_count, page_count_path

    path = Path(__file__).parents[1] / "data" / "synthetic-text-10-pages.pdf"
    expected = page_count(path.read_bytes())
    assert expected == 10
    assert page_count_path(path) == expected
    stopped = _SourceStopToken()
    stopped.set()
    binding = bind_cancel_token(stopped)
    try:
        from chowder._cancel import QueryCancelledError

        with pytest.raises(QueryCancelledError):
            page_count_path(path)
    finally:
        reset_cancel_token(binding)
    assert page_count_path(path) == expected


def test_native_page_count_preserves_bad_file_policy(tmp_path):
    from chowder.pdf._pdfium import page_count_path

    path = tmp_path / "unreadable.pdf"
    with pytest.raises(OSError):
        page_count_path(path)
    path.write_bytes(b"not a PDF")
    assert page_count_path(path) is None


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires a POSIX FIFO")
def test_native_document_read_releases_the_gil(tmp_path):
    path = tmp_path / "held.pdf"
    os.mkfifo(path)
    # A separate process owns the release deadline. It can always write/close
    # even when the reader under test holds this process's GIL incorrectly.
    writer_code = """
import errno, os, select, sys, time
deadline = time.monotonic() + 5
while True:
    try:
        fd = os.open(sys.argv[1], os.O_WRONLY | os.O_NONBLOCK)
        break
    except OSError as error:
        if error.errno != errno.ENXIO or time.monotonic() >= deadline:
            raise
        time.sleep(0.01)
print('opened', flush=True)
ready, _, _ = select.select([sys.stdin], [], [], 3)
released = bool(ready) and sys.stdin.buffer.read(1) == b'x'
os.write(fd, b'controlled document bytes')
os.close(fd)
print('released' if released else 'timed out', flush=True)
"""
    feed = _native.ParseUnitFeed([str(path)], {}, None, None, 1024)
    with (
        subprocess.Popen(
            [sys.executable, "-c", writer_code, str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as writer,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        pending = pool.submit(next, feed)
        try:
            assert writer.stdout.readline().strip() == "opened"
            try:
                writer.stdin.write("x")
                writer.stdin.flush()
            except BrokenPipeError:
                pass  # the old GIL-held read only returns after the release deadline
            assert writer.stdout.readline().strip() == "released", (
                "the source read held the GIL: Python could not release the waiting writer"
            )
            assert pending.result(timeout=5).payload == b"controlled document bytes"
        finally:
            # The external deadline closes the FIFO even on assertion failure.
            writer.wait(timeout=6)
            pending.result(timeout=5)
        assert writer.returncode == 0, writer.stderr.read()


def test_native_document_feed_bounds_a_file_that_grows_after_stat(tmp_path, monkeypatch):
    growing = tmp_path / "growing.pdf"
    healthy = tmp_path / "healthy.pdf"
    growing.write_bytes(b"x")
    healthy.write_bytes(b"valid")
    original = shared._skip_oversize
    observed = []

    def grow_after_stat(name, size, cap):
        observed.append((str(name), size))
        if str(name) == str(growing) and size == 1:
            growing.write_bytes(b"x" * 4096)
        return original(name, size, cap)

    monkeypatch.setattr(shared, "_skip_oversize", grow_after_stat)
    hashed = []
    hash_bytes = document._cache.sha256_of_bytes

    def capture_hash(data):
        hashed.append(len(data))
        return hash_bytes(data)

    monkeypatch.setattr(document._cache, "sha256_of_bytes", capture_hash)
    index = {}
    feed = _native.ParseUnitFeed([str(growing), str(healthy)], index, None, None, 8)
    with pytest.warns(RuntimeWarning, match="raise CHOWDER_MAX_FILE_MB"):
        units = list(feed)
    assert [unit.payload for unit in units] == [b"valid"]
    assert list(index.values()) == [(str(healthy), hash_bytes(b"valid"))]
    assert hashed == [5], "oversized bytes must not reach hashing or parsing"
    assert (str(growing), 9) in observed, "read only cap+1 bytes to detect growth"


@pytest.mark.parametrize("payload", [b"", b"four", b"12345678"])
def test_native_document_feed_accepts_complete_payloads_up_to_the_cap(tmp_path, payload):
    path = tmp_path / "source.pdf"
    path.write_bytes(payload)
    index = {}
    units = list(_native.ParseUnitFeed([str(path)], index, None, None, 8))
    assert [unit.payload for unit in units] == [payload]
    assert list(index.values()) == [(str(path), document._cache.sha256_of_bytes(payload))]


def test_native_document_feed_hashes_a_same_size_replacement(tmp_path, monkeypatch):
    path = tmp_path / "source.pdf"
    path.write_bytes(b"old")
    original = shared._skip_oversize

    def replace_after_stat(name, size, cap):
        path.write_bytes(b"new")
        return original(name, size, cap)

    monkeypatch.setattr(shared, "_skip_oversize", replace_after_stat)
    index = {}
    units = list(_native.ParseUnitFeed([str(path)], index, None, None, 8))
    assert [unit.payload for unit in units] == [b"new"]
    assert list(index.values()) == [(str(path), document._cache.sha256_of_bytes(b"new"))]
