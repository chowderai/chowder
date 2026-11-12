"""Unit tests for the shared ``atomic_write`` primitive.

The headline guarantee is the same concurrency invariant the Arrow cache pins: a UNIQUE staging file
per writer, so two writers racing on the same target install one coherent file (last writer wins)
instead of interleaving into a corrupt one. Also: parent-dir creation, cleanup-on-failure, and error
propagation.
"""

from __future__ import annotations

import threading

import pytest
from chowder._cache._files import atomic_write


def test_round_trip_creates_parents_no_stray_tmp(tmp_path) -> None:
    path = tmp_path / "a" / "b" / "target.bin"
    atomic_write(path, lambda tmp: tmp.write_bytes(b"payload"))
    assert path.read_bytes() == b"payload"
    assert list(tmp_path.rglob("*.tmp")) == []


def test_concurrent_writers_same_path_last_wins_no_corruption(tmp_path) -> None:
    """Eight threads write DISTINCT homogeneous payloads to the same path at once, each in many
    small write() syscalls (a wide interleave window). A unique staging file per writer means the
    final file is exactly one writer's payload — homogeneous + full length — never interleaved. A
    deterministic staging name (the bug this guards) would let two writers corrupt one file."""
    path = tmp_path / "sub" / "target.bin"
    n_writers, size = 8, 1 << 20

    def _chunked(payload: bytes):
        def _write(tmp) -> None:
            with open(tmp, "wb") as f:
                for j in range(0, len(payload), 4096):
                    f.write(payload[j : j + 4096])

        return _write

    start = threading.Barrier(n_writers)
    errors: list[BaseException] = []

    def _writer(i: int) -> None:
        start.wait()
        try:
            atomic_write(path, _chunked(bytes([i + 1]) * size))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(n_writers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    data = path.read_bytes()
    assert len(data) == size, "final file is exactly one writer's payload (not truncated/mixed)"
    assert len(set(data)) == 1, "final file is homogeneous — no interleaved bytes from two writers"
    assert list(tmp_path.rglob("*.tmp")) == []


def test_failure_drops_staging_and_propagates(tmp_path) -> None:
    """A write_fn that raises leaves no staging file and no target, and the error propagates (caller
    decides whether to swallow — a content cache does, a required install doesn't)."""
    path = tmp_path / "target.bin"

    def _boom(_tmp) -> None:
        raise ValueError("write failed")

    with pytest.raises(ValueError, match="write failed"):
        atomic_write(path, _boom)
    assert not path.exists()
    assert list(tmp_path.rglob("*.tmp")) == []


def test_failure_leaves_previous_entry_intact(tmp_path) -> None:
    """A failed re-write must not clobber a previously-installed file (os.replace never ran)."""
    path = tmp_path / "target.bin"
    atomic_write(path, lambda tmp: tmp.write_bytes(b"good"))

    def _boom(tmp) -> None:
        tmp.write_bytes(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        atomic_write(path, _boom)
    assert path.read_bytes() == b"good"
    assert list(tmp_path.rglob("*.tmp")) == []
