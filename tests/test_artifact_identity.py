"""Content identity for local model artifacts — the memo must never outlive the bytes.

The hash memo in ``artifact_identity`` is keyed on a filesystem-identity snapshot
``(path, size, mtime_ns, ctime_ns, inode, device)``. Filesystems stamp times far coarser than the
``_ns`` fields imply, so a same-size in-place rewrite can reproduce the key exactly — git's "racy
clean" problem. These tests pin the resolution: snapshots younger than the racy window are hashed
without the memo, and only aged snapshots are allowed to memoize.
"""

from __future__ import annotations

import time as real_time
from pathlib import Path
from types import SimpleNamespace

import pytest
from chowder.runtime import artifact_identity
from chowder.runtime.artifact_identity import (
    _hash_unchanged,
    identify_local_artifact,
    snapshot_local_file,
)


def _fix_clock(monkeypatch: pytest.MonkeyPatch, offset_windows: int) -> None:
    """Pin the module's clock at now + N racy windows (negative = behind), instead of sleeping."""

    fixed_ns = real_time.time_ns() + offset_windows * artifact_identity._RACY_WINDOW_NS
    monkeypatch.setattr(artifact_identity, "time", SimpleNamespace(time_ns=lambda: fixed_ns))


def test_same_size_in_place_rewrite_changes_the_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The measured bug: two same-size writes inside one filesystem timestamp tick produced an
    identical snapshot key, and the memo served the first write's hash for the second's bytes."""

    artifact = tmp_path / "mmproj.gguf"
    artifact.write_bytes(b"projector-a")
    snapshot = snapshot_local_file(artifact, label="test artifact")
    # Force the same filesystem tick rather than relying on the host's timestamp
    # resolution. Recent snapshots must bypass the memo even when every key field matches.
    monkeypatch.setattr(artifact_identity, "snapshot_local_file", lambda *_a, **_kw: snapshot)
    _fix_clock(monkeypatch, 0)
    first = identify_local_artifact(artifact).sha256

    artifact.write_bytes(b"projector-b")
    second = identify_local_artifact(artifact).sha256

    assert first != second


def test_racy_snapshot_does_not_populate_the_memo(tmp_path: Path) -> None:
    """A young file must not insert a memo entry a later same-tick rewrite could collide with."""

    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"fresh")
    _hash_unchanged.cache_clear()

    identify_local_artifact(artifact)

    assert _hash_unchanged.cache_info().currsize == 0


def test_aged_snapshot_memoizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Once a snapshot is older than the racy window the memo takes over — repeated resolutions
    of an unchanged file must not reread its content."""

    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"stable")
    _fix_clock(monkeypatch, +10)
    _hash_unchanged.cache_clear()

    first = identify_local_artifact(artifact).sha256
    second = identify_local_artifact(artifact).sha256

    assert first == second
    info = _hash_unchanged.cache_info()
    assert info.misses == 1
    assert info.hits == 1


def test_progress_hash_reuses_a_warm_memo_without_reporting_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "model.gguf"
    payload = b"stable model bytes"
    artifact.write_bytes(payload)
    _fix_clock(monkeypatch, +10)
    _hash_unchanged.cache_clear()
    identify_local_artifact(artifact)
    before = _hash_unchanged.cache_info()
    advances: list[int] = []

    identity = identify_local_artifact(artifact, advance=advances.append)

    assert identity.size_bytes == len(payload)
    assert advances == []
    after = _hash_unchanged.cache_info()
    assert (after.hits, after.misses) == (before.hits + 1, before.misses)


@pytest.mark.parametrize("payload", [b"", b"stable model bytes"])
def test_progress_hash_populates_the_shared_memo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: bytes
) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(payload)
    _fix_clock(monkeypatch, +10)
    _hash_unchanged.cache_clear()
    advances: list[int] = []

    first = identify_local_artifact(artifact, advance=advances.append)
    assert advances and sum(advances) == len(payload)
    advances.clear()
    assert identify_local_artifact(artifact, advance=advances.append) == first
    assert identify_local_artifact(artifact) == first
    assert advances == []
    assert _hash_unchanged.cache_info().misses == 1


def test_progress_still_hashes_recent_files_and_invalidates_rewrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"before")
    _fix_clock(monkeypatch, 0)
    advances: list[int] = []
    for _ in range(2):
        identify_local_artifact(artifact, advance=advances.append)
    assert sum(advances) == 12

    _fix_clock(monkeypatch, +10)
    first = identify_local_artifact(artifact, advance=advances.append)
    artifact.write_bytes(b"after!")
    # The synthetic aging clock must not also age this brand-new rewrite. Keeping
    # it 20 s ahead falsely makes a same-tick filesystem snapshot memoizable.
    _fix_clock(monkeypatch, 0)
    advances.clear()
    second = identify_local_artifact(artifact, advance=advances.append)
    assert first.sha256 != second.sha256
    assert sum(advances) == 6


def test_future_timestamp_is_racy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Clock skew: a file stamped ahead of the current clock cannot be proven stable either."""

    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"from the future")
    _fix_clock(monkeypatch, -10)
    _hash_unchanged.cache_clear()

    identify_local_artifact(artifact)

    assert _hash_unchanged.cache_info().currsize == 0


def test_snapshot_rejects_a_directory_as_a_missing_file(tmp_path: Path) -> None:
    """Callers historically recover from unusable local artifacts via ``FileNotFoundError``."""

    with pytest.raises(FileNotFoundError, match="is not a regular file"):
        snapshot_local_file(tmp_path, label="GGUF")


def test_snapshot_normalizes_expanduser_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_expanduser(_path: Path) -> Path:
        raise RuntimeError("cannot determine home directory")

    monkeypatch.setattr(Path, "expanduser", fail_expanduser)

    with pytest.raises(FileNotFoundError, match="cannot expand user path"):
        snapshot_local_file("~/model.gguf", label="GGUF")
