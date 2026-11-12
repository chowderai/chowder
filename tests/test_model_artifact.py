"""Backend-neutral verification of declared artifact content identity."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from chowder.runtime.model_artifact import (
    ArtifactMismatch,
    ArtifactUnreadable,
    ArtifactVerification,
    verify_artifact_file,
)


def _verification(payload: bytes, *, size_bytes: int | None = None) -> ArtifactVerification:
    return ArtifactVerification(
        "test-artifact",
        hashlib.sha256(payload).hexdigest(),
        len(payload) if size_bytes is None else size_bytes,
    )


def _verify(path: Path, verification: ArtifactVerification) -> Path:
    return verify_artifact_file(path, verification, family="pinned test")


def test_matching_file_verifies_and_keeps_its_snapshot_path(tmp_path: Path) -> None:
    payload = b"healthy model bytes"
    blob = tmp_path / "blob"
    blob.write_bytes(payload)
    snapshot = tmp_path / "snapshot" / "model.bin"
    snapshot.parent.mkdir()
    snapshot.symlink_to(blob)

    assert _verify(snapshot, _verification(payload)) == snapshot.absolute()


def test_sha_mismatch_is_a_typed_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "damaged.bin"
    path.write_bytes(b"corrupt model bytes")

    with pytest.raises(ArtifactMismatch, match="SHA-256 mismatch"):
        _verify(path, _verification(b"healthy model bytes"))


def test_size_mismatch_fails_before_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "truncated.bin"
    path.write_bytes(b"short")
    monkeypatch.setattr(
        "chowder.runtime.model_artifact.identify_local_artifact",
        lambda _path: pytest.fail("size mismatch must not hash the file"),
    )

    with pytest.raises(ArtifactMismatch, match="has size 5, expected 99"):
        _verify(path, _verification(b"expected bytes", size_bytes=99))


def test_unreadable_artifact_is_not_reported_as_a_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.bin"
    path.write_bytes(b"expected")

    def unreadable(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("permission denied")

    monkeypatch.setattr("chowder.runtime.model_artifact.snapshot_local_file", unreadable)

    with pytest.raises(ArtifactUnreadable, match="permission denied"):
        _verify(path, _verification(b"expected"))
