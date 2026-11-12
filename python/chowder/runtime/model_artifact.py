"""Shared verification for Chowder-managed model artifacts.

Domain modules own artifact declarations and cache policy; the release catalog owns acquisition.
This module owns what must not drift between PDF, Whisper, and llama.cpp models: the typed
resolution errors and immutable-file verification.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from chowder.runtime.artifact_identity import identify_local_artifact, snapshot_local_file
from chowder.runtime.artifact_reference import (
    ArtifactReference,
)

type ByteAdvance = Callable[[int], None]


class ArtifactResolutionError(RuntimeError):
    """A managed artifact could not be acquired or verified."""


class ArtifactMismatch(ArtifactResolutionError):
    """A local file does not match its declared content identity."""


class ArtifactUnreadable(ArtifactResolutionError):
    """A local artifact cannot be read, so its content identity is unknown."""


@dataclass(frozen=True, slots=True)
class ArtifactVerification:
    """Expected identity for one artifact; unset fields are deliberately not checked."""

    logical_id: str
    sha256: str | None
    size_bytes: int | None = None


class ArtifactResolutionProgress(Protocol):
    """Optional domain presentation around real transfers and warm-cache verification."""

    def downloading(
        self,
        reference: ArtifactReference,
        total: int | None,
        *,
        source: str | None = None,
        unit: Literal["byte", "artifact"] = "byte",
    ) -> AbstractContextManager[ByteAdvance | None]: ...

    def verifying(
        self, reference: ArtifactReference, path: Path
    ) -> AbstractContextManager[ByteAdvance | None]: ...


def verify_artifact_file(
    path: str | Path,
    verification: ArtifactVerification,
    *,
    family: str,
    advance: ByteAdvance | None = None,
) -> Path:
    """Verify declared size and SHA-256 while preserving the caller-facing snapshot path."""

    snapshot_path = Path(path).expanduser().absolute()
    description = f"{family} artifact {verification.logical_id!r}"
    if verification.sha256 is None and verification.size_bytes is None:
        return snapshot_path
    try:
        snapshot = snapshot_local_file(snapshot_path, label=description)
    except OSError as error:
        raise ArtifactUnreadable(
            f"{description} is not readable at {snapshot_path}: {error}"
        ) from error
    if verification.size_bytes is not None and snapshot.size_bytes != verification.size_bytes:
        raise ArtifactMismatch(
            f"{description} has size {snapshot.size_bytes}, expected "
            f"{verification.size_bytes}: {snapshot_path}"
        )
    if verification.sha256 is None:
        return snapshot_path
    try:
        identity = identify_local_artifact(snapshot_path, advance=advance)
    except OSError as error:
        raise ArtifactUnreadable(
            f"{description} could not be read at {snapshot_path}: {error}"
        ) from error
    except ValueError as error:
        raise ArtifactMismatch(
            f"{description} failed content verification at {snapshot_path}: {error}"
        ) from error
    if identity.sha256 != verification.sha256:
        raise ArtifactMismatch(
            f"{description} has SHA-256 {identity.sha256}, expected {verification.sha256} "
            f"(SHA-256 mismatch): {snapshot_path}"
        )
    # identify_local_artifact resolves an HF cache symlink internally. Retain the snapshot path so
    # the selected revision and original extension remain visible to backends and diagnostics.
    return snapshot_path


__all__ = [
    "ArtifactMismatch",
    "ArtifactResolutionError",
    "ArtifactResolutionProgress",
    "ArtifactUnreadable",
    "ArtifactVerification",
    "verify_artifact_file",
]
