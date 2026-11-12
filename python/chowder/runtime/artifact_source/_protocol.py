"""Shared managed-artifact protocol and errors."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

type CancelCheck = Callable[[], bool]


class ArtifactNotFoundError(FileNotFoundError):
    """A requested relative object does not exist at an artifact source."""


class ArtifactSource(Protocol):
    """A root containing immutable, relative artifact objects."""

    @property
    def location(self) -> str:
        """Human-readable root used for diagnostics and telemetry."""

    def download(
        self,
        path: str,
        destination: Path,
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        """Download one relative object to ``destination``.

        Missing objects raise :class:`ArtifactNotFoundError`. Other authentication, transport,
        and response errors retain their original meaning.
        """

    def download_many(
        self,
        files: Sequence[tuple[str, Path]],
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        """Download independent objects, optionally reporting aggregate bytes."""
