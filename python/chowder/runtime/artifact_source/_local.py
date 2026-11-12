"""Local artifact mirror adapter."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from chowder.runtime._transfer_progress import TransferProgress
from chowder.runtime.artifact_source._paths import artifact_file_path
from chowder.runtime.artifact_source._protocol import ArtifactNotFoundError, CancelCheck

_LOCAL_COPY_BUFFER_SIZE = 1024 * 1024
_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LocalArtifactSource:
    """A local mirror copied with the same progress and cancellation contract."""

    location: str
    root: Path

    def _source_path(self, path: str) -> Path:
        return artifact_file_path(self.root, path)

    def download(
        self,
        path: str,
        destination: Path,
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        source = self._source_path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        _log.debug("artifact transport=local source=%s object=%s", self.location, path)
        counter = TransferProgress(advance=advance, cancel_check=cancel_check)
        try:
            with source.open("rb") as input_file, destination.open("wb") as output_file:
                while chunk := input_file.read(_LOCAL_COPY_BUFFER_SIZE):
                    output_file.write(chunk)
                    counter.update(len(chunk))
        except FileNotFoundError as exc:
            raise ArtifactNotFoundError(str(source)) from exc
        finally:
            counter.close()

    def download_many(
        self,
        files: Sequence[tuple[str, Path]],
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        for path, destination in files:
            self.download(path, destination, advance=advance, cancel_check=cancel_check)
