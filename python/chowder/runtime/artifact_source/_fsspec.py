"""Shared fsspec provider transport and explicit HTTPS adapter."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from fsspec.callbacks import Callback, TqdmCallback
from fsspec.spec import AbstractFileSystem

from chowder._cancel import CANCEL_POLL_S, raise_if_cancelled
from chowder.runtime._transfer_progress import TransferProgress
from chowder.runtime.artifact_source._parallel import download_many_parallel
from chowder.runtime.artifact_source._paths import relative_artifact_path, remote_artifact_path
from chowder.runtime.artifact_source._protocol import ArtifactNotFoundError, CancelCheck

_log = logging.getLogger(__name__)


def _wait_before_retry(delay_s: float, cancel_check: CancelCheck | None) -> None:
    """Wait for one retry without making query cancellation wait for the whole backoff."""

    deadline = time.monotonic() + delay_s
    while True:
        raise_if_cancelled(cancel_check)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(CANCEL_POLL_S, remaining))


def transfer_callback(
    advance: Callable[[int], None] | None,
    cancel_check: CancelCheck | None,
) -> Callback:
    """Adapt fsspec transfer updates to Chowder without letting the provider render UI.

    Hugging Face keeps its optimized ``http_get`` path only for ``TqdmCallback``. Its downloader
    updates the callback's tqdm object directly, while ordinary fsspec backends update the callback
    itself. The same non-rendering counter handles both paths and forwards incremental bytes only
    when Chowder progress is active.
    """
    return TqdmCallback(
        tqdm_cls=TransferProgress,
        tqdm_kwargs={"advance": advance, "cancel_check": cancel_check},
    )


@dataclass(frozen=True, slots=True)
class FsspecArtifactSource:
    """An artifact root backed by any installed ``fsspec`` filesystem."""

    location: str
    filesystem: AbstractFileSystem
    root: str

    def _remote_path(self, path: str) -> str:
        return remote_artifact_path(self.root, path)

    def _retry_delay(self, error: Exception, failed_attempt: int) -> float | None:
        """Return a provider-specific retry delay; generic fsspec failures fail immediately."""

        del error, failed_attempt
        return None

    def download(
        self,
        path: str,
        destination: Path,
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        remote_path = self._remote_path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        _log.debug("artifact transport=fsspec source=%s object=%s", self.location, path)
        progress = TransferProgress(advance=advance, cancel_check=cancel_check)
        failed_attempt = 0
        try:
            while True:
                attempt_bytes = 0

                def advance_attempt(amount: int) -> None:
                    nonlocal attempt_bytes
                    attempt_bytes += amount
                    progress.update(amount)

                callback = transfer_callback(advance_attempt, cancel_check)
                try:
                    with callback:
                        self.filesystem.get_file(
                            remote_path,
                            str(destination),
                            callback=callback,
                        )
                    return
                except FileNotFoundError as exc:
                    raise ArtifactNotFoundError(remote_path) from exc
                except Exception as exc:
                    delay_s = self._retry_delay(exc, failed_attempt)
                    if delay_s is None:
                        raise
                    # The next attempt starts this object from byte zero. Rewind the logical
                    # position while retaining TransferProgress's high-water mark, so replayed
                    # bytes do not make the aggregate phase exceed its declared total.
                    progress.update(-attempt_bytes)
                    destination.unlink(missing_ok=True)
                    failed_attempt += 1
                    _log.warning(
                        "artifact transport retry source=%s object=%s attempt=%d delay=%.1fs "
                        "error=%s",
                        self.location,
                        path,
                        failed_attempt,
                        delay_s,
                        type(exc).__name__,
                    )
                    _wait_before_retry(delay_s, cancel_check)
        finally:
            progress.close()

    def download_many(
        self,
        files: Sequence[tuple[str, Path]],
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        """Use bounded parallel transfers while leaving each transfer to its filesystem."""
        validated_files = [
            (relative_artifact_path(path).as_posix(), destination) for path, destination in files
        ]

        def download_object(
            path: str,
            destination: Path,
            child_cancel_check: CancelCheck | None,
        ) -> None:
            self.download(
                path,
                destination,
                advance=advance,
                cancel_check=child_cancel_check,
            )

        download_many_parallel(validated_files, download_object, cancel_check)


@dataclass(frozen=True, slots=True)
class HttpsArtifactSource(FsspecArtifactSource):
    """Explicit HTTPS adapter using fsspec's streaming HTTP implementation."""
