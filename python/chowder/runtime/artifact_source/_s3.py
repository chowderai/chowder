"""Canonical S3 managed-transfer adapter."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chowder.runtime._transfer_progress import TransferProgress
from chowder.runtime.artifact_source._parallel import download_many_parallel
from chowder.runtime.artifact_source._paths import remote_artifact_path
from chowder.runtime.artifact_source._protocol import ArtifactNotFoundError, CancelCheck

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class S3ArtifactSource:
    """An S3 prefix using Boto3's managed multipart downloader."""

    location: str
    bucket: str
    root: str
    _client_factory: Callable[[], AbstractContextManager[Any]] = field(repr=False, compare=False)
    _transfer_factory: Callable[[Any, Any], AbstractContextManager[Any]] = field(
        repr=False, compare=False
    )
    _transfer_config: Any = field(repr=False, compare=False)

    def _remote_path(self, path: str) -> str:
        return remote_artifact_path(self.root, path)

    def download(
        self,
        path: str,
        destination: Path,
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        self.download_many([(path, destination)], advance=advance, cancel_check=cancel_check)

    def _download_object(
        self,
        transfer: Any,
        remote_path: str,
        destination: Path,
        *,
        advance: Callable[[int], None] | None,
        cancel_check: CancelCheck | None,
    ) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        _log.debug("artifact transport=s3-managed source=%s object=%s", self.location, remote_path)
        counter = TransferProgress(advance=advance, cancel_check=cancel_check)
        from botocore.exceptions import ClientError  # type: ignore[import-untyped]

        try:
            transfer.download_file(
                self.bucket,
                remote_path,
                str(destination),
                callback=counter.update,
            )
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchKey", "NotFound"}:
                raise ArtifactNotFoundError(f"s3://{self.bucket}/{remote_path}") from exc
            raise
        finally:
            counter.close()

    def download_many(
        self,
        files: Sequence[tuple[str, Path]],
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        """Reuse one managed transfer pool for the batch and overlap independent objects."""
        if not files:
            return
        prepared = [(self._remote_path(path), destination) for path, destination in files]
        with (
            self._client_factory() as client,
            self._transfer_factory(client, self._transfer_config) as transfer,
        ):

            def download_object(
                remote_path: str,
                destination: Path,
                child_cancel_check: CancelCheck | None,
            ) -> None:
                self._download_object(
                    transfer,
                    remote_path,
                    destination,
                    advance=advance,
                    cancel_check=child_cancel_check,
                )

            download_many_parallel(prepared, download_object, cancel_check)
