"""Canonical Hugging Face Bucket transport."""

from __future__ import annotations

import functools
import importlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chowder._cancel import raise_if_cancelled
from chowder.runtime._isolated_worker import WorkerError, WorkerRemoteError, run_isolated_worker
from chowder.runtime.artifact_source._fsspec import FsspecArtifactSource
from chowder.runtime.artifact_source._paths import remote_artifact_path
from chowder.runtime.artifact_source._protocol import (
    ArtifactNotFoundError,
    ArtifactSource,
    CancelCheck,
)

HF_BUCKET_XET_MIN_BATCH_BYTES = 256 * 1024 * 1024
_HF_HTTP_RETRY_DELAYS_S = (1.0, 2.0, 4.0, 8.0, 8.0)
_HF_HTTP_RETRY_STATUS_CODES = frozenset({500, 502, 503, 504})

_log = logging.getLogger(__name__)


@functools.cache
def _hub_transient_errors() -> tuple[type[Exception], ...]:
    """The timeout and network errors of the HTTP client ``huggingface_hub`` uses: ``httpx`` under
    hub 1.x, ``httpx2`` under hub 2.x. The two share names, not classes. Both are listed when both
    are installed (Chowder depends on ``httpx`` itself), so classification never depends on which
    hub major a user's environment resolved."""
    errors: list[type[Exception]] = []
    for name in ("httpx", "httpx2"):
        try:
            client = importlib.import_module(name)
        except ImportError:
            continue
        errors += [client.TimeoutException, client.NetworkError]
    return tuple(errors)


class HfBucketNativeTransportUnavailable(ImportError):
    """The optional native Xet module is unavailable to the bucket worker."""


@dataclass(frozen=True, slots=True)
class HfBucketHttpArtifactSource(FsspecArtifactSource):
    """Small-file Bucket HTTP path with the Hub's canonical transient retry policy.

    ``HfFileSystem.get_file`` delegates to ``http_get``, whose initial response policy retries
    rate limits but not service-side 5xx responses. Bucket/CDN 5xx failures are just as transient
    as the SDK's metadata calls, so retry the complete object with the same bounded status set and
    exponential schedule used by ``huggingface_hub.utils.http_backoff``.
    """

    def _retry_delay(self, error: Exception, failed_attempt: int) -> float | None:
        from huggingface_hub.errors import HfHubHTTPError

        retryable = isinstance(error, _hub_transient_errors())
        if isinstance(error, HfHubHTTPError):
            # HfFileSystem's metadata calls already use the SDK's full ``http_backoff`` policy,
            # and ``http_get`` already retries 429 while honoring its rate-limit reset. Repeating
            # either whole retry tree here multiplies one SDK-exhausted failure into as many as 36
            # requests. The missing SDK coverage is an initial payload/resolve 5xx, so own only
            # non-API responses in that status family.
            response = error.response
            retryable = (
                response.status_code in _HF_HTTP_RETRY_STATUS_CODES
                and not response.url.path.startswith("/api/")
            )
        if not retryable or failed_attempt >= len(_HF_HTTP_RETRY_DELAYS_S):
            return None
        return _HF_HTTP_RETRY_DELAYS_S[failed_attempt]


def run_isolated_hf_bucket_download(
    bucket_id: str,
    files: Sequence[tuple[Any, Path]],
    token: str | bool | None,
    cancel_check: CancelCheck | None,
    *,
    _command: Sequence[str] | None = None,
) -> None:
    """Run one native Bucket batch in a killable process and join it before returning.

    ``download_bucket_files`` currently exposes neither a cancellation callback nor a transfer
    handle. A dedicated module subprocess lets Chowder preserve its stronger lifecycle contract
    using only the provider's public batch API: cancellation terminates the process, waits for
    every Xet thread to disappear with it, and only then lets the caller remove its staging
    directory. Unlike ``multiprocessing`` spawn, ``python -m`` does not require the caller's
    ``__main__`` to be importable, so notebooks, REPLs, stdin scripts, and embedded hosts work. The
    token is serialized in memory and sent through a private stdin pipe; it is never written to a
    request tempfile or placed in argv or the environment.
    """
    try:
        result = run_isolated_worker(
            "chowder.runtime.artifact_source._hf_bucket_worker",
            (bucket_id, [(metadata, str(destination)) for metadata, destination in files], token),
            cancel_check,
            label="Hugging Face bucket download",
            command=_command,
        )
    except WorkerRemoteError as error:
        if error.module == "hf_xet":
            raise HfBucketNativeTransportUnavailable(str(error)) from error
        raise
    if result is not None:
        raise WorkerError("Hugging Face bucket download worker returned an invalid result")


@dataclass(frozen=True, slots=True)
class HfBucketArtifactSource:
    """A Hugging Face bucket selecting its fastest measured SDK path by batch size.

    Direct ``HfFileSystem`` HTTP is faster for small batches because Xet setup dominates. Large
    batches pass resolved ``BucketFile`` metadata to the provider's public Xet operation in an
    owned subprocess so cancellation can terminate every transfer thread before returning.
    """

    location: str
    bucket_id: str
    root: str
    token: str | bool | None = field(repr=False, compare=False)
    _api: Any = field(repr=False, compare=False)
    _small_file_source: ArtifactSource | None = field(default=None, repr=False, compare=False)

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

    def download_many(
        self,
        files: Sequence[tuple[str, Path]],
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        if not files:
            return
        prepared = [(self._remote_path(path), destination) for path, destination in files]
        for _, destination in prepared:
            destination.parent.mkdir(parents=True, exist_ok=True)

        from huggingface_hub.errors import EntryNotFoundError

        raise_if_cancelled(cancel_check)
        try:
            metadata = self._api.get_bucket_paths_info(
                self.bucket_id,
                [remote_path for remote_path, _ in prepared],
                token=self.token,
            )
            by_path = {item.path: item for item in metadata}
            missing = [remote_path for remote_path, _ in prepared if remote_path not in by_path]
            if missing:
                raise ArtifactNotFoundError(
                    f"{len(missing)} artifact object(s) missing from Hugging Face bucket "
                    f"{self.bucket_id!r}: {', '.join(missing)}"
                )
            batch_size = sum(by_path[remote_path].size for remote_path, _ in prepared)
            if self._small_file_source is not None and batch_size < HF_BUCKET_XET_MIN_BATCH_BYTES:
                _log.debug(
                    "artifact transport=hf-bucket-http source=%s files=%d bytes=%d",
                    self.location,
                    len(files),
                    batch_size,
                )
                self._small_file_source.download_many(
                    files,
                    advance=advance,
                    cancel_check=cancel_check,
                )
                return
            _log.debug(
                "artifact transport=hf-bucket-xet source=%s files=%d bytes=%d",
                self.location,
                len(files),
                batch_size,
            )
            downloads = [
                (by_path[remote_path], destination) for remote_path, destination in prepared
            ]
        except EntryNotFoundError as exc:
            raise ArtifactNotFoundError(str(exc)) from exc

        try:
            run_isolated_hf_bucket_download(
                self.bucket_id,
                downloads,
                self.token,
                cancel_check,
            )
        except HfBucketNativeTransportUnavailable:
            if self._small_file_source is None:
                raise
            _log.warning(
                "artifact transport=hf-bucket-http-fallback source=%s files=%d bytes=%d; "
                "native Xet support is unavailable on this platform",
                self.location,
                len(files),
                batch_size,
            )
            self._small_file_source.download_many(
                files,
                advance=advance,
                cancel_check=cancel_check,
            )
            return

        raise_if_cancelled(cancel_check)
        if advance is not None:
            advance(sum(destination.stat().st_size for _, destination in prepared))
