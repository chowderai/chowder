"""Bounded acquisition of exact document provenance URIs for page previews."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote

_MAX_REMOTE_PDF_BYTES = 32 * 1024 * 1024
_MAX_TOTAL_REMOTE_PDF_BYTES = 128 * 1024 * 1024


class _PreviewSourceLimit(ValueError):
    """An admitted display cannot acquire another source within its byte budget."""


def _preview_remote_config(source: str) -> dict[str, str]:
    from chowder.engine._backends import _resolve_remote_config, _S3ConfigurationError

    if not source.startswith("s3://"):
        return _resolve_remote_config(source)
    from botocore.exceptions import BotoCoreError, ClientError  # type: ignore[import-untyped]

    try:
        return _resolve_remote_config(source)
    except (BotoCoreError, ClientError, ValueError) as error:
        # Expired SSO sessions and failed credential refreshes are preview failures as well.
        # Invalid boolean values are configuration errors; retain the safe,
        # key-specific explanation without copying arbitrary provider messages.
        detail = f": {error}" if isinstance(error, _S3ConfigurationError) else ""
        raise OSError(f"remote source credentials unavailable{detail}") from error


@dataclass
class _DocumentSourceBudget:
    acquired_bytes: int = 0

    def read(self, source: str) -> bytes:
        """HEAD, admit, then acquire a version-checked complete PDF.

        Acquisition stays outside PDFium: Python I/O errors must never cross its C callbacks.
        The cumulative budget counts attempts, including failed reads and LRU reopens.
        Source bytes are ephemeral, never entered into a second durable cache.
        """
        from chowder._cancel import capture_cancel_check, raise_if_cancelled
        from chowder._native import RemoteSource
        from chowder.arrow._producer.shared import _max_file_bytes
        from chowder.engine._backends import _normalize_azure_uri
        from chowder.runtime._isolated_worker import run_isolated_worker

        raise_if_cancelled()
        if self.acquired_bytes >= _MAX_TOTAL_REMOTE_PDF_BYTES:
            raise _PreviewSourceLimit("display remote-PDF byte budget reached")
        if source.startswith("hf://"):
            from huggingface_hub import get_token

            url = run_isolated_worker(
                "chowder.engine._hf_file_worker",
                source,
                capture_cancel_check(),
                label="HF document preview",
            )
            token = get_token()
            remote = RemoteSource.from_url(url, {"bearer_token": token} if token else {})
            uri = remote.uri_from_url(url)
        else:
            uri, _restore = _normalize_azure_uri(source)
            # PAGE_SCHEMA.source uses raw object keys. Encode exactly once for the URL factory;
            # '%'/'#'/'?' and glob metacharacters in filenames must remain literal key bytes.
            scheme, rest = uri.split("://", 1)
            authority, _slash, key = rest.partition("/")
            url = f"{scheme}://{authority}/{quote(key, safe='/')}"
            remote = RemoteSource.from_url(url, _preview_remote_config(uri))
        listed = remote.head(uri)
        size = listed[1]
        if size > min(_MAX_REMOTE_PDF_BYTES, _max_file_bytes()):
            raise _PreviewSourceLimit("remote PDF exceeds source byte limit")
        if size > _MAX_TOTAL_REMOTE_PDF_BYTES - self.acquired_bytes:
            raise _PreviewSourceLimit("display remote-PDF byte budget reached")
        self.acquired_bytes += size
        raise_if_cancelled()
        return remote.get_pinned(listed)
