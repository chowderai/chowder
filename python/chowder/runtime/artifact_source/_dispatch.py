"""URI dispatch from one artifact source configuration to a typed adapter."""

from __future__ import annotations

import contextlib
import urllib.parse
import urllib.request
from pathlib import Path

import fsspec
import httpx
from fsspec.utils import get_protocol

from chowder._config import env_nonblank
from chowder.runtime.artifact_source._fsspec import FsspecArtifactSource, HttpsArtifactSource
from chowder.runtime.artifact_source._github import GitHubReleaseArtifactSource
from chowder.runtime.artifact_source._hf_bucket import (
    HfBucketArtifactSource,
    HfBucketHttpArtifactSource,
)
from chowder.runtime.artifact_source._local import LocalArtifactSource
from chowder.runtime.artifact_source._paths import contains_fsspec_chain, expand_ipv6_literal
from chowder.runtime.artifact_source._protocol import ArtifactSource
from chowder.runtime.artifact_source._s3 import S3ArtifactSource


def _env_bearer_token(name: str) -> str | None:
    """Return one environment token cleaned for safe HTTP header use."""
    token = env_nonblank(name)
    return token.replace("\r", "").replace("\n", "").strip() if token else None


def artifact_source(location: str, *, hf_token: str | bool | None = None) -> ArtifactSource:
    """Resolve a configured artifact root through its canonical provider adapter.

    Hugging Face buckets choose direct HTTP or public batched Xet using the measured batch-size
    crossover. S3, GitHub Releases, HTTPS, and local mirrors have typed adapters; other installed
    fsspec schemes use the shared provider adapter.
    """
    normalized = location.strip().rstrip("/")
    if not normalized:
        raise ValueError("artifact source must be a non-empty filesystem URI")
    if contains_fsspec_chain(normalized):
        raise ValueError("chained artifact filesystem URLs are not supported")
    protocol = get_protocol(normalized)
    if protocol == "http":
        raise ValueError("managed runtime artifacts require HTTPS; plain HTTP is not allowed")

    parsed = urllib.parse.urlsplit(normalized)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("artifact source credentials must not be embedded in its URL")
    if parsed.query or parsed.fragment:
        raise ValueError("artifact source must not contain a query or fragment")
    transport_location = expand_ipv6_literal(normalized, parsed)

    storage_options: dict[str, object] = {}
    if protocol == "hf":
        # Use the Hub's public token resolver so environment and persisted tokens receive its
        # canonical CR/LF cleaning before they cross into fsspec.
        from huggingface_hub import get_token

        token = get_token() if hf_token is None else hf_token
        if parsed.netloc == "buckets":
            parts = tuple(part for part in parsed.path.split("/") if part)
            if len(parts) < 2:
                raise ValueError(
                    "Hugging Face bucket source must include namespace and bucket name"
                )
            from huggingface_hub import HfApi, HfFileSystem

            bucket_id = "/".join(parts[:2])
            prefix = "/".join(parts[2:])
            http_root = f"buckets/{bucket_id}"
            if prefix:
                http_root = f"{http_root}/{prefix}"

            return HfBucketArtifactSource(
                location=normalized,
                bucket_id=bucket_id,
                root=prefix,
                token=token,
                _api=HfApi(),
                _small_file_source=HfBucketHttpArtifactSource(
                    normalized,
                    HfFileSystem(token=token),
                    http_root,
                ),
            )
        storage_options["token"] = token
    elif protocol == "s3":
        if not parsed.netloc:
            raise ValueError("S3 artifact source must include a bucket name")
        import boto3  # type: ignore[import-untyped]
        from boto3.s3.transfer import S3Transfer, TransferConfig  # type: ignore[import-untyped]

        return S3ArtifactSource(
            location=normalized,
            bucket=parsed.netloc,
            root=parsed.path.lstrip("/"),
            _client_factory=lambda: contextlib.closing(boto3.client("s3")),
            _transfer_factory=S3Transfer,
            _transfer_config=TransferConfig(),
        )
    elif protocol == "github-release":
        parts = tuple(part for part in parsed.path.split("/") if part)
        if not parsed.netloc or len(parts) < 2:
            raise ValueError(
                "GitHub Release artifact source must include owner, repository, and tag"
            )
        return GitHubReleaseArtifactSource(
            location=normalized,
            owner=parsed.netloc,
            repository=urllib.parse.unquote(parts[0]),
            tag=urllib.parse.unquote(parts[1]),
            root="/".join(urllib.parse.unquote(part) for part in parts[2:]),
            token=_env_bearer_token("GITHUB_TOKEN"),
            _client_factory=lambda: httpx.Client(timeout=60, max_redirects=6),
        )
    elif protocol == "file":
        if parsed.scheme == "file":
            if parsed.netloc not in {"", "localhost"}:
                raise ValueError("local artifact source file URI must not name a remote host")
            local_root = Path(urllib.request.url2pathname(parsed.path))
        else:
            local_root = Path(normalized)
        return LocalArtifactSource(normalized, local_root.expanduser().absolute())
    elif protocol == "https":
        token = _env_bearer_token("CHOWDER_ARTIFACT_TOKEN")
        if token:
            storage_options["headers"] = {"Authorization": f"Bearer {token}"}

    try:
        filesystem, root = fsspec.core.url_to_fs(transport_location, **storage_options)
    except ImportError as exc:
        raise RuntimeError(
            f"artifact source {normalized!r} requires an installed fsspec filesystem backend"
        ) from exc
    if protocol == "https":
        return HttpsArtifactSource(normalized, filesystem, root)
    return FsspecArtifactSource(normalized, filesystem, root)
