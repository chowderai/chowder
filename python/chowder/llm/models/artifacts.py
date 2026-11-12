"""Chowder-managed llama.cpp models: release-catalog targets, with test-only local seams.

A managed model is named by its release-catalog target. The packaged catalog owns its file name,
content hash and size, and the configured artifact source (``CHOWDER_ARTIFACT_SOURCE``) serves its
bytes. A ``CHOWDER_TEST_*_FILE`` seam replaces one with a local GGUF for tests; it is not a
supported configuration surface.
"""

from __future__ import annotations

from chowder._config import env_nonblank
from chowder.runtime.artifact_progress import current_artifact_progress
from chowder.runtime.artifact_reference import ResolvedArtifact
from chowder.runtime.model_artifact import ArtifactResolutionError
from chowder.runtime.release_catalog import (
    ReleaseFile,
    peek_cached_release_resource,
    release_catalog,
    resolve_release_resource,
    validate_release_compatibility,
)

INFER_MAIN = "model.infer.main"
INFER_PROJECTOR = "model.infer.projector"
BOOLEAN_MAIN = "model.boolean.main"
EMBED_MAIN = "model.embed.main"
EMBED_PROJECTOR = "model.embed.projector"

# A main GGUF and its projector are one compatibility unit: the catalog must pair them.
_COMPATIBLE = {
    target: pair
    for pair in ((INFER_MAIN, INFER_PROJECTOR), (EMBED_MAIN, EMBED_PROJECTOR))
    for target in pair
}


def managed_resource(
    target_id: str,
    *,
    token: str | bool | None = None,
    local_files_only: bool = False,
    verify: bool = True,
) -> ResolvedArtifact:
    """The verified local install of one managed model file, fetched on a cache miss.

    ``verify=False`` is the import-time placeholder: a receipt-committed cache path, without hashing
    or source access. Execution always uses verified resolution."""

    pair = _COMPATIBLE.get(target_id)
    if pair is not None:
        validate_release_compatibility(*pair)
    if not verify:
        if not local_files_only:
            raise ValueError("unverified managed release resolution is local-cache-only")
        return peek_cached_release_resource(target_id)
    return resolve_release_resource(
        target_id,
        local_files_only=local_files_only,
        progress=current_artifact_progress(report_verification=False),
        hf_token=token,
    )


def _catalog_file(target_id: str) -> ReleaseFile:
    try:
        item = release_catalog().variant(target_id).selected_file()
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        raise ArtifactResolutionError(
            f"cannot read release target {target_id!r}: {type(error).__name__}: {error}"
        ) from error
    return item


def managed_sha256(target_id: str) -> str:
    """The catalog's content hash for a single-file managed target, without fetching it."""

    return _catalog_file(target_id).sha256


def managed_install_name(target_id: str) -> str:
    """The file name a single-file managed target installs as."""

    return _catalog_file(target_id).install_name


def seam_resource(environment: str) -> ResolvedArtifact | None:
    """A test-only local replacement for a managed model file, if ``environment`` names one."""

    path = env_nonblank(environment)
    return None if path is None else ResolvedArtifact.local(path)


__all__ = [
    "BOOLEAN_MAIN",
    "EMBED_MAIN",
    "EMBED_PROJECTOR",
    "INFER_MAIN",
    "INFER_PROJECTOR",
    "managed_install_name",
    "managed_resource",
    "managed_sha256",
    "seam_resource",
]
