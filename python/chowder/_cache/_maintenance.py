"""Status and explicit cleanup orchestration for Chowder-owned persistent caches."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, TypedDict

from chowder._cache._files import clear_tree
from chowder._cache._paths import (
    coreml_cache_root,
    llama_binary_cache_root,
    model_cache_root,
    release_artifact_cache_root,
)


class _ResultCache(Protocol):
    def status_json(self) -> str: ...

    def clear_json(self) -> str: ...


class ResultClearSnapshot(TypedDict):
    entries: int
    bytes_by_kind: dict[str, int]
    unlink_failures: list[str]


class ArtifactClearSnapshot(TypedDict):
    path: str
    bytes: int
    budgeted: bool
    errors: list[str]


class CacheClearSnapshot(TypedDict):
    results: ResultClearSnapshot
    artifacts: dict[str, ArtifactClearSnapshot]


def artifact_cache_roots() -> Mapping[str, Path]:
    """Return every Chowder-owned artifact root without importing owners or creating directories."""

    return {
        "models": model_cache_root(),
        "release-artifacts": release_artifact_cache_root(),
        "coreml": coreml_cache_root(),
        "llama-bin": llama_binary_cache_root(),
    }


def status(result_cache: _ResultCache) -> dict[str, object]:
    """Combine the authoritative result snapshot with cheap artifact-root metadata."""

    snapshot: dict[str, object] = json.loads(result_cache.status_json())
    snapshot["artifacts"] = {
        name: {
            "path": str(path),
            "bytes": None,
            "exists": path.exists(),
            "budgeted": False,
        }
        for name, path in artifact_cache_roots().items()
    }
    return snapshot


def clear(result_cache: _ResultCache, *, artifacts: bool = False) -> CacheClearSnapshot:
    """Clear durable results and, when requested, every Chowder-owned artifact cache."""

    results: ResultClearSnapshot = json.loads(result_cache.clear_json())
    cleared: dict[str, ArtifactClearSnapshot] = {}
    if not artifacts:
        return {"results": results, "artifacts": cleared}

    roots = artifact_cache_roots()
    for name in ("models", "coreml"):
        path = roots[name]
        freed, errors = clear_tree(path)
        cleared[name] = {
            "path": str(path),
            "bytes": freed,
            "budgeted": False,
            "errors": errors,
        }

    # These caches couple filesystem trees to process state and require owner-specific cleanup.
    from chowder.llm.managed_binary import _clear_cache as clear_managed_binary_cache
    from chowder.runtime.release_catalog import clear_release_artifact_cache

    release_bytes, release_errors = clear_release_artifact_cache()
    cleared["release-artifacts"] = {
        "path": str(roots["release-artifacts"]),
        "bytes": release_bytes,
        "budgeted": False,
        "errors": release_errors,
    }
    llama_bytes, llama_errors = clear_managed_binary_cache()
    cleared["llama-bin"] = {
        "path": str(roots["llama-bin"]),
        "bytes": llama_bytes,
        "budgeted": False,
        "errors": llama_errors,
    }
    return {"results": results, "artifacts": cleared}


__all__ = [
    "ArtifactClearSnapshot",
    "CacheClearSnapshot",
    "ResultClearSnapshot",
    "artifact_cache_roots",
    "clear",
    "status",
]
