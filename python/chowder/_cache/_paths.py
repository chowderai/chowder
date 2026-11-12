"""Side-effect-free path policy for Chowder-owned persistent caches."""

from __future__ import annotations

from pathlib import Path

from chowder._config import env_nonblank

_DEFAULT_MODEL_CACHE_ROOT = Path.home() / ".cache" / "chowder" / "models"


def resolve_result_cache_root(cache_dir: str | Path | None = None) -> Path:
    """Resolve the one root for all durable derived results."""

    configured = Path(cache_dir) if cache_dir is not None else None
    if configured is None:
        override = env_nonblank("CHOWDER_CACHE_DIR")
        configured = (
            Path(override) if override is not None else Path.home() / ".cache/chowder/results"
        )
    return configured.expanduser().resolve(strict=False)


def cache_base() -> Path:
    """Return the parent shared by Chowder's persistent artifact caches."""

    root = env_nonblank("CHOWDER_MODEL_CACHE_DIR")
    return Path(root).expanduser().parent if root else Path.home() / ".cache" / "chowder"


def model_cache_root() -> Path:
    """Return the configured model cache without creating it."""

    root = env_nonblank("CHOWDER_MODEL_CACHE_DIR")
    return Path(root).expanduser() if root is not None else _DEFAULT_MODEL_CACHE_ROOT


def coreml_cache_root() -> Path:
    return cache_base() / "coreml"


def llama_binary_cache_root() -> Path:
    return cache_base() / "llama-bin"


def release_artifact_cache_root() -> Path:
    return cache_base() / "artifacts"


__all__ = [
    "cache_base",
    "coreml_cache_root",
    "llama_binary_cache_root",
    "model_cache_root",
    "release_artifact_cache_root",
    "resolve_result_cache_root",
]
