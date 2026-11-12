"""A served route's startup snapshot of its model files, built the way the server builds it."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


def pinned(path: str | Path) -> str:
    """The SHA-256 a server pins `path` with."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(route: str = "infer", **paths: str | Path) -> Any:
    """`chowder._native.ServedModelFiles` for a vllm `route` serving `paths` (``tokenizer_path``,
    ``chat_template_path``, ``tokenizer_config_path``, ``classifier_contract_path``), each pinned
    by its own SHA-256, through the server's own validation."""
    from chowder.engine._ai_stream import validate_upstream

    endpoint: dict[str, Any] = {"dialect": "vllm", "served_model": "chowder-infer"}
    for key, path in paths.items():
        endpoint[key] = str(path)
        endpoint[key.replace("_path", "_sha256")] = pinned(path)
    return validate_upstream(route, endpoint)
