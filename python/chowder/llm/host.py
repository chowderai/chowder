"""Python exports for the Rust-native local model manager.

``LocalModelManager`` owns the resident map, llama-server processes, leases, eviction, idle
reaping, upgrades, and shutdown.
"""

from __future__ import annotations

from chowder._native import LocalModelManager, ModelMemoryError

__all__ = ["LocalModelManager", "ModelMemoryError"]
