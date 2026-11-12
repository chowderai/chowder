"""Internal infrastructure for Chowder-owned persistent caches.

The package intentionally imports no implementation modules. Filesystem and path helpers must
remain usable without importing PyArrow or loading the native extension used by the durable result
store.
"""

from __future__ import annotations

__all__: list[str] = []
