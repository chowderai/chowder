"""Small reference-counted keyed-lock pool for process-local single-flight work."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Hashable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

_LOCK_POLL_SECONDS = 0.1


@dataclass(slots=True)
class _Entry:
    lock: threading.Lock = field(default_factory=threading.Lock)
    users: int = 0


class KeyedLocks[K: Hashable]:
    """Serialize equal keys while allowing unrelated keys to proceed concurrently.

    Entries exist only while a holder or waiter references them, so keys selected from user or
    filesystem input cannot accumulate in a long-lived process.
    """

    def __init__(self) -> None:
        self._entries: dict[K, _Entry] = {}
        self._guard = threading.Lock()
        self.active: Mapping[K, object] = MappingProxyType(self._entries)

    @contextlib.contextmanager
    def hold(
        self,
        key: K,
        *,
        checkpoint: Callable[[], object] | None = None,
    ) -> Iterator[None]:
        with self._guard:
            entry = self._entries.get(key)
            if entry is None:
                entry = self._entries[key] = _Entry()
            entry.users += 1
        acquired = False
        try:
            if checkpoint is None:
                entry.lock.acquire()
                acquired = True
            else:
                while not acquired:
                    checkpoint()
                    acquired = entry.lock.acquire(timeout=_LOCK_POLL_SECONDS)
            yield
        finally:
            if acquired:
                entry.lock.release()
            with self._guard:
                entry.users -= 1
                if entry.users == 0 and self._entries.get(key) is entry:
                    del self._entries[key]


__all__ = ["KeyedLocks"]
