"""Cancelable cross-process locking for Chowder-owned cache mutations."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout

_LOCK_POLL_SECONDS = 0.1


@contextmanager
def interprocess_lock(
    path: Path,
    *,
    checkpoint: Callable[[], object] | None = None,
) -> Iterator[None]:
    """Hold one filesystem lock, polling ``checkpoint`` while another process owns it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(path)
    while True:
        try:
            lock.acquire(timeout=_LOCK_POLL_SECONDS)
            break
        except Timeout:
            if checkpoint is not None:
                checkpoint()
    try:
        yield
    finally:
        lock.release()


__all__ = ["interprocess_lock"]
