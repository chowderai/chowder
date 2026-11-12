"""Cross-process cache-lock polling and release behavior."""

from __future__ import annotations

import threading
from pathlib import Path

from chowder._cache._locks import interprocess_lock
from filelock import FileLock


def test_interprocess_lock_polls_checkpoint_while_waiting(tmp_path: Path) -> None:
    lock_path = tmp_path / "artifact.lock"
    owner = FileLock(lock_path)
    owner.acquire()
    checkpointed = threading.Event()
    acquired = threading.Event()

    def wait_for_lock() -> None:
        with interprocess_lock(lock_path, checkpoint=checkpointed.set):
            acquired.set()

    waiter = threading.Thread(target=wait_for_lock)
    waiter.start()
    assert checkpointed.wait(timeout=1)
    assert not acquired.is_set()
    owner.release()
    waiter.join(timeout=1)

    assert acquired.is_set()
    assert not waiter.is_alive()
