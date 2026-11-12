"""Process-local keyed-lock cancellation and cleanup behavior."""

from __future__ import annotations

import threading

from chowder._keyed_lock import KeyedLocks


def test_keyed_lock_polls_checkpoint_while_waiting() -> None:
    locks = KeyedLocks[str]()
    checkpointed = threading.Event()
    cancelled = threading.Event()
    errors: list[BaseException] = []

    class StopWaiting(Exception):
        pass

    def checkpoint() -> None:
        checkpointed.set()
        if cancelled.is_set():
            raise StopWaiting

    def wait_for_lock() -> None:
        try:
            with locks.hold("artifact", checkpoint=checkpoint):
                raise AssertionError("cancelled waiter acquired the lock")
        except BaseException as error:
            errors.append(error)

    with locks.hold("artifact"):
        waiter = threading.Thread(target=wait_for_lock)
        waiter.start()
        assert checkpointed.wait(timeout=1)
        cancelled.set()
        waiter.join(timeout=1)

        assert not waiter.is_alive()
        assert len(errors) == 1
        assert isinstance(errors[0], StopWaiting)

    assert locks.active == {}
