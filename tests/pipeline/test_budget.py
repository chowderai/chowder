"""``RowBudget`` — the per-stream row quota behind LIMIT pushdown."""

from __future__ import annotations

import threading

import pytest
from chowder.pipeline import RowBudget


def test_take_grants_min_of_request_and_remaining() -> None:
    budget = RowBudget(10)
    assert budget.take(3) == 3
    assert budget.remaining == 7
    assert budget.take(100) == 7
    assert budget.remaining == 0
    assert budget.take(5) == 0
    assert budget.exhausted


def test_take_zero_is_a_noop() -> None:
    budget = RowBudget(4)
    assert budget.take(0) == 0
    assert budget.remaining == 4


def test_zero_total_starts_exhausted() -> None:
    assert RowBudget(0).exhausted


def test_refund_returns_a_failed_claim() -> None:
    budget = RowBudget(5)
    granted = budget.take(5)
    assert budget.exhausted
    budget.refund(granted)
    assert budget.remaining == 5
    assert not budget.exhausted


def test_negative_arguments_raise() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        RowBudget(-1)
    budget = RowBudget(1)
    with pytest.raises(ValueError, match=">= 0"):
        budget.take(-1)
    with pytest.raises(ValueError, match=">= 0"):
        budget.refund(-1)


def test_counter_overflow_is_a_value_error_not_wrapped_state() -> None:
    budget = RowBudget((1 << 63) - 1)
    with pytest.raises(ValueError, match="overflows"):
        budget.grant(1)
    assert budget.remaining == (1 << 63) - 1


def test_non_finite_wait_timeout_is_a_value_error_not_rust_panic() -> None:
    budget = RowBudget(0, growable=True)
    with pytest.raises(ValueError, match="finite"):
        budget.wait_until_available(float("inf"))


def test_concurrent_takes_never_overgrant() -> None:
    """N threads hammering ``take(1)`` must collectively receive exactly the
    initial total — no double-grants, no negative remainder."""
    total = 200
    budget = RowBudget(total)
    granted: list[int] = []
    lock = threading.Lock()
    start = threading.Barrier(8)

    def _claim() -> None:
        start.wait()
        while True:
            got = budget.take(1)
            if got == 0:
                return
            with lock:
                granted.append(got)

    threads = [threading.Thread(target=_claim) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(granted) == total
    assert budget.remaining == 0


def test_growable_grant_wakes_waiter() -> None:
    budget = RowBudget(0, growable=True)
    entered = threading.Event()
    result: list[bool] = []

    def _wait() -> None:
        entered.set()
        result.append(budget.wait_until_available(timeout=30.0))

    t = threading.Thread(target=_wait)
    t.start()
    assert entered.wait(timeout=5.0), "waiter thread did not start"
    budget.grant(3)
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert result == [True]
    assert budget.remaining == 3


def test_growable_flag_and_default() -> None:
    assert RowBudget(1).growable is False
    assert RowBudget(0, growable=True).growable is True
