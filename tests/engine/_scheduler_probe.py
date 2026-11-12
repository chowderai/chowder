"""Deterministic probes for scheduler structure in the hermetic engine tests."""

from __future__ import annotations

import threading
from collections.abc import Iterable


class WindowSaturationGate:
    """Hold the first callbacks until the configured concurrency window is full.

    Reaching ``target`` proves that many callbacks were simultaneously active: every earlier
    callback is still blocked inside ``arrive`` when the last one enters. A scheduler capped below
    ``target`` hits the timeout and records an error before any callback is released. The timeout
    is a deadlock guard, not a scheduling-speed assertion.
    """

    def __init__(self, target: int) -> None:
        if target < 1:
            raise ValueError("WindowSaturationGate target must be positive")
        self.target = target
        self.arrivals = 0
        self.errors: list[str] = []
        self._condition = threading.Condition()

    def arrive(self) -> None:
        with self._condition:
            self.arrivals += 1
            self._condition.notify_all()
            saturated = self._condition.wait_for(
                lambda: self.arrivals >= self.target,
                timeout=10.0,
            )
            if not saturated:
                self.errors.append(
                    f"window stalled at {self.arrivals}/{self.target} concurrent callbacks"
                )


class CrossSeamGate:
    """Prove that every route starts together and crosses one input-batch seam.

    Row 0 for each route remains inside its callback until all routes have started row 0 and the
    same route has received row 1 from the next input batch. A batch-synchronous scheduler cannot
    satisfy the second condition; a round-robin multi-model scheduler cannot satisfy the first.

    Each ``arrive`` call must run on an independent worker. If a row-1 HTTP handler wins the thread
    race, it waits for row 0 so the callbacks genuinely overlap. ``Condition.wait_for`` releases
    the GIL while blocked, allowing other handlers to advance the gate on a constrained runner. The
    timeout is only a deadlock guard for a broken scheduler, never a throughput threshold.
    """

    def __init__(self, routes: Iterable[str]) -> None:
        self.routes = frozenset(routes)
        if not self.routes:
            raise ValueError("CrossSeamGate requires at least one route")

        self._condition = threading.Condition()
        self.first_started: set[str] = set()
        self.second_started: set[str] = set()
        self.crossed: set[str] = set()
        self.errors: list[str] = []

    def arrive(self, route: str, row: int) -> None:
        with self._condition:
            if route not in self.routes:
                self.errors.append(f"unexpected route {route!r}")
                self._condition.notify_all()
                return

            if row == 1:
                self.second_started.add(route)
                self._condition.notify_all()
                first_arrived = self._condition.wait_for(
                    lambda: route in self.first_started,
                    timeout=10.0,
                )
                if not first_arrived:
                    self.errors.append(f"{route} row 1 stalled waiting for row 0")
                return

            if row != 0:
                self.errors.append(f"unexpected {route} row {row}")
                self._condition.notify_all()
                return

            self.first_started.add(route)
            self._condition.notify_all()
            crossed = self._condition.wait_for(
                lambda: self.first_started >= self.routes and route in self.second_started,
                timeout=10.0,
            )
            if crossed:
                # Row 0 is still inside this callback, so row 1 necessarily started before row 0
                # completed: direct evidence that this route crossed the input-batch seam.
                self.crossed.add(route)
            else:
                self.errors.append(
                    f"{route} stalled: first_started={sorted(self.first_started)}, "
                    f"second_started={sorted(self.second_started)}"
                )
