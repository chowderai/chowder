"""Shared module-level Stage fixtures for pipeline-runtime tests."""

from __future__ import annotations

import os
import time
from collections.abc import Iterable, Iterator
from typing import Any

from chowder.pipeline import Stage, Tagged, WorkUnit


def add_one(x: int) -> int:
    return x + 1


def times_two(x: int) -> int:
    return x * 2


def minus_three(x: int) -> int:
    return x - 3


def busy_compute(x: int) -> int:
    """Deterministic CPU work used by pipeline fixtures."""
    acc = 0
    for i in range(500_000):
        acc += i ^ x
    return acc


class BusyStage(Stage[int, int]):
    """CPU-bound transform; emits ``busy_compute(x)`` per input."""

    def run(self, stream: Iterable[int]) -> Iterator[int]:
        for x in stream:
            yield busy_compute(x)


class IntListExplode(Stage[WorkUnit[list[int]], WorkUnit[int]]):
    """Explode one parent into ordered children with parent_id, sequence, and
    total_in_parent set as in DecomposeStage. See engine-architecture.md,
    "Grain transitions", for the production contract."""

    def run(self, stream: Iterable[WorkUnit[list[int]]]) -> Iterator[WorkUnit[int]]:
        for parent in stream:
            children = list(parent.payload)
            for i, payload in enumerate(children):
                yield WorkUnit(
                    payload=payload,
                    parent_id=parent.unit_id,
                    sequence=i,
                    total_in_parent=len(children),
                )


class SumReduce(Stage[WorkUnit[int], WorkUnit[int]]):
    """Grain-fixture reduce: buffer by parent_id, emit the sum at the fence (the
    plain-Stage sibling of IntListExplode above; ReducerStage is the
    canonical production reduce)."""

    def run(self, stream: Iterable[WorkUnit[int]]) -> Iterator[WorkUnit[int]]:
        buffers: dict[str, list[WorkUnit[int]]] = {}
        for unit in stream:
            buf = buffers.setdefault(unit.parent_id, [])
            buf.append(unit)
            if len(buf) >= unit.total_in_parent:
                yield WorkUnit(
                    payload=sum(u.payload for u in buf),
                    parent_id=unit.parent_id,
                    sequence=0,
                    total_in_parent=1,
                )
                del buffers[unit.parent_id]


class DoubleEachUnit(Stage[WorkUnit[int], WorkUnit[int]]):
    def run(self, stream: Iterable[WorkUnit[int]]) -> Iterator[WorkUnit[int]]:
        for unit in stream:
            yield WorkUnit(
                payload=unit.payload * 2,
                parent_id=unit.parent_id,
                sequence=unit.sequence,
                total_in_parent=unit.total_in_parent,
                metadata=unit.metadata,
                unit_id=unit.unit_id,
            )


class EvenOddRouter(Stage[int, Tagged[int]]):
    def run(self, stream: Iterable[int]) -> Iterator[Tagged[int]]:
        for x in stream:
            yield Tagged("EVEN" if x % 2 == 0 else "ODD", x)


class TimesHundred(Stage[int, int]):
    def run(self, stream: Iterable[int]) -> Iterator[int]:
        for x in stream:
            yield x * 100


class PlusThousand(Stage[int, int]):
    def run(self, stream: Iterable[int]) -> Iterator[int]:
        for x in stream:
            yield x + 1000


class IdentityStrInt(Stage[int, int]):
    def run(self, stream: Iterable[int]) -> Iterator[int]:
        yield from stream


class RaisingStage(Stage[int, int]):
    """Raises on the first input item. Used to verify a Stage exception is
    SURFACED (not silently swallowed, leaving a truncated stream)."""

    def run(self, stream: Iterable[int]) -> Iterator[int]:
        for x in stream:
            raise ValueError(f"boom on {x}")
        yield 0  # only reachable for an empty stream; keeps this a generator


class UnwiredChannelStage(Stage[int, Any]):
    """Emits a Tagged value on a channel no downstream subscribes to, plus a
    plain value on the default channel. The unwired Tagged must be DROPPED
    (the runtime drops output on an unwired channel), not raise KeyError."""

    def run(self, stream: Iterable[int]) -> Iterator[Any]:
        for x in stream:
            yield Tagged("NOWHERE", -x)  # unwired channel -> must be dropped
            yield x  # default channel -> reaches the leaf sink


class SuicideStage(Stage[int, int]):
    """Legacy abnormal-worker-death fixture: ``os._exit`` bypasses cleanup and
    error/end-of-stream records. It was intended for multiprocess driver
    dead-worker detection; current tests do not call it."""

    def run(self, stream: Iterable[int]) -> Iterator[int]:
        import os

        for _ in stream:
            os._exit(42)
        yield 0  # only reachable for an empty stream; keeps this a generator


class SleeperStage(Stage[int, int]):
    """GIL-releasing per-item stall. Used by the native ``flume`` runtime tests to
    exercise real pipeline parallelism — ``time.sleep`` drops the GIL so
    multiple Sleeper threads can overlap."""

    def __init__(self, sleep_s: float = 0.01) -> None:
        self._sleep_s = sleep_s

    def run(self, stream: Iterable[int]) -> Iterator[int]:
        import time

        for x in stream:
            time.sleep(self._sleep_s)
            yield x


class PidStampBlockStage(Stage[int, int]):
    """Legacy parent-death fixture: write the PID to ``<dir>/<tag>.pid`` and
    block on an input item. It carries the directory and tag for spawn
    pickling; current tests do not call it."""

    def __init__(self, tmpdir: str, tag: str) -> None:
        self._tmpdir = tmpdir
        self._tag = tag

    def run(self, stream: Iterable[int]) -> Iterator[int]:
        import pathlib

        pathlib.Path(self._tmpdir, f"{self._tag}.pid").write_text(str(os.getpid()))
        for _ in stream:
            while True:  # Block indefinitely after receiving an item.
                time.sleep(0.05)
        yield 0  # Keeps this a generator; reached if the input is empty.
