"""Tests for bounded-in-flight ``ConcurrentMapStage`` mapping. Default ordered
mode preserves input/error positions; explicit unordered mode emits in
completion order. Both serial and concurrent execution are covered."""

from __future__ import annotations

import gc
import subprocess
import sys
import textwrap
import threading
import time
from typing import Any

import pytest
from chowder._native import WorkerSlots
from chowder.pipeline import ConcurrentMapStage, ErrorEnvelope, WorkUnit
from chowder.pipeline.concurrent_map import shared_worker_slots


class _Doubler(ConcurrentMapStage[Any, Any]):
    """Doubles ints; passes ErrorEnvelopes through. Smaller items sleep
    LONGER to encourage out-of-order completion —
    submission-order yielding must preserve input order regardless of scheduling."""

    _thread_name = "TestDoubler"

    def __init__(self, concurrency: int = 1, stagger: bool = False) -> None:
        self._concurrency = concurrency
        self._stagger = stagger

    def _process_one(self, item: Any) -> Any:
        if isinstance(item, ErrorEnvelope):
            return item
        if self._stagger:
            time.sleep((10 - item) * 0.003)  # smaller item -> longer sleep
        return item * 2


def _err() -> ErrorEnvelope[Any]:
    return ErrorEnvelope(
        item=WorkUnit(payload=0, parent_id="x"),
        exception=RuntimeError("boom"),
        stage_name="upstream",
    )


def test_serial_preserves_order_and_count() -> None:
    out = list(_Doubler(concurrency=1).run([1, 2, 3, 4]))
    assert out == [2, 4, 6, 8]


def test_concurrent_preserves_input_order_despite_staggered_completion() -> None:
    # Staggered sleeps encourage later items to finish first; output must still be
    # input order (the whole point of submission-order yielding).
    out = list(_Doubler(concurrency=4, stagger=True).run([1, 2, 3, 4, 5, 6, 7, 8]))
    assert out == [2, 4, 6, 8, 10, 12, 14, 16]


def test_concurrent_passes_error_envelope_through_in_position() -> None:
    err = _err()
    out = list(_Doubler(concurrency=2).run([1, 2, err, 3, 4]))
    # The envelope lands at its stream position; surrounding items are mapped.
    assert out == [2, 4, err, 6, 8]


class _UnorderedDoubler(_Doubler):
    """A stage whose consumer re-sequences its items opts into completion order."""

    _ordered = False


def test_unordered_yields_every_result_in_completion_order() -> None:
    # Durations do not determine completion order when worker starts are staggered
    # by the OS. Hold the head until a later result is actually observed instead.
    release_head = threading.Event()

    class GatedDoubler(_UnorderedDoubler):
        def _process_one(self, item: Any) -> Any:
            if item == 1:
                assert release_head.wait(5), "ready output remained blocked behind the head"
            return super()._process_one(item)

    stream = GatedDoubler(concurrency=4).run([1, 2, 3, 4])
    try:
        first = next(stream)
    finally:
        release_head.set()
    out = [first, *stream]
    assert sorted(out) == [2, 4, 6, 8]
    assert out[0] != 2, "the slowest head item was yielded first: the window is still ordered"


def test_unordered_still_drains_before_an_error_envelope() -> None:
    err = _err()
    out = list(_UnorderedDoubler(concurrency=2, stagger=True).run([1, 2, err, 3, 4]))
    assert sorted(out[:2]) == [2, 4]
    assert out[2] is err
    assert sorted(out[3:]) == [6, 8]


def test_serial_passes_error_envelope_through_in_position() -> None:
    err = _err()
    out = list(_Doubler(concurrency=1).run([1, err, 2]))
    assert out == [2, err, 4]


def test_serial_items_share_the_callers_context() -> None:
    """Serial calls preserve context changes between items and return them to the caller."""
    from contextvars import ContextVar

    count: ContextVar[int] = ContextVar("serial_stage_count", default=0)

    class Counter(ConcurrentMapStage[int, int]):
        _concurrency = 1

        def _process_one(self, item: int) -> int:
            count.set(count.get() + 1)
            return count.get()

    token = count.set(0)
    try:
        assert list(Counter().run([0, 0, 0])) == [1, 2, 3]
        assert count.get() == 3
    finally:
        count.reset(token)


def test_pooled_process_one_sees_the_cancel_token() -> None:
    """The pool threads must inherit the caller's context (cancel.py's
    propagation rule): a subclass polling ``is_cancelled()`` inside
    ``_process_one`` must observe the run's token in POOLED mode exactly as it
    does in serial mode — not a silently always-False read."""
    import threading

    from chowder._cancel import bind_cancel_token, is_cancelled

    class Probe(ConcurrentMapStage[int, bool]):
        _thread_name = "TestCancelProbe"

        def __init__(self, concurrency: int) -> None:
            self._concurrency = concurrency

        def _process_one(self, item: int) -> bool:
            return is_cancelled()

    token = threading.Event()
    token.set()
    bind_cancel_token(token)
    try:
        assert all(Probe(concurrency=1).run(range(4))), "serial mode must see the token"
        assert all(Probe(concurrency=4).run(range(8))), "pooled mode must see the token"
    finally:
        bind_cancel_token(None)


def test_concurrency_is_bounded_and_real() -> None:
    """Directly measure the concurrency floor and ceiling: N items run at once, never more.

    Order, error position and cancel-token propagation all pass identically on a serial
    implementation — so these checks alone cannot establish the exact concurrency bound:

    - **The floor** is the barrier. It releases only when N calls are inside ``_process_one``
      simultaneously, so anything less concurrent times out and raises rather than passing.
    - **The ceiling** is the peak counter. An unbounded dispatcher would admit all 12 items at once.

    Blocking-bound, not timing-bound: the threads are parked on the barrier, not competing for CPU,
    so this holds on a 2-core CI box as well as a 10-core one.
    """
    import threading

    n = 4
    barrier = threading.Barrier(n, timeout=10.0)
    lock = threading.Lock()
    live = 0
    peak = 0

    class _Barriered(ConcurrentMapStage[Any, Any]):
        _thread_name = "TestBarriered"
        _concurrency = n

        def _process_one(self, item: Any) -> Any:
            nonlocal live, peak
            with lock:
                live += 1
                peak = max(peak, live)
            barrier.wait()  # BrokenBarrierError on timeout => fewer than n ran together
            with lock:
                live -= 1
            return item

    items = list(range(12))  # 3 full groups of n
    out = list(_Barriered().run(iter(items)))

    assert out == items
    assert peak == n, f"expected exactly {n} in flight, peaked at {peak}"


# --- Dispatcher lifecycle characterization -----------------------------------------------------
# These pin the dispatcher's observable contract independently of how it maps calls onto OS
# threads: input is pulled at most one item past the window, the original exception surfaces,
# a closed pipeline's in-flight calls observe cancellation, per-item Python state is isolated, and
# no dispatcher thread outlives its stage.


def _thread_names() -> list[str]:
    """OS thread names of this process (Linux only: Rust threads are invisible to ``threading``)."""
    import os
    from pathlib import Path

    names = []
    for task in Path(f"/proc/{os.getpid()}/task").iterdir():
        try:
            names.append((task / "comm").read_text().strip())
        except OSError:
            continue  # the thread exited while listing
    return names


_needs_procfs = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="thread names are read from /proc"
)


def _wait_until(predicate: Any, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


@pytest.mark.parametrize("ordered", [True, False])
def test_input_is_pulled_at_most_one_item_past_the_window(ordered: bool) -> None:
    n = 3
    release = threading.Event()
    entered = threading.Semaphore(0)
    pulled = 0

    class Held(ConcurrentMapStage[int, int]):
        _concurrency = n
        _ordered = ordered

        def _process_one(self, item: int) -> int:
            entered.release()
            assert release.wait(10)
            return item

    def source() -> Any:
        nonlocal pulled
        for item in range(10):
            pulled += 1
            yield item

    stream = Held().run(source())
    out: list[int] = []
    consumer = threading.Thread(target=lambda: out.extend(stream))
    consumer.start()
    try:
        for _ in range(n):
            assert entered.acquire(timeout=5), "the window did not fill"
        time.sleep(0.2)  # give an unbounded dispatcher the chance to over-pull
        assert pulled == n + 1, f"pulled {pulled} items with a window of {n}"
    finally:
        release.set()
        consumer.join(10)
    assert sorted(out) == list(range(10))


@pytest.mark.parametrize("ordered", [True, False])
def test_the_original_exception_propagates_and_stops_the_stream(ordered: bool) -> None:
    class Boom(ValueError):
        pass

    class Failing(ConcurrentMapStage[int, int]):
        _concurrency = 3
        _ordered = ordered

        def _process_one(self, item: int) -> int:
            if item == 4:
                raise Boom("item 4 failed")
            return item

    out: list[int] = []
    with pytest.raises(Boom, match="item 4 failed"):
        for value in Failing().run(range(20)):
            out.append(value)
    assert 4 not in out
    assert len(out) < 20


def test_pipeline_close_cancels_in_flight_calls() -> None:
    from chowder import _native
    from chowder._cancel import is_cancelled
    from chowder.pipeline import Pipeline

    n = 3
    entered = threading.Semaphore(0)
    observed = threading.Semaphore(0)

    class Polling(ConcurrentMapStage[Any, Any]):
        _concurrency = n

        def _process_one(self, item: Any) -> Any:
            entered.release()
            deadline = time.monotonic() + 10
            while not is_cancelled():
                assert time.monotonic() < deadline, "close() never reached the in-flight call"
                time.sleep(0.005)
            observed.release()
            return item

    run = _native.run_pipeline(Pipeline.linear([Polling()]), list(range(10)))
    for _ in range(n):
        assert entered.acquire(timeout=5)
    before = time.monotonic()
    run.close()
    assert time.monotonic() - before < 1, "close must not wait for in-flight calls"
    for _ in range(n):
        assert observed.acquire(timeout=5), "an in-flight call did not observe cancellation"


def test_each_pooled_call_gets_its_own_context_copy_and_thread_state() -> None:
    """A call never sees context variables or ``threading.local`` values set by an earlier call."""
    from contextvars import ContextVar

    marker: ContextVar[int | None] = ContextVar("pooled_marker", default=None)
    local = threading.local()

    class Leaky(ConcurrentMapStage[int, tuple[Any, Any]]):
        _concurrency = 2

        def _process_one(self, item: int) -> tuple[Any, Any]:
            seen = (marker.get(), getattr(local, "value", None))
            marker.set(item)
            local.value = item
            return seen

    out = list(Leaky().run(range(40)))
    assert out == [(None, None)] * 40
    assert marker.get() is None


@_needs_procfs
def test_dispatcher_threads_retire_after_the_stream_completes() -> None:
    class Named(ConcurrentMapStage[int, int]):
        _thread_name = "TestRetireDone"
        _concurrency = 4

        def _process_one(self, item: int) -> int:
            return item

    stream = Named().run(range(50))
    assert sorted(stream) == list(range(50))
    del stream
    gc.collect()
    assert _wait_until(lambda: "TestRetireDone" not in _thread_names()), _thread_names()


@_needs_procfs
def test_dispatcher_threads_retire_after_an_abandoned_stream() -> None:
    release = threading.Event()

    class Named(ConcurrentMapStage[int, int]):
        _thread_name = "TestRetireDrop"
        _concurrency = 4
        _ordered = False

        def _process_one(self, item: int) -> int:
            if item:
                assert release.wait(10)
            return item

    stream = Named().run(range(50))
    assert next(stream) == 0
    del stream
    gc.collect()
    release.set()
    assert _wait_until(lambda: "TestRetireDrop" not in _thread_names()), _thread_names()


@_needs_procfs
def test_pipeline_dispatcher_threads_retire_after_close() -> None:
    from chowder import _native
    from chowder._cancel import is_cancelled
    from chowder.pipeline import Pipeline

    class Named(ConcurrentMapStage[Any, Any]):
        _thread_name = "TestRetireClose"
        _concurrency = 3

        def _process_one(self, item: Any) -> Any:
            while not is_cancelled():
                time.sleep(0.005)
            return item

    run = _native.run_pipeline(Pipeline.linear([Named()]), list(range(10)))
    assert _wait_until(lambda: "TestRetireClose" in _thread_names())
    run.close()
    del run
    gc.collect()
    assert _wait_until(lambda: "TestRetireClose" not in _thread_names()), _thread_names()


def test_process_exit_with_a_retained_partially_consumed_stream() -> None:
    """Exit must not wait on a stage whose iterator the program still references."""
    code = textwrap.dedent(
        """
        from chowder.pipeline.concurrent_map import ConcurrentMapStage

        class Map(ConcurrentMapStage):
            _concurrency = 3
            def _process_one(self, item):
                return item

        stream = Map().run(iter(range(100)))
        assert next(stream) == 0
        print("retained", flush=True)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "retained"


@pytest.mark.parametrize("ordered", [True, False])
def test_calls_reuse_at_most_concurrency_threads(ordered: bool) -> None:
    """Calls run on long-lived workers, not a thread per item, and never on more than the window."""
    native_ids: list[int] = []

    class Recording(ConcurrentMapStage[int, int]):
        _concurrency = 3
        _ordered = ordered

        def _process_one(self, item: int) -> int:
            native_ids.append(threading.get_native_id())
            time.sleep(0.001)
            return item

    assert sorted(Recording().run(range(60))) == list(range(60))
    assert len(native_ids) == 60
    assert 1 <= len(set(native_ids)) <= 3, f"{len(set(native_ids))} distinct worker threads"


@_needs_procfs
def test_a_retained_exhausted_stream_releases_its_workers() -> None:
    """End of input with nothing in flight retires the workers even while the iterator lives."""

    class Named(ConcurrentMapStage[int, int]):
        _thread_name = "TestRetainEnd"
        _concurrency = 4

        def _process_one(self, item: int) -> int:
            return item

    stream = Named().run(range(30))
    assert sorted(stream) == list(range(30))
    assert _wait_until(lambda: "TestRetainEnd" not in _thread_names()), _thread_names()
    del stream


@_needs_procfs
def test_a_retained_failed_stream_releases_its_workers() -> None:
    class Failing(ConcurrentMapStage[int, int]):
        _thread_name = "TestRetainErr"
        _concurrency = 4

        def _process_one(self, item: int) -> int:
            if item == 5:
                raise ValueError("item 5 failed")
            return item

    stream = Failing().run(range(30))
    with pytest.raises(ValueError, match="item 5 failed"):
        for _ in stream:
            pass
    assert _wait_until(lambda: "TestRetainErr" not in _thread_names()), _thread_names()
    del stream


def test_calls_past_the_persistent_workers_run_on_one_shot_threads() -> None:
    """``_persistent_slots`` bounds reuse without narrowing the window."""
    import collections

    n = 3
    barrier = threading.Barrier(n, timeout=10.0)
    native_ids: list[int] = []

    class Capped(ConcurrentMapStage[int, int]):
        _concurrency = n
        _persistent_slots = WorkerSlots(1)

        def _process_one(self, item: int) -> int:
            native_ids.append(threading.get_native_id())
            barrier.wait()  # the full window still runs at once
            return item

    assert list(Capped().run(range(30))) == list(range(30))
    reused = collections.Counter(native_ids).most_common(1)[0][1]
    assert reused == 10, "the one long-lived worker should take one call of every window"


def _wait_for_slots(slots: WorkerSlots, expected: int) -> bool:
    return _wait_until(lambda: slots.available == expected)


def test_concurrent_runs_share_one_long_lived_worker_budget() -> None:
    """Runs holding the same slots never retain more workers than it, whatever each run's window."""
    runs, window, budget = 4, 3, 5
    slots = WorkerSlots(budget)
    lock = threading.Lock()
    calls: dict[int, int] = {}
    snapshot: list[tuple[int, int]] = []

    def reused() -> int:
        return sum(1 for count in calls.values() if count > 1)

    # Every run's first window is in flight at once, then its second: at the second barrier no run
    # has finished, so no slot has come back, and each thread has run at most two calls. Each call
    # runs in a fresh Python thread state, so the native thread id, not ``threading.local``,
    # identifies a reused worker.
    first = threading.Barrier(runs * window, timeout=10.0)
    second = threading.Barrier(
        runs * window, timeout=10.0, action=lambda: snapshot.append((reused(), slots.available))
    )

    class Shared(ConcurrentMapStage[int, int]):
        _concurrency = window
        _persistent_slots = slots

        def _process_one(self, item: int) -> int:
            with lock:
                ident = threading.get_native_id()
                calls[ident] = calls.get(ident, 0) + 1
            if item < window:
                first.wait()
            elif item < 2 * window:
                second.wait()
            return item

    results: list[list[int]] = []

    def consume() -> None:
        results.append(list(Shared().run(range(30))))

    threads = [threading.Thread(target=consume) for _ in range(runs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert results == [list(range(30))] * runs
    # Only the budget's workers ran a second call; every other call had a fresh thread.
    assert snapshot == [(budget, 0)]
    assert _wait_for_slots(slots, budget), slots.available


def test_a_failed_run_returns_its_slots() -> None:
    slots = WorkerSlots(2)

    class Failing(ConcurrentMapStage[int, int]):
        _concurrency = 2
        _persistent_slots = slots

        def _process_one(self, item: int) -> int:
            if item == 7:
                raise ValueError("item 7 failed")
            return item

    stream = Failing().run(range(30))
    with pytest.raises(ValueError, match="item 7 failed"):
        for _ in stream:
            pass
    assert _wait_for_slots(slots, 2), slots.available
    del stream


def test_a_zero_budget_runs_every_call_on_a_one_shot_thread() -> None:
    native_ids: list[int] = []

    class NoReuse(ConcurrentMapStage[int, int]):
        _concurrency = 2
        _persistent_slots = WorkerSlots(0)

        def _process_one(self, item: int) -> int:
            native_ids.append(threading.get_native_id())
            return item

    assert sorted(NoReuse().run(range(20))) == list(range(20))
    assert len(native_ids) == 20


def test_named_budgets_are_shared_at_the_smallest_size() -> None:
    first = shared_worker_slots("test-budget-shared", 5)
    assert shared_worker_slots("test-budget-shared", 7) is first
    assert (first.capacity, first.available) == (5, 5), "a larger plan never raises it"
    assert shared_worker_slots("test-budget-shared", 2) is first
    assert (first.capacity, first.available) == (2, 2), "a smaller plan lowers it"
    assert shared_worker_slots("test-budget-other", 1) is not first


def test_a_shrink_retires_held_slots_as_their_workers_leave() -> None:
    """Slots held when a smaller plan arrives stay with their workers; the pool then grants only
    the new capacity."""
    slots = WorkerSlots(3)
    gate = threading.Event()
    started = threading.Barrier(4, timeout=10.0)

    class Holding(ConcurrentMapStage[int, int]):
        _concurrency = 3
        _persistent_slots = slots

        def _process_one(self, item: int) -> int:
            if item < 3:
                started.wait()
                gate.wait(timeout=10.0)
            return item

    out: list[int] = []
    consumer = threading.Thread(target=lambda: out.extend(Holding().run(range(3))))
    consumer.start()
    started.wait()  # all three slots are held
    slots.shrink_to(1)
    assert (slots.capacity, slots.available) == (1, 0)
    gate.set()
    consumer.join(timeout=10.0)
    assert sorted(out) == [0, 1, 2]
    assert _wait_for_slots(slots, 1), slots.available


@_needs_procfs
def test_a_retained_stream_whose_input_raised_releases_its_workers() -> None:
    """An error from the input iterator retires the workers, like one from the stage."""
    slots = WorkerSlots(4)

    class Named(ConcurrentMapStage[int, int]):
        _thread_name = "TestRetainUp"
        _concurrency = 4
        _persistent_slots = slots

        def _process_one(self, item: int) -> int:
            return item

    def upstream() -> Any:
        yield from range(10)
        raise RuntimeError("upstream failed")

    stream = Named().run(upstream())
    seen: list[int] = []
    with pytest.raises(RuntimeError, match="upstream failed"):
        for item in stream:
            seen.append(item)
    assert seen, "the input yielded items before it raised"
    assert _wait_until(lambda: "TestRetainUp" not in _thread_names()), _thread_names()
    assert _wait_for_slots(slots, 4), slots.available
    # Like a generator that raised, the run is finished.
    assert list(stream) == []
    del stream
