"""Bounded blob prefetch: ordering, ready-first scheduling, and shared teardown semantics."""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest
from chowder._cancel import QueryCancelledError, bind_cancel_token, reset_cancel_token
from chowder.arrow._producer import shared


def test_concurrent_map_preserves_order_and_runs_concurrently() -> None:
    cur = 0
    peak = 0
    lock = threading.Lock()
    window_full = threading.Barrier(4, timeout=5)

    def fn(i: int) -> int:
        nonlocal cur, peak
        with lock:
            cur += 1
            peak = max(peak, cur)
        window_full.wait()
        with lock:
            cur -= 1
        return i * 10

    out = list(shared._concurrent_map(range(20), fn, window=4))
    assert out == [i * 10 for i in range(20)], (
        "results in submission order regardless of finish order"
    )
    assert peak == 4, f"did not fill the four-worker window (peak in-flight={peak})"


def test_concurrent_map_window_one_is_serial() -> None:
    """window<=1 is the exact serial loop — called one at a time, in order (today's behavior)."""
    seen: list[int] = []

    def fn(i: int) -> int:
        seen.append(i)  # a serial run appends strictly in order (no interleave)
        return i

    out = list(shared._concurrent_map(range(5), fn, window=1))
    assert out == [0, 1, 2, 3, 4]
    assert seen == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("mode", ["fixed", "dynamic", "widen"])
@pytest.mark.parametrize("terminal", ["drain", "close", "error"])
def test_serial_map_closes_owned_source(mode: str, terminal: str) -> None:
    class Source:
        closed = 0
        index = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self.index == 3:
                raise StopIteration
            self.index += 1
            return self.index

        def close(self):
            self.closed += 1

    source = Source()

    def work(value):
        if terminal == "error":
            raise ValueError("work failed")
        return value

    def capacity():
        return 2 if mode == "widen" and source.index else 1

    results = shared._concurrent_map(source, work, window=1 if mode == "fixed" else capacity)
    if terminal == "error":
        with pytest.raises(ValueError, match="work failed"):
            next(results)
    elif terminal == "close":
        assert next(results) == 1
        results.close()
    else:
        assert list(results) == [1, 2, 3]
    assert source.closed == 1


def test_concurrent_map_keeps_borrowed_input_on_its_owner_thread() -> None:
    """Decoder inputs borrow native containers closed by the caller's ExitStack."""
    owner = threading.get_ident()
    processing = threading.Barrier(2, timeout=5)

    def inputs() -> Iterator[int]:
        for value in range(4):
            assert threading.get_ident() == owner, "borrowed native input moved off its owner"
            yield value

    def work(value: int) -> int:
        assert threading.get_ident() != owner
        processing.wait()
        return value

    assert list(shared._concurrent_map(inputs(), work, window=2)) == [0, 1, 2, 3]


@pytest.mark.parametrize("capacity", [0, 1, 4])
@pytest.mark.parametrize("dynamic", [False, True])
def test_unordered_map_flushes_partial_results_before_waiting(capacity: int, dynamic: bool) -> None:
    """A slow operation cannot withhold the preceding partial output group."""
    delivered = threading.Event()
    pending: list[int] = []
    rows: list[int] = []

    def work(value: int) -> int:
        if value == 1:
            assert delivered.wait(3), "map waited for a source before flushing ready output"
        return value

    def flush() -> None:
        rows.extend(pending)
        pending.clear()
        if 0 in rows:
            delivered.set()

    window = (lambda: capacity) if dynamic else capacity
    try:
        for result in shared._concurrent_map(
            [0, 1], work, window=window, ordered=False, on_idle=flush
        ):
            pending.append(result)
        flush()
        assert rows == [0, 1]
    finally:
        delivered.set()


def test_map_idle_flush_rejects_ordered_mode() -> None:
    with pytest.raises(ValueError, match="completion-order"):
        list(shared._concurrent_map([], lambda value: value, window=2, on_idle=lambda: None))


def test_concurrent_map_widens_only_after_effective_capacity() -> None:
    """A dynamic window proves one item serially, then adopts the newly effective capacity."""
    capacity = 1
    peak = 0
    active = 0
    lock = threading.Lock()
    widened = threading.Barrier(3, timeout=5)

    def work(value: int) -> int:
        nonlocal active, capacity, peak
        with lock:
            active += 1
            peak = max(peak, active)
        if value == 0:
            capacity = 3
        else:
            widened.wait()
        with lock:
            active -= 1
        return value

    result = list(shared._concurrent_map(range(4), work, window=lambda: capacity))

    assert result == [0, 1, 2, 3]
    assert peak == 3


def test_concurrent_map_discards_current_result_on_stop() -> None:
    """A stop raised while polling the popped/current future retains ownership until it finishes."""
    stop = threading.Event()
    workers_started = threading.Barrier(3, timeout=5)
    current_started = threading.Event()
    release_current = threading.Event()
    all_discarded = threading.Event()
    discarded: list[int] = []

    def work(value: int) -> int:
        workers_started.wait()
        if value == 0:
            current_started.set()
            release_current.wait(timeout=5)
        return value

    def discard(value: int) -> None:
        discarded.append(value)
        if len(discarded) == 2:
            all_discarded.set()

    results = shared._concurrent_map(range(2), work, window=2, stop=stop, discard=discard)
    consumed: list[int] = []
    consumer = threading.Thread(target=lambda: consumed.extend(results), daemon=True)
    consumer.start()

    workers_started.wait()
    assert current_started.wait(timeout=5)
    stop.set()
    consumer.join(timeout=5)
    assert not consumer.is_alive(), "stop did not release the consumer promptly"
    assert consumed == []

    release_current.set()
    assert all_discarded.wait(timeout=5), "the popped future escaped discard ownership"
    assert sorted(discarded) == [0, 1]


def test_ready_first_refills_without_waiting_for_slow_first_item() -> None:
    release = threading.Event()
    replacement_started = threading.Event()
    pulled: list[int] = []

    def items() -> Iterator[int]:
        for value in range(100):
            pulled.append(value)
            yield value

    def work(value: int) -> int:
        if value == 2:
            replacement_started.set()
        if value != 1:
            assert release.wait(timeout=5), "test did not release pending work"
        return value

    results = shared._concurrent_map(items(), work, window=2, ordered=False)
    try:
        assert next(results) == 1, "a slow first download held up a ready result"
        assert replacement_started.wait(timeout=5), "the free download slot was not refilled"
        assert pulled == [0, 1, 2], "a paused consumer must not drain the remaining source list"
    finally:
        results.close()
        release.set()


@pytest.mark.parametrize("ordered", [True, False])
def test_concurrent_map_serial_mode_preserves_order_and_context(ordered: bool) -> None:
    context = contextvars.ContextVar("prefetch-test", default="missing")
    token = context.set("query")
    try:
        results = list(
            shared._concurrent_map(
                range(5), lambda i: (i, context.get()), window=1, ordered=ordered
            )
        )
    finally:
        context.reset(token)
    assert results == [(i, "query") for i in range(5)]


@pytest.mark.parametrize("ordered", [True, False])
def test_concurrent_map_fills_window_and_copies_context_per_worker(ordered: bool) -> None:
    context = contextvars.ContextVar("prefetch-test", default="missing")
    barrier = threading.Barrier(4, timeout=5)

    def work(value: int) -> tuple[int, str]:
        inherited = context.get()
        context.set(str(value))  # must not leak to sibling calls, even on a reused worker thread
        barrier.wait()
        return value, inherited

    token = context.set("query")
    try:
        results = list(shared._concurrent_map(range(12), work, window=4, ordered=ordered))
        assert context.get() == "query"
    finally:
        context.reset(token)
    assert sorted(results) == [(i, "query") for i in range(12)]


@pytest.mark.parametrize("cancel_query", [False, True], ids=["stop", "query-cancel"])
def test_ready_first_cancel_does_not_wait_for_running_reads(cancel_query: bool) -> None:
    release = threading.Event()
    cancelled = threading.Event()
    stop = threading.Event()
    started = threading.Barrier(3, timeout=5)
    discarded = threading.Barrier(3, timeout=5)
    consumed: list[int] = []
    errors: list[BaseException] = []

    def work(value: int) -> int:
        started.wait()
        assert release.wait(timeout=5)
        return value

    results = shared._concurrent_map(
        range(2), work, window=2, ordered=False, stop=stop, discard=lambda _: discarded.wait()
    )

    def consume() -> None:
        binding = bind_cancel_token(cancelled)
        try:
            consumed.extend(results)
        except BaseException as exc:
            errors.append(exc)
        finally:
            reset_cancel_token(binding)

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    try:
        started.wait()
        (cancelled if cancel_query else stop).set()
        consumer.join(timeout=2)
        assert not consumer.is_alive(), "cancellation waited for an in-flight read"
        assert consumed == []
        # A local stop (LIMIT) ends quietly; a query cancellation is never a clean end.
        if cancel_query:
            assert len(errors) == 1 and isinstance(errors[0], QueryCancelledError)
        else:
            assert errors == []
    finally:
        stop.set()
        release.set()
        consumer.join(timeout=5)
    discarded.wait()  # every late result is still owned and explicitly discarded


def test_ready_first_propagates_read_failure_while_another_read_is_blocked() -> None:
    release = threading.Event()

    def work(value: int) -> int:
        if value == 0:
            assert release.wait(timeout=5)
            return value
        raise OSError("download failed")

    results = shared._concurrent_map(range(2), work, window=2, ordered=False)
    try:
        with pytest.raises(OSError, match="download failed"):
            next(results)
    finally:
        results.close()
        release.set()


@pytest.mark.parametrize("ordered", [True, False])
def test_concurrent_map_propagates_read_timeout_instead_of_polling_forever(ordered: bool) -> None:
    stop = threading.Event()
    errors: list[BaseException] = []

    def work(_: int) -> int:
        raise TimeoutError("socket read timed out")

    def consume() -> None:
        try:
            list(shared._concurrent_map([0], work, window=2, ordered=ordered, stop=stop))
        except BaseException as exc:
            errors.append(exc)

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    try:
        consumer.join(timeout=2)
        assert not consumer.is_alive(), "a completed read timeout was treated as a pending future"
        assert len(errors) == 1 and isinstance(errors[0], TimeoutError)
        assert str(errors[0]) == "socket read timed out"
    finally:
        stop.set()
        consumer.join(timeout=5)


@pytest.mark.parametrize("ordered", [True, False])
def test_concurrent_map_closes_only_unconsumed_results(ordered: bool) -> None:
    release = threading.Event()
    started = threading.Barrier(3, timeout=5)
    discarded: list[int] = []
    all_discarded = threading.Event()

    def work(value: int) -> int:
        started.wait()
        if value:
            assert release.wait(timeout=5)
        return value

    def discard(value: int) -> None:
        discarded.append(value)
        if len(discarded) == 2:
            all_discarded.set()

    results = shared._concurrent_map(range(3), work, window=3, ordered=ordered, discard=discard)
    try:
        assert next(results) == 0
        results.close()
    finally:
        release.set()
        results.close()
    assert all_discarded.wait(timeout=5)
    assert sorted(discarded) == [1, 2], "yielded results belong to the consumer, not the map"


def test_ready_first_listing_error_preserves_result_ownership() -> None:
    discarded: list[int] = []
    delivered: list[int] = []
    produced: list[int] = []
    both_produced = threading.Barrier(2, timeout=5)
    accounted = threading.Event()

    def discard(value: int) -> None:
        discarded.append(value)
        if len(delivered) + len(discarded) == 2:
            accounted.set()

    def items() -> Iterator[int]:
        yield 0
        yield 1
        raise OSError("listing failed")

    def work(value: int) -> int:
        produced.append(value)
        both_produced.wait()
        return value

    results = shared._concurrent_map(
        items(), work, window=2, ordered=False, discard=discard, input_on_worker=True
    )
    with pytest.raises(OSError, match="listing failed"):
        for value in results:
            delivered.append(value)
            if len(delivered) + len(discarded) == 2:
                accounted.set()
    # Listing now advances on a bounded worker, so a ready result may legitimately precede the
    # later input error. Every successful result belongs to exactly one side of that boundary.
    assert sorted(produced) == [0, 1]
    assert accounted.wait(2)
    assert sorted(delivered + discarded) == [0, 1]
    assert not set(delivered).intersection(discarded)


@pytest.mark.parametrize("ordered", [False, True])
def test_blocked_listing_does_not_hold_ready_result_or_close_live_iterator(ordered: bool) -> None:
    reading_next = threading.Event()
    release_next = threading.Event()
    listing_closed = threading.Event()
    processed: list[int] = []

    def sources() -> Iterator[int]:
        try:
            yield 0
            reading_next.set()
            assert release_next.wait(5)
            yield 1
        finally:
            listing_closed.set()

    def work(value: int) -> int:
        processed.append(value)
        return value

    results = shared._concurrent_map(
        sources(), work, window=2, ordered=ordered, input_on_worker=True
    )
    with ThreadPoolExecutor(max_workers=1) as consumer:
        first = consumer.submit(next, results)
        try:
            assert reading_next.wait(2)
            assert first.result(timeout=1) == 0
            results.close()
            assert not listing_closed.is_set(), "cannot close an iterator inside next()"
        finally:
            release_next.set()
            first.result(timeout=2)
            results.close()
    assert listing_closed.wait(2), "the last worker must retire the source listing"
    assert processed == [0], "late input must not start processing after close"


@pytest.mark.parametrize("dynamic", [False, True])
def test_idle_flush_precedes_blocked_next_input(dynamic: bool) -> None:
    flushed = threading.Event()
    pending: list[int] = []

    def sources() -> Iterator[int]:
        yield 0
        assert flushed.wait(2), "blocked input acquisition withheld the partial result"
        yield 1

    def flush() -> None:
        if pending:
            flushed.set()

    for value in shared._concurrent_map(
        sources(),
        lambda value: value,
        window=(lambda: 1) if dynamic else 1,
        ordered=False,
        on_idle=flush,
        input_on_worker=True,
    ):
        pending.append(value)
    assert pending == [0, 1]


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("window", [1, 2])
def test_concurrent_map_reports_source_close_failure_on_natural_drain(
    ordered: bool, window: int
) -> None:
    class BrokenClose:
        def __init__(self) -> None:
            self.values = iter(range(4))
            self.closed = 0

        def __iter__(self):
            return self

        def __next__(self) -> int:
            return next(self.values)

        def close(self) -> None:
            self.closed += 1
            raise OSError("source close failed")

    source = BrokenClose()
    delivered: list[int] = []
    with pytest.raises(OSError, match="source close failed"):
        for value in shared._concurrent_map(
            source, lambda value: value, window=window, ordered=ordered
        ):
            delivered.append(value)
    assert sorted(delivered) == [0, 1, 2, 3]
    assert source.closed == 1


def test_ready_first_callable_window_widens_after_serial_success() -> None:
    release = threading.Event()
    capacity = 1

    def work(value: int) -> int:
        nonlocal capacity
        if value == 0:
            capacity = 2
        if value == 1:
            assert release.wait(timeout=5)
        return value

    results = shared._concurrent_map(range(3), work, window=lambda: capacity, ordered=False)
    try:
        assert next(results) == 0
        assert next(results) == 2
        release.set()
        assert list(results) == [1]
    finally:
        results.close()
        release.set()


def test_threaded_stream_cancelled_while_waiting_raises_instead_of_ending() -> None:
    """A consumer that publishes on EOF (a complete-result cache) must never see one on cancel."""
    cancelled = threading.Event()
    release = threading.Event()

    def produce(emit, stop) -> None:  # type: ignore[no-untyped-def]
        emit(1)
        # A slow decode: the consumer waits on an empty queue when cancellation lands.
        while not stop.is_set() and not release.wait(0.01):
            pass

    binding = bind_cancel_token(cancelled)
    try:
        stream = shared._threaded_batch_stream(produce)
        assert next(stream) == 1
        cancelled.set()
        with pytest.raises(QueryCancelledError):
            next(stream)
    finally:
        release.set()
        reset_cancel_token(binding)


def test_threaded_stream_producer_stopping_on_cancel_is_not_a_clean_end() -> None:
    cancelled = threading.Event()

    def produce(emit, stop) -> None:  # type: ignore[no-untyped-def]
        emit(1)
        cancelled.set()
        # Producers commonly stop quietly on cancellation; the skeleton still posts ``done``.

    binding = bind_cancel_token(cancelled)
    try:
        with pytest.raises(QueryCancelledError):
            list(shared._threaded_batch_stream(produce))
    finally:
        reset_cancel_token(binding)


def test_threaded_stream_early_close_stays_quiet() -> None:
    def produce(emit, stop) -> None:  # type: ignore[no-untyped-def]
        for value in range(100):
            if stop.is_set():
                return
            emit(value)

    stream = shared._threaded_batch_stream(produce)
    assert next(stream) == 0
    stream.close()  # LIMIT / consumer walk-away is not cancellation


@pytest.mark.parametrize("window", [1, 2], ids=["serial", "concurrent"])
def test_map_under_an_already_cancelled_query_raises(window: int) -> None:
    cancelled = threading.Event()
    cancelled.set()
    binding = bind_cancel_token(cancelled)
    try:
        with pytest.raises(QueryCancelledError):
            list(shared._concurrent_map(range(10), lambda value: value, window=window))
    finally:
        reset_cancel_token(binding)


@pytest.mark.parametrize("window", [1, 2], ids=["serial", "concurrent"])
def test_map_cancelled_after_its_last_result_does_not_end_cleanly(window: int) -> None:
    cancelled = threading.Event()
    binding = bind_cancel_token(cancelled)
    try:
        results = shared._concurrent_map(range(3), lambda value: value, window=window)
        assert [next(results) for _ in range(3)] == [0, 1, 2]
        cancelled.set()
        with pytest.raises(QueryCancelledError):
            next(results)
    finally:
        reset_cancel_token(binding)
