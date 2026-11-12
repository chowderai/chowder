"""GC-safe teardown of source generators (`PyGenExec` + `DeferredPy` in src/python_bridge/).

Regression guard for a latent use-after-free: when an un-drained reader was reclaimed by cyclic
GC, the native stream's generator decref ran `gen_close` (Python code) inside GC's clear phase ->
SIGSEGV in `gen_dealloc`. The fix never decrefs the generator from a drop that may run under GC:
`DeferredPy::drop` MOVES it to a graveyard (no Python, no GIL), reclaimed at a known-safe point —
the drain-exit of a CONSUMED result (a reclaim context INDEPENDENT of the progress feature), or the
head of the next `sql()` (the backstop for a reader abandoned without a Python drain). The flush
calls `close()` explicitly before decref, so prompt LIMIT cancellation also survives another Python
owner retaining the returned generator.

These assert the MECHANISM that makes the crash impossible — deterministic, no flaky segfault: a
CONSUMED scan tears its producer down PROMPTLY — by natural exhaustion (full drain) or the
drain-exit reclaim (a LIMIT short-circuit / early break); only a reader abandoned WITHOUT a Python
drain DEFERS its close out of the drop, reclaimed at the next `sql()`.
"""

from __future__ import annotations

import contextlib
import gc
import sys

import chowder
import pyarrow as pa

# Multi-batch so a started-but-unexhausted generator is suspended mid-iteration (a live frame whose
# GC-context `gen_close` was the crash); `finally` records EXACTLY when that close runs.
_TBL = pa.table({"x": list(range(20))})


def _register(engine: chowder.Engine, closed: list[int]) -> None:
    from chowder._native import PyGenProvider

    def factory(hints) -> object:
        columns = hints.columns
        try:
            for b in _TBL.to_batches(max_chunksize=4):
                yield b if columns is None else b.select(columns)
        finally:
            closed.append(1)

    engine._session.register_table("docs", PyGenProvider(_TBL.schema, factory))


def test_abandoned_reader_defers_close_out_of_the_drop(capsys) -> None:
    """The crash shape: a STARTED generator on a reader abandoned to GC. Its teardown must be
    DEFERRED out of the (possibly GC clear-phase) drop — not run there — then flushed at the next
    `sql()`. Abandon via the C-stream path so no drain-exit flush intervenes."""
    closed: list[int] = []
    with chowder.Engine(progress="plain") as engine:
        _register(engine, closed)
        res = engine.sql("SELECT * FROM docs")
        # The C-stream progress wrapper must NOT flush the native generator graveyard: this reader
        # can be released by GC, so source gen_close remains deferred to the next safe sql() head.
        reader = pa.RecordBatchReader.from_stream(res)
        reader.read_next_batch()
        closed.clear()
        del reader, res
        gc.collect()
        assert closed == [], "gen_close ran in the drop context instead of being deferred"
        engine.sql("SELECT * FROM docs")
        assert closed == [1], "deferred generator was not reclaimed at the next sql()"
    assert "kind=query" in capsys.readouterr().err, (
        "the active C-stream progress wrapper was not exercised"
    )


def test_full_drain_closes_promptly() -> None:
    closed: list[int] = []
    with chowder.Engine() as engine:
        _register(engine, closed)
        engine.sql("SELECT * FROM docs").to_arrow_table()
        assert closed == [1]


def test_limit_closes_at_drain_exit() -> None:
    """A pushdown `LIMIT` (LimitExec drops the scan before exhaustion) leaves a SUSPENDED generator;
    the drain-exit reclaim (a context INDEPENDENT of progress) tears its producer down by the time
    `to_arrow_table` returns — prompt. This prompt teardown is what stops the parse short-circuit's
    prefetch from over-running, so it is load-bearing, not just tidy."""
    closed: list[int] = []
    with chowder.Engine() as engine:
        _register(engine, closed)
        engine.sql("SELECT * FROM docs LIMIT 2").to_arrow_table()
        assert closed == [1]


def test_limit_closes_even_when_a_traceback_cycle_retains_the_returned_generator() -> None:
    """Prompt close must not assume the native stream owns the generator's last reference.

    A factory can retain its return value through the same traceback/context-manager cycle that
    retained the model lease. The flush must invoke ``close()`` explicitly, not merely decref and
    hope that CPython runs ``gen_close``.
    """
    from chowder._native import PyGenProvider

    closed: list[int] = []

    @contextlib.contextmanager
    def _map_exceptions():
        try:
            yield
        except OSError as exc:
            raise RuntimeError("mapped") from exc

    def source(columns):
        try:
            for batch in _TBL.to_batches(max_chunksize=4):
                yield batch if columns is None else batch.select(columns)
        finally:
            closed.append(1)

    def factory(hints):
        # The retained factory frame owns the exact generator handed to Rust.
        gen = source(hints.columns)
        with contextlib.suppress(RuntimeError), _map_exceptions():
            raise OSError("connection refused")
        return gen

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        with chowder.Engine() as engine:
            engine._session.register_table("docs", PyGenProvider(_TBL.schema, factory))
            table = engine.sql("SELECT * FROM docs LIMIT 2").to_arrow_table()
            assert table.num_rows == 2
            assert closed == [1], "close depended on the graveyard decref being the last reference"
    finally:
        # Reclaim the deliberately-created traceback cycle, then restore the caller's GC state.
        gc.collect()
        if gc_was_enabled:
            gc.enable()


def test_limit_accepts_an_iterator_without_close() -> None:
    """The provider accepts arbitrary iterators; close-at-flush is optional for non-generators."""
    from chowder._native import PyGenProvider

    class BatchIterator:
        def __init__(self) -> None:
            self._batches = iter(_TBL.to_batches(max_chunksize=4))

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._batches)

    with chowder.Engine() as engine:
        engine._session.register_table(
            "docs", PyGenProvider(_TBL.schema, lambda _hints: BatchIterator())
        )
        assert engine.sql("SELECT * FROM docs LIMIT 2").to_arrow_table().num_rows == 2


def test_iterator_close_failure_is_unraisable() -> None:
    """A producer cleanup failure is reported but cannot escape the teardown boundary."""
    from chowder._native import PyGenProvider

    class BadCloseIterator:
        def __init__(self) -> None:
            self._batches = iter(_TBL.to_batches(max_chunksize=4))

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._batches)

        def close(self) -> None:
            raise RuntimeError("close failed")

    unraisable: list[BaseException | None] = []
    old_hook = sys.unraisablehook
    sys.unraisablehook = lambda args: unraisable.append(args.exc_value)
    try:
        with chowder.Engine() as engine:
            engine._session.register_table(
                "docs", PyGenProvider(_TBL.schema, lambda _hints: BadCloseIterator())
            )
            assert engine.sql("SELECT * FROM docs LIMIT 2").to_arrow_table().num_rows == 2
    finally:
        sys.unraisablehook = old_hook
    assert len(unraisable) == 1
    assert isinstance(unraisable[0], RuntimeError)
    assert str(unraisable[0]) == "close failed"


def test_early_break_closes_at_drain_exit() -> None:
    """Partial iteration with an early break leaves a suspended generator; the `__iter__` drain-exit
    reclaim (independent of progress) tears the producer down when this temporary loop
    iterator is released in CPython. A break alone does not close a retained iterator."""
    closed: list[int] = []
    with chowder.Engine() as engine:
        _register(engine, closed)
        for _ in engine.sql("SELECT * FROM docs"):
            break
        assert closed == [1]
