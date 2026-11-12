"""Acceptance tests for the native ``flume`` pipeline runtime (``_native.run_pipeline``).

The runtime (``src/pipeline_rt.rs``) runs the EXISTING Python stages via PyO3 — one OS thread per
Stage, bounded flume channels between them. The contract it must hold: WorkUnit flow,
``Tagged`` demux, ``END_OF_STREAM`` counting (one per upstream, ``max(n, 1)`` for entry nodes),
unwired-channel drop, a first-raised-error rendezvous (surfacing the ORIGINAL exception,
in-process), and cooperative early-exit teardown. Assertions use explicit expected results and
lifecycle invariants, not a retained legacy executor as an oracle.

See ``src/pdf/mod.rs`` (Phase 0).
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterable, Iterator
from typing import Any

import pytest
from chowder import _native
from chowder.pipeline import DagNode, Pipeline, Stage, WorkUnit

from ._stages import (
    DoubleEachUnit,
    EvenOddRouter,
    IdentityStrInt,
    IntListExplode,
    PlusThousand,
    RaisingStage,
    SumReduce,
    TimesHundred,
    UnwiredChannelStage,
)


def flume_run(pipeline: Pipeline, source: Iterable[Any]) -> list[Any]:
    return list(_native.run_pipeline(pipeline, source))


def test_flume_identity() -> None:
    p = Pipeline.linear([IdentityStrInt()])
    assert sorted(flume_run(p, [1, 2, 3])) == [1, 2, 3]


@pytest.mark.parametrize("direct", [False, True], ids=["pipeline", "direct"])
@pytest.mark.parametrize("declaration", ["missing_native_stage", 17])
def test_declared_native_stage_cannot_fall_back_to_python(
    direct: bool, declaration: str | int
) -> None:
    called = threading.Event()

    class DeclaredNative(Stage[int, int]):
        __native_stage__ = declaration

        def run(self, stream: Iterable[int]) -> Iterator[int]:
            called.set()
            yield from stream

    stage = DeclaredNative()
    error_type = RuntimeError if isinstance(declaration, str) else TypeError
    with pytest.raises(error_type):
        if direct:
            list(_native.run_native_stage(stage, [1]))
        else:
            flume_run(Pipeline.linear([stage]), [1])
    assert not called.is_set(), "an invalid native declaration must not select Python execution"


def test_flume_linear_chain() -> None:
    p = Pipeline.linear([TimesHundred(), PlusThousand()])
    assert sorted(flume_run(p, [1, 2, 3])) == [1100, 1200, 1300]


def test_flume_branching_dag_with_fan_in() -> None:
    """Tagged routing into two channels then a two-upstream fan-in merge (EOS counting = 2)."""
    p = Pipeline.from_dag(
        {
            "src": EvenOddRouter(),
            "even": DagNode(TimesHundred(), after=("src",), channel="EVEN"),
            "odd": DagNode(PlusThousand(), after=("src",), channel="ODD"),
            "merge": DagNode(IdentityStrInt(), after=("even", "odd")),
        }
    )
    # EVEN: 2*100, 4*100 ; ODD: 1+1000, 3+1000, 5+1000
    assert sorted(flume_run(p, [1, 2, 3, 4, 5])) == [200, 400, 1001, 1003, 1005]


def test_flume_explode_reduce() -> None:
    p = Pipeline.linear([IntListExplode(), DoubleEachUnit(), SumReduce()])
    sources: list[WorkUnit[list[int]]] = [
        WorkUnit(payload=[1, 2, 3], parent_id="dataset"),
        WorkUnit(payload=[10, 20], parent_id="dataset"),
    ]
    out = flume_run(p, sources)
    # [1,2,3] doubled -> [2,4,6] sum 12 ; [10,20] doubled -> [20,40] sum 60
    assert sorted(u.payload for u in out) == [12, 60]


def test_flume_unwired_channel_dropped() -> None:
    """A Tagged value on a channel nothing subscribes to is DROPPED, not raised; the default-channel
    value still reaches the leaf (the runtime drops output on an unwired channel)."""
    p = Pipeline.linear([UnwiredChannelStage()])
    assert sorted(flume_run(p, [1, 2, 3])) == [1, 2, 3]


def _identity_dag() -> tuple[Pipeline, list[Any]]:
    return Pipeline.linear([IdentityStrInt()]), [1, 2, 3]


def _linear_dag() -> tuple[Pipeline, list[Any]]:
    return Pipeline.linear([TimesHundred(), PlusThousand(), IdentityStrInt()]), [5, 10, 15]


def _fan_in_dag() -> tuple[Pipeline, list[Any]]:
    p = Pipeline.from_dag(
        {
            "src": EvenOddRouter(),
            "even": DagNode(TimesHundred(), after=("src",), channel="EVEN"),
            "odd": DagNode(PlusThousand(), after=("src",), channel="ODD"),
            "merge": DagNode(IdentityStrInt(), after=("even", "odd")),
        }
    )
    return p, [1, 2, 3, 4, 5, 6, 7, 8]


# Pin DAG semantics directly: identity, ordered composition and fan-in merging.
@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (_identity_dag, [1, 2, 3]),
        (_linear_dag, [1500, 2000, 2500]),
        (_fan_in_dag, [200, 400, 600, 800, 1001, 1003, 1005, 1007]),
    ],
    ids=["identity", "linear", "fan_in"],
)
def test_flume_runs_each_dag_shape(factory: Any, expected: list[int]) -> None:
    assert sorted(flume_run(*factory())) == expected


def test_flume_stage_error_surfaced_as_original_type() -> None:
    """A Stage that raises must surface the ORIGINAL exception (type + message), not a truncated
    stream and not a generic wrapper.

    The runtime stashes the original exception and re-raises it from the drain. A generic wrapper
    here
    would turn every stage bug into the same opaque error."""
    p = Pipeline.linear([RaisingStage()])
    with pytest.raises(ValueError, match="boom on 1"):
        flume_run(p, [1, 2, 3])


def test_flume_source_error_surfaced() -> None:
    """A source (feeder) that raises mid-iteration surfaces the exception, matching the feeder's
    first-error rendezvous (not a silent truncated stream)."""

    def bad_source() -> Iterator[int]:
        yield 1
        raise RuntimeError("source exploded")

    p = Pipeline.linear([IdentityStrInt()])
    with pytest.raises(RuntimeError, match="source exploded"):
        flume_run(p, bad_source())


class SlowStage(Stage[int, int]):
    """GIL-releasing per-item stall so an early close() has live workers to unwind."""

    def run(self, stream: Iterable[int]) -> Iterator[int]:
        for x in stream:
            time.sleep(0.02)
            yield x


def test_flume_early_close_unwinds_promptly() -> None:
    """Close stays nonblocking while workers observe cancellation and unwind independently."""
    p = Pipeline.linear([SlowStage()])
    run = _native.run_pipeline(p, list(range(1000)))
    it = iter(run)
    first = next(it)
    assert first == 0

    done = threading.Event()

    def _close() -> None:
        run.close()
        done.set()

    t = threading.Thread(target=_close)
    t.start()
    t.join(timeout=10.0)
    assert done.is_set(), "close() hung — teardown deadlocked instead of unwinding workers"


def test_flume_drop_without_drain_unwinds() -> None:
    """Dropping an undrained run requests cancellation without joining from GC."""
    p = Pipeline.linear([SlowStage()])
    run = _native.run_pipeline(p, list(range(1000)))
    assert next(iter(run)) == 0
    del run


# Worker cancellation tokens must stop a polling stage mid-item.

_PG_STARTED = threading.Event()
_PG_ABORTED = threading.Event()


class PageGrainStage(Stage[int, int]):
    """A stage whose long inner loop (over ONE item) polls ``is_cancelled()`` and aborts mid-item —
    the page-grain abort pattern (decompose per page, layout per region, OCR per crop)."""

    def run(self, stream: Iterable[int]) -> Iterator[int]:
        from chowder._cancel import is_cancelled

        for x in stream:
            _PG_STARTED.set()
            for _ in range(2000):
                if is_cancelled():
                    _PG_ABORTED.set()
                    return
                time.sleep(0.005)  # GIL-released stall so cancel can land
            yield x


def test_flume_binds_page_grain_cancel_token() -> None:
    """Under the flume runtime, a Stage that polls ``is_cancelled()`` in a long inner loop must
    observe the run's cancellation (LIMIT short-circuit / teardown) and abort mid-item — proving
    the runtime binds the per-worker cancel token (``bind_cancel_token``), not just the channel."""
    _PG_STARTED.clear()
    _PG_ABORTED.clear()
    run = _native.run_pipeline(Pipeline.linear([PageGrainStage()]), [1])
    iter(run)
    assert _PG_STARTED.wait(timeout=5.0), "stage never entered its inner loop"
    run.close()
    assert _PG_ABORTED.wait(timeout=5.0), (
        "stage did not observe page-grain cancellation — the flume worker did not bind the token"
    )


@pytest.mark.parametrize("leaves", [1, 60])
def test_flume_drain_runs_pending_signal_handler_while_waiting_on_a_stage(leaves: int) -> None:
    """The drain's idle wait must run a pending Python signal handler, not defer it to the next
    item. ``read_documents`` yields one item per completed document shard, so "the next item" can be
    minutes away:
    a kernel SIGINT then waited for the whole parse, VS Code's interrupt timed out, and the user was
    offered a kernel restart. The bound must not scale with the DAG's terminal-leaf count either:
    the drain waits on each leaf in turn, so a per-round poll made a 60-leaf DAG a 3 s wait. Runs
    in a child so a regression cannot interrupt pytest itself."""
    code = textwrap.dedent(
        f"""
        import os, signal, threading, time
        from collections.abc import Iterable, Iterator
        from chowder import _native
        from chowder.pipeline import DagNode, IdentityStage, Pipeline, Stage

        stop = threading.Event()

        class Stall(Stage[int, int]):
            def run(self, stream: Iterable[int]) -> Iterator[int]:
                for x in stream:
                    while not stop.wait(0.05):
                        pass
                    yield x

        nodes = {{"stall": DagNode(Stall())}}
        for i in range({leaves}):
            nodes[f"leaf{{i}}"] = DagNode(IdentityStage(), after=("stall",), channel=f"c{{i}}")
        run = _native.run_pipeline(Pipeline.from_dag(nodes), [1])
        threading.Timer(0.2, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        started = time.monotonic()
        try:
            next(iter(run))
        except KeyboardInterrupt:
            elapsed = time.monotonic() - started
        else:
            raise AssertionError("SIGINT waited for the stalled stage's next item")
        finally:
            stop.set()
        assert elapsed < 2, f"KeyboardInterrupt surfaced after {{elapsed:.2f}}s"
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("abandon", [False, True])
def test_process_exit_cancels_and_joins_pipeline_workers(abandon: bool) -> None:
    code = textwrap.dedent(
        f"""
        import atexit, threading

        # Register before importing Chowder so this observes its completed cleanup.
        def at_exit():
            print("worker stopped:", stopped.is_set(), flush=True)
            for launch in (
                lambda: _native.run_pipeline(Pipeline.linear([Work()]), [1]),
                lambda: list(Map().run([1])),
                lambda: _native._start_python_worker(lambda: None, lambda: None, "late-source"),
            ):
                try:
                    launch()
                except RuntimeError as error:
                    assert str(error) == "pipeline runtime is shutting down"
                else:
                    raise AssertionError("native runtime accepted work after shutdown")
            print("late workers rejected", flush=True)
        atexit.register(at_exit)

        from chowder import _native
        from chowder._cancel import is_cancelled
        from chowder.pipeline import IdentityStage, Pipeline, Stage
        from chowder.pipeline.concurrent_map import ConcurrentMapStage

        class Map(ConcurrentMapStage):
            _concurrency = 2
            def _process_one(self, item):
                raise AssertionError("late map worker ran")

        started = threading.Event()
        stopped = threading.Event()

        release_caches = _native.release_model_caches
        def checked_release_caches():
            release_caches()
            assert stopped.is_set(), "native shutdown returned before pipeline worker stopped"
            print("model caches released", flush=True)
        _native.release_model_caches = checked_release_caches

        class Work(Stage):
            def run(self, stream):
                for item in stream:
                    started.set()
                    try:
                        while not is_cancelled():
                            stopped.wait(0.01)
                    finally:
                        stopped.set()
                    yield item

        run = _native.run_pipeline(Pipeline.linear([Work()]), [1])
        assert started.wait(5), "stage did not start"
        if {abandon!r}:
            del run

        # Registered after Chowder: application cleanup may still run pipelines here.
        def before_shutdown():
            result = list(_native.run_pipeline(Pipeline.linear([IdentityStage()]), [2]))
            assert result == [2]
            print("early callback completed", flush=True)
        atexit.register(before_shutdown)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == [
        "early callback completed",
        "model caches released",
        "worker stopped: True",
        "late workers rejected",
    ], completed.stderr


def test_source_worker_handle_preserves_context_and_bounded_join() -> None:
    import contextvars
    import threading

    from chowder import _native

    marker = contextvars.ContextVar("source-worker-marker", default="missing")
    marker.set("captured")
    entered = threading.Event()
    release = threading.Event()
    observed = []

    def work():
        observed.append(marker.get())
        entered.set()
        assert release.wait(5)

    worker = _native._start_python_worker(work, release.set, "test-source-context")
    try:
        assert entered.wait(5)
        worker.join(timeout=0)
        assert worker.is_alive()
        assert not worker.is_current()
    finally:
        release.set()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert observed == ["captured"]


@pytest.mark.parametrize("parallel", [False, True])
def test_exit_retires_retained_backpressured_source_workers(parallel: bool) -> None:
    code = textwrap.dedent(
        f"""
        import atexit, threading
        stopped = threading.Event()
        atexit.register(lambda: print("source retired:", stopped.is_set(), flush=True))
        from chowder._cancel import is_cancelled
        from chowder.arrow._producer.shared import _parallel_source_stream, _threaded_batch_stream

        def rows(source):
            try:
                while not is_cancelled():
                    yield source
            finally:
                stopped.set()

        def produce(emit, stop):
            try:
                while not stop.is_set():
                    emit(1)
            finally:
                stopped.set()

        reader = (_parallel_source_stream([1], rows, window=4) if {parallel!r}
                  else _threaded_batch_stream(produce))
        assert next(reader) == 1
        # Retain the reader. Exit must stop admission and unblock its bounded queue.
        """
    )
    completed = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    assert "source retired: True" in completed.stdout, completed.stdout + completed.stderr


def test_source_exit_cancellation_survives_interruption() -> None:
    code = textwrap.dedent(
        """
        import atexit, threading
        stopped = threading.Event()
        def observe():
            print("source retired:", stopped.is_set(), flush=True)
            print("cancel attempts:", attempts, flush=True)
        atexit.register(observe)
        from chowder import _native
        release = threading.Event()
        entered = threading.Event()
        attempts = 0
        def work():
            entered.set()
            release.wait()
            stopped.set()
        def cancel():
            global attempts
            attempts += 1
            if attempts == 1:
                raise KeyboardInterrupt("interrupted during source cancellation")
            release.set()
        worker = _native._start_python_worker(work, cancel, "test-exit-interruption")
        assert entered.wait(5)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    assert "source retired: True" in completed.stdout, completed.stdout + completed.stderr
    assert "cancel attempts: 2" in completed.stdout
    assert "KeyboardInterrupt" in completed.stderr


@pytest.mark.parametrize("interrupt", [False, True])
@pytest.mark.parametrize(
    "cached_model",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not os.environ.get("CHOWDER_TEST_WHISPER_MODEL"),
                reason="requires CHOWDER_TEST_WHISPER_MODEL and a Whisper runtime",
            ),
        ),
    ],
)
def test_process_exit_finishes_native_cleanup_after_worker_join(
    interrupt: bool, cached_model: bool
) -> None:
    code = textwrap.dedent(
        f"""
        import atexit, gc, os, signal, threading, weakref

        def observe_cleanup():
            assert stopped.is_set(), "cleanup returned with a live worker"
            assert source_ref() is None, "native deferred-object cleanup was skipped"
            assert closed_after_worker == [True], "deferred cleanup preceded the worker join"
            if {cached_model!r}:
                assert not _native.whisper_model_resident(plan.native_json), "model cache leaked"
            print("native cleanup complete", flush=True)
        atexit.register(observe_cleanup)

        import chowder
        import pyarrow as pa
        from chowder import _native
        from chowder._cancel import is_cancelled
        from chowder.pipeline import Pipeline, Stage

        if {cached_model!r}:
            from chowder.whisper.planning import WhisperRuntimeState
            plan = WhisperRuntimeState(chowder.LocalTranscriptionConfig(
                model=os.environ["CHOWDER_TEST_WHISPER_MODEL"],
                whisper_cpp={{"use_gpu": False}},
            )).resolve("read_audio")
            _native.preload_whisper_model(plan.model_path, plan.native_json)
            assert _native.whisper_model_resident(plan.native_json)

        started = threading.Event()
        stopped = threading.Event()
        closed_after_worker = []

        # Leave a source owned only by the native graveyard. The later atexit observer
        # checks its weakref before interpreter GC can conceal a skipped native cleanup.
        engine = chowder.Engine(progress=False)
        batch = pa.record_batch({{"x": [1]}})
        def source():
            try:
                while True:
                    yield batch
            finally:
                closed_after_worker.append(stopped.is_set())
        def factory(_hints):
            global source_ref
            iterator = source()
            source_ref = weakref.ref(iterator)
            return iterator
        engine._session.register_table("docs", _native.PyGenProvider(batch.schema, factory))
        result = engine.sql("SELECT * FROM docs")
        reader = pa.RecordBatchReader.from_stream(result)
        reader.read_next_batch()
        del reader, result
        gc.collect()
        gc.disable()
        assert source_ref() is not None

        class Work(Stage):
            def run(self, stream):
                for item in stream:
                    started.set()
                    while not is_cancelled():
                        stopped.wait(0.01)
                    # Cancellation proves main entered the native exit barrier. SIGINT
                    # stays pending there until Python can run on the main thread again.
                    if {interrupt!r}:
                        os.kill(os.getpid(), signal.SIGINT)
                    stopped.set()
                    yield item

        run = _native.run_pipeline(Pipeline.linear([Work()]), [1])
        assert started.wait(5)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "native cleanup complete", completed.stderr
    if interrupt:
        assert "KeyboardInterrupt" in completed.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
@pytest.mark.parametrize("active", [False, True])
def test_fork_child_exit_does_not_join_parent_pipeline_workers(active: bool) -> None:
    code = textwrap.dedent(
        f"""
        import os, signal, threading
        from chowder import _native
        from chowder._cancel import is_cancelled
        from chowder.pipeline import IdentityStage, Pipeline, Stage

        started = threading.Event()
        idle = threading.Event()
        class Work(Stage):
            def run(self, stream):
                for item in stream:
                    started.set()
                    while not is_cancelled():
                        idle.wait(0.01)
                    yield item

        if {active!r}:
            run = _native.run_pipeline(Pipeline.linear([Work()]), [1])
            assert started.wait(5)
        else:
            assert list(_native.run_pipeline(Pipeline.linear([IdentityStage()]), [1])) == [1]
        pid = os.fork()
        if pid:
            _, status = os.waitpid(pid, 0)
            assert os.waitstatus_to_exitcode(status) == 0, status
            print("child exited normally", flush=True)
        else:
            # Bound a regression that hangs inside native join without orphaning the child.
            signal.alarm(5)
            try:
                _native.run_pipeline(Pipeline.linear([IdentityStage()]), [2])
            except RuntimeError as error:
                assert "fork" in str(error) and "spawn" in str(error)
            else:
                raise AssertionError("inherited runtime accepted a new pipeline")
        # The child deliberately returns normally, exercising atexit, rather than os._exit.
        """
    )
    completed = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "child exited normally", completed.stderr
    assert "PanicException" not in completed.stderr


@pytest.mark.parametrize("worker_kind", ["feeder", "map"])
def test_process_exit_joins_feeder_and_concurrent_map_workers(worker_kind: str) -> None:
    code = textwrap.dedent(
        f"""
        import atexit, threading, time
        atexit.register(lambda: print("worker stopped:", stopped.is_set(), flush=True))
        from chowder import _native
        from chowder.pipeline import IdentityStage, Pipeline
        from chowder.pipeline.concurrent_map import ConcurrentMapStage

        started = threading.Event()
        release = threading.Event()
        stopped = threading.Event()

        def work(item):
            started.set()
            try:
                release.wait()
                return item
            finally:
                stopped.set()

        def source():
            yield work(1)

        class Map(ConcurrentMapStage):
            _concurrency = 2
            def _process_one(self, item):
                return work(item)

        if {worker_kind!r} == "feeder":
            run = _native.run_pipeline(Pipeline.linear([IdentityStage()]), source())
        else:
            run = _native.run_pipeline(Pipeline.linear([Map()]), [1])
        assert started.wait(5), "worker did not start"
        # close must stay prompt even when user work does not poll the cancel token.
        before = time.monotonic()
        run.close()
        assert time.monotonic() - before < 1
        assert not stopped.is_set()
        del run
        # Registered last, this releases work before Chowder's ordinary atexit join.
        atexit.register(release.set)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "worker stopped: True"


@pytest.mark.parametrize("worker_kind", ["thread", "executor"])
def test_main_return_preserves_python_owned_pipeline_work(worker_kind: str) -> None:
    code = textwrap.dedent(
        f"""
        from concurrent.futures import ThreadPoolExecutor
        import threading
        from chowder import _native
        from chowder.pipeline import IdentityStage, Pipeline, Stage

        started = threading.Event()
        release = threading.Event()

        class WaitForMainReturn(Stage):
            def run(self, stream):
                for item in stream:
                    started.set()
                    assert release.wait(5)
                    yield item

        def consume():
            first = list(_native.run_pipeline(Pipeline.linear([WaitForMainReturn()]), [1, 2, 3]))
            print("first:", first, flush=True)
            # The Python owner can start another pipeline before its own work is complete.
            second = list(_native.run_pipeline(Pipeline.linear([IdentityStage()]), [4, 5]))
            print("second:", second, flush=True)

        # Test-only coordination: release work precisely when main returns, without sleeps.
        threading._register_atexit(release.set)
        if {worker_kind!r} == "thread":
            threading.Thread(target=consume).start()
        else:
            pool = ThreadPoolExecutor(max_workers=1)
            pool.submit(consume)
        assert started.wait(5)
        # Python's normal shutdown owns the join; do not join explicitly here.
        """
    )
    completed = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == ["first: [1, 2, 3]", "second: [4, 5]"]


@pytest.mark.parametrize("worker_kind", ["thread", "executor"])
def test_python_worker_can_first_import_chowder_after_main_returns(worker_kind: str) -> None:
    code = textwrap.dedent(
        f"""
        from concurrent.futures import ThreadPoolExecutor
        import threading

        started = threading.Event()
        release = threading.Event()

        def consume():
            started.set()
            assert release.wait(5)
            from chowder import _native
            from chowder.pipeline import IdentityStage, Pipeline
            run = _native.run_pipeline(Pipeline.linear([IdentityStage()]), [1, 2, 3])
            print("result:", list(run), flush=True)

        threading._register_atexit(release.set)
        if {worker_kind!r} == "thread":
            threading.Thread(target=consume).start()
        else:
            pool = ThreadPoolExecutor(max_workers=1)
            pool.submit(consume)
        assert started.wait(5)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "result: [1, 2, 3]"
