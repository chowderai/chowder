"""First-class query cancellation: Python signals, explicit Engine control, and reuse."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chowder
import pyarrow as pa
import pytest
from chowder._cancel import QUERY_CANCELLED_MARKER, QUERY_INTERRUPTED_MARKER


@pytest.mark.parametrize(
    ("consume", "progress"),
    [
        pytest.param(lambda result: result.to_arrow_table(), False, id="direct-drain"),
        pytest.param(pa.table, False, id="arrow-c-stream"),
        pytest.param(pa.table, True, id="progress-wrapped-arrow-c-stream"),
    ],
)
def test_engine_interrupt_stops_only_the_active_execution_and_engine_reuses(
    consume: Callable[[chowder.Relation], object],
    progress: bool,
) -> None:
    schema = pa.schema([("value", pa.int64())])
    entered = threading.Event()

    def batches():
        from chowder._cancel import is_cancelled

        entered.set()
        while not is_cancelled():
            time.sleep(0.01)
        return
        yield  # pragma: no cover - makes this a generator without manufacturing a row

    reader = pa.RecordBatchReader.from_batches(schema, batches())  # noqa: F841 - SQL capture
    with chowder.Engine(progress=progress) as engine:
        active = engine.sql("SELECT * FROM reader")
        untouched = engine.sql("SELECT 7 AS value")
        raised: list[BaseException] = []

        def drain() -> None:
            try:
                consume(active)
            except BaseException as error:
                raised.append(error)

        worker = threading.Thread(target=drain, name="query-drain")
        worker.start()
        assert entered.wait(2), "the query started draining"
        engine.interrupt()
        worker.join(2)

        assert not worker.is_alive(), "interrupt must wake a cooperative source promptly"
        assert len(raised) == 1
        if consume is pa.table:
            assert QUERY_CANCELLED_MARKER in str(raised[0])
        else:
            assert isinstance(raised[0], chowder.QueryCancelledError)
        # An unconsumed lazy result was never registered as active and remains valid. A new query
        # proves cancellation did not poison the session or its next execution.
        assert untouched.to_arrow_table().column("value").to_pylist() == [7]
        assert engine.sql("SELECT 8 AS value").to_arrow_table().column("value").to_pylist() == [8]


def test_engine_interrupt_cancels_every_concurrently_draining_execution() -> None:
    """Sequential submission may produce multiple streams that drain concurrently."""
    from chowder._native import PyGenProvider

    schema = pa.schema([("value", pa.int64())])
    entered = [threading.Event(), threading.Event()]
    exited = [threading.Event(), threading.Event()]

    def provider(index: int) -> PyGenProvider:
        def factory(_hints: object) -> object:
            from chowder._cancel import is_cancelled

            def batches():
                entered[index].set()
                while not is_cancelled():
                    time.sleep(0.01)
                exited[index].set()
                return
                yield  # pragma: no cover - generator shape only

            return batches()

        return PyGenProvider(schema, factory)

    with chowder.Engine() as engine:
        engine._session.register_table("cancel_source_a", provider(0))
        engine._session.register_table("cancel_source_b", provider(1))
        # Query construction remains sequential, honoring Engine's single-submitter contract.
        # Only the already-planned physical streams drain concurrently.
        results = [
            engine.sql("SELECT * FROM cancel_source_a"),
            engine.sql("SELECT * FROM cancel_source_b"),
        ]
        errors: list[list[BaseException]] = [[], []]
        workers = [
            threading.Thread(
                target=lambda i=i: _capture_error(results[i].to_arrow_table, errors[i]),
                name=f"concurrent-query-drain-{i}",
            )
            for i in range(2)
        ]
        for worker in workers:
            worker.start()
        assert all(event.wait(2) for event in entered), "both physical streams started draining"

        engine.interrupt()

        for worker in workers:
            worker.join(2)
        assert all(event.wait(1) for event in exited), "both sources observed their query token"
        assert all(not worker.is_alive() for worker in workers)
        assert all(
            len(caught) == 1 and isinstance(caught[0], chowder.QueryCancelledError)
            for caught in errors
        )
        assert engine.sql("SELECT 9 AS value").to_arrow_table().column("value").to_pylist() == [9]


def test_interrupt_propagates_through_composed_relation_view() -> None:
    """The outer TaskContext's token reaches a source inside a captured Relation view."""
    from chowder._native import PyGenProvider

    schema = pa.schema([("value", pa.int64())])
    entered = threading.Event()

    def factory(_hints: object) -> object:
        from chowder._cancel import is_cancelled

        def batches():
            entered.set()
            while not is_cancelled():
                time.sleep(0.01)
            return
            yield  # pragma: no cover - generator shape only

        return batches()

    with chowder.Engine(progress=False) as engine:
        engine._session.register_table("view_cancel_source", PyGenProvider(schema, factory))
        base = engine.sql(  # noqa: F841 - autocaptured by the composed query
            "SELECT * FROM view_cancel_source"
        )
        composed = engine.sql("SELECT * FROM base")
        errors: list[BaseException] = []
        worker = threading.Thread(
            target=lambda: _capture_error(composed.to_arrow_table, errors),
            name="composed-query-cancel",
        )
        worker.start()
        assert entered.wait(2), "the source inside the view started draining"

        engine.interrupt()
        worker.join(2)

        assert not worker.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], chowder.QueryCancelledError)
        assert engine.sql("SELECT 10 AS value").to_arrow_table().column("value").to_pylist() == [10]


def test_progress_c_stream_does_not_relabel_unrelated_interrupted_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with chowder.Engine(progress=True) as engine:
        result = engine.sql("SELECT 1 AS value")
        execute = result._execute

        def interrupted_execution():
            reader, progress, execution = execute()

            class InterruptedReader:
                schema = reader.schema

                def __iter__(self):
                    raise InterruptedError("simulated EINTR")
                    yield  # pragma: no cover - generator shape only

                def close(self):
                    reader.close()

            return InterruptedReader(), progress, execution

        monkeypatch.setattr(result, "_execute", interrupted_execution)
        with pytest.raises((pa.ArrowException, OSError), match="simulated EINTR") as caught:
            pa.table(result)
    assert QUERY_CANCELLED_MARKER not in str(caught.value)


def test_closing_spent_query_stream_does_not_cancel_exported_reader() -> None:
    class Exported:
        def __init__(self, capsule: object) -> None:
            self.capsule = capsule

        def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
            del requested_schema
            return self.capsule

    with chowder.Engine() as engine:
        stream, *_ = engine._session.sql("SELECT 42 AS value")
        exported = Exported(stream.__arrow_c_stream__())
        assert stream.closed
        stream.close()  # the spent facade no longer owns the exported native reader
        table = pa.table(exported)
    assert table.column("value").to_pylist() == [42]


def test_engine_close_prevents_exported_dormant_reader_from_starting() -> None:
    """An Arrow reader detached from its Relation still borrows the Engine lifetime."""
    from chowder._native import PyGenProvider

    schema = pa.schema([("value", pa.int64())])
    calls = 0

    def factory(_hints: object) -> object:
        nonlocal calls
        calls += 1
        return iter([pa.record_batch([[1]], schema=schema)])

    engine = chowder.Engine(progress=False)
    try:
        engine._session.register_table("late_export_source", PyGenProvider(schema, factory))
        result = engine.sql("SELECT * FROM late_export_source")
        reader = pa.RecordBatchReader.from_stream(result)
        assert calls == 0

        engine.close()
        with pytest.raises((pa.ArrowException, OSError), match=r"Engine has been closed"):
            reader.read_all()
        assert calls == 0, "the exported plan invoked its Python source after Engine.close()"
    finally:
        engine.close()


def test_exported_reader_does_not_restart_after_eof() -> None:
    """A legal post-EOF C-stream poll stays terminal instead of re-executing the stored plan."""
    from chowder._native import PyGenProvider

    schema = pa.schema([("value", pa.int64())])
    calls = 0

    def factory(_hints: object) -> object:
        nonlocal calls
        calls += 1
        return iter([pa.record_batch([[1]], schema=schema)])

    with chowder.Engine() as engine:
        engine._session.register_table("single_run_source", PyGenProvider(schema, factory))
        stream, *_ = engine._execute_stream("SELECT * FROM single_run_source")
        reader = pa.RecordBatchReader.from_stream(stream)
        assert reader.read_all().column("value").to_pylist() == [1]
        with pytest.raises(StopIteration):
            reader.read_next_batch()
        with pytest.raises(StopIteration):
            reader.read_next_batch()
        assert calls == 1


def test_cancellation_reaches_source_polled_below_hash_repartition() -> None:
    """The query token must travel through TaskContext, not a drain-thread local."""
    from chowder._native import PyGenProvider

    schema = pa.schema([("value", pa.int64())])
    entered = threading.Event()
    exited = threading.Event()

    def factory(_hints: object) -> object:
        from chowder._cancel import is_cancelled

        def batches():
            entered.set()
            while not is_cancelled():
                time.sleep(0.01)
            exited.set()
            return
            yield  # pragma: no cover - generator shape only

        return batches()

    with chowder.Engine() as engine:
        engine._session.register_table("cancel_source", PyGenProvider(schema, factory))
        query = "SELECT value % 2 AS bucket, count(*) AS n FROM cancel_source GROUP BY value % 2"
        plan = engine._session.physical_plan_string(query)
        assert "RepartitionExec: partitioning=Hash" in plan, plan
        result = engine.sql(query)
        errors: list[BaseException] = []
        worker = threading.Thread(
            target=lambda: _capture_error(result.to_arrow_table, errors),
            name="repartition-query-drain",
        )
        worker.start()
        assert entered.wait(2), "the spawned DataFusion source task started"
        engine.interrupt()
        worker.join(2)

        assert exited.wait(1), "the source inherited cancellation on the worker thread"
        assert not worker.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], chowder.QueryCancelledError)


def test_repartitioned_query_is_dormant_until_first_poll() -> None:
    """Physical planning may insert eager-spawning operators, but sql() must not execute them."""
    from chowder._native import PyGenProvider

    schema = pa.schema([("value", pa.int64())])
    entered = threading.Event()

    def factory(_hints: object) -> object:
        def batches():
            entered.set()
            yield pa.record_batch([[1, 2, 3]], schema=schema)

        return batches()

    with chowder.Engine() as engine:
        engine._session.register_table("dormant_source", PyGenProvider(schema, factory))
        query = "SELECT value % 2 AS bucket, count(*) AS n FROM dormant_source GROUP BY value % 2"
        plan = engine._session.physical_plan_string(query)
        assert "RepartitionExec: partitioning=Hash" in plan, plan

        result = engine.sql(query)
        assert not entered.wait(0.1), "sql() started the unconsumed physical execution"

        # No execution is active yet, so an application-level interrupt neither reaches nor poisons
        # this untouched result. Its first consumer poll starts and registers it atomically.
        engine.interrupt()
        table = result.to_arrow_table()
        assert entered.is_set()
        assert sorted(table.column("n").to_pylist()) == [1, 2]


def test_physical_plan_inspection_uses_query_cancellation() -> None:
    """EXPLAIN planning consumes the same active execution token as ordinary physical planning."""
    with chowder.Engine(progress=False) as engine:
        result = engine.sql("SELECT 1 AS value")
        execution = engine._session.begin_query()
        assert engine._session.interrupt() == 1

        with pytest.raises(chowder.QueryCancelledError):
            engine._session.physical_plan_string_for(result._plan, execution)


def test_close_before_first_poll_never_starts_the_physical_plan() -> None:
    from chowder._native import PyGenProvider

    schema = pa.schema([("value", pa.int64())])
    entered = threading.Event()

    def factory(_hints: object) -> object:
        def batches():
            entered.set()
            yield pa.record_batch([[1]], schema=schema)

        return batches()

    with chowder.Engine() as engine:
        engine._session.register_table("never_started_source", PyGenProvider(schema, factory))
        result = engine.sql(
            "SELECT value % 2 AS bucket, count(*) AS n FROM never_started_source GROUP BY value % 2"
        )
        result.close()
        assert not entered.wait(0.1), "closing a dormant result briefly started its plan"


def test_interrupt_reaches_count_probe_during_planning() -> None:
    """Plan-time Python callbacks inherit the same token as stream-time callbacks."""
    from chowder._cancel import is_cancelled
    from chowder._native import PyGenProvider

    schema = pa.schema([("value", pa.int64())])
    entered = threading.Event()

    def count_probe() -> int | None:
        entered.set()
        while not is_cancelled():
            time.sleep(0.01)
        return None

    def factory(_hints: object) -> object:
        return iter([pa.record_batch([[1]], schema=schema)])

    with chowder.Engine() as engine:
        engine._session.register_table(
            "counted_cancel_source",
            PyGenProvider(schema, factory, count_probe),
        )
        errors: list[BaseException] = []
        worker = threading.Thread(
            target=lambda: _capture_error(
                lambda: engine.sql("SELECT count(*) FROM counted_cancel_source"), errors
            ),
            name="count-probe-planning",
        )
        worker.start()
        assert entered.wait(2), "the planning-time count probe started"
        engine.interrupt()
        worker.join(2)

        assert not worker.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], chowder.QueryCancelledError)


def test_interrupt_reaches_public_python_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """The execution is active before URI/credential/autocapture preflight, not only at sql()."""
    from chowder._cancel import current_cancel_token, is_cancelled

    entered = threading.Event()
    errors: list[BaseException] = []
    with chowder.Engine() as engine:

        def blocking_preflight(_query: str, *, execution: object) -> None:
            assert execution is current_cancel_token()
            entered.set()
            while not is_cancelled():
                time.sleep(0.01)

        monkeypatch.setattr(engine, "_register_hf_tabular", blocking_preflight)
        worker = threading.Thread(
            target=lambda: _capture_error(lambda: engine.sql("SELECT 1"), errors),
            name="query-preflight",
        )
        worker.start()
        assert entered.wait(2), "public preflight became active"
        engine.interrupt()
        worker.join(2)

        assert not worker.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], chowder.QueryCancelledError)
        # Remove the injected blocker and prove this was one execution's token, not sticky state.
        monkeypatch.undo()
        assert engine.sql("SELECT 2 AS value").to_arrow_table().column("value").to_pylist() == [2]


def test_interrupt_stops_bare_ai_udf_wait_and_reclaims_lease() -> None:
    """ORDER BY bypasses AI operators, so its synchronous scalar-UDF bridge must poll the token."""
    from types import SimpleNamespace

    from chowder._native import PyGenProvider

    from tests.engine._mock_inference import _StubBackedServer, mock_backed_by

    class YesAsk:
        def batch(self, items: list[tuple[str, str]]) -> list[object]:
            return [SimpleNamespace(answer=True, confidence=None) for _ in items]

    server = _StubBackedServer(ask=YesAsk(), delay=3.0)
    errors: list[BaseException] = []
    with mock_backed_by(server=server) as engine:
        table = pa.table({"content": ["alpha", "beta"]})
        engine._session.register_table(
            "bare_ai_source",
            PyGenProvider(table.schema, lambda _hints: iter(table.to_batches())),
        )
        result = engine.sql(
            "SELECT content FROM bare_ai_source ORDER BY infer(content, 'q?', BOOL)['output']"
        )
        worker = threading.Thread(
            target=lambda: _capture_error(result.to_arrow_table, errors),
            name="bare-ai-query",
        )
        worker.start()
        deadline = time.monotonic() + 2
        while server.boolean_calls == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.boolean_calls > 0, "bare UDF request entered inference"

        started = time.monotonic()
        engine.interrupt()
        worker.join(1)
        assert not worker.is_alive(), "bare UDF cancellation stayed blocked on inference"
        assert time.monotonic() - started < 1
        assert len(errors) == 1 and isinstance(errors[0], chowder.QueryCancelledError)
        assert engine._host._total_in_use() == 0, "cancelled bare task retained its model lease"

        # The token and retired task belong only to the cancelled execution. A fresh infer on this
        # same Engine must repin the resident endpoint and run normally rather than inheriting
        # cancellation or reusing a stale transport/runtime.
        calls_before_retry = server.boolean_calls
        server.delay = 0
        retry = engine.sql(
            "SELECT infer(content, 'retry?', BOOL) AS result FROM bare_ai_source"
        ).to_arrow_table()
        assert retry.num_rows == 2
        assert server.boolean_calls > calls_before_retry
        assert engine._host._total_in_use() == 0


def test_flight_batch_adapter_cancels_an_inflight_llama_request() -> None:
    """The serving adapter polls cancellation while awaiting one slow HTTP response."""
    from chowder._native import AiServingRuntime, boolean_batch

    from tests.engine._mock_inference import MockInference

    server = MockInference(keyword="yes", delay=3.0)
    cancelled = threading.Event()
    errors: list[BaseException] = []
    server.start()
    try:
        worker = threading.Thread(
            target=lambda: _capture_error(
                lambda: boolean_batch(
                    server.url,
                    ["q?"],
                    ["yes"],
                    cancel_check=cancelled.is_set,
                    runtime=AiServingRuntime(max_inflight=1),
                ),
                errors,
            ),
            name="flight-llama-batch",
        )
        worker.start()
        deadline = time.monotonic() + 2
        while server.requests == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.requests == 1, "the HTTP request became in flight"
        cancelled.set()
        worker.join(1)

        assert not worker.is_alive(), "adapter waited for the slow HTTP response after cancellation"
        assert len(errors) == 1 and isinstance(errors[0], InterruptedError)
    finally:
        server.stop()


def test_remote_count_worker_stops_iterating_after_query_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Returning from the bounded join must not leave a daemon worker consuming the corpus.

    A cancelled probe RAISES rather than returning the ``None`` full-scan sentinel: an
    interrupt must never start the scan the user just cancelled."""
    from chowder._cancel import (
        QueryCancelledError,
        QueryCancelToken,
        bind_cancel_token,
        raise_if_cancelled,
        reset_cancel_token,
    )
    from chowder.arrow._producer.media import _audio
    from chowder.arrow._producer.media._audio import _remote_count_probe

    token = QueryCancelToken()
    entered = threading.Event()
    visited: list[int] = []
    result: list[object] = []
    unhandled: list[BaseException] = []
    closed = threading.Event()
    handles = []
    start_worker = _audio._start_python_worker

    def capture_worker(*args):
        handle = start_worker(*args)
        handles.append(handle)
        return handle

    monkeypatch.setattr(_audio, "_start_python_worker", capture_worker)
    monkeypatch.setattr(
        sys,
        "unraisablehook",
        lambda args: unhandled.append(args.exc_value),
    )

    def blobs():
        try:
            for index in range(100):
                visited.append(index)
                entered.set()
                time.sleep(0.01)
                yield f"image-{index}.png", b"x"
        finally:
            closed.set()
            raise_if_cancelled()

    probe = _remote_count_probe("image", blobs, 5.0)

    def run() -> None:
        reset = bind_cancel_token(token)
        try:
            result.append(probe())
        except QueryCancelledError:
            result.append("cancelled")
        finally:
            reset_cancel_token(reset)

    worker = threading.Thread(target=run, name="remote-count-query")
    worker.start()
    assert entered.wait(2)
    token.cancel()
    worker.join(1)
    assert not worker.is_alive()
    assert result == ["cancelled"]
    stopped_at = len(visited)
    assert len(handles) == 1
    handles[0].join(timeout=2)
    assert not handles[0].is_alive()
    assert closed.is_set()
    assert len(visited) == stopped_at, "orphaned count worker kept consuming blobs"
    assert unhandled == [], "cancellation escaped through sys.unraisablehook"


@pytest.mark.parametrize("cleanup_error", [chowder.QueryCancelledError, OSError])
def test_remote_count_cleanup_preserves_success(monkeypatch, cleanup_error) -> None:
    from chowder.arrow._producer.media._audio import _remote_count_probe

    unhandled = []
    closed = []
    monkeypatch.setattr(sys, "unraisablehook", lambda args: unhandled.append(args.exc_value))

    class Source:
        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

        def close(self):
            closed.append(True)
            raise cleanup_error("cleanup failure")

    source = Source()
    assert _remote_count_probe("image", lambda: source, 5.0)() == 0
    assert closed == [True]
    assert unhandled == []


def test_cancelled_remote_count_worker_is_owned_through_process_exit() -> None:
    code = textwrap.dedent("""
        import atexit, threading
        retired = threading.Event()
        atexit.register(lambda: print("retired:", retired.is_set(), flush=True))
        from chowder._cancel import (
            QueryCancelToken, QueryCancelledError, bind_cancel_token, reset_cancel_token,
        )
        from chowder.arrow._producer.media._audio import _remote_count_probe
        entered, release = threading.Event(), threading.Event()
        token = QueryCancelToken()
        def blobs():
            try:
                entered.set()
                assert release.wait(5)
                yield "one.png", b"x"
            finally:
                retired.set()
        def cancel():
            assert entered.wait(5)
            token.cancel()
        canceller = threading.Thread(target=cancel)
        canceller.start()
        binding = bind_cancel_token(token)
        try:
            _remote_count_probe("image", blobs, 5.0)()
            raise AssertionError("probe swallowed cancellation")
        except QueryCancelledError:
            assert not retired.is_set(), "query cancellation should not join blocked work"
        finally:
            reset_cancel_token(binding)
            canceller.join()
        # Application cleanup unblocks foreign work before Chowder's existing
        # worker barrier; the earlier callback observes retirement after it.
        atexit.register(release.set)
    """)
    completed = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "retired: True", completed.stderr


def test_all_local_count_helpers_poll_the_bound_query_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder._cancel import QueryCancelToken, bind_cancel_token, reset_cancel_token
    from chowder.arrow._producer import document, image, media
    from chowder.arrow._producer.media import _decode

    monkeypatch.setattr(document, "_expand_source_glob", lambda *_args: [Path("unused.pdf")])
    monkeypatch.setattr(image, "_expand_source_glob", lambda *_args: [Path("unused.png")])
    monkeypatch.setattr(_decode, "_expand_source_glob", lambda *_args: [Path("unused.mp4")])
    token = QueryCancelToken()
    token.cancel()
    reset = bind_cancel_token(token)
    try:
        calls = [
            lambda: document.count_document_pages("unused"),
            lambda: image.count_image_frames("unused"),
            lambda: media.count_video_frames("unused", 5.0),
            lambda: media.count_audio_windows("unused", 5.0),
        ]
        for call in calls:
            with pytest.raises(chowder.QueryCancelledError):
                call()
    finally:
        reset_cancel_token(reset)


def test_count_probe_preserves_a_custom_signal_handler_exception() -> None:
    """A control-flow BaseException raised inside Python probe work is not a scan fallback."""
    code = textwrap.dedent(
        """
        import os, signal, threading, time
        import pyarrow as pa
        import chowder
        from chowder._native import PyGenProvider

        def stop(_signum, _frame):
            raise SystemExit("signal-stop")

        def count_probe():
            while True:
                time.sleep(1)

        schema = pa.schema([("value", pa.int64())])
        batch = pa.record_batch([[1]], schema=schema)
        signal.signal(signal.SIGINT, stop)
        with chowder.Engine(progress=False) as engine:
            engine._session.register_table(
                "signal_probe",
                PyGenProvider(schema, lambda _hints: iter([batch]), count_probe),
            )
            threading.Timer(0.1, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
            try:
                engine.sql("SELECT count(*) FROM signal_probe")
            except SystemExit as error:
                assert str(error) == "signal-stop"
            else:
                raise AssertionError("the custom signal exception became a full-scan fallback")
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert completed.returncode == 0, completed.stderr


def _capture_error(call: Callable[[], object], errors: list[BaseException]) -> None:
    try:
        call()
    except BaseException as error:
        errors.append(error)


@pytest.mark.parametrize("consumer", ["direct", "arrow", "arrow-progress"])
def test_sigint_remains_keyboard_interrupt_and_does_not_require_kernel_restart(
    consumer: str,
) -> None:
    """Run in a child so a regression cannot interrupt pytest itself."""
    code = textwrap.dedent(
        f"""
        import os, signal, threading, time
        import pyarrow as pa
        import chowder
        from chowder._cancel import QUERY_INTERRUPTED_MARKER
        schema = pa.schema([("value", pa.int64())])
        def batches():
            while True:
                time.sleep(5)
                yield pa.record_batch([[1]], schema=schema)

        # Avoid letting SIGINT land in PyArrow's one-time pandas import instead of query execution.
        pa.table({{"value": pa.array([], type=pa.int64())}})
        reader = pa.RecordBatchReader.from_batches(schema, batches())
        engine = chowder.Engine(progress={consumer == "arrow-progress"!r})
        result = engine.sql("SELECT * FROM reader")
        threading.Timer(0.2, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        started = time.monotonic()
        interrupted = False
        try:
            {"pa.table(result)" if consumer != "direct" else "result.to_arrow_table()"}
        except KeyboardInterrupt:
            interrupted = True
        except (pa.ArrowException, OSError) as error:
            assert {consumer!r} != "direct"
            assert QUERY_INTERRUPTED_MARKER in str(error)
            interrupted = True
        else:
            raise AssertionError("SIGINT did not remain KeyboardInterrupt")
        assert interrupted and time.monotonic() - started < 2
        assert engine.sql("SELECT 42 AS value").to_arrow_table().column("value").to_pylist() == [42]
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert completed.returncode == 0, completed.stderr


def test_sigint_surfaces_while_read_documents_waits_for_a_document(tmp_path: Path) -> None:
    """Document output uses page batches and may arrive per shard; a synchronous pull
    can still wait while its emission unit parses. A kernel SIGINT must surface within the drain's
    poll interval instead of after
    the parse (minutes on a large PDF; VS Code timed out and offered a kernel restart), and it must
    remain KeyboardInterrupt rather than become FAILED placeholder rows on a successful query. The
    real flume runtime runs under a stage that never finishes its document, swapped in at the same
    seam the producer tests use. Runs in a child so a regression cannot interrupt pytest itself."""
    code = textwrap.dedent(
        f"""
        import os, signal, threading, time
        from collections.abc import Iterable, Iterator
        from pathlib import Path
        import chowder
        from chowder import _native
        from chowder.arrow._producer import document
        from chowder.pipeline import Pipeline, Stage

        stop = threading.Event()

        class Stall(Stage):
            def run(self, stream: Iterable[object]) -> Iterator[object]:
                for unit in stream:
                    while not stop.wait(0.05):
                        pass
                return
                yield

        document._run_documents = lambda units, **_kw: iter(
            _native.run_pipeline(Pipeline.linear([Stall()]), units)
        )
        root = Path({str(tmp_path)!r})
        pdf = root / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4\\nstall\\n")
        engine = chowder.Engine(cache_dir=root / "cache", progress=False)
        result = engine.sql(f"SELECT content FROM read_documents('{{pdf}}')")
        threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        started = time.monotonic()
        try:
            result.to_arrow_table()
        except KeyboardInterrupt:
            elapsed = time.monotonic() - started
        else:
            raise AssertionError("SIGINT became placeholder rows on a successful query")
        finally:
            stop.set()
        assert elapsed < 2, f"KeyboardInterrupt surfaced after {{elapsed:.2f}}s"
        assert engine.sql("SELECT 42 AS value").to_arrow_table().column("value").to_pylist() == [42]
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr


def test_module_interrupt_does_not_construct_the_default_engine() -> None:
    import chowder.engine._default as defaults

    chowder.close()
    chowder.interrupt()
    assert defaults._default is None


@pytest.mark.parametrize(
    ("threaded_source", "abandoned_worker"), [(False, False), (True, False), (True, True)]
)
def test_process_exit_waits_for_cancelled_source_poll(
    threaded_source: bool, abandoned_worker: bool
) -> None:
    """Query return is prompt, but process exit must retire the Python-calling task too."""
    code = textwrap.dedent(
        f"""
        import atexit, threading

        def after_shutdown():
            print("source retired:", retired.is_set(), flush=True)
        atexit.register(after_shutdown)

        import chowder
        import pyarrow as pa
        from chowder import _native
        from chowder.arrow._producer.shared import _threaded_batch_stream
        if {abandoned_worker!r}:
            from chowder.arrow._producer import shared
            shared._TEARDOWN_JOIN_S = 0

        entered = threading.Event()
        release = threading.Event()
        retired = threading.Event()
        schema = pa.schema([("value", pa.int64())])

        def produce(emit, stop):
            entered.set()
            try:
                assert release.wait(10), "exit failed to release the source"
            finally:
                retired.set()

        def factory(hints):
            if {threaded_source!r}:
                yield from _threaded_batch_stream(produce)
            else:
                produce(None, None)
                return
                yield

        engine = chowder.Engine(progress=False)
        engine._session.register_table("source", _native.PyGenProvider(schema, factory))
        errors = []
        def consume():
            try:
                result.to_arrow_table()
            except chowder.QueryCancelledError:
                errors.append("cancelled")
        result = engine.sql("SELECT * FROM source")
        consumer = threading.Thread(target=consume)
        consumer.start()
        assert entered.wait(5)
        engine.interrupt()
        consumer.join(2)
        assert not consumer.is_alive(), "query cancellation waited for source retirement"
        assert errors == ["cancelled"]

        # The source is deliberately still in foreign work. Release it only during
        # exit: waiting is required there, not on the query cancellation path.
        def begin_shutdown():
            assert not retired.is_set()
            threading.Timer(0.5, release.set).start()
        atexit.register(begin_shutdown)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert completed.returncode == 0, completed.stderr
    assert "source retired: True" in completed.stdout, completed.stdout + completed.stderr


def test_query_stream_remains_exhausted_and_reports_true_lifecycle() -> None:
    with chowder.Engine() as engine:
        reader, _, _, _, _ = engine._execute_stream("SELECT 1 AS value")
        assert not reader.closed
        assert [batch.to_pylist() for batch in reader] == [[{"value": 1}]]
        assert reader.closed
        with pytest.raises(StopIteration):
            next(reader)


def test_query_stream_is_not_closed_while_next_is_in_flight() -> None:
    from chowder._native import PyGenProvider

    schema = pa.schema([("value", pa.int64())])
    entered = threading.Event()

    def batches():
        from chowder._cancel import is_cancelled

        entered.set()
        while not is_cancelled():
            time.sleep(0.01)
        return
        yield  # pragma: no cover - generator shape only

    with chowder.Engine() as engine:
        engine._session.register_table(
            "inflight_source", PyGenProvider(schema, lambda _hints: batches())
        )
        reader, _, _, _, _ = engine._execute_stream("SELECT * FROM inflight_source")
        errors: list[BaseException] = []
        worker = threading.Thread(
            target=lambda: _capture_error(lambda: next(reader), errors),
            name="direct-query-next",
        )
        worker.start()
        assert entered.wait(2)
        assert not reader.closed
        engine.interrupt()
        worker.join(2)
        assert not worker.is_alive()
        assert reader.closed
        assert len(errors) == 1 and isinstance(errors[0], chowder.QueryCancelledError)


def test_execute_time_keyboard_interrupt_is_lazy_and_preserves_exception_type() -> None:
    from chowder._native import PyGenProvider

    schema = pa.schema([("value", pa.int64())])

    def factory(_hints: object) -> object:
        raise KeyboardInterrupt

    with chowder.Engine() as engine:
        engine._session.register_table("interrupt_factory", PyGenProvider(schema, factory))
        result = engine.sql("SELECT * FROM interrupt_factory")
        with pytest.raises(KeyboardInterrupt):
            result.to_arrow_table()
        assert engine._session.interrupt() == 0, "execute-time failure left a phantom active query"


def test_cancellation_marker_in_real_error_is_not_reclassified() -> None:
    from chowder._native import PyGenProvider

    schema = pa.schema([("value", pa.int64())])

    def factory(_hints: object) -> object:
        def batches():
            raise RuntimeError("application log: CHOWDER_QUERY_CANCELLED")
            yield  # pragma: no cover - generator shape only

        return batches()

    with chowder.Engine() as engine:
        engine._session.register_table("marker_error", PyGenProvider(schema, factory))
        with pytest.raises(Exception, match="application log: CHOWDER_QUERY_CANCELLED") as caught:
            engine.sql("SELECT * FROM marker_error").to_arrow_table()
    assert not isinstance(caught.value, chowder.QueryCancelledError)


def test_arrow_c_stream_does_not_misclassify_custom_base_exception() -> None:
    """The C callback contains Python formatting and labels only known cancel exceptions."""
    from chowder._native import PyGenProvider

    schema = pa.schema([("value", pa.int64())])

    def factory(_hints: object) -> object:
        def batches():
            raise SystemExit("service shutdown")
            yield  # pragma: no cover - generator shape only

        return batches()

    with chowder.Engine() as engine:
        engine._session.register_table("system_exit_source", PyGenProvider(schema, factory))
        with pytest.raises((pa.ArrowException, OSError), match="service shutdown") as caught:
            pa.table(engine.sql("SELECT * FROM system_exit_source"))
    assert QUERY_INTERRUPTED_MARKER not in str(caught.value)
    assert QUERY_CANCELLED_MARKER not in str(caught.value)


def test_native_cancel_contract_values_are_single_source_of_truth() -> None:
    from chowder import _cancel, _native

    assert _cancel.QUERY_INTERRUPTED_MARKER == _native._QUERY_INTERRUPTED_MARKER
    assert _cancel.QUERY_CANCELLED_MARKER == _native._QUERY_CANCELLED_MARKER
    assert _cancel.CANCEL_POLL_S == _native._QUERY_CANCEL_POLL_S


def test_captured_cancel_check_crosses_foreign_thread_boundary() -> None:
    """Whisper's C callback may run outside the Python context that started the query."""
    from chowder._cancel import (
        QueryCancelToken,
        bind_cancel_token,
        capture_cancel_check,
        reset_cancel_token,
    )

    token = QueryCancelToken()
    scope = bind_cancel_token(token)
    try:
        check = capture_cancel_check()
    finally:
        reset_cancel_token(scope)

    observed: list[bool] = []
    token.cancel()
    worker = threading.Thread(target=lambda: observed.append(check()))
    worker.start()
    worker.join()
    assert observed == [True]


def test_whisper_uses_its_native_abort_callback() -> None:
    """Model-gated proof that cancellation reaches *inside* one whisper.cpp `full()` call."""
    import os

    model = Path(os.environ.get("CHOWDER_TEST_WHISPER_MODEL", ""))
    if not model.is_file():
        pytest.skip("set CHOWDER_TEST_WHISPER_MODEL to exercise whisper.cpp cancellation")

    from chowder._cancel import QueryCancelledError, QueryCancelToken
    from chowder._native import transcribe
    from chowder.model_runtime import LocalTranscriptionConfig, WhisperCppConfig
    from chowder.whisper.planning import WhisperRuntimeState

    # CPU exercises the same abort callback without depending on Metal availability.
    plan = WhisperRuntimeState(
        LocalTranscriptionConfig(
            model=str(model),
            whisper_cpp=WhisperCppConfig(use_gpu=False),
        )
    ).resolve("read_audio")
    token = QueryCancelToken()
    token.cancel()
    pcm = bytes(16_000 * 4)  # one second of 16 kHz mono f32 silence
    with pytest.raises(QueryCancelledError):
        transcribe(
            pcm,
            str(model),
            "en",
            launch_plan=plan.native_json,
            cancel_check=token.is_set,
        )


def test_threaded_scanner_stops_after_interrupted_first_read() -> None:
    import pyarrow.dataset as ds

    entered = threading.Event()
    release = threading.Event()
    drained = threading.Event()
    schema = pa.schema({"id": pa.int64()})

    batch = pa.record_batch([pa.array([1])], schema=schema)

    def batches():
        entered.set()
        assert release.wait(10)
        for _ in range(10_000):
            yield batch
        drained.set()

    scanner = ds.Scanner.from_batches(batches(), schema=schema, use_threads=True, batch_readahead=0)
    with chowder.Engine() as engine, ThreadPoolExecutor(max_workers=1) as pool:
        engine._register_dataset("src", scanner)
        task = pool.submit(lambda: engine.sql("SELECT sum(id) FROM src").to_arrow_table())
        try:
            assert entered.wait(5)
            engine.interrupt()
            with pytest.raises(chowder.QueryCancelledError):
                task.result(timeout=2)
        finally:
            release.set()
        # Another engine call would flush deferred generators and mask the bug.
        assert not drained.wait(1), "scanner drained its input after interruption"


@pytest.mark.parametrize("files", [1, 6])
def test_interrupt_stops_blocked_pyarrow_file_reads(monkeypatch, files) -> None:
    import io

    import pyarrow.csv as csv
    import pyarrow.dataset as ds
    import pyarrow.fs as fs
    from fsspec.implementations.memory import MemoryFileSystem

    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "2")
    entered = threading.Condition()
    blocked: set[str] = set()
    release = threading.Event()
    drained = threading.Event()
    content = b"id|v\n" + b"1|2\n" * 1_000_000

    class BlockedFile(io.BytesIO):
        def __init__(self, path):
            super().__init__(content)
            self.path = path

        def read(self, size=-1):
            with entered:
                blocked.add(self.path)
                entered.notify_all()
            assert release.wait(10)
            chunk = super().read(size)
            if self.tell() == len(content):
                drained.set()
            return chunk

    class Store(MemoryFileSystem):
        def isfile(self, path):
            return True

        def open(self, path, *args, **kwargs):
            return BlockedFile(path)

    store = fs.PyFileSystem(fs.FSSpecHandler(Store(skip_instance_cache=True)))
    fmt = ds.CsvFileFormat(
        parse_options=csv.ParseOptions(delimiter="|"),
        default_fragment_scan_options=ds.CsvFragmentScanOptions(
            read_options=csv.ReadOptions(block_size=16384)
        ),
    )
    fragments = [
        fmt.make_fragment(f"{i}.csv", filesystem=store, file_size=len(content))
        for i in range(files)
    ]
    data = ds.FileSystemDataset(fragments, pa.schema({"id": pa.int64(), "v": pa.int64()}), fmt)
    with chowder.Engine() as engine, ThreadPoolExecutor(max_workers=1) as pool:
        engine._register_dataset("src", data)
        task = pool.submit(lambda: engine.sql("SELECT sum(id) FROM src").to_arrow_table())
        try:
            with entered:
                assert entered.wait_for(lambda: len(blocked) >= min(files, 2), timeout=5)
            engine.interrupt()
            with pytest.raises(chowder.QueryCancelledError):
                task.result(timeout=2)
        finally:
            release.set()
        assert not drained.wait(1), "PyArrow read through EOF after cancellation"
