"""Execution-scoped Engine progress wiring and Arrow C-stream lifecycle coverage."""

from __future__ import annotations

import json

import chowder
import pyarrow as pa
import pytest


def test_progress_config_threads_from_constructor() -> None:
    with chowder.Engine(progress=False) as eng:
        assert eng._progress.config.mode == "off"
        assert eng._progress.reporter_for(999_999) is None
        assert eng._progress_active() is False
        assert eng._backend._progress is None
        assert eng._onnx_runtime_state.load_progress is None
        assert eng._whisper_runtime_state._load_progress is None


def test_explicit_progress_overrides_env(monkeypatch) -> None:
    # The suite sets CHOWDER_PROGRESS=0; an explicit progress=True must still win.
    monkeypatch.setenv("CHOWDER_PROGRESS", "0")
    with chowder.Engine(progress=True) as eng:
        assert eng._progress.config.mode == "auto"
    with chowder.Engine() as eng:
        assert eng._progress.config.mode == "off"


def test_default_progress_is_on_when_env_unset(monkeypatch) -> None:
    monkeypatch.delenv("CHOWDER_PROGRESS", raising=False)
    with chowder.Engine() as eng:
        assert eng._progress.config.mode == "auto"


def test_named_progress_mode_threads_from_constructor() -> None:
    with chowder.Engine(progress="json") as eng:
        assert eng._progress.config.mode == "json"


@pytest.mark.parametrize("mode", ["auto", "tty"])
def test_tty_modes_skip_per_batch_query_progress(monkeypatch, mode: str) -> None:
    import chowder._progress._renderers as renderers
    from chowder._progress import ExecutionProgress

    renderers.effective_progress_mode.cache_clear()
    monkeypatch.setattr(renderers.importlib.util, "find_spec", lambda _name: object())

    def forbidden_advance(_self: object, _rows: int) -> None:
        raise AssertionError("TTY drain performed per-batch query accounting")

    try:
        monkeypatch.setattr(ExecutionProgress, "advance_output", forbidden_advance)
        with chowder.Engine(progress=mode) as eng:
            result = eng.sql("SELECT * FROM (VALUES (1), (2), (3)) AS t(x)").to_arrow_table()
    finally:
        renderers.effective_progress_mode.cache_clear()

    assert result.column("x").to_pylist() == [1, 2, 3]


@pytest.mark.parametrize(
    ("limit", "expected_reason"),
    [(1, "limit_reached"), (2, "limit_reached"), (3, "completed")],
)
def test_pygen_physical_scan_owns_limit_termination(
    limit: int,
    expected_reason: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The DataFusion scan boundary, not a producer counter or n+1 read, classifies LIMIT."""
    from chowder._native import PyGenProvider
    from chowder._progress import resolve_reporter

    schema = pa.schema([("value", pa.int64())])
    with chowder.Engine(progress="json") as engine:

        def factory(hints: object):
            reporter = resolve_reporter(engine._progress)
            phase_id = reporter.start_phase(
                "Read",
                total=2,
                unit="item",
                kind="read",
                label="Read synthetic source",
                phase_id="source.read.synthetic",
            )
            hints.progress.bind_phase(phase_id)
            for value in range(2):
                reporter.advance(phase_id)
                yield pa.record_batch([[value]], schema=schema)
            reporter.finish_phase(phase_id, termination_reason="completed")

        engine._session.register_table(
            "native_limit_source",
            PyGenProvider(
                schema,
                factory,
                None,
                None,
                "source.read.synthetic",
            ),
        )
        table = engine.sql(f"SELECT * FROM native_limit_source LIMIT {limit}").to_arrow_table()
        assert table.num_rows == min(limit, 2)

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    finished = next(
        event
        for event in events
        if event.get("phase_id") == "source.read.synthetic" and event["event"] == "finished"
    )
    assert finished["termination_reason"] == expected_reason


def test_pygen_limit_state_binds_each_uniquified_source_phase(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two physical scans sharing a phase base retain distinct execution-local termination."""
    from chowder._native import PyGenProvider
    from chowder._progress import resolve_reporter

    schema = pa.schema([("value", pa.int64())])
    with chowder.Engine(progress="json") as engine:

        def provider(offset: int) -> PyGenProvider:
            def factory(hints):
                reporter = resolve_reporter(engine._progress)
                phase_id = reporter.start_phase(
                    "Read",
                    total=2,
                    unit="item",
                    kind="read",
                    label="Read synthetic source",
                    phase_id="source.read.synthetic",
                    unique=True,
                )
                hints.progress.bind_phase(phase_id)
                for value in range(offset, offset + 2):
                    reporter.advance(phase_id)
                    yield pa.record_batch([[value]], schema=schema)

            return PyGenProvider(
                schema,
                factory,
                None,
                None,
                "source.read.synthetic",
            )

        engine._session.register_table("native_limit_a", provider(0))
        engine._session.register_table("native_limit_b", provider(10))
        table = engine.sql(
            "SELECT * FROM (SELECT * FROM native_limit_a LIMIT 1) "
            "UNION ALL SELECT * FROM (SELECT * FROM native_limit_b LIMIT 1)"
        ).to_arrow_table()
        assert sorted(table.column("value").to_pylist()) == [0, 10]

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    finished = [
        event
        for event in events
        if event.get("phase_id", "").startswith("source.read.synthetic")
        and event["event"] == "finished"
    ]
    assert {event["phase_id"] for event in finished} == {
        "source.read.synthetic",
        "source.read.synthetic.2",
    }
    assert all(event["termination_reason"] == "limit_reached" for event in finished)


def test_pygen_recursive_reset_registers_fresh_limit_state(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A recursive execution's reset scan remains visible to the original query monitor."""
    from chowder._native import PyGenProvider
    from chowder._progress import resolve_reporter

    schema = pa.schema([("value", pa.int64())])
    with chowder.Engine(progress="json") as engine:

        def factory(hints):
            reporter = resolve_reporter(engine._progress)
            phase_id = reporter.start_phase(
                "Read",
                total=2,
                unit="item",
                kind="read",
                label="Read recursive synthetic source",
                phase_id="source.read.recursive-synthetic",
                unique=True,
            )
            assert hints.progress is not None
            hints.progress.bind_phase(phase_id)
            for value in range(2):
                reporter.advance(phase_id)
                yield pa.record_batch([[value]], schema=schema)

        engine._session.register_table(
            "recursive_limit_source",
            PyGenProvider(
                schema,
                factory,
                None,
                None,
                "source.read.recursive-synthetic",
            ),
        )
        table = engine.sql(
            """
            WITH RECURSIVE nums AS (
                SELECT 1
                UNION ALL
                SELECT nums."Int64(1)" + 1
                FROM nums
                CROSS JOIN (SELECT value FROM recursive_limit_source LIMIT 1) source
                WHERE nums."Int64(1)" < 2
            )
            SELECT * FROM nums ORDER BY 1
            """
        ).to_arrow_table()
        assert table.column(0).to_pylist() == [1, 2]

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    finished = [
        event
        for event in events
        if event.get("phase_id", "").startswith("source.read.recursive-synthetic")
        and event["event"] == "finished"
    ]
    assert finished
    assert all(event["termination_reason"] == "limit_reached" for event in finished)


def test_the_model_pins_are_given_the_engine_progress_leaf(monkeypatch) -> None:
    """A real model load is announced on whichever reporter the active drain published, so the pin
    must hold the same ProgressRouter the Engine does — not a copy, and not the Engine itself (that
    closure
    would pin the Engine, and its llama-server, alive past the handle being dropped).

    Asserted at the factory boundary because the closure retains the router there, resolving
    execution reporters later: residency moved into
    the native manager, which holds no Python progress state, so the pin closures carry it instead.
    What has to hold did not change — only who holds it."""
    import chowder.engine._engine as engine_mod

    seen: list[object] = []
    real = engine_mod._boolean_pin_factory

    def recording(host, provenance_resolver, progress=None):
        seen.append(progress)
        return real(host, provenance_resolver, progress)

    monkeypatch.setattr(engine_mod, "_boolean_pin_factory", recording)
    with chowder.Engine(progress=True) as eng:
        assert eng._host is not None, "local mode owns a native model manager"
        assert seen, "local wiring builds its pins through the factory"
        assert all(leaf is eng._progress for leaf in seen), "the LEAF itself, never a copy"


def test_parse_reporter_read_at_first_pull_not_factory_call(monkeypatch) -> None:
    """The read_documents parse phase resolves the exact execution at first pull."""
    import chowder._native as native
    from chowder._cancel import QueryCancelToken, bind_cancel_token, reset_cancel_token
    from chowder._progress import ProgressRouter
    from chowder.arrow._producer import document as producer
    from chowder.engine import _backends

    seen: dict[str, object] = {}

    def fake_iter_document_batches(*_a: object, progress: object = None, **_kw: object) -> object:
        seen["reporter"] = progress
        return iter(())

    monkeypatch.setattr(producer, "iter_document_batches", fake_iter_document_batches)

    captured: dict[str, object] = {}
    real_provider = native.PyGenProvider

    def capture(schema: object, factory: object, *args: object) -> object:
        captured["factory"] = factory
        # Forward any trailing args (the count(*) probe added by CountStarProbeRule) unchanged.
        return real_provider(schema, factory, *args)

    monkeypatch.setattr(native, "PyGenProvider", capture)

    router = ProgressRouter()
    _backends._build_local_provider("/tmp/*.pdf", cache_dir=None, progress=router)
    factory = captured["factory"]

    class Sentinel:
        pass

    sentinel = Sentinel()
    token = QueryCancelToken()
    gen = factory(native.ScanHints())
    router._publish(token.progress_id, sentinel)  # type: ignore[arg-type]
    reset = bind_cancel_token(token)
    try:
        next(gen, None)
    finally:
        reset_cancel_token(reset)
        router._withdraw(token.progress_id, sentinel)  # type: ignore[arg-type]

    assert seen["reporter"] is sentinel, (
        "parse reporter was not resolved from the execution active at first pull"
    )


def test_pipeline_worker_resolves_the_owning_execution_reporter() -> None:
    """The flume worker token, not a manually bound query token, carries progress identity.

    Document layout/OCR/table model loads run on these spawned Stage threads. A source-context-only
    test misses this boundary and would let cold document model loads silently resolve NullReporter.
    """
    from collections.abc import Iterable, Iterator

    import chowder._native as native
    from chowder._cancel import QueryCancelToken, bind_cancel_token, reset_cancel_token
    from chowder._progress import ProgressRouter, resolve_reporter
    from chowder.pipeline import Pipeline, Stage

    observed: list[object] = []
    router = ProgressRouter()

    class Sentinel:
        pass

    sentinel = Sentinel()
    token = QueryCancelToken()

    class ResolveReporterStage(Stage[int, int]):
        def run(self, stream: Iterable[int]) -> Iterator[int]:
            observed.append(resolve_reporter(router))
            yield from stream

    router._publish(token.progress_id, sentinel)  # type: ignore[arg-type]
    reset = bind_cancel_token(token)
    try:
        result = list(native.run_pipeline(Pipeline.linear([ResolveReporterStage()]), [1]))
    finally:
        reset_cancel_token(reset)
        router._withdraw(token.progress_id, sentinel)  # type: ignore[arg-type]

    assert result == [1]
    assert observed == [sentinel], "spawned Stage worker lost the owning query execution identity"


def test_reporter_bind_failure_emits_no_false_query_lifecycle(capsys, monkeypatch) -> None:
    """Observer binding failure must not report a failed query that executes successfully."""

    with chowder.Engine(progress="json") as eng:

        def fail_publish(_execution_id: int, _reporter: object) -> None:
            raise RuntimeError("simulated duplicate binding")

        monkeypatch.setattr(eng._progress, "_publish", fail_publish)
        table = eng.sql("SELECT 1 AS value").to_arrow_table()

    assert table.to_pylist() == [{"value": 1}]
    stderr = capsys.readouterr().err
    assert '"event":"started"' not in stderr
    assert '"event":"finished"' not in stderr


def test_concurrent_relation_cannot_replace_a_retained_iterator_reporter() -> None:
    """Each Relation execution owns its reporter and cannot clear a live sibling drain."""
    from chowder._native import PyGenProvider
    from chowder._progress import ProgressReporter, resolve_reporter

    schema = pa.schema([("x", pa.int64())])

    def retained_factory(_hints):
        yield pa.record_batch([[1]], schema=schema)
        yield pa.record_batch([[2]], schema=schema)

    with chowder.Engine(progress="json") as eng:
        eng._session.register_table("retained_progress", PyGenProvider(schema, retained_factory))
        retained = eng.sql("SELECT * FROM retained_progress")
        retained_execution = retained._pending_execution
        assert retained_execution is not None
        iterator = iter(retained)
        assert next(iterator).num_rows == 1
        retained_reporter = eng._progress.reporter_for(retained_execution.progress_id)
        assert retained_reporter is not None

        observed: list[tuple[object, object]] = []

        def sibling_factory(_hints):
            observed.append(
                (
                    eng._progress.reporter_for(retained_execution.progress_id),
                    resolve_reporter(eng._progress),
                )
            )
            yield pa.record_batch([[3, 4]], schema=schema)

        eng._session.register_table("sibling_progress", PyGenProvider(schema, sibling_factory))
        sibling = eng.sql("SELECT * FROM sibling_progress")
        assert sibling.to_arrow_table().column("x").to_pylist() == [3, 4]
        assert eng._progress.reporter_for(retained_execution.progress_id) is retained_reporter
        assert observed and observed[0][0] is retained_reporter
        assert isinstance(observed[0][1], ProgressReporter)
        assert observed[0][1] is not retained_reporter

        iterator.close()
        assert eng._progress.reporter_for(retained_execution.progress_id) is None


def test_arrow_c_stream_has_full_progress_lifecycle(capsys) -> None:
    import pyarrow as pa

    with chowder.Engine(progress="json") as eng:
        result = eng.sql("SELECT * FROM (VALUES (1), (2), (3)) AS t(x)")
        table = pa.RecordBatchReader.from_stream(result).read_all()

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert table.num_rows == 3
    assert events[0]["kind"] == "query" and events[0]["event"] == "started"
    assert events[-1]["kind"] == "query" and events[-1]["event"] == "finished"
    assert events[-1]["status"] == "success"
    assert events[-1]["completed"] == 3


def test_unrelated_interrupted_error_reports_failure_not_cancellation(capsys, monkeypatch) -> None:
    import pyarrow as pa

    original_execute = chowder.Relation._execute

    def interrupted(relation):
        reader, source_progress, execution = original_execute(relation)

        class InterruptedReader:
            schema = reader.schema

            def __iter__(self):
                raise InterruptedError("simulated EINTR")
                yield  # pragma: no cover - generator shape only

            def close(self):
                reader.close()

        return InterruptedReader(), source_progress, execution

    monkeypatch.setattr(chowder.Relation, "_execute", interrupted)
    with chowder.Engine(progress="json") as eng:
        result = eng.sql("SELECT 1 AS value")
        with pytest.raises((pa.ArrowException, OSError), match="simulated EINTR"):
            pa.table(result)

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert events[-1]["status"] == "failed"
    assert events[-1]["termination_reason"] == "error"
    assert events[-1]["metrics"]["error"] == "InterruptedError"


def test_arrow_c_stream_close_reports_cancellation_and_reclaims(capsys) -> None:
    import pyarrow as pa
    from chowder._native import PyGenProvider

    closed: list[bool] = []
    schema = pa.schema([("x", pa.int64())])

    def factory(_hints):
        try:
            yield pa.record_batch([[1]], schema=schema)
            yield pa.record_batch([[2]], schema=schema)
        finally:
            closed.append(True)

    with chowder.Engine(progress="json") as eng:
        eng._session.register_table("progress_input", PyGenProvider(schema, factory))
        result = eng.sql("SELECT * FROM progress_input")
        reader = pa.RecordBatchReader.from_stream(result)
        assert reader.read_next_batch().num_rows == 1
        reader.close()

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert closed
    assert events[-1]["kind"] == "query" and events[-1]["event"] == "finished"
    assert events[-1]["status"] == "cancelled"
    assert events[-1]["termination_reason"] == "consumer_stopped"
    # The reason rides every finished event, not only the query's — a consumer filtering to one
    # phase must not see a bare `cancelled` with no explanation.
    finished = [e for e in events if e["event"] == "finished"]
    assert finished and all(e["termination_reason"] == "consumer_stopped" for e in finished)


def test_to_arrow_table_reports_output_rows_only_in_terminal_query_event(capsys) -> None:
    """Output rows summarize the result; semantic phases own incremental progress."""
    import pyarrow as pa
    from chowder._native import PyGenProvider

    schema = pa.schema([("x", pa.int64())])

    def factory(_hints):
        for start in range(0, 12, 4):
            yield pa.record_batch([list(range(start, start + 4))], schema=schema)

    with chowder.Engine(progress="json") as eng:
        eng._session.register_table("batched", PyGenProvider(schema, factory))
        table = eng.sql("SELECT * FROM batched").to_arrow_table()

    assert table.num_rows == 12
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    updates = [e["completed"] for e in events if e["kind"] == "query" and e["event"] == "updated"]
    assert updates == []
    assert events[-1]["completed"] == 12
    assert events[-1]["metrics"]["rows_out"] == 12
    assert events[-1]["event"] == "finished"


def test_to_arrow_table_of_an_empty_result_keeps_its_schema() -> None:
    """The batch-by-batch drain must preserve what an Arrow reader's ``read_all()`` gave for free:
    a result with zero batches still carries its schema (``from_batches`` receives the schema)."""
    with chowder.Engine(progress=False) as eng:
        table = eng.sql("SELECT * FROM (VALUES (1)) AS t(x) WHERE x > 99").to_arrow_table()
    assert table.num_rows == 0
    assert table.schema.names == ["x"]
