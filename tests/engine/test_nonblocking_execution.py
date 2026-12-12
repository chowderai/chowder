"""Execution boundaries are source/callback contracts, not a remote-AI switch."""

import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import chowder
import pyarrow as pa
import pytest
from chowder._native import PyGenProvider

from tests.engine._mock_inference import _extract_document, _message_content, _StubBackedServer
from tests.engine.test_ai_alias_identity import model_engine
from tests.engine.test_remote_ai_publication import serving


@pytest.mark.parametrize("shape", ["plain", "projection", "filter", "union"])
def test_blocking_factory_does_not_prevent_query_interrupt(tmp_path, monkeypatch, shape):
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()
    batch = pa.record_batch({"content": ["factory boundary"]})

    def factory(hints):
        entered.set()
        try:
            assert release.wait(15), "test did not release factory"
            return iter([batch if hints.columns is None else batch.select(hints.columns)])
        finally:
            exited.set()

    with (
        serving(monkeypatch, route="infer:bool" if shape == "filter" else "infer") as server,
        chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
        ) as engine,
    ):
        engine._session.register_table("docs", PyGenProvider(batch.schema, factory))
        sql = {
            "plain": "SELECT * FROM docs",
            "projection": "SELECT infer(content, 'q?', TEXT) FROM docs",
            "filter": "SELECT * FROM docs WHERE infer(content, 'q?', BOOL)['output']",
            "union": "SELECT * FROM (SELECT * FROM docs UNION ALL SELECT * FROM docs)",
        }[shape]
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(lambda: engine.sql(sql).to_arrow_table())
            try:
                assert entered.wait(5)
                engine.interrupt()
                with pytest.raises(chowder.QueryCancelledError):
                    task.result(timeout=3)
            finally:
                release.set()
                if entered.is_set():
                    assert exited.wait(3)
        assert engine.sql("SELECT 9").to_arrow_table().num_rows == 1


def test_plain_local_python_source_uses_the_same_boundary(tmp_path):
    entered, release = threading.Event(), threading.Event()
    batch = pa.record_batch({"content": ["local source boundary"]})

    def factory(hints):
        entered.set()
        assert release.wait(15)
        return iter([batch if hints.columns is None else batch.select(hints.columns)])

    with chowder.Engine(cache_dir=str(tmp_path)) as engine:
        engine._session.register_table("docs", PyGenProvider(batch.schema, factory))
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(lambda: engine.sql("SELECT * FROM docs").to_arrow_table())
            try:
                assert entered.wait(5)
                engine.interrupt()
                with pytest.raises(chowder.QueryCancelledError):
                    task.result(timeout=3)
            finally:
                release.set()
        assert engine.sql("SELECT 9").to_arrow_table().num_rows == 1


@pytest.mark.parametrize("source_kind", ["memory", "python"])
def test_boundary_placement_depends_on_execution_not_remote_configuration(
    tmp_path, monkeypatch, source_kind
):
    table = pa.table({"content": ["first", "second"]})
    with (
        serving(monkeypatch) as server,
        chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
        ) as engine,
    ):
        if source_kind == "memory":
            engine._session.register_memtable("docs", table.to_reader())
        else:

            def source(hints):
                for batch in table.to_batches(max_chunksize=1):
                    yield batch if hints.columns is None else batch.select(hints.columns)

            engine._session.register_table("docs", PyGenProvider(table.schema, source))
        relation = engine.sql("SELECT infer(content, 'q?', TEXT) AS answer FROM docs")
        plan = relation.explain()
        assert "AiProjectExec" in plan
        assert ("BlockingExec" in plan) == (source_kind == "python"), plan
        assert relation.to_arrow_table().num_rows == 2


@pytest.mark.parametrize("mode", ["local", "legacy", "duplex"])
@pytest.mark.parametrize("shape", ["nested_argument", "scalar_sort"])
def test_synchronous_ai_callbacks_remain_interruptible(tmp_path, monkeypatch, mode, shape):
    """Both async row arguments and scalar plan callbacks inherit query authority."""
    entered, release = threading.Event(), threading.Event()

    def hold_request(_kind, _request):
        entered.set()
        assert release.wait(15), "test did not release mock model"

    with model_engine(
        tmp_path, monkeypatch, mode, "infer", _StubBackedServer(reject_request=hold_request)
    ) as engine:
        engine._session.register_memtable("docs", pa.table({"content": ["callback"]}).to_reader())
        sql = {
            "nested_argument": "SELECT infer(infer(content, 'inner', TEXT)['output'], "
            "'outer', TEXT) FROM docs",
            "scalar_sort": "SELECT content FROM docs ORDER BY infer(content, 'sort', TEXT)",
        }[shape]
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(lambda: engine.sql(sql).to_arrow_table())
            try:
                assert entered.wait(5), "callback did not reach the mock model"
                engine.interrupt()
                with pytest.raises(chowder.QueryCancelledError):
                    task.result(timeout=3)
                if mode == "local":
                    assert engine._host._total_in_use() == 0, (
                        "callback cancellation retained a lease"
                    )
            finally:
                release.set()
        assert engine.sql("SELECT 9").to_arrow_table().num_rows == 1
        # Reuse the same model as well as the session after cancellation.
        assert (
            engine.sql("SELECT infer(content, 'recover', TEXT) FROM docs").to_arrow_table().num_rows
            == 1
        )


@pytest.mark.parametrize("mode", ["local", "duplex"])
@pytest.mark.parametrize("first", ["abandoned", "healthy"])
def test_reclaiming_one_scalar_query_leaves_another_query_running(
    tmp_path, monkeypatch, mode, first
):
    entered = {name: [threading.Event(), threading.Event()] for name in ("abandoned", "healthy")}
    release = {name: threading.Event() for name in entered}

    def hold_request(_kind, request):
        document, index = _extract_document(_message_content(request)).split("-", 1)
        entered[document][int(index)].set()
        assert release[document].wait(15), "test did not release model request"

    with model_engine(
        tmp_path,
        monkeypatch,
        mode,
        "infer",
        _StubBackedServer(reject_request=hold_request),
        # Both queries must be active: two deliberately held requests per query.
        remote_concurrency=4,
    ) as engine:
        for name in entered:
            engine._session.register_memtable(
                f"docs_{name}", pa.table({"content": [f"{name}-0", f"{name}-1"]}).to_reader()
            )
        executions = {
            name: engine.sql(
                f"SELECT content FROM docs_{name} ORDER BY infer(content, 'q?', TEXT)"
            )._execute()
            for name in entered
        }
        # Native QueryStream supports concurrent close; Python's outer generator
        # intentionally cannot be closed while another thread executes it.
        readers = {name: execution[0] for name, execution in executions.items()}

        def pull(reader):
            with engine._reclaim_generators():
                return next(reader)

        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = {}
            try:
                # Force either query to occupy its two slots first; success must not depend on
                # the server accidentally interleaving their requests during startup.
                for name in (first, "healthy" if first == "abandoned" else "abandoned"):
                    tasks[name] = pool.submit(pull, readers[name])
                    assert all(event.wait(5) for event in entered[name])
                readers["abandoned"].close()
                with pytest.raises(chowder.QueryCancelledError):
                    tasks["abandoned"].result(timeout=3)
                assert not tasks["healthy"].done(), "cleanup cancelled the unrelated query"
                if mode == "local":
                    assert engine._host._total_in_use() == 1
                release["healthy"].set()
                batch = tasks["healthy"].result(timeout=3)
                assert set(batch.column("content").to_pylist()) == {"healthy-0", "healthy-1"}
            finally:
                for event in release.values():
                    event.set()
                for reader in readers.values():
                    reader.close()


def test_reclaiming_scalar_query_unblocks_queued_query(tmp_path, monkeypatch):
    entered = {
        name: threading.Event() for name in ("abandoned-0", "abandoned-1", "healthy-0", "healthy-1")
    }
    release = {name: threading.Event() for name in ("abandoned", "healthy")}
    queued = {name: threading.Event() for name in ("healthy-0", "healthy-1")}
    queued_jobs = {}

    def hold_request(_kind, request):
        document = _extract_document(_message_content(request))
        entered[document].set()
        assert release[document.split("-", 1)[0]].wait(15), "test did not release model request"

    with (
        serving(
            monkeypatch, mock=_StubBackedServer(reject_request=hold_request), concurrency=2
        ) as server,
        chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
        ) as engine,
    ):
        resources = server._ai_model_resources("infer")
        submit = resources.pool.submit

        def observe_submit(fn, batch):
            job = submit(fn, batch)
            document = batch.column("document")[0].as_py()
            if document in queued:
                queued_jobs[document] = job
                queued[document].set()
            return job

        monkeypatch.setattr(resources.pool, "submit", observe_submit)
        for name in release:
            engine._session.register_memtable(
                f"docs_{name}", pa.table({"content": [f"{name}-0", f"{name}-1"]}).to_reader()
            )
        executions = {
            name: engine.sql(
                f"SELECT content FROM docs_{name} ORDER BY infer(content, 'q?', TEXT)"
            )._execute()
            for name in release
        }
        readers = {name: execution[0] for name, execution in executions.items()}

        def pull(reader):
            with engine._reclaim_generators():
                return next(reader)

        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                abandoned = pool.submit(pull, readers["abandoned"])
                assert all(entered[f"abandoned-{index}"].wait(5) for index in range(2))
                healthy = pool.submit(pull, readers["healthy"])
                # Observe actual queue admission, not a sleep or a merely submitted SQL task.
                assert all(event.wait(5) for event in queued.values())
                assert all(not entered[name].is_set() for name in queued)
                assert all(not job.running() and not job.done() for job in queued_jobs.values())
                assert not healthy.done()

                readers["abandoned"].close()
                with pytest.raises(chowder.QueryCancelledError):
                    abandoned.result(timeout=3)
                assert all(entered[name].wait(5) for name in queued)
                assert not healthy.done(), "cleanup cancelled the queued query"
                release["healthy"].set()
                batch = healthy.result(timeout=3)
                assert set(batch.column("content").to_pylist()) == {"healthy-0", "healthy-1"}
            finally:
                for event in release.values():
                    event.set()
                for reader in readers.values():
                    reader.close()


def _physical_plan(engine, sql: str) -> str:
    return engine.sql(f"EXPLAIN {sql}").to_arrow_table().column("plan")[-1].as_py()


def test_plain_sql_runs_without_blocking_boundaries(tmp_path):
    """Plans of DataFusion's own operators and functions contain no BlockingExec: they are stock
    DataFusion plans."""
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"k": [1, 2, 1], "s": ["a", "b", "c"]}), tmp_path / "t.parquet")
    with chowder.Engine(progress=False) as engine:
        plan = _physical_plan(
            engine,
            f"SELECT lower(s) AS s, count(*) FROM read_parquet('{tmp_path}/*.parquet') "
            "WHERE s LIKE '%a%' GROUP BY lower(s) ORDER BY 2 DESC",
        )
    assert "AggregateExec" in plan and "DataSourceExec" in plan
    assert "BlockingExec" not in plan, plan


def test_python_source_keeps_its_boundary_under_native_operators():
    """A Python factory may block in a poll; only it is isolated, not the aggregate above it."""
    batch = pa.record_batch({"k": [1, 2, 1]})
    with chowder.Engine(progress=False) as engine:
        engine._session.register_table(
            "src", PyGenProvider(batch.schema, lambda hints: iter([batch]))
        )
        plan = _physical_plan(engine, "SELECT k, count(*) FROM src GROUP BY k")
    lines = [line.strip() for line in plan.splitlines()]
    boundary = next(i for i, line in enumerate(lines) if line.startswith("BlockingExec"))
    assert lines[boundary + 1].startswith("PyGenExec"), plan
    assert not any(line.startswith("BlockingExec") for line in lines[:boundary]), plan


def _scan_isolated(plan: str) -> bool:
    lines = [line.strip() for line in plan.splitlines()]
    return any(
        line.startswith("BlockingExec") and below.startswith("DataSourceExec")
        for line, below in itertools.pairwise(lines)
    )


def _parquet(tmp_path):
    """One small Parquet file; callers set target_partitions=1 so pushdown reaches the scan."""
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"k": [0, 1], "s": ["a b", "c"]}), tmp_path / "data.parquet")
    return f"read_parquet('{tmp_path}/')"


@pytest.mark.parametrize("pushed", ["projection", "filter"])
def test_parquet_scan_evaluating_a_udf_keeps_its_boundary(tmp_path, pushed):
    """A UDF pushed into a Parquet scan runs in the scan's poll, so the scan stays isolated."""
    source = _parquet(tmp_path)
    with chowder.Engine(progress=False) as engine:
        engine.sql("SET datafusion.execution.target_partitions = 1").to_arrow_table()
        engine.sql("SET datafusion.execution.parquet.pushdown_filters = true").to_arrow_table()
        sql = {
            "projection": f"SELECT tokens(s) FROM {source}",
            "filter": f"SELECT k FROM {source} WHERE tokens(s) > 0",
        }[pushed]
        plan = _physical_plan(engine, sql)
        assert "tokens(" in next(line for line in plan.splitlines() if "DataSourceExec" in line)
        assert _scan_isolated(plan), plan
        # Built-in expressions and TopK/join dynamic filters in the same scans stay inline.
        for native, dynamic in (
            (f"SELECT upper(s) FROM {source} WHERE length(s) > 0", False),
            (f"SELECT k FROM {source} ORDER BY k LIMIT 1", True),
            (f"SELECT a.k FROM {source} a JOIN {source} b ON a.k = b.k", True),
        ):
            plan = _physical_plan(engine, native)
            assert "BlockingExec" not in plan, plan
            assert not dynamic or "DynamicFilter" in plan, plan


@pytest.mark.parametrize("kind", ["csv", "json"])
def test_synchronous_file_scans_keep_their_boundary(tmp_path, kind):
    """DataFusion's local CSV and JSON readers poll a synchronous reader."""
    path = tmp_path / f"data.{kind}"
    path.write_text("k\n1\n" if kind == "csv" else '{"k": 1}\n')
    with chowder.Engine(progress=False) as engine:
        plan = _physical_plan(engine, f"SELECT k FROM read_{kind}('{path}')")
    assert _scan_isolated(plan), plan


@pytest.mark.parametrize("pushed", ["projection", "filter"])
def test_interrupt_reaches_a_udf_blocked_inside_a_parquet_scan(
    tmp_path, monkeypatch, request, pushed
):
    """The tokenizer loader blocks inside the scan's poll; interrupt must not wait for it."""
    from chowder.runtime import release_catalog

    from tests.engine.test_blocked_filter_callback import _run_fresh
    from tests.engine.test_tokenize import _tokenizer_path

    # The default tokenizer cache is process-global: probe the cold load in a fresh process.
    if _run_fresh(request):
        return
    loading, release = threading.Event(), threading.Event()
    tokenizer = _tokenizer_path(tmp_path)

    def resolve(*_args, **_kwargs):
        loading.set()
        assert release.wait(15), "test did not release the tokenizer loader"
        return tokenizer

    monkeypatch.setattr(release_catalog, "resolve_release_file", resolve)
    data = tmp_path / "data"
    data.mkdir()
    source = _parquet(data)
    sql = {
        "projection": f"SELECT tokens(s) FROM {source}",
        "filter": f"SELECT k FROM {source} WHERE tokens(s) > 0",
    }[pushed]
    with chowder.Engine(progress=False, cache_dir=str(tmp_path / "cache")) as engine:
        engine.sql("SET datafusion.execution.target_partitions = 1").to_arrow_table()
        engine.sql("SET datafusion.execution.parquet.pushdown_filters = true").to_arrow_table()
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(lambda: engine.sql(sql).to_arrow_table())
            try:
                assert loading.wait(5), "tokenizer loader was not reached"
                engine.interrupt()
                with pytest.raises(chowder.QueryCancelledError):
                    task.result(timeout=3)
            finally:
                release.set()
        assert engine.sql("SELECT 9").to_arrow_table().num_rows == 1


def test_interrupt_does_not_wait_for_a_long_inline_poll(tmp_path):
    """With one partition a nested-loop join computes inside a single poll of the root stream.
    The root runs off the waiting thread, so interrupt returns without waiting for that poll,
    which finishes on its worker."""
    import pyarrow.parquet as pq

    for name in ("a", "b"):
        pq.write_table(pa.table({name: pa.array(range(80_000), pa.int64())}), tmp_path / name)
    sql = (
        f"SELECT count(*) FROM read_parquet('{tmp_path}/a') a "
        f"JOIN read_parquet('{tmp_path}/b') b ON a.a + b.b < -1"
    )
    with chowder.Engine(progress=False) as engine:
        engine.sql("SET datafusion.execution.target_partitions = 1").to_arrow_table()
        assert "NestedLoopJoinExec" in _physical_plan(engine, sql)
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(lambda: engine.sql(sql).to_arrow_table())
            # Let the join start; interrupt() ignores a query that has not, so repeat it.
            time.sleep(0.3)
            interrupted = time.monotonic()
            while not task.done() and time.monotonic() - interrupted < 10:
                engine.interrupt()
                time.sleep(0.05)
            with pytest.raises(chowder.QueryCancelledError):
                task.result(timeout=0)
            assert time.monotonic() - interrupted < 1


def _interrupt_after(seconds, query):
    """Runs `query` on this (main) thread, sends SIGINT after `seconds`, and returns how long the
    query took to raise after the signal."""
    import os
    import signal

    timer = threading.Timer(seconds, os.kill, (os.getpid(), signal.SIGINT))
    timer.start()
    start = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            query()
    finally:
        timer.cancel()
    return time.monotonic() - start - seconds


def test_ctrl_c_reaches_a_query_whose_native_work_fills_every_worker(tmp_path):
    """Native operators run on the runtime's workers. While they are all busy, Ctrl-C must still
    reach the thread waiting for the query."""
    import os

    import pyarrow.parquet as pq

    pq.write_table(pa.table({"id": pa.array(range(400_000), pa.int64())}), tmp_path / "t")
    sql = (
        f"SELECT count(*) FROM (SELECT id FROM read_parquet('{tmp_path}/t') LIMIT 400000) a "
        f"JOIN (SELECT id FROM read_parquet('{tmp_path}/t') LIMIT 400000) b ON a.id + b.id < -1"
    )
    with chowder.Engine(progress=False) as engine:
        partitions = max(os.cpu_count() or 1, 2)
        engine.sql(f"SET datafusion.execution.target_partitions = {partitions}").to_arrow_table()
        assert _interrupt_after(1.0, lambda: engine.sql(sql).to_arrow_table()) < 1.0


def test_ctrl_c_reaches_a_filter_over_one_large_in_memory_batch():
    """A memory scan returns its batch unsplit, so one filter poll can take seconds. It runs off
    the waiting thread, which still answers Ctrl-C."""
    ids = pa.array(range(8_000_000), pa.int64())
    table = pa.table({"id": ids, "s": pa.compute.cast(ids, pa.string())}).combine_chunks()
    with chowder.Engine(progress=False) as engine:
        engine.sql("SET datafusion.execution.target_partitions = 1").to_arrow_table()
        engine._session.register_memtable("big", table.to_reader())
        sql = "SELECT id FROM big WHERE regexp_like(repeat(s, 40), '^([0-9]+[0-9])*x$')"
        assert _interrupt_after(0.5, lambda: engine.sql(sql).to_arrow_table()) < 1.0


@pytest.mark.parametrize("stop", ["ctrl_c", "interrupt"])
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT levenshtein(s, t) FROM read_parquet('{path}')",
        "SELECT s FROM read_parquet('{path}') WHERE levenshtein(s, t) > 0",
    ],
    ids=["scan_projection", "filter"],
)
def test_stopping_reaches_a_slow_expression_in_a_single_partition_scan(tmp_path, sql, stop):
    """The thread waiting for a query evaluates no expression, so a slow expression, even one
    pushed into the scan, cannot delay Ctrl-C or interrupt."""
    import pyarrow.parquet as pq

    pq.write_table(
        pa.table(
            {
                "s": ["ab" * 4000 + str(i) for i in range(64)],
                "t": ["ba" * 4000 + str(i) for i in range(64)],
            }
        ),
        tmp_path / "x.parquet",
    )
    with chowder.Engine(progress=False) as engine:
        engine.sql("SET datafusion.execution.target_partitions = 1").to_arrow_table()
        query = sql.format(path=tmp_path / "x.parquet")
        if stop == "ctrl_c":
            assert _interrupt_after(0.3, lambda: engine.sql(query).to_arrow_table()) < 1.0
            return
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(lambda: engine.sql(query).to_arrow_table())
            time.sleep(0.3)
            interrupted = time.monotonic()
            while not task.done() and time.monotonic() - interrupted < 10:
                engine.interrupt()
                time.sleep(0.02)
            with pytest.raises(chowder.QueryCancelledError):
                task.result(timeout=0)
            assert time.monotonic() - interrupted < 1.0


def test_panic_while_creating_a_table_is_an_ordinary_error():
    """CREATE TABLE AS runs its query while planning, before any query stream exists. A panic in a
    native operator there is still an ordinary SQL error, not a PanicException."""
    with chowder.Engine(progress=False) as engine:
        engine._session.register_memtable("t1", pa.table({"a": [1, 2, 3]}).to_reader())
        select = "SELECT MAP {'k': (a + 1)}['k'] AS m FROM t1 WHERE a = 1"
        with pytest.raises(chowder.SQLExecutionError, match="panicked"):
            engine.sql(select).to_arrow_table()
        with pytest.raises(chowder.SQLPlanningError, match="panicked"):
            engine.sql(f"CREATE TABLE demo AS {select}").to_arrow_table()
        assert engine.sql("SELECT 1 AS x").to_arrow_table().column("x").to_pylist() == [1]


def test_partitioned_generator_interrupt_closes_each_stream(monkeypatch):
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "2")
    entered = [threading.Event(), threading.Event()]
    closed = [threading.Event(), threading.Event()]
    release = threading.Event()
    batch = pa.record_batch([pa.array([1])], names=["id"])

    def factory(hints):
        assert hints.partition_count == 2
        try:
            yield batch
            entered[hints.partition].set()
            assert release.wait(10)
            yield batch
        finally:
            closed[hints.partition].set()

    with chowder.Engine() as engine, ThreadPoolExecutor(max_workers=1) as pool:
        engine._session.register_table(
            "src", PyGenProvider(batch.schema, factory, max_partitions=2)
        )
        task = pool.submit(lambda: engine.sql("SELECT sum(id) FROM src").to_arrow_table())
        try:
            assert all(event.wait(5) for event in entered)
            engine.interrupt()
            with pytest.raises(chowder.QueryCancelledError):
                task.result(timeout=3)
        finally:
            release.set()
        deadline = time.monotonic() + 3
        while not all(event.is_set() for event in closed) and time.monotonic() < deadline:
            engine.sql("SELECT 1").to_arrow_table()
            time.sleep(0.01)
        assert all(event.is_set() for event in closed)
