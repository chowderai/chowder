"""Blocking pre-inference callbacks must not own the AI scheduler's poll."""

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder import pipeline
from chowder._native import PyGenProvider
from chowder.pipeline import RowBudget
from chowder.runtime import release_catalog

from tests.engine._mock_inference import YesAsk, _StubBackedServer
from tests.engine.test_ai_alias_identity import model_engine
from tests.engine.test_remote_ai_publication import serving
from tests.engine.test_tokenize import _tokenizer_path


def _run_fresh(request):
    if os.environ.get("CHOWDER_BLOCKED_FILTER_PROBE") == "1":
        return False
    result = subprocess.run(
        [sys.executable, "-m", "pytest", request.node.nodeid, "-q", "-p", "no:cacheprovider"],
        env={**os.environ, "CHOWDER_BLOCKED_FILTER_PROBE": "1"},
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return True


@pytest.mark.parametrize(
    ("callback", "action"),
    [
        (callback, action)
        for callback in ("tokens", "budget")
        for action in ("failure", "interrupt", "delivery", "limit", "error")
    ]
    + [("tokens", "mixed_failure")],
)
def test_blocked_filter_callback(tmp_path, monkeypatch, request, callback, action):
    # The default tokenizer cache is process-global. Each tokenization probe
    # needs a fresh process so a previous test cannot hide the cold-load boundary.
    if callback == "tokens" and _run_fresh(request):
        return

    loading, release, failed = (threading.Event() for _ in range(3))
    produced = []
    reject_callback = action == "error"
    inject_failure = action.endswith("failure")
    mixed = action == "mixed_failure"
    monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "1")
    monkeypatch.setenv("CHOWDER_AI_CONVEYOR_WINDOW", "2")
    monkeypatch.setenv("CHOWDER_DYN_WARMUP_ROWS", "1")
    monkeypatch.setenv("CHOWDER_DYN_FLOOR_ROWS", "1")

    def block():
        loading.set()
        assert release.wait(15), "test did not release the blocking callback"
        if reject_callback:
            raise RuntimeError("blocked callback test error")

    if callback == "tokens":
        tokenizer = _tokenizer_path(tmp_path)

        def resolve(*_args, **_kwargs):
            block()
            return tokenizer

        monkeypatch.setattr(release_catalog, "resolve_release_file", resolve)
    else:

        class BlockingBudget:
            def __init__(self, *args, **kwargs):
                self.inner = RowBudget(*args, **kwargs)
                self.grants = 0

            def __getattr__(self, name):
                return getattr(self.inner, name)

            def grant(self, count):
                self.grants += 1
                # Warmup, first batch, then second batch. The first model reply
                # waits for this callback, keeping selectivity deterministic.
                if self.grants == 3:
                    block()
                return self.inner.grant(count)

        monkeypatch.setattr(pipeline, "RowBudget", BlockingBudget)

    with serving(
        monkeypatch, route="infer" if mixed else "infer:bool", include_bool=mixed
    ) as server:
        original = server.do_exchange

        class Writer:
            def __init__(self, writer):
                self.writer = writer

            def __getattr__(self, name):
                return getattr(self.writer, name)

            def write_batch(self, batch):
                if mixed:
                    # The batch transport must receive its first result before
                    # it can request the next cheap-filtered input batch.
                    self.writer.write_batch(batch)
                if action != "limit":
                    assert loading.wait(5), "second batch did not enter callback"
                if not mixed:
                    self.writer.write_batch(batch)
                if inject_failure:
                    raise flight.FlightServerError("terminal failure during filter callback")

        def exchange(context, descriptor, reader, writer):
            if mixed and json.loads(descriptor.command).get("fn") not in {"infer", "embed"}:
                return original(context, descriptor, reader, writer)
            try:
                original(context, descriptor, reader, Writer(writer))
            finally:
                failed.set()

        monkeypatch.setattr(server, "do_exchange", exchange)
        table = pa.table({"id": [0, 1, 2], "content": ["first", "second", "third"]})

        def source(hints):
            for index, batch in enumerate(table.to_batches(max_chunksize=1)):
                produced.append(index)
                yield batch if hints.columns is None else batch.select(hints.columns)

        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
        ) as engine:
            engine._session.register_table("docs", PyGenProvider(table.schema, source))
            cheap = "CASE WHEN id = 0 THEN TRUE ELSE tokens(content) > 0 END"
            if callback == "budget":
                cheap = "id >= 0"
            limit = 1 if action == "limit" else 3
            suffix = f" LIMIT {limit}" if callback == "budget" or action == "limit" else ""
            sql = (
                f"SELECT id FROM docs WHERE {cheap} "
                f"AND infer(content, 'q?', BOOL)['output']{suffix}"
            )
            if mixed:
                sql += " AND infer(content, 'describe?', TEXT)['output'] IS NOT NULL"
            reader = iter(engine.sql(sql)) if action == "delivery" else None
            with ThreadPoolExecutor(max_workers=1) as pool:
                task = pool.submit(
                    (lambda: next(reader))
                    if reader is not None
                    else (lambda: engine.sql(sql).to_arrow_table())
                )
                try:
                    if action == "limit":
                        assert task.result(timeout=5).column("id").to_pylist() == [0]
                        assert not loading.is_set(), "LIMIT admitted the unnecessary callback"
                    else:
                        assert loading.wait(5), "callback was not exercised"
                        if action.endswith("failure"):
                            assert failed.wait(5), "server did not fail"
                            with pytest.raises(chowder.SQLExecutionError, match="terminal failure"):
                                task.result(timeout=2)
                        elif action == "interrupt":
                            engine.interrupt()
                            with pytest.raises(chowder.QueryCancelledError):
                                task.result(timeout=2)
                        elif action == "delivery":
                            assert task.result(timeout=2).column("id").to_pylist() == [0]
                            assert produced == [0, 1], "callback wait admitted more source input"
                        else:
                            release.set()
                            with pytest.raises(chowder.SQLExecutionError, match="blocked callback"):
                                task.result(timeout=3)
                finally:
                    release.set()
                    with suppress(chowder.SQLExecutionError, chowder.QueryCancelledError):
                        task.result(timeout=5)
                    if reader is not None:
                        reader.close()
            inject_failure = False
            reject_callback = False
            assert engine.sql("SELECT 9").to_arrow_table().num_rows == 1
            # Recover on the same engine, source, model and callback path.
            assert engine.sql(sql).to_arrow_table().num_rows == limit


def test_local_filter_retires_model_while_tokenizer_is_blocked(tmp_path, monkeypatch, request):
    if _run_fresh(request):
        return
    loading, release = threading.Event(), threading.Event()
    tokenizer = _tokenizer_path(tmp_path)

    def resolve(*_args, **_kwargs):
        loading.set()
        assert release.wait(15)
        return tokenizer

    def hold_first_response(_kind, _request):
        assert loading.wait(5), "second input never reached the tokenizer"

    monkeypatch.setattr(release_catalog, "resolve_release_file", resolve)
    monkeypatch.setenv("CHOWDER_AI_CONVEYOR_WINDOW", "2")
    with model_engine(
        tmp_path,
        monkeypatch,
        "local",
        "infer:bool",
        _StubBackedServer(ask=YesAsk(), reject_request=hold_first_response),
    ) as engine:
        table = pa.table({"id": [0, 1], "content": ["first", "second"]})
        engine._session.register_memtable("docs", table.to_reader(max_chunksize=1))
        sql = """SELECT id FROM docs
            WHERE CASE WHEN id = 0 THEN TRUE ELSE tokens(content) > 0 END
            AND infer(content, 'q?', BOOL)['output']"""
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(lambda: engine.sql(sql).to_arrow_table())
            try:
                assert loading.wait(5)
                engine.interrupt()
                with pytest.raises(chowder.QueryCancelledError):
                    task.result(timeout=2)
                # Test before releasing the callback, not eventual cleanup.
                assert engine._host._total_in_use() == 0
            finally:
                release.set()
                with suppress(chowder.QueryCancelledError):
                    task.result(timeout=5)
        assert engine.sql(sql).to_arrow_table().num_rows == 2
