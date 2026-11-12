"""Protocol-level MCP regressions using the official SDK and the actual SQL engine."""

from __future__ import annotations

import asyncio
import os
import sys
from importlib.metadata import version

import anyio
import pytest
from mcp import Client, StdioServerParameters


def test_stdio_handshake_query_errors_and_session(tmp_path):
    async def exercise():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "chowder", "mcp", "--directory", str(tmp_path)],
            env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHON_DOTENV_DISABLED": "1"},
        )
        async with Client(params, read_timeout_seconds=30) as client:
            assert client.server_info.version == version("chowder")
            tools = (await client.list_tools()).tools
            assert [tool.name for tool in tools] == ["query"]
            assert tools[0].annotations.read_only_hint is False
            assert tools[0].input_schema["properties"]["max_rows"]["maximum"] == 10_000
            result = await client.call_tool("query", {"sql": "SELECT 42 AS answer"})
            assert not result.is_error
            assert result.structured_content == {
                "schema": [{"name": "answer", "type": "int64"}],
                "rows": [[42]],
                "row_count": 1,
                "truncated": False,
            }
            for sql in ["SELECT FROM", ""]:
                error = await client.call_tool("query", {"sql": sql})
                assert error.is_error
            invalid = await client.call_tool("query", {"sql": "SELECT 1", "max_rows": 0})
            assert invalid.is_error
            created = await client.call_tool("query", {"sql": "CREATE VIEW demo AS SELECT 7 AS x"})
            assert not created.is_error
            rows = await client.call_tool("query", {"sql": "SELECT * FROM demo"})
            assert rows.structured_content["rows"] == [[7]]
            limited = await client.call_tool(
                "query",
                {
                    "sql": "SELECT * FROM (VALUES (1),(2),(3)) t(x)",
                    "max_rows": 2,
                },
            )
            assert limited.structured_content["rows"] == [[1], [2]]
            assert limited.structured_content["truncated"] is True
            exact = await client.call_tool("query", {"sql": "SELECT * FROM demo", "max_rows": 1})
            assert exact.structured_content["truncated"] is False
            (tmp_path / "sample.csv").write_text("value\n9\n")
            local = await client.call_tool("query", {"sql": "SELECT * FROM read_csv('sample.csv')"})
            assert local.structured_content["rows"] == [[9]]
            # Errors and partial result consumption must not poison the engine session.
            again = await client.call_tool("query", {"sql": "SELECT 1 AS x"})
            assert not again.is_error
            concurrent = await asyncio.gather(
                *[client.call_tool("query", {"sql": f"SELECT {i} AS x"}) for i in range(4)]
            )
            assert [item.structured_content["rows"] for item in concurrent] == [
                [[i]] for i in range(4)
            ]

    asyncio.run(exercise())


def test_mcp_byte_budget_and_cleanup(monkeypatch):
    import pytest
    from chowder import Engine, mcp_server

    monkeypatch.setattr(mcp_server, "MAX_RESULT_BYTES", 650)
    with Engine(progress=False) as engine:
        result = mcp_server.query_result(
            engine,
            "SELECT repeat('x', 80) AS x FROM (VALUES (1),(2),(3),(4)) t(i)",
            100,
        )
        assert result["truncated"] and 0 < result["row_count"] < 4
        assert len(mcp_server.json_text(result).encode()) <= 650
        with pytest.raises(ValueError, match="One row exceeds"):
            mcp_server.query_result(engine, "SELECT repeat('x', 1000) AS x", 100)
        assert mcp_server.query_result(engine, "SELECT 1 AS x", 100)["rows"] == [[1]]


def test_cancellation_closes_partial_result_and_preserves_session():
    import pytest
    from chowder import Engine, QueryCancelledError
    from chowder.mcp_server import query_result

    calls = 0

    def cancel_after_first_row():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise QueryCancelledError("fixture cancellation")

    with Engine(progress=False) as engine:
        with pytest.raises(QueryCancelledError, match="fixture cancellation"):
            query_result(
                engine,
                "SELECT * FROM (VALUES (1),(2),(3)) t(x)",
                100,
                check_cancelled=cancel_after_first_row,
            )
        assert calls == 3
        assert query_result(engine, "SELECT 42 AS x", 100)["rows"] == [[42]]


def test_client_cancellation_interrupts_blocked_engine_and_recovers(monkeypatch):
    from threading import Event

    import anyio
    import chowder
    from chowder.mcp_server import create_server

    started, interrupted, closed = Event(), Event(), Event()
    original_engine = chowder.Engine

    class BlockingEngine:
        def __init__(self, **kwargs):
            self.engine = original_engine(**kwargs)

        def sql(self, sql):
            assert sql != "queued fixture", "Cancelled queued SQL must not execute"
            if sql == "blocked fixture":
                started.set()
                assert interrupted.wait(5), "MCP cancellation did not interrupt the engine"
                raise chowder.QueryCancelledError("cancelled fixture")
            return self.engine.sql(sql)

        def interrupt(self):
            interrupted.set()
            self.engine.interrupt()

        def close(self):
            self.engine.close()
            closed.set()

    monkeypatch.setattr(chowder, "Engine", BlockingEngine)

    async def exercise():
        async with Client(create_server()) as client:
            async with anyio.create_task_group() as tasks:

                async def blocked(*, task_status):
                    with anyio.CancelScope() as scope:
                        task_status.started(scope)
                        await client.call_tool("query", {"sql": "blocked fixture"})

                scope = await tasks.start(blocked)
                assert await anyio.to_thread.run_sync(started.wait, 3)

                async def queued(*, task_status):
                    with anyio.CancelScope() as pending:
                        task_status.started(pending)
                        await client.call_tool("query", {"sql": "queued fixture"})

                pending = await tasks.start(queued)
                await anyio.sleep(0.05)
                pending.cancel()
                await anyio.sleep(0.05)
                assert not interrupted.is_set()
                scope.cancel()
                assert await anyio.to_thread.run_sync(interrupted.wait, 3)
            with anyio.fail_after(3):
                result = await client.call_tool("query", {"sql": "SELECT 42 AS x"})
            assert not result.is_error and result.structured_content["rows"] == [[42]]
        assert closed.is_set()

    anyio.run(exercise)


def test_cancellation_survives_late_native_execution_registration(monkeypatch):
    from threading import Event

    import anyio
    import chowder
    import pyarrow as pa
    from chowder._native import PyGenProvider
    from chowder.mcp_server import create_server

    before_registration, cancelled_before_registration = Event(), Event()
    source_started, source_stopped, release = Event(), Event(), Event()
    actual_engine = chowder.Engine

    class GatedEngine:
        def __init__(self, **kwargs):
            self.engine = actual_engine(**kwargs)

            def factory(_hints):
                from chowder._cancel import is_cancelled

                def batches():
                    source_started.set()
                    try:
                        while not is_cancelled() and not release.wait(0.01):
                            pass
                    finally:
                        source_stopped.set()
                    return
                    yield

                return batches()

            self.engine._session.register_table(
                "late_source", PyGenProvider(pa.schema([("x", pa.int64())]), factory)
            )

        def sql(self, sql):
            if "late_source" in sql:
                before_registration.set()
                assert cancelled_before_registration.wait(3)
            return self.engine.sql(sql)

        def interrupt(self):
            self.engine.interrupt()
            if before_registration.is_set():
                cancelled_before_registration.set()

        def close(self):
            self.engine.close()

    monkeypatch.setattr(chowder, "Engine", GatedEngine)

    async def exercise():
        try:
            async with Client(create_server()) as client, anyio.create_task_group() as tasks:

                async def query(*, task_status):
                    with anyio.CancelScope() as scope:
                        task_status.started(scope)
                        await client.call_tool("query", {"sql": "SELECT * FROM late_source"})

                scope = await tasks.start(query)
                assert await anyio.to_thread.run_sync(before_registration.wait, 3)
                scope.cancel()
                try:
                    with anyio.fail_after(3):
                        recovered = await client.call_tool("query", {"sql": "SELECT 42 AS x"})
                    assert not recovered.is_error
                    assert recovered.structured_content["rows"] == [[42]]
                    if source_started.is_set():
                        assert await anyio.to_thread.run_sync(source_stopped.wait, 1)
                finally:
                    release.set()
        finally:
            release.set()

    anyio.run(exercise)


def test_full_mcp_result_budget_includes_text_and_escaping():
    import json

    from chowder.mcp_server import MAX_RESULT_BYTES, create_server

    async def exercise():
        async with Client(create_server()) as client:
            for sql in [
                "SELECT repeat('x',600000) AS x",
                "SELECT repeat(chr(34) || chr(92) || chr(10),100000) AS x",
                "SELECT repeat('é',300000) AS x",
            ]:
                result = await client.call_tool("query", {"sql": sql})
                assert len(result.model_dump_json(by_alias=True, exclude_none=True).encode()) <= (
                    MAX_RESULT_BYTES
                )
                assert result.is_error
            result = await client.call_tool(
                "query",
                {
                    "sql": "SELECT repeat('x',200000) AS x FROM (VALUES (1),(2),(3)) t(i)",
                },
            )
            assert not result.is_error
            assert result.structured_content["row_count"] == 2
            assert result.structured_content["truncated"] is True
            assert json.loads(result.content[0].text) == result.structured_content
            assert len(result.model_dump_json(by_alias=True, exclude_none=True).encode()) <= (
                MAX_RESULT_BYTES
            )
            error = await client.call_tool(
                "query",
                {
                    "sql": 'SELECT * FROM "' + "unknown_" + "x" * 1_100_000 + '"',
                },
            )
            assert error.is_error
            assert len(error.model_dump_json(by_alias=True, exclude_none=True).encode()) <= (
                MAX_RESULT_BYTES
            )

    anyio.run(exercise)


def test_mcp_byte_budget_includes_sdk_server_metadata():
    from chowder.mcp_server import MAX_RESULT_BYTES, create_server
    from mcp.types import SERVER_INFO_META_KEY

    async def exercise():
        async with Client(create_server()) as client:
            empty = await client.call_tool("query", {"sql": "SELECT '' AS x"})
            overhead = len(empty.model_dump_json(by_alias=True, exclude_none=True).encode())
            boundary = (MAX_RESULT_BYTES - overhead) // 2
            for length in [524137, boundary, boundary + 1]:
                result = await client.call_tool(
                    "query", {"sql": f"SELECT repeat('x',{length}) AS x"}
                )
                size = len(result.model_dump_json(by_alias=True, exclude_none=True).encode())
                assert size <= MAX_RESULT_BYTES
                assert result.meta[SERVER_INFO_META_KEY] == client.server_info.model_dump(
                    by_alias=True, exclude_none=True
                )
                if length == boundary:
                    assert not result.is_error
                    assert result.structured_content["rows"] == [["x" * length]]
                    assert MAX_RESULT_BYTES - size < 2
                else:
                    assert result.is_error

    anyio.run(exercise)


def test_stdio_temporal_precision_in_nested_values(tmp_path):
    import json

    async def exercise():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "chowder", "mcp", "--directory", str(tmp_path)],
            env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHON_DOTENV_DISABLED": "1"},
        )
        time = "12:34:56.123456789"
        sql = (
            f"SELECT TIME '{time}' AS t, "
            "TIMESTAMP '1969-12-31 23:59:59.999999999' AS ts, "
            f"[TIME '{time}', NULL] AS times, "
            f"named_struct('items', [named_struct('t', TIME '{time}')]) AS info, "
            f"map(['t'], [TIME '{time}']) AS mapped, CAST(NULL AS TIME) AS missing"
        )
        async with Client(params) as client:
            result = await client.call_tool("query", {"sql": sql})
            assert not result.is_error
            assert result.structured_content["rows"] == [
                [
                    time,
                    "1969-12-31T23:59:59.999999999",
                    [time, None],
                    {"items": [{"t": time}]},
                    [["t", time]],
                    None,
                ]
            ]
            assert json.loads(result.content[0].text) == result.structured_content

    anyio.run(exercise)


@pytest.mark.parametrize(
    "zone,expected",
    [
        (None, ["10000-01-01T00:00:00.123", "0000-01-01T00:00:00.123"]),
        ("UTC", ["10000-01-01T00:00:00.123+00:00", "0000-01-01T00:00:00.123+00:00"]),
        ("+05:30", ["10000-01-01T05:30:00.123+05:30", "0000-01-01T05:30:00.123+05:30"]),
        (
            "America/Los_Angeles",
            ["9999-12-31T16:00:00.123-08:00", "-001-12-31T16:07:02.123-07:52:58"],
        ),
    ],
)
def test_stdio_extended_timestamp_range(tmp_path, zone, expected):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    values = pa.array([253402300800123, -62167219199877], type=pa.timestamp("ms", tz=zone))
    pq.write_table(
        pa.table(
            {
                "ts": values,
                "nested": pa.StructArray.from_arrays([values], names=["ts"]),
                "items": pa.ListArray.from_arrays(pa.array([0, 1, 2], type=pa.int32()), values),
            }
        ),
        tmp_path / "timestamps.parquet",
    )

    async def exercise():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "chowder", "mcp", "--directory", str(tmp_path)],
            env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHON_DOTENV_DISABLED": "1"},
        )
        async with Client(params) as client:
            result = await client.call_tool(
                "query", {"sql": "SELECT * FROM read_parquet('timestamps.parquet')"}
            )
            assert not result.is_error
            assert result.structured_content["rows"] == [
                [text, {"ts": text}, [text]] for text in expected
            ]
            assert json.loads(result.content[0].text) == result.structured_content

    anyio.run(exercise)


def test_mcp_instructions_scope_iso8601_to_durations():
    from chowder.mcp_server import create_server

    async def exercise():
        async with Client(create_server()) as client:
            assert "dates and decimals are strings." in client.instructions
            assert "Durations use ISO 8601 strings;" in client.instructions

    anyio.run(exercise)
