"""Local stdio MCP adapter. The engine remains the authority for SQL behavior."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import asynccontextmanager
from importlib.metadata import version
from threading import Event, Lock
from typing import TYPE_CHECKING, Annotated, Any

import anyio
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import (
    SERVER_INFO_META_KEY,
    CallToolResult,
    Implementation,
    TextContent,
    ToolAnnotations,
)
from pydantic import Field

from chowder._cancel import CANCEL_POLL_S
from chowder._cli_output import arrow_value, json_text

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from chowder import Engine

MAX_RESULT_BYTES = 1_048_576
_SERVER_INFO = Implementation(name="Chowder", version=version("chowder"))


def _tool_result(response: dict[str, Any]) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=json_text(response))],
        structured_content=response,
        # Stamp before measuring; the SDK preserves handler-supplied server identity.
        _meta={SERVER_INFO_META_KEY: _SERVER_INFO.model_dump(by_alias=True, exclude_none=True)},
    )


def _result_size(response: dict[str, Any]) -> int:
    return len(_tool_result(response).model_dump_json(by_alias=True, exclude_none=True).encode())


def _fit_response(response: dict[str, Any]) -> dict[str, Any]:
    if _result_size(response) <= MAX_RESULT_BYTES:
        return response
    rows = response["rows"]

    def prefix(count: int) -> dict[str, Any]:
        return {**response, "rows": rows[:count], "row_count": count, "truncated": True}

    low, high = 0, len(rows) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if _result_size(prefix(middle)) <= MAX_RESULT_BYTES:
            low = middle
        else:
            high = middle - 1
    if low == 0:
        raise ValueError(
            "One row exceeds the MCP response budget; select smaller values "
            "or omit binary/media columns"
        )
    return prefix(low)


def query_result(
    engine: Engine, sql: str, max_rows: int, *, check_cancelled: Callable[[], None] | None = None
) -> dict[str, Any]:
    """Bound returned rows/JSON bytes without rewriting the user's SQL or replaying statements."""
    if not sql.strip():
        raise ValueError("SQL must not be empty")
    if not 1 <= max_rows <= 10_000:
        raise ValueError("max_rows must be between 1 and 10000")
    if check_cancelled is not None:
        check_cancelled()
    with engine.sql(sql) as result:
        response: dict[str, Any] = {
            "schema": [{"name": f.name, "type": str(f.type)} for f in result.schema],
            "rows": [],
            "row_count": 0,
            "truncated": False,
        }
        size = len(json_text(response).encode("utf-8"))
        if _result_size(response) > MAX_RESULT_BYTES:
            raise ValueError("Result schema exceeds the MCP response budget; select fewer columns")
        stream = iter(result)
        try:
            for batch in stream:
                for i in range(batch.num_rows):
                    if check_cancelled is not None:
                        check_cancelled()
                    if len(response["rows"]) == max_rows:
                        response["truncated"] = True
                        break
                    row = [arrow_value(column[i]) for column in batch.columns]
                    row_bytes = len(json_text(row).encode("utf-8")) + 2
                    # Reserve space for row_count growth and truncation metadata.
                    if size + row_bytes + 32 > MAX_RESULT_BYTES:
                        if not response["rows"]:
                            raise ValueError(
                                "One row exceeds the MCP response budget; select smaller values "
                                "or omit binary/media columns"
                            )
                        response["truncated"] = True
                        break
                    response["rows"].append(row)
                    size += row_bytes
                if response["truncated"]:
                    break
        finally:
            close_stream = getattr(stream, "close", None)
            if close_stream is not None:
                close_stream()
        response["row_count"] = len(response["rows"])
        return _fit_response(response)


def create_server(*, cache_dir: str | None = None) -> MCPServer[Any]:
    lock = Lock()
    request_lock = anyio.Lock()
    engine: Engine | None = None

    @asynccontextmanager
    async def lifespan(server: MCPServer[Any]) -> AsyncIterator[None]:
        try:
            yield
        finally:

            def close() -> None:
                with lock:
                    if engine is not None:
                        engine.close()

            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(close)

    server = MCPServer(
        _SERVER_INFO.name,
        version=_SERVER_INFO.version,
        instructions=(
            "Run SQL against local or remote multimodal data using read_documents, read_text, "
            "read_csv, read_parquet, read_images, read_audio, read_videos, read_mcap "
            "and read_json. "
            "Use infer and embed for AI queries. SQL executes with this process's filesystem "
            "access and credentials and may have side effects. Session views persist until exit. "
            "Use SQL LIMIT and project only needed columns. Results are row arrays matching schema "
            "order; truncated means more output exists. Binary is base64; "
            "dates and decimals are strings. "
            "Durations use ISO 8601 strings; non-finite floats are strings. "
            "See https://docs.chowder.ai for SQL usage."
        ),
        lifespan=lifespan,
        log_level="WARNING",
    )

    @server.tool(
        name="query",
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=True
        ),
    )
    async def query(
        sql: str,
        max_rows: Annotated[int, Field(ge=1, le=10_000)] = 100,
    ) -> Annotated[CallToolResult, dict[str, Any]]:
        """Execute Chowder SQL. Returns schema, rows, row_count and truncated (up to 1 MiB).

        max_rows bounds returned rows, not SQL execution cost. Use SQL LIMIT to bound work.
        """

        # Keep ownership through cancellation cleanup so interrupt cannot hit a later query.
        async with request_lock:
            cancelled = Event()
            active_engine: Engine | None = None

            def check_cancelled() -> None:
                from chowder import QueryCancelledError

                if cancelled.is_set():
                    raise QueryCancelledError("MCP request cancelled")
                anyio.from_thread.check_cancelled()

            def execute() -> dict[str, Any]:
                nonlocal engine, active_engine
                with lock:
                    from chowder import Engine

                    check_cancelled()
                    try:
                        if engine is None:
                            engine = Engine(cache_dir=cache_dir, progress=False)
                        active_engine = engine
                        return query_result(engine, sql, max_rows, check_cancelled=check_cancelled)
                    except Exception as error:
                        message = str(error)
                        if len(message) > 4096:
                            message = message[:4096] + "…"
                        raise ToolError(message) from error

            try:
                response = await anyio.to_thread.run_sync(execute, abandon_on_cancel=True)
                return _tool_result(response)
            except anyio.get_cancelled_exc_class():
                cancelled.set()
                # Executions can register after the first interrupt; keep signalling until
                # this worker retires, before another request can own the engine.
                with anyio.CancelScope(shield=True):
                    while True:
                        if lock.acquire(blocking=False):
                            lock.release()
                            break
                        if active_engine is not None:
                            active_engine.interrupt()
                        await anyio.sleep(CANCEL_POLL_S)
                raise

    return server


def serve(*, cache_dir: str | None = None) -> None:
    create_server(cache_dir=cache_dir).run(transport="stdio")
