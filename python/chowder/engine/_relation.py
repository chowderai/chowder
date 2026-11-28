"""Lazy relational and single-use statement outputs for Chowder SQL.

``Relation`` is the public read-only SQL contract: planning happens at ``sql()`` time, while every
data consumption starts an independent execution of the same bound logical plan. Display is pure
formatting over immutable schema metadata captured by the native planner; it never reads a source,
loads a model, runs inference, emits progress, or spends a one-shot input.

``StatementResult`` is deliberately separate. DataFusion may apply a DDL/session side effect while
planning, and its pending output can be consumed only once. Calling it a relation would falsely
promise both read-only behavior and re-runnability.
"""

from __future__ import annotations

import html as _html
import weakref
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Self

from chowder._cancel import (
    QUERY_CANCELLED_MARKER,
    QUERY_INTERRUPTED_MARKER,
    QueryCancelledError,
)

if TYPE_CHECKING:
    import pyarrow as pa

    from chowder._native import QueryStream, _QueryExecution
    from chowder.engine._engine import Engine


class _ResultBase:
    """Shared pending-stream and materialization mechanics for SQL outputs."""

    def __init__(
        self,
        engine: Engine,
        query: str,
        *,
        pending: QueryStream,
        used_counted: bool,
        used_native_source: bool,
        source_progress: Any,
        execution: _QueryExecution,
        on_close: Callable[[], None] | None = None,
        progress_on_consume: bool = True,
    ) -> None:
        self._engine = engine
        self._query = query
        self._closed = False
        self._pending: QueryStream | None = pending
        self._pending_execution: _QueryExecution | None = execution
        self._pending_source_progress = source_progress
        self._used_counted = used_counted
        self._used_native_source = used_native_source
        self._progress_on_consume = progress_on_consume
        self._schema = pending.schema
        # A finalize object runs its callback at most once and holds only the callback, never self.
        self._finalizer = weakref.finalize(self, on_close) if on_close is not None else None

    def _fresh_reader(
        self,
    ) -> tuple[QueryStream, bool, bool, Any, _QueryExecution]:
        raise NotImplementedError

    def _check_open(self) -> None:
        """Enforce the owning engine's lifetime before this individual output's lifetime."""
        self._engine._check_open()
        if self._closed:
            raise RuntimeError(self._closed_message())

    def _closed_message(self) -> str:
        name = type(self).__name__
        return (
            f"this {name} is closed (its temp registrations are released); "
            "re-run the read-only query on the engine"
        )

    def _execute(self) -> tuple[QueryStream, Any, _QueryExecution]:
        """Use the dormant planning-time stream first, then delegate later executions."""
        self._check_open()
        if self._pending is not None:
            reader, self._pending = self._pending, None
            source_progress = self._pending_source_progress
            self._pending_source_progress = None
            execution = self._pending_execution
            self._pending_execution = None
            if execution is None:
                raise RuntimeError(f"pending {type(self).__name__} lost its execution context")
            return reader, source_progress, execution
        reader, self._used_counted, self._used_native_source, source_progress, execution = (
            self._fresh_reader()
        )
        return reader, source_progress, execution

    @property
    def schema(self) -> pa.Schema:
        """The exact Arrow result schema, known at plan time without data execution."""
        return self._schema

    @property
    def sql(self) -> str:
        """The original SQL text."""
        return self._query

    def __iter__(self) -> Iterator[pa.RecordBatch]:
        """Execute and stream Arrow RecordBatches."""
        reader, source_progress, execution = self._execute()
        progress_context = (
            self._engine._execution_progress(
                counted=self._used_counted,
                native_source=self._used_native_source,
                source_progress=source_progress,
                execution=execution,
            )
            if self._progress_on_consume
            else nullcontext()
        )
        with progress_context as progress, self._engine._reclaim_generators():
            try:
                if progress is not None and progress.tracks_output:
                    for batch in reader:
                        progress.advance_output(batch.num_rows)
                        yield batch
                else:
                    yield from reader
            finally:
                try:
                    reader.close()
                finally:
                    del reader

    def _progress_reader(self) -> pa.RecordBatchReader:
        """Wrap a native reader in a lazy iterator whose lifetime owns progress."""
        import pyarrow as pa

        reader, source_progress, execution = self._execute()

        def _batches() -> Iterator[pa.RecordBatch]:
            try:
                with self._engine._execution_progress(
                    counted=self._used_counted,
                    native_source=self._used_native_source,
                    source_progress=source_progress,
                    execution=execution,
                ) as progress:
                    try:
                        if progress.tracks_output:
                            for batch in reader:
                                progress.advance_output(batch.num_rows)
                                yield batch
                        else:
                            yield from reader
                    finally:
                        reader.close()
            except KeyboardInterrupt as error:
                raise RuntimeError(f"{QUERY_INTERRUPTED_MARKER}: query interrupted") from error
            except QueryCancelledError as error:
                raise RuntimeError(f"{QUERY_CANCELLED_MARKER}: query cancelled") from error

        return pa.RecordBatchReader.from_batches(reader.schema, _batches())

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        """Execute lazily as an Arrow C-stream consumer pulls batches.

        Arrow's C-stream protocol transports only an error string. Third-party consumers therefore
        raise their own Arrow exception rather than Chowder's typed SQL exceptions; use direct
        iteration or a Chowder materializer when exception taxonomy matters.
        """
        if not self._progress_on_consume or not self._engine._progress_active():
            reader, _source_progress, _execution = self._execute()
            return reader.__arrow_c_stream__(requested_schema)
        return self._progress_reader().__arrow_c_stream__(requested_schema)

    def to_arrow_table(self) -> pa.Table:
        """Execute and materialize the full output as a PyArrow Table."""
        import pyarrow as pa

        # Consume through our iterator before crossing Arrow's exception boundary. Iteration owns
        # query progress, generator reclamation and native stream closure for every materializer.
        return pa.Table.from_batches(list(self), schema=self.schema)

    def to_polars(self) -> Any:
        """Execute and materialize as a Polars DataFrame."""
        import polars as pl

        return pl.from_arrow(self.to_arrow_table())

    def to_pandas(self) -> Any:
        """Execute and materialize as a pandas DataFrame."""
        return self.to_arrow_table().to_pandas()

    def close(self) -> None:
        """Release the pending stream and captured registrations. Idempotent."""
        self._closed = True
        self._pending = None
        self._pending_execution = None
        self._pending_source_progress = None
        if self._finalizer is not None:
            self._finalizer()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class Relation(_ResultBase):
    """A lazy, reusable, read-only Chowder relation.

    Creating and displaying a relation performs planning only. Iteration and materializers are the
    explicit execution boundaries; every execution uses the same immutable bound logical plan.
    """

    def __init__(
        self,
        engine: Engine,
        query: str,
        *,
        pending: QueryStream,
        used_counted: bool,
        used_native_source: bool,
        source_progress: Any,
        execution: _QueryExecution,
        plan: Any,
        display_schema: list[tuple[str, str]],
        reusable: bool = True,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(
            engine,
            query,
            pending=pending,
            used_counted=used_counted,
            used_native_source=used_native_source,
            source_progress=source_progress,
            execution=execution,
            on_close=on_close,
        )
        self._plan = plan
        self._display_schema = tuple(display_schema)
        # A relation over a RecordBatchReader has a valid lazy first execution but cannot be rerun
        # or safely composed into a relation that promises re-runnability.
        self._reusable = reusable

    def _fresh_reader(
        self,
    ) -> tuple[QueryStream, bool, bool, Any, _QueryExecution]:
        plan = self._plan
        if plan is None:
            raise RuntimeError("this Relation is closed; its bound logical plan was released")
        execution = self._engine._session.begin_query()
        return (*self._engine._execute_plan(plan, execution=execution), execution)

    def explain(self) -> str:
        """Return the optimized physical query plan without executing data work."""
        self._check_open()
        plan = self._plan
        if plan is None:
            raise RuntimeError("this Relation is closed; its bound logical plan was released")
        return self._engine._physical_plan(plan)

    def close(self) -> None:
        super().close()
        self._plan = None

    def _schema_text(self) -> str:
        lines = ["Schema:"]
        if not self._display_schema:
            return "Schema:\n    (empty)"
        for identifier, data_type in self._display_schema:
            type_lines = data_type.splitlines() or [data_type]
            lines.append(f"    {identifier} {type_lines[0]}")
            lines.extend(f"    {line}" for line in type_lines[1:])
        return "\n".join(lines)

    def _format_text(self) -> str:
        if self._closed or self._plan is None or self._engine._closed:
            return f"chowder.Relation (closed)\n\n{self._schema_text()}"
        return (
            "chowder.Relation\n\n"
            "An executable query plan.\n\n"
            f"{self._schema_text()}\n\n"
            "Execute:\n"
            "    for batch in relation: ...  # stream Arrow RecordBatches\n"
            "    relation.to_arrow_table()   # materialize Arrow Table\n"
            "    relation.to_polars()        # materialize Polars DataFrame\n"
            "    relation.to_pandas()        # materialize Pandas DataFrame\n\n"
            "Explain:\n"
            "    relation.explain()"
        )

    def __repr__(self) -> str:
        return self._format_text()

    def _repr_html_(self) -> str:
        return (
            '<pre class="chowder-relation" style="white-space: pre-wrap">'
            f"{_html.escape(self._format_text())}</pre>"
        )

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> dict[str, str]:
        return {"text/plain": self._format_text(), "text/html": self._repr_html_()}


class StatementResult(_ResultBase):
    """A single-use output handle for a side-effecting SQL statement."""

    def _closed_message(self) -> str:
        return (
            "this StatementResult is closed; its statement already executed and cannot be re-read"
        )

    def _fresh_reader(
        self,
    ) -> tuple[QueryStream, bool, bool, Any, _QueryExecution]:
        raise RuntimeError(
            "this StatementResult is single-use; call Engine.sql(...) again to submit the "
            "statement explicitly"
        )

    def explain(self) -> str:
        raise RuntimeError(
            "cannot explain a StatementResult because rebuilding its plan could repeat the "
            "statement; inspect a read-only Relation instead"
        )

    def __repr__(self) -> str:
        return (
            "chowder.StatementResult (single-use)\n\n"
            "Consume statement output:\n"
            "  for batch in result: ...\n"
            "  result.to_arrow_table()"
        )

    def _repr_html_(self) -> str:
        return f'<pre class="chowder-statement-result">{_html.escape(repr(self))}</pre>'

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> dict[str, str]:
        return {"text/plain": repr(self), "text/html": self._repr_html_()}


type SqlResult = Relation | StatementResult
