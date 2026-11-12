"""Bounded adapters for supported materialized table backends."""

from __future__ import annotations

import sys
from typing import Any

from chowder._display._core import _ArrowCell, _TableData
from chowder._display._schema import _sql_types_for_arrow_schema, _sql_types_for_pandas_frame


def _deferred_arrow_rows(columns: Any, row_count: int) -> tuple[tuple[Any, ...], ...]:
    return tuple(
        tuple(_ArrowCell(column[row_index]) for column in columns) for row_index in range(row_count)
    )


def _adapt_arrow_table(
    obj: Any,
    max_rows: int,
    max_columns: int,
    *,
    total_rows: int | None = None,
    total_columns: int | None = None,
) -> _TableData:
    visible_columns = min(obj.num_columns, max_columns)
    visible = obj.select(list(range(visible_columns))).slice(0, max_rows)
    return _TableData(
        headers=tuple(visible.schema.names),
        rows=_deferred_arrow_rows(visible.columns, visible.num_rows),
        total_rows=obj.num_rows if total_rows is None else total_rows,
        total_columns=obj.num_columns if total_columns is None else total_columns,
        types=_sql_types_for_arrow_schema(visible.schema),
    )


def _normalize_pandas_value(pandas: Any, value: Any) -> Any:
    if value is None:
        return None
    if not pandas.api.types.is_scalar(value):
        return value
    try:
        missing = pandas.isna(value)
    except (TypeError, ValueError):
        return value
    return None if bool(missing) else value


def _adapt_table(obj: object, max_rows: int, max_columns: int) -> _TableData | None:
    """Adapt only visible rows, keeping Arrow scalars deferred until cell rendering."""
    import pyarrow as pa

    if isinstance(obj, (pa.Table, pa.RecordBatch)):
        return _adapt_arrow_table(obj, max_rows, max_columns)

    # Do not import dataframe packages merely to inspect an unrelated object.
    pandas = sys.modules.get("pandas")
    if pandas is not None and isinstance(obj, pandas.DataFrame):
        visible = obj.iloc[:max_rows, :max_columns]
        rows = tuple(
            tuple(_normalize_pandas_value(pandas, value) for value in row)
            for row in visible.itertuples(index=False, name=None)
        )
        return _TableData(
            headers=tuple(str(column) for column in visible.columns),
            rows=rows,
            total_rows=len(obj),
            total_columns=obj.shape[1],
            types=_sql_types_for_pandas_frame(pandas, visible),
        )

    polars = sys.modules.get("polars")
    if polars is not None and isinstance(obj, polars.DataFrame):
        visible = obj[:max_rows, :max_columns]
        return _adapt_arrow_table(
            visible.to_arrow(),
            max_rows,
            max_columns,
            total_rows=obj.height,
            total_columns=obj.width,
        )

    return None
