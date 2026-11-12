"""Shared JSON serialization and Arrow-native CLI table presentation."""

from __future__ import annotations

import base64
import datetime as dt
import decimal
import json
import math
from typing import Any, TextIO

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


def json_value(value: Any) -> Any:
    """Retain nested values; encode binary as base64 and non-JSON scalars as strings."""
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, (dt.date, dt.time, dt.datetime)):
        return value.isoformat()
    if isinstance(value, (decimal.Decimal, dt.timedelta)):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    return value


def json_text(value: Any) -> str:
    return json.dumps(json_value(value), ensure_ascii=False, allow_nan=False)


def arrow_value(scalar: pa.Scalar) -> Any:
    """Convert Arrow scalars recursively without losing sub-microsecond precision."""
    if not scalar.is_valid:
        return None
    dtype = scalar.type
    if pa.types.is_time(dtype):
        return scalar.cast(pa.string()).as_py()
    if pa.types.is_timestamp(dtype):
        scale = {"s": 1, "ms": 1000, "us": 1_000_000, "ns": 1_000_000_000}[dtype.unit]
        seconds, fraction = divmod(scalar.value, scale)
        offset = 0
        if dtype.tz:
            local = pc.local_timestamp(scalar)
            # Recover the small timezone offset even when local timestamp ticks wrap int64.
            offset_ticks = (local.value - scalar.value + 2**63) % 2**64 - 2**63
            offset = offset_ticks // scale
        days, clock = divmod(seconds + offset, 86400)
        date = np.datetime_as_string(np.datetime64(days, "D"), unit="D")
        hours, clock = divmod(clock, 3600)
        minutes, seconds = divmod(clock, 60)
        text = f"{date}T{hours:02d}:{minutes:02d}:{seconds:02d}"
        if fraction:
            digits = {"s": 0, "ms": 3, "us": 6, "ns": 9}[dtype.unit]
            text += f".{fraction:0{digits}d}"
        if dtype.tz:
            hours, rest = divmod(abs(offset), 3600)
            minutes, seconds = divmod(rest, 60)
            text += f"{'-' if offset < 0 else '+'}{hours:02d}:{minutes:02d}"
            if seconds:
                text += f":{seconds:02d}"
        return text
    if pa.types.is_duration(dtype):
        digits = {"s": 0, "ms": 3, "us": 6, "ns": 9}[dtype.unit]
        seconds, fraction = divmod(abs(scalar.value), 10**digits)
        text = str(seconds)
        if fraction:
            text += f".{fraction:0{digits}d}".rstrip("0")
        return ("-" if scalar.value < 0 else "") + f"PT{text}S"
    if pa.types.is_struct(dtype):
        if len(set(dtype.names)) != len(dtype.names):
            raise ValueError("Result structs require unique field names")
        return {name: arrow_value(value) for name, value in scalar.items()}
    if pa.types.is_map(dtype):
        return [[arrow_value(entry[0]), arrow_value(entry[1])] for entry in scalar.values]
    if (
        pa.types.is_dictionary(dtype)
        or pa.types.is_union(dtype)
        or pa.types.is_run_end_encoded(dtype)
    ):
        return arrow_value(scalar.value)
    if pa.types.is_nested(dtype):
        return [arrow_value(value) for value in scalar.values]
    return json_value(scalar.as_py())


TABLE_MAX_ROWS = 100
TABLE_MAX_CELL_CHARS = 80


def write_table(result: Any, output: TextIO) -> None:
    """Render a bounded preview from Arrow batches without a DataFrame conversion."""
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    shortened = False

    def cell(text: str) -> str:
        nonlocal shortened
        text = json.dumps(text, ensure_ascii=False)[1:-1]
        if len(text) > TABLE_MAX_CELL_CHARS:
            shortened = True
            return text[: TABLE_MAX_CELL_CHARS - 1] + "…"
        return text

    def value(scalar: Any) -> str:
        if not scalar.is_valid:
            return "NULL"
        if pa.types.is_time(scalar.type):
            return cell(arrow_value(scalar))
        if pa.types.is_timestamp(scalar.type):
            return cell(arrow_value(scalar).replace("T", " ", 1))
        if (
            pa.types.is_dictionary(scalar.type)
            or pa.types.is_union(scalar.type)
            or pa.types.is_run_end_encoded(scalar.type)
        ):
            return value(scalar.value)
        if pa.types.is_nested(scalar.type):
            converted = arrow_value(scalar)
            return cell(json_text(converted))
        if pa.types.is_duration(scalar.type):
            return cell(arrow_value(scalar))
        return cell(str(scalar))

    headers = [cell(name) for name in result.schema.names]
    rows: list[list[str]] = []
    truncated = False
    stream = iter(result)
    try:
        for batch in stream:
            for index in range(batch.num_rows):
                if len(rows) == TABLE_MAX_ROWS:
                    truncated = True
                    break
                rows.append([value(column[index]) for column in batch.columns])
            if truncated:
                break
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()
    table = Table()
    for header in headers:
        table.add_column(Text(header), overflow="fold")
    for row in rows:
        table.add_row(*(Text(text) for text in row))
    Console(file=output, highlight=False, emoji=False).print(table)
    if not rows:
        output.write("(0 rows)\n")
    if truncated:
        output.write(
            f"Showing first {TABLE_MAX_ROWS} rows; more rows exist. "
            "Use --format jsonl or --format csv for all rows.\n"
        )
    if shortened:
        output.write(
            f"Cells longer than {TABLE_MAX_CELL_CHARS} characters are truncated. "
            "Use --format jsonl for complete values.\n"
        )
