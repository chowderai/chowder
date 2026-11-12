"""Column type labels: canonical SQL spellings for a visible schema and their top-level form."""

from __future__ import annotations

import re
from typing import Any

# Header labels fold the canonical formatter's multiline STRUCT and UNION spellings.
_OPENER_BREAK = re.compile(r"([<(\[])\n[ \t]*")
_CLOSER_BREAK = re.compile(r"\n[ \t]*([>)\]])")
_ITEM_BREAK = re.compile(r",\n[ \t]*")
_OTHER_BREAK = re.compile(r"\n[ \t]*")
_QUOTES = frozenset("'\"")
_OPENERS = frozenset("<([")
_CLOSERS = frozenset(">)]")
# Show only STRUCT or UNION in headers; field details belong in relation display and DESCRIBE.
_COLLAPSED_BODIES = ("STRUCT<", "UNION(")

# Reject adversarial schemas before the recursive native formatter can exhaust its stack.
_MAX_SCHEMA_TYPE_DEPTH = 128
_MAX_SCHEMA_TYPE_NODES = 4_096
_MAX_SCHEMA_TYPE_TEXT_CHARS = 64 * 1024


def _schema_type_work_is_bounded(pa: Any, schema: Any) -> bool:
    """Whether native type formatting fits display's fixed schema-work budget.

    Walk iteratively so the guard itself cannot overflow Python's stack. Child field names and
    time-zone names are the only variable-length text the native type formatter can copy; counting
    them alongside type nodes bounds both its traversal and its intermediate canonical spellings.
    """
    field_count = len(schema)
    if field_count > _MAX_SCHEMA_TYPE_NODES:
        return False

    stack = [(schema.field(index).type, 1) for index in range(field_count)]
    visited = 0
    text_chars = 0
    while stack:
        data_type, depth = stack.pop()
        visited += 1
        if depth > _MAX_SCHEMA_TYPE_DEPTH or visited > _MAX_SCHEMA_TYPE_NODES:
            return False

        if pa.types.is_timestamp(data_type) and data_type.tz is not None:
            text_chars += len(data_type.tz)
            if text_chars > _MAX_SCHEMA_TYPE_TEXT_CHARS:
                return False

        child_types: tuple[tuple[Any, str | None], ...]
        if isinstance(data_type, pa.BaseExtensionType):
            child_types = ((data_type.storage_type, None),)
        elif pa.types.is_dictionary(data_type):
            child_types = ((data_type.value_type, None),)
        else:
            nested_count = data_type.num_fields
            if visited + len(stack) + nested_count > _MAX_SCHEMA_TYPE_NODES:
                return False
            child_types = tuple(
                (data_type.field(index).type, data_type.field(index).name)
                for index in range(nested_count)
            )

        for child_type, child_name in child_types:
            if child_name is not None:
                text_chars += len(child_name)
                if text_chars > _MAX_SCHEMA_TYPE_TEXT_CHARS:
                    return False
            stack.append((child_type, depth + 1))
    return True


def _sql_types_for_arrow_schema(schema: Any) -> tuple[str | None, ...]:
    """Canonical Chowder SQL spellings for each field, or no labels if the formatter declines.

    The native formatter is the one behind relation display and ``DESCRIBE``; a header therefore
    shows exactly the vocabulary a user pastes back into SQL. A conversion failure leaves the
    headers unlabeled rather than failing the table, because labels are presentation, not data.
    """
    import pyarrow as pa

    unlabeled: tuple[str | None, ...] = (None,) * len(schema)
    if not _schema_type_work_is_bounded(pa, schema):
        return unlabeled

    from chowder._native import format_sql_types

    try:
        spellings = format_sql_types(schema)
    except (TypeError, ValueError, pa.ArrowException):
        return unlabeled
    if len(spellings) != len(schema):
        return unlabeled
    return tuple(spellings)


def _pandas_arrow_type(pandas: Any, pa: Any, empty_series: Any) -> Any | None:
    """The Arrow type a Pandas dtype determines by itself, without inspecting any cell value.

    NumPy ``object`` carries no element type, so it stays unlabeled instead of being inferred from
    visible values. Extension dtypes convert an empty slice: the dtype alone drives that conversion,
    and a dtype that pyarrow cannot type yields Arrow's null type, which is also left unlabeled.
    """
    dtype = empty_series.dtype
    if isinstance(dtype, pandas.ArrowDtype):
        return dtype.pyarrow_dtype
    if not isinstance(dtype, pandas.api.extensions.ExtensionDtype):
        if dtype.kind == "O":
            return None
        try:
            return pa.from_numpy_dtype(dtype)
        except (pa.ArrowException, TypeError, ValueError):
            return None
    try:
        arrow_type = pa.array(empty_series).type
    except (pa.ArrowException, TypeError, ValueError):
        return None
    return None if pa.types.is_null(arrow_type) else arrow_type


def _sql_types_for_pandas_frame(pandas: Any, frame: Any) -> tuple[str | None, ...]:
    """Canonical SQL spellings for visible Pandas columns whose dtype determines an Arrow type."""
    import pyarrow as pa

    column_count = frame.shape[1]
    labels: list[str | None] = [None] * column_count
    typed: list[tuple[int, Any]] = []
    for index in range(column_count):
        arrow_type = _pandas_arrow_type(pandas, pa, frame.iloc[:0, index])
        if arrow_type is not None:
            typed.append((index, arrow_type))
    if not typed:
        return tuple(labels)
    schema = pa.schema([pa.field(f"column_{index}", arrow_type) for index, arrow_type in typed])
    for (index, _), spelling in zip(typed, _sql_types_for_arrow_schema(schema), strict=True):
        labels[index] = spelling
    return tuple(labels)


def _single_line_sql_type(spelling: str) -> str:
    """Fold the canonical multi-line layout of nested spellings onto one line."""
    folded = _OPENER_BREAK.sub(r"\1", spelling)
    folded = _CLOSER_BREAK.sub(r"\1", folded)
    folded = _ITEM_BREAK.sub(", ", folded)
    return _OTHER_BREAK.sub(" ", folded)


def _skip_group(text: str, start: int) -> int:
    """Index just past the bracket that closes the group opened before ``start``.

    Quoted identifiers and time-zone names are opaque, so a bracket inside them does not count. A
    spelling that ends before its closer simply ends the group at the end of the text.
    """
    depth = 1
    quote: str | None = None
    index = start
    while index < len(text):
        character = text[index]
        index += 1
        if quote is not None:
            if character == quote:
                quote = None
        elif character in _QUOTES:
            quote = character
        elif character in _OPENERS:
            depth += 1
        elif character in _CLOSERS:
            depth -= 1
            if depth == 0:
                break
    return index


def _at_token_start(text: str, index: int) -> bool:
    return index == 0 or not (text[index - 1].isalnum() or text[index - 1] == "_")


def _high_level_sql_type(spelling: str) -> str:
    """The canonical spelling with every STRUCT and UNION body collapsed to its keyword.

    Every other construct keeps its arguments, so ``ARRAY<VARCHAR>``, ``DOUBLE[4]``, and
    ``TIMESTAMP_TZ(6, 'UTC')`` are unchanged while ``ARRAY<STRUCT<...>>`` reads ``ARRAY<STRUCT>``.
    """
    output: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(spelling):
        character = spelling[index]
        if quote is not None:
            output.append(character)
            index += 1
            if character == quote:
                quote = None
            continue
        if character in _QUOTES:
            quote = character
            output.append(character)
            index += 1
            continue
        collapsed = next(
            (
                keyword
                for keyword in _COLLAPSED_BODIES
                if spelling.startswith(keyword, index) and _at_token_start(spelling, index)
            ),
            None,
        )
        if collapsed is None:
            output.append(character)
            index += 1
            continue
        output.append(collapsed[:-1])
        index = _skip_group(spelling, index + len(collapsed))
    return _single_line_sql_type("".join(output))
