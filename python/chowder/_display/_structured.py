"""Bounded formatting for JSON and Python or Arrow structural containers."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from chowder._display._core import (
    _BINARY_PREVIEW_BYTES,
    _MAX_SCALAR_CHARS,
    _SURROGATE_CODE_POINTS,
    _ArrowCell,
    _escape_html,
    _RenderedCell,
    _safe_repr,
)

_MAX_STRUCTURED_CHARS = 20_000
_MAX_STRUCTURED_SOURCE_CHARS = 20_000
_MAX_STRUCTURED_KEY_CHARS = 256
_MAX_STRUCTURED_NODES = 512
_MAX_STRUCTURED_DEPTH = 8
_MAX_INLINE_SEQUENCE_ITEMS = 8
_MAX_INLINE_SEQUENCE_CHARS = 80
_STRUCTURED_INDENT = 4


@dataclass(frozen=True, slots=True)
class _JsonObject:
    """A parsed JSON object that preserves source order and duplicate keys."""

    entries: tuple[tuple[str, Any], ...]


class _JsonNumber(str):
    """An exact JSON number token kept out of Python numeric conversion."""


_StructuredKind = Literal["object", "array"]
_StructuredLimit = Literal["characters", "nodes", "depth", "scalar"]


@dataclass(slots=True)
class _StructuredFormatState:
    remaining_nodes: int = _MAX_STRUCTURED_NODES
    limits: set[_StructuredLimit] = field(default_factory=set)

    def limit(self, reason: _StructuredLimit) -> None:
        self.limits.add(reason)


@dataclass(frozen=True, slots=True)
class _StructuredFragment:
    lines: tuple[str, ...]
    length: int

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass(frozen=True, slots=True)
class _StructuredPreview:
    text: str
    limits: frozenset[_StructuredLimit]

    @property
    def truncated(self) -> bool:
        return bool(self.limits)


_TIME_UNIT_SCALE = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}
_TIME_UNIT_DIGITS = {"s": 0, "ms": 3, "us": 6, "ns": 9}


@lru_cache(maxsize=64)
def _arrow_timezone(name: str) -> Any:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        try:
            return datetime.fromisoformat(f"2000-01-01T00:00:00{name}").tzinfo
        except ValueError:
            return None


def _format_arrow_timestamp(value: int, unit: str, timezone_name: str | None) -> str:
    scale = _TIME_UNIT_SCALE[unit]
    whole_seconds, fraction = divmod(value, scale)
    try:
        if timezone_name is None:
            stamp = datetime(1970, 1, 1) + timedelta(seconds=whole_seconds)
            suffix = ""
        else:
            arrow_timezone = _arrow_timezone(timezone_name)
            if arrow_timezone is None:
                return f"{value} {unit} since 1970-01-01 [timezone {timezone_name!r} unavailable]"
            stamp = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=whole_seconds)
            stamp = stamp.astimezone(arrow_timezone)
            offset = stamp.strftime("%z")
            suffix = f"{offset[:3]}:{offset[3:]}" if offset else f" [{timezone_name}]"
        rendered = stamp.strftime("%Y-%m-%d %H:%M:%S")
    except (OverflowError, ValueError):
        return f"{value} {unit} since 1970-01-01{f' [{timezone_name}]' if timezone_name else ''}"
    digits = _TIME_UNIT_DIGITS[unit]
    if digits:
        rendered += f".{fraction:0{digits}d}"
    return f"{rendered}{suffix}"


def _format_arrow_time(value: int, unit: str) -> str:
    scale = _TIME_UNIT_SCALE[unit]
    whole_seconds, fraction = divmod(value, scale)
    hours, remainder = divmod(whole_seconds, 3_600)
    minutes, seconds = divmod(remainder, 60)
    rendered = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    digits = _TIME_UNIT_DIGITS[unit]
    if digits:
        rendered += f".{fraction:0{digits}d}"
    return rendered


def _arrow_type_matches(pa: Any, data_type: Any, *predicates: str) -> bool:
    return any(
        (predicate := getattr(pa.types, name, None)) is not None and predicate(data_type)
        for name in predicates
    )


def _arrow_string_source_prefix(scalar: Any, byte_limit: int) -> tuple[str, int, int]:
    buffer = scalar.as_buffer()
    raw_prefix = buffer.slice(0, min(buffer.size, byte_limit)).to_pybytes()
    # Slice before replacing surrogate-escaped bytes so consumed-byte accounting stays exact.
    source_text = raw_prefix.decode("utf-8", errors="surrogateescape")
    return source_text, len(raw_prefix), buffer.size


def _display_arrow_source_text(source_text: str) -> str:
    return source_text.encode("utf-8", errors="surrogateescape").decode("utf-8", errors="replace")


def _is_arrow_json(data_type: Any) -> bool:
    return getattr(data_type, "extension_name", None) == "arrow.json"


def _arrow_extension_storage_type(data_type: Any) -> Any | None:
    if not isinstance(getattr(data_type, "extension_name", None), str):
        return None
    return getattr(data_type, "storage_type", None)


def _is_bounded_arrow_semantic_scalar_type(pa: Any, data_type: Any) -> bool:
    # Trust only exact built-in extension classes; extension names are user-controlled.
    return any(
        type(data_type) is getattr(pa, class_name, None) for class_name in ("UuidType", "Bool8Type")
    )


def _arrow_extension_storage_cell(scalar: Any) -> _ArrowCell | None:
    if _arrow_extension_storage_type(scalar.type) is None:
        return None
    return _ArrowCell(scalar.value)


def _deferred_arrow_extension_storage_cell(scalar: Any) -> _ArrowCell | None:
    storage = _arrow_extension_storage_cell(scalar)
    if storage is None:
        return None
    import pyarrow as pa

    if _is_bounded_arrow_semantic_scalar_type(pa, scalar.type):
        return None
    return storage


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value}")


def _parse_json_container(value: str) -> _JsonObject | list[Any] | None:
    if len(value) > _MAX_STRUCTURED_SOURCE_CHARS:
        return None
    candidate = value.lstrip()
    if not candidate or candidate[0] not in "{[":
        return None
    try:
        parsed = json.loads(
            value,
            object_pairs_hook=lambda pairs: _JsonObject(tuple(pairs)),
            parse_int=_JsonNumber,
            parse_float=_JsonNumber,
            parse_constant=_reject_json_constant,
        )
    except (RecursionError, TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, (_JsonObject, list)) else None


def _parse_arrow_json_container(scalar: Any) -> _JsonObject | list[Any] | None:
    source_text, copied, total = _arrow_string_source_prefix(
        scalar.value,
        _MAX_STRUCTURED_SOURCE_CHARS * 4,
    )
    if (
        copied != total
        or len(source_text) > _MAX_STRUCTURED_SOURCE_CHARS
        or _SURROGATE_CODE_POINTS.search(source_text) is not None
    ):
        return None
    return _parse_json_container(_display_arrow_source_text(source_text))


def _resolve_arrow_node(value: Any) -> Any:
    if not isinstance(value, _ArrowCell):
        return value
    import pyarrow as pa

    scalar = value.scalar
    while scalar.is_valid:
        if pa.types.is_dictionary(scalar.type) or _arrow_type_matches(pa, scalar.type, "is_union"):
            scalar = scalar.value
            continue
        if _is_arrow_json(scalar.type):
            parsed = _parse_arrow_json_container(scalar)
            if parsed is not None:
                return parsed
        storage = _deferred_arrow_extension_storage_cell(scalar)
        if storage is None:
            break
        scalar = storage.scalar
    return _ArrowCell(scalar)


def _is_numpy_array(value: Any) -> bool:
    numpy = sys.modules.get("numpy")
    return numpy is not None and isinstance(value, numpy.ndarray)


def _resolve_structured_node(value: Any) -> Any:
    value = _resolve_arrow_node(value)
    numpy = sys.modules.get("numpy")
    if numpy is None:
        return value
    if isinstance(value, numpy.ndarray) and value.ndim == 0:
        return value.item()
    if isinstance(value, numpy.generic):
        return value.item()
    return value


def _structured_kind(value: Any) -> _StructuredKind | None:
    if isinstance(value, (_JsonObject, Mapping)):
        return "object"
    if isinstance(value, (list, tuple)) or (_is_numpy_array(value) and value.ndim > 0):
        return "array"
    if not isinstance(value, _ArrowCell) or not value.scalar.is_valid:
        return None
    import pyarrow as pa

    data_type = value.scalar.type
    return _arrow_structured_kind(pa, data_type)


def _arrow_structured_kind(pa: Any, data_type: Any) -> _StructuredKind | None:
    if pa.types.is_struct(data_type) or pa.types.is_map(data_type):
        return "object"
    if _arrow_type_matches(
        pa,
        data_type,
        "is_list",
        "is_large_list",
        "is_fixed_size_list",
        "is_list_view",
        "is_large_list_view",
    ):
        return "array"
    return None


def _structured_object_items(value: Any) -> tuple[int, Iterator[tuple[Any, Any]]]:
    if isinstance(value, _JsonObject):
        return len(value.entries), iter(value.entries)
    if isinstance(value, Mapping):
        return len(value), iter(value.items())
    if not isinstance(value, _ArrowCell):
        raise TypeError("structured object expected")
    import pyarrow as pa

    scalar = value.scalar
    if pa.types.is_struct(scalar.type):
        field_count = len(scalar.type)

        def struct_items() -> Iterator[tuple[Any, Any]]:
            for index in range(field_count):
                yield scalar.type[index].name, _ArrowCell(scalar[index])

        return field_count, struct_items()
    if pa.types.is_map(scalar.type):
        item_count = len(scalar)

        def map_items() -> Iterator[tuple[Any, Any]]:
            for index in range(item_count):
                key, item_value = scalar[index]
                yield _ArrowCell(key), _ArrowCell(item_value)

        return item_count, map_items()
    raise TypeError("structured Arrow object expected")


def _structured_array_items(value: Any) -> tuple[int, Iterator[Any]]:
    if isinstance(value, list):
        item_count = list.__len__(value)
        return item_count, (list.__getitem__(value, index) for index in range(item_count))
    if isinstance(value, tuple):
        item_count = tuple.__len__(value)
        return item_count, (tuple.__getitem__(value, index) for index in range(item_count))
    if _is_numpy_array(value) and value.ndim > 0:
        item_count = int(value.shape[0])
        return item_count, (value[index] for index in range(item_count))
    if not isinstance(value, _ArrowCell):
        raise TypeError("structured array expected")
    values = value.scalar.values
    item_count = len(values)
    return item_count, (_ArrowCell(values[index]) for index in range(item_count))


def _quote_structured_text(
    value: str,
    budget: int,
    state: _StructuredFormatState,
    *,
    character_limit: int = _MAX_SCALAR_CHARS,
) -> str:
    if budget < 3:
        state.limit("characters")
        return '""'
    limited = value[:character_limit]
    truncated = len(limited) < len(value)
    candidate = json.dumps(f"{limited}{'…' if truncated else ''}", ensure_ascii=False)
    if len(candidate) <= budget:
        if truncated:
            state.limit("scalar")
        return candidate

    if truncated:
        state.limit("scalar")
    state.limit("characters")
    low = 0
    high = len(limited)
    while low < high:
        midpoint = (low + high + 1) // 2
        rendered = json.dumps(f"{limited[:midpoint]}…", ensure_ascii=False)
        if len(rendered) <= budget:
            low = midpoint
        else:
            high = midpoint - 1
    return json.dumps(f"{limited[:low]}…", ensure_ascii=False)


def _arrow_string_preview(scalar: Any) -> tuple[str, bool]:
    source_text, _copied, total = _arrow_string_source_prefix(scalar, _MAX_SCALAR_CHARS * 4)
    visible_source = source_text[:_MAX_SCALAR_CHARS]
    consumed = visible_source.encode("utf-8", errors="surrogateescape")
    return consumed.decode("utf-8", errors="replace"), len(consumed) < total


def _arrow_scalar_text(scalar: Any) -> str:
    import pyarrow as pa

    if not scalar.is_valid:
        return "null"
    data_type = scalar.type
    if _arrow_type_matches(pa, data_type, "is_string", "is_large_string", "is_string_view"):
        value, truncated = _arrow_string_preview(scalar)
        return f"{value}{'…' if truncated else ''}"
    if _is_arrow_json(data_type):
        value, truncated = _arrow_string_preview(scalar.value)
        return f"{value}{'…' if truncated else ''}"
    if _arrow_type_matches(
        pa, data_type, "is_binary", "is_large_binary", "is_binary_view", "is_fixed_size_binary"
    ):
        buffer = scalar.as_buffer()
        preview = buffer.slice(0, min(buffer.size, _BINARY_PREVIEW_BYTES)).to_pybytes().hex()
        suffix = "…" if buffer.size > _BINARY_PREVIEW_BYTES else ""
        return f"<binary {buffer.size:,} bytes: {preview}{suffix}>"
    if pa.types.is_timestamp(data_type):
        return _format_arrow_timestamp(int(scalar.value), data_type.unit, data_type.tz)
    if pa.types.is_duration(data_type):
        return f"{int(scalar.value)} {data_type.unit}"
    if _arrow_type_matches(pa, data_type, "is_time32", "is_time64"):
        return _format_arrow_time(int(scalar.value), data_type.unit)
    try:
        return _safe_repr(scalar.as_py())
    except Exception:  # Backend-defined conversion failures stay cell-local.
        storage = _arrow_extension_storage_cell(scalar)
        if storage is not None:
            return _arrow_scalar_text(storage.scalar)
        return _safe_repr(scalar)


def _format_python_structured_scalar(
    value: Any,
    budget: int,
    state: _StructuredFormatState,
) -> str:
    if isinstance(value, _JsonNumber):
        rendered = str(value)
    elif value is None:
        rendered = "null"
    elif isinstance(value, bool):
        rendered = "true" if value else "false"
    elif isinstance(value, int):
        try:
            rendered = str(value)
        except ValueError:
            return _quote_structured_text(_safe_repr(value), budget, state)
    elif isinstance(value, float) and math.isfinite(value):
        rendered = json.dumps(value, allow_nan=False)
    elif isinstance(value, str):
        return _quote_structured_text(value, budget, state)
    else:
        return _quote_structured_text(_safe_repr(value), budget, state)
    if len(rendered) <= min(budget, _MAX_SCALAR_CHARS):
        return rendered
    return _quote_structured_text(rendered, budget, state)


def _format_arrow_structured_scalar(
    scalar: Any,
    budget: int,
    state: _StructuredFormatState,
) -> str:
    import pyarrow as pa

    if not scalar.is_valid:
        return "null"
    data_type = scalar.type
    if _arrow_type_matches(pa, data_type, "is_string", "is_large_string", "is_string_view"):
        value, truncated = _arrow_string_preview(scalar)
        if truncated:
            state.limit("scalar")
            value += "…"
        return _quote_structured_text(value, budget, state)
    if _is_arrow_json(data_type):
        value, truncated = _arrow_string_preview(scalar.value)
        if truncated:
            state.limit("scalar")
            value += "…"
        return _quote_structured_text(value, budget, state)
    if (
        _arrow_type_matches(
            pa, data_type, "is_binary", "is_large_binary", "is_binary_view", "is_fixed_size_binary"
        )
        or pa.types.is_timestamp(data_type)
        or pa.types.is_duration(data_type)
        or _arrow_type_matches(pa, data_type, "is_time32", "is_time64")
    ):
        return _quote_structured_text(_arrow_scalar_text(scalar), budget, state)
    try:
        converted = scalar.as_py()
    except Exception:  # Backend-defined conversion failures stay cell-local.
        storage = _arrow_extension_storage_cell(scalar)
        if storage is not None:
            return _format_arrow_structured_scalar(storage.scalar, budget, state)
        return _quote_structured_text(_arrow_scalar_text(scalar), budget, state)
    return _format_python_structured_scalar(converted, budget, state)


def _format_structured_scalar(
    value: Any,
    budget: int,
    state: _StructuredFormatState,
) -> str:
    if isinstance(value, _ArrowCell):
        return _format_arrow_structured_scalar(value.scalar, budget, state)
    return _format_python_structured_scalar(value, budget, state)


def _structured_key_text(value: Any, budget: int, state: _StructuredFormatState) -> str:
    value = _resolve_structured_node(value)
    if isinstance(value, _ArrowCell):
        key = _arrow_scalar_text(value.scalar)
    elif isinstance(value, str):
        key = value
    else:
        key = _safe_repr(value)
    return _quote_structured_text(
        key,
        budget,
        state,
        character_limit=_MAX_STRUCTURED_KEY_CHARS,
    )


def _structured_container_length(
    item_count: int,
    content_length: int,
    depth: int,
    *,
    omitted: bool,
) -> int:
    line_count = item_count + int(omitted)
    if line_count == 0:
        return 2
    indentation_length = _STRUCTURED_INDENT * depth
    child_indentation_length = indentation_length + _STRUCTURED_INDENT
    line_content_length = content_length + child_indentation_length * item_count
    if omitted:
        line_content_length += child_indentation_length + 1
    return 2 + line_content_length + 2 * (line_count - 1) + 1 + indentation_length + 1


def _single_line_fragment(text: str) -> _StructuredFragment:
    return _StructuredFragment((text,), len(text))


def _structured_fragment(lines: list[str]) -> _StructuredFragment:
    length = sum(map(len, lines)) + max(0, len(lines) - 1)
    return _StructuredFragment(tuple(lines), length)


def _compose_structured_object(
    entries: list[tuple[str, _StructuredFragment]],
    depth: int,
    *,
    omitted: bool,
) -> _StructuredFragment:
    if not entries and not omitted:
        return _single_line_fragment("{}")
    indentation = " " * (_STRUCTURED_INDENT * depth)
    child_indentation = " " * (_STRUCTURED_INDENT * (depth + 1))
    lines = ["{"]
    for index, (key, value) in enumerate(entries):
        prefix = f"{child_indentation}{key}: "
        value_lines = value.lines
        entry_lines = [f"{prefix}{value_lines[0]}", *value_lines[1:]]
        if index + 1 < len(entries) or omitted:
            entry_lines[-1] += ","
        lines.extend(entry_lines)
    if omitted:
        lines.append(f"{child_indentation}…")
    lines.append(f"{indentation}}}")
    return _structured_fragment(lines)


def _compose_structured_array(
    items: list[_StructuredFragment],
    depth: int,
    *,
    omitted: bool,
) -> _StructuredFragment:
    if not items and not omitted:
        return _single_line_fragment("[]")
    indentation = " " * (_STRUCTURED_INDENT * depth)
    child_indentation = " " * (_STRUCTURED_INDENT * (depth + 1))
    lines = ["["]
    for index, item in enumerate(items):
        first_line = item.lines[0]
        item_lines = [f"{child_indentation}{first_line}", *item.lines[1:]]
        if index + 1 < len(items) or omitted:
            item_lines[-1] += ","
        lines.extend(item_lines)
    if omitted:
        lines.append(f"{child_indentation}…")
    lines.append(f"{indentation}]")
    return _structured_fragment(lines)


def _format_structured_object(
    value: Any,
    depth: int,
    budget: int,
    state: _StructuredFormatState,
) -> _StructuredFragment:
    total, iterator = _structured_object_items(value)
    if total == 0:
        return _single_line_fragment("{}")
    entries: list[tuple[str, _StructuredFragment]] = []
    content_length = 0
    for index in range(total):
        if state.remaining_nodes <= 0:
            state.limit("nodes")
            break
        key, item_value = next(iterator)
        key_text = _structured_key_text(key, budget, state)
        has_more = index + 1 < total
        entry_prefix_length = len(key_text) + 2
        reserved_length = _structured_container_length(
            len(entries) + 1,
            content_length + entry_prefix_length,
            depth,
            omitted=has_more,
        )
        child_budget = budget - reserved_length
        if child_budget < 3:
            state.limit("characters")
            break
        state.remaining_nodes -= 1
        child = _format_structured_node(item_value, depth + 1, child_budget, state)
        entries.append((key_text, child))
        content_length += entry_prefix_length + child.length

    omitted = len(entries) < total
    rendered = _compose_structured_object(entries, depth, omitted=omitted)
    if rendered.length > budget:
        state.limit("characters")
        return _single_line_fragment(_quote_structured_text("…", budget, state))
    return rendered


def _format_inline_structured_array(
    value: Any,
    budget: int,
    state: _StructuredFormatState,
) -> str | None:
    total, iterator = _structured_array_items(value)
    if total > min(_MAX_INLINE_SEQUENCE_ITEMS, state.remaining_nodes):
        return None
    values: list[Any] = []
    for _index in range(total):
        resolved = _resolve_structured_node(next(iterator))
        if _structured_kind(resolved) is not None:
            return None
        values.append(resolved)
    candidate_state = _StructuredFormatState(state.remaining_nodes)
    items: list[str] = []
    for item in values:
        candidate_state.remaining_nodes -= 1
        items.append(
            _format_structured_scalar(
                item,
                _MAX_INLINE_SEQUENCE_CHARS,
                candidate_state,
            )
        )
    rendered = f"[{', '.join(items)}]"
    if candidate_state.limits or len(rendered) > min(budget, _MAX_INLINE_SEQUENCE_CHARS):
        return None
    state.remaining_nodes = candidate_state.remaining_nodes
    return rendered


def _format_structured_array(
    value: Any,
    depth: int,
    budget: int,
    state: _StructuredFormatState,
) -> _StructuredFragment:
    total, iterator = _structured_array_items(value)
    if total == 0:
        return _single_line_fragment("[]")
    inline = _format_inline_structured_array(value, budget, state)
    if inline is not None:
        return _single_line_fragment(inline)

    items: list[_StructuredFragment] = []
    content_length = 0
    for index in range(total):
        if state.remaining_nodes <= 0:
            state.limit("nodes")
            break
        item = next(iterator)
        has_more = index + 1 < total
        reserved_length = _structured_container_length(
            len(items) + 1,
            content_length,
            depth,
            omitted=has_more,
        )
        child_budget = budget - reserved_length
        if child_budget < 3:
            state.limit("characters")
            break
        state.remaining_nodes -= 1
        child = _format_structured_node(item, depth + 1, child_budget, state)
        items.append(child)
        content_length += child.length

    omitted = len(items) < total
    rendered = _compose_structured_array(items, depth, omitted=omitted)
    if rendered.length > budget:
        state.limit("characters")
        return _single_line_fragment(_quote_structured_text("…", budget, state))
    return rendered


def _format_structured_node(
    value: Any,
    depth: int,
    budget: int,
    state: _StructuredFormatState,
) -> _StructuredFragment:
    value = _resolve_structured_node(value)
    kind = _structured_kind(value)
    if kind is not None and depth >= _MAX_STRUCTURED_DEPTH:
        state.limit("depth")
        return _single_line_fragment(_quote_structured_text("…", budget, state))
    if kind == "object":
        return _format_structured_object(value, depth, budget, state)
    if kind == "array":
        return _format_structured_array(value, depth, budget, state)
    return _single_line_fragment(_format_structured_scalar(value, budget, state))


def _structured_preview(value: Any) -> _StructuredPreview | None:
    try:
        if isinstance(value, str):
            parsed = _parse_json_container(value)
            if parsed is None:
                return None
            value = parsed
        else:
            value = _resolve_structured_node(value)
        if _structured_kind(value) is None:
            return None
        state = _StructuredFormatState()
        rendered = _format_structured_node(value, 0, _MAX_STRUCTURED_CHARS, state)
        return _StructuredPreview(rendered.text, frozenset(state.limits))
    except Exception:  # A hostile container or malformed backend scalar stays cell-local.
        return None


def _structured_limit_message(limits: frozenset[_StructuredLimit]) -> str:
    messages: list[str] = []
    if "characters" in limits:
        messages.append(f"Preview limited to {_MAX_STRUCTURED_CHARS:,} rendered characters")
    if "nodes" in limits:
        messages.append(f"Preview limited after {_MAX_STRUCTURED_NODES:,} values")
    if "depth" in limits:
        messages.append(f"Preview limited at {_MAX_STRUCTURED_DEPTH} levels of nesting")
    if "scalar" in limits:
        messages.append("Long keys or values were shortened")
    return " · ".join(messages)


def _render_structured(value: Any) -> _RenderedCell | None:
    preview = _structured_preview(value)
    if preview is None:
        return None
    content = f'<div class="chowder-structured">{_escape_html(preview.text)}</div>'
    if preview.truncated:
        message = _structured_limit_message(preview.limits)
        content += f'<div class="chowder-truncated">{_escape_html(message)}</div>'
    return _RenderedCell("chowder-cell-structured", content, "rich")
