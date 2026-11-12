"""Rendering and dispatch for individual table cells."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from chowder._display._core import (
    _MAX_COMPACT_TEXT_CHARS,
    _MAX_HEADER_CHARS,
    _MAX_INLINE_TYPE_CHARS,
    _MAX_TEXT_CHARS,
    _SURROGATE_CODE_POINTS,
    _ArrowCell,
    _ColumnLayout,
    _escape_html,
    _RenderContext,
    _RenderedCell,
    _safe_repr,
)
from chowder._display._images import (
    _IMAGE_SIGNATURE_BYTES,
    _image_omitted,
    _prepare_raster_image,
    _render_binary_preview,
    _render_binary_value,
    _render_image,
    _sniff_raster_image,
    _source_payload_limit,
)
from chowder._display._schema import _high_level_sql_type
from chowder._display._structured import (
    _arrow_extension_storage_cell,
    _arrow_scalar_text,
    _arrow_string_source_prefix,
    _arrow_structured_kind,
    _arrow_type_matches,
    _display_arrow_source_text,
    _format_arrow_time,
    _format_arrow_timestamp,
    _is_numpy_array,
    _JsonObject,
    _render_structured,
    _resolve_arrow_node,
    _resolve_structured_node,
)


def _plain_text_layout(
    value: str,
    *,
    characters_omitted: int,
    source_bytes_omitted: int,
) -> _ColumnLayout:
    if characters_omitted or source_bytes_omitted:
        return "rich"
    if len(value) > _MAX_COMPACT_TEXT_CHARS:
        return "rich"
    if value and not value.isprintable():
        return "rich"
    return "compact"


def _render_text(value: str, *, source_bytes_omitted: int = 0) -> _RenderedCell:
    omitted = max(0, len(value) - _MAX_TEXT_CHARS)
    visible = value[:_MAX_TEXT_CHARS]
    content = _escape_html(visible)
    if omitted:
        content += (
            '<div class="chowder-truncated">'
            f"{omitted:,} additional character{'s' if omitted != 1 else ''} omitted"
            "</div>"
        )
    if source_bytes_omitted:
        content += (
            '<div class="chowder-truncated">'
            f"{source_bytes_omitted:,} additional source bytes omitted"
            "</div>"
        )
    return _RenderedCell(
        "chowder-cell-text",
        f'<div class="chowder-text">{content}</div>',
        _plain_text_layout(
            value,
            characters_omitted=omitted,
            source_bytes_omitted=source_bytes_omitted,
        ),
    )


def _render_header(value: str, sql_type: str | None = None) -> str:
    visible = value[:_MAX_HEADER_CHARS]
    name = _escape_html(visible)
    omitted = len(value) - len(visible)
    if omitted:
        name += (
            '<span class="chowder-truncated">'
            f"… ({omitted:,} additional header character{'s' if omitted != 1 else ''} omitted)"
            "</span>"
        )
    content = f'<span class="chowder-header-name">{name}</span>'
    if sql_type is not None:
        content += _render_header_type(sql_type)
    return content


def _render_header_type(sql_type: str) -> str:
    """Label a header with the top-level canonical SQL type on one bounded line.

    Struct and union bodies collapse to their keyword: the header says what kind of value the
    column holds, and the field-level spelling stays with relation display and ``DESCRIBE``. The
    ceiling is a fail-safe for an unusually long spelling, never the normal presentation.
    """
    label = _high_level_sql_type(sql_type)
    if len(label) > _MAX_INLINE_TYPE_CHARS:
        label = label[: _MAX_INLINE_TYPE_CHARS - 1] + "…"
    return f'<span class="chowder-header-type">{_escape_html(label)}</span>'


def _render_arrow_string(scalar: Any) -> _RenderedCell:
    source_text, copied, total = _arrow_string_source_prefix(scalar, _MAX_TEXT_CHARS * 4)
    if copied == total:
        value = _display_arrow_source_text(source_text)
        # Lossy UTF-8 replacement must not accidentally promote invalid bytes to JSON.
        if _SURROGATE_CODE_POINTS.search(source_text) is None:
            structured = _render_structured(value)
            if structured is not None:
                return structured
        return _render_text(value)
    visible_source = source_text[:_MAX_TEXT_CHARS]
    consumed = visible_source.encode("utf-8", errors="surrogateescape")
    visible = consumed.decode("utf-8", errors="replace")
    return _render_text(visible, source_bytes_omitted=total - len(consumed))


def _render_arrow_binary(
    scalar: Any,
    *,
    context: _RenderContext,
) -> _RenderedCell:
    buffer = scalar.as_buffer()
    prefix_size = min(buffer.size, _IMAGE_SIGNATURE_BYTES)
    prefix = buffer.slice(0, prefix_size).to_pybytes()
    signature = _sniff_raster_image(prefix)
    if signature is None:
        return _render_binary_preview(buffer.size, prefix)
    _mime, label = signature
    payload_omission = _source_payload_limit(buffer.size, label, context)
    if payload_omission is not None:
        return payload_omission

    # Expose a seekable Arrow view without an eager full-buffer Python copy.
    prepared = _prepare_raster_image(buffer, signature, context=context)
    if prepared is None:
        return _image_omitted(label, "invalid or unsupported image data")
    return _render_image(prepared, context=context)


def _render_arrow_cell(
    cell: _ArrowCell,
    *,
    context: _RenderContext,
) -> _RenderedCell:
    import pyarrow as pa

    resolved = _resolve_arrow_node(cell)
    if not isinstance(resolved, _ArrowCell):
        return _render_cell(resolved, context=context)
    cell = resolved
    scalar = cell.scalar
    if not scalar.is_valid:
        return _RenderedCell("chowder-cell-null", '<span class="chowder-null">null</span>')
    data_type = scalar.type
    if _arrow_type_matches(pa, data_type, "is_string", "is_large_string", "is_string_view"):
        return _render_arrow_string(scalar)
    if _arrow_type_matches(
        pa, data_type, "is_binary", "is_large_binary", "is_binary_view", "is_fixed_size_binary"
    ):
        return _render_arrow_binary(
            scalar,
            context=context,
        )
    if _arrow_structured_kind(pa, data_type) is not None:
        structured = _render_structured(cell)
        if structured is not None:
            return structured
        return _RenderedCell(
            "chowder-cell-structured",
            '<div class="chowder-truncated">Structured preview unavailable</div>',
            "rich",
        )
    if pa.types.is_timestamp(data_type):
        rendered = _format_arrow_timestamp(int(scalar.value), data_type.unit, data_type.tz)
    elif pa.types.is_duration(data_type):
        rendered = f"{int(scalar.value)} {data_type.unit}"
    elif _arrow_type_matches(pa, data_type, "is_time32", "is_time64"):
        rendered = _format_arrow_time(int(scalar.value), data_type.unit)
    else:
        try:
            converted = scalar.as_py()
        except Exception:  # Backend-defined conversion failures stay cell-local.
            extension_storage = _arrow_extension_storage_cell(scalar)
            if extension_storage is not None:
                return _render_arrow_cell(extension_storage, context=context)
            rendered = _arrow_scalar_text(scalar)
        else:
            return _render_cell(converted, context=context)
    return _RenderedCell(
        "chowder-cell-scalar",
        f'<span class="chowder-scalar">{_escape_html(rendered)}</span>',
    )


def _render_cell(
    value: Any,
    *,
    context: _RenderContext,
) -> _RenderedCell:
    if isinstance(value, _ArrowCell):
        return _render_arrow_cell(
            value,
            context=context,
        )
    try:
        value = _resolve_structured_node(value)
    except Exception:  # A hostile NumPy scalar stays cell-local.
        return _RenderedCell(
            "chowder-cell-scalar",
            f'<span class="chowder-scalar">{_escape_html(_safe_repr(value))}</span>',
        )
    if value is None:
        return _RenderedCell("chowder-cell-null", '<span class="chowder-null">null</span>')
    if isinstance(value, str):
        structured = _render_structured(value)
        return structured if structured is not None else _render_text(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return _render_binary_value(
            value,
            context=context,
        )
    if isinstance(value, (_JsonObject, Mapping, list, tuple)) or _is_numpy_array(value):
        structured = _render_structured(value)
        if structured is not None:
            return structured

    return _RenderedCell(
        "chowder-cell-scalar",
        f'<span class="chowder-scalar">{_escape_html(_safe_repr(value))}</span>',
    )
