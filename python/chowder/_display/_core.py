"""Shared limits, models, and defensive helpers for Chowder display rendering."""

from __future__ import annotations

import html
import operator
import re
import reprlib
from dataclasses import dataclass
from typing import Any, Literal

_DEFAULT_MAX_ROWS = 20
_DEFAULT_MAX_COLUMNS = 20
_DEFAULT_IMAGE_WIDTH = 256
_DEFAULT_IMAGE_HEIGHT = 192
_DEFAULT_MAX_IMAGE_BYTES = 32 * 1024 * 1024
_MAX_VISIBLE_ROWS = 256
_MAX_VISIBLE_COLUMNS = 256

# Longer values use rich-cell layout rather than dominating table width.
_MAX_COMPACT_TEXT_CHARS = 32

# Bound generated HTML independently of row and column limits.
_MAX_TEXT_CHARS = 20_000
_MAX_SCALAR_CHARS = 2_000
_MAX_HEADER_CHARS = 256
# Bound unusually long type labels, such as nested ARRAYs or time-zone names.
_MAX_INLINE_TYPE_CHARS = 48
_MAX_TOTAL_CELL_CONTENT_BYTES = 4 * 1024 * 1024
_BINARY_PREVIEW_BYTES = 16
_MAX_REPR_ITEMS = 20
_MAX_REPR_DEPTH = 4
_SURROGATE_CODE_POINTS = re.compile(r"[\ud800-\udfff]")

_ColumnLayout = Literal["compact", "rich"]


@dataclass(frozen=True, slots=True)
class _TableData:
    headers: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    total_rows: int
    total_columns: int
    # `None` means the schema alone cannot determine a canonical SQL type.
    types: tuple[str | None, ...] | None = None


@dataclass(frozen=True, slots=True)
class _RenderedCell:
    css_class: str
    content: str
    column_layout: _ColumnLayout = "compact"


@dataclass(slots=True)
class _RenderContext:
    image_width: int
    image_height: int
    max_image_bytes: int = _DEFAULT_MAX_IMAGE_BYTES
    image_bytes: int = 0
    decoded_image_pixels: int = 0
    decoded_image_bytes: int = 0
    pdf_preview_pixels: int = 0
    cell_content_bytes: int = 0
    cell_content_omissions: int = 0


@dataclass(frozen=True, slots=True)
class _ArrowCell:
    """An Arrow scalar kept deferred so rendering limits run before Python conversion."""

    scalar: Any


def _integer_option(
    value: int,
    name: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        normalized = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an integer") from error
    if normalized < minimum:
        comparison = "greater than zero" if minimum == 1 else f"at least {minimum}"
        raise ValueError(f"{name} must be {comparison}")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return normalized


def _escape_html(value: str) -> str:
    valid_unicode = _SURROGATE_CODE_POINTS.sub("\N{REPLACEMENT CHARACTER}", value)
    return html.escape(valid_unicode, quote=True)


_BOUNDED_REPR = reprlib.Repr()
_BOUNDED_REPR.maxlevel = _MAX_REPR_DEPTH
_BOUNDED_REPR.maxtuple = _MAX_REPR_ITEMS
_BOUNDED_REPR.maxlist = _MAX_REPR_ITEMS
_BOUNDED_REPR.maxarray = _MAX_REPR_ITEMS
_BOUNDED_REPR.maxdict = _MAX_REPR_ITEMS
_BOUNDED_REPR.maxset = _MAX_REPR_ITEMS
_BOUNDED_REPR.maxfrozenset = _MAX_REPR_ITEMS
_BOUNDED_REPR.maxdeque = _MAX_REPR_ITEMS
_BOUNDED_REPR.maxstring = _MAX_SCALAR_CHARS
_BOUNDED_REPR.maxother = _MAX_SCALAR_CHARS


def _safe_repr(value: Any) -> str:
    try:
        rendered = _BOUNDED_REPR.repr(value)
    except Exception as error:  # A hostile object repr must stay cell-local.
        rendered = f"<unrenderable {type(value).__name__}: {type(error).__name__}>"
    if len(rendered) > _MAX_SCALAR_CHARS:
        omitted = len(rendered) - _MAX_SCALAR_CHARS
        rendered = f"{rendered[:_MAX_SCALAR_CHARS]}… ({omitted:,} characters omitted)"
    return rendered
