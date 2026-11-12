"""Public display API and notebook-environment integration."""

from __future__ import annotations

import importlib
from typing import Any

from chowder._display._adapters import _adapt_table
from chowder._display._core import (
    _DEFAULT_IMAGE_HEIGHT,
    _DEFAULT_IMAGE_WIDTH,
    _DEFAULT_MAX_COLUMNS,
    _DEFAULT_MAX_IMAGE_BYTES,
    _DEFAULT_MAX_ROWS,
    _MAX_VISIBLE_COLUMNS,
    _MAX_VISIBLE_ROWS,
    _integer_option,
)
from chowder._display._render import _render_table_data


def _render_table_html(
    obj: object,
    *,
    max_rows: int = _DEFAULT_MAX_ROWS,
    max_columns: int = _DEFAULT_MAX_COLUMNS,
    image_width: int = _DEFAULT_IMAGE_WIDTH,
    image_height: int = _DEFAULT_IMAGE_HEIGHT,
    max_image_bytes: int = _DEFAULT_MAX_IMAGE_BYTES,
) -> str:
    """Generate self-contained HTML without requiring IPython or a live notebook."""
    row_limit = _integer_option(
        max_rows,
        "max_rows",
        minimum=0,
        maximum=_MAX_VISIBLE_ROWS,
    )
    column_limit = _integer_option(
        max_columns,
        "max_columns",
        minimum=1,
        maximum=_MAX_VISIBLE_COLUMNS,
    )
    width = _integer_option(image_width, "image_width", minimum=1)
    height = _integer_option(image_height, "image_height", minimum=1)
    source_limit = _integer_option(max_image_bytes, "max_image_bytes", minimum=1)
    table = _adapt_table(obj, row_limit, column_limit)
    if table is None:
        raise TypeError(
            "chowder.display() supports polars.DataFrame, pandas.DataFrame, pyarrow.Table, "
            "and pyarrow.RecordBatch"
        )
    return _render_table_data(
        table,
        image_width=width,
        image_height=height,
        max_image_bytes=source_limit,
    )


def _ipython_display_module() -> Any | None:
    try:
        return importlib.import_module("IPython.display")
    except ModuleNotFoundError as error:  # pragma: no cover - notebooks provide IPython
        if error.name not in {"IPython", "IPython.display"}:
            raise
        return None


def _display_html(rendered_html: str, fallback: object) -> None:
    ipython = _ipython_display_module()
    if ipython is None:  # pragma: no cover - notebooks provide IPython
        print(fallback)
        return
    ipython.display(ipython.HTML(rendered_html))


def _display_normally(obj: object) -> None:
    ipython = _ipython_display_module()
    if ipython is None:  # pragma: no cover - notebooks provide IPython
        print(obj)
        return
    ipython.display(obj)


def display(
    obj: object,
    *,
    max_rows: int = _DEFAULT_MAX_ROWS,
    max_columns: int = _DEFAULT_MAX_COLUMNS,
    image_width: int = _DEFAULT_IMAGE_WIDTH,
    image_height: int = _DEFAULT_IMAGE_HEIGHT,
    max_image_bytes: int = _DEFAULT_MAX_IMAGE_BYTES,
) -> None:
    """Display a materialized multimodal table through the standard IPython rich-display path.

    Supported inputs are ``polars.DataFrame``, ``pandas.DataFrame``, ``pyarrow.Table``, and
    ``pyarrow.RecordBatch``. Other objects delegate to normal IPython display behavior. Chowder
    relations remain lazy and must be materialized explicitly before calling this function.
    Visible document pages may fetch their source PDF using existing credentials. Remote PDFs
    have independent 32 MiB per-source and 128 MiB per-display acquisition limits (a lower
    ``CHOWDER_MAX_FILE_MB`` also applies), and reflect source contents at display time.

    Callers must ensure ``source``, ``page_number``, and the bounding boxes in ``blocks`` describe
    the same document version. Display renders the current local or remote file with the supplied
    boxes; it does not verify that the file is unchanged since parsing. Use unchanged or immutable
    sources when displaying previously materialized results.

    All options are keyword-only. ``max_rows`` accepts values from 0 through 256, while
    ``max_columns`` accepts values from 1 through 256. Both slice the materialized input before cell
    conversion. ``image_width`` and ``image_height`` are positive display-pixel bounds that
    preserve image aspect ratio; annotated PDF page previews use twice those bounds.
    ``max_image_bytes`` is a positive per-source encoded-raster admission threshold, not a
    PDF limit, thumbnail-size limit, or total-memory limit. Independent decoder,
    generated-preview, and cumulative HTML resource budgets remain fixed internal policy.
    """
    row_limit = _integer_option(
        max_rows,
        "max_rows",
        minimum=0,
        maximum=_MAX_VISIBLE_ROWS,
    )
    column_limit = _integer_option(
        max_columns,
        "max_columns",
        minimum=1,
        maximum=_MAX_VISIBLE_COLUMNS,
    )
    width = _integer_option(image_width, "image_width", minimum=1)
    height = _integer_option(image_height, "image_height", minimum=1)
    source_limit = _integer_option(max_image_bytes, "max_image_bytes", minimum=1)
    table = _adapt_table(obj, row_limit, column_limit)
    if table is None:
        _display_normally(obj)
        return
    rendered = _render_table_data(
        table,
        image_width=width,
        image_height=height,
        max_image_bytes=source_limit,
    )
    _display_html(rendered, obj)


__all__ = ["display"]
