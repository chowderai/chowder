"""Scoped static HTML and table assembly for Chowder displays."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from functools import partial
from typing import Any

from chowder._display._cells import _render_cell, _render_header
from chowder._display._core import (
    _MAX_TOTAL_CELL_CONTENT_BYTES,
    _ColumnLayout,
    _RenderContext,
    _RenderedCell,
    _TableData,
)
from chowder._display._documents import _document_page_columns, _DocumentPreviewRenderer

_SCOPED_CSS_TEMPLATE = """<style>
.chowder-display {
  color: inherit;
  background: transparent;
  font-family: var(--jp-ui-font-family, var(--vscode-font-family, system-ui, sans-serif));
  font-size: 13px;
  line-height: 1.45;
  max-width: 100%;
}
.chowder-display .chowder-table-wrap {
  max-width: 100%;
  overflow-x: auto;
  overscroll-behavior-x: contain;
}
.chowder-display .chowder-table {
  border-collapse: collapse;
  border-spacing: 0;
  color: inherit;
  width: max-content;
  min-width: 100%;
}
.chowder-display .chowder-header,
.chowder-display .chowder-cell {
  border: 1px solid color-mix(in srgb, currentColor 20%, transparent);
  padding: 0.45rem 0.6rem;
  text-align: left;
  vertical-align: top;
}
.chowder-display .chowder-header {
  background: color-mix(in srgb, currentColor 7%, transparent);
  border-bottom-color: color-mix(in srgb, currentColor 32%, transparent);
  font-weight: 600;
  white-space: nowrap;
}
.chowder-display .chowder-header-name {
  display: block;
  font-size: 14px;
}
.chowder-display .chowder-header-type {
  display: block;
  font-family: var(--jp-code-font-family, var(--vscode-editor-font-family, monospace));
  font-size: 10px;
  font-weight: 400;
  letter-spacing: 0.01em;
  margin-top: 0.2rem;
  opacity: 0.75;
}
.chowder-display .chowder-column-compact {
  width: 1%;
}
.chowder-display .chowder-cell-scalar,
.chowder-display .chowder-cell-null { white-space: nowrap; }
/* A specified cell height lets percentage min-heights resolve against the final row.
   Table layout still grows the cell to fit its content and taller neighboring previews. */
.chowder-display .chowder-cell-text.chowder-column-rich,
.chowder-display .chowder-cell-structured {
  height: 1px;
}
.chowder-display .chowder-cell-text.chowder-column-rich > .chowder-text,
.chowder-display .chowder-cell-structured > .chowder-structured {
  min-height: 100%;
}
.chowder-display .chowder-text {
  box-sizing: border-box;
  contain: inline-size;
  font-family: var(--jp-code-font-family, var(--vscode-editor-font-family, monospace));
  font-size: 0.92em;
  max-height: 18rem;
  max-width: none;
  min-width: 12rem;
  overflow-x: hidden;
  overflow-y: auto;
  overflow-wrap: anywhere;
  tab-size: 4;
  white-space: pre-wrap;
  width: 100%;
}
.chowder-display .chowder-column-compact .chowder-text {
  contain: none;
  max-height: none;
  min-width: 0;
  overflow: visible;
  white-space: nowrap;
  width: auto;
}
.chowder-display .chowder-structured {
  box-sizing: border-box;
  contain: inline-size;
  font-family: var(--jp-code-font-family, var(--vscode-editor-font-family, monospace));
  font-size: 0.92em;
  max-height: 18rem;
  max-width: none;
  min-width: 12rem;
  overflow-x: hidden;
  overflow-y: auto;
  overflow-wrap: anywhere;
  tab-size: 4;
  white-space: pre-wrap;
  width: 100%;
}
.chowder-display .chowder-binary code {
  font-family: var(--jp-code-font-family, var(--vscode-editor-font-family, monospace));
  font-size: 0.92em;
}
.chowder-display .chowder-image {
  display: block;
  height: auto;
  object-fit: contain;
  width: auto;
}
.chowder-display .chowder-document-source {
  display: flex;
  flex-direction: column;
  gap: 0.45rem;
}
.chowder-display .chowder-cell-document-source .chowder-text {
  contain: none;
  max-height: none;
  min-width: 0;
  overflow: visible;
  overflow-wrap: anywhere;
  white-space: pre-wrap;
  width: auto;
}
.chowder-display .chowder-document-source-preview .chowder-image { margin-top: 0; }
.chowder-display .chowder-null,
.chowder-display .chowder-omitted,
.chowder-display .chowder-truncated,
.chowder-display .chowder-empty {
  font-style: italic;
  opacity: 0.68;
}
.chowder-display .chowder-binary { white-space: nowrap; }
.chowder-display .chowder-summary {
  font-size: 0.92em;
  margin-top: 0.4rem;
  opacity: 0.72;
}
</style>"""

_DISPLAY_STYLE_TOKEN = hashlib.sha256(_SCOPED_CSS_TEMPLATE.encode()).hexdigest()[:12]
_DISPLAY_SCOPE_SELECTOR = f'.chowder-display[data-chowder-display="{_DISPLAY_STYLE_TOKEN}"]'
_SCOPED_CSS = _SCOPED_CSS_TEMPLATE.replace(".chowder-display", _DISPLAY_SCOPE_SELECTOR)


def _display_budget_omission() -> _RenderedCell:
    return _RenderedCell(
        "chowder-cell-omitted",
        '<span class="chowder-omitted">Preview omitted · display output budget reached</span>',
    )


def _render_bounded_cell(
    value: Any,
    *,
    context: _RenderContext,
    renderer: Callable[[], _RenderedCell] | None = None,
) -> _RenderedCell:
    """Render one cell while bounding final escaped payload across the visible table."""
    if context.cell_content_bytes >= _MAX_TOTAL_CELL_CONTENT_BYTES:
        context.cell_content_omissions += 1
        return _display_budget_omission()

    rendered = _render_cell(value, context=context) if renderer is None else renderer()
    content_bytes = len(rendered.content.encode("utf-8"))
    if context.cell_content_bytes + content_bytes > _MAX_TOTAL_CELL_CONTENT_BYTES:
        context.cell_content_omissions += 1
        return _display_budget_omission()

    context.cell_content_bytes += content_bytes
    return rendered


def _column_layouts(
    rows: list[list[_RenderedCell]],
    column_count: int,
) -> tuple[_ColumnLayout, ...]:
    layouts: list[_ColumnLayout] = ["compact"] * column_count
    for row in rows:
        for index, cell in enumerate(row[:column_count]):
            if cell.column_layout == "rich":
                layouts[index] = "rich"
    return tuple(layouts)


def _render_table_data(
    table: _TableData,
    *,
    image_width: int,
    image_height: int,
    max_image_bytes: int,
) -> str:
    context = _RenderContext(image_width, image_height, max_image_bytes)
    rendered_rows: list[list[_RenderedCell]] = []
    document_columns = _document_page_columns(table)
    with _DocumentPreviewRenderer(context) as document_renderer:
        for row in table.rows:
            rendered_row: list[_RenderedCell] = []
            for index, value in enumerate(row):
                renderer: Callable[[], _RenderedCell] | None = None
                if document_columns is not None and index == document_columns.source:
                    renderer = partial(
                        document_renderer.render_source_cell,
                        row[document_columns.source],
                        row[document_columns.page_number],
                        row[document_columns.blocks],
                    )
                rendered_row.append(_render_bounded_cell(value, context=context, renderer=renderer))
            rendered_rows.append(rendered_row)

    column_layouts = _column_layouts(rendered_rows, len(table.headers))
    sql_types = table.types if table.types is not None else (None,) * len(table.headers)
    headers = "".join(
        f'<th class="chowder-header chowder-column-{layout}" scope="col">'
        f"{_render_header(header, sql_type)}</th>"
        for header, sql_type, layout in zip(table.headers, sql_types, column_layouts, strict=True)
    )
    body_rows = [
        '<tr class="chowder-row">'
        + "".join(
            f'<td class="chowder-cell {cell.css_class} chowder-column-{layout}">{cell.content}</td>'
            for cell, layout in zip(row, column_layouts, strict=True)
        )
        + "</tr>"
        for row in rendered_rows
    ]

    if not body_rows:
        colspan = max(1, len(table.headers))
        body_rows.append(
            '<tr class="chowder-row"><td class="chowder-cell chowder-empty" '
            f'colspan="{colspan}">No rows</td></tr>'
        )

    shown = len(table.rows)
    if shown < table.total_rows:
        summary = f"Showing {shown:,} of {table.total_rows:,} rows"
    else:
        summary = f"{table.total_rows:,} row{'s' if table.total_rows != 1 else ''}"
    if len(table.headers) < table.total_columns:
        summary += f" · Showing {len(table.headers):,} of {table.total_columns:,} columns"
    if context.cell_content_omissions:
        count = context.cell_content_omissions
        summary += (
            f" · {count:,} cell preview{'s' if count != 1 else ''} omitted by display output budget"
        )

    return (
        f"{_SCOPED_CSS}"
        f'<div class="chowder-display" data-chowder-display="{_DISPLAY_STYLE_TOKEN}">'
        '<div class="chowder-table-wrap">'
        '<table class="chowder-table">'
        f'<thead><tr class="chowder-row">{headers}</tr></thead>'
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
        "</div>"
        f'<div class="chowder-summary">{summary}</div>'
        "</div>"
    )
