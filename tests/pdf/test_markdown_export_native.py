r"""The markdown renderer is Rust; these pin its behavior against a frozen reference.

``chowder.pdf.markdown_export`` is interface code and ``src/pdf/layout/markdown_export.rs`` is the
implementation.
``goldens/markdown_export.json`` holds the expected output for every case below.

The cases are deliberately adversarial about the places Python's string semantics differ from
Rust's obvious equivalent, since those are what a port gets wrong:

- ``\s`` / ``.strip()`` — Python's ``str`` regexes and ``str.strip()`` accept the C0 separators
  ``\x1c``-``\x1f`` on top of Unicode ``White_Space``; Rust's ``regex`` ``\s`` and
  ``char::is_whitespace`` do not.
- ``str.isalpha()`` — Unicode general category ``L*``, not Rust's broader ``char::is_alphabetic``
  (the cell soft-wrap heuristic branches on it).
- ``len()`` / ``ljust()`` — code points, not bytes (the pipe-table column widths).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chowder.pdf.markdown_export import TableFormat, render_page_blocks
from chowder.pdf.types import (
    BBoxPt,
    BBoxPx,
    ContentBlock,
    PageResult,
    TableCell,
    TableContent,
    TableGrid,
)

_PX = BBoxPx((0.0, 0.0, 10.0, 10.0))
_PT = BBoxPt((0.0, 10.0, 10.0, 0.0))


def _block(kind: str, text: str = "", table: TableContent | None = None) -> ContentBlock:
    return ContentBlock(kind=kind, text=text, bbox=_PT, bbox_px=_PX, table=table)


def _grid(n_rows: int, n_cols: int, cells: tuple[TableCell, ...]) -> TableGrid:
    return TableGrid(
        n_rows=n_rows,
        n_cols=n_cols,
        row_separators=tuple(float(i) for i in range(n_rows + 1)),
        col_separators=tuple(float(j) for j in range(n_cols + 1)),
        cells=cells,
        table_bbox=_PX,
        image_width=100,
        image_height=100,
    )


def _base_cells(n_rows: int, n_cols: int, header_row: int | None = 0) -> tuple[TableCell, ...]:
    return tuple(
        TableCell(i, i + 1, j, j + 1, _PX, is_column_header=(i == header_row))
        for i in range(n_rows)
        for j in range(n_cols)
    )


def _table(
    n_rows: int, n_cols: int, cell_text: dict[tuple[int, int], str], **kw: object
) -> TableContent:
    cells = kw.pop("cells", None) or _base_cells(n_rows, n_cols)
    return TableContent(
        grid=_grid(n_rows, n_cols, cells),  # type: ignore[arg-type]
        cell_text=cell_text,
        n_chars_in_cells=sum(len(v) for v in cell_text.values()),
        n_chars_unassigned=0,
    )


_SPAN_CELLS = (
    TableCell(0, 1, 0, 2, _PX, is_column_header=True, is_spanning=True),
    TableCell(0, 1, 2, 3, _PX, is_column_header=True),
    TableCell(1, 3, 0, 1, _PX, is_spanning=True),
    TableCell(1, 2, 1, 2, _PX),
    TableCell(1, 2, 2, 3, _PX),
    TableCell(2, 3, 1, 2, _PX),
    TableCell(2, 3, 2, 3, _PX),
)

PAGES: dict[str, list[ContentBlock]] = {
    "empty_page": [],
    "kinds": [
        _block("title", "◆ The Title"),
        _block("section_header", "■ Operational Risk"),
        _block("text", "A plain paragraph."),
        _block("list_item", "• Mobility provides..."),
        _block("list_item", "5. Already numbered"),
        _block("list_item", "(12) Parenthesized"),
        _block("list_item", "iv. Roman numeral"),
        _block("list_item", "a) Lettered"),
        _block("formula", "E = mc^2"),
        _block("caption", "Figure 1: a caption"),
        _block("footnote", "1 A footnote."),
        _block("page_header", "Running header"),
        _block("page_footer", "Page 1 of 9"),
        _block("checkbox_selected", "☒ Yes"),
        _block("checkbox_unselected", "☐ No"),
        _block("code", "def f():\n    return 1"),
        _block("unknown_kind", "Something else"),
    ],
    "ambiguous_markers": [
        # A dash is a marker only with trailing whitespace — `-5 °C` must keep its minus.
        _block("list_item", "-5 °C at the pole"),
        _block("list_item", "- a real dash marker"),
        _block("list_item", "*x means product"),
        _block("list_item", "* a real asterisk marker"),
        _block("title", "—Em dash hugging"),
        _block("section_header", "–  en dash with spaces"),
        _block("list_item", "•hugging bullet"),
        # Marker-only text renders to nothing.
        _block("list_item", "•"),
        _block("title", "- "),
    ],
    "soft_breaks_and_punct": [
        _block("text", "A heading\r\nwrapped across lines"),
        _block("section_header", "Heading\nSecond line"),
        _block("text", "“Smart quotes” and ‘singles’ and… ellipsis"),
        _block("text", "non breaking space"),
        _block("text", "prime ′ and double ″"),
        # C0 separators: Python's \s and .strip() accept these, Rust's do not.
        _block("text", "\x1cleading separator\x1f"),
        _block("text", "a\x1e\nb"),
        _block("code", "keep\r\nthe\r\nlines"),
        _block("text", "   "),
        _block("text", ""),
    ],
    "pictures": [
        _block("picture", "chart label"),
        _block("picture", ""),
        _block("picture", ""),  # consecutive bare images collapse in the PAGE string only
        _block("text", "between"),
        _block("picture", ""),
    ],
    "code_fences": [
        _block("code", "no backticks"),
        _block("code", "embedded ``` fence"),
        _block("code", "````` five `````"),
    ],
    "table_basic": [
        _block(
            "table",
            "",
            _table(2, 2, {(0, 0): "H1", (0, 1): "H2", (1, 0): "a", (1, 1): "b"}),
        )
    ],
    "table_wide_unicode": [
        # Column widths are CODE POINTS: a CJK/emoji cell must pad like Python's ljust.
        _block(
            "table",
            "",
            _table(
                2,
                2,
                {(0, 0): "名前", (0, 1): "Value", (1, 0): "🙂🙂", (1, 1): "x"},
            ),
        )
    ],
    "table_soft_wrapped_cells": [
        # The alpha-vs-non-alpha wrap heuristic: numbers must join, words must space.
        _block(
            "table",
            "",
            _table(
                2,
                2,
                {
                    (0, 0): "Amount",
                    (0, 1): "Note",
                    (1, 0): "28,663\r\n,827",
                    (1, 1): "wrapped\r\nword",
                },
            ),
        )
    ],
    "table_pipes_and_backslashes": [
        _block("table", "", _table(2, 1, {(0, 0): "a|b", (1, 0): "c\\d"}))
    ],
    "table_spanning": [
        _block(
            "table",
            "",
            _table(
                3,
                3,
                {(0, 0): "Percent Change", (0, 2): "Total", (1, 0): "Region", (1, 1): "x"},
                cells=_SPAN_CELLS,
            ),
        )
    ],
    "table_empty_rows": [
        _block("table", "", _table(3, 2, {(0, 0): "H", (2, 1): "only"})),
    ],
    "table_degenerate_single_row": [
        _block("table", "", _table(1, 2, {(0, 0): "GAO", (0, 1): "Report"})),
        _block("table", "", _table(1, 2, {})),
    ],
    "table_zero_dims": [
        _block("table", "", _table(0, 0, {})),
        _block("document_index", "", _table(2, 1, {(0, 0): "TOC", (1, 0): "1. Intro"})),
        _block("table", "", None),
    ],
}

_IDS = list(PAGES)
_CASES = [(name, fmt) for name in _IDS for fmt in ("markdown", "html")]
_CASE_IDS = [f"{name}-{fmt}" for name, fmt in _CASES]


_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "markdown_export.json").read_text())


@pytest.mark.parametrize(("name", "table_format"), _CASES, ids=_CASE_IDS)
def test_matches_the_frozen_reference(name: str, table_format: TableFormat) -> None:
    want_fragments, want_markdown = _GOLDENS[name][table_format]
    got_fragments, got_markdown = render_page_blocks(
        PageResult(content=PAGES[name]), table_format=table_format
    )
    assert got_fragments == want_fragments
    assert got_markdown == want_markdown


def test_every_case_is_covered_by_a_golden() -> None:
    """A case added here without regenerating the fixture would silently not be checked."""
    assert set(_GOLDENS) == set(PAGES)
    for name in PAGES:
        assert set(_GOLDENS[name]) == {"markdown", "html"}


def test_there_is_only_the_native_implementation() -> None:
    """There is no environment switch or Python fallback."""
    import chowder.pdf.markdown_export as me

    assert not hasattr(me, "_render_pipe_table"), "the Python renderer must be gone, not gated"
    assert not hasattr(me, "_LIST_MARKER_RE")
    src = Path(me.__file__).read_text()
    assert "native_enabled" not in src, "no A/B switch — there is nothing to switch to"


def test_fragments_align_one_to_one_with_blocks() -> None:
    """The ``blocks.content`` schema contract: one fragment per block, ``""`` when unrenderable."""
    blocks = PAGES["pictures"]
    fragments, _ = render_page_blocks(PageResult(content=blocks))
    assert len(fragments) == len(blocks)


def test_bare_image_runs_collapse_in_the_page_but_not_the_fragments() -> None:
    """Some PDFs stack 100+ decorative bitmap stripes; the page string keeps one placeholder, while
    block-grain consumers still see every block's own fragment."""
    blocks = PAGES["pictures"]
    fragments, markdown = render_page_blocks(PageResult(content=blocks))
    assert sum(b.kind == "picture" for b in blocks) == 4
    assert sum("<!-- image -->" in f for f in fragments) == 4
    assert markdown.count("<!-- image -->") == 3
