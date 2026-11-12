"""Unit tests for ``chowder.pdf.markdown_export``.

Focus: behaviors that aren't already covered by per-PDF
end-to-end tests but should regress visibly in the markdown
output (e.g., the empty-picture-run collapse fix for
finance_55/56/57-style watermark/stripe PDFs)."""

from __future__ import annotations

from chowder.pdf.markdown_export import render_block_markdown, render_page_markdown
from chowder.pdf.types import (
    BBoxPt,
    BBoxPx,
    ContentBlock,
    PageResult,
    TableCell,
    TableContent,
    TableGrid,
)


def _pipe_table(grid: TableGrid, cell_text: dict[tuple[int, int], str]) -> str:
    """Render a grid through the production markdown entry point."""
    block = ContentBlock(
        kind="table",
        text="",
        bbox=BBoxPt((0.0, 0.0, 0.0, 0.0)),
        bbox_px=BBoxPx((0.0, 0.0, 10.0, 10.0)),
        table=TableContent(grid, cell_text, 0, 0),
    )
    out = render_block_markdown(block)
    assert out is not None
    return out


def _hf(kind: str, text: str, repeated: bool) -> ContentBlock:
    return ContentBlock(
        kind=kind,
        text=text,
        bbox=BBoxPt((0.0, 0.0, 0.0, 0.0)),
        bbox_px=BBoxPx((0.0, 0.0, 10.0, 10.0)),
        repeated_boilerplate=repeated,
    )


def test_repeated_boilerplate_renders_faithfully_with_flag_preserved() -> None:
    """Cross-page running furniture flagged ``repeated_boilerplate`` is
    rendered FAITHFULLY (not suppressed): the page-grain output keeps the
    running header/footer on every page as per-page context, and the
    ``repeated_boilerplate`` flag is preserved on the block so downstream
    consumers can filter it out if they want. Single-occurrence header-band
    metadata (heron's page_header, NOT flagged) also renders (b747f42)."""
    furniture = _hf("page_footer", "Page 3 of 60", repeated=True)
    assert render_block_markdown(furniture) == "Page 3 of 60"
    assert furniture.repeated_boilerplate is True
    metadata = _hf("page_header", "Effective date: 2024-01-01", repeated=False)
    assert render_block_markdown(metadata) == "Effective date: 2024-01-01"


def _picture(text: str = "", bbox: BBoxPx | None = None) -> ContentBlock:
    return ContentBlock(
        kind="picture",
        text=text,
        bbox=BBoxPt((0.0, 0.0, 0.0, 0.0)),
        bbox_px=bbox or BBoxPx((0.0, 0.0, 10.0, 10.0)),
        source="none" if not text else "ocr",
    )


def _text_block(text: str) -> ContentBlock:
    return ContentBlock(
        kind="text",
        text=text,
        bbox=BBoxPt((0.0, 0.0, 0.0, 0.0)),
        bbox_px=BBoxPx((0.0, 0.0, 10.0, 10.0)),
        source="text_extract",
    )


def _page(blocks: list[ContentBlock]) -> PageResult:
    return PageResult(content=blocks, worker_id="test", elapsed_s=0.0)


def test_runs_of_bare_picture_blocks_collapse_to_one_placeholder() -> None:
    """finance_55/56/57 in the realdoc-bench corpus contain 100-140
    page-wide bitmap-stripe XObjects per page (a decorative
    background). Each shows up as a picture block with no embedded
    text, and naively the render produced 98+ consecutive
    ``<!-- image -->`` lines of pure noise. One placeholder
    conveys "there's an image here" just as well."""
    page = _page([_picture() for _ in range(50)])
    out = render_page_markdown(page)
    assert out.count("<!-- image -->") == 1


def test_text_block_between_pictures_resets_the_collapse() -> None:
    """A non-image block in the middle of a run breaks the
    collapse — the picture before and the picture after represent
    distinct visual artifacts of the page."""
    page = _page(
        [
            _picture(),
            _picture(),
            _text_block("body paragraph"),
            _picture(),
            _picture(),
        ]
    )
    out = render_page_markdown(page)
    assert out.count("<!-- image -->") == 2
    assert "body paragraph" in out


def test_captioned_picture_is_not_treated_as_bare() -> None:
    """A picture block with embedded OCR text / caption is real
    content and should always render — even when adjacent to a
    bare-picture run."""
    page = _page(
        [
            _picture(),
            _picture(),
            _picture(text="Figure 1: Caption"),
            _picture(),  # bare → kept (run reset)
            _picture(),
        ]
    )
    out = render_page_markdown(page)
    # 1 (collapsed bare run) + 1 (captioned) + 1 (collapsed bare run) = 3
    assert out.count("<!-- image -->") == 3
    assert "Figure 1: Caption" in out


def test_single_bare_picture_renders_normally() -> None:
    """The collapse only kicks in for runs ≥ 2; a single bare
    picture in the page emits its placeholder unchanged."""
    page = _page([_text_block("intro"), _picture(), _text_block("conclusion")])
    out = render_page_markdown(page)
    assert out.count("<!-- image -->") == 1


def _pipe_grid(n_rows: int, n_cols: int, header_row: int) -> TableGrid:
    cells = tuple(
        TableCell(
            row_start=r,
            row_end=r + 1,
            col_start=c,
            col_end=c + 1,
            bbox=BBoxPx((0.0, 0.0, 10.0, 10.0)),
            is_column_header=(r == header_row),
        )
        for r in range(n_rows)
        for c in range(n_cols)
    )
    return TableGrid(
        n_rows=n_rows,
        n_cols=n_cols,
        row_separators=tuple(float(i) for i in range(n_rows + 1)),
        col_separators=tuple(float(i) for i in range(n_cols + 1)),
        cells=cells,
        table_bbox=BBoxPx((0.0, 0.0, 10.0, 10.0)),
        image_width=100,
        image_height=100,
    )


def test_pipe_table_divider_always_second_line_when_header_not_topmost() -> None:
    """GFM requires the divider as line 2. When the detected column-header row
    is NOT the topmost rendered row (a caption/super-header sits above it),
    the divider must still land at line index 1 — never mid-table (which most
    parsers reject as not-a-table)."""
    grid = _pipe_grid(3, 2, header_row=1)
    cell_text = {
        (0, 0): "Table 1: Revenue",
        (0, 1): "",
        (1, 0): "Year",
        (1, 1): "USD",
        (2, 0): "2024",
        (2, 1): "100",
    }
    out = _pipe_table(grid, cell_text)
    lines = out.splitlines()
    dash_lines = [k for k, ln in enumerate(lines) if "-" in ln]
    assert dash_lines == [1], f"divider must be solely at line 1, got {dash_lines}: {out!r}"


def test_pipe_table_divider_after_topmost_header_normal_case() -> None:
    """Common case (header IS the topmost row): divider after it, at line 1."""
    grid = _pipe_grid(2, 2, header_row=0)
    cell_text = {(0, 0): "Year", (0, 1): "USD", (1, 0): "2024", (1, 1): "100"}
    out = _pipe_table(grid, cell_text)
    lines = out.splitlines()
    dash_lines = [k for k, ln in enumerate(lines) if "-" in ln]
    assert dash_lines == [1], f"divider must be solely at line 1, got {dash_lines}: {out!r}"


def _blk(kind: str, text: str) -> ContentBlock:
    return ContentBlock(
        kind=kind,
        text=text,
        bbox=BBoxPt((0.0, 0.0, 0.0, 0.0)),
        bbox_px=BBoxPx((0.0, 0.0, 10.0, 10.0)),
    )


def test_list_marker_strip_preserves_a_leading_minus_sign() -> None:
    """A dash is a list marker only with trailing whitespace: `- x` is stripped, but
    a dash HUGGING its text is a minus/hyphen and must survive. Bullet glyphs still hug."""
    assert render_block_markdown(_blk("list_item", "- Buy milk")) == "- Buy milk"
    assert render_block_markdown(_blk("list_item", "•Bullet")) == "- Bullet"
    assert render_block_markdown(_blk("list_item", "-5 degrees below")) == "- -5 degrees below"


def test_code_block_fence_grows_past_embedded_backticks() -> None:
    """A code block whose content contains a ``` run must be fenced with MORE backticks, else the
    embedded fence closes the block early and following content escapes the code block."""
    assert render_block_markdown(_blk("code", "print(1)")) == "```\nprint(1)\n```"
    out = render_block_markdown(_blk("code", "inner ``` fence"))
    assert out == "````\ninner ``` fence\n````"  # 4 backticks > the 3-run inside
