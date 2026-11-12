"""Synthetic ``PageResult`` / ``DocumentEnvelope`` builders so the Arrow
tests can run without the chowder ML pipeline (triage CNN, layout, TATR,
OCR). Mirrors the shape the real pipeline produces."""

from __future__ import annotations

from chowder.pdf.types import ContentBlock, DocumentEnvelope, PageResult

_BBOX = (0.0, 0.0, 10.0, 10.0)


def text_block(text: str = "hello world", *, source: str = "text_extract") -> ContentBlock:
    return ContentBlock(kind="text", text=text, bbox=_BBOX, bbox_px=_BBOX, source=source)  # type: ignore[arg-type]


def table_block() -> ContentBlock:
    return ContentBlock(kind="table", text="", bbox=_BBOX, bbox_px=_BBOX, source="table_grid")  # type: ignore[arg-type]


def picture_block() -> ContentBlock:
    return ContentBlock(kind="picture", text="", bbox=_BBOX, bbox_px=_BBOX, source="layout")  # type: ignore[arg-type]


def fast_page(text: str = "fast page text") -> PageResult:
    n_chars = sum(not char.isspace() for char in text)
    return PageResult(
        content=[text_block(text)],
        route="FAST",
        worker_id="fast-FastParseStage",
        render_dpi=144.0,
        page_width_px=1224,
        page_height_px=1584,
        n_chars_in_page=n_chars,
        n_chars_assigned=n_chars,
    )


def empty_page() -> PageResult:
    return PageResult(route="EMPTY", worker_id="empty-EmptyPageStage")


def failed_page(error: str = "layout: RuntimeError: boom") -> PageResult:
    """The reducer's backfilled placeholder for a page that errored or was dropped."""
    return PageResult(route="FAILED", worker_id="failed-reduce", error=error)


def hybrid_page(
    *, has_table: bool = False, has_ocr: bool = False, has_image: bool = False
) -> PageResult:
    blocks = [text_block("hybrid body")]
    if has_table:
        blocks.append(table_block())
    if has_ocr:
        blocks.append(text_block("ocr recovered", source="ocr"))
    if has_image:
        blocks.append(picture_block())
    return PageResult(
        content=blocks,
        route="HYBRID",
        worker_id="",
        render_dpi=144.0,
        page_width_px=1224,
        page_height_px=1584,
        n_chars_in_page=120,
    )


def envelope(*pages: PageResult, incomplete: bool = False, doc_id: str = "doc") -> DocumentEnvelope:
    return DocumentEnvelope(
        doc_id=doc_id,
        page_count=len(pages),
        pages=list(pages),
        incomplete=incomplete,
    )
