"""Paragraph continuation is a rendering relationship, never block-model surgery."""

from __future__ import annotations

import pytest
from chowder.pdf.markdown_export import (
    render_document_markdown,
    render_page_blocks,
    render_page_markdown,
)
from chowder.pdf.types import BBoxPt, BBoxPx, ContentBlock, DocumentEnvelope, PageResult


def _block(kind: str, text: str, *, x: float = 0.0) -> ContentBlock:
    return ContentBlock(
        kind=kind,
        text=text,
        bbox=BBoxPt((x, 20.0, x + 100.0, 0.0)),
        bbox_px=BBoxPx((x, 0.0, x + 100.0, 20.0)),
    )


def _page(blocks: list[ContentBlock]) -> PageResult:
    return PageResult(content=blocks, page_width_px=600, page_height_px=800)


def test_page_continuation_preserves_both_blocks_and_bboxes() -> None:
    left = _block("text", "Operations and support expenses associated", x=30.0)
    right = _block("text", "with plans offering HBO Max.", x=300.0)
    page = _page([left, right])

    fragments, markdown = render_page_blocks(page)

    assert fragments == [left.text, right.text]
    assert markdown == "Operations and support expenses associated with plans offering HBO Max."
    assert page.content == (left, right)
    assert page.content[0].bbox_px == BBoxPx((30.0, 0.0, 130.0, 20.0))
    assert page.content[1].bbox_px == BBoxPx((300.0, 0.0, 400.0, 20.0))


def test_document_continuation_preserves_source_page_ownership() -> None:
    first = _block("text", "split the Entertainment Group", x=30.0)
    second = _block("text", "into two separate business units.", x=40.0)
    env = DocumentEnvelope(
        doc_id="d",
        page_count=2,
        pages=[_page([first]), _page([second])],
    )

    assert render_page_markdown(env.pages[0]) == first.text
    assert render_page_markdown(env.pages[1]) == second.text
    assert render_document_markdown(env) == (
        "split the Entertainment Group into two separate business units."
    )
    assert env.pages[0].content == (first,)
    assert env.pages[1].content == (second,)


def test_document_separator_applies_between_retained_pages() -> None:
    env = DocumentEnvelope(
        doc_id="d",
        page_count=2,
        pages=[
            _page([_block("text", "First sentence.")]),
            _page([_block("text", "Second sentence.")]),
        ],
    )
    assert render_document_markdown(env, page_separator="\n---\n") == (
        "First sentence.\n---\nSecond sentence."
    )


def _document_with_cross_page_furniture() -> tuple[
    DocumentEnvelope, ContentBlock, ContentBlock, ContentBlock
]:
    first = _block("text", "first fragment")
    header = _block("page_header", "Running header")
    second = _block("text", "continues on the next page.")
    env = DocumentEnvelope(
        doc_id="d",
        page_count=2,
        pages=[_page([first]), _page([header, second])],
    )
    return env, first, header, second


def test_default_document_continuation_steps_past_next_page_furniture() -> None:
    env, first, header, second = _document_with_cross_page_furniture()

    assert render_document_markdown(env) == (
        "first fragment continues on the next page.\n\nRunning header"
    )
    assert env.pages[0].content == (first,)
    assert env.pages[1].content == (header, second)


def test_explicit_separator_keeps_continuation_on_its_source_page() -> None:
    env, first, header, second = _document_with_cross_page_furniture()

    assert render_document_markdown(env, page_separator="\n---\n") == (
        "first fragment\n---\nRunning header\n\ncontinues on the next page."
    )
    assert env.pages[0].content == (first,)
    assert env.pages[1].content == (header, second)


def test_explicit_separator_preserves_every_nonempty_source_page() -> None:
    env = DocumentEnvelope(
        doc_id="d",
        page_count=3,
        pages=[
            _page([_block("text", "the Entertainment Group")]),
            _page([_block("text", "into two separate units.")]),
            _page([_block("text", "Next page.")]),
        ],
    )

    assert render_document_markdown(env, page_separator="\n---\n") == (
        "the Entertainment Group\n---\ninto two separate units.\n---\nNext page."
    )


@pytest.mark.parametrize(
    ("blocks", "expected"),
    [
        (
            [_block("text", "First sentence."), _block("text", "however this is separate.")],
            "First sentence.\n\nhowever this is separate.",
        ),
        (
            [_block("text", "End of section"), _block("text", "Beginning of next section")],
            "End of section\n\nBeginning of next section",
        ),
        (
            [
                _block("text", "ending mid-sentence"),
                _block("section_header", "New Section"),
                _block("text", "continues here lowercased"),
            ],
            "ending mid-sentence\n\n## New Section\n\ncontinues here lowercased",
        ),
        (
            [_block("text", 'The CEO said, "This is final."'), _block("text", "however")],
            'The CEO said, "This is final."\n\nhowever',
        ),
    ],
)
def test_non_continuations_keep_structural_separators(
    blocks: list[ContentBlock], expected: str
) -> None:
    assert render_page_markdown(_page(blocks)) == expected


def test_continuation_can_step_past_page_furniture_without_mutating_order() -> None:
    first = _block("text", "first fragment")
    header = _block("page_header", "Running header")
    second = _block("text", "continues here.")
    page = _page([first, header, second])

    # Matches the prior prose output: the continuation is rendered with its target, while the
    # page-local source order and every independently filterable block remain intact.
    assert render_page_markdown(page) == "first fragment continues here.\n\nRunning header"
    assert page.content == (first, header, second)


@pytest.mark.parametrize(
    ("blocks", "expected"),
    [
        (
            [_block("text", 'the "Plan"'), _block("text", "in subsequent filings.")],
            'the "Plan" in subsequent filings.',
        ),
        (
            [_block("text", 'she said "hello"'), _block("text", "world continues.")],
            'she said "hello" world continues.',
        ),
        (
            [
                _block("text", "first fragment"),
                _block("text", "\x1c\x1f"),
                _block("text", "continues after empty text."),
            ],
            "first fragment continues after empty text.",
        ),
    ],
)
def test_continuation_edge_cases(blocks: list[ContentBlock], expected: str) -> None:
    assert render_page_markdown(_page(blocks)) == expected


@pytest.mark.parametrize(
    ("blocks", "expected"),
    [
        (
            [_block("text", "separate business units.\x1f"), _block("text", "however")],
            "separate business units.\n\nhowever",
        ),
        (
            [_block("text", "first thought…"), _block("text", "however")],
            "first thought...\n\nhowever",
        ),
        (
            [
                _block("text", "first fragment"),
                _block("list_item", "• barrier"),
                _block("text", "continues independently."),
            ],
            "first fragment\n\n- barrier\n\ncontinues independently.",
        ),
        (
            [
                _block("text", "first fragment"),
                _block("table", ""),
                _block("text", "continues independently."),
            ],
            "first fragment\n\ncontinues independently.",
        ),
    ],
)
def test_terminal_and_structural_barriers(blocks: list[ContentBlock], expected: str) -> None:
    assert render_page_markdown(_page(blocks)) == expected


def test_python_whitespace_semantics_control_continuation() -> None:
    page = _page(
        [
            _block("text", "the Entertainment Group"),
            _block("text", "\x1cinto two separate units."),
        ]
    )
    assert render_page_markdown(page) == "the Entertainment Group into two separate units."


def test_empty_envelope_renders_empty() -> None:
    env = DocumentEnvelope(doc_id="d", page_count=0, pages=[])
    assert render_document_markdown(env) == ""
