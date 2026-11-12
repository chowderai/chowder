"""Tests for ``chowder.pdf.types`` — PDF data types."""

from __future__ import annotations

import pytest
from chowder.pdf.types import (
    BBoxPt,
    BBoxPx,
    ContentBlock,
    DocumentEnvelope,
    Page,
    PageClass,
    PageResult,
    PageUnit,
)
from chowder.pipeline import WorkUnit

# Placeholder bboxes for synthetic blocks: ContentBlock requires
# real ``bbox`` / ``bbox_px`` (production stages always set them),
# so dataclass-level unit tests pass these stand-ins.
_PX = BBoxPx((0.0, 0.0, 1.0, 1.0))
_PT = BBoxPt((0.0, 1.0, 1.0, 0.0))


def test_page_holds_pdf_bytes() -> None:
    page = Page(pdf_bytes=b"%PDF-1.7\n...")
    assert page.pdf_bytes == b"%PDF-1.7\n..."


def test_page_is_frozen() -> None:
    page = Page(pdf_bytes=b"x")
    # The native Page raises AttributeError on mutation; immutability is the contract.
    with pytest.raises(AttributeError):
        page.pdf_bytes = b"y"  # type: ignore[misc]


def test_page_class_values() -> None:
    assert {c.name for c in PageClass} == {
        "FAST",
        "HYBRID",
        "SCAN",
        "EMPTY",
    }


def test_page_unit_is_alias_for_workunit_page() -> None:
    pu: PageUnit = WorkUnit(payload=Page(pdf_bytes=b"x"), parent_id="doc-1")
    assert pu.parent_id == "doc-1"
    assert isinstance(pu.payload, Page)


def test_content_block_basic() -> None:
    cb = ContentBlock(kind="paragraph", text="Hello world.", bbox=_PT, bbox_px=_PX)
    assert cb.kind == "paragraph"
    assert cb.text == "Hello world."
    assert cb.bbox == _PT
    assert cb.bbox_px == _PX


def test_page_result_defaults() -> None:
    pr = PageResult()
    assert pr.content == ()
    assert pr.route == ""
    assert pr.error is None
    assert pr.worker_id == ""
    assert pr.elapsed_s == 0.0


def test_page_result_with_content() -> None:
    pr = PageResult(
        content=[ContentBlock(kind="paragraph", text="A paragraph.", bbox=_PT, bbox_px=_PX)],
        route="FAST",
        worker_id="fast-worker-3",
        elapsed_s=0.04,
    )
    assert len(pr.content) == 1
    assert pr.content[0].text == "A paragraph."


def test_page_result_route_does_not_shift_existing_positional_arguments() -> None:
    pr = PageResult([], "fast-worker-3", 0.04)
    assert pr.worker_id == "fast-worker-3"
    assert pr.elapsed_s == 0.04
    assert pr.route == ""


def test_document_envelope_defaults() -> None:
    de = DocumentEnvelope(doc_id="doc-1", page_count=10)
    assert de.doc_id == "doc-1"
    assert de.page_count == 10
    assert de.pages == ()
    assert de.incomplete is False


def test_document_envelope_partial() -> None:
    de = DocumentEnvelope(doc_id="d", page_count=10, incomplete=True)
    assert de.incomplete is True
