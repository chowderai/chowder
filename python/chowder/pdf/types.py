"""PDF pipeline types and coordinate conventions.

The parse data model is implemented by native Rust classes and re-exported here
as the shared internal Python import surface. ``BBoxPx`` is render-pixel space with a
top-left origin; ``BBoxPt`` is PDF-point space with a bottom-left origin.
Conversions belong in :mod:`chowder.pdf.coords`.

Derived collections are immutable snapshots: sequences are tuples and mappings are
read-only views. Update a value with ``value.replace(field=new_value)``; never mutate
its collections in place. ``WorkUnit.metadata`` remains the mutable stage-annotation bag.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, NewType

from chowder._native import BitmapRect as BitmapRect
from chowder._native import BitmapRects as BitmapRects
from chowder._native import ContentBlock as ContentBlock
from chowder._native import DocumentEnvelope as DocumentEnvelope
from chowder._native import ImagePayload as ImagePayload
from chowder._native import LayoutDetection as LayoutDetection
from chowder._native import LayoutResult as LayoutResult
from chowder._native import OCRResult as OCRResult
from chowder._native import OCRSpan as OCRSpan
from chowder._native import OCRTarget as OCRTarget
from chowder._native import Page as Page
from chowder._native import PageResult as PageResult
from chowder._native import TableCell as TableCell
from chowder._native import TableContent as TableContent
from chowder._native import TableDetection as TableDetection
from chowder._native import TableGrid as TableGrid
from chowder._native import TableStructureResult as TableStructureResult
from chowder._native import TextExtractResult as TextExtractResult
from chowder._native import TextLine as TextLine
from chowder._native import TextToken as TextToken
from chowder._native import TokenAssignment as TokenAssignment
from chowder._native import TriageDecision as TriageDecision
from chowder.pipeline import WorkUnit

BBoxPx = NewType("BBoxPx", tuple[float, float, float, float])
"""``(left, top, right, bottom)`` in render pixels at a known DPI."""

BBoxPt = NewType("BBoxPt", tuple[float, float, float, float])
"""``(left, bottom, right, top)`` in PDF points."""


class PageClass(Enum):
    """Triage verdict controlling the processing path for a page."""

    FAST = "FAST"
    HYBRID = "HYBRID"
    SCAN = "SCAN"
    EMPTY = "EMPTY"


TriageSource = Literal["pdfium_empty", "pdfium_scan", "pdfium_no_text", "cnn"]
"""Branch that produced a :class:`TriageDecision`."""

PageRoute = Literal["FAST", "HYBRID", "EMPTY", "FAILED"]
"""Recorded code path that produced a :class:`PageResult`."""


class LayoutLabel(Enum):
    """Semantic classes emitted by the heron layout model."""

    CAPTION = "caption"
    FOOTNOTE = "footnote"
    FORMULA = "formula"
    LIST_ITEM = "list_item"
    PAGE_FOOTER = "page_footer"
    PAGE_HEADER = "page_header"
    PICTURE = "picture"
    SECTION_HEADER = "section_header"
    TABLE = "table"
    TEXT = "text"
    TITLE = "title"
    DOCUMENT_INDEX = "document_index"
    CODE = "code"
    CHECKBOX_SELECTED = "checkbox_selected"
    CHECKBOX_UNSELECTED = "checkbox_unselected"
    FORM = "form"
    KEY_VALUE_REGION = "key_value_region"

    def as_kind(self) -> BlockKind:
        """Return the label value narrowed to :data:`BlockKind`."""
        return self.value


BlockKind = Literal[
    "caption",
    "footnote",
    "formula",
    "list_item",
    "page_footer",
    "page_header",
    "picture",
    "section_header",
    "table",
    "text",
    "title",
    "document_index",
    "code",
    "checkbox_selected",
    "checkbox_unselected",
    "form",
    "key_value_region",
]


OCRTargetReason = Literal[
    "picture",
    "empty_text_region",
    "uncovered_bitmap_rect",
    "full_page_scan",
]
"""Reason an image region was selected for OCR."""


class TableLabel(Enum):
    """Semantic classes emitted by the TATR structure model."""

    TABLE = "table"
    TABLE_COLUMN = "table column"
    TABLE_ROW = "table row"
    TABLE_COLUMN_HEADER = "table column header"
    TABLE_PROJECTED_ROW_HEADER = "table projected row header"
    TABLE_SPANNING_CELL = "table spanning cell"


ContentSource = Literal["text_extract", "ocr", "table_grid", "mixed", "none"]
"""Sensor provenance for a :class:`ContentBlock`'s text."""

PageUnit = WorkUnit[Page]
"""Page-grain work item streamed by the PDF pipeline."""
