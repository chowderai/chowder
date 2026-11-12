"""``BitmapRectsStage`` / ``_extract_bitmap_rects`` — image-XObject extraction.

The headline guard is bug-#36: a stage that extracts objects must assert a
NON-ZERO count on a known-rich input, so a silent drift in the pdfium
image-walk (``PageTextSession.image_rects`` and native object walking) can't degrade to "every page
has zero
bitmaps" while shape-only checks still pass. The sole downstream consumer
(``compute_ocr_targets``' uncovered-bitmap rule) is belt-and-suspenders, so a
silent zero would otherwise be invisible outside the bench.
"""

from __future__ import annotations

from pathlib import Path

from chowder.pdf.stages.bitmap_rects import _extract_bitmap_rects

from tests.pdf._helpers import single_page_pdf_bytes

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# An authored page with nine RGB images inside two nested Form XObjects.
# The independent input count catches partial and empty recursive walks.
IMAGE_RICH = DATA_DIR / "synthetic-nested-images-one-page.pdf"


def test_extracts_nonzero_bitmap_rects_from_image_rich_page() -> None:
    result = _extract_bitmap_rects(single_page_pdf_bytes(IMAGE_RICH, 0), dpi=144.0)
    # Independently compose the outer translation, inner half-scale/translation, and image grids.
    # This pins both recursive traversal and Form matrix composition without a real report.
    expected = {
        (65.0 + 50 * column, 110.0 + 50 * row, 85.0 + 50 * column, 125.0 + 50 * row)
        for column in range(3)
        for row in range(3)
    }
    assert len(result.rects) == 9
    assert {tuple(rect.bbox_pt) for rect in result.rects} == expected
    for rect in result.rects:
        assert rect.bbox_px[2] > rect.bbox_px[0] and rect.bbox_px[3] > rect.bbox_px[1]
    assert result.page_width_px > 0 and result.page_height_px > 0
