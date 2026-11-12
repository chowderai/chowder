"""Unit tests for ``chowder.pdf.coords`` — pt↔px conversion correctness.

Assembly combines sensor and output coordinates. Conversion errors produce
misaligned bboxes that can look almost right and be difficult to diagnose.
"""

from __future__ import annotations

import math

from chowder.pdf.coords import PageCoords, pt_to_px, px_to_pt
from chowder.pdf.types import BBoxPt, BBoxPx


def _letter_page(dpi: float = 144.0) -> PageCoords:
    """8.5 x 11 inch page, CropBox = MediaBox at origin. The most common case."""
    return PageCoords(
        cropbox=(0.0, 0.0, 612.0, 792.0),
        dpi=dpi,
    )


def test_pt_to_px_letter_origin() -> None:
    """PDF (l=0, b=0, r=612, t=792) covers the whole letter page in
    points. At 144 DPI the pixel image is 1224×1584; the same bbox in
    px should be (0, 0, 1224, 1584) — the entire image, top-left to
    bottom-right."""
    coords = _letter_page()
    bbox_pt = BBoxPt((0.0, 0.0, 612.0, 792.0))
    bbox_px = pt_to_px(bbox_pt, coords)
    assert math.isclose(bbox_px[0], 0.0)
    assert math.isclose(bbox_px[1], 0.0)
    assert math.isclose(bbox_px[2], 1224.0)
    assert math.isclose(bbox_px[3], 1584.0)


def test_pt_to_px_swaps_y_axis() -> None:
    """A bbox at the *top* of the page in points (high y values, near
    page_h_pt) becomes a bbox at the *top* of the image in pixels
    (small y values, near 0). The y-axis flip is the part that's
    easy to get wrong."""
    coords = _letter_page()
    # A 100×100-pt box at the top-left corner of the page in PDF
    # coords (l=0, b=692, r=100, t=792). y-up, so b < t.
    bbox_pt = BBoxPt((0.0, 692.0, 100.0, 792.0))
    bbox_px = pt_to_px(bbox_pt, coords)
    # In render coords (y-down, top-left origin), this should be at
    # the top-left of the image: (l=0, t=0, r=200, b=200).
    assert math.isclose(bbox_px[0], 0.0)
    assert math.isclose(bbox_px[1], 0.0)
    assert math.isclose(bbox_px[2], 200.0)
    assert math.isclose(bbox_px[3], 200.0)


def test_pt_to_px_swaps_y_axis_at_bottom() -> None:
    """A bbox at the *bottom* of the page in points becomes a bbox at
    the *bottom* of the image in pixels."""
    coords = _letter_page()
    # 100×100-pt box at the bottom-left in PDF coords.
    bbox_pt = BBoxPt((0.0, 0.0, 100.0, 100.0))
    bbox_px = pt_to_px(bbox_pt, coords)
    # In render coords this is at the bottom-left: y near image height.
    assert math.isclose(bbox_px[0], 0.0)
    assert math.isclose(bbox_px[1], 1384.0)
    assert math.isclose(bbox_px[2], 200.0)
    assert math.isclose(bbox_px[3], 1584.0)


def test_pt_to_px_handles_inset_cropbox() -> None:
    """Press-ready / IEEE-journal PDFs have an inset CropBox (the
    visible window is smaller than the MediaBox). The conversion must
    subtract the **CropBox** offset, not MediaBox — pdfium renders
    the CropBox area, so render-image (0, 0) corresponds to
    CropBox.top-left in user-space pt. See the coordinate-conversion
    overview in ``chowder.pdf.coords`` for the rationale."""
    # CropBox at (100, 50) — visible window is offset 100pt right,
    # 50pt up from the MediaBox origin.
    coords = PageCoords(
        cropbox=(100.0, 50.0, 820.0, 770.0),  # 720×720 pt visible page
        dpi=144.0,
    )
    # Pdfium reports a char's MediaBox-relative pt at (100, 50, 200, 150)
    # — the bottom-left corner of the visible CropBox in user-space.
    bbox_pt = BBoxPt((100.0, 50.0, 200.0, 150.0))
    bbox_px = pt_to_px(bbox_pt, coords)
    # Should map to the bottom-left of the rendered image:
    # CropBox-relative pdf_t = 150 - 50 = 100; pdf_b = 50 - 50 = 0.
    # px_t = (page_h_pt - pdf_t) * scale = (720 - 100) * 2 = 1240
    # px_b = (page_h_pt - pdf_b) * scale = (720 - 0)   * 2 = 1440
    assert math.isclose(bbox_px[0], 0.0)
    assert math.isclose(bbox_px[2], 200.0)  # 100 pt × 2 px/pt
    assert math.isclose(bbox_px[1], 1240.0)
    assert math.isclose(bbox_px[3], 1440.0)


def test_round_trip_px_pt_px_is_identity() -> None:
    """``px_to_pt`` followed by ``pt_to_px`` must be identity within
    float tolerance. Catches any sign/order/scale bug at the cost of
    doing both halves of the round-trip."""
    coords = _letter_page()
    original = BBoxPx((123.5, 456.25, 789.5, 1010.75))
    bbox_pt = px_to_pt(original, coords)
    recovered = pt_to_px(bbox_pt, coords)
    for orig, rec in zip(original, recovered, strict=True):
        assert math.isclose(orig, rec, abs_tol=1e-9)


def test_round_trip_pt_px_pt_is_identity() -> None:
    """The reverse round-trip — ``pt_to_px`` then ``px_to_pt`` —
    should also be identity. Catches asymmetric bugs."""
    coords = _letter_page()
    original = BBoxPt((50.0, 100.0, 200.0, 400.0))
    bbox_px = pt_to_px(original, coords)
    recovered = px_to_pt(bbox_px, coords)
    for orig, rec in zip(original, recovered, strict=True):
        assert math.isclose(orig, rec, abs_tol=1e-9)


def test_scale_property_at_72_dpi_is_one() -> None:
    """At 72 DPI, 1 PDF point = 1 pixel — the scale factor is 1.0,
    so px and pt should be numerically equal except for the y-axis
    flip."""
    coords = PageCoords(cropbox=(0.0, 0.0, 100.0, 100.0), dpi=72.0)
    assert math.isclose(coords.scale, 1.0)


def test_pagecoords_is_frozen() -> None:
    """``PageCoords`` is intended as a value object — mutation would
    invalidate any cached scale or page_h derivations downstream."""
    import dataclasses

    coords = _letter_page()
    fields = {f.name for f in dataclasses.fields(coords)}
    assert fields == {"cropbox", "dpi", "rotation"}
    try:
        coords.dpi = 200.0  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError("PageCoords should be frozen")
