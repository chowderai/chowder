"""Conversions between PDF points and canonical assembly render pixels.

``BBoxPt`` is ``(left, bottom, right, top)``, bottom-left origin, y-up.
``BBoxPx`` is ``(left, top, right, bottom)``, top-left origin, y-down.
Assembly uses pixels; public page output returns DPI-independent PDF points.

Pdfium renders the CropBox, while text/object bounds use PDF user space. Subtract
``cropbox.left`` and flip around ``cropbox.top`` before scaling; MediaBox offsets
misalign cropped pages. ``PageCoords`` also carries page rotation for the conversion.

See ``src/pdf/assembly/mod.rs`` for coordinate discipline.
"""

from __future__ import annotations

from dataclasses import dataclass

from chowder._native import px_to_pt as px_to_pt_native
from chowder.pdf.types import BBoxPt, BBoxPx


@dataclass(frozen=True, slots=True)
class PageCoords:
    """Per-page coordinate-conversion context.

    Holds the per-page values needed to convert between ``BBoxPt``
    (pdfium MediaBox-relative pt) and ``BBoxPx`` (render-image pixels):
    the page's **CropBox** in PDF points, rotation, and render DPI.

    CropBox — not MediaBox — because that's what pdfium's renderer
    actually rasterizes. See this module's coordinate-conversion overview.
    On PDFs without a defined CropBox, pdfium's
    ``get_cropbox(fallback_ok=True)`` returns the MediaBox, so the
    behavior is identical for the 99% case.

    Construct once per page (via ``page_coords_from_bytes``) and
    reuse across many bbox conversions. Cheap dataclass; safe to pass
    by value across stages (frozen)."""

    cropbox: tuple[float, float, float, float]
    """``(left, bottom, right, top)`` of the page's CropBox in PDF
    points. Falls back to MediaBox when the page has no CropBox."""

    dpi: float
    """Render DPI used to produce the corresponding ``BBoxPx``. The
    pixel scale = ``dpi / 72``."""

    rotation: int = 0
    """The page's ``/Rotate`` (0/90/180/270), normalized. LOAD-BEARING: pdfium's
    RENDERER applies it (a 90-rotated page rasterizes landscape, and
    ``page.get_size()`` reports the swapped dims), but ``get_cropbox()`` does NOT
    — so a rotation-blind pt->px maps text into a different frame than the one the
    layout model sees on the rendered image, and the four-sensor join collapses.
    Measured before the fix: a 90-rotated page's markdown came out fragmented, 180
    interleaved two headings. Every transform here composes it."""

    @property
    def crop_w_pt(self) -> float:
        """CropBox width in points (UNROTATED)."""
        return self.cropbox[2] - self.cropbox[0]

    @property
    def crop_h_pt(self) -> float:
        """CropBox height in points (UNROTATED)."""
        return self.cropbox[3] - self.cropbox[1]

    @property
    def rendered_w_pt(self) -> float:
        """Width of the RENDERED page in points — swapped with the height for a
        90/270 rotation, matching pdfium's ``page.get_size()`` and the rasterized
        bitmap. Consumers computing page-image dimensions must use this, never the
        raw CropBox."""
        return self.crop_h_pt if self.rotation in (90, 270) else self.crop_w_pt

    @property
    def rendered_h_pt(self) -> float:
        """Height of the RENDERED page in points. See ``rendered_w_pt``."""
        return self.crop_w_pt if self.rotation in (90, 270) else self.crop_h_pt

    @property
    def px_coeffs(self) -> tuple[float, float, float, float, float, float]:
        """The page's pt->px rotation as ONE affine pair, so every conversion site
        (including ``text.py``'s per-char hot loop) composes rotation identically
        instead of re-deriving it.

        With ``u = x - crop_l`` and ``v = y - crop_b`` (CropBox-relative, y-UP),
        the rendered-frame point in POINTS (before the DPI scale) is::

            X = a1*u + b1*v + c1
            Y = a2*u + b2*v + c2

        Rotation 0 reduces to the original ``(u, crop_h - v)`` exactly — so
        unrotated pages are byte-identical to the pre-rotation behavior."""
        cw, ch = self.crop_w_pt, self.crop_h_pt
        if self.rotation == 90:
            return (0.0, 1.0, 0.0, 1.0, 0.0, 0.0)
        if self.rotation == 180:
            return (-1.0, 0.0, cw, 0.0, 1.0, 0.0)
        if self.rotation == 270:
            return (0.0, -1.0, ch, -1.0, 0.0, cw)
        return (1.0, 0.0, 0.0, 0.0, -1.0, ch)

    @property
    def scale(self) -> float:
        """Pixels per PDF-point at the current DPI. ``144 DPI = 2.0``."""
        return self.dpi / 72.0


def page_coords_from_bytes(pdf_bytes: bytes, dpi: float) -> PageCoords:
    """``PageCoords`` for page 0 of a single-page PDF, read through the native pdfium bridge.

    Reads the CropBox and ``/Rotate`` for page 0 through the native ``pdfium-render`` bridge —
    no pypdfium2 document opened. This is the shared coordinate builder for the pipeline.
    """
    from chowder._native import pdfium_page_coords
    from chowder.pdf._pdfium import libpdfium_path, native_pdfium

    # No Python-side lock: the bridge takes the pdfium lock inside its GIL-released section and
    # drops it before reattaching the GIL (wrapping it here held pdfium through the GIL wait).
    # ``pdfium_lock()`` is for pypdfium2 call sites, which have no lock of their own.
    cropbox, rotation = native_pdfium(lambda: pdfium_page_coords(libpdfium_path(), pdf_bytes))
    return page_coords_from_frame(cropbox, rotation, dpi)


def page_coords_from_frame(
    cropbox: tuple[float, float, float, float], rotation: int, dpi: float
) -> PageCoords:
    """``PageCoords`` from a page frame already read from pdfium — ``PageTextSession.frame()`` on a
    page a stage is holding open anyway, or ``pdfium_page_coords`` on bytes. The single place the
    ``(cropbox, rotation, dpi)`` triple becomes a coord system, so every stage agrees by
    construction."""
    return PageCoords(
        cropbox=cropbox,
        dpi=dpi,
        rotation=rotation % 360,
    )


def pt_to_px(bbox_pt: BBoxPt, coords: PageCoords) -> BBoxPx:
    """Convert a pdfium-point bbox to a render-pixel bbox.

    Element ordering changes from ``(l, b, r, t)`` to ``(l, t, r, b)``
    because the y-axis is inverted across the two systems. After this
    call the bbox is in the canonical assembly coord space (top-left
    origin, y-down, pixels at ``coords.dpi``).
    """
    pdf_l, pdf_b, pdf_r, pdf_t = bbox_pt
    scale = coords.scale
    crop_l, crop_b, _, _ = coords.cropbox
    a1, b1, c1, a2, b2, c2 = coords.px_coeffs
    # Both corners through the rotation, then re-normalize: a 90/270 rotation swaps
    # which corner is left/top, so a naive (l,t,r,b) assignment would emit an
    # inside-out bbox. Rotation 0 reduces to the original two-subtraction form.
    ul, ur = pdf_l - crop_l, pdf_r - crop_l
    vb, vt = pdf_b - crop_b, pdf_t - crop_b
    xs = (
        (a1 * ul + b1 * vb + c1) * scale,
        (a1 * ur + b1 * vt + c1) * scale,
    )
    ys = (
        (a2 * ul + b2 * vb + c2) * scale,
        (a2 * ur + b2 * vt + c2) * scale,
    )
    return BBoxPx((min(xs), min(ys), max(xs), max(ys)))


def px_to_pt(bbox_px: BBoxPx, coords: PageCoords) -> BBoxPt:
    """Convert a render-pixel bbox back to pdfium-point coords.

    Element ordering changes from ``(l, t, r, b)`` to ``(l, b, r, t)``
    because the y-axis is inverted. Used at the public boundary
    (``PageResult.content[i].bbox``) where chowder emits stable
    DPI-independent coordinates to consumers.


    Implemented in ``src/pdf/layout/ocr_spans.rs`` — the exact inverse of ``px_coeffs``, inverting
    BOTH corners and re-normalizing, because a 90/270 rotation swaps which corner is left/bottom.
    """
    return BBoxPt(
        px_to_pt_native(
            bbox_px,
            coords.scale,
            coords.cropbox[0],
            coords.cropbox[1],
            coords.crop_w_pt,
            coords.crop_h_pt,
            coords.rotation,
        )
    )
