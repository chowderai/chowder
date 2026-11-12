"""``BitmapRectsStage`` — collect every image-XObject bbox on the page.

Always-on sensor in the HYBRID branch (see
``src/pdf/assembly/mod.rs`` §"The four sensors"). Walks the
page's object graph (recursively through form XObjects) and emits a
``BitmapRects`` carrying every ``FPDF_PAGEOBJ_IMAGE`` bbox in both
coord systems.

Used by ``compute_ocr_targets`` for the "uncovered bitmap rect"
targeting rule: a bitmap the layout model didn't classify into any
region is a candidate for OCR (belt-and-suspenders for cases where
layout missed an image).

Cheap: ~1-3 ms/page on typical content. Stateless.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

from chowder._native import PageTextSession, run_native_stage
from chowder.pdf._pdfium import libpdfium_path, native_pdfium
from chowder.pdf.coords import PageCoords, page_coords_from_frame, pt_to_px
from chowder.pdf.types import BBoxPt, BitmapRect, BitmapRects, ImagePayload
from chowder.pipeline import ErrorEnvelope, Stage, WorkUnit

_ImageBounds = tuple[float, float, float, float]


BitmapRectsInput = WorkUnit[ImagePayload] | ErrorEnvelope[Any]
BitmapRectsOutput = WorkUnit[ImagePayload] | ErrorEnvelope[Any]


@dataclass(frozen=True, slots=True)
class BitmapRectsConfig:
    """Runtime knobs for ``BitmapRectsStage``."""

    pdf_bytes_metadata_key: str = "page_pdf_bytes"


class BitmapRectsStage(Stage[BitmapRectsInput, BitmapRectsOutput]):
    """Page → ``BitmapRects`` on metadata.

    Reads single-page PDF bytes from ``metadata[pdf_bytes_metadata_key]``,
    walks the object graph, collects every image XObject's bbox.
    Stashes ``BitmapRects`` on ``metadata["bitmap_rects"]``.
    Payload unchanged."""

    __native_stage__: ClassVar[str] = "bitmap_rects"
    """The stage runs in Rust (``src/pdf/parse/stages.rs``, the shared ``SensorStage``) — see
    ``EmptyPageStage`` for the seam.
    ``run()`` below is a thin delegation to it — there is no second
    implementation."""

    def __init__(self, config: BitmapRectsConfig | None = None) -> None:
        self._config = config or BitmapRectsConfig()

    def run(self, stream: Iterable[BitmapRectsInput]) -> Iterator[BitmapRectsOutput]:
        """Extract the page's bitmap rects onto ``metadata["bitmap_rects"]`` — implemented in
        ``src/pdf/parse/stages.rs`` (the shared sensor stage; ``_extract_bitmap_rects`` below is the
        extraction it calls)."""
        return iter(run_native_stage(self, stream))


def _extract_bitmap_rects(
    pdf_bytes: bytes, *, dpi: float, session: PageTextSession | None = None
) -> BitmapRects:
    def _call() -> tuple[tuple[tuple[float, float, float, float], int], list[_ImageBounds]]:
        if session is not None:
            return session.frame(), session.image_rects()
        own = PageTextSession(libpdfium_path(), pdf_bytes)
        try:
            return own.frame(), own.image_rects()
        finally:
            own.close()

    (cropbox, rotation), bounds = native_pdfium(_call)
    coords: PageCoords = page_coords_from_frame(cropbox, rotation, dpi)
    image_w = round(coords.rendered_w_pt * coords.scale)
    image_h = round(coords.rendered_h_pt * coords.scale)
    rects = [
        BitmapRect(bbox_pt=BBoxPt(bounds), bbox_px=pt_to_px(BBoxPt(bounds), coords))
        for bounds in bounds  # page coords (form matrix composed)
    ]

    return BitmapRects(
        rects=tuple(rects),
        page_width_px=image_w,
        page_height_px=image_h,
        render_dpi=dpi,
    )
