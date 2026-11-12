"""PDF → ``PIL.Image`` rendering helpers.

Used by image-consuming stages and OCR helpers to turn PDF bytes into a raster
their models can consume. Rendering lives outside the Stages so the
same image can be produced once and reused across multiple vision
Stages in a single pipeline, instead of every Stage re-rendering from
PDF bytes on its own.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from PIL import Image as _PIL
from PIL.Image import Image as PILImage

from chowder._native import PageTextSession
from chowder.pdf._pdfium import libpdfium_path, native_pdfium, pdfium_lock
from chowder.pdf.coords import PageCoords


@dataclass(frozen=True, slots=True)
class _PdfPageRenderPlan:
    """One page's exact bounded render frame, computed before raster allocation."""

    page_index: int
    scale: float
    width: int
    height: int
    coords: PageCoords


def _validate_page_request(page_index: int, max_width: int, max_height: int) -> None:
    if page_index < 0:
        raise IndexError(f"negative PDF page index: {page_index}")
    if max_width <= 0 or max_height <= 0:
        raise ValueError("PDF preview dimensions must be positive")


def _plan_open_page(
    page: Any,
    page_index: int,
    max_width: int,
    max_height: int,
) -> _PdfPageRenderPlan:
    width_pt, height_pt = (float(value) for value in page.get_size())
    if (
        not math.isfinite(width_pt)
        or not math.isfinite(height_pt)
        or width_pt <= 0.0
        or height_pt <= 0.0
    ):
        raise ValueError(f"invalid PDF page dimensions: {width_pt}×{height_pt}")
    try:
        scale = min(max_width / width_pt, max_height / height_pt)
    except OverflowError as error:
        raise ValueError("PDF preview dimensions are too large") from error
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"invalid PDF preview scale: {scale}")
    width = max(1, math.ceil(width_pt * scale))
    height = max(1, math.ceil(height_pt * scale))
    cropbox = tuple(float(value) for value in page.get_cropbox(fallback_ok=True))
    if (
        len(cropbox) != 4
        or not all(math.isfinite(value) for value in cropbox)
        or cropbox[2] <= cropbox[0]
        or cropbox[3] <= cropbox[1]
    ):
        raise ValueError(f"invalid PDF CropBox: {cropbox}")
    rotation = int(page.get_rotation()) % 360
    return _PdfPageRenderPlan(
        page_index=page_index,
        scale=scale,
        width=width,
        height=height,
        coords=PageCoords(
            cropbox=cropbox,
            dpi=scale * 72.0,
            rotation=rotation,
        ),
    )


def _render_open_page(page: Any, plan: _PdfPageRenderPlan) -> PILImage:
    # RGB lets ``to_pil()`` view Pdfium's bitmap without the BGR→RGB copy. Keep one owned copy
    # because the bitmap is closed before this method returns; at most two raster-sized buffers
    # overlap. Pdfium's cache limit also bounds decoded source images that are much larger than the
    # admitted output frame.
    bitmap = page.render(
        scale=plan.scale,
        rev_byteorder=True,
        limit_image_cache=True,
    )
    try:
        rendered = bitmap.to_pil()
        return cast(
            "PILImage", rendered.copy() if rendered.mode == "RGB" else rendered.convert("RGB")
        )
    finally:
        bitmap.close()


def _accept_rendered_frame(image: PILImage, plan: _PdfPageRenderPlan) -> PILImage:
    """Return an admitted raster, closing it first when Pdfium exceeded the planned frame."""
    if image.width > plan.width or image.height > plan.height:
        image.close()
        raise RuntimeError(
            "PDF preview exceeded its admitted frame: "
            f"planned {plan.width}×{plan.height}, rendered {image.width}×{image.height}"
        )
    return image


class _PdfDocumentRenderSession:
    """Render bounded pages from one PDF path or acquired byte payload.

    The session deliberately stays private: it is a display-time efficiency primitive, not a new
    PDF API. Every Pdfium operation and teardown remains under :func:`pdfium_lock`; callers must use
    it as a context manager so the document closes deterministically.
    """

    def __init__(self, path: str | Path | bytes) -> None:
        self._input = path if isinstance(path, bytes) else str(Path(path))
        self._document: Any | None = None

    def __enter__(self) -> _PdfDocumentRenderSession:
        import pypdfium2 as pdfium  # type: ignore[import-untyped]

        with pdfium_lock():
            self._document = pdfium.PdfDocument(self._input)
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        # Byte-backed sessions are single-use; release the payload even if an exception traceback
        # retains this session after teardown. Pdfium retains its own reference until close.
        if isinstance(self._input, bytes):
            self._input = b""
        document = self._document
        if document is None:
            return
        self._document = None
        with pdfium_lock():
            document.close()

    def _open_document(self) -> Any:
        document = self._document
        if document is None:
            raise RuntimeError("PDF render session is not open")
        return document

    def plan_page(
        self,
        page_index: int,
        *,
        max_width: int,
        max_height: int,
    ) -> _PdfPageRenderPlan:
        """Plan a page render that fits ``max_width`` × ``max_height`` without allocating it."""
        _validate_page_request(page_index, max_width, max_height)

        document = self._open_document()
        with pdfium_lock():
            page = document[page_index]
            try:
                return _plan_open_page(page, page_index, max_width, max_height)
            finally:
                page.close()

    def render_page(self, plan: _PdfPageRenderPlan) -> PILImage:
        """Execute a previously admitted plan and return one bounded, owned RGB raster."""
        document = self._open_document()
        with pdfium_lock():
            page = document[plan.page_index]
            try:
                image = _render_open_page(page, plan)
            finally:
                page.close()
        return _accept_rendered_frame(image, plan)

    def render_page_if_admitted(
        self,
        page_index: int,
        *,
        max_width: int,
        max_height: int,
        admit: Callable[[_PdfPageRenderPlan], str | None],
    ) -> tuple[_PdfPageRenderPlan, PILImage | None, str | None]:
        """Plan, reserve, and optionally render one page with one page load and lock hold.

        ``admit`` runs under :func:`pdfium_lock` between planning and raster allocation. It must
        remain cheap and return an omission reason when the caller declines the planned frame.
        """
        _validate_page_request(page_index, max_width, max_height)
        document = self._open_document()
        with pdfium_lock():
            if page_index >= len(document):
                raise IndexError(f"PDF page index out of range: {page_index}")
            page = document[page_index]
            try:
                plan = _plan_open_page(page, page_index, max_width, max_height)
                omission_reason = admit(plan)
                if omission_reason is not None:
                    return plan, None, omission_reason
                image = _render_open_page(page, plan)
            finally:
                page.close()
        return plan, _accept_rendered_frame(image, plan), None


def _render_native(pdf_bytes: bytes, scale: float) -> PILImage:
    """Render via the native `pdfium-render` bridge, bound to pypdfium2's OWN libpdfium — same C
    library, so geometry parity is by construction. The native call acquires the shared
    mutex internally; an outer Python lock guard must not be held across it."""
    from chowder._native import pdfium_render_page

    def _call() -> tuple[int, int, bytes]:
        return cast(
            "tuple[int, int, bytes]", pdfium_render_page(libpdfium_path(), pdf_bytes, scale)
        )

    width, height, rgb_bytes = native_pdfium(_call)
    return _PIL.frombytes("RGB", (width, height), rgb_bytes)


def render_page_to_image(
    pdf_bytes: bytes, dpi: float = 144.0, *, session: PageTextSession | None = None
) -> PILImage:
    """Render a single-page PDF to a PIL RGB image at ``dpi``.

    Default 144 DPI (``scale=2.0``) is a reasonable general-purpose
    resolution: legible text for human inspection, enough detail for
    downstream ML consumption. Callers that need a different
    resolution pass ``dpi`` explicitly — layout models trained at 72
    DPI may prefer ``dpi=72.0``; OCR usually benefits from 200-300
    DPI on small fonts.

    Raises ``RuntimeError`` if ``pdf_bytes`` contains != 1 page —
    chowder's vision pipeline only handles single-page PDFs (the
    ``DecomposeStage`` upstream has already split multi-page docs)."""
    scale = dpi / 72.0
    if session is not None:
        # Prefer a render worker (``_render_pool``): rasterization then leaves this process's pdfium
        # lock entirely. Otherwise render from the page the pipeline's shared session already holds.
        from chowder.pdf._render_pool import render_via_pool

        def _held() -> tuple[int, int, bytes]:
            return session.render(scale)

        width, height, rgb_bytes = render_via_pool(pdf_bytes, scale, lambda: native_pdfium(_held))
        return _PIL.frombytes("RGB", (width, height), rgb_bytes)
    return _render_native(pdf_bytes, scale)
