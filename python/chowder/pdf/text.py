"""Pdfium textpage-layer primitives — shared infrastructure across
the HYBRID pipeline.

Wraps pdfium's textpage (``page.get_textpage()``), the logical-text
view that handles reading-order reconstruction, kerning, and
stroke-twin dedup. Used by every stage that needs to read text out
of a PDF page:

  - ``TextExtractStage`` — per-page char extraction (every char on
    the page in render-pixel coords).
  - ``AssemblyStage`` — text-block content extraction via region
    query; lossless invariant via per-char centroid assignment.
  - ``src/pdf/table/pipeline.rs`` — table-cell content extraction +
    row-clustering for the table-grid algorithm.

Provides five primitives:

  - ``open_page_text(pdf_bytes, dpi)`` — open a native ``PageTextSession`` over the page and bundle
    the conversion params (CropBox, scale, page height) so callers don't re-derive them at every
    call site.
  - ``extract_page_tokens(pdf_bytes, dpi)`` — enumerate retained geometry-bearing glyphs on the
    page and return ``TextToken`` records plus the render-pixel page dimensions.
  - ``readable_text_tokens(tokens)`` — exclude geometry-only sanitized placeholders from OCR
    coverage decisions.
  - ``extract_region_text(ctx, region_bbox)`` — query pdfium's region
    text-extraction over an image-coords bbox. The "give me the text
    in this rectangle" primitive — pdfium handles char ordering,
    inter-word spacing, and stroke-twin dedup internally.
  - ``detect_text_lines(chars, table_offset, table_bbox)`` —
    cluster pdfium chars into visible text lines (used by the
    table-grid algorithm for row construction).

See ``src/pdf/assembly/mod.rs`` and ``src/pdf/table/mod.rs``
for how these compose with the rest of the pipeline.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from chowder._native import PageTextSession, pdfium_sanitize_text
from chowder._native import detect_text_lines as detect_text_lines_native
from chowder._native import remap_symbol_font_text as remap_symbol_font_text
from chowder.pdf._pdfium import libpdfium_path, native_pdfium
from chowder.pdf.coords import PageCoords, page_coords_from_frame, px_to_pt
from chowder.pdf.types import BBoxPx, OCRSpan, TextLine, TextToken

strip_control_nonchars = pdfium_sanitize_text


def readable_text_tokens(tokens: Iterable[TextToken]) -> tuple[TextToken, ...]:
    """Return tokens that carry readable pdfium text rather than geometry-only placeholders.

    Sanitized placeholders remain in the canonical token population for segmentation and lossless
    accounting, but cannot suppress OCR rescue for undecodable text.
    """
    return tuple(token for token in tokens if not token.sanitized)


def project_ocr_spans_to_tokens(
    spans: list[OCRSpan] | tuple[OCRSpan, ...],
    crop_origin_px: tuple[float, float],
) -> list[TextToken]:
    """Project OCR spans (span-granular text + bbox) into the same
    ``TextToken`` carrier the table-grid pipeline already consumes.

    The OCR-fallback table path produces tokens at span granularity
    (one token = one OCR-detected line) rather than per-char. The
    table-grid pipeline operates on token bboxes, not content, so
    coarser granularity flows through unchanged. ``bbox_loose`` is
    left ``None`` because OCR spans have no font-cell concept.

    Args:
      spans: OCR result spans in CROP image coords (top-left origin).
      crop_origin_px: (x, y) of the crop's top-left in PAGE coords.
        Span bboxes are translated by this offset so the resulting
        tokens live in the PAGE-pixel coord system, identical to
        ``extract_page_tokens``'s output.
    """
    ox, oy = crop_origin_px
    return [
        TextToken(
            bbox=BBoxPx((sp.bbox[0] + ox, sp.bbox[1] + oy, sp.bbox[2] + ox, sp.bbox[3] + oy)),
            text=sp.text,
            bbox_loose=None,
        )
        for sp in spans
    ]


@dataclass(frozen=True, slots=True)
class PageTextCtx:
    """A page held open for repeated region-text queries, plus its coord-conversion params.

    Construct once per page (via ``open_page_text``); pass to ``extract_region_text``. Holds a
    native ``PageTextSession`` (the pdfium document, kept open across region queries) rather than a
    pypdfium2 textpage — there is no pypdfium2 object here any more. The caller must ``close()`` it
    when done (a generator ``finally``), which releases the native document deterministically;
    ``session``'s own ``Drop`` is a backstop.

    ``coords`` carries the (DPI, CropBox, rotation) triple needed to convert between ``BBoxPx`` and
    ``BBoxPt`` — see ``chowder.pdf.coords``. ``pdf_bytes`` retains the source bytes; current token
    extraction call sites use
    the held session rather than reopening those bytes."""

    session: PageTextSession
    coords: PageCoords
    pdf_bytes: bytes

    def close(self) -> None:
        """Release the native document. Idempotent."""
        self.session.close()


def open_page_text(
    pdf_bytes: bytes, dpi: float, *, session: PageTextSession | None = None
) -> PageTextCtx:
    """Open a page-text session over ``pdf_bytes`` and capture the coord-system context.

    Bytes-first: the native ``PageTextSession`` opens the single-page document and holds it for
    repeated ``region_text`` queries; ``coords`` comes from the held session frame via
    ``page_coords_from_frame``.
    The caller must ``ctx.close()`` when done (typically a generator ``finally``)."""
    if session is None:
        session = PageTextSession(libpdfium_path(), pdf_bytes)
    # Take ownership of the shared page session; this context closes it at last use.
    # Read coordinates from its held page to avoid another document load.
    cropbox, rotation = session.frame()
    return PageTextCtx(
        session=session,
        coords=page_coords_from_frame(cropbox, rotation, dpi),
        pdf_bytes=pdf_bytes,
    )


def extract_region_text(
    ctx: PageTextCtx,
    region_bbox: BBoxPx,
    *,
    chars: list[TextToken] | None = None,
) -> str:
    """Pull clean text within ``region_bbox`` using pdfium's region query. Pdfium handles char
    ordering and inter-word spacing internally — the "give me the text in this rectangle" primitive
    we trust for region content extraction (table cells, layout-region text blocks, etc.).

    Converts the input ``BBoxPx`` to pdfium-native ``BBoxPt`` via ``px_to_pt`` so pdfium's query API
    gets the system it expects, then calls the native session's ``region_text`` (which takes the
    pdfium lock for its own call only and releases it before returning). That per-call locking is
    what lets ``AssemblyStage`` run TATR inference / table OCR — tens of seconds of ONNX per
    document — with NO pdfium lock held between region queries, exactly as the old leaf-locked
    ``get_text_bounded`` did.

    When ``chars`` (the per-char tokens backing this region) are passed, symbol-font
    (Wingdings/dingbat) glyphs that pdfium extracted as the wrong codepoint — ``¨``/``x`` for ☐/☒ —
    are recovered to their Unicode equivalents via ``remap_symbol_font_text`` (font-gated, so real
    letters are never touched). pdfium's region query returns a flat string with no per-char font,
    hence the separate ``chars``."""
    pdf_l, pdf_b, pdf_r, pdf_t = px_to_pt(region_bbox, ctx.coords)
    text = ctx.session.region_text(pdf_l, pdf_b, pdf_r, pdf_t)
    # Drop control chars / Unicode noncharacters pdfium emits for glyphs with no usable ToUnicode
    # mapping (see ``strip_control_nonchars``) — they render invisibly but corrupt the text for
    # downstream search/embeddings. The page-token path retains their glyph geometry with sanitized
    # empty text; region output has no geometry carrier, so it simply strips them here.
    text = strip_control_nonchars(text).strip()
    if chars:
        text = remap_symbol_font_text(text, chars)
    return text


def extract_region_texts(
    ctx: PageTextCtx,
    regions: Sequence[tuple[BBoxPx, list[TextToken] | None]],
) -> list[str]:
    """``extract_region_text`` for many regions in ONE native call: one pdfium-lock acquisition
    and one GIL release for the whole batch instead of one per region. Returns the same strings
    ``extract_region_text`` would return for each ``(bbox, chars)`` pair, in order — the native
    ``region_texts`` runs the same bounded query against the same cached textpage, and the
    per-region sanitize / symbol-font remap below is the same code.

    Use it wherever a loop would otherwise query region after region (table cells, text lines):
    measured on an 81-page text-native subset, those two loops were ~5600 of ~6300 queries per
    parse and each query spent about three times longer waiting for the lock and the GIL than in
    pdfium itself."""
    if not regions:
        return []
    rects = [px_to_pt(bbox, ctx.coords) for bbox, _ in regions]
    raw = ctx.session.region_texts(rects)
    out: list[str] = []
    for text, (_, chars) in zip(raw, regions, strict=True):
        text = strip_control_nonchars(text).strip()
        if chars:
            text = remap_symbol_font_text(text, chars)
        out.append(text)
    return out


def extract_page_tokens(
    pdf_bytes: bytes, dpi: float, *, session: PageTextSession | None = None
) -> tuple[list[TextToken], int, int]:
    """Page 0's geometry-bearing glyphs in render pixels, plus the rendered page size.

    One native call and one pdfium open produce the coordinate frame, char walk, sanitized text,
    and pt→px projection. Whitespace-only records are omitted. Unsafe control/noncharacter text on
    any other glyph is removed without dropping the record; those records carry ``sanitized=True``
    so segmentation retains their geometry while OCR coverage checks ignore them. This is the
    single extraction path for both byte inputs and already-open page sessions.
    """
    from chowder._native import pdfium_text_tokens

    # With ``session`` the walk runs over the page that session already holds open (no second
    # document load); both paths share the native ``tokens_from`` projection.
    # The bridge locks inside its GIL-released section (see ``chowder.pdf._pdfium``); no Python
    # lock here, which would hold pdfium through the GIL reacquire.
    tokens, page_w_px, page_h_px = native_pdfium(
        lambda: (
            session.text_tokens(dpi)
            if session is not None
            else pdfium_text_tokens(libpdfium_path(), pdf_bytes, dpi)
        )
    )
    return list(tokens), page_w_px, page_h_px


def detect_text_lines(
    page_chars: list[TextToken],
    table_offset: tuple[float, float],
    table_bbox: BBoxPx,
    *,
    line_overlap: float = 0.5,
) -> list[TextLine]:
    """Cluster glyphs into top-to-bottom lines by relative loose-bbox vertical overlap.

    Loose font-cell boxes keep underscores and punctuation with baseline peers; requiring
    ``line_overlap`` of the smaller height avoids merging normally spaced adjacent rows.
    Filtering, returned boxes and token coordinates use tight extents relative to
    ``table_offset``. Loose boxes are only a clustering signal.

    Geometry cannot reliably separate overlapping or rotated text. Wrapped cell content
    forms separate visual lines and needs downstream row aggregation.
    """
    return detect_text_lines_native(page_chars, table_offset, table_bbox, line_overlap=line_overlap)
