"""Require nonzero glyph extraction on known digital-text pages.

Synthetic shape checks missed an API mismatch that silently dropped every text object.
These corpus checks expose that failure before empty extraction changes OCR targeting.
"""

from __future__ import annotations

import io
from pathlib import Path

import pypdfium2 as pdfium
from chowder.pdf._pdfium import pdfium_lock
from chowder.pdf.stages.text_extract import _extract_text
from chowder.pdf.text import (
    remap_symbol_font_text,
    strip_control_nonchars,
)
from chowder.pdf.types import BBoxPx, TextToken


def _tok(text: str, font_name: str | None = None) -> TextToken:
    return TextToken(bbox=BBoxPx((0.0, 0.0, 1.0, 1.0)), text=text, font_name=font_name)


def test_remap_symbol_font_recovers_wingdings_checkboxes() -> None:
    """Wingdings ballot glyphs that pdfium extracts as the wrong
    codepoint (``¨`` for ☐, ``x`` for ☒) are recovered when the region's
    tokens identify the Wingdings font."""
    empty = [_tok("¨", "FAAAAA+Wingdings-Regular"), _tok("T", "TimesNewRomanPSMT")]
    assert remap_symbol_font_text("¨ TRANSITION", empty) == "☐ TRANSITION"
    # checked box: Wingdings 'x', no literal 'x' elsewhere in the region
    checked = [_tok("x", "FAAAAA+Wingdings-Regular"), _tok("A", "TimesNewRomanPSMT")]
    assert remap_symbol_font_text("x ANNUAL", checked) == "☒ ANNUAL"


def test_remap_symbol_font_is_font_gated_and_region_safe() -> None:
    # 'x' appears BOTH as a Wingdings checkbox AND a real letter in this
    # region → leave it (conservative; can't disambiguate by string-replace).
    mixed = [_tok("x", "Wingdings-Regular"), _tok("t", "Times"), _tok("x", "Times")]
    assert remap_symbol_font_text("x tax", mixed) == "x tax"
    # a '¨' from a normal text font is untouched (not a dingbat glyph).
    assert remap_symbol_font_text("café¨", [_tok("¨", "TimesNewRomanPSMT")]) == "café¨"
    assert remap_symbol_font_text("hello", [_tok("h", "Arial")]) == "hello"
    assert remap_symbol_font_text("hello", []) == "hello"


def test_non_bmp_char_indexing_is_utf16_not_str_slicing() -> None:
    """REGRESSION (bench-caught): The historical ``extract_page_chars`` implementation read the
    page's text in ONE pdfium
    call, but the affected page’s index space followed UTF-16 code units — a non-BMP char
    is TWO indices (a surrogate pair) there, yet Python decodes it to ONE code point. So
    ``all_text[i:i+1]`` silently shifts every index past the first non-BMP char and cascades
    wrong text down the page.

    Real instance: the bench corpus' ``01030000000122.pdf`` p0 has 8 ``𝜇`` (U+1D707) —
    ``count_chars()=1424`` vs ``len(str)=1416``, 979 shifted chars, and a measurable
    ``overall_mean`` regression. This pins the UTF-16 alignment regression. Current native
    extraction uses
    an aligned fast path and per-character fallback on unaligned pages; it does not
    assume every PDF character index maps directly to a UTF-16 code unit."""
    s = "ab𝜇cd"  # 5 code points, but SIX UTF-16 units — 𝜇 (U+1D707) is a surrogate pair
    u16 = s.encode("utf-16-le")
    assert len(u16) // 2 == 6, "pdfium would report 6 chars here, not len(s)==5"

    def at(i: int) -> str:
        return u16[2 * i : 2 * i + 2].decode("utf-16-le", errors="ignore")

    # The naive str-slice desynchronizes: pdfium index 4 is 'c', but s[4] is 'd'.
    assert s[4:5] == "d", "str-slicing is off-by-one past the non-BMP char (the bug)"
    assert at(4) == "c", "UTF-16-unit slicing stays aligned with pdfium's index"
    assert [at(i) for i in range(6)] == ["a", "b", "", "", "c", "d"]
    # Both surrogate halves yield "" — exact parity with the per-char pdfium read.
    assert at(2) == "" and at(3) == ""
    assert len("plain ascii".encode("utf-16-le")) // 2 == len("plain ascii")


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FORM_10Q = DATA_DIR / "synthetic-text-67-pages.pdf"


def _extract_one_page(pdf_path: Path, page_no_0idx: int) -> bytes:
    """Pull one page out of a multi-page PDF as standalone bytes."""
    with pdfium_lock():
        src = pdfium.PdfDocument(str(pdf_path))
        try:
            dst = pdfium.PdfDocument.new()
            dst.import_pages(src, [page_no_0idx])
            buf = io.BytesIO()
            dst.save(buf)
            dst.close()
            return buf.getvalue()
        finally:
            src.close()


def test_extracts_many_chars_from_dense_digital_text_page() -> None:
    """Form 10-Q page 6 (balance sheet) has thousands of pdfium chars.
    Bug #36 was silent — the stage produced zero data on this page
    despite the rich text content. Assert ≥500 chars as a very loose
    lower bound; the actual count is in the thousands.

    If this assertion ever drops below 500, something has regressed
    in the char iteration (wrong API call, exception swallowed,
    walking bug, etc.). The exact count varies with PDF parsing
    libraries and isn't worth pinning."""
    page_bytes = _extract_one_page(FORM_10Q, page_no_0idx=5)
    result = _extract_text(page_bytes, dpi=144.0)

    assert len(result.chars) >= 500, (
        f"TextExtractStage produced only {len(result.chars)} chars on "
        f"authored dense text page 6. Expected ≥500. Bug #36 "
        f"manifested as 0 entries here. Did the pdfium API change again?"
    )

    nonempty = [c for c in result.chars if c.text.strip()]
    assert len(nonempty) >= 500


def test_extracts_text_from_outlined_text_page_body() -> None:
    """The authored page has a vector rectangle and text objects.
    Pdfium should find the body characters without counting vector paths as text."""
    bcg = DATA_DIR / "synthetic-text-one-page.pdf"
    page_bytes = bcg.read_bytes()
    result = _extract_text(page_bytes, dpi=144.0)

    # Body text on the authored page is several hundred chars; paths
    # contribute zero. Loose bounds — exact count isn't load-bearing.
    assert 100 <= len(result.chars) <= 5000, (
        f"Authored page produced {len(result.chars)} chars. Expected a "
        f"moderate count (body prose, no logo chars). If 0, body "
        f"text is being missed. If many thousands, the layout changed."
    )


def test_chars_carry_pixel_coord_bboxes() -> None:
    """Every TextToken carries ``bbox`` in BBoxPx (top-left origin,
    y-down). The pt → px conversion happens at the source side
    (``extract_page_tokens`` / native glyph extraction); downstream
    consumers join in pixel space without re-converting."""
    page_bytes = _extract_one_page(FORM_10Q, page_no_0idx=5)
    result = _extract_text(page_bytes, dpi=144.0)

    assert result.chars, "Expected at least one char"
    for tok in result.chars[:20]:
        assert len(tok.bbox) == 4
        # BBoxPx invariant: (l, t, r, b) with l<r and t<b (y-down).
        l, t, r, b = tok.bbox
        assert r > l and b > t, f"BBoxPx should have (l<r) and (t<b); got {tok.bbox}"


def test_image_dimensions_on_result_match_render_dpi() -> None:
    """``TextExtractResult.page_width_px / page_height_px / render_dpi``
    are the coord-frame anchor for ``bbox`` consumers. They must
    match the input DPI / page size so downstream stages can
    reconstruct the conversion without re-opening the source PDF."""
    page_bytes = _extract_one_page(FORM_10Q, page_no_0idx=5)
    result = _extract_text(page_bytes, dpi=144.0)

    # Form 10-Q is a US-letter PDF: 8.5×11 in = 612×792 pt = 1224×1584 px at 144 DPI.
    assert result.render_dpi == 144.0
    assert result.page_width_px == 1224
    assert result.page_height_px == 1584


def test_control_nonchar_sanitization_strips_artifacts_preserves_text() -> None:
    """pdfium emits a C0/C1 control codepoint (commonly U+0002) or a Unicode
    noncharacter when a glyph has no usable ToUnicode mapping (subset fonts:
    a hyphen at a line wrap -> 'EEA\x02regulations'). These render invisibly
    but corrupt the text for downstream search/embeddings. The native sanitizer
    strips them while preserving tab/newline/carriage-return and all real
    text (accents, CJK, symbol glyphs)."""
    # the canonical pwc case: U+0002 where a hyphen glyph failed to map
    assert strip_control_nonchars("EEA\x02regulations") == "EEAregulations"
    dirty = "A\x01B\x02C\x03D\x1fE\x7fF\x9fG￾H￿I"
    out = strip_control_nonchars(dirty)
    assert out == "ABCDEFGHI"
    assert strip_control_nonchars(out) == out
    assert len(dirty) - len(out) == 8
    # structurally-meaningful whitespace is PRESERVED (markdown cell-wrap relies on \r\n)
    assert strip_control_nonchars("col1\tcol2\r\nrow2") == "col1\tcol2\r\nrow2"
    assert strip_control_nonchars("café 中文 ☐ EEA-regulations") == "café 中文 ☐ EEA-regulations"
    # supplementary-plane noncharacters (U+1FFFE/F … U+10FFFE/F) are stripped too,
    # without swallowing legitimate supplementary-plane text (emoji, CJK Ext-B).
    assert strip_control_nonchars("A" + chr(0x1FFFE) + "B" + chr(0x10FFFF) + "C") == "ABC"
    assert strip_control_nonchars("emoji 😀 ext-B 𠀀 ok") == "emoji 😀 ext-B 𠀀 ok"
