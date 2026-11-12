"""Tests for the native ``pdfium-render`` page-render bridge.

``render_page_to_image`` returns a PIL RGB image through
``chowder._native.pdfium_render_page``, bound to pypdfium2’s libpdfium.
Tests check shape, nonblank content and identical repeated pixels on each
platform, without a cross-platform golden pixel hash. Bitmap tests check
page geometry; the opendataloader bench evaluates end-to-end render quality.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pytest
from chowder.pdf.rendering import render_page_to_image

from tests._pdf_corpus import corpus_pdf, requires_pdf_corpus

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_PDFS = sorted(p for p in _DATA_DIR.iterdir() if p.suffix.lower() == ".pdf")


def _first_page_bytes(pdf_path: Path) -> bytes:
    src = pdfium.PdfDocument(str(pdf_path))
    try:
        dst = pdfium.PdfDocument.new()
        dst.import_pages(src, [0])
        buf = io.BytesIO()
        dst.save(buf)
        return buf.getvalue()
    finally:
        src.close()


_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "pdfium.json").read_text())


@pytest.mark.parametrize("pdf_path", _PDFS, ids=lambda p: p.stem[:24])
def test_native_render_is_shaped_content_and_deterministic(pdf_path: Path) -> None:
    """The native ``pdfium-render`` bridge renders page 0 to the expected shape, produces actual
    content (not a blank fill), and is deterministic (identical bytes on a re-render).

    Platform-stable by design: it asserts render invariants, not a byte-exact pixel hash.
    ``pdfium-render`` binds a platform-specific ``libpdfium`` build, so Linux rasterizes
    sub-pixel-differently than macOS; a frozen sha256 is a false red off the freeze platform. Render
    quality is guarded end-to-end by the
    opendataloader bench; page geometry by ``test_bitmap_rects_match_the_frozen_reference`` (bbox
    coords are platform-stable). The shape here still comes from the golden (dims depend on page
    size + DPI, not rasterization).
    """
    pdf_bytes = _first_page_bytes(pdf_path)
    arr = np.asarray(render_page_to_image(pdf_bytes, dpi=144.0))
    assert list(arr.shape) == _GOLDENS[pdf_path.stem]["render"]["shape"]
    assert np.unique(arr).size > 1, "rendered a blank/solid image — the page didn't rasterize"
    again = np.asarray(render_page_to_image(pdf_bytes, dpi=144.0))
    assert np.array_equal(arr, again), "render is non-deterministic for identical input"


@pytest.mark.parametrize("pdf_path", _PDFS, ids=lambda p: p.stem[:24])
def test_bitmap_rects_match_the_frozen_reference(pdf_path: Path) -> None:
    """The native image-object walk (form matrices composed) yields the same `BitmapRects` the
    Python `_pageobjects.py` walker did — including the nested-form fixture."""
    from chowder.pdf.stages.bitmap_rects import _extract_bitmap_rects

    got = _extract_bitmap_rects(_first_page_bytes(pdf_path), dpi=144.0)
    want = _GOLDENS[pdf_path.stem]["bitmap_rects"]
    assert got.page_width_px == want["page_width_px"]
    assert got.page_height_px == want["page_height_px"]
    assert got.render_dpi == want["render_dpi"]
    assert [[list(r.bbox_pt), list(r.bbox_px)] for r in got.rects] == want["rects"]


def test_every_fixture_is_covered_by_a_golden() -> None:
    assert set(_GOLDENS) == {p.stem for p in _PDFS}


@pytest.mark.parametrize("pdf_path", _PDFS, ids=lambda p: p.stem[:24])
def test_native_page_chars_are_well_formed(pdf_path: Path) -> None:
    """The native char walk yields well-formed geometry-bearing `TextToken`s on real pages and
    never emits a control codepoint or Unicode noncharacter.

    Empty text is valid only for a glyph whose unsafe text was sanitized away. Its bbox must remain
    non-degenerate: preserving that geometry is what prevents undecodable hyphens and similar
    glyphs from changing FAST word/line segmentation.

    Frozen character goldens and the corpus benchmark cover exact parity; this is the in-repo
    shape-and-count guard."""
    from chowder.pdf.text import extract_page_tokens, strip_control_nonchars

    page_bytes = _first_page_bytes(pdf_path)
    toks, _, _ = extract_page_tokens(page_bytes, 144.0)

    assert toks, f"no chars extracted for {pdf_path.name}"
    for i, t in enumerate(toks):
        assert strip_control_nonchars(t.text) == t.text, (
            f"{pdf_path.name} char#{i}: control/noncharacter {t.text!r} reached a token"
        )
        assert t.bbox[2] >= t.bbox[0] and t.bbox[3] >= t.bbox[1], f"{pdf_path.name} char#{i}: bbox"
        if t.text:
            assert not t.sanitized, f"{pdf_path.name} char#{i}: readable token marked sanitized"
            assert t.text.strip(), f"{pdf_path.name} char#{i}: whitespace-only text survived"
        else:
            assert t.sanitized, f"{pdf_path.name} char#{i}: empty token lacks sanitized marker"
            assert t.bbox[2] > t.bbox[0] and t.bbox[3] > t.bbox[1], (
                f"{pdf_path.name} char#{i}: sanitized placeholder has a degenerate tight bbox"
            )
            assert t.bbox_loose is not None
            assert t.bbox_loose[2] > t.bbox_loose[0] and t.bbox_loose[3] > t.bbox_loose[1], (
                f"{pdf_path.name} char#{i}: sanitized placeholder has a degenerate loose bbox"
            )


def test_python_and_rust_sanitizers_match_for_every_unicode_scalar() -> None:
    """The shared production sanitizer matches the former Python regex on every Unicode scalar.

    Keep the old implementation here as an independent oracle, rather than comparing two aliases
    of the same native function after region and OCR cleanup have been consolidated.
    """
    import re

    from chowder._native import pdfium_sanitize_text

    plane_ends = "".join(
        chr(plane * 0x10000 + suffix) for plane in range(1, 17) for suffix in (0xFFFE, 0xFFFF)
    )
    former_regex = re.compile(
        "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufdd0-\ufdef\ufffe\uffff" + plane_ends + "]"
    )

    scalars = "".join(chr(cp) for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF)
    assert pdfium_sanitize_text(scalars) == former_regex.sub("", scalars)

    # Pin the intentional edges explicitly so a parity-preserving mistake remains visible.
    sample = "\x00\t\n\r\x1f\x7f\x9f\ufdd0\ufffe\U0001fffe🙂\U0010fffd"
    assert pdfium_sanitize_text(sample) == "\t\n\r🙂\U0010fffd"


@requires_pdf_corpus("History of Recommendation Systems at Amazon.pdf")
def test_sanitized_recsys_glyphs_keep_geometry_on_the_single_extraction_path() -> None:
    """The real U+0002 glyphs that exposed the regression become empty-text geometry tokens.

    Dropping these 16 records made FAST see 2365 chars while HYBRID saw 2381 and caused analogous
    undecodable hyphens in the benchmark to split ``Riyadh``, ``PartyList`` and ``EcoCircle's``.
    The count and placeholder boxes make geometry retention an in-repo release gate.
    """
    from chowder.pdf.text import extract_page_tokens, open_page_text

    path = corpus_pdf("History of Recommendation Systems at Amazon.pdf")
    page_bytes = _first_page_bytes(path)
    hybrid, width, height = extract_page_tokens(page_bytes, 144.0)
    ctx = open_page_text(page_bytes, 144.0)
    try:
        held_tokens, held_width, held_height = extract_page_tokens(
            page_bytes, 144.0, session=ctx.session
        )
        assert (held_tokens, held_width, held_height) == (hybrid, width, height)
    finally:
        ctx.close()
    assert width > 0 and height > 0
    assert len(hybrid) == 2381
    placeholders = [token for token in hybrid if token.sanitized]
    assert len(placeholders) == 16
    assert all(token.text == "" for token in placeholders)
    assert all(
        token.bbox[2] > token.bbox[0]
        and token.bbox[3] > token.bbox[1]
        and token.bbox_loose is not None
        and token.bbox_loose[2] > token.bbox_loose[0]
        and token.bbox_loose[3] > token.bbox_loose[1]
        for token in placeholders
    )


def test_fast_and_hybrid_share_one_char_extraction_implementation() -> None:
    """Prevent the filters and coordinate projections from becoming independent again."""
    import inspect

    import chowder._native as native
    from chowder.pdf import text
    from chowder.pdf.stages import fast_parse

    fast_source = inspect.getsource(fast_parse._extract_content_blocks)
    assert "extract_page_tokens(" in fast_source
    assert not hasattr(text, "extract_page_chars_from_bytes")
    assert not hasattr(native, "pdfium_page_chars")


def test_incompatible_bind_says_how_to_fix_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing-symbol binding failure must produce an actionable dependency
    diagnostic with the qualified version, rather than only a raw symbol error.
    Binding failures can indicate an unavailable library or an incompatible ABI."""
    page_bytes = _first_page_bytes(_PDFS[0])

    def _boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("pdfium: bind_to_library /x/libpdfium.dylib: symbol not found")

    monkeypatch.setattr("chowder._native.pdfium_render_page", _boom)

    with pytest.raises(RuntimeError, match=r"pypdfium2==5\.13\.0"):
        render_page_to_image(page_bytes, dpi=144.0)


def test_a_real_native_error_is_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a bind failure is reinterpreted — any other RuntimeError propagates untouched."""

    def _boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("pdfium: page 0 is encrypted")

    monkeypatch.setattr("chowder._native.pdfium_render_page", _boom)

    with pytest.raises(RuntimeError, match="encrypted"):
        render_page_to_image(_first_page_bytes(_PDFS[0]), dpi=144.0)


def test_bytes_first_pdfium_reads_hold_the_python_lock() -> None:
    """pdfium is not thread-safe. Two rules, both structural:

    - a native bridge call site must NOT wrap the call in ``pdfium_lock()``: the bridge takes the
      pdfium lock inside its GIL-released section and drops it before reattaching the GIL, and a
      Python-side wrapper kept the lock held through the GIL reacquire — measured on a 552-page
      corpus, that doubled the lock's held time (53 ms per page render held vs 8-30 ms of work);
    - a pypdfium2 call site (display code) MUST hold ``pdfium_lock()``, because pypdfium2 has no
      lock of its own and once raced the bridge (a segfault on the 200-PDF bench).

    Asserted on the source, because a lock-ordering bug has no cheap runtime probe.
    """
    import ast
    import inspect
    import textwrap

    from chowder.pdf import coords, rendering, text

    def holds_lock(obj: object) -> bool:
        """True when the source has a ``with pdfium_lock():`` statement (comments and docstrings
        that merely mention the name do not count)."""
        tree = ast.parse(textwrap.dedent(inspect.getsource(obj)))  # type: ignore[arg-type]
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    call = item.context_expr
                    if (
                        isinstance(call, ast.Call)
                        and getattr(call.func, "id", None) == "pdfium_lock"
                    ):
                        return True
        return False

    for fn in (coords.page_coords_from_bytes, text.extract_page_tokens, rendering._render_native):
        assert not holds_lock(fn), (
            f"{fn.__qualname__} calls the native pdfium bridge and must not hold pdfium_lock() "
            "around it — the bridge locks inside its GIL-released section"
        )
    assert holds_lock(rendering._PdfDocumentRenderSession), (
        "the pypdfium2 display session must hold pdfium_lock() around every pypdfium2 call"
    )
