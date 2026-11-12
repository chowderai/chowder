"""``PageTextSession.region_text`` answers from the page's char list with pdfium's own
``GetTextByRect`` rules instead of calling ``FPDFText_GetBoundedText`` under the pdfium lock. This
holds it to pdfium on every test PDF over char-aligned, grid, and degenerate rectangles."""

from __future__ import annotations

import io
import random
from contextlib import closing
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from chowder._native import PageTextSession
from chowder.pdf._pdfium import libpdfium_path, pdfium_lock

DATA = Path(__file__).resolve().parents[1] / "data"


def test_pdfium_rejects_switching_the_bound_library() -> None:
    from chowder._native import pdfium_page_count_bytes

    # A bad PDF still initializes the library, without any model or valid page fixture.
    assert pdfium_page_count_bytes(libpdfium_path(), b"not a PDF") is None
    with pytest.raises(RuntimeError, match=r"already bound.*cannot switch"):
        pdfium_page_count_bytes("/does-not-exist/another-libpdfium", b"not a PDF")
    assert pdfium_page_count_bytes(libpdfium_path(), b"not a PDF") is None


@pytest.mark.parametrize(
    "operation",
    [
        "region_text",
        "region_texts",
        "frame",
        "stats",
        "image_rects",
        "text_tokens",
        "render",
    ],
)
def test_closed_session_reads_raise(operation: str) -> None:
    doc = pdfium.PdfDocument.new()
    page = doc.new_page(100, 100)
    buffer = io.BytesIO()
    try:
        doc.save(buffer)
    finally:
        page.close()
        doc.close()
    session = PageTextSession(libpdfium_path(), buffer.getvalue())
    session.close()
    session.close()  # Cleanup is idempotent; reads are not successful empty results.
    args = {
        "region_text": (0.0, 0.0, 100.0, 100.0),
        "region_texts": ([(0.0, 0.0, 100.0, 100.0)],),
        "text_tokens": (72.0,),
        "render": (1.0,),
    }.get(operation, ())
    with pytest.raises(RuntimeError, match="PageTextSession is closed"):
        getattr(session, operation)(*args)


def _single_pages(path: Path, limit: int = 3) -> list[bytes]:
    pages = []
    with pdfium_lock(), closing(pdfium.PdfDocument(str(path))) as doc:
        for index in range(min(len(doc), limit)):
            with closing(pdfium.PdfDocument.new()) as single:
                single.import_pages(doc, [index])
                buffer = io.BytesIO()
                single.save(buffer)
                pages.append(buffer.getvalue())
    return pages


def _rects(session: PageTextSession) -> list[tuple[float, float, float, float]]:
    (cl, cb, cr, ct), _rotation = session.frame()
    tokens, _w, _h = session.text_tokens(72.0)
    rng = random.Random(7)
    rects: list[tuple[float, float, float, float]] = []
    # Char-aligned rectangles, alone and merged into runs, plus slight shrinks and grows: the
    # touching-edge and sub-point cases the intersection rule decides.
    boxes = [t.bbox for t in tokens]
    for bbox in boxes[:: max(1, len(boxes) // 40)]:
        l, t, r, b = bbox
        rects.append((cl + l, ct - b, cl + r, ct - t))
        rects.append((cl + l + 0.25, ct - b + 0.25, cl + r - 0.25, ct - t - 0.25))
        rects.append((cl + l - 1.0, ct - b - 1.0, cl + r + 1.0, ct - t + 1.0))
    for _ in range(30):
        if len(boxes) < 2:
            break
        i, j = sorted(rng.sample(range(len(boxes)), 2))
        run = boxes[i : j + 1]
        rects.append(
            (
                cl + min(x[0] for x in run),
                ct - max(x[3] for x in run),
                cl + max(x[2] for x in run),
                ct - min(x[1] for x in run),
            )
        )
    # A coarse grid, the whole page, an empty rect, and an inverted rect (pdfium normalizes).
    cols, rows = 4, 6
    for i in range(cols):
        for j in range(rows):
            l = cl + (cr - cl) * i / cols
            r = cl + (cr - cl) * (i + 1) / cols
            b = cb + (ct - cb) * j / rows
            t = cb + (ct - cb) * (j + 1) / rows
            rects.append((l, b, r, t))
    rects.append((cl, cb, cr, ct))
    rects.append((cl + 10.0, cb + 10.0, cl + 10.0, cb + 10.0))
    rects.append((cr, ct, cl, cb))
    return rects


@pytest.mark.parametrize("pdf", sorted(DATA.glob("*.pdf")), ids=lambda p: p.name)
def test_region_text_matches_pdfium(pdf: Path) -> None:
    for page_bytes in _single_pages(pdf):
        session = PageTextSession(libpdfium_path(), page_bytes)
        try:
            rects = _rects(session)
            ours = session.region_texts(rects)
            # The reference belongs in tests, not a second shipped Chowder execution path.
            with (
                pdfium_lock(),
                closing(pdfium.PdfDocument(page_bytes)) as doc,
                closing(doc[0]) as page,
                closing(page.get_textpage()) as text,
            ):
                theirs = [text.get_text_bounded(*rect) for rect in rects]
            assert ours == theirs
            assert [session.region_text(*rect) for rect in rects[:20]] == theirs[:20]
        finally:
            session.close()
