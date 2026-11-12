"""Regression guard for the native `ocr_page` (the folded OCR engine, `src/pdf/models/ocr_page.rs`).

This asserts the native fold's current contract: it detects text (non-zero
count), returns boxes in reading order, keeps them inside the frame, and survives the downscale path
(the large-scanned-page case, where the float32 scale-back is non-trivial).
"""

from __future__ import annotations

import pytest
from chowder._native import ocr_page
from chowder.pdf.model_download import (
    OCR_DETECTOR,
    OCR_DICTIONARY,
    OCR_RECOGNIZER,
    ensure_model,
)
from PIL import Image, ImageDraw


def _text_image(lines: list[str], w: int, h: int) -> Image.Image:
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 12
    for line in lines:
        draw.text((14, y), line, fill=(0, 0, 0))
        y += max(1, h // (len(lines) + 1))
    return img


@pytest.fixture(scope="module")
def paths() -> tuple[str, str, str]:
    return (
        str(ensure_model(OCR_DETECTOR)),
        str(ensure_model(OCR_RECOGNIZER)),
        str(ensure_model(OCR_DICTIONARY)),
    )


def _run(paths: tuple[str, str, str], img: Image.Image) -> list:
    det, rec, keys = paths
    w, h = img.size
    return ocr_page(det, rec, keys, img.convert("RGB").tobytes(), w, h)


def test_detects_text_nonzero(paths: tuple[str, str, str]) -> None:
    # A stage that produces zero passes shape-only tests — assert a real count on rich input.
    out = _run(paths, _text_image(["Hello World", "second line here", "and a third"], 480, 340))
    assert len(out) >= 2


def test_boxes_inside_frame(paths: tuple[str, str, str]) -> None:
    w, h = 480, 340
    out = _run(paths, _text_image(["Alpha Beta", "Gamma Delta", "Epsilon"], w, h))
    assert out
    for (left, top, right, bottom), _text, score in out:
        assert 0.0 <= left < right <= float(w)
        assert 0.0 <= top < bottom <= float(h)
        assert 0.0 <= score <= 1.0


def test_reading_order_top_to_bottom(paths: tuple[str, str, str]) -> None:
    # sort_boxes groups by y then orders by x; on clearly separated lines the box tops must be
    # non-decreasing across the returned sequence.
    out = _run(paths, _text_image(["Line one AAAA", "Line two BBBB", "Line three CCCC"], 520, 360))
    assert len(out) >= 2
    tops = [top for (_l, top, _r, _b), _t, _s in out]
    assert tops == sorted(tops), f"not in reading order: {tops}"


def test_downscale_path_detects(paths: tuple[str, str, str]) -> None:
    # Scale a detectable image past max_side=2000 so resize_bounds downscales it (ratio != 1) — the
    # float32 scale-back path the large scanned bench pages hit.
    base = _text_image(["Hello World", "The quick brown fox", "jumps over"], 480, 320)
    img = base.resize((480 * 5, 320 * 5), Image.Resampling.LANCZOS)
    out = _run(paths, img)
    assert len(out) >= 1
    w, h = img.size
    for (left, top, right, bottom), _text, _score in out:
        assert 0.0 <= left < right <= float(w)
        assert 0.0 <= top < bottom <= float(h)
