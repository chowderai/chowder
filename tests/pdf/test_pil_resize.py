"""Differential: the native `pil_resize_bilinear` is byte-for-byte identical to PIL BILINEAR.

heron and TATR preprocess by resizing the page render with `PIL.Image.resize(..., BILINEAR)`. The
resize now runs in Rust (`src/pdf/models/pil_resize.rs`) so the model stages hold no numpy; this
proves the Rust resampler reproduces Pillow's antialiased fixed-point output exactly (not merely
closely — the `image` crate's `Triangle` filter was close but off by ~1 LSB, which moved the bench
~1e-5).
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
from chowder._native import pil_resize_bilinear
from PIL import Image

# Upscale, downscale, aspect changes, identity, and the real heron (→640²) / TATR (→800×606) shapes.
_CASES = [
    (300, 200, 640, 640),
    (1224, 1584, 640, 640),
    (1086, 822, 800, 606),
    (500, 500, 224, 224),
    (100, 140, 50, 70),
    (640, 640, 640, 640),
    (37, 53, 800, 800),
    (1224, 1584, 800, 606),
    (13, 7, 640, 640),
]


@pytest.mark.parametrize(
    ("rgb", "sw", "sh", "dw", "dh"),
    [
        (b"", 0, 1, 1, 1),
        (b"", 1, 0, 1, 1),
        (b"rgb", 1, 1, 0, 1),
        (b"rgb", 1, 1, 1, 0),
        (b"", 1, 1, 2, 2),
        (b"extra", 1, 1, 1, 1),
        (b"", sys.maxsize, 2, 1, 1),
        (b"rgb", 1, 1, sys.maxsize, 2),
    ],
)
def test_invalid_image_shape_is_rejected_before_resampling(rgb, sw, sh, dw, dh):
    with pytest.raises(ValueError, match="RGB"):
        pil_resize_bilinear(rgb, sw, sh, dw, dh)


@pytest.mark.parametrize(("sw", "sh", "dw", "dh"), _CASES)
def test_matches_pil_bilinear(sw: int, sh: int, dw: int, dh: int) -> None:
    rng = np.random.default_rng(sw * 1000 + sh)
    arr = rng.integers(0, 256, (sh, sw, 3), dtype=np.uint8)
    pil = np.asarray(
        Image.fromarray(arr, "RGB").resize((dw, dh), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    rust = np.frombuffer(
        pil_resize_bilinear(arr.tobytes(), sw, sh, dw, dh), dtype=np.uint8
    ).reshape(dh, dw, 3)
    assert np.array_equal(pil, rust), f"max |Δ|={int(np.abs(pil.astype(int) - rust).max())}"


def test_smooth_gradient_is_exact() -> None:
    # A smooth gradient exercises the interpolated (non-integer-coefficient) taps hardest.
    sw, sh, dw, dh = 200, 120, 91, 57
    yy, xx = np.mgrid[0:sh, 0:sw]
    arr = np.stack(
        [(xx * 255 // sw), (yy * 255 // sh), ((xx + yy) * 255 // (sw + sh))], axis=-1
    ).astype(np.uint8)
    pil = np.asarray(
        Image.fromarray(arr, "RGB").resize((dw, dh), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    rust = np.frombuffer(
        pil_resize_bilinear(arr.tobytes(), sw, sh, dw, dh), dtype=np.uint8
    ).reshape(dh, dw, 3)
    assert np.array_equal(pil, rust)
