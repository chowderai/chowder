"""Native DBNet postprocessing and OCR crop geometry tests.

Synthetic probability maps exercise the geometry without loading an ONNX model.
The checked-in RapidOCR oracle test verifies the native minimum-area rectangle
and Clipper1-style polygon offset against RapidOCR's DBPostProcess.
"""

from __future__ import annotations

import numpy as np
import pytest
from chowder._native import db_postprocess, ocr_crop_rotate


def _prob_map(ph: int, pw: int, rects: list[tuple[int, int, int, int]]) -> list[float]:
    """A (ph, pw) prob map: 1.0 inside each (x0,y0,x1,y1) rectangle, 0.0 elsewhere."""
    m = np.zeros((ph, pw), dtype=np.float32)
    for x0, y0, x1, y1 in rects:
        m[y0:y1, x0:x1] = 1.0
    return m.reshape(-1).tolist()


def test_db_postprocess_finds_a_rectangle() -> None:
    ph = pw = 160
    # one solid text-like block; unclip expands it slightly outward.
    pred = _prob_map(ph, pw, [(40, 60, 120, 90)])
    boxes, scores = db_postprocess(pred, ph, pw, pw, ph)  # src == bitmap size (no rescale)

    assert len(boxes) == 1, f"expected one box, got {len(boxes)}"
    # ~1: the block is all-ones, minus the thin dilated border the score box grazes.
    assert 0.95 <= scores[0] <= 1.0
    quad = np.asarray(boxes[0], dtype=float)
    cx, cy = quad[:, 0].mean(), quad[:, 1].mean()
    assert abs(cx - 80) < 3 and abs(cy - 75) < 3, f"center {(cx, cy)} off the block"
    w = quad[:, 0].max() - quad[:, 0].min()
    h = quad[:, 1].max() - quad[:, 1].min()
    assert w >= 80 and h >= 30


def test_db_postprocess_two_blocks() -> None:
    ph = pw = 200
    pred = _prob_map(ph, pw, [(20, 20, 100, 45), (20, 120, 160, 150)])
    boxes, _ = db_postprocess(pred, ph, pw, pw, ph)
    assert len(boxes) == 2


def test_db_postprocess_filters_tiny_and_low_score() -> None:
    ph = pw = 120
    # a 2px-tall sliver: below min_size after unclip refit → dropped.
    pred = _prob_map(ph, pw, [(10, 10, 100, 12)])
    boxes, _ = db_postprocess(pred, ph, pw, pw, ph)
    assert boxes == []

    # a box_thresh gate: a faint (0.4 < 0.5) block scores below box_thresh → dropped.
    faint = np.zeros((ph, pw), dtype=np.float32)
    faint[30:70, 30:90] = 0.4
    boxes2, _ = db_postprocess(faint.reshape(-1).tolist(), ph, pw, pw, ph, 0.5, 1.6, True)
    assert boxes2 == []


def test_db_postprocess_rejects_bad_length() -> None:
    with pytest.raises(ValueError, match="pred len"):
        db_postprocess([0.0, 0.0, 0.0], 10, 10, 10, 10)


@pytest.mark.parametrize(
    "ph,pw,src_w,src_h",
    [(0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0)],
)
def test_db_postprocess_rejects_zero_dimensions(ph, pw, src_w, src_h) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        db_postprocess([0.0] * (ph * pw), ph, pw, src_w, src_h)


@pytest.mark.parametrize("axis", range(4))
def test_db_postprocess_rejects_unrepresentable_dimensions(axis) -> None:
    dimensions = [1, 1, 1, 1]
    dimensions[axis] = 2**31
    with pytest.raises(ValueError, match="dimensions"):
        db_postprocess([0.0], *dimensions)


def test_crop_rotate_axis_aligned_is_exact() -> None:
    """For an axis-aligned quad the perspective warp is an identity sample, so the native crop is
    the exact source region — bit-identical to cv2 (historically checked on real pages with a local
    crop-parity script,
    which is not shipped here)."""
    w, h = 64, 48
    img = np.arange(w * h * 3, dtype=np.uint8).reshape(h, w, 3)  # a gradient
    quad = [[10.0, 8.0], [40.0, 8.0], [40.0, 30.0], [10.0, 30.0]]  # 30x22 axis-aligned
    cw, ch, buf = ocr_crop_rotate(img.reshape(-1).tobytes(), w, h, quad)
    assert (cw, ch) == (30, 22)
    crop = np.frombuffer(buf, dtype=np.uint8).reshape(ch, cw, 3)
    assert np.array_equal(crop, img[8:30, 10:40])


def test_crop_rotate_tall_box_is_rotated() -> None:
    """A crop taller than 1.5x its width is rotated 90deg CCW (RapidOCR's convention), so the
    returned dims are swapped."""
    w, h = 40, 80
    img = np.zeros((h, w, 3), dtype=np.uint8)
    quad = [[5.0, 5.0], [20.0, 5.0], [20.0, 70.0], [5.0, 70.0]]  # 15 wide x 65 tall -> rot90
    cw, ch, _ = ocr_crop_rotate(img.reshape(-1).tobytes(), w, h, quad)
    assert cw == 65 and ch == 15


def test_crop_rotate_rejects_bad_length() -> None:
    with pytest.raises(ValueError, match="rgb len"):
        ocr_crop_rotate(b"\x00\x00\x00", 10, 10, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


@pytest.mark.parametrize(
    "quad",
    [
        [[0.0, 0.0]] * 4,
        [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
        [[float("nan"), 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        [[1e300, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    ],
)
def test_crop_rotate_rejects_invalid_quad_instead_of_black_crop(quad: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="quad"):
        ocr_crop_rotate(bytes(4 * 4 * 3), 4, 4, quad)


@pytest.mark.parametrize("w,h", [(0, 0), (2**63, 2), (2, 2**63)])
def test_crop_rotate_rejects_invalid_dimensions(w: int, h: int) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        ocr_crop_rotate(b"", w, h, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


# Compare against real RapidOCR/cv2/pyclipper implementations without model loads.
# Near-miss pixel/normalization differences can pass shape assertions but still
# change inference, so exact parity needs an independent oracle.


def _rgb_ramp(w: int, h: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize(
    ("w", "h"),
    [
        (2881, 720),  # longer side over max_side_len -> shrink (the real bench case)
        (2400, 2100),  # both sides over
        (900, 700),  # inside the bounds -> identity
        (2048, 512),  # exactly-ish on the 32-snap boundary
    ],
)
def test_resize_bounds_matches_rapidocr(w: int, h: int) -> None:
    """``ocr_resize_bounds`` must be BIT-identical to RapidOCR's ``resize_image_within_bounds``.

    That means the native ``resize_bilinear_cv2`` must be bit-identical to ``cv2.resize``, which it
    was not: the x and y axes clamp their coefficients differently, the two taps round
    independently, and the vertical cast is a ``>>4``/``>>16`` chain, not ``(acc+1<<21)>>22``.
    Before those three fixes, ZERO of the bench corpus's 221 detector inputs matched."""
    from chowder._native import ocr_resize_bounds
    from rapidocr.utils.process_img import resize_image_within_bounds

    img = _rgb_ramp(w, h, seed=w)
    want, ratio_h, ratio_w = resize_image_within_bounds(img, 30, 2000)

    gw, gh, grh, grw, buf = ocr_resize_bounds(img.tobytes(), w, h)
    got = np.frombuffer(buf, dtype=np.uint8).reshape(gh, gw, 3)

    assert (gh, gw) == want.shape[:2]
    assert (grh, grw) == pytest.approx((ratio_h, ratio_w))
    assert np.array_equal(got, want), (
        f"resize differs from cv2 on {int((got != want).sum())} of {want.size} bytes "
        f"(max {int(np.abs(got.astype(int) - want.astype(int)).max())})"
    )


@pytest.mark.parametrize(
    "rects",
    [
        [(40, 60, 120, 90)],  # axis-aligned block
        [(20, 20, 100, 45), (20, 120, 160, 150)],  # two blocks
        [(15, 15, 150, 33), (60, 90, 75, 170), (100, 40, 190, 60)],  # + a tall one
    ],
)
def test_db_postprocess_matches_rapidocr(rects: list[tuple[int, int, int, int]]) -> None:
    """The native DBNet postprocess must return RapidOCR's exact boxes for the same prob map.

    Guards the two ports that replaced near-equivalent crates: ``min_area_rect_cv2`` (vs
    ``imageproc::geometry::min_area_rect``, which matched cv2 on only 63% of real contours) and the
    Clipper1 round-join ``unclip`` (vs ``clipper2``, which differs on integer truncation and on the
    default arc tolerance). Together they were shifting 40% of the bench's boxes by 1-2 px."""
    from rapidocr.ch_ppocr_det.utils import DBPostProcess

    ph = pw = 200
    pred = _prob_map(ph, pw, rects)
    arr = np.asarray(pred, dtype=np.float32).reshape(ph, pw)

    oracle = DBPostProcess(
        thresh=0.3,
        box_thresh=0.5,
        max_candidates=1000,
        unclip_ratio=1.6,
        use_dilation=True,
        score_mode="fast",
    )
    want, _ = oracle(arr.reshape(1, 1, ph, pw), (ph, pw))
    got, _ = db_postprocess(pred, ph, pw, pw, ph)

    want_set = {tuple(map(tuple, b)) for b in np.asarray(want, dtype=np.int64).reshape(-1, 4, 2)}
    got_set = {tuple(map(tuple, b)) for b in np.asarray(got, dtype=np.int64).reshape(-1, 4, 2)}
    assert len(want_set) == len(rects), "oracle should find one box per rect"
    assert got_set == want_set
