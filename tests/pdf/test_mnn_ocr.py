"""Parity guards for RapidOCR's Apple-Silicon MNN execution path."""

from __future__ import annotations

import platform
import sys

import numpy as np
import pytest
from chowder._native import MnnOCRRuntime, mnn_ocr_status, ocr_page
from chowder.pdf.model_download import (
    OCR_DETECTOR,
    OCR_DETECTOR_MNN,
    OCR_DICTIONARY,
    OCR_RECOGNIZER,
    OCR_RECOGNIZER_MNN,
    ensure_model,
)
from chowder.runtime.release_catalog import resolve_release_file
from PIL import Image, ImageDraw, ImageFont

_APPLE_SILICON = sys.platform == "darwin" and platform.machine().lower() == "arm64"


@pytest.mark.skipif(not _APPLE_SILICON, reason="MNN Metal OCR is Apple-Silicon-only")
def test_mnn_runtime_matches_onnx_text_and_boxes() -> None:
    """The real official MNN graphs preserve the portable OCR path's semantic output."""

    try:
        det_mnn = str(ensure_model(OCR_DETECTOR_MNN))
        rec_mnn = str(ensure_model(OCR_RECOGNIZER_MNN))
    except Exception as error:
        pytest.skip(f"MNN model artifacts unavailable: {error}")
    det_onnx = str(ensure_model(OCR_DETECTOR))
    rec_onnx = str(ensure_model(OCR_RECOGNIZER))
    dictionary = str(ensure_model(OCR_DICTIONARY))

    image = Image.new("RGB", (960, 640), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 36)
    for index, line in enumerate(
        ("Quarterly Revenue Report", "North America: $12,450,000", "Rapid OCR on Apple Silicon")
    ):
        draw.text((55, 60 + index * 130), line, font=font, fill="black")
    rgb = image.tobytes()
    width, height = image.size

    expected = ocr_page(det_onnx, rec_onnx, dictionary, rgb, width, height)
    fingerprint = "test-mnn-runtime-matches-onnx"
    actual = MnnOCRRuntime(
        str(resolve_release_file("runtime.mnn", variant_id="macos-arm64", role="runtime")),
        det_mnn,
        rec_mnn,
        dictionary,
        plan_fingerprint=fingerprint,
    )(rgb, width, height)

    assert [item[1] for item in actual] == [item[1] for item in expected]
    assert [item[0] for item in actual] == [item[0] for item in expected]
    assert np.allclose(
        [item[2] for item in actual],
        [item[2] for item in expected],
        rtol=0.0,
        atol=0.03,
    )
    assert mnn_ocr_status(fingerprint) == {
        "requested": "mnn",
        "effective": "mnn",
        "detector_backend": "arm_cpu",
        "recognizer_backend": "metal",
        "metal_detector_shapes": 0,
        "metal_recognizer_widths": 1,
    }
