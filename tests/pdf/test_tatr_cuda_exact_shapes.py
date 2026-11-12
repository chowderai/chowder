"""CUDA TATR runs every table crop at its exact shape: its structure equals a plain exact-shape run.

TATR's DETR output moves with any change to its input frame, including small pads (a Form 10-Q
column header moved column group under a 0.3% pad), so the native path must feed the crop's exact
resized tensor. This compares the native ``TableStage`` on CUDA against an independent reference
over real Form 10-Q table crops, page 47 included: PIL's bilinear resize, the same normalization,
and a plain ONNX Runtime CUDA session with the native session's cuDNN options. It needs a
visible CUDA device, the CUDA-capable onnxruntime wheel and the managed Heron/TATR artifacts
(``HF_TOKEN`` while the release bucket is private, or a populated model cache).
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pypdfium2 as pdfium
import pytest
from chowder.model_runtime import OnnxRuntimeConfig
from chowder.pdf._pdfium import pdfium_lock
from chowder.pdf.model_download import ModelArtifactError
from chowder.pdf.rendering import render_page_to_image
from chowder.pdf.stages.layout import LayoutStage
from chowder.pdf.stages.table import TableStage
from chowder.pdf.types import ImagePayload, LayoutLabel, LayoutResult, TableStructureResult
from chowder.pipeline import ErrorEnvelope, WorkUnit
from PIL import Image

from tests._pdf_corpus import corpus_pdf, requires_pdf_corpus

_FORM_10Q = corpus_pdf("Form 10-Q Medallion Financial Corp.pdf")
_CUDA = ("CUDAExecutionProvider",)


def _cuda_available() -> bool:
    # The provider list describes the installed wheel, not the machine (see
    # ``accel._cuda_device_count``); both must hold for these sessions to run on CUDA.
    from chowder import accel

    return "CUDAExecutionProvider" in accel._available_providers() and (
        accel._cuda_device_count() > 0
    )


pytestmark = pytest.mark.skipif(
    not _cuda_available(),
    reason="needs the CUDA runtime libraries (the [cuda] extra) and a visible CUDA device",
)


def _table_crops(page_no_0idx: int) -> list[Image.Image]:
    with pdfium_lock():
        src = pdfium.PdfDocument(str(_FORM_10Q))
        dst = pdfium.PdfDocument.new()
        dst.import_pages(src, [page_no_0idx])
        buf = io.BytesIO()
        dst.save(buf)
        dst.close()
        src.close()
    page = render_page_to_image(buf.getvalue(), dpi=144.0)
    unit: WorkUnit[ImagePayload] = WorkUnit(payload=ImagePayload(data=page), parent_id="10q")
    try:
        [out] = list(LayoutStage(onnx_runtime=OnnxRuntimeConfig(providers=_CUDA)).run(iter([unit])))
    except ModelArtifactError as exc:
        pytest.skip(f"managed layout artifacts unavailable: {exc}")
    assert not isinstance(out, ErrorEnvelope), out.exception
    layout: LayoutResult = out.payload
    return [
        page.crop((int(d.bbox[0]), int(d.bbox[1]), int(d.bbox[2]), int(d.bbox[3])))
        for d in layout.detections
        if d.label is LayoutLabel.TABLE
    ]


def _reference(session: Any, crop: Image.Image, runtime: tuple[Any, ...], threshold: float) -> list:
    """Exact-shape TATR: ``tatr.rs``'s resize, normalization and DETR postprocess, independently."""
    _, shortest, longest, mean, std, rescale, id2label = runtime
    w, h = crop.size
    short, long = sorted((w, h))
    scale = shortest / short
    if long * scale > longest:
        scale = longest / long
    # Rust's `f64::round` rounds half away from zero.
    size = (int(w * scale + 0.5), int(h * scale + 0.5))
    x = np.asarray(crop.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    x = (x * np.float32(rescale) - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    logits, boxes = session.run(None, {session.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})
    out = []
    for row, box in zip(logits[0], boxes[0], strict=True):
        p = np.exp(row - row.max())
        best = int(row[:-1].argmax())
        score = float(p[best] / p.sum())
        if score >= threshold:
            cx, cy, bw, bh = (float(v) for v in box)
            bbox = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
            out.append((id2label[best], bbox))
    return out


@requires_pdf_corpus("Form 10-Q Medallion Financial Corp.pdf")
@pytest.mark.parametrize("page_no_0idx", [4, 46, 60], ids=["p5", "p47", "p61"])
def test_cuda_tatr_structure_equals_an_exact_shape_run(page_no_0idx: int) -> None:
    import onnxruntime as ort

    crops = _table_crops(page_no_0idx)
    assert crops, "the layout model must find a table on this page"
    stage = TableStage(onnx_runtime=OnnxRuntimeConfig(providers=_CUDA))
    try:
        runtime = stage._ensure_runtime()
    except ModelArtifactError as exc:
        pytest.skip(f"managed TATR artifacts unavailable: {exc}")
    # The native CUDA session's numerics-relevant defaults (`cuda_provider_options` in
    # `onnx_session.rs`); arena and memory-limit options do not change results.
    reference_session = ort.InferenceSession(
        runtime[0],
        providers=[
            (
                "CUDAExecutionProvider",
                {"cudnn_conv_algo_search": "HEURISTIC", "cudnn_conv_use_max_workspace": "0"},
            )
        ],
    )
    assert reference_session.get_providers()[0] == "CUDAExecutionProvider", (
        "the reference must run on CUDA"
    )
    threshold = stage._config.score_threshold
    for crop in crops:
        unit: WorkUnit[ImagePayload] = WorkUnit(payload=ImagePayload(data=crop), parent_id="10q")
        [out] = list(stage.run(iter([unit])))
        assert not isinstance(out, ErrorEnvelope), out.exception
        result: TableStructureResult = out.payload
        native = sorted((d.label.value, d.bbox) for d in result.detections)
        expected = sorted(
            (label.value, bbox)
            for label, bbox in _reference(reference_session, crop, runtime, threshold)
        )
        assert [label for label, _ in native] == [label for label, _ in expected], crop.size
        assert len(native) >= 5, "a real table yields rows and columns"
        for (_, got), (_, want) in zip(native, expected, strict=True):
            assert max(abs(a - b) for a, b in zip(got, want, strict=True)) < 0.5, (got, want)
