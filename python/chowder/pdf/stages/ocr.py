"""OCR stage: recognize text in an image region.

The engine is chowder's own, in Rust (``src/pdf/models/det.rs`` detection,
``src/pdf/models/ocr_det.rs`` the DBNet postprocess + perspective crop, ``src/pdf/models/rec.rs``
recognition). ONNX Runtime via the ``ort`` crate is the portable path. Apple Silicon defaults to
the same official RapidOCR models converted by RapidOCR for MNN: the detector begins on MNN's ARM
backend and hot detector shapes plus all recognition width buckets use Metal. Both paths retain the
same chowder-native resize, DBNet geometry, perspective crop, and CTC contracts. No OpenCV,
pyclipper, or third-party OCR orchestration package is on the runtime path.

The measured ONNX comparison against RapidOCR matched detector probability maps and
recognizer CTC outputs, and met or exceeded every bench-gated metric below. Those
measurements do not establish bit identity for every current MNN/CUDA provider:

Measured with the other
  two components on, so the ONLY difference is which OCR engine runs::

                 RapidOCR            native              delta
    overall_mean   0.9345159363169354  0.9345568623852665  +4.1e-5
    nid_mean       0.9575498970506433  0.9576099690824704  +6.0e-5
    teds_mean      0.9404348662382558  0.9404348662382558   0
    mhs_mean       0.8705483350086948  0.8706763383313737  +1.3e-4

Getting here was four parity fixes, each found by diffing the two engines stage-by-stage over
the bench corpus's 221 OCR inputs rather than by reading code (``src/pdf/models/rec.rs``,
``src/pdf/models/det.rs``, ``src/pdf/models/ocr_det.rs`` carry the details):

1. ``resize_bilinear_cv2`` was not bit-exact with ``cv2.resize`` — 0 of 221 detector inputs
   matched. Three separate details (the x/y axes clamp differently, coefficients round
   independently, and the vertical cast is a ``>>4``/``>>16`` chain). Now 221/221.
2. The detector's normalization used ``px/127.5 - 1`` where RapidOCR uses ``px*(1/255)``; a
   different f32 for 111 of 256 byte values, and a CNN turns any of them into a different map.
   With (1), all 221 probability maps and all 2536 recognizer outputs are now bit-identical.
3. ``imageproc::geometry::min_area_rect`` and ``clipper2`` are not cv2/pyclipper — they were
   shifting 40% of boxes by 1-2 px. Both are ported in ``src/pdf/models/ocr_det.rs`` now; 97% of
   boxes are bit-identical, the rest within 1 px.
4. RapidOCR's whole-image bounds-resize (``max_side_len`` 2000) was missing entirely.

One known gap remains, documented at ``box_score_fast``: cv2.fillPoly also strokes the polygon
outline, so ~1.4% of marginal candidates land on the other side of the 0.5 accept threshold.
It is worth under 1e-4 on every gated metric.

RapidOCR survives as the test ORACLE (a dev dependency): ``tests/test_ocr_det.py`` compares
against its own preprocessing and postprocess, because a reference implementation is only worth
having if it's the real one.

**Threading.** ``_run_ocr`` is safe to call concurrently (see the note above ``OCRStage``) while
the letterbox/numpy work and the span post-processing around it stay thread-local. Stage wrappers
acquire runtime state lazily and share native session ownership/pools
according to the resolved plan; wrapper construction does not imply one engine per process.

**Letterboxing.** Crops are padded before detection (shorter side >= 60 px, aspect <= 4) and the
spans are translated back into the original crop's coord system, so callers never see padding.
See ``_letterbox_pad``.
"""

from __future__ import annotations

import logging
import os
import platform
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from chowder._native import run_native_stage
from chowder.pdf.model_download import (
    OCR_DETECTOR,
    OCR_DETECTOR_MNN,
    OCR_DICTIONARY,
    OCR_RECOGNIZER,
    OCR_RECOGNIZER_MNN,
    ensure_model,
)
from chowder.pdf.stages._lazy_runtime import LazyRuntime
from chowder.pdf.text import strip_control_nonchars
from chowder.pdf.types import BBoxPx, ImagePayload, OCRResult, OCRSpan
from chowder.pipeline import ErrorEnvelope, Stage, WorkUnit

# No stage-wide OCR lock: Rust ONNX sessions and MNN sessions synchronize individually;
# MNN pools also lock their metadata. Remaining work is thread-local, allowing pages
# to overlap detector and recognizer calls.

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

    from chowder._progress import ProgressRouter, ProgressSink
    from chowder.model_runtime import OnnxRuntimeConfig
    from chowder.onnx.planning import OnnxLaunchPlan

_log = logging.getLogger(__name__)

_OCR_ENGINE_ENV = "CHOWDER_OCR_ENGINE"


def _use_mnn_engine(plan: OnnxLaunchPlan) -> bool:
    """Whether automatic OCR may use the Apple-Silicon MNN runtime.

    An explicit ONNX provider list is a user contract and always wins. ``CHOWDER_ACCEL=cpu`` is
    also the bit-stable score-gate escape hatch, so automatic MNN honors it. The OCR-specific env
    override exists for controlled A/B measurement and emergency rollback without a reinstall.
    """

    requested = os.environ.get(_OCR_ENGINE_ENV, "auto").strip().lower()
    if requested not in {"auto", "mnn", "onnx"}:
        raise ValueError(f"{_OCR_ENGINE_ENV} must be auto, mnn, or onnx; got {requested!r}")
    backend = plan.backend_config
    if requested == "onnx" or backend.explicit_providers:
        return False
    apple_silicon = sys.platform == "darwin" and platform.machine().lower() == "arm64"
    if not apple_silicon:
        return False
    if requested == "mnn":
        return True
    accel = os.environ.get("CHOWDER_ACCEL", "auto").strip().lower()
    return accel in {"auto", "coreml"}


OCRInput = WorkUnit[ImagePayload] | ErrorEnvelope[Any]
OCROutput = WorkUnit[OCRResult] | ErrorEnvelope[Any]


@dataclass(frozen=True, slots=True)
class OCRConfig:
    """Runtime knobs for ``OCRStage``.

    Controls crop padding before Chowder's native PP-OCRv5 detector and
    recognizer. Runtime selection uses the resolved model plan and current
    platform backend policy, independently of these geometry settings."""

    letterbox_min_short_side: int = 60
    """Minimum length of the input image's shorter side (px) before
    OCR. If the input falls below this, we letterbox-pad it. See
    ``_letterbox_pad`` for the design rationale."""

    letterbox_max_aspect: float = 4.0
    """Maximum allowed ``max(w, h) / min(w, h)`` of the input image
    before OCR. If the input is more elongated than this, we
    letterbox-pad on the short axis to bring it back under. See
    ``_letterbox_pad`` for the design rationale."""


class OCRStage(Stage[OCRInput, OCROutput]):
    """Emit an ``OCRResult`` per input ``ImagePayload``.

    One lazily initialized OCR runtime is loaded per Stage."""

    __native_stage__: ClassVar[str] = "ocr"

    def __init__(
        self,
        config: OCRConfig | None = None,
        *,
        onnx_runtime: OnnxLaunchPlan | OnnxRuntimeConfig | None = None,
        load_progress: ProgressRouter | ProgressSink | None = None,
    ) -> None:
        self._config = config or OCRConfig()
        from chowder.onnx.planning import resolve_workload_runtime
        from chowder.pdf.onnx_contracts import OnnxWorkload

        self._onnx_runtime = resolve_workload_runtime(onnx_runtime, OnnxWorkload.DOCUMENT_OCR)

        # OCR is conditional on scan routing or uncovered layout regions.  Pipeline construction
        # records its exact manifest identity but does not fetch three artifacts until first use.
        self._load_progress = load_progress
        self._runtime = LazyRuntime[tuple[str, str, str]]("PP-OCR ONNX model artifacts")
        self._mnn_runtime = LazyRuntime[Any]("PP-OCR MNN model artifacts")

    def _ensure_runtime(self) -> tuple[str, str, str]:
        return self._runtime.get(self._load_runtime)

    def _ensure_mnn_runtime(self) -> Any | None:
        return self._mnn_runtime.get(self._load_mnn_runtime)

    @property
    def has_latched_artifact_failure(self) -> bool:
        return self._runtime.failed or self._mnn_runtime.failed

    def _load_runtime(self) -> tuple[str, str, str]:
        from chowder.pdf.model_download import announcing_fetches

        with announcing_fetches(self._load_progress, route="read_documents"):
            paths = (
                str(ensure_model(OCR_DETECTOR)),
                str(ensure_model(OCR_RECOGNIZER)),
                str(ensure_model(OCR_DICTIONARY)),
            )
        _log.info("OCRStage ready (native ocr_page: det + DBPostProcess + crop + rec)")
        return paths

    def _load_mnn_runtime(self) -> Any | None:
        if not _use_mnn_engine(self._onnx_runtime):
            return None
        from chowder._native import MnnOCRRuntime
        from chowder.pdf.model_download import ModelArtifactError, announcing_fetches
        from chowder.runtime.artifact_progress import current_artifact_progress
        from chowder.runtime.model_artifact import ArtifactResolutionError
        from chowder.runtime.release_catalog import resolve_release_file

        try:
            with announcing_fetches(self._load_progress, route="read_documents"):
                paths = (
                    str(
                        resolve_release_file(
                            "runtime.mnn",
                            variant_id="macos-arm64",
                            role="runtime",
                            progress=current_artifact_progress(),
                        )
                    ),
                    str(ensure_model(OCR_DETECTOR_MNN)),
                    str(ensure_model(OCR_RECOGNIZER_MNN)),
                    str(ensure_model(OCR_DICTIONARY)),
                )
        except (ArtifactResolutionError, ModelArtifactError) as exc:
            exc.add_note(
                "The selected MNN OCR backend requires its own runtime and model artifacts. "
                "Provision those artifacts, or explicitly select CHOWDER_OCR_ENGINE=onnx "
                "before constructing the pipeline. Chowder does not substitute OCR backends."
            )
            raise
        runtime = MnnOCRRuntime(
            *paths,
            plan_fingerprint=self._onnx_runtime.fingerprint,
        )
        _log.info("OCRStage ready (MNN: ARM detector + Metal recognizer/hot detector shapes)")
        return runtime

    def run(self, stream: Iterable[OCRInput]) -> Iterator[OCROutput]:
        """Emit an ``OCRResult`` per input image — implemented in ``src/pdf/parse/stages.rs``.

        A 1:1 payload map with the engine's per-item error contract: ``_run_ocr`` below is a
        whole chowder-owned subsystem (letterbox -> detect -> recognize -> un-pad), so one
        pathological page becomes an ``ErrorEnvelope`` with the exception recorded rather than
        killing a 200-page parse."""
        return iter(run_native_stage(self, stream))

    def _run_ocr(self, image: ImagePayload) -> OCRResult:
        pil_image = image.data
        image_w, image_h = pil_image.size

        # Letterbox-pad the input so the detector sees a non-pathological
        # aspect ratio and a sensible minimum size. Engine output is
        # then translated back into the *original* (un-padded) crop
        # coord system before returning, so callers never see padding.
        padded, pad_x, pad_y = _letterbox_pad(
            pil_image,
            min_short_side=self._config.letterbox_min_short_side,
            max_aspect=self._config.letterbox_max_aspect,
        )
        padded_w, padded_h = padded.size
        # OCR input crops must be RGB, and letterboxing must preserve that mode. Skip
        # convert("RGB"), which would copy an already-RGB image. Marshal these bytes
        # before taking any engine lock; the copy is thread-local work.
        try:
            rgb_bytes = padded.tobytes()  # row-major RGB, padded_w*padded_h*3
        finally:
            # Only the expanded image belongs to this call. Release it before model
            # admission; the no-op path borrows the caller's image and must not close it.
            if padded is not pil_image:
                padded.close()

        mnn_runtime = self._ensure_mnn_runtime()
        if mnn_runtime is not None:
            detections = mnn_runtime(rgb_bytes, padded_w, padded_h)
        else:
            from chowder._native import ocr_page

            det_path, rec_path, dict_path = self._ensure_runtime()
            detections = ocr_page(
                det_path,
                rec_path,
                dict_path,
                rgb_bytes,
                padded_w,
                padded_h,
                self._onnx_runtime.native_json,
            )

        spans: list[OCRSpan] = []
        for (left, top, right, bottom), text, score in detections:
            unpadded = _unpad_bbox(
                BBoxPx((left, top, right, bottom)),
                pad_x=pad_x,
                pad_y=pad_y,
                image_w=image_w,
                image_h=image_h,
            )
            if unpadded is None:
                # Discard detections wholly within letterbox padding.
                continue
            # Sanitize at the single OCR chokepoint so control chars / Unicode
            # noncharacters can never reach ContentBlock.text via the OCR path
            # (the pdfium path sanitizes in ``extract_region_text``). The
            # fixed recognizer dictionary can't emit these today, so this is a
            # no-op in practice — defense-in-depth against an engine/source swap.
            clean = strip_control_nonchars(text)
            spans.append(OCRSpan(text=clean, bbox=unpadded, confidence=float(score)))

        return OCRResult(
            spans=tuple(spans),
            image_width=image_w,
            image_height=image_h,
        )


def _letterbox_pad(
    pil_image: PILImage,
    *,
    min_short_side: int,
    max_aspect: float,
) -> tuple[PILImage, int, int]:
    """Pad ``pil_image`` to the minimum short side and toward the requested aspect bound.

    The aspect adjustment rounds to the nearest pixel, so the resulting ratio can
    slightly exceed ``max_aspect``; ``min(w, h) >= min_short_side`` still holds.

    Returns ``(padded_image, pad_left, pad_top)``. ``pad_left`` and
    ``pad_top`` are the horizontal / vertical pad amounts on the
    *top-left* edge. Padding is split symmetrically to within one pixel;
    an odd extra pixel goes to bottom / right. Callers translate output back to the
    original coord system by subtracting these.

    No-op (returns the input image and pads of 0) when the integer targets
    require no padding.

    Threshold rationale: the historical RapidOCR detector resized the short side
    to 736 px, turning a 163×23 crop into 5216×736 and fragmenting text proposals.
    Its own vertical padding triggered at h ≤ 30 or w/h > 8, missing moderately
    narrow layout crops. Our corpus-tuned defaults use a 60 px short side (2× its
    30 px minimum) and aspect ≤ 4 (below its trigger of 8) as a safety margin.
    Apply both bounds in both directions: tall narrow Latin crops also produced
    hallucinated CJK characters with the historical recognizer. White and black
    padding gave identical recognition in that corpus; white aids visual inspection.

    Input must be RGB for the OCR byte transport. This function preserves mode,
    including its no-op path; it does not convert other modes to RGB.

    Pure function — no I/O, no model state."""
    from PIL import ImageOps

    w, h = pil_image.size
    target_w, target_h = w, h

    if w < min_short_side:
        target_w = min_short_side
    if h < min_short_side:
        target_h = min_short_side

    # Bound aspect ratio in both directions using the targets after minimum-side
    # padding, so that padding counts toward the aspect calculation.
    if target_w > target_h * max_aspect:
        target_h = round(target_w / max_aspect)
    elif target_h > target_w * max_aspect:
        target_w = round(target_h / max_aspect)

    extra_w = max(0, target_w - w)
    extra_h = max(0, target_h - h)
    pad_left = extra_w // 2
    pad_right = extra_w - pad_left
    pad_top = extra_h // 2
    pad_bottom = extra_h - pad_top

    if extra_w == 0 and extra_h == 0:
        return pil_image, 0, 0

    # Pad split is symmetric within ±1 px (e.g. extra=37 → 18/19) so the
    # final dimensions hit the target exactly even when the gap is odd.
    # We return only the *top-left* pads since they're what callers need
    # to translate detector output back to original coords.
    padded = ImageOps.expand(
        pil_image,
        border=(pad_left, pad_top, pad_right, pad_bottom),
        fill=(255, 255, 255),
    )
    return padded, pad_left, pad_top


def _unpad_bbox(
    bbox: BBoxPx,
    *,
    pad_x: int,
    pad_y: int,
    image_w: int,
    image_h: int,
) -> BBoxPx | None:
    """Translate a bbox from padded-image coords back to original-image
    coords. Subtracts the pad offsets, clamps to ``[0, image_w/h]``,
    and returns ``None`` if the bbox lies entirely in the padding band
    (zero area after clamping)."""
    l, t, r, b = bbox
    l -= pad_x
    r -= pad_x
    t -= pad_y
    b -= pad_y

    l = max(0.0, l)
    t = max(0.0, t)
    r = min(float(image_w), r)
    b = min(float(image_h), b)

    if r <= l or b <= t:
        return None
    return BBoxPx((l, t, r, b))
