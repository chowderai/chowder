"""``LayoutStage`` — document-layout detection via ONNX heron.

Takes ``WorkUnit[ImagePayload]`` and emits ``WorkUnit[LayoutResult]``. Runs
the published ONNX export of the heron RT-DETR-v2 layout model
(``huggingface.co/docling-project/docling-layout-heron-onnx``) on the
input image, applies the shared native deduplication policy, and returns labeled
regions. Cell assignment and block assembly belong to downstream stages.

The Stage is pure image-in, detections-out. It doesn't know or care
whether the image came from a rendered PDF page, a cropped region, a
screenshot, or a scanned document — the caller owns that. Bboxes
come back in image-pixel coordinates (TOPLEFT origin); callers that
need page-point coords, region-relative coords, etc., do the mapping
on their side.

ONNX shares the model runtime used by other pipeline stages.
No new heavy deps (torch / transformers / docling / docling-ibm-models).

See:
- ``src/pdf/mod.rs`` for the full rewrite.
- Model card:
  https://huggingface.co/docling-project/docling-layout-heron-onnx

**Model I/O** (validated when the model artifact/session is acquired):

    inputs:
      images             uint8   (batch, 3, 640, 640)
      orig_target_sizes  int64   (batch, 2)   — [width, height]

    outputs:
      labels   int64   (batch, 300)
      boxes    float32 (batch, 300, 4)  — [x0, y0, x1, y1] in orig_target_sizes coords
      scores   float32 (batch, 300)

We pass ``[image.width, image.height]`` as ``orig_target_sizes`` so the
model's output boxes land directly in image-pixel coordinates.

Artifacts and native sessions are acquired lazily. The resolved runtime plan can use a
shared native session pool rather than a single session per process.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

from chowder.pdf.model_download import ModelArtifactError
from chowder.pdf.stages._lazy_runtime import LazyRuntime
from chowder.pdf.types import ImagePayload, LayoutDetection, LayoutLabel, LayoutResult
from chowder.pipeline import ConcurrentMapStage, ErrorEnvelope, WorkUnit

_log = logging.getLogger(__name__)


def _coreml_cache_variant(runtime: Any) -> str:
    """Scope compiled partitions to the exact model/runtime/hardware launch plan.

    CoreML cache entries compiled by an older runtime can load successfully and then request a
    missing internal feature at inference. The launch-plan fingerprint already covers the graph,
    runtime library, hardware, provider options, and planner version, so it is the cache identity
    rather than one static directory shared across upgrades.
    """

    fingerprint = str(runtime.fingerprint)
    return f"heron-dynamic-all-v2-{fingerprint}"


if TYPE_CHECKING:
    from chowder._progress import ProgressRouter, ProgressSink
    from chowder.model_runtime import OnnxRuntimeConfig
    from chowder.onnx.planning import OnnxLaunchPlan

LayoutInput = WorkUnit[ImagePayload] | ErrorEnvelope[Any]
LayoutOutput = WorkUnit[LayoutResult] | ErrorEnvelope[Any]


@dataclass(frozen=True, slots=True)
class LayoutConfig:
    """Runtime knobs for ``LayoutStage``."""

    score_threshold: float = 0.50
    """Minimum model confidence to keep a detection. Per the heron
    paper (arXiv:2509.11720, §"Evaluation"), filtering at score > 0.50
    produces output "much closer to the ground-truth" than unfiltered
    raw output. Below this, detections are the model's low-probability
    tails — kept by the raw output for mAP calibration but typically
    clutter for downstream consumers."""

    concurrency: int | None = None
    """Optional override of the launch plan's page concurrency. None preserves its device policy.
    Number of concurrent ``heron_detect`` calls dispatched per page. 1 = serial (one page at a
    time). ``>1`` overlaps preprocessing + the non-parallelized phases of inference across pages by
    submitting calls to a per-stage bounded-in-flight loop.

    The native heron session (``src/pdf/models/heron.rs``) is shared and its ``ort::Session``
    serializes each ``run`` internally, so ``>1`` overlaps the GIL-free preprocess/postprocess, not
    the matmuls.

    Results arrive in completion order within the bounded window; the document reducer
    restores page order.
    """


class LayoutStage(ConcurrentMapStage[LayoutInput, LayoutOutput]):
    """Emit a ``LayoutResult`` per input ``ImagePayload``.

    Concurrent per-page dispatch (the bounded-in-flight futures loop) is inherited from
    ``ConcurrentMapStage``;
    this class only provides ``_process_one`` + the concurrency knob."""

    _thread_name: ClassVar[str] = "LayoutStage"
    _ordered: ClassVar[bool] = False
    """Pages re-sequence in the reducer, so yield in completion order: an ordered window
    parks finished pages behind its slowest head (see ``ConcurrentMapStage``)."""

    def __init__(
        self,
        config: LayoutConfig | None = None,
        *,
        onnx_runtime: OnnxLaunchPlan | OnnxRuntimeConfig | None = None,
        load_progress: ProgressRouter | ProgressSink | None = None,
    ) -> None:
        self._config = config or LayoutConfig()
        from chowder.onnx.planning import resolve_workload_runtime
        from chowder.pdf.onnx_contracts import OnnxWorkload

        self._onnx_runtime = resolve_workload_runtime(
            onnx_runtime,
            OnnxWorkload.DOCUMENT_LAYOUT,
            stage_window=self._config.concurrency,
        )
        self._concurrency = self._onnx_runtime.scheduling.stage_window

        # Conditional artifact resolution: FAST-only documents construct this stage as part of the
        # shared DAG but never download Heron.  The first HYBRID page resolves the exact graph +
        # label contract once; the native session remains independently lazy on first inference.
        self._runtime = LazyRuntime[tuple[str, dict[int, LayoutLabel]]]("Heron layout artifacts")
        self._load_progress = load_progress
        # heron is a vision CNN (RT-DETR) → benefits from CoreML (~2.8× measured) and from CUDA
        # on NVIDIA. The central resolver has already combined automatic model policy or explicit
        # provider order with session options. Rust probes each listed accelerator and may reach CPU
        # only when CPU is part of that plan (see ``build_session``).
        first_provider = self._onnx_runtime.providers[0]
        self._accel = {
            "CoreMLExecutionProvider": "coreml",
            "CUDAExecutionProvider": "cuda",
        }.get(first_provider, "cpu")
        # On CoreML, persist the compiled model so the compile is paid once across processes (the
        # dir ``clear_cache`` sweeps). Resolve the Python-owned path here and pass it down; None for
        # CPU/CUDA (no CoreML compile to cache).
        self._coreml_cache_dir: str | None = None
        _log.info("LayoutStage planned: model=heron accel=%s", self._accel)

    def _ensure_runtime(self) -> tuple[str, dict[int, LayoutLabel]]:
        return self._runtime.get(self._load_runtime)

    @property
    def has_latched_artifact_failure(self) -> bool:
        return self._runtime.failed

    def _load_runtime(self) -> tuple[str, dict[int, LayoutLabel]]:
        from chowder.pdf.model_download import (
            LAYOUT_CONFIG,
            LAYOUT_GRAPH,
            announcing_fetches,
            ensure_model,
        )

        with announcing_fetches(self._load_progress, route="read_documents"):
            model_path = ensure_model(LAYOUT_GRAPH)
            config_path = ensure_model(LAYOUT_CONFIG)
        id_to_label = _load_id_to_label(config_path)
        if "CoreMLExecutionProvider" in self._onnx_runtime.providers:
            from chowder.accel import _coreml_cache_dir

            cache = _coreml_cache_dir(_coreml_cache_variant(self._onnx_runtime))
            cache.mkdir(parents=True, exist_ok=True)
            self._coreml_cache_dir = str(cache)
        _log.info("LayoutStage ready: model=heron accel=%s", self._accel)
        return str(model_path), id_to_label

    def _process_one(self, item: LayoutInput) -> LayoutOutput:
        """Single-item path used by both the serial and concurrent
        ``run()`` modes. Wraps row-local inference failures in an
        ``ErrorEnvelope``; systemic artifact/model initialization errors can propagate."""
        if isinstance(item, ErrorEnvelope):
            return item
        # Artifact resolution is systemic. Keep it outside the row-local inference boundary so a
        # missing/private/corrupt graph aborts once with its actionable cause.
        self._ensure_runtime()
        try:
            result = self._run_layout(item.payload)
            # ``dataclasses.replace`` keeps the input's generic type
            # (``WorkUnit[ImagePayload]``) but we know the payload is now
            # ``LayoutResult``; the runtime object matches LayoutOutput.
            return cast(LayoutOutput, item.replace(payload=result))
        except ModelArtifactError:
            raise
        except Exception as exc:
            # This subsystem boundary records page failures as ErrorEnvelopes. ONNX Runtime
            # has no public exception base; narrowing to its private classes would be brittle.
            return ErrorEnvelope(
                item=item,
                exception=exc,
                stage_name=self.stage_name,
            )

    def _run_layout(self, image: ImagePayload) -> LayoutResult:
        # Native Heron owns preprocessing, inference and postprocessing; Python marshals
        # RGB and applies the native layout deduplication policy.
        from chowder._native import heron_detect

        model_path, id_to_label = self._ensure_runtime()

        # ``image.data`` is invariantly RGB (rendering.py builds it via ``frombytes("RGB", …)``), so
        # no ``convert("RGB")`` — that would just copy the full page for nothing.
        pil_image = image.data
        image_w, image_h = pil_image.size
        detections = heron_detect(
            model_path,
            self._coreml_cache_dir,
            pil_image.tobytes(),  # row-major RGB, image_w*image_h*3
            image_w,
            image_h,
            self._config.score_threshold,
            id_to_label,
            self._onnx_runtime.native_json,
        )

        # DETR queries have no inference-time NMS; deduplication removes residual overlaps
        # after score filtering. See _dedupe_layout for the containment policy.
        detections = _dedupe_layout(detections)

        return LayoutResult(
            detections=tuple(detections),
            image_width=image_w,
            image_height=image_h,
        )


_CONTAINER_LABELS: frozenset[LayoutLabel] = frozenset(
    {LayoutLabel.TABLE, LayoutLabel.DOCUMENT_INDEX}
)
"""Labels whose detections naturally contain other layout detections
as their cell content (e.g., a TABLE bbox swallows the list_item /
text fragments heron labels inside it; a DOCUMENT_INDEX TOC bbox
swallows the leader-dot rows). For these, the parent-child
relationship is real, not an overlap conflict — see
``_dedupe_layout``'s containment rule.

``DOCUMENT_INDEX`` joined the set alongside ``TABLE`` once
``AssemblyStage`` routed it through ``_build_table_block`` (TATR
grid detection on TOC pages produces the same row-of-cells
structure as a real table — World Bank p iv TOC renders as a
proper markdown table with leader-dot rows; previously it dropped
onto the orphan-paragraph path and rendered as flowing text).
``FORM``/``KEY_VALUE_REGION`` aren't included yet because chowder
doesn't have a structured-form parser to feed them through — they'd
silently drop contents."""


def _dedupe_layout(detections: list[LayoutDetection]) -> list[LayoutDetection]:
    """Deduplicate overlapping layout detections by confidence and container membership.

    Mostly-contained fragments do not compete with their container. Remove those fragments
    once the container survives, since table assembly recovers cell text and retaining both
    would duplicate it. Use the shared sub-pixel intersection tolerance so float noise does
    not discard adjacent lines. Native geometry lives in ``pdf/layout/layout_dedupe.rs``.
    """
    # Native layout_dedupe owns geometry; Python supplies container-label policy flags
    # so the two layers do not duplicate label definitions.
    from chowder._native import dedupe_layout_indices

    keep = dedupe_layout_indices(
        [tuple(d.bbox) for d in detections],
        [d.confidence for d in detections],
        [d.label in _CONTAINER_LABELS for d in detections],
    )
    return [detections[i] for i in keep]


def _load_id_to_label(config_path: Path) -> dict[int, LayoutLabel]:
    """Read the model-owned label contract; never substitute another model’s vocabulary."""
    import json

    cfg = json.loads(config_path.read_text())
    id2label_raw = cfg.get("id2label") if isinstance(cfg, dict) else None
    if not isinstance(id2label_raw, dict) or not id2label_raw:
        raise ValueError(f"LayoutStage: {config_path} requires a nonempty id2label mapping")

    result: dict[int, LayoutLabel] = {}
    for k, v in id2label_raw.items():
        label_id = int(k)
        try:
            result[label_id] = LayoutLabel(v)
        except ValueError:
            warnings.warn(
                f"unknown layout label {v!r} (id={label_id}) in {config_path}; detections of "
                "this class will be dropped",
                RuntimeWarning,
                stacklevel=2,
            )
    if not result:
        # Reject an entirely foreign label vocabulary: the fallback map would mislabel
        # those IDs, while an empty map would silently discard every detection.
        raise ValueError(
            f"LayoutStage: {config_path}'s id2label shares no labels with chowder's layout "
            f"vocabulary — the configured repo is not a heron-compatible layout model"
        )
    return result
