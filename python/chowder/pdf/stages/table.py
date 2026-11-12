"""``TableStage`` — table-structure recognition via Microsoft TATR.

Takes ``WorkUnit[ImagePayload]`` and emits ``WorkUnit[TableStructureResult]``.
The input image is expected to be a **table crop** — the output of
``LayoutStage`` with a ``TABLE`` label. TATR returns row bboxes,
column bboxes, header classifications, and any spanning (merged)
cells. Cell-grid reconstruction is a downstream concern (assembly).

We use the official Microsoft weights from
``microsoft/table-transformer-structure-recognition-v1.1-all`` —
the strongest structure variant, trained on PubTables-1M +
FinTabNet.c + a synthetic release. The PyTorch checkpoint is
converted to ONNX at build/dev time via
``tools/convert_tatr_to_onnx.py`` and published as one pinned external
artifact bundle; this stage resolves it lazily and loads the graph via
``onnxruntime`` (no torch / transformers at runtime).

See:
- ``src/pdf/assembly/mod.rs`` for how this stage fits into the
  per-page sensor graph.
- ``tools/convert_tatr_to_onnx.py`` for the conversion recipe +
  parity guarantee.
- TATR: https://github.com/microsoft/table-transformer

Artifact metadata is loaded lazily per stage. Native ONNX sessions reuse the bounded
process-local model cache, with one session per CPU configuration and a small
round-robin session pool for accelerated configurations.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

from chowder.pdf.model_download import ModelArtifactError
from chowder.pdf.stages._lazy_runtime import LazyRuntime
from chowder.pdf.types import (
    ImagePayload,
    TableLabel,
    TableStructureResult,
)
from chowder.pipeline import ConcurrentMapStage, ErrorEnvelope, WorkUnit

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from chowder._progress import ProgressRouter, ProgressSink
    from chowder.model_runtime import OnnxRuntimeConfig
    from chowder.onnx.planning import OnnxLaunchPlan

TableInput = WorkUnit[ImagePayload] | ErrorEnvelope[Any]
TableOutput = WorkUnit[TableStructureResult] | ErrorEnvelope[Any]

type _TableRuntime = tuple[
    str,
    int,
    int,
    tuple[float, float, float],
    tuple[float, float, float],
    float,
    dict[int, TableLabel],
]


def _rgb_stats(name: str, values: Any) -> tuple[float, float, float]:
    """Coerce a meta.json normalization stat to a validated 3-channel float tuple, so the native
    ``tatr_detect`` (which takes ``[f32; 3]``) never sees a wrong-arity input."""
    floats = [float(x) for x in values]
    if len(floats) != 3:
        raise ValueError(
            f"TATR meta {name!r} must have exactly 3 channel stats, got {len(floats)}: {floats}"
        )
    return (floats[0], floats[1], floats[2])


@dataclass(frozen=True, slots=True)
class TableConfig:
    """Runtime knobs for ``TableStage``.

    TATR is DETR-based and emits 125 object queries per image. Each
    query produces a softmax over (6 classes + "no object"). We drop
    no-object queries and any class-detection below
    ``score_threshold``. Defaults come from Microsoft's inference
    examples on PubTables-1M — good starting point; tune on real
    tables if recall is off.
    """

    score_threshold: float = 0.5
    """Minimum softmax probability to keep a detection. 0.5 is
    Microsoft's default; 0.3 catches more at the cost of
    duplicates."""

    artifact_path: Path | None = None
    """Override the managed ONNX graph. The graph's external-data and metadata files must sit next
    to it. When ``None``, resolves Chowder's pinned TATR bundle through the release
    catalog/configured artifact source."""

    concurrency: int = 1
    """Number of concurrent ``tatr_detect`` calls dispatched per table crop. 1 = serial (the
    default). CPU configurations share a native session, so ``>1`` overlaps GIL-free
    preprocessing/postprocessing while model calls serialize. Accelerated configurations
    distribute calls across a bounded native session pool. Results are yielded in completion
    order; the reducer restores page order."""


class TableStage(ConcurrentMapStage[TableInput, TableOutput]):
    """Emit a ``TableStructureResult`` per input ``ImagePayload``.

    Concurrent per-page dispatch is inherited from
    ``ConcurrentMapStage``; this class provides ``_process_one`` + the
    concurrency knob."""

    _thread_name: ClassVar[str] = "TableStage"
    _ordered: ClassVar[bool] = False
    """Pages re-sequence in the reducer, so yield in completion order: an ordered window
    parks finished pages behind its slowest head (see ``ConcurrentMapStage``)."""

    def __init__(
        self,
        config: TableConfig | None = None,
        *,
        onnx_runtime: OnnxLaunchPlan | OnnxRuntimeConfig | None = None,
        load_progress: ProgressRouter | ProgressSink | None = None,
    ) -> None:
        explicit_config = config is not None
        self._config = config or TableConfig()
        from chowder.onnx.planning import resolve_workload_runtime
        from chowder.pdf.onnx_contracts import OnnxWorkload

        self._onnx_runtime = resolve_workload_runtime(
            onnx_runtime,
            OnnxWorkload.DOCUMENT_TABLE_STRUCTURE,
            stage_window=self._config.concurrency if explicit_config else None,
        )
        self._concurrency = self._onnx_runtime.scheduling.stage_window

        # TATR is conditional on a table-like layout detection.  Keep its graph, 115 MB external
        # data sidecar, metadata, and native session cold until that path is actually reached.
        self._load_progress = load_progress
        self._runtime = LazyRuntime[_TableRuntime]("TATR table-structure artifacts")

    def _ensure_runtime(
        self,
    ) -> _TableRuntime:
        return self._runtime.get(self._load_runtime)

    @property
    def has_latched_artifact_failure(self) -> bool:
        return self._runtime.failed

    def _load_runtime(
        self,
    ) -> _TableRuntime:
        if self._config.artifact_path is not None:
            artifact_path = Path(str(self._config.artifact_path))
        else:
            from chowder.pdf.model_download import announcing_fetches, ensure_tatr_weights

            with announcing_fetches(self._load_progress, route="read_documents"):
                artifact_path = ensure_tatr_weights()
        meta = json.loads(artifact_path.with_suffix(".meta.json").read_text())
        id2label = {int(key): TableLabel(value) for key, value in meta["id2label"].items()}
        prep = meta["preprocessing"]
        runtime = (
            str(artifact_path),
            int(prep["shortest_edge"]),
            int(prep["longest_edge"]),
            _rgb_stats("image_mean", prep["image_mean"]),
            _rgb_stats("image_std", prep["image_std"]),
            float(prep["rescale_factor"]),
            id2label,
        )
        _log.info(
            "TableStage ready: model=%s, classes=%d, score_threshold=%.2f",
            meta.get("model_version", artifact_path.stem),
            len(id2label),
            self._config.score_threshold,
        )
        return runtime

    def _process_one(self, item: TableInput) -> TableOutput:
        """Single-item path used by both the serial and concurrent
        ``run()`` modes. Wraps row-local inference failures in an
        ``ErrorEnvelope``; systemic artifact/model initialization failures can propagate."""
        if isinstance(item, ErrorEnvelope):
            return item
        self._ensure_runtime()
        try:
            result = self._run_table(item.payload)
            # See LayoutStage._process_one for the cast rationale —
            # replace() preserves ``WorkUnit[ImagePayload]``; the runtime payload
            # is ``TableStructureResult``.
            return cast(TableOutput, item.replace(payload=result))
        except ModelArtifactError:
            raise
        except Exception as exc:
            # Record per-item subsystem failures on ErrorEnvelopes, as in LayoutStage.
            # ONNX Runtime offers no public exception base for a narrower catch.
            return ErrorEnvelope(
                item=item,
                exception=exc,
                stage_name=self.stage_name,
            )

    def _run_table(self, image: ImagePayload) -> TableStructureResult:
        # Native TATR owns preprocessing, inference and DETR postprocessing.
        # Python marshals RGB and wraps TableDetection results.
        from chowder._native import tatr_detect

        (
            artifact_path,
            shortest_edge,
            longest_edge,
            image_mean,
            image_std,
            rescale_factor,
            id2label,
        ) = self._ensure_runtime()

        # ``image.data`` is invariantly RGB (rendering.py builds it via ``frombytes("RGB", …)``), so
        # no ``convert("RGB")`` — that would just copy the full page for nothing.
        pil_image = image.data
        orig_w, orig_h = pil_image.size
        detections = tatr_detect(
            artifact_path,
            pil_image.tobytes(),  # row-major RGB, orig_w*orig_h*3
            orig_w,
            orig_h,
            shortest_edge,
            longest_edge,
            image_mean,
            image_std,
            rescale_factor,
            self._config.score_threshold,
            id2label,
            self._onnx_runtime.native_json,
        )
        return TableStructureResult(
            detections=tuple(detections),
            image_width=orig_w,
            image_height=orig_h,
        )
