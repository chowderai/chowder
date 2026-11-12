"""Download + cache ML model artifacts for HYBRID-path Stages.

Model stages resolve weight files through ``ensure_model(target_id) -> Path``, where ``target_id``
names one file of the packaged release catalog. Triage resolves its graph at pipeline construction;
conditional layout, table, and OCR stages resolve artifacts only when routed work needs them.

The catalog owns each file's content identity; the configured artifact source serves its bytes into
the shared release-artifact cache selected by ``CHOWDER_MODEL_CACHE_DIR``'s parent. The resolver
owns freshness, verification, cache layout, publication, and download failures.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Final

from chowder.runtime.artifact_progress import (
    ProgressTarget,
    announcing_artifact_downloads,
    current_artifact_progress,
)
from chowder.runtime.model_artifact import ArtifactMismatch, ArtifactResolutionError
from chowder.runtime.release_catalog import (
    release_catalog,
    resolve_release_file,
    validate_release_compatibility,
)

_log = logging.getLogger(__name__)


class ModelArtifactError(RuntimeError):
    """A systemic managed-model resolution failure, not a row-local inference failure.

    PDF stages deliberately isolate malformed-page and inference failures into ``ErrorEnvelope``
    rows. A missing, unauthenticated, or corrupt managed artifact is different: every routed page
    would fail identically, so the query must surface the actionable cause instead of manufacturing
    an incomplete document and retrying the same download for each page.
    """


class ModelArtifactMismatch(ModelArtifactError):
    """A resolved PDF model file does not match its declared content identity."""


TRIAGE_GRAPH: Final = "document.triage.graph"
"""6 MB FP32 ONNX classifier consumed by ``TriageStage``. Decides FAST vs HYBRID from a 224×224
page thumbnail; see ``chowder/pdf/stages/triage.py``."""

TRIAGE_THRESHOLD: Final = "document.triage.threshold"
"""Glancelot runtime ``config.json``, including threshold and validation metrics for
``TRIAGE_GRAPH``. Loaded by ``TriageStage`` at init so deployment τ tracks the model artifact."""

LAYOUT_GRAPH: Final = "document.layout.graph"
"""The Heron layout-detector weights used by ``LayoutStage``: the docling team's ONNX export. We run
it via ``onnxruntime`` directly — no docling Python library dependency."""

LAYOUT_CONFIG: Final = "document.layout.config"
"""Label/config contract paired with :data:`LAYOUT_GRAPH`."""

OCR_DETECTOR: Final = "document.ocr.detector"
OCR_DETECTOR_MNN: Final = "document.ocr.detector-mnn"
OCR_RECOGNIZER: Final = "document.ocr.recognizer"
OCR_RECOGNIZER_MNN: Final = "document.ocr.recognizer-mnn"
OCR_DICTIONARY: Final = "document.ocr.dictionary"
"""RapidOCR PP-OCRv5 detection/recognition (ONNX and MNN builds) and its English dictionary."""

TABLE_TATR: Final = "document.table.tatr"
"""TATR is one co-located install group (graph, external tensor data, metadata, license and
provenance): ONNX resolves external data relative to its graph."""

_LAYOUT_TARGETS: Final = (LAYOUT_GRAPH, LAYOUT_CONFIG)
_OCR_TARGETS: Final = (
    OCR_DETECTOR,
    OCR_DETECTOR_MNN,
    OCR_RECOGNIZER,
    OCR_RECOGNIZER_MNN,
    OCR_DICTIONARY,
)
_COMPATIBLE: Final = {
    target_id: targets for targets in (_LAYOUT_TARGETS, _OCR_TARGETS) for target_id in targets
}


@contextlib.contextmanager
def announcing_fetches(progress: ProgressTarget, *, route: str) -> Iterator[None]:
    """Attach document-model resolution to the shared artifact narration scope."""

    with announcing_artifact_downloads(progress, route=route):
        yield


def _pdf_artifact_error(error: ArtifactResolutionError) -> ModelArtifactError:
    error_type = (
        ModelArtifactMismatch if isinstance(error, ArtifactMismatch) else ModelArtifactError
    )
    return error_type(f"chowder model-download: {error}")


def catalog_sha256(target_id: str, role: str | None = None) -> str:
    """The catalog's content hash for one file of ``target_id`` (its only file, or ``role``)."""

    try:
        return release_catalog().variant(target_id).selected_file(role).sha256
    except RuntimeError as error:
        raise ValueError(
            f"release target {target_id!r} has no single file with role {role!r}"
        ) from error


def ensure_model(target_id: str) -> Path:
    """Return the verified on-disk path of a single-file managed target, downloading if needed."""

    try:
        compatible = _COMPATIBLE.get(target_id)
        if compatible is not None:
            validate_release_compatibility(*compatible)
        return resolve_release_file(target_id, progress=current_artifact_progress())
    except ArtifactResolutionError as error:
        raise _pdf_artifact_error(error) from error


def ensure_tatr_weights() -> Path:
    """Resolve the complete TATR install group and return its ONNX graph."""

    try:
        return resolve_release_file(TABLE_TATR, role="graph", progress=current_artifact_progress())
    except ArtifactResolutionError as error:
        raise _pdf_artifact_error(error) from error
