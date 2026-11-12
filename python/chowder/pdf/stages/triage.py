"""Classify pages using pdfium pre-checks and batched native CNN inference.

EMPTY and SCAN decisions bypass the CNN; scans continue through HYBRID downstream.
Other pages use 224x224 thumbnails and the routing head of the bundled model.
The threshold comes from its catalog-pinned routing ``config.json`` unless overridden.
Buffered thumbnails flush before pre-check decisions or errors to preserve stream
positions. Native inference owns preprocessing and sigmoid evaluation.
"""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, cast

from chowder._cancel import QueryCancelledError
from chowder._native import PageTextSession, run_native_stage
from chowder.pdf._pdfium import libpdfium_path, native_pdfium
from chowder.pdf.model_download import (
    TRIAGE_GRAPH,
    TRIAGE_THRESHOLD,
    ensure_model,
)
from chowder.pdf.types import Page, PageClass, TriageDecision
from chowder.pipeline import ErrorEnvelope, Stage, WorkUnit
from chowder.pipeline.concurrent_map import ConcurrentMapStage

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage

    from chowder.model_runtime import OnnxRuntimeConfig
    from chowder.onnx.planning import OnnxLaunchPlan

_log = logging.getLogger(__name__)

TriageInput = WorkUnit[Page] | ErrorEnvelope[Any]
TriageOutput = WorkUnit[Page] | ErrorEnvelope[Any]


# Model I/O constants — pinned by the v2 export. Verified against the
# ONNX graph's input/output shapes at session-init time.
_IMAGE_SIZE: int = 224

# ImageNet normalization stats — applied at preprocessing time. Match
# the training data loader exactly (see chowder-triage-model/cnn_v2/data.py).
_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True, slots=True)
class TriageConfig:
    """Runtime knobs for ``TriageStage``.

    All defaults match the bundled v2 deploy artifact; override only
    when intentionally diverging (calibration sweeps, FPR/FN trade-off
    experiments).
    """

    batch_size: int = 32
    """How many CNN-eligible pages to buffer before calling
    ``session.run()``. 32 is the sweet spot from
    ``chowder-triage-model/scripts/bench_onnx.py``: per-image latency at
    batch=32 is ~10× lower than at batch=1, and larger batches show
    diminishing returns. Does not affect EMPTY/SCAN throughput — those
    flush through the pre-check without entering the buffer."""

    scan_image_area_threshold: float = 0.95
    """Minimum image-area fraction for the full-page ``pdfium_scan`` classification.
    Other zero-character pages with image/vector objects also commit SCAN,
    with source ``pdfium_no_text``, because FAST cannot recover their content."""

    threshold_override: float | None = None
    """If set, use this τ instead of the value in the catalog routing config.
    Primarily for calibration sweeps + ablation."""


class TriageStage(Stage[TriageInput, TriageOutput]):
    """Classify each page FAST vs HYBRID (or EMPTY/SCAN via pdfium).

    Resolves artifacts at init; native inference initializes its session lazily.

    Passes ``ErrorEnvelope`` items through untouched; wraps own
    classification failures in a new ``ErrorEnvelope``.
    """

    def __init__(
        self,
        config: TriageConfig | None = None,
        *,
        onnx_runtime: OnnxLaunchPlan | OnnxRuntimeConfig | None = None,
    ) -> None:
        explicit_config = config is not None
        self._config = config or TriageConfig()
        from chowder.onnx.planning import resolve_workload_runtime
        from chowder.pdf.onnx_contracts import OnnxWorkload

        self._onnx_runtime = resolve_workload_runtime(
            onnx_runtime,
            OnnxWorkload.DOCUMENT_TRIAGE,
            batch_size=self._config.batch_size if explicit_config else None,
        )
        scheduling = self._onnx_runtime.scheduling
        if scheduling.batch_size is not None:
            self._config = replace(self._config, batch_size=scheduling.batch_size)

        onnx_path = ensure_model(TRIAGE_GRAPH)
        threshold_path = ensure_model(TRIAGE_THRESHOLD)

        # Native triage owns normalization, batched inference and sigmoid on 224×224 thumbnails.
        # Automatic policy prefers CPU over CoreML (handoff measured slower); CUDA remains
        # eligible. The resolved ONNX launch plan selects the actual providers.
        self._model_path: str = str(onnx_path)

        # The explicit threshold override wins; otherwise read tau from the training
        # export’s routing config and ignore its diagnostic fields.
        threshold_payload = json.loads(threshold_path.read_text())
        self._threshold: float = (
            self._config.threshold_override
            if self._config.threshold_override is not None
            else float(threshold_payload["tau"])
        )
        # Carry the artifact name on each TriageDecision; revision identity is resolved separately.
        self._model_version: str = "triage-cnn"

        _log.info(
            "TriageStage ready: model=%s τ=%.4f batch=%d",
            self._model_version,
            self._threshold,
            self._config.batch_size,
        )

    __native_stage__: ClassVar[str] = "triage"

    def run(self, stream: Iterable[TriageInput]) -> Iterator[TriageOutput]:
        """Run native batched triage, flushing buffered thumbnails before decisions, errors
        or end-of-stream to preserve their stream positions.
        """
        return iter(run_native_stage(self, stream))

    def _classify_or_render(
        self, page: Page, metadata: Mapping[str, Any] | None = None
    ) -> tuple[TriageDecision | PILImage, PageTextSession]:
        """Reuse ProbeStage's decision/thumbnail and page session when present; otherwise
        probe the page and retain its session for downstream stages.
        """
        if metadata is not None and "triage_probe" in metadata:
            return metadata["triage_probe"], metadata["page_session"]
        return _pdfium_classify_or_render(
            page,
            scan_image_area_threshold=self._config.scan_image_area_threshold,
            image_size=_IMAGE_SIZE,
        )

    def _infer_batch(self, thumbs: list[bytes]) -> list[float]:
        """Compute routing probabilities for concatenated RGB thumbnails in one native call.

        Native inference owns normalization and sigmoid. Session failures raise so the caller
        can envelope the whole affected batch.
        """
        from chowder._native import triage_route_batch

        return cast(
            "list[float]",
            triage_route_batch(
                self._model_path,
                b"".join(thumbs),
                len(thumbs),
                _MEAN,
                _STD,
                self._onnx_runtime.native_json,
            ),
        )

    def _preprocess(self, thumbnail: PILImage) -> bytes:
        """Return row-major RGB bytes; native inference builds and normalizes the tensor."""
        return thumbnail.tobytes()


class ProbeStage(ConcurrentMapStage[TriageInput, TriageInput]):
    """Probe pages concurrently and store page_session and triage_probe in unit metadata.

    Completion order is allowed: downstream reducers re-sequence pages. Triage consumes
    these prepared probes while batching eligible thumbnails for native inference.
    """

    _thread_name: ClassVar[str] = "chowder-probe"
    _ordered: ClassVar[bool] = False
    """Pages re-sequence in the reducer, so yield in completion order: an ordered window
    parks finished pages behind its slowest head (see ``ConcurrentMapStage``)."""

    def __init__(
        self, config: TriageConfig | None = None, *, concurrency: int | None = None
    ) -> None:
        self._config = config or TriageConfig()
        if concurrency is None:
            import os

            concurrency = max(2, min(8, (os.cpu_count() or 4) // 2))
        self._concurrency = max(1, concurrency)

    def _process_one(self, item: TriageInput) -> TriageInput:
        if isinstance(item, ErrorEnvelope):
            return item
        try:
            probe, session = _pdfium_classify_or_render(
                item.payload,
                scan_image_area_threshold=self._config.scan_image_area_threshold,
                image_size=_IMAGE_SIZE,
            )
        except QueryCancelledError:
            raise
        except Exception as exc:
            return ErrorEnvelope(item=item, exception=exc, stage_name=self.stage_name)
        return item.replace(
            metadata={**item.metadata, "page_session": session, "triage_probe": probe}
        )


# Pdfium helpers — module-level so tests can exercise the pre-check
# in isolation, without spinning up an ONNX session.


@dataclass(frozen=True, slots=True)
class _PageStats:
    """The pdfium signals the EMPTY/SCAN pre-check needs. Computed in a
    single object-walk + textpage query off an open ``PdfPage`` handle."""

    text_count: int
    image_count: int
    image_area_sum: float
    page_area: float
    char_count: int
    graphic_count: int = 0
    """Vector page objects (paths + shadings). Load-bearing for the EMPTY pre-check: outlined
    text (glyphs converted to paths — print-ready PDFs, design-tool covers) and vector diagrams
    have ZERO text/image objects and zero chars, and were committed EMPTY without this counter —
    the page's visible content silently absent, indistinguishable from a blank page. A vector-only
    page must commit SCAN and route HYBRID, where OCR can read outlined text."""


def _pdfium_classify_or_render(
    page: Page,
    *,
    scan_image_area_threshold: float,
    image_size: int = _IMAGE_SIZE,
    jpeg_quality: int = 85,
) -> tuple[TriageDecision | PILImage, PageTextSession]:
    """Return a pre-check decision or CNN thumbnail together with the shared page session.

    EMPTY/SCAN skips rendering. Deferred pages use the configured thumbnail scale,
    LANCZOS resizing and JPEG round-trip to match the model's training input.
    """
    # Hold the page for probing and downstream in-process work. CNN rendering reuses
    # it only in the fallback; the default render pool reloads the bytes in a worker.
    session = native_pdfium(lambda: PageTextSession(libpdfium_path(), page.pdf_bytes))
    try:
        result = _classify_or_render_held(
            page,
            session,
            scan_image_area_threshold=scan_image_area_threshold,
            image_size=image_size,
            jpeg_quality=jpeg_quality,
        )
    except BaseException:
        session.close()
        raise
    # The session is returned OPEN and becomes the page's shared pdfium document: the native
    # triage stage stores it in ``WorkUnit.metadata["page_session"]`` for text extraction,
    # bitmap rects, assembly/fast parse, and in-process render fallbacks. Pool renders
    # load their own document in the worker. The last user closes it (assembly / fast parse /
    # the empty-page stage); the session's own ``Drop`` is the backstop for error paths.
    return result, session


def _classify_or_render_held(
    page: Page,
    session: PageTextSession,
    *,
    scan_image_area_threshold: float,
    image_size: int,
    jpeg_quality: int,
) -> TriageDecision | PILImage:
    from PIL import Image as _PIL

    text_count, image_count, image_area_sum, page_area, char_count, graphic_count, w_pt, h_pt = (
        _native_page_stats_held(session)
    )
    verdict = _classify_from_stats(
        _PageStats(
            text_count=text_count,
            image_count=image_count,
            image_area_sum=image_area_sum,
            page_area=page_area,
            char_count=char_count,
            graphic_count=graphic_count,
        ),
        scan_image_area_threshold,
    )
    if verdict is not None:
        return verdict

    target_scale = image_size / max(w_pt, h_pt)
    from chowder.pdf._render_pool import render_via_pool

    width, height, rgb_bytes = render_via_pool(
        page.pdf_bytes, target_scale, lambda: native_pdfium(lambda: session.render(target_scale))
    )
    pil = _PIL.frombytes("RGB", (width, height), rgb_bytes)

    if pil.size != (image_size, image_size):
        pil = pil.resize((image_size, image_size), _PIL.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    buf.seek(0)
    return _PIL.open(buf).convert("RGB")


_PageStatsTuple = tuple[int, int, float, float, int, int, float, float]


def _native_page_stats_held(session: PageTextSession) -> _PageStatsTuple:
    """Pre-check signals over the page session already holds — no second document load."""

    def _call() -> _PageStatsTuple:
        return session.stats()

    return native_pdfium(_call)


def _classify_from_stats(
    stats: _PageStats, scan_image_area_threshold: float
) -> TriageDecision | None:
    """Pure decision: produce EMPTY / SCAN / None (defer to CNN) from
    the pre-check signals. No pdfium calls — easy to unit-test."""
    if (
        stats.text_count == 0
        and stats.image_count == 0
        and stats.char_count == 0
        and stats.graphic_count == 0  # vector-only pages are content, never EMPTY
    ):
        return TriageDecision(label=PageClass.EMPTY, source="pdfium_empty")

    if stats.text_count == 0 and stats.char_count == 0 and stats.page_area > 0:
        image_area_fraction = min(1.0, stats.image_area_sum / stats.page_area)
        if image_area_fraction >= scan_image_area_threshold:
            return TriageDecision(label=PageClass.SCAN, source="pdfium_scan")

    # FAST only reads extractable text. The CNN cannot make it recover outlined
    # text or scans with margins, even when their thumbnail looks like plain prose.
    if stats.char_count == 0 and (stats.image_count > 0 or stats.graphic_count > 0):
        return TriageDecision(label=PageClass.SCAN, source="pdfium_no_text")

    return None
