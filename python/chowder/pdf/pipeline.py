"""Canonical PDF pipeline factory — the single source of truth for the
production HYBRID DAG.

The 13-node DAG (Decompose -> Probe -> Triage -> PageRouter -> {FastParse | Render ->
TextExtract -> BitmapRects -> Layout -> Assembly | EmptyPage} ->
Reducer, with an errors passthrough) is shared by benchmarks, visualization tools,
and embedding applications through this factory.

``build_pdf_pipeline()`` instantiates every Stage from one exact ONNX function plan. Triage is
unconditional and resolves its small graph immediately; conditional Heron, TATR, and OCR artifacts
resolve only when routing first reaches them. Native ``ort`` sessions remain lazy until the first
inference. Build once per exact plan and reuse the ``Pipeline`` across documents (the native flume
runtime drives it).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from chowder.pdf.model_download import announcing_fetches
from chowder.pdf.onnx_contracts import OnnxWorkload
from chowder.pdf.stages import (
    EMPTY_CHANNEL,
    ERROR_CHANNEL,
    FAST_CHANNEL,
    HYBRID_CHANNEL,
    AssemblyConfig,
    AssemblyStage,
    BitmapRectsStage,
    DecomposeStage,
    EmptyPageStage,
    FastParseStage,
    LayoutStage,
    PageRouterStage,
    ProbeStage,
    ReducerStage,
    RenderConfig,
    RenderStage,
    TextExtractStage,
    TriageStage,
)
from chowder.pipeline import IdentityStage, Pipeline
from chowder.pipeline.pipeline import DagNode

if TYPE_CHECKING:
    from chowder._progress import ProgressRouter, ProgressSink
    from chowder.model_runtime import OnnxRuntimeConfig
    from chowder.onnx.planning import OnnxFunctionPlan, OnnxRuntimeState

#: Display-only SQL entry-point hint. Importing _source_kinds would initialize
#: chowder.arrow and pull pyarrow into this otherwise lightweight factory.
_PARSE_ROUTE = "read_documents"


def build_pdf_pipeline(
    *,
    progress: ProgressRouter | ProgressSink | None = None,
    onnx_runtime: OnnxRuntimeState | OnnxRuntimeConfig | None = None,
) -> Pipeline:
    """Construct the canonical production HYBRID PDF pipeline DAG.

    Triage classifies each page; the router fans pages to the FAST text-only
    branch, the HYBRID layout+table+OCR branch, or the EMPTY sink; the reducer
    folds per-page results back into one document. See module docstring for the
    one-build-per-exact-plan cost note.

    ``progress`` narrates the part of that cost which happens HERE, and the distinction matters:
    triage resolves its graph in ``__init__`` because every content-bearing PDF reaches it.
    Conditional Heron/TATR/OCR stages keep only their exact plan at construction and call
    ``ensure_model`` on first routed work. The ``ort::Session`` for each is then built lazily in
    Rust (``src/pdf/models/triage.rs``, ``heron.rs``, ``tatr.rs``, the OCR pair). A FAST-only
    document therefore downloads or loads none of the conditional models. What gets narrated is
    the actual cold fetch; native session construction lands inside the first relevant page's work,
    under a Documents bar that is already on screen.

    Each fetch announces itself inside ``ensure_model``; this factory supplies the requesting
    route. Keep progress around actual fetches rather than Stage construction.
    """
    from chowder.onnx.planning import normalize_onnx_runtime_state
    from chowder.pdf.onnx_contracts import OnnxOperation
    from chowder.runtime.allocator import limit_malloc_arenas

    # Before the stage threads exist: the parse's peak resident size on glibc is retained arena
    # memory, not live pages (see ``chowder.runtime.allocator``).
    limit_malloc_arenas()
    state = normalize_onnx_runtime_state(onnx_runtime, load_progress=progress)
    function_plan = state.resolve(OnnxOperation.READ_DOCUMENTS)
    with announcing_fetches(progress, route=_PARSE_ROUTE):
        return _dag(function_plan, load_progress=state.load_progress)


def _dag(
    function_plan: OnnxFunctionPlan,
    *,
    load_progress: ProgressRouter | ProgressSink | None = None,
) -> Pipeline:
    from chowder.pdf._render_pool import configure_default_workers, workers_configured

    scheduling = function_plan.parse_scheduling
    configure_default_workers(scheduling.render_workers)
    render_workers = workers_configured()
    return Pipeline.from_dag(
        {
            "decompose": DagNode(DecomposeStage()),
            "probe": DagNode(
                ProbeStage(concurrency=scheduling.probe_concurrency), after=("decompose",)
            ),
            "triage": DagNode(
                TriageStage(onnx_runtime=function_plan.workload(OnnxWorkload.DOCUMENT_TRIAGE)),
                after=("probe",),
            ),
            "router": DagNode(PageRouterStage(), after=("triage",)),
            "fast": DagNode(FastParseStage(), after=("router",), channel=FAST_CHANNEL),
            "render": DagNode(
                RenderStage(RenderConfig(concurrency=max(1, render_workers))),
                after=("router",),
                channel=HYBRID_CHANNEL,
            ),
            "text_extract": DagNode(TextExtractStage(), after=("render",)),
            "bitmap_rects": DagNode(BitmapRectsStage(), after=("text_extract",)),
            "layout": DagNode(
                LayoutStage(
                    onnx_runtime=function_plan.workload(OnnxWorkload.DOCUMENT_LAYOUT),
                    load_progress=load_progress,
                ),
                after=("bitmap_rects",),
            ),
            "assembly": DagNode(
                AssemblyStage(
                    AssemblyConfig(
                        concurrency=scheduling.assembly_concurrency,
                        persistent_workers=scheduling.assembly_persistent_workers,
                    ),
                    onnx_plan=function_plan,
                    load_progress=load_progress,
                ),
                after=("layout",),
            ),
            "empty": DagNode(EmptyPageStage(), after=("router",), channel=EMPTY_CHANNEL),
            # Adapt ERROR_CHANNEL to the reducer’s default channel. The reducer accounts for
            # failed page sequences and emits placeholders, preserving page counts and allowing
            # partially failed documents to complete without waiting for stream end.
            "errors": DagNode(IdentityStage(), after=("router",), channel=ERROR_CHANNEL),
            "reduce": DagNode(
                ReducerStage(),
                after=("assembly", "fast", "empty", "errors"),
            ),
        }
    )
