"""PDF-specific Stages composing the page-grain pipeline.

The HYBRID path is composed of:

- ``ProbeStage``       — document page-tree probe and metadata
- ``DecomposeStage``   — doc PDF → per-page WorkUnit[Page]
- ``TriageStage``      — page → FAST / HYBRID / SCAN / EMPTY decision
- ``PageRouterStage``  — fan out by triage label

The HYBRID branch (a page that needs structural extraction) flows
through this sensor + model pipeline:

- ``RenderStage``         — page → page-image (shared via metadata)
- ``TextExtractStage``    — pdfium per-char text data (always-on sensor)
- ``BitmapRectsStage``     — pdfium image XObject bboxes (always-on sensor)
- ``LayoutStage``         — heron ONNX → 17-class layout regions
- ``TableStage``          — TATR ONNX per crop, invoked within assembly
- ``AssemblyStage``       — joins all sensors → ``WorkUnit[PageResult]``; runs
                            OCR INLINE (owns an ``OCRStage``, applies the pure
                            ``compute_ocr_targets`` policy) rather than as a
                            fan-out explode/reduce DAG — see its module docstring
                            (tail of the HYBRID branch)
- ``ReducerStage`` — N×PageResult per doc → ``WorkUnit[DocumentEnvelope]``
                             (tail of the full pipeline)

Stages exchange typed data and may acquire models or retain runtime state; see individual
module docstrings for I/O contracts.

See:
- ``src/pdf/mod.rs`` for the design.
- ``src/pdf/assembly/mod.rs`` for the sensor-graph rationale.
- ``python/chowder/pdf/stages/triage.py`` for the page-routing stage.
- ``python/chowder/pipeline/pipeline.py`` for the Stage contract.
"""

from chowder.pdf.stages.assembly import AssemblyConfig, AssemblyStage
from chowder.pdf.stages.bitmap_rects import BitmapRectsConfig, BitmapRectsStage
from chowder.pdf.stages.decompose import DecomposeStage
from chowder.pdf.stages.empty_page import EmptyPageStage
from chowder.pdf.stages.fast_parse import FastParseStage
from chowder.pdf.stages.layout import LayoutConfig, LayoutStage
from chowder.pdf.stages.ocr import OCRConfig, OCRStage
from chowder.pdf.stages.page_router import (
    EMPTY_CHANNEL,
    ERROR_CHANNEL,
    FAST_CHANNEL,
    HYBRID_CHANNEL,
    PageRouterStage,
)
from chowder.pdf.stages.reduce import ReducerStage
from chowder.pdf.stages.render import RenderConfig, RenderStage
from chowder.pdf.stages.table import TableConfig, TableStage
from chowder.pdf.stages.text_extract import TextExtractConfig, TextExtractStage
from chowder.pdf.stages.triage import ProbeStage, TriageConfig, TriageStage
from chowder.pdf.types import TriageDecision

__all__ = [
    "EMPTY_CHANNEL",
    "ERROR_CHANNEL",
    "FAST_CHANNEL",
    "HYBRID_CHANNEL",
    "AssemblyConfig",
    "AssemblyStage",
    "BitmapRectsConfig",
    "BitmapRectsStage",
    "DecomposeStage",
    "EmptyPageStage",
    "FastParseStage",
    "LayoutConfig",
    "LayoutStage",
    "OCRConfig",
    "OCRStage",
    "PageRouterStage",
    "ProbeStage",
    "ReducerStage",
    "RenderConfig",
    "RenderStage",
    "TableConfig",
    "TableStage",
    "TextExtractConfig",
    "TextExtractStage",
    "TriageConfig",
    "TriageDecision",
    "TriageStage",
]
