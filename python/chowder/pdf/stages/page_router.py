"""Route triaged pages to FAST, HYBRID, EMPTY or error channels.

Scans use HYBRID with a full-page OCR target. Upstream errors use an explicit channel
so DAG wiring preserves them through the final reducer.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, ClassVar

from chowder._native import run_native_stage
from chowder.pdf.types import Page
from chowder.pipeline import ErrorEnvelope, Stage, Tagged, WorkUnit

PageRouterInput = WorkUnit[Page] | ErrorEnvelope[Any]
PageRouterOutput = Tagged[WorkUnit[Page] | ErrorEnvelope[Any]]

FAST_CHANNEL = "fast"
HYBRID_CHANNEL = "hybrid"
EMPTY_CHANNEL = "empty"
ERROR_CHANNEL = "error"


class PageRouterStage(Stage[PageRouterInput, PageRouterOutput]):
    """Routes each page by its triage label.

    Expects upstream to have attached a ``TriageDecision`` on
    ``WorkUnit.metadata["triage"]``. A page without that metadata is a
    programmer error — we wrap it in an ``ErrorEnvelope`` tagged to the
    ``error`` channel rather than silently misroute.
    """

    __native_stage__: ClassVar[str] = "page_router"
    """The routing runs in Rust (``src/pdf/parse/stages.rs``); see ``EmptyPageStage`` for
    the seam."""

    def run(self, stream: Iterable[PageRouterInput]) -> Iterator[PageRouterOutput]:
        """Route each page to its triage label's channel — implemented in
        ``src/pdf/parse/stages.rs``.

        Yields ``Tagged`` so the Python drivers demux exactly as they always have; the flume runtime
        routes the same carriers without the wrapper."""
        return iter(run_native_stage(self, stream))
