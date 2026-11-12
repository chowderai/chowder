"""``EmptyPageStage`` — emit an empty ``PageResult`` for EMPTY-routed pages.

Pages routed here by ``PageRouterStage`` were classified ``EMPTY`` by
``TriageStage`` (zero pdfium content objects — no text, no images, no
graphics). They need no rendering, no layout, no OCR — but they do
need to flow through ``ReducerStage`` so the assembled
``DocumentEnvelope`` reports an accurate ``page_count`` and the page
indices line up with the input PDF (callers downstream rely on
``env.pages[i]`` being the i-th page of the source).

What this stage does **not** do:

  - Render the page (no bitmap allocation).
  - Open the textpage (no pdfium call).
  - Inspect contents (the EMPTY classification is the contract).

If a downstream consumer needs to distinguish "blank page" from
"missing page", they should check ``page_result.route == "EMPTY"``.
Routing is recorded explicitly; content emptiness and observability
fields such as ``worker_id`` do not identify the producing route.

Stateless.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, ClassVar

from chowder._native import run_native_stage
from chowder.pdf.types import Page, PageResult
from chowder.pipeline import ErrorEnvelope, Stage, WorkUnit

EmptyPageInput = WorkUnit[Page] | ErrorEnvelope[Any]
EmptyPageOutput = WorkUnit[PageResult] | ErrorEnvelope[Any]


class EmptyPageStage(Stage[EmptyPageInput, EmptyPageOutput]):
    """Wraps every EMPTY-routed ``WorkUnit[Page]`` into a
    ``WorkUnit[PageResult]`` carrying an empty content list. Preserves
    the unit's ``sequence`` / ``parent_id`` / ``total_in_parent`` so
    ``ReducerStage`` sees a complete set of pages.

    Accepts either ``WorkUnit[Page]`` (primary) or ``ErrorEnvelope``
    (upstream errors pass through unchanged)."""

    __native_stage__: ClassVar[str] = "empty_page"
    """The behavior runs in Rust (``src/pdf/parse/stages.rs``) — the flume runtime drives
    it item by item instead of iterating ``run()``. ``run()`` below is a thin delegation
    to it — there is no second implementation."""

    def run(self, stream: Iterable[EmptyPageInput]) -> Iterator[EmptyPageOutput]:
        """Wrap each EMPTY-routed page as a content-free ``PageResult`` — implemented in
        ``src/pdf/parse/stages.rs``. The page still has to FLOW so the reducer counts it."""
        return iter(run_native_stage(self, stream))
