"""Share a HYBRID page's base raster and DPI through WorkUnit metadata.

Downstream sensors reuse this raster; assembly may render again at higher DPI for OCR.
Triage thumbnails are separate renders. This stage uses bounded concurrency and turns
failures into ErrorEnvelopes. See
``src/pdf/assembly/mod.rs`` for the stage graph.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, ClassVar, cast

from chowder._cancel import QueryCancelledError
from chowder.pdf.rendering import render_page_to_image
from chowder.pdf.types import ImagePayload, Page
from chowder.pipeline import ErrorEnvelope, WorkUnit
from chowder.pipeline.concurrent_map import ConcurrentMapStage

_log = logging.getLogger(__name__)

RenderInput = WorkUnit[Page] | ErrorEnvelope[Any]
RenderOutput = WorkUnit[ImagePayload] | ErrorEnvelope[Any]


@dataclass(frozen=True, slots=True)
class RenderConfig:
    """Runtime knobs for ``RenderStage``."""

    concurrency: int | None = None
    """Pages rendered at once (the ``ConcurrentMapStage`` in-flight bound). ``None`` follows the
    render pool: one in flight per render worker (``chowder.pdf._render_pool``), or one when
    rendering in-process. A page render takes 10 to 400 ms and this stage was the serial chain's
    longest link once rendering left the pdfium lock (42s busy over a 552-page corpus with one in
    flight); with the pool, in-flight renders proceed in parallel processes."""

    dpi: float = 144.0
    """Render DPI. 144 (= scale 2.0 on pdfium) is chowder's default —
    legible text for human inspection (visualize tools, debug PNGs)
    and enough detail for downstream ML consumption (heron layout was
    trained at this scale; OCR needs ≥150 DPI on small fonts but
    handles 144 acceptably). Override per-pipeline if your downstream
    consumers want a different fixed scale."""


class RenderStage(ConcurrentMapStage[RenderInput, RenderOutput]):
    """Page → ImagePayload. Renders once per page; downstream stages share
    the result via ``WorkUnit.metadata["page_image"]``.

    Stateless; the render is per-page and parallelizes naturally — the bounded-in-flight,
    completion-order loop is ``ConcurrentMapStage``'s (``src/pipeline_rt.rs``) and the render
    itself is ``render_page_to_image``, which prefers a render-pool worker and otherwise the page
    the pipeline's shared session already holds."""

    _thread_name: ClassVar[str] = "chowder-render"
    _ordered: ClassVar[bool] = False
    """Pages re-sequence in the reducer, so yield in completion order: an ordered window
    parks finished pages behind its slowest head (see ``ConcurrentMapStage``)."""

    def __init__(self, config: RenderConfig | None = None) -> None:
        self._config = config or RenderConfig()
        if self._config.concurrency is not None:
            self._concurrency = max(1, self._config.concurrency)
        else:
            from chowder.pdf._render_pool import workers_configured

            self._concurrency = max(1, workers_configured())

    def _process_one(self, item: RenderInput) -> RenderOutput:
        if isinstance(item, ErrorEnvelope):
            return item
        pdf_bytes = item.payload.pdf_bytes
        dpi = self._config.dpi
        try:
            pil = render_page_to_image(
                pdf_bytes, dpi=dpi, session=item.metadata.get("page_session")
            )
        except QueryCancelledError:
            raise
        except Exception as exc:
            return ErrorEnvelope(item=item, exception=exc, stage_name=self.stage_name)
        return cast(
            RenderOutput,
            item.replace(
                payload=ImagePayload(pil),
                metadata={
                    **item.metadata,
                    "page_image": pil,
                    "page_pdf_bytes": pdf_bytes,
                    "render_dpi": dpi,
                },
            ),
        )
