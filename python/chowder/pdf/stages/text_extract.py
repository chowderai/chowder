"""``TextExtractStage`` — per-character text data from pdfium's
textpage layer.

Always-on sensor in the HYBRID branch. Emits a ``TextExtractResult``
per page carrying one ``TextToken`` per geometry-bearing glyph, with bbox
in canonical assembly pixel coords (``BBoxPx``: ``(l, t, r, b)``,
top-left origin).

Unsafe control/noncharacter text is sanitized at extraction without dropping the glyph record.
Those records carry ``text=""`` and ``sanitized=True`` so output stays clean, spacing and line
geometry remain intact, and OCR coverage decisions do not mistake the placeholder for readable
text. Whitespace-only records are omitted, preserving the established token contract.

## Why per-char instead of per-text-run

Pdfium exposes two text surfaces:

- **Page-object stream** — `page.get_objects()` returns one entry per
  text-drawing operator (a "text-run" — whatever chunk the producer
  chose to draw together). Walks in *draw order*; doesn't dedup
  stroke-twin rendering (where each visible char is drawn twice for
  outline + fill) or merge per-character placement. Bboxes are per
  text-run.

- **Textpage** — `page.get_textpage()` is pdfium's logical-text
  layer. It processes the content stream into a sequence of *unique*
  characters at unique positions, in reading order, with CMap
  unicode mappings applied and stroke twins deduplicated. Per-char
  bboxes via ``count_chars()`` + ``get_charbox(i)``.

The textpage view is what downstream joins want. The per-text-run
view introduces dedup + reading-order problems we'd otherwise have
to redo ourselves (and got wrong: see bug #43 — page-header
timestamps coming out as ``"26 4/2 /2 /2 /26 07 4/ 1 1 07 PM PM : ,"``
when the producer rendered text with stroke + fill). Centroid-based
char-in-region predicates (page-assembly.md §"Architectural
invariant: lossless, non-duplicating partitioning") are the
canonical join discipline.

Per-character extraction is the single path.

## Output contract

``TextExtractResult.chars`` carries the per-page char list.
Downstream consumers:

- ``compute_ocr_targets`` — uses centroid-in-region as the "is this
  layout region populated?" predicate for rule 2.
- ``AssemblyStage`` — same predicate, plus the lossless invariant
  ``n_chars_in_page == n_chars_assigned + n_chars_unassigned``.

Stamped on ``WorkUnit.metadata["text_extract"]``; payload (the
rendered ``ImagePayload``) passes through unchanged so the DAG can fan
parallel sensor stages out from a shared parent and join them by
``unit_id``.

Stateless after init.

See ``chowder.pdf.text.extract_page_tokens`` for the underlying glyph-iteration helper.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

from chowder._native import PageTextSession, run_native_stage
from chowder.pdf.text import extract_page_tokens
from chowder.pdf.types import ImagePayload, TextExtractResult
from chowder.pipeline import ErrorEnvelope, Stage, WorkUnit

_log = logging.getLogger(__name__)

TextExtractInput = WorkUnit[ImagePayload] | ErrorEnvelope[Any]
TextExtractOutput = WorkUnit[ImagePayload] | ErrorEnvelope[Any]


@dataclass(frozen=True, slots=True)
class TextExtractConfig:
    """Runtime knobs for ``TextExtractStage``.

    ``pdf_bytes_metadata_key`` lets the stage read the original
    single-page PDF bytes from ``WorkUnit.metadata`` when the payload
    has already been upgraded to ``ImagePayload`` by ``RenderStage``. The
    default ``"page_pdf_bytes"`` is what ``RenderStage`` writes when
    it's wired upstream of this Stage."""

    pdf_bytes_metadata_key: str = "page_pdf_bytes"


class TextExtractStage(Stage[TextExtractInput, TextExtractOutput]):
    """Page → ``TextExtractResult`` (per-char) on metadata.

    Reads single-page PDF bytes from ``metadata[pdf_bytes_metadata_key]``,
    opens pdfium's textpage, walks every geometry-bearing glyph via
    ``extract_page_tokens``, and stashes the result on
    ``metadata["text_extract"]``. The WorkUnit's payload is unchanged.

    Stateless."""

    __native_stage__: ClassVar[str] = "text_extract"
    """The stage runs in Rust (``src/pdf/parse/stages.rs``) — see ``EmptyPageStage`` for the seam.
    ``run()`` below is a thin delegation to it — there is no second
    implementation."""

    def __init__(self, config: TextExtractConfig | None = None) -> None:
        self._config = config or TextExtractConfig()

    def run(self, stream: Iterable[TextExtractInput]) -> Iterator[TextExtractOutput]:
        """Extract the page's pdfium text layer onto ``metadata["text_extract"]`` — implemented in
        ``src/pdf/parse/stages.rs`` (the shared sensor stage; ``_extract_text`` below is the
        extraction it calls)."""
        return iter(run_native_stage(self, stream))


def _extract_text(
    pdf_bytes: bytes, *, dpi: float, session: PageTextSession | None = None
) -> TextExtractResult:
    """Open pdfium, walk the textpage character list, return a
    ``TextExtractResult`` carrying one ``TextToken`` per geometry-bearing glyph.

    Same data path the table-grid algorithm uses — the consolidation
    means every consumer of "where is text on the page" reads from
    the same canonical char-level surface."""
    tokens, image_w, image_h = extract_page_tokens(pdf_bytes, dpi, session=session)
    return TextExtractResult(
        chars=tuple(tokens),
        page_width_px=image_w,
        page_height_px=image_h,
        render_dpi=dpi,
    )
