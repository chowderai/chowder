"""Render a ``DocumentEnvelope`` as plain markdown for downstream
consumers (LLM ingestion, search indexing, human review).

Design notes
------------

Mapping of ``ContentBlock.kind`` → markdown follows docling's PDF
backend behavior so chowder's output is drop-in compatible with
consumers that already work with docling's markdown:

  - ``title``                       → ``# {text}``
  - ``section_header``              → ``## {text}``
  - ``list_item``                   → ``- {text}``
  - ``code``                        → triple-backtick fence
  - ``checkbox_selected``           → plain text (glyph ``☒`` in
                                      content is the indicator)
  - ``checkbox_unselected``         → plain text (glyph ``☐``)
  - ``table``                       → re-rendered from ``block.table.grid``
                                      (GFM pipe-table by default, ``<table>`` HTML
                                      when ``table_format='html'``) — NOT
                                      ``block.text`` (empty for grid-backed kinds)
  - ``picture``                     → ``{embedded_text}\\n\\n<!-- image -->``
                                      (diverges from docling: chowder
                                      extracts pdfium text from inside
                                      the picture region; docling
                                      ignores it. Including it makes
                                      chart labels / diagram annotations
                                      reachable for LLM consumers.)
  - ``formula``                     → plain text (defer LaTeX block)
  - ``page_header`` / ``page_footer`` → rendered as plain text. Heron's
                                      label is a positional/structural
                                      hint, not a "discard" command:
                                      title-page metadata, document
                                      codes, and effective dates often
                                      land in the page-header band on
                                      their first occurrence and ARE
                                      real content. Downstream consumers
                                      that want to drop running headers
                                      can filter by ``repeated_boilerplate`` —
                                      the signal is preserved.
  - everything else                 → plain paragraph

Both FAST and HYBRID paths feed this function. Each supplies the same
content-block contract, including structural labels assigned during assembly.
The renderer doesn't need to know which path a page came through.

Page boundaries are NOT marked by default (matches docling) — the
output is one concatenated document. An optional ``page_separator``
can be passed if chunked-retrieval consumers want explicit page
markers (e.g., ``"\\n\\n---\\n\\n"``). An explicit marker also keeps
continuation planning page-local so every rendered chunk remains
page-addressable.

Paragraphs split across visual regions are joined only in the derived
page/document markdown. Their source blocks, bboxes, and page ownership
remain unchanged.

Textual content starts from ``block.text``; tables render from the structured grid.
Smart punctuation is normalized, including for code; non-code prose collapses soft
line breaks and normalizes leading list markers. Code keeps its newlines. Table
cells collapse soft wraps and escape pipes at render time.

**The renderer is Rust** (``src/pdf/layout/markdown_export.rs``). This module is the interface:
the contract above, the types, and the four entry points. There is no second implementation to drift
from; the behavior is pinned by golden fixtures originally captured from the Python renderer this
replaced and updated when the native contract intentionally evolves
(``tests/pdf/goldens/markdown_export.json``).
"""

from __future__ import annotations

from typing import Literal

from chowder._native import (
    render_block_markdown_native,
    render_document_markdown_native,
    render_page_blocks_native,
)
from chowder.pdf.types import ContentBlock, DocumentEnvelope, PageResult

TableFormat = Literal["markdown", "html"]
"""How to render ``kind='table'`` blocks.

- ``"markdown"`` — GFM pipe-table from the block's ``table.grid``.
  Human-readable, terse, plays well with markdown editors and LLM
  prompts. Default. Cannot express ``colspan``/``rowspan`` — spanning
  cells flatten to "content at top-left + empty trailing cells",
  which is fine for prose consumption but loses structure for any
  scorer that compares table trees.

- ``"html"`` — inline ``<table>``/``<tr>``/``<td>`` (with
  ``colspan``/``rowspan`` attributes) from the same grid. Use when
  structure matters: TEDS-based benchmarks, downstream consumers
  that parse the table tree, archival output. Valid markdown so
  rendering still works in every viewer.
"""


def render_block_markdown(
    block: ContentBlock,
    *,
    table_format: TableFormat = "markdown",
) -> str | None:
    """Render a single ``ContentBlock`` as a markdown fragment.

    Returns ``None`` only for empty content that isn't a renderable structural unit (e.g. an empty
    text block;
    a bare picture instead renders an image placeholder). Running headers/footers flagged
    ``repeated_boilerplate`` are rendered
    faithfully, not suppressed — the flag, not the render, is the signal, so a consumer that wants
    running furniture dropped filters on it.

    See the module docstring for the full kind → markdown mapping.
    """
    fragment: str | None = render_block_markdown_native(block, table_format)
    return fragment


def render_page_blocks(
    page: PageResult,
    *,
    table_format: TableFormat = "markdown",
) -> tuple[list[str], str]:
    """Render every ``ContentBlock`` exactly ONCE: the per-block markdown fragments (aligned 1:1
    with ``page.content``; ``""`` where a block has nothing renderable — the schema contract for
    ``blocks.content``) and the page markdown those fragments join into. Single home for both
    grains — the ``blocks`` column's per-block ``content`` and the page-level ``content`` are the
    same materialization by construction.

    The page string joins continued plain-text fragments with a single space and collapses runs of
    bare ``<!-- image -->`` placeholders (some PDFs stack 100+ decorative bitmap stripes per page).
    The fragment list deliberately does neither — block-grain consumers keep every block's own
    fragment and geometry.
    """
    fragments, markdown = render_page_blocks_native(page, table_format)
    return fragments, markdown


def render_page_markdown(
    page: PageResult,
    *,
    table_format: TableFormat = "markdown",
) -> str:
    """Render one page's ``ContentBlock``s as markdown. Separate structural blocks with blank
    lines, but join detected paragraph-continuation fragments with a space. See
    ``render_page_blocks`` for the bare-image collapse this also applies."""
    return render_page_blocks(page, table_format=table_format)[1]


def render_document_markdown(
    env: DocumentEnvelope,
    *,
    page_separator: str = "\n\n",
    table_format: TableFormat = "markdown",
) -> str:
    """Render an entire ``DocumentEnvelope`` as a single markdown string. Pages are concatenated
    with ``page_separator`` (default ``"\n\n"`` — same as the inter-block separator, matching
    docling's "single blob, no page markers" default).

    For chunked-retrieval consumers that need explicit page boundaries, pass
    ``page_separator="\n\n---\n\n"`` or similar. A non-default separator keeps continuation joins
    page-local so text cannot cross and erase a source page's marker.
    """
    return render_document_markdown_native(env, page_separator, table_format)
