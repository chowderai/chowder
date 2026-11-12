"""Detect headings using pdfium font statistics (no AI dependency).

Mirrors opendataloader's pure-PDF heading detector
(``HeadingProcessor.java`` + ``TextNodeStatistics.java``): a per-page
"heading probability" computed from font-size rarity, font-weight
rarity, and structural signals (isolation, line height). Above
threshold → emit as a heading; otherwise → plain paragraph.

The rarity insight: in any document there are MANY body lines and
FEW headings, so the modal font size/weight is the body. Any text
whose font size or weight is rare AND larger/bolder than the body
is structurally likely to be a heading. This works on any PDF
without training, in both FAST and HYBRID modes — both already
extract pdfium font metadata.

The classifier is a pure function over a list of text-lines with
their font metadata. Stages call it once per page; markdown render
maps "is_heading=True" to ``## {text}`` (single-level — MHS scoring
treats all heading levels equivalently, so emitting a single level is
structurally sufficient and avoids brittle level-inference heuristics).
"""

from __future__ import annotations

from chowder._native import demote_alphaless_headings as _native_demote_alphaless
from chowder._native import demote_bare_date_headings as _native_demote_bare_date
from chowder._native import demote_code_blocks_with_prose_content as _native_demote_code_prose
from chowder._native import demote_colon_terminated_caps_headings as _native_demote_colon_caps
from chowder._native import demote_list_marker_lead_in_headings as _native_demote_list_marker
from chowder._native import demote_sentence_like_headings as _native_demote_sentence_like
from chowder._native import demote_table_lead_in_headings as _native_demote_table_lead_in
from chowder._native import drop_orphan_list_marker_blocks as _native_drop_orphan_markers
from chowder._native import promote_blocks_to_headings_native as _native_promote_blocks
from chowder._native import split_multi_heading_blocks as _native_split_multi_heading
from chowder.pdf.types import ContentBlock, TextLine


def demote_alphaless_headings(blocks: list[ContentBlock]) -> list[ContentBlock]:
    """Demote ``section_header`` blocks whose stripped text contains
    no alphabetic characters AND that aren't adjacent to another
    *alpha-bearing* ``section_header`` block. Catches isolated
    page-furniture false-positives (page numbers ``6``, ``10``;
    standalone percentages ``80%``; year labels ``2024``; symbols)
    while preserving legitimate chapter-number-then-title structure
    (``## 2`` followed by ``## The Lost Homeland``; BCG playbook
    ``## 01`` followed by ``## GCC maturity: ...``).

    The adjacency guard requires the *adjacent* header to itself
    carry alpha content — pairing with a real title is what
    distinguishes "chapter number" from "math-fragment runs":

      - ``## 2`` next to ``## The Lost Homeland`` — keep (the
        neighbor anchors it as a chapter number).
      - ``## = 0,`` next to ``## = 0,`` next to ``## = 0,`` —
        demote all three (an equation broken across blocks by
        pdfium; no neighbor anchors them; arxiv 2001.00002 had a
        proof section with 8+ such fragments getting kept by the
        looser pre-existing guard).

    Pure function. Caller controls invocation order — typically run
    AFTER ``promote_blocks_to_headings`` and
    ``demote_sentence_like_headings`` as a final cleanup."""
    return _native_demote_alphaless(blocks)


def split_multi_heading_blocks(blocks: list[ContentBlock]) -> list[ContentBlock]:
    """Split ``section_header`` blocks whose text contains multiple
    visual lines that each independently match a heading pattern.

    Heron occasionally groups consecutive distinct headings into a
    single ``section_header`` region. The vertical-gap clusterer in
    ``_cluster_lines_to_paragraphs`` doesn't split them because the
    inter-line gap is single-line leading (same as a wrapped heading)
    and the typography is uniform (same font, same weight, same
    case). The lexical signal — each line matching a numbered or
    all-caps heading pattern — is what discriminates ``multi-heading
    merged`` from ``wrapped single heading``.

    Examples this rescues:
      - Form 10-Q ``PART I – FINANCIAL INFORMATION\\nITEM 1.
        FINANCIAL STATEMENTS\\nBASIS OF PREPARATION`` → 3 blocks
      - Form 10-Q ``PART II—OTHER INFORMATION\\nITEM 1. LEGAL
        PROCEEDINGS`` → 2 blocks
      - BoolQ ``A Appendices\\nA.1 Randomly Selected Examples`` →
        2 blocks

    A wrapped single heading like ``Notes on the Theory of\\n
    Groundbreaking Algorithmic\\nAdvancements`` is preserved because
    the wrap-continuation lines (``Groundbreaking Algorithmic``,
    ``Advancements``) don't match the heading-line patterns
    (no numbered prefix, not enough words to clear the all-caps
    floor, mixed-case content).

    Pure function. Runs after ``promote_blocks_to_headings`` /
    ``demote_*`` so the split applies to whatever ended up tagged
    ``section_header``."""
    return _native_split_multi_heading(blocks)


def demote_sentence_like_headings(blocks: list[ContentBlock]) -> list[ContentBlock]:
    """Demote overlong headings or sufficiently long colon-terminated lead-ins to text.

    The word ceiling is script-neutral. The punctuation rule is colon-only to preserve
    period-terminated SEC risk headings; short headings such as ``Note:`` remain intact.
    Run after promotion so model and heuristic headings pass through the same gate.
    """
    return _native_demote_sentence_like(blocks)


def demote_list_marker_lead_in_headings(
    blocks: list[ContentBlock],
) -> list[ContentBlock]:
    """Demote ``section_header`` blocks that are actually lettered
    list-item lead-ins (``n. In-store Sorting and Recycling Bins.``)
    back to ``text``.

    Discriminates strictly on a *lowercase* single-letter marker
    (``^[a-z][.)]\\s``): uppercase-letter / numeric section prefixes
    (``A.``, ``2.1``) are legitimate numbered headings handled by
    the native heading rules and are left untouched. The
    ground truth keeps these list lead-ins as inline body text, so
    demoting to ``text`` (not ``list_item``, which would strip the
    ``n.`` marker) reproduces the GT line verbatim.

    Pure function. Place alongside the other content-based
    ``demote_*`` passes in native layout/assembly."""
    return _native_demote_list_marker(blocks)


def demote_bare_date_headings(blocks: list[ContentBlock]) -> list[ContentBlock]:
    """Demote a lone bare-date ``section_header`` (``June 2023``) to
    ``text`` — a cover-page / subtitle date heron or the classifier
    over-promoted (size-rarity on a sparse title page).

    Guard: if TWO OR MORE bare-date section_headers are present, they
    are likely genuine structure (a timeline / changelog / dated-log
    where each date IS a section) — leave them all alone. Only a single
    isolated date is treated as a subtitle. This guard matters because
    the bench can't surface a timeline regression (no such doc in it),
    so robustness can't rely on bench-gating alone.

    Pure function. Run alongside the other ``demote_*`` passes."""
    return _native_demote_bare_date(blocks)


def demote_table_lead_in_headings(blocks: list[ContentBlock]) -> list[ContentBlock]:
    """Demote a ``section_header`` that is a table-introducing lead-in
    SENTENCE (``The following table sets forth the activity ...``) back
    to ``text`` when its immediate reading-order successor is a table.

    Heron sometimes flags such a lead-in as ``section_header`` from a
    visual cue, and a period-ending sentence escapes
    ``demote_sentence_like_headings`` (deliberately colon-scoped so
    period-ending SEC risk-factor headings survive). Table-adjacency is
    the structural discriminator the punctuation alone lacks: a genuine
    heading above a table (``Consolidated Balance Sheets``, a numbered
    ``Table 2:`` caption, an all-caps banner) is not sentence-like, and a
    real period-ending risk-factor heading is followed by a body
    *paragraph*, not a table — so both are preserved. (Corpus sweep:
    of 281 ``##`` sitting directly above a pipe-table, exactly 8 are
    long-sentence-like and all 8 are this false-positive class.)

    Must run AFTER ``order_blocks`` so the successor is the reading-order
    neighbor — placed alongside ``demote_alphaless_headings``."""
    return _native_demote_table_lead_in(blocks)


def demote_colon_terminated_caps_headings(blocks: list[ContentBlock]) -> list[ContentBlock]:
    """Demote a short, all-caps, colon-terminated ``section_header`` back to
    ``text`` — these are field / run-in labels (``COMMENTS:``, ``STATUS:``,
    ``PROPERTY ADDRESS:``), not section headings.

    Monospace / plain-text PDFs (RFCs are canonical) lay out key-value
    catalogs whose all-caps ``LABEL:`` lines heron labels as
    ``section_header``. ``promote_blocks_to_headings`` only promotes and
    never demotes, so 1-2 word labels flood the output with spurious ``##``
    (RFC1011: 78 such labels), inflating heading count and damaging the
    reading-order / heading-grouping metrics. The bench GT confirms the rule
    is safe: of 194 ground-truth headings, ZERO are both all-caps AND
    colon-terminated (the all-caps headings carry no colon; the colon-
    terminated ones are mixed-case prose), so this demotes only false
    headings on the bench distribution.

    Scoped to spare genuine all-caps colon-terminated headings:
      - **enumerated** sections (``5. EARNEST MONEY ...:``, ``I: PATIENT
        INFORMATION:``) carry their own numbered-section signal — skipped;
      - **document-division** headings (``ANNEXURE I:``, ``SYNTHESIS
        CHAPTER:``) are skipped via the division-keyword allowlist;
      - only **short** labels (<= ``COLON_CAPS_LABEL_MAX_WORDS`` words)
        demote, so a longer real heading (``THE GRAND JURY CHARGES:``)
        survives.

    Purely text-based (no neighbor / order dependency); wired alongside the
    post-order lexical-content demotes."""
    return _native_demote_colon_caps(blocks)


def promote_blocks_to_headings(
    blocks: list[ContentBlock],
    lines: list[TextLine],
) -> list[ContentBlock]:
    """Promote ``text``/``list_item`` blocks to ``section_header``
    where the font-statistics classifier identifies a heading.

    Pure function. Inputs:
      - ``blocks``: the page's emitted content blocks (any order).
      - ``lines``: all visible text-lines on the page (across all
        regions / orphan recovery) in any order — the classifier
        sorts them internally for the isolation check.

    A block is promoted when all of these hold:
      1. Its current ``kind`` is ``text`` or ``list_item`` (preserves
         heron's ``title`` / ``section_header`` decisions).
      2. Either all included lines are flagged, or its **modal font size**
         (token-count-weighted across included lines) is a "rare-larger" size — i.e., heading-
         like in the context of the whole page. This guards against
         blocks like a body paragraph that contains a few inline
         math glyphs at a larger font: the math chars are flagged by
         the per-line classifier, but the block's dominant content
         (the paragraph text) is body-sized, so we don't promote.
      3. Some flagged text-line's centroid falls inside the block.

    Conditions 2+3 together: the block must carry an actual flagged heading line,
    with either rare-size dominance or all included lines flagged.
    """
    return _native_promote_blocks(blocks, lines)


# Demote CODE detections whose content is prose, such as monospace RFC paragraphs.


def demote_code_blocks_with_prose_content(
    blocks: list[ContentBlock],
) -> list[ContentBlock]:
    """Demote ``code``-kind blocks whose content reads as prose to
    ``text``. Catches heron's monospace-font-as-code false positives,
    of which RFCs are the canonical case: the entire body of every
    IETF RFC is typeset in a fixed-width font and heron tags large
    swaths as ``code``, surfacing in rendered output as triple-backtick
    fences around prose paragraphs and short section headings (one
    RFC PDF in chowder-test-data produced 916 such fences — all prose).

    Demotion criteria (all must hold):

    1. ``block.kind == "code"``
    2. **No code-syntax markers** — text contains none of:
       - ``;`` / ``{`` / ``}`` (semicolons, braces)
       - ``\\s=\\s`` (assignment-shaped equals, e.g. ``x = 5``)
       - ``\\w(`` (function-call shape, e.g. ``foo(``)
    3. **Not ASCII art** — text isn't dominated by box-drawing
       chars (``|`` ``+`` ``-`` ``*``). RFCs include lots of packet
       diagrams and pseudo-tables drawn in ASCII; demoting those
       to ``text`` would collapse their line breaks via
       ``markdown_export``'s soft-wrap rule and destroy the visual
       structure. The ratio check (art-chars > alpha-words) keeps
       them as ``code`` so the triple-backtick fence preserves
       newlines.
    4. **Substantive prose** — at least 5 alphabetic words. Short
       blocks (a few digits, a date, a single short phrase) where
       absence-of-code-syntax is the only signal don't carry
       enough evidence; leave them as code.

    Pure function. Order with the other demote helpers in the
    assembly pipeline — runs after layout-driven kind assignment.
    """
    return _native_demote_code_prose(blocks)


def drop_orphan_list_marker_blocks(
    blocks: list[ContentBlock],
) -> list[ContentBlock]:
    """Drop ``text``/``list_item`` blocks whose entire text content is
    a single list-marker glyph.

    Heron occasionally emits the marker as a separate block from its
    item text. The canonical case is SEC bulleted lists laid out as
    two columns — a left ``·`` margin and a right text column — where
    heron detects each ``·`` and each item-text as distinct regions.
    The rendered output then contains paragraphs like:

      ::

         ·

         ·

         The Bank must create a Compliance Committee …

    instead of a clean list. Same pattern on scanned bulleted forms
    (``medical_healthcare_73`` food-safety inspection sheet) where the
    marker column and content column are visually separated and OCR
    extracts each cell as its own block.

    The drop is purely subtractive: the orphan marker block is removed,
    the item text remains as a ``text`` paragraph (the *visual* list
    structure is not reconstructed). This is deliberately less
    ambitious than promoting the following text block to ``list_item``
    — promotion requires deciding how many text blocks belong to each
    marker, which is fragile when there are intervening
    non-text blocks. Dropping orphan markers is the smaller, safer
    win; it removes the visible noise without restructuring content.

    Pure function. Caller controls invocation order — place alongside
    the other content-based ``demote_*`` passes in
    native layout/assembly.
    """
    return _native_drop_orphan_markers(blocks)
