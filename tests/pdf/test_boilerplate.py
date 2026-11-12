"""Tests for ``chowder.pdf.boilerplate.demote_repeated_boilerplate``.

After reduction, the band-based rule demotes recurring top/bottom signatures.
A second rule uses repetition count, word count and position to identify
frequent boilerplate outside those bands.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chowder.pdf.boilerplate import MIN_PAGES, demote_repeated_boilerplate
from chowder.pdf.types import BBoxPt, BBoxPx, ContentBlock, DocumentEnvelope, PageResult

# Synthetic page height for ease of arithmetic: 1000 px.
# Top band ends at y=200; bottom band starts at y=800.
PH = 1000


def _block(kind: str, text: str, y: float) -> ContentBlock:
    """ContentBlock with bbox centered at ``y`` (height 20)."""
    return ContentBlock(
        kind=kind,
        text=text,
        bbox=BBoxPt((0, y - 10, 100, y + 10)),
        bbox_px=BBoxPx((0, y - 10, 100, y + 10)),
    )


def _page(blocks: list[ContentBlock]) -> PageResult:
    return PageResult(
        content=blocks,
        page_width_px=600,
        page_height_px=PH,
    )


def _env(pages: list[PageResult]) -> DocumentEnvelope:
    return DocumentEnvelope(doc_id="d", page_count=len(pages), pages=pages)


def test_demotes_text_repeating_in_top_band_to_page_header() -> None:
    """The canonical running-header case: same heading-styled text at
    the top of every page → all instances become ``page_header``."""
    header_text = "Management's Discussion and Analysis (continued)"
    pages = [
        _page(
            [
                _block("section_header", header_text, y=50),  # top band (y/1000=0.05)
                _block("text", f"Body content unique to page {i}", y=500),
            ]
        )
        for i in range(5)
    ]
    out = demote_repeated_boilerplate(_env(pages))
    for page in out.pages:
        kinds = [b.kind for b in page.content]
        assert kinds[0] == "page_header", (
            f"top-band repeating text must be demoted to page_header; got {kinds[0]!r}"
        )
        assert kinds[1] == "text", "body block unaffected"


def test_demotes_text_repeating_in_bottom_band_to_page_footer() -> None:
    """Same rule mirrored: bottom-band repetition → page_footer."""
    footer_text = "© 2023 Acme Corp — Page footer"
    pages = [
        _page(
            [
                _block("text", f"Body content for page {i}", y=500),
                _block("text", footer_text, y=950),  # bottom band (y/1000=0.95)
            ]
        )
        for i in range(5)
    ]
    out = demote_repeated_boilerplate(_env(pages))
    for page in out.pages:
        kinds = [b.kind for b in page.content]
        assert kinds[1] == "page_footer", (
            f"bottom-band repeating text must be demoted to page_footer; got {kinds[1]!r}"
        )
        assert kinds[0] == "text"


def test_demoted_boilerplate_carries_repeated_provenance_flag() -> None:
    """Demoted running furniture is marked ``repeated_boilerplate=True``
    (digit-normalized "Page <N> of 60") so a downstream consumer can filter
    only this subset; body content stays unflagged. (markdown_export itself
    renders these faithfully — the flag is the signal, not a suppression.)"""
    pages = [
        _page([_block("text", f"Body {i}", y=500), _block("text", f"Page {i + 1} of 60", y=950)])
        for i in range(5)
    ]
    out = demote_repeated_boilerplate(_env(pages))
    for page in out.pages:
        body, footer = page.content
        assert footer.kind == "page_footer"
        assert footer.repeated_boilerplate is True, "running footer must be flagged"
        assert body.repeated_boilerplate is False, "body must NOT be flagged"


def test_does_not_demote_repeated_text_in_middle_band() -> None:
    """The short phrase repeated in the middle band must survive the band-based
    rule. The separate high-repetition rule can demote sufficiently long text
    in the middle band."""
    common_text = "The plan administrator is the company."
    pages = [
        _page(
            [
                _block("text", common_text, y=500),
            ]
        )
        for i in range(5)
    ]
    out = demote_repeated_boilerplate(_env(pages))
    for page in out.pages:
        assert page.content[0].kind == "text", "middle-band repetition must not be demoted"


def test_skips_doc_with_fewer_than_min_pages() -> None:
    """Single-/two-page docs can't establish a repetition pattern
    confidently. The function returns the envelope unchanged."""
    assert MIN_PAGES == 3
    text = "Same top-band text"
    pages = [_page([_block("section_header", text, y=50)]) for _ in range(2)]
    env_in = _env(pages)
    env_out = demote_repeated_boilerplate(env_in)
    assert env_out is env_in


def test_does_not_demote_when_signature_repeats_below_threshold() -> None:
    """A block that appears on 2 of 10 pages doesn't meet the 50%
    threshold and is preserved (probably a real cross-reference or
    deliberate repetition, not boilerplate)."""
    pages = []
    rare_text = "Special notice (only on a few pages)"
    for i in range(10):
        page_blocks = []
        if i < 2:
            page_blocks.append(_block("section_header", rare_text, y=50))
        page_blocks.append(_block("text", f"Body {i}", y=500))
        pages.append(_page(page_blocks))
    out = demote_repeated_boilerplate(_env(pages))
    rare_count = sum(
        1
        for p in out.pages
        for b in p.content
        if b.text == rare_text and b.kind == "section_header"
    )
    assert rare_count == 2, "below-threshold repetition must remain"


def test_page_without_geometry_is_never_banded() -> None:
    """Both parse routes now populate ``page_height_px`` (FAST computes CropBox × scale —
    The max-block-bottom estimator was removed because its deflated ruler diverged from
    HYBRID's on the same document). A page DEFENSIVELY missing geometry gets no position
    band: its blocks are never counted toward a signature and never demoted — no silent
    banding against a guessed height."""
    pages = [
        PageResult(
            content=[
                _block("section_header", "Repeating running header text", y=50),
                _block("text", f"Body content for page {i}", y=500),
            ],
            page_width_px=600,
            page_height_px=0,  # no geometry → no bands
        )
        for i in range(5)
    ]
    out = demote_repeated_boilerplate(_env(pages))
    for page in out.pages:
        assert page.content[0].kind == "section_header", (
            "a geometry-less page must be skipped, not banded against an estimated height"
        )
        assert not page.content[0].repeated_boilerplate


def test_cover_title_reused_as_running_header_keeps_its_kind() -> None:
    """A cover-page ``title`` whose text recurs as a running header must NOT be demoted or
    flagged: demotion targets running-text furniture (``DEMOTABLE_KINDS``), and
    the first occurrence IS the document's title — rekinding it loses the ``# `` rendering
    and flag-filtering consumers would drop it. The running-header copies still demote."""
    title = "Annual Report 2023"
    pages = [
        PageResult(content=[_block("title", title, y=50)], page_width_px=600, page_height_px=PH)
    ]
    pages += [
        PageResult(
            content=[
                _block("text", title, y=50),
                _block("text", f"Body {i}", y=500),
            ],
            page_width_px=600,
            page_height_px=PH,
        )
        for i in range(5)
    ]
    out = demote_repeated_boilerplate(_env(pages))
    cover = out.pages[0].content[0]
    assert cover.kind == "title", "the cover title must keep its kind"
    assert not cover.repeated_boilerplate, "the cover title must not be flagged as furniture"
    for page in out.pages[1:]:
        assert page.content[0].kind == "page_header", "running copies still demote"
        assert page.content[0].repeated_boilerplate


def test_normalizes_whitespace_in_signature_match() -> None:
    """Minor whitespace variation between pages (e.g., trailing-space
    drift from extraction) shouldn't break signature matching."""
    pages = [
        _page([_block("section_header", "  Running Header  ", y=50)]),
        _page([_block("section_header", "Running   Header", y=50)]),
        _page([_block("section_header", "Running Header", y=50)]),
        _page([_block("section_header", "Running Header\t", y=50)]),
    ]
    out = demote_repeated_boilerplate(_env(pages))
    kinds = [p.content[0].kind for p in out.pages]
    assert all(k == "page_header" for k in kinds), (
        f"whitespace-normalized signatures must all match; got {kinds}"
    )


def test_does_not_demote_real_headings_with_varying_text() -> None:
    """Regression guard: a previous iteration tried to demote
    ``(band, x_bucket)`` slots whose text VARIED across pages
    (intended to catch page numbers). That conflated page numbers
    with real section headings — Form 11-K's ``NOTES TO FINANCIAL
    STATEMENTS`` / ``NOTE 1 — DESCRIPTION OF THE PLAN AND
    ACCOUNTING POLICIES`` / ``NOTE 2 — PLAN ASSETS`` are top-band
    centered with varying text on consecutive pages, and the
    varying-text rule stripped them.

    The band rule uses digit-normalized text signatures; a separate
    high-repetition rule also checks word count and position. Both are
    heuristics. Varying text in a consistent slot is ambiguous
    (page number vs section heading); page numbers in output are
    acceptable noise."""
    # Models the Form 11-K NOTES headings: three different texts in
    # the same top-band slot on consecutive pages.
    pages = [
        _page([_block("section_header", "NOTES TO FINANCIAL STATEMENTS", y=50)]),
        _page([_block("section_header", "NOTE 1 — DESCRIPTION OF THE PLAN", y=50)]),
        _page([_block("section_header", "NOTE 2 — PLAN ASSETS", y=50)]),
        _page([_block("text", "Body content for page 4", y=500)]),
        _page([_block("text", "Body content for page 5", y=500)]),
    ]
    out = demote_repeated_boilerplate(_env(pages))
    for i in range(3):
        assert out.pages[i].content[0].kind == "section_header", (
            f"page {i}: varying-text section heading must NOT be demoted "
            f"(would conflate with page-number detection)"
        )


def test_demotes_running_header_with_varying_page_number() -> None:
    """Running headers/footers that embed a page number vary by
    string identity but share the same template. Digit normalization
    folds them into one signature so the cross-page count threshold
    trips. Mirrors FOMC minutes pattern:
    ``Minutes of the Meeting of January 29-30, 2008 Page 3``,
    ``... Page 7``, ``... Page 9``, …
    """
    pages = [
        _page(
            [
                _block(
                    "section_header",
                    f"Minutes of the Meeting of January 29-30, 2008 Page {n}",
                    y=50,
                )
            ]
        )
        for n in (3, 5, 7, 9, 11)
    ]
    out = demote_repeated_boilerplate(_env(pages))
    for i, page in enumerate(out.pages):
        assert page.content[0].kind == "page_header", (
            f"page {i}: running header with varying page number must be "
            f"demoted via digit-normalized signature matching"
        )


# Band-agnostic high-repetition rule. Catches SEC continuation-header
# patterns where text sits at the top of the *body* (just below the
# page-number band) and so escapes the band gate.


def test_high_repetition_demotes_body_band_running_continuation_header() -> None:
    """SEC 10-Q continuation-header case: a 7+ word phrase appears
    at y=300 (middle band, not top or bottom) on every page of a
    multi-page doc → band-agnostic rule fires and demotes to
    ``page_header``.

    Models the Nicholas Financial 10-Q
    (``1000045_0001193125-14-405616_d775375d10q.pdf``) where
    ``Nicholas Financial, Inc. and Subsidiaries Notes to the
    Consolidated Financial Statements (Continued) (Unaudited)``
    appears 5+ times in the rendered output as ``##`` section
    headers."""
    continuation = (
        "Nicholas Financial, Inc. and Subsidiaries Notes to the "
        "Consolidated Financial Statements (Continued) (Unaudited)"
    )
    pages = [
        _page(
            [
                _block("text", f"Page number {i + 1}", y=50),
                _block("section_header", continuation, y=300),
                _block("text", f"Body content for note {i}", y=600),
            ]
        )
        for i in range(5)
    ]
    out = demote_repeated_boilerplate(_env(pages))
    for i, page in enumerate(out.pages):
        assert page.content[1].kind == "page_header", (
            f"page {i}: continuation header at y=300 must be demoted "
            f"via the band-agnostic high-repetition rule"
        )


def test_high_repetition_preserves_short_repeated_phrases() -> None:
    """A short phrase (< ``HIGH_REPETITION_MIN_WORDS``) that recurs on
    many pages stays as ``text`` / ``section_header`` — short phrases
    legitimately recur (form labels, navigation links, "Yes"/"No"
    fields). The word-count floor is what makes the band-agnostic
    rule false-positive-resistant."""
    short = "Three small words"
    pages = [_page([_block("section_header", short, y=400)]) for _ in range(7)]
    out = demote_repeated_boilerplate(_env(pages))
    for page in out.pages:
        assert page.content[0].kind == "section_header", (
            "short (<6 word) text must not be demoted by the high-rep rule"
        )


def test_high_repetition_preserves_below_count_threshold() -> None:
    """A long phrase that recurs on fewer than ``HIGH_REPETITION_COUNT``
    pages stays as-is. Real cross-references (a sentence quoted in
    two different sections) shouldn't trip the rule."""
    long = "This particular very long phrase legitimately appears twice as a cross-reference"
    pages = []
    for i in range(10):
        blocks: list[ContentBlock] = []
        if i < 4:
            blocks.append(_block("section_header", long, y=400))
        blocks.append(_block("text", f"Body {i}", y=600))
        pages.append(_page(blocks))
    out = demote_repeated_boilerplate(_env(pages))
    surviving = sum(
        1 for p in out.pages for b in p.content if b.text == long and b.kind == "section_header"
    )
    assert surviving == 4, "below-count-threshold repetition must remain as section_header"


def test_high_repetition_chooses_page_footer_for_bottom_band_majority() -> None:
    """When the band-agnostic rule fires, the demoted kind tracks
    where the text usually sits: if bottom-band occurrences outnumber
    top-band occurrences, demote to ``page_footer``; otherwise
    ``page_header`` (covers continuation-header default + actual
    footer cases like recurring legal footnotes)."""
    footer_text = "Recurring legal footer text appears here on every page"
    pages = [
        _page([_block("text", footer_text, y=900)])  # y=900 → bottom band
        for _ in range(5)
    ]
    out = demote_repeated_boilerplate(_env(pages))
    # This case ALSO trips the existing band-based rule (it's in
    # the bottom band), so demotion to page_footer is expected.
    for page in out.pages:
        assert page.content[0].kind == "page_footer"


def test_rule2_spares_the_genuine_heading_at_a_different_position() -> None:
    """Band-agnostic rule 2 has a demotion-time positional gate: the one
    GENUINE section heading a running header copies verbatim sits mid-page on its opening page,
    while the repeats cluster at one layout position — only the cluster demotes. Without the
    gate, a chapter whose title recurred as its running header lost its real heading (demoted to
    page_header, rendered as body text)."""
    title = "Management of Water Resources in the Lower Basin"
    # Page 0: the real chapter heading, MID-PAGE (rel-y 0.45 — outside any band, so rule 1
    # never sees it). Pages 1..6: the same text as a running header at rel-y 0.30 — also
    # band-less (below TOP_BAND_FRAC), which is exactly rule 2's continuation-header territory.
    pages = [
        PageResult(
            content=[
                _block("section_header", title, y=450),
                _block("text", "Chapter body opening", y=600),
            ],
            page_width_px=600,
            page_height_px=PH,
        )
    ]
    pages += [
        PageResult(
            content=[
                _block("text", title, y=300),
                _block("text", f"Body {i}", y=600),
            ],
            page_width_px=600,
            page_height_px=PH,
        )
        for i in range(6)
    ]
    out = demote_repeated_boilerplate(_env(pages))
    anchor = out.pages[0].content[0]
    assert anchor.kind == "section_header", "the genuine heading must survive rule 2"
    assert not anchor.repeated_boilerplate
    for page in out.pages[1:]:
        assert page.content[0].kind == "page_header", "the clustered running copies still demote"
        assert page.content[0].repeated_boilerplate


def _snapshot(env: DocumentEnvelope) -> list[tuple[int, str, str, bool]]:
    return [
        (pi, b.kind, b.text, b.repeated_boilerplate)
        for pi, p in enumerate(env.pages)
        for b in p.content
    ]


def _hb(kind: str, text: str, y: float, ph: int = PH) -> ContentBlock:
    return ContentBlock(
        kind=kind,
        text=text,
        bbox=BBoxPt((0, y - 10, 100, y + 10)),
        bbox_px=BBoxPx((0, y - 10, 100, y + 10)),
    )


# Each case is a list of (page_height_px, [blocks]); covers selected policy cases:
# top-band header, bottom-band footer, band-agnostic high-repetition, title
# exclusion, digit-normalized page numbers, the MIN_PAGES boundary, and
# rule-2's positional gate (genuine heading survives).
_PARITY_CASES: list[list[tuple[int, list[ContentBlock]]]] = [
    [
        (PH, [_hb("text", f"Annual Report Page {i}", 50), _hb("text", f"Unique {i}", 500)])
        for i in range(6)
    ],
    [
        (PH, [_hb("text", f"Body {i}", 500), _hb("text", f"Confidential {i}", 950)])
        for i in range(6)
    ],
    [
        (PH, [_hb("text", "The Company Name Continued Unaudited Statements Notes Section", 500)])
        for _ in range(6)
    ],
    [(PH, [_hb("title", "Repeated Title Across Every Page", 50)]) for _ in range(6)],
    [(0, [_hb("text", "no geometry here", 50)]) for _ in range(5)],
    [(PH, [_hb("text", "x", 50)]), (PH, [_hb("text", "x", 50)])],
]


# Frozen reference outputs guard the single native implementation.

_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "boilerplate.json").read_text())


@pytest.mark.parametrize("i", range(len(_PARITY_CASES)), ids=range(len(_PARITY_CASES)))
def test_matches_the_frozen_reference(i: int) -> None:
    """Demoted kinds and flags for selected policy cases."""
    pages = [
        PageResult(content=list(blocks), page_width_px=600, page_height_px=h)
        for h, blocks in _PARITY_CASES[i]
    ]
    env = DocumentEnvelope(doc_id="d", page_count=len(pages), pages=pages)
    got = _snapshot(demote_repeated_boilerplate(env))
    assert got == [tuple(row) if isinstance(row, list) else row for row in _GOLDENS[i]]


def test_every_case_is_covered_by_a_golden() -> None:
    assert len(_GOLDENS) == len(_PARITY_CASES)
