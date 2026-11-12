"""Unit tests for ``chowder.pdf.heading_classifier``.

Covers the per-page font-statistics heading detector + the block-
level promotion pass that ``FastParseStage`` and ``AssemblyStage``
call once each page.

Synthetic ``TextLine`` / ``TextToken`` builders control the font and geometry fields used by the
classifier:
``bbox`` (tight), ``bbox_loose`` (font-cell), ``font_weight``,
``font_name``.
"""

from __future__ import annotations

import pytest
from chowder.pdf.heading_classifier import (
    demote_alphaless_headings,
    demote_bare_date_headings,
    demote_code_blocks_with_prose_content,
    demote_colon_terminated_caps_headings,
    demote_list_marker_lead_in_headings,
    demote_sentence_like_headings,
    demote_table_lead_in_headings,
    drop_orphan_list_marker_blocks,
    promote_blocks_to_headings,
    split_multi_heading_blocks,
)
from chowder.pdf.types import BBoxPt, BBoxPx, ContentBlock, TextLine, TextToken


def _token(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    text: str = "x",
    font_size_px: float | None = None,
    font_weight: int | None = None,
    font_name: str | None = None,
) -> TextToken:
    """Build a ``TextToken`` with a loose bbox sized to
    ``font_size_px`` (height) for the rarity classifier."""
    bbox = BBoxPx((x0, y0, x1, y1))
    loose = BBoxPx((x0, y0, x1, y0 + font_size_px)) if font_size_px is not None else None
    return TextToken(
        bbox=bbox,
        text=text,
        bbox_loose=loose,
        font_weight=font_weight,
        font_name=font_name,
    )


def _line(tokens: list[TextToken]) -> TextLine:
    bboxes = [t.bbox for t in tokens]
    x0 = min(b[0] for b in bboxes)
    y0 = min(b[1] for b in bboxes)
    x1 = max(b[2] for b in bboxes)
    y1 = max(b[3] for b in bboxes)
    return TextLine(
        bbox=BBoxPx((x0, y0, x1, y1)),
        chars=tuple(bboxes),
        tokens=tuple(tokens),
    )


def _body_lines(n: int = 20) -> list[TextLine]:
    """``n`` body-sized text lines stacked from y=100 — the standard
    'rest of the page is body' backdrop for ``classify_headings`` tests."""
    return [
        _line([_token(0, 100 + i * 12, 200, 100 + i * 12 + 10, font_size_px=10.0)])
        for i in range(n)
    ]


def _block(kind: str, bbox: tuple[float, float, float, float]) -> ContentBlock:
    px = BBoxPx(bbox)
    return ContentBlock(
        kind=kind,
        text="",
        bbox=BBoxPt(bbox),
        bbox_px=px,
    )


def test_promote_blocks_promotes_text_block_at_rare_size() -> None:
    """A ``text`` block whose chars are at a rare-larger size gets
    promoted to ``section_header``."""
    body = [
        _line([_token(0, 100 + i * 12, 200, 100 + i * 12 + 10, font_size_px=10.0)])
        for i in range(10)
    ]
    heading_line = _line([_token(0, 50, 200, 70, font_size_px=20.0)])
    all_lines = [heading_line, *body]
    blocks = [
        _block("text", (0, 45, 200, 75)),
        _block("text", (0, 95, 200, 230)),
    ]
    out = promote_blocks_to_headings(blocks, all_lines)
    assert out[0].kind == "section_header"
    assert out[1].kind == "text"


def test_promote_blocks_preserves_heron_heading_labels() -> None:
    """``title`` / ``section_header`` are not promotable;
    they pass through unchanged regardless of classifier output."""
    body = [
        _line([_token(0, 100 + i * 12, 200, 100 + i * 12 + 10, font_size_px=10.0)])
        for i in range(10)
    ]
    heading_line = _line([_token(0, 50, 200, 70, font_size_px=20.0)])
    blocks = [
        _block("title", (0, 45, 200, 75)),
        _block("section_header", (0, 95, 200, 130)),
    ]
    out = promote_blocks_to_headings(blocks, [heading_line, *body])
    assert out[0].kind == "title"
    assert out[1].kind == "section_header"


def test_promote_blocks_excludes_table_and_picture() -> None:
    """``table`` / ``picture`` are never promotable, even if a
    heading-sized line happens to lie inside their bbox."""
    body = [
        _line([_token(0, 100 + i * 12, 200, 100 + i * 12 + 10, font_size_px=10.0)])
        for i in range(10)
    ]
    heading_line = _line([_token(0, 50, 200, 70, font_size_px=20.0)])
    blocks = [
        _block("table", (0, 45, 200, 75)),
        _block("picture", (0, 95, 200, 130)),
    ]
    out = promote_blocks_to_headings(blocks, [heading_line, *body])
    assert out[0].kind == "table"
    assert out[1].kind == "picture"


def test_promote_blocks_requires_block_modal_at_rare_size() -> None:
    """A ``text`` block whose dominant font is body — even if it
    contains a single inline-larger char (e.g., an inline math glyph)
    — is NOT promoted. The block's char-weighted modal size must
    itself be a rare-larger size for promotion to fire.

    Without this guard a body paragraph that happens to include one
    larger glyph would get falsely promoted to ``section_header``.
    """
    body = [
        _line([_token(0, 100 + i * 12, 200, 100 + i * 12 + 10, font_size_px=10.0)])
        for i in range(10)
    ]
    # A 20-token body paragraph at size 10 + one inline-larger glyph
    # at size 20. The block's bbox covers both.
    body_with_inline_large = _line(
        [_token(j * 10, 50, j * 10 + 10, 60, font_size_px=10.0) for j in range(20)]
        + [_token(200, 50, 220, 70, font_size_px=20.0)]
    )
    blocks = [_block("text", (0, 45, 230, 75))]
    out = promote_blocks_to_headings(blocks, [*body, body_with_inline_large])
    # Block's modal font is body (20 tokens at 10 outweighs 1 token at 20).
    # Even though a "rare-larger" flagged line falls inside the bbox,
    # the block isn't promoted.
    assert out[0].kind == "text"


def test_promote_blocks_no_flagged_lines_passthrough() -> None:
    """When no line is flagged as a heading, all blocks pass
    through unchanged (no work to do)."""
    body = [_line([_token(0, i * 12, 200, i * 12 + 10, font_size_px=10.0)]) for i in range(15)]
    blocks = [_block("text", (0, 0, 200, 200))]
    out = promote_blocks_to_headings(blocks, body)
    assert out == blocks


def _glyphs(x0: float, y: float, n: int, size: float, weight: int = 400) -> list[TextToken]:
    return [
        _token(x0 + 6 * i, y, x0 + 6 * i + 5, y + size, font_size_px=size, font_weight=weight)
        for i in range(n)
    ]


def _text_glyphs(x0: float, y: float, text: str, size: float, weight: int) -> list[TextToken]:
    return [
        _token(
            x0 + 6 * i,
            y,
            x0 + 6 * i + 5,
            y + size,
            text=c,
            font_size_px=size,
            font_weight=weight,
            font_name="ABCDEF+Roboto-Bold" if weight >= 700 else "ABCDEF+Roboto-Regular",
        )
        for i, c in enumerate(text)
    ]


@pytest.mark.parametrize("number_weight", [700, 400])
def test_promote_blocks_keeps_a_title_split_from_its_section_number(number_weight: int) -> None:
    """``4.1`` | ``Methods`` in two regions at a word space, the number bold or regular: the bare
    number does not score as a heading on its own, and must not stop its title from being
    promoted."""
    body = [_line(_glyphs(0, 134 + 12 * i, 40, 10.0)) for i in range(10)]
    title = _line(_text_glyphs(0, 20, "Results", 24.0, 700))
    number = _line(_text_glyphs(0, 100, "4.1", 14.0, number_weight))  # right edge 17
    name = _line(_text_glyphs(22, 100, "Methods", 14.0, 700))  # 5 px: a word space
    out = promote_blocks_to_headings(
        [_block("text", (0, 95, 18, 118)), _block("text", (21, 95, 70, 118))],
        [title, number, name, *body],
    )
    assert [b.kind for b in out] == ["text", "section_header"]


def test_demote_sentence_like_headings_drops_long_punctuated_section_header() -> None:
    """Heron can label a visually prominent colon-ending lead-in as ``section_header``.
    The demotion pass recognizes this fixture as sentence-like text and changes
    the block to ``text``."""
    sentence_header = ContentBlock(
        kind="section_header",
        text="The following tables highlight other key measures of performance for Mobility:",
        bbox=BBoxPt((0, 0, 600, 30)),
        bbox_px=BBoxPx((0, 0, 600, 30)),
    )
    real_header = ContentBlock(
        kind="section_header",
        text="Subscriber Relationships",
        bbox=BBoxPt((0, 100, 200, 130)),
        bbox_px=BBoxPx((0, 100, 200, 130)),
    )
    body = ContentBlock(
        kind="text",
        text="Body paragraph here.",
        bbox=BBoxPt((0, 200, 400, 230)),
        bbox_px=BBoxPx((0, 200, 400, 230)),
    )
    out = demote_sentence_like_headings([sentence_header, real_header, body])
    assert out[0].kind == "text", "sentence-like heron section_header must be demoted"
    assert out[1].kind == "section_header", (
        "short real section_header must be preserved (below word threshold)"
    )
    assert out[2].kind == "text", "body block unaffected"


def test_demote_list_marker_lead_in_demotes_lowercase_lettered_item() -> None:
    """A lettered list-item lead-in (``n. In-store …``) that a block
    split left isolated and the classifier promoted is demoted back to
    ``text`` — but real numbered/uppercase section headings (``A.``,
    ``2.1``) and short titles are preserved."""
    list_lead_in = ContentBlock(
        kind="section_header",
        text="n. In-store Sorting and Recycling Bins.",
        bbox=BBoxPt((0, 0, 400, 20)),
        bbox_px=BBoxPx((0, 0, 400, 20)),
    )
    upper_numbered = ContentBlock(
        kind="section_header",
        text="A. Contributions",
        bbox=BBoxPt((0, 50, 200, 70)),
        bbox_px=BBoxPx((0, 50, 200, 70)),
    )
    dotted_numbered = ContentBlock(
        kind="section_header",
        text="2.1. Diesel and biodiesel use",
        bbox=BBoxPt((0, 100, 200, 120)),
        bbox_px=BBoxPx((0, 100, 200, 120)),
    )
    paren_lower = ContentBlock(
        kind="section_header",
        text="a) Background and scope",
        bbox=BBoxPt((0, 150, 200, 170)),
        bbox_px=BBoxPx((0, 150, 200, 170)),
    )
    out = demote_list_marker_lead_in_headings(
        [list_lead_in, upper_numbered, dotted_numbered, paren_lower]
    )
    assert out[0].kind == "text", "lowercase 'n.' list lead-in must demote"
    assert out[0].text == "n. In-store Sorting and Recycling Bins.", (
        "marker preserved (demote to text, not list_item)"
    )
    assert out[1].kind == "section_header", "uppercase 'A.' numbered heading preserved"
    assert out[2].kind == "section_header", "'2.1.' numbered heading preserved"
    assert out[3].kind == "text", "lowercase 'a)' paren list lead-in must demote"


def test_heading_passes_share_control_separator_whitespace() -> None:
    marker = _sh_text("a)\x1cIntroduction", 0.0)
    assert demote_list_marker_lead_in_headings([marker])[0].kind == "text"
    enumerated = _sh_text("I\x1c: NOTICE:", 0.0)
    assert demote_colon_terminated_caps_headings([enumerated])[0].kind == "section_header"


def _hdr(text: str, y: float = 0.0) -> ContentBlock:
    return ContentBlock(
        kind="section_header",
        text=text,
        bbox=BBoxPt((0, y, 200, y + 20)),
        bbox_px=BBoxPx((0, y, 200, y + 20)),
    )


def _sh_text(text: str, y: float) -> ContentBlock:
    return ContentBlock(
        kind="section_header",
        text=text,
        bbox=BBoxPt((0, y, 500, y + 15)),
        bbox_px=BBoxPx((0, y, 500, y + 15)),
    )


def _tbl(y: float) -> ContentBlock:
    return ContentBlock(
        kind="table",
        text="",
        bbox=BBoxPt((0, y, 500, y + 150)),
        bbox_px=BBoxPx((0, y, 500, y + 150)),
    )


def test_demote_table_lead_in_demotes_sentence_above_table_only() -> None:
    """A sentence-like section_header immediately above a table is a
    table-introducing lead-in → demote. The table-adjacency gate
    preserves (a) a non-sentence heading above a table and (b) a
    sentence-like (period-ending) heading followed by a PARAGRAPH."""
    lead_in = _sh_text(
        "The following table sets forth the activity in the allowance for credit losses.", 0
    )
    t1 = _tbl(20)
    real_heading = _sh_text("Consolidated Balance Sheets", 200)  # 3 words, not sentence-like
    t2 = _tbl(220)
    risk = _sh_text(
        "Our business is subject to risks arising from the outbreak of the COVID-19 virus.", 400
    )
    body = ContentBlock(
        kind="text",
        text="The pandemic affected operations.",
        bbox=BBoxPt((0, 420, 500, 440)),
        bbox_px=BBoxPx((0, 420, 500, 440)),
    )
    out = demote_table_lead_in_headings([lead_in, t1, real_heading, t2, risk, body])
    assert out[0].kind == "text", "sentence-like lead-in above a table must demote"
    assert out[2].kind == "section_header", "non-sentence heading above a table preserved"
    assert out[4].kind == "section_header", (
        "sentence-like heading followed by a paragraph (not a table) preserved — "
        "this is the risk-factor-heading discriminator"
    )


def test_demote_bare_date_demotes_lone_date_subtitle() -> None:
    """A lone bare-date section_header ("June 2023") is a cover-page
    subtitle, not a heading — demote to text. A real title and a
    title containing a year-in-context are preserved."""
    title = _hdr("Restrictions on Land Ownership by Foreigners", 0)
    date = _hdr("June 2023", 40)
    titled_year = _hdr("Top 10 tuna fishing nations (2018)", 80)
    out = demote_bare_date_headings([title, date, titled_year])
    assert out[0].kind == "section_header", "real title preserved"
    assert out[1].kind == "text", "lone bare date demoted"
    assert out[2].kind == "section_header", "title with year-in-context preserved"


def test_demote_bare_date_handles_variants_and_negatives() -> None:
    for pos in ("June 2023", "January 1, 2024", "1 June 2023", "Jan. 2024"):
        out = demote_bare_date_headings([_hdr(pos)])
        assert out[0].kind == "text", f"{pos!r} should demote"
    for neg in ("May", "Q3 Results", "2023 Outlook for Markets", "Chapter 5"):
        out = demote_bare_date_headings([_hdr(neg)])
        assert out[0].kind == "section_header", f"{neg!r} must be preserved"


def test_demote_bare_date_keeps_timeline_sequence() -> None:
    """>=2 bare-date headings signal a timeline/changelog where each
    date IS a section — keep them all (the bench can't catch this)."""
    blocks = [_hdr("June 2023", 0), _hdr("July 2023", 40), _hdr("August 2023", 80)]
    out = demote_bare_date_headings(blocks)
    assert all(b.kind == "section_header" for b in out), (
        "a sequence of date headings is structural and must be preserved"
    )


def test_demote_drops_paragraph_length_section_header() -> None:
    """A "section_header" longer than ``MAX_HEADING_WORDS`` (40
    words) is essentially always a paragraph mis-classified by
    heron. Demote regardless of terminal punctuation.

    Mirrors chowder-test-data patterns where heron classifies
    bold lead-in paragraphs as section_header (e.g., BCG
    leadership intro: ``History is filled with stories of leaders
    who rise to the challenge of a crisis and those who crumble
    under its weight. How are leaders handling today's crisis,
    and what can we learn from what they have said and done?``)."""
    paragraph = ContentBlock(
        kind="section_header",
        text=(
            "History is filled with stories of past leaders who rise to the "
            "challenge of a crisis and those who crumble under its weight. "
            "How are leaders handling today's crisis, and what can we learn "
            "from what they have said and done over the past year?"
        ),
        bbox=BBoxPt((0, 0, 600, 30)),
        bbox_px=BBoxPx((0, 0, 600, 30)),
    )
    [out] = demote_sentence_like_headings([paragraph])
    assert out.kind == "text"


def test_demote_drops_overlong_heading_non_latin_terminator() -> None:
    """The ``> MAX_HEADING_WORDS`` ceiling is script-neutral: an RTL
    Arabic body paragraph mis-promoted to ``section_header`` is
    demoted even though its logical-last char is an Arabic letter,
    not a Latin terminator (``.!?:;``).

    Regresses ``000cb09e_GSAS16_PressRelease_AR`` where a 63-word
    Arabic paragraph was promoted to ``##`` because the length
    ceiling lived behind ``_is_sentence_like`` (Latin-terminator
    only), so all four demotion guards no-op'd on RTL text."""
    paragraph = ContentBlock(
        kind="section_header",
        # 50 whitespace-delimited Arabic tokens; logical-last char is
        # an Arabic letter, never a Latin terminator.
        text=" ".join(["الألفية"] * 50),
        bbox=BBoxPt((0, 0, 600, 30)),
        bbox_px=BBoxPx((0, 0, 600, 30)),
    )
    assert len(paragraph.text.split()) > 40
    assert paragraph.text.rstrip()[-1] not in ".!?:;"
    [out] = demote_sentence_like_headings([paragraph])
    assert out.kind == "text"


def test_demote_preserves_short_non_latin_heading() -> None:
    """A short Arabic heading (under ``MAX_HEADING_WORDS``, no Latin
    terminator) is preserved — the script-neutral length gate only
    fires on paragraph-length blocks, so genuine RTL headings stay
    headings."""
    heading = ContentBlock(
        kind="section_header",
        text="نتائج الدراسة المسحية",
        bbox=BBoxPt((0, 0, 200, 30)),
        bbox_px=BBoxPx((0, 0, 200, 30)),
    )
    [out] = demote_sentence_like_headings([heading])
    assert out.kind == "section_header"


def test_demote_drops_multi_sentence_kicker_under_word_ceiling() -> None:
    """A two-sentence paragraph is a paragraph even at ≤40 words.
    The BCG ``CEOs Reflect on Leadership in Perilous Times`` kicker
    is exactly 40 words, slipping under the ``> MAX_HEADING_WORDS``
    ceiling. The multi-sentence discriminator (mid-string
    lowercase-letter + ``[.!?]`` + space + uppercase) catches the
    embedded sentence break. SEC risk-factor headings stay single-
    sentence so they're preserved by the orthogonal rule."""
    kicker = ContentBlock(
        kind="section_header",
        text=(
            "History is filled with stories of leaders who rise to the "
            "challenge of a crisis and those who crumble under its weight. "
            "How are leaders handling today's crisis, and what can we learn "
            "from what they have said and done?"
        ),
        bbox=BBoxPt((0, 0, 600, 30)),
        bbox_px=BBoxPx((0, 0, 600, 30)),
    )
    assert len(kicker.text.split()) == 40
    [out] = demote_sentence_like_headings([kicker])
    assert out.kind == "text"


def test_demote_preserves_short_title_with_period_abbreviation() -> None:
    """A short title containing a period-abbreviation (``Dr. Smith
    Visits HQ``, ``Mr. Johnson Joins Board``) must NOT be demoted —
    the multi-sentence discriminator would match ``r. S`` but the
    word-count floor (20) keeps these short titles preserved."""
    short_title = ContentBlock(
        kind="section_header",
        text="Dr. Smith Visits HQ Today.",
        bbox=BBoxPt((0, 0, 200, 30)),
        bbox_px=BBoxPx((0, 0, 200, 30)),
    )
    [out] = demote_sentence_like_headings([short_title])
    assert out.kind == "section_header"


def test_demote_drops_period_ended_caption_with_table_prefix() -> None:
    """A long sentence starting with ``Table N.`` / ``Figure N.`` /
    ``Chart N`` and ending with ``.`` is a CAPTION, not a heading.
    Heron sometimes mis-classifies these as section_header from
    typography alone. The caption-prefix detector demotes them
    while leaving SEC risk-factor headings (which don't start with
    a caption label) alone.

    Mirrors bench doc 165 ``Table 13.2. Effect of cations on
    flocculation of a clay suspension.`` — GT excludes from
    headings; our demote should match."""
    captions = [
        ContentBlock(
            kind="section_header",
            text=f"{label}. {body}",
            bbox=BBoxPt((0, 0, 600, 30)),
            bbox_px=BBoxPx((0, 0, 600, 30)),
        )
        for label, body in [
            ("Table 13.2", "Effect of cations on flocculation of a clay suspension."),
            ("Figure 1", "Distribution of CEC values across 30 soil samples from this region."),
            ("Chart 5", "Comparison of model accuracy across all 12 candidate architectures."),
        ]
    ]
    out = demote_sentence_like_headings(captions)
    for b in out:
        assert b.kind == "text", f"caption must be demoted: {b.text!r}"


def test_demote_preserves_long_period_ended_risk_factor_heading() -> None:
    """SEC risk-factor convention: each risk subsection in 10-K
    filings is introduced by a bold one-sentence summary ending in
    ``.``. These ARE legitimate section_header blocks (heron tags
    them, downstream readers expect them) and must NOT be demoted.

    Mirrors ATT 10-K patterns:
      - ``Adverse changes in global financial markets could limit
        our ability to access capital.``
      - ``Continuing growth in and the converging nature of
        wireless services will require us to deploy significant
        amounts of capital.``

    These one-sentence risk headings survive; unlike the colon-ending
    lead-in fixtures, they end in ``.``. Period-ending captions and
    multi-sentence text have separate demotion checks. The original lead-in targets (``The following
    table
    presents...:``) all end with ``:``, so the discriminator keeps
    those still demoted while preserving the risk-factor pattern."""
    risk = ContentBlock(
        kind="section_header",
        text=(
            "Adverse changes in global financial markets could limit our ability to access capital."
        ),
        bbox=BBoxPt((0, 0, 600, 30)),
        bbox_px=BBoxPx((0, 0, 600, 30)),
    )
    [out] = demote_sentence_like_headings([risk])
    assert out.kind == "section_header"


def test_demote_preserves_short_heading_with_colon() -> None:
    """Short heron section_headers ending in ':' (like ``Note:``,
    ``Abstract:``, ``Acknowledgments:``) must NOT be demoted — the
    word-count gate keeps the demote scoped to lead-in sentences."""
    short_heading = ContentBlock(
        kind="section_header",
        text="Note:",
        bbox=BBoxPt((0, 0, 100, 30)),
        bbox_px=BBoxPx((0, 0, 100, 30)),
    )
    [out] = demote_sentence_like_headings([short_heading])
    assert out.kind == "section_header"


def _header(text: str) -> ContentBlock:
    return ContentBlock(
        kind="section_header",
        text=text,
        bbox=BBoxPt((0, 0, 100, 30)),
        bbox_px=BBoxPx((0, 0, 100, 30)),
    )


def _body(text: str) -> ContentBlock:
    return ContentBlock(
        kind="text",
        text=text,
        bbox=BBoxPt((0, 0, 100, 30)),
        bbox_px=BBoxPx((0, 0, 100, 30)),
    )


def test_demote_alphaless_demotes_isolated_page_number() -> None:
    """An isolated page number ``6`` heron-labeled as section_header
    surrounded by body text must be demoted — purely numeric
    content is page furniture, not a semantic heading. Visible in
    the BCG playbook (``## 7``, ``## 10``, ``## 43`` page-number
    FPs)."""
    out = demote_alphaless_headings([_body("body before"), _header("6"), _body("body after")])
    assert out[1].kind == "text"


def test_demote_alphaless_demotes_percentage_and_year() -> None:
    """Percentages (``80%``) and year labels (``2024``) typeset at
    heading-like prominence must be demoted when isolated from
    other section_headers — typical of infographic callouts,
    not section structure."""
    out = demote_alphaless_headings(
        [
            _body("a"),
            _header("80%"),
            _body("b"),
            _body("c"),
            _header("2024"),
            _body("d"),
            _body("e"),
            _header("$"),
            _body("f"),
        ]
    )
    assert out[1].kind == "text"
    assert out[4].kind == "text"
    assert out[7].kind == "text"


def test_demote_alphaless_preserves_chapter_number_paired_with_title() -> None:
    """A chapter-number-then-title structure (``## 2`` immediately
    followed by ``## The Lost Homeland``) must be preserved — both
    blocks are part of the section header. Adjacency to another
    section_header is the discriminator. Mirrors bench doc 21 and
    BCG playbook ``## 01`` → ``## GCC maturity: ...`` chapter
    markers."""
    out = demote_alphaless_headings(
        [
            _header("2"),
            _header("The Lost Homeland"),
            _body("body content here"),
        ]
    )
    assert out[0].kind == "section_header"
    assert out[1].kind == "section_header"


def test_demote_alphaless_preserves_chapter_number_after_title() -> None:
    """Reverse-order pairing (title first, then chapter number) is
    also preserved via the adjacency rule. Uncommon but possible —
    the guard is symmetric on prev/next."""
    out = demote_alphaless_headings(
        [
            _body("preamble"),
            _header("Introduction"),
            _header("1"),
            _body("body content here"),
        ]
    )
    assert out[1].kind == "section_header"
    assert out[2].kind == "section_header"


def test_split_multi_heading_splits_sec_filing_banner_chain() -> None:
    """Form 10-Q pattern: heron groups consecutive distinct all-caps
    banner headings into one section_header region. Split into one
    block per visual line."""
    out = split_multi_heading_blocks(
        [
            _header(
                "PART I – FINANCIAL INFORMATION\r\n"
                "ITEM 1. FINANCIAL STATEMENTS\r\n"
                "BASIS OF PREPARATION"
            ),
        ]
    )
    assert len(out) == 3
    assert [b.text for b in out] == [
        "PART I – FINANCIAL INFORMATION",
        "ITEM 1. FINANCIAL STATEMENTS",
        "BASIS OF PREPARATION",
    ]
    assert all(b.kind == "section_header" for b in out)


def test_split_multi_heading_splits_numbered_appendix_pair() -> None:
    """BoolQ pattern: ``A Appendices\\nA.1 Randomly Selected
    Examples`` — both lines match the numbered-section pattern, so
    split."""
    out = split_multi_heading_blocks(
        [
            _header("A Appendices\r\nA.1 Randomly Selected Examples"),
        ]
    )
    assert len(out) == 2
    assert out[0].text == "A Appendices"
    assert out[1].text == "A.1 Randomly Selected Examples"


def test_split_multi_heading_preserves_wrap_with_continuation_word() -> None:
    """A wrapped CTA where line 1 ends with a coordinating conjunction
    or preposition (``...OR``, ``...OF``, ``...THE``) is syntactically
    incomplete — the next line is its continuation, not a separate
    heading. Mirrors bench doc 103 ``INTERESTED IN FREE AI-CONSULTANCE
    OR\\nCOLLABORATION WITH US?`` which was over-split."""
    out = split_multi_heading_blocks(
        [
            _header("INTERESTED IN FREE AI-CONSULTANCE OR\r\nCOLLABORATION WITH US?"),
        ]
    )
    assert len(out) == 1
    out2 = split_multi_heading_blocks(
        [
            _header("RIGHTS OF\r\nTHE PARTIES"),
        ]
    )
    assert len(out2) == 1


def test_split_multi_heading_preserves_wrapped_title() -> None:
    """A wrapped single heading (continuation lines are NOT heading-
    like) must be preserved as one block. The mixed-case
    continuation words don't match the all-caps OR numbered-section
    patterns, so the split rule's all-lines-match guard keeps it
    together."""
    out = split_multi_heading_blocks(
        [
            _header("Notes on the Theory of\r\nGroundbreaking Algorithmic\r\nAdvancements"),
        ]
    )
    assert len(out) == 1


def test_split_multi_heading_preserves_single_line_block() -> None:
    """No line break → no split. Trivially preserves single-line
    section_headers."""
    out = split_multi_heading_blocks([_header("Just one heading")])
    assert len(out) == 1
    assert out[0].text == "Just one heading"


def test_split_multi_heading_preserves_text_blocks() -> None:
    """Non-section_header blocks pass through untouched even if
    their text would technically split."""
    out = split_multi_heading_blocks(
        [_body("PART I – FINANCIAL INFORMATION\r\nITEM 1. FINANCIAL STATEMENTS")]
    )
    assert len(out) == 1
    assert out[0].kind == "text"


def test_demote_alphaless_preserves_numbered_headings() -> None:
    """Headings with numeric prefixes but lexical content
    (``12 Conclusion``, ``B.3 Prompt Engineering``, ``NOTE 1``)
    must NOT be demoted — the alpha-content gate keeps real
    headings intact."""
    real = [
        _header("12 Conclusion"),
        _header("B.3 Prompt Engineering"),
        _header("NOTE 1"),
        _header("Accounting Principles"),
    ]
    out = demote_alphaless_headings(real)
    assert all(b.kind == "section_header" for b in out)


def test_demote_alphaless_preserves_text_blocks() -> None:
    """Non-heading blocks (kind != section_header) are passed
    through unchanged regardless of content."""
    text_block = ContentBlock(
        kind="text",
        text="6",
        bbox=BBoxPt((0, 0, 100, 30)),
        bbox_px=BBoxPx((0, 0, 100, 30)),
    )
    [out] = demote_alphaless_headings([text_block])
    assert out.kind == "text"
    assert out.text == "6"


def _numbered_heading_line(
    text: str,
    y0: float,
    *,
    size_px: float = 10.0,
    weight: int | None = None,
) -> TextLine:
    """Build a TextLine whose ``_line_text`` reconstruction reproduces
    ``text``. Per-word tokens are spaced wider than per-char so the
    inter-token gap-statistic infers word boundaries the same way the
    real pdfium per-char path does.

    Passing ``weight`` stamps every char's ``font_weight`` — used by
    bold-block tests to mark the line as overwhelmingly bold."""
    words = text.split()
    tokens: list[TextToken] = []
    x = 0.0
    for wi, word in enumerate(words):
        for c in word:
            tokens.append(
                _token(
                    x,
                    y0,
                    x + 5,
                    y0 + size_px,
                    text=c,
                    font_size_px=size_px,
                    font_weight=weight,
                )
            )
            x += 5
        if wi < len(words) - 1:
            x += 15  # wide inter-word gap so word boundary is inferred
    return _line(tokens)


def _bold_line(text: str, y0: float, *, size_px: float = 10.0, weight: int = 700) -> TextLine:
    """Backwards-compat wrapper around ``_numbered_heading_line`` —
    the two helpers used to differ only by ``font_weight``; now
    consolidated."""
    return _numbered_heading_line(text, y0, size_px=size_px, weight=weight)


def _text_block(kind: str, text: str) -> ContentBlock:
    """ContentBlock helper that populates ``text`` (the standard
    ``_block`` helper above leaves text empty)."""
    return ContentBlock(
        kind=kind,
        text=text,
        bbox=BBoxPt((0, 0, 100, 100)),
        bbox_px=BBoxPx((0, 0, 100, 100)),
    )


def test_demote_code_block_with_rfc_prose_to_text() -> None:
    """RFC body paragraphs typeset in monospace get tagged ``code`` by
    heron. The contents are prose with no code-syntax markers and
    plenty of words — demote to ``text`` so the rendering drops the
    triple-backtick fence."""
    block = _text_block(
        "code",
        "999, 899, 800, 699 - Requests for Comments Summary\n"
        "825 - Request for Comments on Requests for Comments\n"
        "629 - Scenario for Using the Network Journal",
    )
    out = demote_code_blocks_with_prose_content([block])
    assert out[0].kind == "text"


def test_demote_code_preserves_blocks_with_semicolons() -> None:
    """A semicolon conservatively keeps this text classified as code, even though
    prose can also contain semicolons."""
    block = _text_block(
        "code",
        'int main() {\n    printf("hello");\n    return 0;\n}',
    )
    out = demote_code_blocks_with_prose_content([block])
    assert out[0].kind == "code"


def test_demote_code_preserves_blocks_with_assignment() -> None:
    """``x = 5`` style assignment (with surrounding whitespace) is
    code, even when ``;`` and ``{}`` are absent (Python case).
    The whitespace requirement keeps URL-style ``key=val`` and
    math ``y=x`` out of the code bucket."""
    block = _text_block(
        "code",
        "def add(a, b):\n    total = a + b\n    return total",
    )
    out = demote_code_blocks_with_prose_content([block])
    assert out[0].kind == "code"


def test_demote_code_preserves_blocks_with_function_calls() -> None:
    """``foo(`` (identifier immediately followed by ``(``) signals a
    function call. Prose uses parens for parenthetical remarks where
    ``(`` is preceded by whitespace, so this discriminates code from
    prose-with-parens."""
    block = _text_block("code", "fetch_data(url, timeout=30) returns the JSON payload")
    out = demote_code_blocks_with_prose_content([block])
    assert out[0].kind == "code"


def test_demote_code_preserves_ascii_art() -> None:
    """RFC packet diagrams are ASCII art with high ``|``/``+``/``-``
    density. Demoting to ``text`` would collapse newlines and destroy
    the diagram. The art-vs-words ratio keeps them as ``code`` so the
    triple-backtick fence preserves the visual structure."""
    block = _text_block(
        "code",
        "+-+-+-+-+-+-+-+-+\n| HEADER |\n+-+-+-+-+-+-+-+-+\n| QUESTION |\n+-+-+-+-+-+-+-+-+",
    )
    out = demote_code_blocks_with_prose_content([block])
    assert out[0].kind == "code"


def test_demote_code_preserves_short_text_blocks() -> None:
    """Short blocks (< 5 alphabetic words) without code syntax don't
    carry enough evidence either way — leave as code to avoid
    demoting things like a license stamp ``MIT-2.0`` or a single
    file path."""
    block = _text_block("code", "MIT License v2.0 stamp")
    out = demote_code_blocks_with_prose_content([block])
    assert out[0].kind == "code"


def test_demote_code_no_change_on_non_code_kinds() -> None:
    """The function only touches blocks whose ``kind`` is ``code``;
    all other kinds pass through unchanged."""
    inputs = [
        _text_block("text", "A paragraph of body text"),
        _text_block("section_header", "Section heading"),
        _text_block("table", "Table content"),
        _text_block("picture", ""),
    ]
    out = demote_code_blocks_with_prose_content(inputs)
    for i, block in enumerate(out):
        assert block.kind == inputs[i].kind
        assert block.text == inputs[i].text


def test_drop_orphan_list_marker_drops_middot_only_block() -> None:
    """SEC bullet-only blocks (``·`` with text == ``"·"``) are dropped
    so the rendered output no longer contains noise paragraphs between
    the list items."""
    inputs = [
        _text_block("text", "Intro paragraph before the list."),
        _text_block("text", "·"),
        _text_block("text", "·"),
        _text_block("text", "The Bank must create a Compliance Committee …"),
    ]
    out = drop_orphan_list_marker_blocks(inputs)
    kinds_and_texts = [(b.kind, b.text) for b in out]
    assert kinds_and_texts == [
        ("text", "Intro paragraph before the list."),
        ("text", "The Bank must create a Compliance Committee …"),
    ]


def test_drop_orphan_list_marker_drops_each_marker_variant() -> None:
    """Every glyph in ``_LIST_MARKER_ONLY_RE``'s character class is
    droppable, including the round, small, square, diamond, arrow,
    and dash variants. One representative per family is enough; the
    regex's character class is the single source of truth."""
    for marker in ("•", "·", "◦", "■", "◆", "▶", "-", "*"):
        out = drop_orphan_list_marker_blocks(
            [
                _text_block("text", marker),
                _text_block("text", "Real content line"),
            ]
        )
        assert len(out) == 1, f"failed to drop marker {marker!r}"
        assert out[0].text == "Real content line"


def test_drop_orphan_list_marker_preserves_marker_plus_content() -> None:
    """A block containing a marker followed by item text is a real
    bulleted list item — the marker isn't orphaned and the strip-
    leading-marker logic in ``markdown_export`` will handle it.
    Anchor-end ``$`` on the regex ensures these stay."""
    keep_texts = ["• Item one", "- Item two", "· Compliance check", "* Footnote"]
    inputs = [_text_block("text", t) for t in keep_texts]
    out = drop_orphan_list_marker_blocks(inputs)
    assert [b.text for b in out] == keep_texts


def test_drop_orphan_list_marker_preserves_non_text_kinds() -> None:
    """A block with a non-``text``/``list_item`` kind passes through
    even if its text happens to match a marker (e.g., a heading
    decorated with a leading bullet — handled elsewhere by the
    markdown_export marker-strip pass)."""
    inputs = [
        _text_block("section_header", "•"),
        _text_block("title", "·"),
        _text_block("table", "-"),
        _text_block("picture", "*"),
    ]
    out = drop_orphan_list_marker_blocks(inputs)
    assert [(b.kind, b.text) for b in out] == [(b.kind, b.text) for b in inputs]


def test_drop_orphan_list_marker_handles_marker_with_whitespace() -> None:
    """Whitespace around a sole marker (``  •  `` with leading/trailing
    spaces from extraction noise) still matches and is dropped — the
    regex allows ``\\s*`` on both sides of the marker char."""
    out = drop_orphan_list_marker_blocks(
        [
            _text_block("text", "   ·   "),
            _text_block("text", "\t• "),
            _text_block("text", "Body"),
        ]
    )
    assert [b.text for b in out] == ["Body"]


def test_drop_orphan_list_marker_handles_list_item_kind() -> None:
    """Heron's own ``list_item`` blocks can also arrive marker-only when
    a margin-bullet got recognized as a list item without any text.
    Drop those too, not just ``text``-kind blocks."""
    out = drop_orphan_list_marker_blocks(
        [
            _text_block("list_item", "•"),
            _text_block("list_item", "• Real item with text"),
        ]
    )
    assert len(out) == 1
    assert out[0].text == "• Real item with text"


def test_demote_colon_caps_demotes_field_labels_spares_real_headings() -> None:
    # FALSE field/run-in labels (should demote to text):
    false_labels = [
        "COMMENTS:",
        "OTHER REFERENCES:",
        "DEPENDENCIES:",
        "PROPERTY ADDRESS:",
        "AGENCY CUSTOMER ID:",
    ]
    # GENUINE headings that happen to be all-caps + colon (must survive):
    real_headings = [
        "5. EARNEST MONEY AND TERMINATION OPTION:",  # enumerated
        "I: PATIENT INFORMATION:",  # roman enumerator
        "E. TITLE NOTICES:",  # lettered enumerator
        "ANNEXURE I:",  # division keyword
        "SYNTHESIS CHAPTER:",  # division keyword
        "THE GRAND JURY CHARGES:",  # 4 words > cap
    ]
    # Non-targets (must survive): no colon, or mixed-case (the 9 GT colon
    # headings are mixed-case), or not a section_header.
    untouched = [
        _sh_text("NOTES TO FINANCIAL STATEMENTS", 0.0),  # all-caps, NO colon
        _sh_text("Procedure:", 0.0),  # mixed-case GT-style colon heading
        _sh_text("As a boater:", 0.0),  # mixed-case GT-style colon heading
        ContentBlock(  # a body label that is NOT a heading stays text
            kind="text", text="STATUS:", bbox=BBoxPt((0, 0, 1, 1)), bbox_px=BBoxPx((0, 0, 1, 1))
        ),
    ]
    blocks = (
        [_sh_text(t, 0.0) for t in false_labels]
        + [_sh_text(t, 0.0) for t in real_headings]
        + untouched
    )
    out = demote_colon_terminated_caps_headings(blocks)

    by_text = {b.text: b.kind for b in out}
    n_demoted = sum(
        1
        for orig, res in zip(blocks, out, strict=True)
        if orig.kind == "section_header" and res.kind == "text"
    )
    assert n_demoted == len(false_labels)
    for t in false_labels:
        assert by_text[t] == "text", t
    for t in real_headings:
        assert by_text[t] == "section_header", t
    assert by_text["NOTES TO FINANCIAL STATEMENTS"] == "section_header"
    assert by_text["Procedure:"] == "section_header"
    assert by_text["As a boater:"] == "section_header"


def _char_line(
    text: str, y0: float, y1: float, *, font_weight: int | None = None, font_size_px: float = 10.0
) -> TextLine:
    """A line of per-CHAR tokens (5 px glyphs, 10 px word gaps) — the real extraction grain
    (pdfium emits each glyph as its own token), which is what exposes the union scramble that
    whole-text single-token fixtures can never catch."""
    tokens: list[TextToken] = []
    x = 0.0
    for ch in text:
        if ch == " ":
            x += 10.0
            continue
        tokens.append(
            _token(x, y0, x + 5.0, y1, text=ch, font_size_px=font_size_px, font_weight=font_weight)
        )
        x += 5.0
    return _line(tokens)
