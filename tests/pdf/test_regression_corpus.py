"""Cross-corpus first-page checks for character accounting and markdown invariants.

Every glyph must be assigned or counted as unassigned. Degenerate table dividers and
consecutive bare-image placeholders must not survive rendering. The first-page limit
keeps this broader corpus check bounded.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from chowder.pdf.markdown_export import render_page_markdown
from chowder.pdf.types import PageResult

# Reuse the canonical hybrid-pipeline harness to keep corpus tests aligned.
from tests.pdf.test_hybrid_path_end_to_end import (
    _extract_single_page,
    _pages,
    _run,
    pytestmark,
)

__all__ = ["pytestmark"]


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_PDFS = sorted(p for p in DATA_DIR.iterdir() if p.suffix.lower() == ".pdf")


# Matches a markdown line that is *only* a pipe-table divider, e.g.
# "| --- |", "|---|---|", "| :---: | :---: |".
_PIPE_DIVIDER_LINE = re.compile(r"^\s*\|[\s\-:|]+\|\s*$", re.MULTILINE)
_BARE_IMAGE_LINE = "<!-- image -->"


@pytest.fixture(scope="module", params=_PDFS, ids=lambda p: p.stem)
def first_page(request: pytest.FixtureRequest) -> tuple[Path, PageResult, str]:
    """Hybrid-parse page 1 of the parametrized PDF once per module.
    Returns ``(pdf_path, page_result, rendered_markdown)`` so the three
    invariant tests share a single pipeline run per PDF instead of
    each rebuilding the pipeline from scratch."""
    pdf_path: Path = request.param
    one_page = _extract_single_page(pdf_path, page_no_0idx=0)
    out = _run(one_page, parent_id=f"{pdf_path.stem}-p1-regression")
    pages = _pages(out)
    assert pages, f"{pdf_path.name}: no PageResult emitted"
    return pdf_path, pages[0], render_page_markdown(pages[0])


def test_first_page_lossless_invariant(
    first_page: tuple[Path, PageResult, str],
) -> None:
    """Per-page char accounting must close on every PDF in the
    fixture corpus, not just the two specifically-tested pages."""
    pdf_path, p, _ = first_page
    assert p.n_chars_unassigned >= 0, (
        f"{pdf_path.name}: negative n_chars_unassigned={p.n_chars_unassigned} — "
        f"chars are being claimed by multiple regions. "
        f"n_chars_in_page={p.n_chars_in_page}, "
        f"n_chars_assigned={p.n_chars_assigned}."
    )
    assert p.n_chars_in_page == p.n_chars_assigned + p.n_chars_unassigned, (
        f"{pdf_path.name}: lossless invariant violated. "
        f"n_chars_in_page={p.n_chars_in_page}, "
        f"n_chars_assigned={p.n_chars_assigned}, "
        f"n_chars_unassigned={p.n_chars_unassigned}."
    )


def test_first_page_markdown_has_no_degenerate_pipe_tables(
    first_page: tuple[Path, PageResult, str],
) -> None:
    """Chowder’s degeneration policy requires a pipe-table divider to have a
    header row and at least one body row. GFM itself permits header-only tables;
    this test enforces the stricter project rendering policy."""
    pdf_path, _, md = first_page
    lines = md.split("\n")

    for i, line in enumerate(lines):
        if not _PIPE_DIVIDER_LINE.match(line):
            continue
        prev_line = lines[i - 1].strip() if i > 0 else ""
        next_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
        # Header above and at least one data row below — both must be
        # non-empty pipe-table rows (start with "|").
        assert prev_line.startswith("|") and next_line.startswith("|"), (
            f"{pdf_path.name}: degenerate pipe-table at line {i}. "
            f"prev={prev_line!r}, divider={line!r}, next={next_line!r}"
        )


def test_first_page_markdown_collapses_bare_image_runs(
    first_page: tuple[Path, PageResult, str],
) -> None:
    """``render_page_markdown`` collapses runs of *bare* picture blocks
    (no caption / embedded text). A captioned picture followed by a
    bare picture legitimately renders two adjacent placeholders — that
    case is unit-tested in ``test_markdown_export``. Here we only
    catch the noisy regression class: 3+ bare placeholders in a row,
    which is what the finance_55/56/57 horizontal-stripe bug produced
    (100+ adjacent bare placeholders pre-fix)."""
    pdf_path, _, md = first_page
    triple_bare = "\n\n".join([_BARE_IMAGE_LINE] * 3)
    assert triple_bare not in md, (
        f"{pdf_path.name}: found 3+ consecutive bare-image placeholders "
        f"in rendered markdown — render_page_markdown's collapse "
        f"regressed."
    )
