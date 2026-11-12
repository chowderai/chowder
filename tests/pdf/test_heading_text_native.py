"""The heading_classifier text predicates are Rust; these pin them to a frozen reference.

The pure lexical predicates (numbered-section / sentence-like / overlong / lead-in / heading-like /
bare-date / short-all-caps / alpha-word-ratio / latin-dominant) live in Rust
(``src/pdf/layout/heading_text.rs`` as ``chowder._native.ht_*``); the Python implementations are
gone. The golden holds their exact output, captured from the Python reference before deletion, so
this checks the NATIVE predicates against that frozen reference. The inputs cover representative
paths and
the trap that made this port hard: Python's ``str.isalpha()`` is general-category L*, tighter than
Rust's ``char::is_alphabetic()`` — hence the Tamil case, whose combining vowel signs the two
disagree on.
"""

from __future__ import annotations

import json
from pathlib import Path

import chowder._native as _native
import pytest

# Golden-key (the Python reference name) → the native predicate that replaced it.
_BOOL_PREDS = {
    "is_numbered_section_heading": _native.ht_is_numbered_section_heading,
    "is_sentence_like": _native.ht_is_sentence_like,
    "is_overlong_heading": _native.ht_is_overlong_heading,
    "is_lead_in_sentence": _native.ht_is_lead_in_sentence,
    "is_heading_like_line": _native.ht_is_heading_like_line,
    "is_bare_date": _native.ht_is_bare_date,
    "is_short_all_caps": _native.ht_is_short_all_caps,
    "is_latin_dominant": _native.ht_is_latin_dominant,
}

# Representative inputs: numbered/lettered sections, sentence-endings,
# caption lead-ins, multi-sentence, bare dates, all-caps banners, continuation
# words, math fragments, and non-Latin scripts (the isalpha divergence).
_INPUTS = [
    "",
    "  ",
    "7 Variants of sj Observer Models",
    "2.1. Diesel and biodiesel use",
    "B.3 Prompt Engineering",
    "A Contributions",
    "1. apple",
    "A man walked into the room slowly again today",
    "The following tables highlight other key measures of performance for Mobility:",
    "Table 13.2. Effect of temperature on the yield of the reaction studied here.",
    "Adverse changes in global financial markets could limit our ability to access capital.",
    "History is filled with stories of leaders. How are leaders truly made in modern times now?",
    "June 2023",
    "January 1, 2024",
    "1 June 2023",
    "Q3 Results",
    "TABLE OF CONTENTS",
    "FORM 10-Q",
    "POLICIES",
    "ITEM 1. BUSINESS OVERVIEW AND STRATEGY",
    "Section ends with OR",
    "x = 5",
    "α β γ δ",
    "மொழி வணக்கம்",  # Tamil: combining vowel signs — isalpha divergence
]


# Frozen reference outputs guard the native predicates.
_GOLDENS = json.loads((Path(__file__).parent / "goldens" / "heading_text.json").read_text())


@pytest.mark.parametrize("name", list(_BOOL_PREDS), ids=list(_BOOL_PREDS))
def test_bool_predicate_matches_the_frozen_reference(name: str) -> None:
    fn = _BOOL_PREDS[name]
    for text in _INPUTS:
        assert fn(text) == _GOLDENS[name][text], f"{name}({text!r})"


def test_alpha_word_ratio_matches_the_frozen_reference() -> None:
    for text in _INPUTS:
        assert _native.ht_alpha_word_ratio(text) == _GOLDENS["_alpha_word_ratio"][text], repr(text)


def test_every_predicate_and_input_is_covered() -> None:
    """An input or predicate added without regenerating the fixture would go unchecked."""
    assert set(_GOLDENS) == set(_BOOL_PREDS) | {"_alpha_word_ratio"}
    for name in _GOLDENS:
        assert set(_GOLDENS[name]) == set(_INPUTS)
