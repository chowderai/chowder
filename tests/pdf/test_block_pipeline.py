"""Tests for the block-normalization pass chain — the single source of truth shared by
AssemblyStage (HYBRID) and FastParseStage (FAST), now the pass table in
``src/pdf/assembly/blocks.rs``.

The point of centralizing this chain is that the two paths CANNOT silently diverge (they did
before: FAST dropped 5 of HYBRID's passes while comments claimed parity). The chain is data:
``normalize_blocks`` runs the table and ``normalize_block_passes`` reports the ordered names it
runs for a route, so these tests pin the exact ordered pass sequence and the
FAST-is-a-strict-ordered-subset-of-HYBRID property from the same table the runtime executes."""

from __future__ import annotations

from chowder._native import normalize_block_passes, normalize_blocks

# The full ordered HYBRID sequence. ``order_blocks`` splits the chain into
# pre-reading-order and post-reading-order passes.
FULL_SEQUENCE = [
    "promote_blocks_to_headings",
    "demote_sentence_like_headings",
    "demote_list_marker_lead_in_headings",
    "demote_bare_date_headings",
    "split_multi_heading_blocks",
    "split_multi_line_page_band_blocks",
    "merge_page_band_rows",
    "order_blocks",
    "demote_alphaless_headings",
    "demote_table_lead_in_headings",
    "demote_colon_terminated_caps_headings",
    "demote_code_blocks_with_prose_content",
    "drop_orphan_list_marker_blocks",
]

# Passes that run in HYBRID only (heron false-positive demotes FAST never needs).
HYBRID_ONLY = {
    "demote_list_marker_lead_in_headings",
    "demote_bare_date_headings",
    "demote_table_lead_in_headings",
    "demote_colon_terminated_caps_headings",
    "demote_code_blocks_with_prose_content",
}


def test_hybrid_runs_full_ordered_sequence() -> None:
    assert normalize_block_passes(True) == FULL_SEQUENCE
    assert (
        normalize_blocks([], page_lines=[], page_width_px=100, page_height_px=100, hybrid=True)
        == []
    )


def test_fast_runs_strict_ordered_subset() -> None:
    calls = normalize_block_passes(False)
    expected_fast = [p for p in FULL_SEQUENCE if p not in HYBRID_ONLY]
    assert calls == expected_fast
    # FAST must be an ORDER-PRESERVING subsequence of HYBRID — the divergence
    # guard: FAST can omit passes but never reorder them or run one HYBRID lacks.
    assert calls == [p for p in FULL_SEQUENCE if p in calls]
    assert "order_blocks" in calls
    assert (
        normalize_blocks([], page_lines=[], page_width_px=100, page_height_px=100, hybrid=False)
        == []
    )
