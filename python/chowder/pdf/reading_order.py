"""Reading-order resolution for ``ContentBlock`` lists using native XY-Cut++.

The algorithm adapts arXiv:2504.10258, "XY-Cut++: Advanced Layout Ordering via
Hierarchical Mask Mechanism on a Novel Benchmark". The implementation in
``src/pdf/layout/reading_order.rs`` owns three phases:

1. Pre-mask blocks whose longest side exceeds ``β × upper_median(longest sides)`` and
   that substantially overlap at least ``cross_layout_min_overlaps`` other blocks.
   Substantial overlap requires more than one render pixel on both axes; edge
   contact does not count. Size alone cannot distinguish a tall body paragraph or
   a wide banner from content that crosses other blocks, so overlap is required.
2. Recursively partition the remaining blocks, choosing the cut axis from the
   cross-layout/single-layout area ratio in each region. Prefer Y above ``θ_v``
   and X otherwise; use the other axis if necessary and sort uncut leaves by
   ``(top, left)``.
3. Reinsert pre-masked blocks by label priority using the intersection, boundary,
   vertical-continuity and horizontal-order costs. Match against a candidate snapshot
   for each label, then stably sort by ``(Index, LabelPriority, Y1, X1)`` (Algorithm 1).
   Weights combine page
   dimensions (Eq. 9) and label semantics (Eq. 10); title-family labels share
   weights regardless of orientation.

The former page-relative width/height heuristic could misclassify tall body
paragraphs. Keep classification tied to relative block size plus substantial
2D overlap, rather than adding a size-only shortcut.

``ReadingOrderConfig`` exposes the thresholds and matching weights. The result
is a deterministic permutation: no input block is synthesized or omitted.
"""

from __future__ import annotations

from dataclasses import dataclass

from chowder.pdf.types import ContentBlock

_TITLE_KINDS: frozenset[str] = frozenset({"title", "page_header", "page_footer"})
"""Title-family labels for native cross-modal reinsertion weights.

These flags affect reinsertion only; pre-mask membership is determined by
geometry. Page-edge banners need not be extracted by semantic kind.
"""


@dataclass(frozen=True, slots=True)
class ReadingOrderConfig:
    """Knobs for ``order_blocks``."""

    cross_layout_width_multiplier: float = 1.3
    """The ``β`` multiplier on the median of blocks' longest sides (paper §3.1).
    A candidate must also substantially overlap ``cross_layout_min_overlaps``
    other blocks; size alone does not qualify it."""

    cross_layout_min_overlaps: int = 2
    """Minimum overlapping blocks for a size-qualified pre-mask candidate.
    Overlap must exceed one render pixel on both axes, matching the native
    layout geometry policy; shared edges and sub-pixel intersections do not count."""

    density_threshold: float = 0.9
    """Paper's ``θ_v``. ``τ_d = Σ(cross-layout area) / Σ(single-layout
    area)`` above this → preferred axis is Y (XY-Cut, newspaper-like
    horizontal bands first). Else → preferred axis is X (YX-Cut,
    paper-like columns first). Paper default 0.9."""

    cross_modal_w_edge: float = 1.0
    """Paper's ``w_edge`` (arXiv:2504.10258 §4.3, φ₂ boundary
    proximity). Multiplier on the edge-to-edge distance term in the
    reinsertion cost function. The paper grid-searches this per-
    corpus on 2.8k documents; default 1.0 matches "no extra weight"
    and lets dynamic+semantic weights drive the relative ranking."""

    cross_modal_tau_overlap: float = 0.1
    """Paper's ``τ_overlap`` (arXiv:2504.10258 §4.3, φ₁ intersection
    threshold). When ``intersection / min(area_p, area_c) <
    τ_overlap``, the candidate triggers the binary direction-or-
    overlap penalty. 0.1 lets a candidate count as "overlapping
    enough" when at least 10% of the smaller bbox is inside the
    intersection — small enough to match a banner against the
    columns it crosses, large enough to reject unrelated blocks."""


def _native_order_blocks(
    blocks: list[ContentBlock],
    page_width_px: int,
    page_height_px: int,
    cfg: ReadingOrderConfig,
) -> list[ContentBlock]:
    """Run the XY-Cut++ ordering in native Rust (``order_blocks_native``) and reorder ``blocks`` by
    the returned permutation."""
    from chowder._native import order_blocks_native

    ls = [float(b.bbox_px[0]) for b in blocks]
    ts = [float(b.bbox_px[1]) for b in blocks]
    rs = [float(b.bbox_px[2]) for b in blocks]
    bs = [float(b.bbox_px[3]) for b in blocks]
    is_title = [b.kind in _TITLE_KINDS for b in blocks]
    perm = order_blocks_native(
        ls,
        ts,
        rs,
        bs,
        is_title,
        float(page_width_px),
        float(page_height_px),
        cfg.cross_layout_width_multiplier,
        cfg.cross_layout_min_overlaps,
        cfg.density_threshold,
        cfg.cross_modal_w_edge,
        cfg.cross_modal_tau_overlap,
    )
    return [blocks[i] for i in perm]


def order_blocks(
    blocks: list[ContentBlock],
    *,
    page_width_px: int,
    page_height_px: int,
    config: ReadingOrderConfig | None = None,
) -> list[ContentBlock]:
    """Return ``blocks`` in XY-Cut++ reading order.

    ``page_width_px`` and ``page_height_px`` are used as
    ``M = max(page_w, page_h)`` for the dynamic weights in the
    cross-modal-matching cost function (paper Eq. 9). Without
    them the four φ terms would lose their relative scaling.

    For fixed ordered inputs and configuration, returns a deterministic permutation of the input:
    every block appears exactly once. No I/O or synthesized blocks. Cross-layout extraction can
    apply on single-column pages too; this is not a general equivalence to top-left sorting.
    """
    cfg = config or ReadingOrderConfig()
    if len(blocks) <= 1:
        return list(blocks)

    return _native_order_blocks(blocks, page_width_px, page_height_px, cfg)
