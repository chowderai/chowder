"""Per-stream output-row budget carried in WorkUnit metadata for LIMIT pushdown.

Static exhaustion truncates production. Growable exhaustion pauses until ``grant``
adds capacity, with cancellation polled while waiting. A dynamically paced parent
therefore completes in full.

Budgets must travel with a stream's units, never on process-shared Stage instances,
which would mix concurrent queries. Shared mutation requires both ends in one process.
See ``src/row_budget.rs``.
"""

from __future__ import annotations

from chowder._native import RowBudget

__all__ = [
    "EXPLODE_CEILING_KEY",
    "EXPLODE_TRUNCATED_KEY",
    "ROW_BUDGET_KEY",
    "RowBudget",
]

ROW_BUDGET_KEY = "row_budget"
"""Metadata key carrying a stream's ``RowBudget`` on its INPUT WorkUnits.
The explode stage claims from it, then strips it — children never carry it."""

EXPLODE_TRUNCATED_KEY = "explode_truncated"
"""Metadata key stamped (``True``) on an explode's children when a STATIC
budget cut the explode short of the parent's full fan-out (a dynamic budget
paces instead of truncating — see the module docstring). The reducer reads
it to mark the reassembled parent ``incomplete`` — partial output must never
be mistaken for (or cached as) the parent's full parse. (Named for the
mechanism, not any domain: the engine layer knows explodes and budgets,
not documents.)"""

EXPLODE_CEILING_KEY = "explode_ceiling"
"""Metadata key carrying a PER-PARENT fan-out cap (an ``int`` — the max child index to emit,
1-based) on an explode's INPUT WorkUnits. Unlike ``ROW_BUDGET_KEY`` (a stream-WIDE row quota
claimed across parents), this bounds EACH parent independently — the explode takes
``min(fan_out, ceiling)`` children, so it composes with (doesn't consume) the row budget. Set
by a pushed structural predicate on the child-index column (``read_documents``'s ``page_number``); a
below-full cap trips ``EXPLODE_TRUNCATED_KEY`` (incomplete, uncached), exactly like a static budget
cutting the explode short. ``None`` ⟹ no cap. Like ``ROW_BUDGET_KEY``, it's stripped from
children."""
