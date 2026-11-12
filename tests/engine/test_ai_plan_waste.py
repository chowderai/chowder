"""Inference-count regression net over AI query-plan shapes.

Each case runs a query shape through the real Rust operators against the hermetic mock and counts
actual inference requests — plan-shape waste shows up as a number, not a suspicion. Shapes the
planner already handles optimally assert their exact minimal count (deterministic here: one input
batch, memo dedup); the conveyor's LIMIT early-stop asserts its admission window as the bound; and
the known-suboptimal shapes assert their CURRENT count as a ceiling, so fixing them passes while
regressing them (or any optimal shape) fails. This is how the ORDER BY … LIMIT deferral gap was
found; keep the net wider than the fixes.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

from tests.engine._mock_inference import mock_inference

_N = 6
#: Pin the admission window through runtime config, independently of retuned
#: managed defaults. LIMIT may legitimately admit up to one window.
_WINDOW = 4

_CASES = [
    # (id, sql, bound, mode) — mode "exact" pins optimal behavior; "ceiling" marks a measured,
    # known-suboptimal shape: a fix may lower the count, only a regression can raise it.
    (
        "baseline-projection",
        "SELECT infer(content,'q?',BOOL)['output'] AS p FROM d",
        _N,
        "exact",
    ),
    (
        "cse-identical-calls",
        "SELECT infer(content,'q?',BOOL)['output'] AS a, "
        "infer(content,'q?',BOOL)['output'] AS b FROM d",
        _N,
        "exact",
    ),
    (
        "limit-below-projection",
        "SELECT infer(content,'q?',BOOL)['output'] AS p FROM d LIMIT 2",
        2,
        "exact",
    ),
    (
        "sort-limit-defers",
        "SELECT infer(content,'q?',BOOL)['output'] AS p FROM d ORDER BY id LIMIT 2",
        2,
        "exact",
    ),
    (
        "sort-limit-defers-through-subquery",
        "SELECT p FROM (SELECT id, infer(content,'q?',BOOL)['output'] AS p FROM d) sub "
        "ORDER BY id LIMIT 2",
        2,
        "exact",
    ),
    (
        "cheap-filter-pushes-below-projection",
        "SELECT p FROM (SELECT id, infer(content,'q?',BOOL)['output'] AS p FROM d) sub "
        "WHERE id < 2",
        2,
        "exact",
    ),
    (
        "flat-join-reduces-before-projection",
        "SELECT infer(d.content,'q?',BOOL)['output'] AS p FROM d JOIN k ON d.id = k.id",
        2,
        "exact",
    ),
    (
        "filter-sort-limit-combined",
        "SELECT infer(content,'q?',BOOL)['output'] AS p, id FROM d "
        "WHERE id >= 1 ORDER BY id LIMIT 2",
        2,
        "exact",
    ),
    (
        "conveyor-limit-early-stop",
        # Every even row matches 'ready'; fetch=1 closes the conveyor within one admission
        # window (measured: exactly 1). The window is the bound because pipelining may
        # legitimately admit up to W rows before the fetch closes; 6 would be a regression.
        "SELECT id FROM d WHERE infer(content,'q?',BOOL)['output'] LIMIT 1",
        _WINDOW,
        "ceiling",
    ),
    (
        # AI below a row-reducing join (minimal: 2). Deferring expensive projections past joins
        # is future work; the memo already dedups content, so join multiplicity is not a blocker.
        "join-above-ai-subquery",
        "SELECT sub.p FROM (SELECT id, infer(content,'q?',BOOL)['output'] AS p FROM d) sub "
        "JOIN k ON sub.id = k.id",
        _N,
        "ceiling",
    ),
    (
        # CASE-guarded call runs unconditionally (minimal: 2). AiProjectRule's unconditional
        # append removes DataFusion's native branch-laziness.
        "case-guard-not-lazy",
        "SELECT CASE WHEN id < 2 THEN infer(content,'q?',BOOL)['output'] ELSE false END AS p "
        "FROM d",
        _N,
        "ceiling",
    ),
    (
        # No short-circuit between AI conjuncts (minimal: 6 + matches of the first conjunct).
        # Both conjuncts run for every row.
        "ai-conjuncts-no-cascade",
        "SELECT id FROM d WHERE infer(content,'a?',BOOL)['output'] "
        "AND infer(content,'b?',BOOL)['output']",
        2 * _N,
        "ceiling",
    ),
]


@pytest.mark.parametrize(("case", "sql", "bound", "mode"), _CASES, ids=[c[0] for c in _CASES])
def test_ai_inference_count_by_plan_shape(case: str, sql: str, bound: int, mode: str) -> None:
    import chowder

    with (
        mock_inference("ready") as mock,
        chowder.Engine(local_runtime={"llama_cpp": {"parallel": _WINDOW}}) as e,
    ):
        d = pa.table(  # noqa: F841 — in-scope table binding
            {
                "id": list(range(_N)),
                "content": [
                    f"doc {i} {'ready' if i % 2 == 0 else 'pending'} row" for i in range(_N)
                ],
            }
        )
        k = pa.table({"id": [0, 1]})  # noqa: F841
        table = e.sql(sql).to_arrow_table()
        requests = mock.requests

    assert table.num_rows > 0, "a shape that returns nothing is testing nothing"
    if mode == "exact":
        assert requests == bound, (
            f"{case}: plan-shape regression — {requests} inferences where {bound} suffice"
        )
    else:
        assert mode == "ceiling", f"unknown assertion mode {mode!r}"
        assert requests <= bound, (
            f"{case}: known-suboptimal shape got WORSE — {requests} inferences, "
            f"previously measured {bound}"
        )
