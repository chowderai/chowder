"""AI projections defer past AI-independent sorts (`chowder_defer_ai_projection`).

`SELECT infer(...) FROM t ORDER BY id LIMIT k` used to plan `AiProjectExec` BELOW TopK, inferring
every input row and discarding all but `k` (measured at ~250x the useful inference on a 40k-row
scan). The logical rule swaps the sort below the AI projection when the sort keys don't depend on
the AI output. These tests pin both plan shape and the zero-waste execution property (`k`
inferences, not N) through the real Rust operator against the hermetic mock, plus the must-not-fire
case: ordering BY the AI output still infers every row.
"""

from __future__ import annotations

import pyarrow as pa

from tests.engine._mock_inference import mock_inference

_N_DOCS = 6
_LIMIT = 2


def _docs() -> pa.Table:
    # ids descend so ORDER BY id ASC cannot be satisfied by accident of input order; the keyword
    # 'ready' makes rows 0 and 1 (the two LOWEST ids) classify true and false respectively.
    contents = [f"doc {i} {'ready' if i % 2 == 0 else 'pending'}" for i in range(_N_DOCS)]
    return pa.table({"id": list(range(_N_DOCS - 1, -1, -1)), "content": list(reversed(contents))})


def test_topk_truncates_before_inference() -> None:
    import chowder

    with mock_inference("ready") as mock:
        with chowder.Engine() as e:
            docs = _docs()  # noqa: F841 — in-scope table binding
            table = e.sql(
                "SELECT id, infer(content, 'q?', BOOL)['output'] AS pred FROM docs "
                f"ORDER BY id LIMIT {_LIMIT}"
            ).to_arrow_table()

        assert table.num_rows == _LIMIT
        assert table.column("id").to_pylist() == [0, 1], "ORDER BY id survives the swap"
        # doc 0 contains 'ready' (true), doc 1 does not (false) — row↔result pairing intact.
        assert table.column("pred").to_pylist() == [True, False]
        assert mock.requests == _LIMIT, (
            f"TopK must truncate BEFORE inference: expected {_LIMIT} inferences for "
            f"LIMIT {_LIMIT}, measured {mock.requests} (of {_N_DOCS} input rows)"
        )


def test_topk_truncates_before_inference_through_a_subquery_alias() -> None:
    """The nested shape plans Sort → Projection(bare) → SubqueryAlias → Projection(AI); the alias
    survives the whole logical optimizer, so the rule must walk the wrapper chain — matching one
    projection deep missed this entirely (measured: full-input inference)."""
    import chowder

    with mock_inference("ready") as mock:
        with chowder.Engine() as e:
            docs = _docs()  # noqa: F841
            table = e.sql(
                "SELECT sub.pred FROM ("
                "  SELECT id, infer(content, 'q?', BOOL)['output'] AS pred FROM docs"
                f") sub ORDER BY sub.id LIMIT {_LIMIT}"
            ).to_arrow_table()

        assert table.num_rows == _LIMIT
        assert table.column("pred").to_pylist() == [True, False], "ids 0,1 in id order"
        assert mock.requests == _LIMIT, (
            f"the subquery wrapper must not defeat the deferral: expected {_LIMIT} "
            f"inferences, measured {mock.requests} (of {_N_DOCS} input rows)"
        )


def test_plan_places_ai_projection_above_topk() -> None:
    import chowder

    with mock_inference("ready"), chowder.Engine() as e:
        docs = _docs()  # noqa: F841
        plan = e.sql(
            f"SELECT infer(content, 'q?', BOOL)['output'] AS pred FROM docs "
            f"ORDER BY id LIMIT {_LIMIT}"
        ).explain()

    ai_at = plan.index("AiProjectExec")
    sort_at = plan.index("SortExec")
    assert ai_at < sort_at, f"AiProjectExec must sit ABOVE the TopK sort:\n{plan}"


def test_ordering_by_the_ai_output_still_infers_every_row() -> None:
    import chowder

    with mock_inference("ready") as mock:
        with chowder.Engine() as e:
            docs = _docs()  # noqa: F841
            table = e.sql(
                "SELECT infer(content, 'q?', BOOL)['output'] AS pred FROM docs "
                f"ORDER BY pred, id LIMIT {_LIMIT}"
            ).to_arrow_table()

        assert table.num_rows == _LIMIT
        # false sorts before true; ids 1, 3, 5 are 'pending' (false) — the two lowest win.
        assert table.column("pred").to_pylist() == [False, False]
        assert mock.requests == _N_DOCS, (
            "a sort keyed on the AI output cannot rank rows without inferring all of them"
        )
