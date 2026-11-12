"""Nested struct access across correlation boundaries uses the DataFusion binder.

For an outer column such as a.emb, the binder constructs a get_field chain for
``a.emb.output``. These tests compare dot and bracket spellings in LATERAL,
EXISTS, and IN subqueries and preserve ordinary local name resolution.
"""

from __future__ import annotations

import chowder
import pyarrow as pa

VEC = pa.list_(pa.float32(), 4)
EMB = pa.struct([("output", VEC)])  # the AI-envelope shape: emb.output is the FixedSizeList

# t1 ([1,0,0,0]) and t3 ([0.9,0.1,0,0]) are near (cosine ≈ 0.994); t2 ([0,1,0,0]) is near neither.
_ROWS = [(1, [1.0, 0.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0, 0.0]), (3, [0.9, 0.1, 0.0, 0.0])]


def _emb_tbl() -> pa.Table:
    return pa.table(
        {
            "id": pa.array([r[0] for r in _ROWS], pa.int64()),
            "title": pa.array([f"t{r[0]}" for r in _ROWS], pa.string()),
            "emb": pa.array([{"output": r[1]} for r in _ROWS], EMB),
        }
    )


# A MODULE GLOBAL, not a per-test local: chowder's table capture reads f_locals then falls back to
# f_globals, so `FROM result` resolves from here. Immutable, so sharing it across engines is safe.
result = _emb_tbl()


_LAT_DOT = """
SELECT a.title, c.title AS neighbor_title, c.s
FROM result AS a
LEFT JOIN LATERAL (
    SELECT b.title, sim(a.emb.output, b.emb.output) AS s
    FROM result AS b ORDER BY s DESC LIMIT 2
) AS c ON true
"""
# The subscript form is the native get_field spelling that already worked — the correctness oracle.
_LAT_SUBSCRIPT = _LAT_DOT.replace("a.emb.output", "a.emb['output']")

_LAT_COMMA = """
SELECT a.title, c.title AS neighbor_title, c.s
FROM result AS a, LATERAL (
    SELECT b.title, sim(a.emb.output, b.emb.output) AS s
    FROM result AS b ORDER BY s DESC LIMIT 2
) AS c
"""


def test_lateral_dot_form_flattens_routes_and_matches_subscript() -> None:
    with chowder.Engine(progress=False) as e:
        assert "KnnJoinExec" in e.sql(_LAT_DOT).explain()
        dot = e.sql(_LAT_DOT).to_arrow_table().to_pydict()
        assert len(dot["s"]) == 6
        assert dot == e.sql(_LAT_SUBSCRIPT).to_arrow_table().to_pydict()


def test_non_correlated_nested_access_is_untouched() -> None:
    # A plain local reference keeps ordinary local field resolution.
    with chowder.Engine(progress=False) as e:
        d = (
            e.sql("SELECT a.id, a.emb.output AS v FROM result AS a ORDER BY a.id")
            .to_arrow_table()
            .to_pydict()
        )
        assert d["id"] == [1, 2, 3]
        assert d["v"][0] == [1.0, 0.0, 0.0, 0.0]


def test_nested_outer_ref_in_exists_subquery() -> None:
    q = (
        "SELECT a.id FROM result AS a WHERE EXISTS ("
        "SELECT 1 FROM result AS b WHERE b.id <> a.id AND sim(a.emb.output, b.emb.output) > 0.95"
        ") ORDER BY a.id"
    )
    with chowder.Engine(progress=False) as e:
        assert e.sql(q).to_arrow_table().to_pydict()["id"] == [1, 3]


def test_nested_outer_ref_in_in_subquery() -> None:
    q = (
        "SELECT a.id FROM result AS a WHERE a.id IN ("
        "SELECT b.id FROM result AS b WHERE sim(a.emb.output, b.emb.output) > 0.95"
        ") ORDER BY a.id"
    )
    with chowder.Engine(progress=False) as e:
        assert e.sql(q).to_arrow_table().to_pydict()["id"] == [
            1,
            2,
            3,
        ]


def test_comma_lateral_nested_outer_ref() -> None:
    # The preceding FROM item supplies the outer scope for this comma-LATERAL reference.
    with chowder.Engine(progress=False) as e:
        assert "KnnJoinExec" in e.sql(_LAT_COMMA).explain()
        dot = e.sql(_LAT_COMMA).to_arrow_table().to_pydict()
        sub = (
            e.sql(_LAT_COMMA.replace("a.emb.output", "a.emb['output']"))
            .to_arrow_table()
            .to_pydict()
        )
        assert dot == sub and len(dot["s"]) == 6


def test_textual_explain_prefix_applies_the_flatten() -> None:
    # Exercise DataFusion’s DFStatement::Explain wrapper so binder planning/name resolution
    # works through EXPLAIN as well as ordinary execution.
    with chowder.Engine(progress=False) as e:
        plan = e.sql("EXPLAIN " + _LAT_COMMA).to_arrow_table().to_pydict()
        assert any("KnnJoinExec" in p for p in plan["plan"])
