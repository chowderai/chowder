"""Lateral SELECT aliases resolve through binder frames at every SELECT scope.

Sibling SELECT items and WHERE can reference preceding aliases, while real columns retain
lookup precedence. These tests cover subqueries, CTE bodies and correlated/LATERAL scopes,
including aliases whose own expressions are subqueries. Each scope owns its binder frame;
there is no SQL rename/expand substitution or preorder scope counter.
"""

from __future__ import annotations

import chowder
import pyarrow as pa
import pytest


@pytest.mark.parametrize("suffix", ["0", "999", "0_"])
@pytest.mark.parametrize("quoted", [False, True])
def test_alias_expansion_preserves_placeholder_like_user_columns(suffix, quoted):
    column = f"__chowder_column_alias_ref_{suffix}"
    identifier = f'"{column}"' if quoted else column
    query = (
        f"SELECT 1 AS added, added + {identifier} AS answer FROM (SELECT 9 AS {identifier}) input"
    )
    with chowder.Engine(progress=False) as engine:
        assert engine.sql(query).to_arrow_table().to_pydict() == {"added": [1], "answer": [10]}


@pytest.mark.parametrize("wrapped", [False, True])
def test_alias_placeholder_namespace_is_fresh_across_nested_scopes(wrapped):
    columns = ["__chowder_column_alias_ref_0", "__chowder_column_alias_ref_0_0"]
    query = (
        f"SELECT 1 AS added, added + {columns[0]} + {columns[1]} AS answer "
        f"FROM (SELECT 9 AS {columns[0]}, 20 AS {columns[1]}) input"
    )
    if wrapped:
        query = f"SELECT * FROM ({query}) nested"
    with chowder.Engine(progress=False) as engine:
        assert engine.sql(query).to_arrow_table().to_pydict() == {"added": [1], "answer": [30]}
        assert engine.sql(f"EXPLAIN {query}").to_arrow_table().num_rows > 0


@pytest.mark.parametrize("suffix", ["0", "999"])
def test_missing_placeholder_like_column_remains_a_sql_error(suffix):
    column = f"__chowder_column_alias_ref_{suffix}"
    # Failed alias probes preserve the original binder error, rather than reporting a
    # later substitution attempt as if it were the user's query.
    with (
        chowder.Engine(progress=False) as engine,
        pytest.raises(chowder.SQLPlanningError, match="No field named"),
    ):
        engine.sql(f"SELECT 1 AS added, added + {column} AS answer")


VEC = pa.list_(pa.float32(), 4)
EMB = pa.struct([("output", VEC)])  # the AI-envelope shape: emb.output is the FixedSizeList

# t1 ([1,0,0,0]) and t3 ([0.9,0.1,0,0]) are near (cosine ≈ 0.994); t2 ([0,1,0,0]) is near neither.
_ROWS = [(1, [1.0, 0.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0, 0.0]), (3, [0.9, 0.1, 0.0, 0.0])]

# MODULE GLOBALS, not per-test locals: chowder's table capture reads f_locals then f_globals, so a
# bare `FROM emb`/`FROM nums` resolves from here. Immutable, so sharing across engines is safe.
emb = pa.table(
    {
        "id": pa.array([r[0] for r in _ROWS], pa.int64()),
        "title": pa.array([f"t{r[0]}" for r in _ROWS], pa.string()),
        "emb": pa.array([{"output": r[1]} for r in _ROWS], EMB),
    }
)
nums = pa.table({"x": pa.array([1, 2, 3, 4], pa.int64())})
# `shadow` has a column `g`; `clean` does not — over the former a bare `g` binds to the column (a
# same-named alias never shadows it), over the latter to the alias. Proves resolution is
# SCOPE-LOCAL (same name, two scopes, two verdicts).
shadow = pa.table({"g": pa.array([1, 2], pa.int64()), "g2": pa.array([7, 8], pa.int64())})
clean = pa.table({"val": pa.array([100, 200], pa.int64())})


_LAT_ALIAS = """
SELECT a.title, c.title AS nbr, c.s
FROM emb AS a, LATERAL (
    SELECT b.title, b.emb.output AS b_vector, sim(a.emb.output, b_vector) AS s
    FROM emb AS b ORDER BY s DESC LIMIT 2
) AS c
"""
# Same query with `b_vector` inlined — the correctness oracle (no alias to resolve).
_LAT_INLINE = _LAT_ALIAS.replace(
    "b.emb.output AS b_vector, sim(a.emb.output, b_vector)",
    "sim(a.emb.output, b.emb.output)",
)


def test_lateral_alias_inside_lateral_subquery_matches_inline() -> None:
    with chowder.Engine(progress=False) as e:
        assert "KnnJoinExec" in e.sql(_LAT_ALIAS).explain()
        got = e.sql(_LAT_ALIAS).to_arrow_table().to_pydict()
        assert len(got["s"]) == 6
        assert got == e.sql(_LAT_INLINE).to_arrow_table().to_pydict()


def test_sibling_alias_in_plain_subquery() -> None:
    with chowder.Engine(progress=False) as e:
        q = "SELECT s.d FROM (SELECT x, x*2 AS d, d+1 AS e FROM nums) AS s ORDER BY s.d"
        assert e.sql(q).to_arrow_table().to_pydict()["d"] == [2, 4, 6, 8]


def test_alias_in_where_of_subquery() -> None:
    q = "SELECT s.x FROM (SELECT x, x*10 AS big FROM nums WHERE big > 15) AS s ORDER BY s.x"
    with chowder.Engine(progress=False) as e:
        assert e.sql(q).to_arrow_table().to_pydict()["x"] == [2, 3, 4]


def test_chained_alias_in_cte_body() -> None:
    q = "WITH w AS (SELECT x, x+100 AS h, h*2 AS h2 FROM nums) SELECT h, h2 FROM w ORDER BY h"
    with chowder.Engine(progress=False) as e:
        d = e.sql(q).to_arrow_table().to_pydict()
        assert d["h"] == [101, 102, 103, 104]
        assert d["h2"] == [202, 204, 206, 208]


def test_lateral_alias_two_levels_deep() -> None:
    # Resolve an alias in the innermost of two subqueries, exercising nested binder frames.
    q = (
        "SELECT o.d FROM (SELECT s.d FROM (SELECT x*2 AS d, d+100 AS e FROM nums) AS s) AS o "
        "ORDER BY o.d"
    )
    with chowder.Engine(progress=False) as e:
        assert e.sql(q).to_arrow_table().to_pydict()["d"] == [2, 4, 6, 8]


def test_subquery_valued_alias_in_subquery() -> None:
    # A subquery-valued alias referenced by a sibling inside another subquery must retain
    # its expression and lookup scope through the binder.
    q = "SELECT s.m2 FROM (SELECT (SELECT max(x) FROM nums) AS m, m+1 AS m2 FROM nums LIMIT 1) AS s"
    with chowder.Engine(progress=False) as e:
        assert e.sql(q).to_arrow_table().to_pydict()["m2"] == [5]


def test_column_wins_over_a_same_named_alias_in_a_subquery() -> None:
    # Inside the subquery, alias `g` = g2 shares the real column `g` of `shadow`; the sibling
    # `g + 1` binds to the column (1, 2), as in standard SQL and stock DataFusion.
    q = "SELECT s.c FROM (SELECT g2 AS g, g + 1 AS c FROM shadow) AS s ORDER BY s.c"
    with chowder.Engine(progress=False) as e:
        assert e.sql(q).to_arrow_table().to_pydict()["c"] == [2, 3]


def test_clean_and_identity_alias_in_subquery_resolve() -> None:
    with chowder.Engine(progress=False) as e:
        clean_q = "SELECT s.c FROM (SELECT g2 AS a2, a2 + 1 AS c FROM shadow) AS s ORDER BY s.c"
        assert e.sql(clean_q).to_arrow_table().to_pydict()["c"] == [8, 9]
        ident_q = "SELECT s.g FROM (SELECT g AS g, g + 1 AS d FROM shadow WHERE g > 1) AS s"
        assert e.sql(ident_q).to_arrow_table().to_pydict()["g"] == [2]


def test_same_alias_name_across_scopes_is_isolated() -> None:
    # Same name `g` in two subquery scopes: alias-only over `clean` (substituted), a real column
    # over `shadow` (the column wins). Each scope must get its own verdict, neither masking the
    # other.
    mixed = (
        "SELECT s1.r1, s2.r2 FROM (SELECT val AS g, g+1 AS r1 FROM clean) AS s1,"
        " (SELECT g2 AS g, g+1 AS r2 FROM shadow) AS s2"
    )
    both_clean = (
        "SELECT s1.r1, s2.r2 FROM (SELECT val AS g, g+1 AS r1 FROM clean) AS s1,"
        " (SELECT val AS g, g*2 AS r2 FROM clean) AS s2"
    )
    with chowder.Engine(progress=False) as e:
        d = e.sql(mixed).to_arrow_table().to_pydict()
        pairs = sorted(zip(d["r1"], d["r2"], strict=True))
        assert pairs == [(101, 2), (101, 3), (201, 2), (201, 3)]
        d = e.sql(both_clean).to_arrow_table().to_pydict()
        assert d["r1"] == [101, 101, 201, 201]
        assert d["r2"] == [200, 400, 200, 400]


def test_top_level_alias_unchanged() -> None:
    with chowder.Engine(progress=False) as e:
        d = e.sql("SELECT x, x+1 AS y, y*2 AS z FROM nums ORDER BY x").to_arrow_table().to_pydict()
        assert d["y"] == [2, 3, 4, 5]
        assert d["z"] == [4, 6, 8, 10]


def test_ddl_side_effects_never_fire_during_alias_probes() -> None:
    """Alias resolution is pure planning: a rejected CTAS must not create its table.
    An aggregate alias cannot be substituted into WHERE; a CTAS that plans successfully
    executes exactly once."""
    import chowder
    import pyarrow as pa
    import pytest

    with chowder.Engine(progress=False) as e:
        docs = pa.table({"content": ["alpha", "beta"]})  # noqa: F841 — frame-captured
        with pytest.raises(Exception, match="Aggregate functions are not allowed in the WHERE"):
            e.sql(
                "CREATE TABLE probe_out AS SELECT count(*) AS n FROM docs WHERE n > 0"
            ).to_arrow_table()
        with pytest.raises(Exception, match="probe_out"):
            e.sql("SELECT * FROM probe_out").to_arrow_table()
        # The column wins over the same-named alias: stock-valid, so it plans and runs once.
        e.sql(
            "CREATE TABLE probe_ok AS "
            "SELECT upper(content) AS content FROM docs WHERE content LIKE 'a%'"
        ).to_arrow_table()
        assert e.sql("SELECT * FROM probe_ok").to_arrow_table().to_pydict() == {
            "content": ["ALPHA"]
        }


_COLLIDE = "(SELECT 1 AS g, 2 AS h, 7 AS g2, -1 AS h2) t"


def test_an_unrelated_probe_failure_never_turns_a_column_into_an_alias() -> None:
    """Review repro: `g` and `h` are columns, `k` is alias-only, and `g`'s alias is an aggregate.
    `h` must stay the column (2 > 0): reading it as the alias `h2` (-1) silently drops the row.
    DuckDB returns the same single row."""
    q = (
        f"SELECT sum(g2) AS g, h2 AS h, 1 AS k FROM {_COLLIDE} "
        "WHERE g > 0 AND h > 0 AND k > 0 GROUP BY h2"
    )
    with chowder.Engine(progress=False) as e:
        assert e.sql(q).to_arrow_table().to_pydict() == {"g": [7], "h": [-1], "k": [1]}


def test_colliding_names_stay_columns_beside_an_alias_only_name() -> None:
    q = f"SELECT g2 AS g, h2 AS h, g2 + h2 AS k FROM {_COLLIDE} WHERE g > 0 AND h > 0 AND k > 5"
    with chowder.Engine(progress=False) as e:
        assert e.sql(q).to_arrow_table().to_pydict() == {"g": [7], "h": [-1], "k": [6]}


def test_an_ungrouped_colliding_column_is_an_error_not_the_alias() -> None:
    """`h` is a column that isn't grouped: DuckDB and stock DataFusion reject the query. A failure
    that isn't DataFusion reporting `h` missing is never a reason to read `h` as its alias."""
    q = "SELECT h2 AS h, h + 1 AS c FROM (SELECT 2 AS h, -1 AS h2) t WHERE h > 1 GROUP BY h2"
    with chowder.Engine(progress=False) as e, pytest.raises(Exception, match="GROUP BY"):
        e.sql(q).to_arrow_table()
