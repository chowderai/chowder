"""Chowder's binder fallbacks (nested paths on outer columns, SELECT aliases, 5+-part paths) never
resolve a name that is ambiguous in its scope: such a query is rejected, as on `main` and in stock
DataFusion, instead of binding the outer scope's column or the alias (a silent wrong answer).

Shape (for the differential fuzzer): two FROM relations sharing a struct column `s`, an enclosing
query (EXISTS / LATERAL / set operation / nested subquery) with a column `s` too, and a dotted path
`s.v…` at depth 1–6 inside — optionally with a SELECT alias also named `s`.

Bare and bracket references to an ambiguous name (`k`, `s['v']`) are stock DataFusion's own
resolution, which can pick the outer column (an upstream bug, tracked separately); Chowder leaves
queries stock plans exactly as stock plans them."""

from __future__ import annotations

import chowder
import pytest

S = (
    "named_struct('v', named_struct('a', named_struct('b', named_struct('c', "
    "named_struct('d', named_struct('e', {n}))))))"
)
CTES = (
    f"WITH a AS (SELECT {S.format(n=1)} AS s, 1 AS k), "
    f"b AS (SELECT {S.format(n=2)} AS s, 2 AS k), "
    f"o AS (SELECT {S.format(n=99)} AS s, 99 AS k) "
)
PATHS = ["v", "v.a", "v.a.b", "v.a.b.c", "v.a.b.c.d", "v.a.b.c.d.e"]


def _error(sql: str) -> str:
    with chowder.Engine(progress=False) as engine, pytest.raises(chowder.SQLError) as caught:
        engine.sql(sql).to_arrow_table()
    return str(caught.value)


AMBIGUOUS = [
    *[
        (
            f"exists.dotted_{i + 1}",
            f"SELECT 1 FROM o WHERE EXISTS (SELECT 1 FROM a CROSS JOIN b WHERE s.{p} IS NOT NULL)",
        )
        for i, p in enumerate(PATHS)
    ],
    (
        "alias_named_like_the_column.dotted",
        "SELECT 1 FROM o WHERE EXISTS "
        "(SELECT named_struct('v', 7) AS s FROM a CROSS JOIN b WHERE s.v = 7)",
    ),
    (
        "nested_two_levels",
        "SELECT 1 FROM o WHERE EXISTS (SELECT 1 FROM a WHERE EXISTS "
        "(SELECT 1 FROM a AS x CROSS JOIN b WHERE s.v.a IS NOT NULL))",
    ),
    ("lateral", "SELECT 1 FROM o, LATERAL (SELECT s.v AS w FROM a CROSS JOIN b) AS l"),
    (
        "set_operation",
        "SELECT 1 FROM o WHERE EXISTS (SELECT k FROM a CROSS JOIN b WHERE s.v IS NOT NULL "
        "UNION ALL SELECT 1)",
    ),
    ("local_only.bare", "SELECT k FROM a CROSS JOIN b"),
    ("local_only.dotted", "SELECT s.v FROM a CROSS JOIN b"),
]


@pytest.mark.parametrize(("shape", "body"), AMBIGUOUS, ids=[c[0] for c in AMBIGUOUS])
def test_an_ambiguous_path_is_rejected_not_bound_outward_or_to_an_alias(
    shape: str, body: str
) -> None:
    # main and stock DataFusion reject every one of these (ambiguity, "Nested identifiers are not
    # yet supported for OuterReferenceColumn", or "compound identifier").
    assert _error(CTES + body), shape


def test_a_using_column_is_not_ambiguous() -> None:
    with chowder.Engine(progress=False) as engine:
        rows = engine.sql(
            "WITH a AS (SELECT 1 AS k, 10 AS x), b AS (SELECT 1 AS k, 20 AS y) "
            "SELECT k, x, y FROM a JOIN b USING (k)"
        ).to_arrow_table()
    assert rows.to_pylist() == [{"k": 1, "x": 10, "y": 20}]


def test_a_unique_local_name_still_shadows_the_outer_one() -> None:
    with chowder.Engine(progress=False) as engine:
        rows = engine.sql(
            CTES + "SELECT (SELECT max(a.s.v.a.b.c.d.e) FROM a WHERE s.v.a.b.c.d.e = 1) AS m FROM o"
        ).to_arrow_table()
    assert rows.to_pylist() == [{"m": 1}]


def _rows(engine: chowder.Engine, sql: str) -> list[dict[str, object]]:
    return engine.sql(sql).to_arrow_table().to_pylist()


# The fuzzer's shape: `s` is ambiguous locally (a.s, b.s) and also an outer column (o.s).
DOT_CTES = (
    "WITH a AS (SELECT named_struct('outer', named_struct('core', 1)) AS s), "
    "b AS (SELECT named_struct('outer', named_struct('core', 2)) AS s), "
    "o AS (SELECT named_struct('outer', named_struct('core', 99)) AS s) "
)
DOT_SHAPES = [
    "SELECT o.s['outer']['core'] AS v FROM o "
    "WHERE EXISTS (SELECT 1 FROM a CROSS JOIN b WHERE {ref} = 99)",
    "SELECT l.hit FROM o, LATERAL (SELECT 1 AS hit FROM a CROSS JOIN b WHERE {ref} = 99) AS l",
]


@pytest.mark.parametrize("shape", DOT_SHAPES, ids=["exists", "lateral"])
def test_expr_dot_on_an_ambiguous_bracket_root_equals_its_bracket_form(shape: str) -> None:
    """`S['outer'].core` behaves exactly like `S['outer']['core']`, including DataFusion's
    inherited binding of an ambiguous bracket root (upstream #379): both forms change together."""
    dot = DOT_CTES + shape.format(ref="S['outer'].core")
    bracket = DOT_CTES + shape.format(ref="S['outer']['core']")
    with chowder.Engine(progress=False) as on, chowder.Engine(progress=False) as off:
        off.sql("SET chowder.sql.name_resolution_extensions = false").to_arrow_table()
        stock = _rows(off, bracket)  # the switch off is stock DataFusion
        assert stock  # non-empty: stock answers the bracket form
        assert _rows(on, dot) == _rows(on, bracket) == stock
        with pytest.raises(chowder.SQLError):
            off.sql(dot).to_arrow_table()  # `expr.field` itself is a Chowder extension
