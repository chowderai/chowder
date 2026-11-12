"""Lateral SELECT-alias resolution across reference shapes.

Cases cover supported references, unsupported positions, column/alias collisions,
and identifier case folding. Expected results preserve standard SQL name lookup
while exercising Chowder's lateral-alias convenience.
"""

from __future__ import annotations

import chowder
import pytest

V = "(SELECT * FROM (VALUES (1, 'a firm'), (2, 'nope'), (3, 'the firm')) v(x, s))"
T = V + " t"

# (shape, sql, rows) — supported lateral-alias references.
UNCHANGED = [
    (
        "where.bare",
        f"SELECT x, x * 10 AS big FROM {T} WHERE big > 15 ORDER BY x",
        [(2, 20), (3, 30)],
    ),
    (
        "sibling.bare",
        f"SELECT x, x * 2 AS d, d + 1 AS e FROM {T} ORDER BY x",
        [(1, 2, 3), (2, 4, 5), (3, 6, 7)],
    ),
    (
        "where.case_insensitive",
        f"SELECT x, x * 10 AS Big FROM {T} WHERE big > 15 ORDER BY x",
        [(2, 20), (3, 30)],
    ),
    (
        "where.quoted",
        f'SELECT x, x * 10 AS "Big" FROM {T} WHERE "Big" > 15 ORDER BY x',
        [(2, 20), (3, 30)],
    ),
    (
        "where.in_function_arg",
        f"SELECT x, upper(s) AS u FROM {T} WHERE length(u) > 5 ORDER BY x",
        [(1, "A FIRM"), (3, "THE FIRM")],
    ),
    (
        "where.in_case",
        f"SELECT x, x * 10 AS big FROM {T} "
        "WHERE CASE WHEN big > 15 THEN true ELSE false END ORDER BY x",
        [(2, 20), (3, 30)],
    ),
    (
        "sibling.in_case",
        f"SELECT x, x * 10 AS big, CASE WHEN big > 15 THEN 'hi' ELSE 'lo' END AS lvl FROM {T} "
        "ORDER BY x",
        [(1, 10, "lo"), (2, 20, "hi"), (3, 30, "hi")],
    ),
    (
        "where.in_list_between",
        f"SELECT x, x * 10 AS big FROM {T} WHERE big IN (10, 30) AND big BETWEEN 5 AND 25 "
        "ORDER BY x",
        [(1, 10)],
    ),
    (
        "chain.one_level",
        f"SELECT x, x + 100 AS h, h * 2 AS h2 FROM {T} ORDER BY x",
        [(1, 101, 202), (2, 102, 204), (3, 103, 206)],
    ),
    (
        "struct.dot1",
        f"SELECT x, named_struct('o', x) AS hit FROM {T} WHERE hit.o > 1 ORDER BY x",
        [(2, {"o": 2}), (3, {"o": 3})],
    ),
    (
        "struct.dot2",
        f"SELECT x, named_struct('a', named_struct('b', x)) AS hit, hit.a.b AS y FROM {T} "
        "ORDER BY x",
        [(1, {"a": {"b": 1}}, 1), (2, {"a": {"b": 2}}, 2), (3, {"a": {"b": 3}}, 3)],
    ),
    (
        "struct.dot3_where",
        f"SELECT x, named_struct('a', named_struct('b', named_struct('c', x))) AS hit FROM {T} "
        "WHERE hit.a.b.c > 1 ORDER BY x",
        [(2, {"a": {"b": {"c": 2}}}), (3, {"a": {"b": {"c": 3}}})],
    ),
    (
        "struct.bracket",
        f"SELECT x, named_struct('o', x) AS hit FROM {T} WHERE hit['o'] > 1 ORDER BY x",
        [(2, {"o": 2}), (3, {"o": 3})],
    ),
    ("self_reference", f"SELECT x + 1 AS x FROM {T} ORDER BY x", [(2,), (3,), (4,)]),
    ("identity", f"SELECT x AS x FROM {T} WHERE x > 1 ORDER BY x", [(2,), (3,)]),
    ("qualified", f"SELECT upper(t.s) AS s FROM {T} WHERE t.s = 'nope'", [("NOPE",)]),
    (
        "subquery.scope",
        f"SELECT s.x FROM (SELECT x, x * 10 AS big FROM {T} WHERE big > 15) AS s ORDER BY s.x",
        [(2,), (3,)],
    ),
    (
        "cte.body",
        f"WITH w AS (SELECT x, x + 100 AS h, h * 2 AS h2 FROM {T}) SELECT h, h2 FROM w ORDER BY h",
        [(101, 202), (102, 204), (103, 206)],
    ),
    (
        "lateral.subquery",
        f"SELECT a.x, c.d, c.e FROM {V} AS a, LATERAL (SELECT b.x * 2 AS d, d + 1 AS e "
        f"FROM {V} AS b WHERE b.x = a.x) AS c ORDER BY a.x",
        [(1, 2, 3), (2, 4, 5), (3, 6, 7)],
    ),
    (
        "exists.scope",
        f"SELECT x FROM {T} WHERE EXISTS (SELECT q.z * 10 AS big FROM (VALUES (1), (2), (3)) q(z) "
        "WHERE big > 15 AND q.z = t.x) ORDER BY x",
        [(2,), (3,)],
    ),
    (
        "in_subquery.scope",
        f"SELECT x FROM {T} WHERE x IN (SELECT y FROM (SELECT x * 1 AS y, y + 0 AS z FROM {T}) q "
        "WHERE z > 1) ORDER BY x",
        [(2,), (3,)],
    ),
    (
        "subquery_valued_alias",
        f"SELECT s.m2 FROM (SELECT (SELECT max(x) FROM {T}) AS m, m + 1 AS m2 FROM {T} "
        "LIMIT 1) AS s",
        [(4,)],
    ),
    (
        "having.alias",
        f"SELECT x % 2 AS p, count(*) AS n FROM {T} GROUP BY x % 2 HAVING n > 1",
        [(1, 2)],
    ),
    (
        "group_by.alias",
        f"SELECT x % 2 AS p, count(*) AS n FROM {T} GROUP BY p ORDER BY p",
        [(0, 1), (1, 2)],
    ),
    ("order_by.alias", f"SELECT x * 10 AS big FROM {T} ORDER BY big DESC", [(30,), (20,), (10,)]),
]


def _nested(depth: int) -> tuple[str, str]:
    """A struct nested `depth` levels deep holding x, and its dotted path."""
    keys = "abcdef"[:depth]
    expr = "x"
    for key in reversed(keys):
        expr = f"named_struct('{key}', {expr})"
    return expr, ".".join(keys)


def _value(depth: int, x: int) -> object:
    """The Python value of `_nested(depth)` for one x."""
    value: object = x
    for key in reversed("abcdef"[:depth]):
        value = {key: value}
    return value


# Dotted alias paths deeper than the binder's four-part identifiers.
for _depth in (4, 5, 6):
    _expr, _path = _nested(_depth)
    UNCHANGED += [
        (
            f"struct.dot{_depth}_select",
            f"SELECT x, {_expr} AS hit, hit.{_path} AS y FROM {T} ORDER BY x",
            [(x, _value(_depth, x), x) for x in (1, 2, 3)],
        ),
        (
            f"struct.dot{_depth}_where",
            f"SELECT x FROM (SELECT x, {_expr} AS hit FROM {T} WHERE hit.{_path} > 1) AS q "
            "ORDER BY x",
            [(2,), (3,)],
        ),
    ]


_D4 = "named_struct('a', named_struct('b', named_struct('c', named_struct('{k}', 7))))"

# Mixed-case and quoted field keys follow binder identifier normalization.
UNCHANGED += [
    (
        "case.real_unquoted",
        f"SELECT st.a.b.c.D AS v FROM (SELECT {_D4.format(k='d')} AS st) t",
        [(7,)],
    ),
    (
        "case.real_quoted",
        f'SELECT st.a.b.c."D" AS v FROM (SELECT {_D4.format(k="D")} AS st) t',
        [(7,)],
    ),
    (
        "case.real_path_beside_lateral_alias",
        f"SELECT 1 AS k, k + 1 AS z, st.a.b.c.D AS v FROM (SELECT {_D4.format(k='d')} AS st) t",
        [(1, 2, 7)],
    ),
    (
        "case.alias_quoted",
        f'SELECT {_D4.format(k="D")} AS hit, hit.a.b.c."D" AS x',
        [({"a": {"b": {"c": {"D": 7}}}}, 7)],
    ),
    (
        "case.alias_short_quoted",
        "SELECT named_struct('A', 7) AS hit, hit.\"A\" AS x",
        [({"A": 7}, 7)],
    ),
]

# (shape, sql, error substring) — positions unsupported by the convenience.
STILL_ERRORS = [
    ("aggregate_in_where", f"SELECT count(*) AS n FROM {T} WHERE n > 0", "Aggregate functions"),
    (
        "window_in_where",
        f"SELECT x, row_number() OVER (ORDER BY x) AS rn FROM {T} WHERE rn = 1",
        "WindowFunction",
    ),
    (
        "join_on.alias",
        f"SELECT a.x * 10 AS big FROM {V} AS a JOIN {V} AS b ON big = b.x * 10",
        "big",
    ),
    (
        "outer_alias_in_inner",
        f"SELECT x, x * 10 AS big FROM {T} WHERE x IN (SELECT 1 WHERE big > 5)",
        "big",
    ),
]

# (shape, sql, standard result) — real columns take precedence over colliding aliases.
FIXED = [
    ("collide.where", f"SELECT upper(s) AS s FROM {T} WHERE s = 'nope'", [("NOPE",)]),
    (
        "collide.sibling",
        f"SELECT x * 10 AS x, x + 1 AS y FROM {T} ORDER BY y",
        [(10, 2), (20, 3), (30, 4)],
    ),
]


# (shape, sql, standard result or None for an error) — field keys follow the same identifier
# normalization on columns, aliases, and expression results:
# `st.D` selects `d`; `st."D"` selects `D`.
CASE_FOLDED = [
    # Unquoted D folds to d, as on a real column.
    (
        "case.alias_unquoted_on_lower",
        f"SELECT {_D4.format(k='d')} AS hit, hit.a.b.c.D AS x",
        [({"a": {"b": {"c": {"d": 7}}}}, 7)],
    ),
    (
        "case.alias_short_unquoted_on_lower",
        "SELECT named_struct('a', 7) AS hit, hit.A AS x",
        [({"a": 7}, 7)],
    ),
    ("case.expr_dot_unquoted_on_lower", "SELECT (named_struct('a', 7)).A AS x", [(7,)]),
    # Unquoted D cannot select an uppercase key; quote it to preserve case.
    ("case.alias_unquoted_on_upper", f"SELECT {_D4.format(k='D')} AS hit, hit.a.b.c.D AS x", None),
    ("case.alias_short_unquoted_on_upper", "SELECT named_struct('A', 7) AS hit, hit.A AS x", None),
    ("case.expr_dot_unquoted_on_upper", "SELECT (named_struct('A', 7)).A AS x", None),
]


# Alias chains: an alias's expression sees preceding aliases; the binder resolves each in place.
CHAINS = [
    (
        "chain.multi_level",
        f"SELECT x, x + 1 AS a, a + 1 AS b, b + 1 AS c FROM {T} ORDER BY x",
        [(1, 2, 3, 4), (2, 3, 4, 5), (3, 4, 5, 6)],
    ),
    (
        "chain.in_where",
        f"SELECT x, x + 1 AS a, a * 10 AS b FROM {T} WHERE b > 25 ORDER BY x",
        [(2, 3, 30), (3, 4, 40)],
    ),
]


def _rows(sql: str) -> list[tuple]:
    with chowder.Engine(progress=False) as engine:
        return [tuple(row.values()) for row in engine.sql(sql).to_arrow_table().to_pylist()]


@pytest.mark.parametrize(("shape", "sql", "rows"), UNCHANGED, ids=[c[0] for c in UNCHANGED])
def test_alias_shape_answers_as_on_main(shape: str, sql: str, rows: list[tuple]) -> None:
    assert _rows(sql) == rows, shape


@pytest.mark.parametrize(("shape", "sql", "match"), STILL_ERRORS, ids=[c[0] for c in STILL_ERRORS])
def test_unsupported_alias_shape_is_still_an_error(shape: str, sql: str, match: str) -> None:
    with pytest.raises(Exception, match=match):
        _rows(sql)


@pytest.mark.parametrize(("shape", "sql", "rows"), FIXED, ids=[c[0] for c in FIXED])
def test_colliding_name_gets_the_standard_answer(shape: str, sql: str, rows: list[tuple]) -> None:
    assert _rows(sql) == rows, shape


def test_ungrouped_colliding_column_is_the_standard_error_not_the_alias() -> None:
    """Intentional fix: main silently read `x` as its alias (returned rows); DuckDB and stock
    DataFusion reject the query because the column `x` is not grouped."""
    with pytest.raises(Exception, match="GROUP BY"):
        _rows(f"SELECT x * 10 AS x, x + 1 AS y FROM {T} WHERE x > 1 GROUP BY x * 10")


@pytest.mark.parametrize(("shape", "sql", "rows"), CASE_FOLDED, ids=[c[0] for c in CASE_FOLDED])
def test_field_keys_fold_like_a_real_column(shape: str, sql: str, rows: list[tuple] | None) -> None:
    if rows is None:
        with pytest.raises(Exception, match="not found in struct"):
            _rows(sql)
    else:
        assert _rows(sql) == rows, shape


# A long real path inside a function call (in another scope, or beside the alias)
# must not stop an unrelated lateral alias from resolving.
DEEP = (
    "(SELECT named_struct('dn', named_struct('core', named_struct('inner', named_struct("
    "'w', 'Seven', 'deep', named_struct('v', 7)))))['dn'] AS dn, 'S' AS s)"
)


@pytest.mark.parametrize(
    "sql, rows",
    [
        (
            f"SELECT 1 AS k8, k8 AS z9 FROM (SELECT coalesce(1, x.dn.core.inner.deep.v) AS x4 "
            f"FROM {DEEP} AS x) AS d5",
            [(1, 1)],
        ),
        (
            f"SELECT (lower(t1.dn.core.INNER.W) || T1.S) AS x1, 1 AS k2, k2 AS z3 FROM {DEEP} t1",
            [("sevenS", 1, 1)],
        ),
    ],
)
def test_a_long_real_path_in_a_function_never_blocks_a_lateral_alias(
    sql: str, rows: list[tuple]
) -> None:
    assert _rows(sql) == rows


@pytest.mark.parametrize(("shape", "sql", "rows"), CHAINS, ids=[c[0] for c in CHAINS])
def test_alias_chains_resolve_like_duckdb(shape: str, sql: str, rows: list[tuple]) -> None:
    assert _rows(sql) == rows, shape
