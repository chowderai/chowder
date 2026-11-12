"""A SELECT alias referenced in every expression position of its own SELECT's WHERE clause and
later SELECT items (vendor/datafusion-sql/PROVENANCE.txt: an alias is visible to expressions of its
own SELECT, at any nesting, and to no new query scope).

Each position's reference `{a}` must give exactly what stock DataFusion gives for the alias's
expression written in its place (the inlined rewrite, planned with the extensions switched off,
which is stock). New query scopes (subqueries) must not see the alias. With the switch off, the
alias form is stock's error. `vendor/datafusion-sql/PROVENANCE.txt` summarizes the downstream
patches; the cases below exercise each expression position.
"""

from __future__ import annotations

import chowder
import pytest

TABLE = "CREATE TABLE t AS SELECT * FROM (VALUES (1, 'abc'), (2, 'xyz'), (3, 'abc')) AS v(x, s)"
# The alias: an expression over a column, so a wrong binding cannot pass by accident.
ALIAS = "(t.x + 1)"

PLAN_ONLY = "-- plan only"

# (position, SELECT-item template or None, WHERE template or None[, query suffix or PLAN_ONLY]).
# `{a}` is the reference.
POSITIONS: list[tuple[str, ...] | tuple[str, str | None, str | None]] = [
    ("bare", "{a}", "{a} > 2"),
    ("binary_op", "{a} * 2 + 1", "{a} * 2 > 4"),
    ("unary_minus", "-{a}", "-{a} < -2"),
    ("nested_parens", "((({a})))", "((({a}))) = 3"),
    ("function_arg", "abs({a})", "abs({a}) = 3"),
    ("nested_function", "coalesce(abs({a}), 0)", "coalesce(abs({a}), 0) = 3"),
    ("variadic_function", "greatest({a}, 1, {a})", "greatest({a}, 1) = 3"),
    ("case_when", "CASE WHEN {a} > 2 THEN {a} ELSE 0 END", "CASE WHEN {a} > 2 THEN TRUE END"),
    ("case_operand", "CASE {a} WHEN 3 THEN 'y' ELSE 'n' END", "CASE {a} WHEN 3 THEN TRUE END"),
    ("cast", "CAST({a} AS VARCHAR)", "CAST({a} AS VARCHAR) = '3'"),
    ("try_cast", "TRY_CAST({a} AS VARCHAR)", "TRY_CAST({a} AS VARCHAR) = '3'"),
    ("double_colon_cast", "{a}::BIGINT", "{a}::BIGINT = 3"),
    ("in_list_value", "{a} IN (2, 3)", "{a} IN (2, 3)"),
    ("in_list_element", "3 IN ({a}, 99)", "3 IN ({a}, 99)"),
    ("between", "{a} BETWEEN 2 AND 3", "{a} BETWEEN 3 AND {a}"),
    ("is_null", "{a} IS NULL", "{a} IS NOT NULL"),
    ("is_distinct_from", "{a} IS DISTINCT FROM 3", "{a} IS NOT DISTINCT FROM 3"),
    ("like", "CAST({a} AS VARCHAR) LIKE '3%'", "CAST({a} AS VARCHAR) LIKE '3%'"),
    ("array_literal", "[{a}]", "array_has([{a}], 3)"),
    ("array_literal_two", "[{a}, {a} + 1]", "array_has([{a}, {a} + 1], 4)"),
    ("nested_array", "[[{a}], [{a} + 1]]", "array_has(flatten([[{a}], [1]]), 3)"),
    (
        "array_in_function_in_case",
        "CASE WHEN TRUE THEN array_length([{a}]) END",
        "CASE WHEN array_has([{a}], 3) THEN TRUE ELSE FALSE END",
    ),
    ("make_array", "make_array({a})", "array_has(make_array({a}), 3)"),
    ("subscript_base", "[{a}, 9][1]", "[{a}, 9][1] = 3"),
    ("subscript_index", "[10, 20, 30, 40][{a}]", "[10, 20, 30, 40][{a}] = 30"),
    ("struct_literal", "struct({a})", "struct({a}) IS NOT NULL AND {a} = 3"),
    ("named_struct", "named_struct('k', {a})", "named_struct('k', {a})['k'] = 3"),
    ("named_struct_field", "named_struct('k', {a})['k']", "named_struct('k', {a})['k'] = 3"),
    # DataFusion 54.1 cannot execute map() over column values (it panics, stock too): plan only.
    ("map_literal", "MAP {{'k': {a}}}", "MAP {{'k': {a}}}['k'] = 3", PLAN_ONLY),
    ("map_function", "map(['k'], [{a}])", "map(['k'], [{a}])['k'] = 3", PLAN_ONLY),
    (
        "substring_from_for",
        "substring(s FROM {a} - 1 FOR 1)",
        "substring(s FROM {a} - 1 FOR 1) = 'c'",
    ),
    (
        "position_in",
        "position(CAST({a} AS VARCHAR) IN 'x3')",
        "position(CAST({a} AS VARCHAR) IN 'x3') = 2",
    ),
    ("trim", "trim(CAST({a} AS VARCHAR))", "trim(CAST({a} AS VARCHAR)) = '3'"),
    (
        "overlay",
        "overlay(t.s placing 'Z' from {a} - 1 for 1)",
        "overlay(t.s placing 'Z' from {a} - 1 for 1) = 'abZ'",
    ),
    (
        "extract",
        "extract(day FROM make_date(2020, 1, {a}))",
        "extract(day FROM make_date(2020, 1, {a})) = 3",
    ),
    (
        "date_arith",
        "make_date(2020, 1, {a}) - make_date(2020, 1, 1)",
        "make_date(2020, 1, {a}) > make_date(2020, 1, 2)",
    ),
    ("unnest_arg", "unnest([{a}, {a} + 1])", None),
    ("unnest_make_array", "unnest(make_array({a}, {a} + 1))", None),
    ("aggregate_arg", "sum({a})", None, "GROUP BY t.x"),
    ("aggregate_filter", "count(*) FILTER (WHERE {a} > 2)", None, "GROUP BY t.x"),
    ("aggregate_order_by", "array_agg(t.s ORDER BY {a} DESC)", None, "GROUP BY t.x"),
    ("aggregate_distinct", "count(DISTINCT {a})", None, "GROUP BY t.x"),
    ("aggregate_array_arg", "array_agg([{a}])", None, "GROUP BY t.x"),
    (
        "within_group_order_by",
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY {a})",
        None,
        "GROUP BY t.x",
    ),
    ("window_arg", "sum({a}) OVER ()", None),
    ("window_partition_by", "count(*) OVER (PARTITION BY {a})", None),
    ("window_order_by", "row_number() OVER (ORDER BY {a} DESC, t.s)", None),
]

# New query scopes: the alias must NOT be visible (it resolves exactly as stock: error here).
SCOPES = [
    ("scalar_subquery", "(SELECT {a})", "(SELECT {a}) = 3"),
    ("exists_subquery", None, "EXISTS (SELECT 1 WHERE {a} = 3)"),
    ("in_subquery", None, "3 IN (SELECT {a})"),
]


def _sql(select: str | None, where: str | None, ref: str, suffix: str = "") -> str:
    if select is not None:
        return f"SELECT {ALIAS} AS a, {select.format(a=ref)} AS r FROM t {suffix}".strip()
    assert where is not None
    pred = where.format(a=ref)
    if suffix.startswith("WHERE "):
        pred = f"({pred}) AND {suffix.removeprefix('WHERE ')}"
    return f"SELECT {ALIAS} AS a FROM t WHERE {pred}"


CASES = [
    (
        f"{p[0]}-{clause}",
        template if clause == "select" else None,
        template if clause == "where" else None,
        p[3] if len(p) > 3 else "",
    )
    for p in POSITIONS
    for clause, template in (("select", p[1]), ("where", p[2]))
    if template is not None
]


@pytest.fixture(scope="module")
def engines():
    on, off = chowder.Engine(progress=False), chowder.Engine(progress=False)
    for engine in (on, off):
        engine.sql(TABLE).to_arrow_table()
    off.sql("SET chowder.sql.name_resolution_extensions = false").to_arrow_table()
    yield on, off
    on.close()
    off.close()


def _rows(engine: chowder.Engine, sql: str) -> list[dict[str, object]]:
    rows = engine.sql(sql).to_arrow_table().to_pylist()
    return sorted(rows, key=repr)


def _plan(engine: chowder.Engine, sql: str) -> str:
    rows = engine.sql(f"EXPLAIN VERBOSE {sql}").to_arrow_table().to_pylist()
    return next(r["plan"] for r in rows if r["plan_type"] == "initial_logical_plan")


@pytest.mark.parametrize(("case", "select", "where", "suffix"), CASES, ids=[c[0] for c in CASES])
def test_an_alias_resolves_in_every_expression_position(
    case: str, select: str | None, where: str | None, suffix: str, engines
) -> None:
    on, off = engines
    plan_only = suffix == PLAN_ONLY
    suffix = "" if plan_only else suffix
    alias_form, inlined = _sql(select, where, "a", suffix), _sql(select, where, ALIAS, suffix)
    # The plan is the alias's expression written in place, exactly as stock plans the rewrite.
    assert _plan(on, alias_form) == _plan(off, inlined), case
    if not plan_only:
        expected = _rows(off, inlined)  # the inlined rewrite, on stock
        assert expected, case  # every position selects at least one row
        assert _rows(on, alias_form) == expected, case
    with pytest.raises(chowder.SQLError):  # the alias form is a Chowder extension
        off.sql(alias_form).to_arrow_table()


SCOPE_CASES = [
    (
        f"{pos}-{clause}",
        template if clause == "select" else None,
        template if clause == "where" else None,
    )
    for pos, select, where in SCOPES
    for clause, template in (("select", select), ("where", where))
    if template is not None
]


@pytest.mark.parametrize(("case", "select", "where"), SCOPE_CASES, ids=[c[0] for c in SCOPE_CASES])
def test_a_new_query_scope_never_sees_the_alias(
    case: str, select: str | None, where: str | None, engines
) -> None:
    on, off = engines
    sql = _sql(select, where, "a")
    with pytest.raises(chowder.SQLError) as on_error:
        on.sql(sql).to_arrow_table()
    with pytest.raises(chowder.SQLError) as off_error:
        off.sql(sql).to_arrow_table()
    assert str(on_error.value) == str(off_error.value), case


CORRELATED = (
    "SELECT 1 AS one FROM t AS t1 WHERE EXISTS "
    "(SELECT 1 FROM t AS t2 WHERE array_has({array}, t2.x))"
)


def test_an_array_literal_carries_only_the_alias_frame_not_the_enclosing_scope(engines) -> None:
    """Stock DataFusion 54.1 plans array-literal elements in a fresh context, which also loses
    the enclosing query's columns (an upstream issue). Chowder carries only its alias frame
    there: a correlated reference inside `[...]` keeps stock's error, switch on or off, while
    `make_array(...)` (planned in the full context) and an alias inside `[...]` resolve."""
    on, off = engines
    correlated = CORRELATED.format(array="[t1.x]")
    with pytest.raises(chowder.SQLError) as on_error:
        on.sql(correlated).to_arrow_table()
    with pytest.raises(chowder.SQLError) as off_error:
        off.sql(correlated).to_arrow_table()
    assert str(on_error.value) == str(off_error.value)
    function_form = CORRELATED.format(array="make_array(t1.x)")
    assert _rows(on, function_form) == _rows(off, function_form) != []
    alias_form = "SELECT t.x + 1 AS a FROM t WHERE array_has([a], 3)"
    assert _rows(on, alias_form) == _rows(off, alias_form.replace("[a]", f"[{ALIAS}]")) != []
