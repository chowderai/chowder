"""The fuzzer's SQL is handled as a tree: the parser round-trips every generated query, and the
DuckDB rendering is produced from the AST and is valid DuckDB SQL (never spliced from strings)."""

from __future__ import annotations

import json
import random

import pytest

from tests.sql_fuzz.gen import Gen
from tests.sql_fuzz.parse import ParseError, parse
from tests.sql_fuzz.runner import REGRESSION_ASTS, REGRESSION_SHAPES
from tests.sql_fuzz.sqlast import render

duckdb = pytest.importorskip("duckdb")

N_SEEDS, PER_SEED = 60, 25  # 3,000 generated queries per bias


def _generated() -> list[object]:
    out = []
    for bias in (None, "nullability"):
        for seed in range(N_SEEDS):
            for j in range(PER_SEED):
                out.append(Gen(random.Random((seed << 20) | j), bias=bias).query())
    return out


GENERATED = _generated()


def _duckdb_parse_error(conn: object, sql: str) -> str | None:
    """DuckDB's parser verdict (no binding): None when ``sql`` parses."""
    result = json.loads(conn.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0])  # type: ignore[attr-defined]
    return result.get("error_message") if result.get("error") else None


def test_the_parser_round_trips_every_generated_query() -> None:
    for q in GENERATED:
        sql = q.sql()  # type: ignore[attr-defined]
        parsed = parse(sql)
        assert parsed.sql() == sql
        assert render(parsed, "duckdb") == render(q, "duckdb"), sql


def test_every_duckdb_rendering_parses_in_duckdb() -> None:
    conn = duckdb.connect()
    try:
        for q in GENERATED:
            duck = render(q, "duckdb")
            assert "named_struct" not in duck
            error = _duckdb_parse_error(conn, duck)
            assert error is None, (q.sql(), duck, error)  # type: ignore[attr-defined]
    finally:
        conn.close()


def test_every_regression_shape_parses_and_renders_for_duckdb() -> None:
    conn = duckdb.connect()
    try:
        for sql in REGRESSION_SHAPES:
            tree = REGRESSION_ASTS[sql]
            assert parse(tree.sql()).sql() == tree.sql()
            assert _duckdb_parse_error(conn, render(tree, "duckdb")) is None, sql
    finally:
        conn.close()


# named_struct is the one translated function: its arguments may be any expression.
NESTED_ARGUMENTS = [
    "[a, b][1]",
    "[[a], [b, 3]][2][1]",
    "MAP {'k': a, 'j': 2}['k']",
    "named_struct('inner', [a, b], 'm', MAP {'x': 1})",
    "[named_struct('v', a), named_struct('v', b)][1]['v']",
    "coalesce(a, (CASE WHEN (a > 0) THEN [a][1] ELSE b END))",
    "'a, b) c ( d'",
    "array_has([a, (a + 1)], b)",
]


@pytest.mark.parametrize("arg", NESTED_ARGUMENTS)
def test_named_struct_with_nested_arguments_renders_as_one_struct_pack(arg: str) -> None:
    sql = f"SELECT named_struct('value', {arg}, 'key, (x)', 1) AS s FROM t"
    duck = render(parse(sql), "duckdb")
    assert duck.count("struct_pack(") == 1 + arg.count("named_struct(")
    conn = duckdb.connect()
    try:
        assert _duckdb_parse_error(conn, duck) is None, duck
        conn.execute("CREATE TABLE t AS SELECT 1 AS a, 2 AS b")
        # Same value as the DataFusion spelling would produce: the struct's first field.
        conn.execute(duck).fetchall()
    finally:
        conn.close()


def test_the_reviewers_struct_pack_split_is_gone() -> None:
    # `named_struct('value', [a, b][1])` used to become `struct_pack("value" := [a)`.
    duck = render(parse("SELECT named_struct('value', [a, b][1]) AS x FROM t1"), "duckdb")
    assert duck == 'SELECT struct_pack("value" := [a, b][1]) AS x FROM t1'


@pytest.mark.parametrize(
    "sql",
    ["SELECT a FROM t1 WHERE a ILIKE 'x'", "SELECT a FROM t1 QUALIFY", "SELECT a FROM t1 ;"],
)
def test_text_outside_the_subset_is_a_parse_error(sql: str) -> None:
    with pytest.raises(ParseError):
        parse(sql)
