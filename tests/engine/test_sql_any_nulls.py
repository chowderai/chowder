"""Strict ANY/SOME array comparisons preserve SQL three-valued logic."""

from __future__ import annotations

import operator
from decimal import Decimal

import chowder
import pyarrow as pa
import pytest

_OPS = {
    "=": operator.eq,
    "<>": operator.ne,
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
}


def _expected(needle, values, op, *, every=False):
    if values is None:
        return None
    comparisons = [
        None if needle is None or value is None else op(needle, value) for value in values
    ]
    decisive = not every
    if any(value is decisive for value in comparisons):
        return decisive
    if any(value is None for value in comparisons):
        return None
    return every


@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize("quantifier", ["ANY", "SOME"])
@pytest.mark.parametrize("extensions", [True, False])
@pytest.mark.parametrize("text", [False, True], ids=["integers", "strings"])
def test_strict_any_null_matrix(op, quantifier, extensions, text):
    convert = str if text else int
    a, b, c = [convert(value) for value in (0, 1, 2)]
    arrays = [
        None,
        [],
        [None],
        [None, None],
        [a],
        [b],
        [c],
        [a, None],
        [b, None],
        [c, None],
        [a, c],
        [a, c, None],
        [None, a, b, c],
    ]
    rows = [(needle, values) for needle in [None, b] for values in arrays]
    dtype = pa.string() if text else pa.int64()
    inputs = pa.table(  # noqa: F841 — SQL autocapture
        {
            "id": range(len(rows)),
            "needle": pa.array([row[0] for row in rows], type=dtype),
            "haystack": pa.array([row[1] for row in rows], type=pa.list_(dtype)),
        }
    )
    expected = [_expected(needle, values, _OPS[op]) for needle, values in rows]
    all_expected = [_expected(needle, values, _OPS[op], every=True) for needle, values in rows]
    expression = f"needle {op} {quantifier}(haystack)"
    with chowder.Engine(progress=False) as engine:
        engine.sql(f"SET chowder.sql.name_resolution_extensions = {str(extensions).lower()}")
        out = engine.sql(
            f"SELECT id, {expression} AS result, NOT ({expression}) AS negated, "
            f"({expression}) IS NULL AS unknown, needle {op} ALL(haystack) AS all_result "
            "FROM inputs ORDER BY id"
        ).to_arrow_table()
        assert out["result"].to_pylist() == expected
        assert out["negated"].to_pylist() == [None if v is None else not v for v in expected]
        assert out["unknown"].to_pylist() == [v is None for v in expected]
        assert out["all_result"].to_pylist() == all_expected
        rejected = engine.sql(
            f"SELECT id FROM inputs WHERE NOT ({expression}) ORDER BY id"
        ).to_arrow_table()
        assert rejected["id"].to_pylist() == [i for i, v in enumerate(expected) if v is False]


@pytest.mark.parametrize("extensions", [True, False])
@pytest.mark.parametrize("quantifier", ["ANY", "SOME"])
@pytest.mark.parametrize(
    "needle,haystack,expected",
    [
        ("NULL", "NULL", None),
        ("1", "NULL", None),
        ("NULL", "ARRAY[]", False),
        ("NULL", "ARRAY[NULL]", None),
        ("struct(1)", "ARRAY[struct(2)]", False),
        ("struct(1)", "ARRAY[struct(1), NULL]", True),
        ("struct(1)", "ARRAY[struct(2), NULL]", None),
        ("struct(NULL::BIGINT)", "ARRAY[struct(NULL::BIGINT)]", True),
        ("ARRAY[]::BIGINT[]", "ARRAY[ARRAY[]::BIGINT[]]", True),
        ("ARRAY[]::BIGINT[]", "ARRAY[NULL::BIGINT[]]", None),
        ("ARRAY[]::BIGINT[]", "ARRAY[]::BIGINT[][]", False),
        ("ARRAY[NULL]::BIGINT[]", "ARRAY[ARRAY[NULL]::BIGINT[]]", True),
    ],
)
def test_any_nested_elements(extensions, quantifier, needle, haystack, expected):
    with chowder.Engine(progress=False) as engine:
        engine.sql(f"SET chowder.sql.name_resolution_extensions = {str(extensions).lower()}")
        out = engine.sql(f"SELECT {needle} = {quantifier}({haystack}) AS result").to_arrow_table()
        assert out["result"].to_pylist() == [expected]


@pytest.mark.parametrize("extensions", [True, False])
@pytest.mark.parametrize("quantifier", ["ANY", "SOME"])
@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize("volatile_operand", ["needle", "haystack"])
def test_any_volatile_operand_is_not_re_evaluated(extensions, quantifier, op, volatile_operand):
    # Every non-null draw is a match. Re-evaluating either operand in separate
    # CASE branches can combine a non-null draw with a null draw and yield FALSE.
    candidates = {"=": 1, "<>": 2, "<": 2, ">": 0, "<=": 1, ">=": 1}
    value = candidates[op]
    needle = "1"
    haystack = f"ARRAY[{value}]"
    if volatile_operand == "needle":
        needle = "CASE WHEN random() < 0.5 THEN 1 ELSE NULL::BIGINT END"
    else:
        haystack = f"CASE WHEN random() < 0.5 THEN ARRAY[{value}] ELSE NULL::BIGINT[] END"
    with chowder.Engine(progress=False) as engine:
        engine.sql(f"SET chowder.sql.name_resolution_extensions = {str(extensions).lower()}")
        out = engine.sql(
            f"SELECT ({needle}) {op} {quantifier}({haystack}) AS result "
            "FROM generate_series(1, 10000)"
        ).to_arrow_table()
        values = out["result"].to_pylist()
        assert len(values) == 10000
        assert all(value is True or value is None for value in values)
        assert True in values and None in values


_COERCION_PAIRS = [
    ("1.1::DECIMAL(10,1)", "1.20::DECIMAL(10,2)"),
    ("1.234::DECIMAL(10,3)", "1.23::DECIMAL(10,2)"),
    ("1::BIGINT", "1.20::DECIMAL(10,2)"),
    ("-1::BIGINT", "arrow_cast(1, 'UInt64')"),
    ("9223372036854775807::BIGINT", "arrow_cast('18446744073709551615', 'UInt64')"),
    ("arrow_cast(-1, 'Int8')", "arrow_cast(255, 'UInt8')"),
    ("arrow_cast(1, 'UInt32')", "1.20::DECIMAL(10,2)"),
    ("1.1::DECIMAL(38,1)", "1.20::DECIMAL(38,2)"),
    ("1::BIGINT", "1.20::DOUBLE"),
    ("'2026-01-01'::DATE", "'2026-01-02 00:00:00'::TIMESTAMP"),
    ("ARRAY[1.1::DECIMAL(10,1)]", "ARRAY[1.20::DECIMAL(10,2)]"),
    ("struct(1.1::DECIMAL(10,1))", "struct(1.20::DECIMAL(10,2))"),
]


@pytest.mark.parametrize("extensions", [True, False])
@pytest.mark.parametrize("quantifier", ["ANY", "SOME"])
@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("left,right", _COERCION_PAIRS)
def test_any_coercion_matches_scalar_comparison(extensions, quantifier, op, reverse, left, right):
    if reverse:
        left, right = right, left
    comparison = f"({left}) {op} ({right})"
    with chowder.Engine(progress=False) as engine:
        engine.sql(f"SET chowder.sql.name_resolution_extensions = {str(extensions).lower()}")
        out = engine.sql(
            f"SELECT ({left}) {op} {quantifier}(ARRAY[{right}]) AS actual, "
            f"{comparison} AS expected, "
            f"({left}) {op} {quantifier}(ARRAY[{right}, NULL]) AS mixed, "
            f"CASE WHEN {comparison} THEN true ELSE NULL::BOOLEAN END AS mixed_expected"
        ).to_arrow_table()
        assert out["actual"].to_pylist() == out["expected"].to_pylist()
        assert out["mixed"].to_pylist() == out["mixed_expected"].to_pylist()


@pytest.mark.parametrize("quantifier", ["ANY", "SOME"])
@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize(
    "layout", ["list", "large_list", "fixed_list", "list_view", "large_list_view"]
)
@pytest.mark.parametrize(
    "left_type,right_type,left_values,right_values",
    [
        (
            pa.decimal128(10, 1),
            pa.decimal128(10, 2),
            [Decimal("1.1"), Decimal("-1.1"), None, Decimal("1.1")],
            [Decimal("1.20"), Decimal("-1.20"), Decimal("1.20"), None],
        ),
        (
            pa.int64(),
            pa.decimal128(10, 2),
            [1, -1, None, 1],
            [Decimal("1.20"), Decimal("-1.20"), Decimal("1.20"), None],
        ),
        (
            pa.int64(),
            pa.uint64(),
            [-1, 9223372036854775807, None, 1],
            [1, 18446744073709551615, 1, None],
        ),
    ],
)
def test_any_coercion_of_arrow_columns(
    quantifier, op, layout, left_type, right_type, left_values, right_values
):
    list_type = {
        "list": lambda: pa.list_(right_type),
        "large_list": lambda: pa.large_list(right_type),
        "fixed_list": lambda: pa.list_(right_type, 2),
        "list_view": lambda: pa.list_view(right_type),
        "large_list_view": lambda: pa.large_list_view(right_type),
    }[layout]()
    inputs = pa.table(  # noqa: F841 — SQL autocapture
        {
            "id": range(len(left_values)),
            "needle": pa.array(left_values, type=left_type),
            "candidate": pa.array(right_values, type=right_type),
            "haystack": pa.array([[v, v] for v in right_values], type=list_type),
            "mixed": pa.array([[v, None] for v in right_values], type=list_type),
        }
    )
    with chowder.Engine(progress=False) as engine:
        out = engine.sql(
            f"SELECT needle {op} {quantifier}(haystack) AS actual, "
            f"needle {op} candidate AS expected, "
            f"needle {op} {quantifier}(mixed) AS mixed_actual, "
            f"CASE WHEN needle {op} candidate THEN true ELSE NULL::BOOLEAN END AS mixed_expected "
            "FROM inputs ORDER BY id"
        ).to_arrow_table()
        assert out["actual"].to_pylist() == out["expected"].to_pylist()
        assert out["mixed_actual"].to_pylist() == out["mixed_expected"].to_pylist()


@pytest.mark.parametrize("extensions", [True, False])
@pytest.mark.parametrize("quantifier", ["ANY", "SOME"])
@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize("layout", ["ListView", "LargeListView"])
@pytest.mark.parametrize("values", ["ARRAY[1,2]", "ARRAY[2,NULL]", "ARRAY[]", "NULL"])
def test_any_view_sql_casts(extensions, quantifier, op, layout, values):
    with chowder.Engine(progress=False) as engine:
        engine.sql(f"SET chowder.sql.name_resolution_extensions = {str(extensions).lower()}")
        out = engine.sql(
            f"SELECT 1 {op} {quantifier}(arrow_cast({values}, '{layout}(Int64)')) AS actual, "
            f"1 {op} {quantifier}(CAST({values} AS BIGINT[])) AS expected"
        ).to_arrow_table()
        assert out["actual"].to_pylist() == out["expected"].to_pylist()


@pytest.mark.parametrize("quantifier", ["ANY", "SOME"])
@pytest.mark.parametrize("op", _OPS)
def test_any_scalar_operands_with_columns(op, quantifier):
    needles = [1, 2, None, 3]
    haystacks = [None, [], [1], [2, None]]
    inputs = pa.table(  # noqa: F841 — SQL autocapture
        {
            "id": range(4),
            "needle": pa.array(needles, type=pa.int64()),
            "haystack": pa.array(haystacks, type=pa.list_(pa.int64())),
        }
    )
    with chowder.Engine(progress=False) as engine:
        out = engine.sql(
            f"SELECT 1 {op} {quantifier}(haystack) AS scalar_needle, "
            f"needle {op} {quantifier}(ARRAY[1,NULL]) AS scalar_haystack "
            "FROM inputs ORDER BY id"
        ).to_arrow_table()
        assert out["scalar_needle"].to_pylist() == [
            _expected(1, values, _OPS[op]) for values in haystacks
        ]
        assert out["scalar_haystack"].to_pylist() == [
            _expected(needle, [1, None], _OPS[op]) for needle in needles
        ]


def test_any_constant_haystack_batch_result():
    with chowder.Engine(progress=False) as engine:
        out = engine.sql(
            "SELECT count(*) AS matches FROM generate_series(10000,18191) "
            "WHERE value = ANY(range(1,2049))"
        ).to_arrow_table()
        assert out["matches"].to_pylist() == [0]


@pytest.mark.parametrize("quantifier", ["ANY", "SOME"])
def test_constant_any_membership_keeps_native_set_plan(quantifier):
    with chowder.Engine(progress=False) as engine:
        relation = engine.sql(
            "SELECT count(*) FROM generate_series(10000,18191) "
            f"WHERE value = {quantifier}(range(1,2049))"
        )
        plan = relation.explain()
        assert " IN (" in plan
        assert "__chowder_any_eq" not in plan
        assert relation.to_arrow_table().column(0).to_pylist() == [0]


@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize("quantifier", ["ANY", "SOME"])
def test_prepared_constant_candidates_keep_three_valued_results(op, quantifier):
    needles = [None, -1, 1, 2, 2048, 2049]
    inputs = pa.table(  # noqa: F841 — SQL autocapture
        {"id": range(len(needles)), "needle": pa.array(needles, type=pa.int64())}
    )
    with chowder.Engine(progress=False) as engine:
        out = engine.sql(
            f"SELECT needle {op} {quantifier}(array_append(range(1,2049), NULL)) AS result "
            "FROM inputs ORDER BY id"
        ).to_arrow_table()
        assert out["result"].to_pylist() == [
            _expected(needle, [*range(1, 2049), None], _OPS[op]) for needle in needles
        ]
