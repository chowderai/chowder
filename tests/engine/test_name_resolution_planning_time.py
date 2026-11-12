"""Planning-time gate for Chowder's name-resolution extensions.

Resolving SELECT aliases must cost about what planning the same query with each alias expression
written in place costs on stock DataFusion (the extensions switched off): within a small constant
factor, and linear in the query's size. Each shape is planned (EXPLAIN: binder + optimizer, no
execution) at a deterministic size N and 2N; timings are the best of a few runs.

Alias chains materialize every earlier alias in every later one, so their output (and stock's
planning of the inlined query) grows quadratically with the chain; they are compared against stock
only, not for linear scaling. DataFusion's optimizer is itself steeply superlinear on chains (about
24 s for a 200-deep chain, stock), so this end-to-end gate uses 50; the binder-only gate
`vendor/datafusion-sql/tests/cases/chowder_planning_time.rs` covers 200 and 400.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import chowder
import pytest

RUNS = 3
FACTOR = 3.0  # Chowder (aliases) vs stock (inlined), at every size
SLACK_S = 0.010  # a few ms, so tiny plans don't fail on scheduling noise
# Time at 2N vs N, for shapes whose plan grows linearly: at most 2.5x, or 1.25x stock's own
# ratio where DataFusion itself scales worse (its optimizer is superlinear on wide projections).
SCALING = 2.5
SCALING_VS_STOCK = 1.25


@pytest.fixture(scope="module")
def engines():
    on, off = chowder.Engine(progress=False), chowder.Engine(progress=False)
    for engine in (on, off):
        engine.sql("CREATE TABLE t AS SELECT 1 AS x, 2 AS y").to_arrow_table()
    off.sql("SET chowder.sql.name_resolution_extensions = false").to_arrow_table()
    yield on, off
    on.close()
    off.close()


def _plan_seconds(engine: chowder.Engine, sql: str) -> float:
    best = float("inf")
    for _ in range(RUNS):
        started = time.perf_counter()
        engine.sql(f"EXPLAIN {sql}").to_arrow_table()
        best = min(best, time.perf_counter() - started)
    return best


# Each shape: n -> (query using aliases, the same query with every alias written in place).
def _array_no_reference(n: int) -> tuple[str, str]:
    q = f"SELECT [{', '.join(str(i) for i in range(n))}] AS a FROM t"
    return q, q


def _array_of_references(n: int) -> tuple[str, str]:
    return (
        f"SELECT t.x + 1 AS v, [{', '.join(['v'] * n)}] AS a FROM t",
        f"SELECT t.x + 1 AS v, [{', '.join(['(t.x + 1)'] * n)}] AS a FROM t",
    )


def _wide_select(n: int) -> tuple[str, str]:
    items = ["t.x AS a0"] + [f"a0 + {i} AS a{i}" for i in range(1, n)]
    inlined = ["t.x AS a0"] + [f"(t.x) + {i} AS a{i}" for i in range(1, n)]
    where = " + ".join(f"a{i}" for i in range(0, n, 10))
    where_inlined = " + ".join("(t.x)" if i == 0 else f"((t.x) + {i})" for i in range(0, n, 10))
    return (
        f"SELECT {', '.join(items)} FROM t WHERE {where} > 0",
        f"SELECT {', '.join(inlined)} FROM t WHERE {where_inlined} > 0",
    )


def _nested_arrays(n: int) -> tuple[str, str]:
    rows = n // 100
    ref = "[" + ", ".join("[" + ", ".join(["v"] * 100) + "]" for _ in range(rows)) + "]"
    inlined = ref.replace("v", "(t.x + 1)")
    return f"SELECT t.x + 1 AS v, {ref} AS a FROM t", f"SELECT t.x + 1 AS v, {inlined} AS a FROM t"


def _wide_struct(n: int) -> tuple[str, str]:
    fields = ", ".join(f"'f{i}', v" for i in range(n))
    return (
        f"SELECT t.x + 1 AS v, named_struct({fields}) AS a FROM t",
        f"SELECT t.x + 1 AS v, named_struct({fields.replace(', v', ', (t.x + 1)')}) AS a FROM t",
    )


def _chain(n: int) -> tuple[str, str]:
    items = ["t.x AS a0"] + [f"a{i - 1} + 1 AS a{i}" for i in range(1, n)]
    inlined = ["t.x AS a0"]
    expr = "t.x"
    for i in range(1, n):
        expr = f"{expr} + 1"  # left-associative: the same tree as the alias chain, no parens
        inlined.append(f"{expr} AS a{i}")
    return (
        f"SELECT {', '.join(items)} FROM t WHERE a{n - 1} > 0",
        f"SELECT {', '.join(inlined)} FROM t WHERE {expr} > 0",
    )


Shape = Callable[[int], tuple[str, str]]
LINEAR: list[tuple[str, Shape, int]] = [
    ("array_10k_no_reference", _array_no_reference, 10_000),
    ("array_10k_references", _array_of_references, 10_000),
    ("select_1k_items_where_references", _wide_select, 1_000),
    ("nested_arrays_10k_references", _nested_arrays, 10_000),
    ("struct_1k_fields_references", _wide_struct, 1_000),
]
QUADRATIC_OUTPUT: list[tuple[str, Shape, int]] = [
    ("alias_chain_50", _chain, 50),
]


@pytest.mark.parametrize(("name", "shape", "n"), LINEAR, ids=[s[0] for s in LINEAR])
def test_planning_is_linear_and_close_to_stock(name: str, shape: Shape, n: int, engines) -> None:
    on, off = engines
    times, stock = {}, {}
    for size in (n, 2 * n):
        aliased, inlined = shape(size)
        times[size] = _plan_seconds(on, aliased)
        stock[size] = _plan_seconds(off, inlined)
        assert times[size] <= FACTOR * stock[size] + SLACK_S, (name, size, times, stock)
    allowed = max(SCALING, SCALING_VS_STOCK * stock[2 * n] / stock[n])
    assert times[2 * n] <= allowed * times[n] + SLACK_S, (name, times, stock)


@pytest.mark.parametrize(
    ("name", "shape", "n"), QUADRATIC_OUTPUT, ids=[s[0] for s in QUADRATIC_OUTPUT]
)
def test_alias_chains_plan_close_to_stock(name: str, shape: Shape, n: int, engines) -> None:
    on, off = engines
    for size in (n, 2 * n):
        aliased, inlined = shape(size)
        mine, stock = _plan_seconds(on, aliased), _plan_seconds(off, inlined)
        assert mine <= FACTOR * stock + SLACK_S, (name, size, mine, stock)
