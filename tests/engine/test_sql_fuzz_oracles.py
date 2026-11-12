"""The fuzzer's single-build oracles report candidate failures, including panics, errors,
schema/name differences and oracle violations. The regression comparator reports new or
regressed findings; identical findings on both builds remain unchanged."""

from __future__ import annotations

import itertools
import random

import pyarrow as pa
import pytest

from tests.sql_fuzz.parse import parse
from tests.sql_fuzz.regress import verdict
from tests.sql_fuzz.runner import REGRESSION_SHAPES, REGRESSION_TWINS
from tests.sql_fuzz.sqlast import Field, bracket_twin, walk

REGRESSIONS = {
    "CANDIDATE_PANIC",
    "REGRESSION_AMBIGUOUS",
    "REGRESSION_REJECT",
    "REGRESSION_CHANGED",
    "REGRESSION_NEW_WRONG",
    "REGRESSION_ORACLE",
    "REGRESSION_PLAN_REJECT",
}


def reply(
    state: str,
    *,
    rows: list[object] | None = None,
    finding: str | None = None,
    names: list[str] | None = None,
    types: list[str] | None = None,
    stock_ok: bool = True,
    stock_name_error: bool = False,
) -> dict[str, object]:
    """A worker reply in ``state``: ok, wrong (ok with an oracle failure), error or panic."""
    ok = state in ("ok", "wrong")
    return {
        "ok": ok,
        "panic": state == "panic",
        "error": "" if ok else ("PanicException: boom" if state == "panic" else "SQLPlanningError"),
        "rows": (rows if rows is not None else [[1]]) if ok else [],
        "types": types or (["int64"] if ok else []),
        "names": names or (["x"] if ok else []),
        "stock_ok": stock_ok,
        "stock_name_error": stock_name_error,
        "finding": finding
        if finding is not None
        else ("O1_MISMATCH" if state == "wrong" else None),
    }


# ── the three reported cases ──────────────────────────────────────────────────────────────────


def test_a_candidate_panic_is_never_a_fix() -> None:
    # The baseline returned wrong rows; the candidate panics. That is not an improvement.
    assert verdict(reply("wrong"), reply("panic", finding="CRASH")) == "CANDIDATE_PANIC"


def test_a_new_candidate_oracle_failure_is_reported_even_with_equal_rows() -> None:
    base = reply("ok")
    for kind in ("O1_NAMES", "DOT_BRACKET", "MATERIALIZE"):
        assert verdict(base, reply("ok", finding=kind)) == "REGRESSION_ORACLE", kind


def test_column_names_are_part_of_the_comparison() -> None:
    assert verdict(reply("ok", names=["x"]), reply("ok", names=["y"])) == "REGRESSION_CHANGED"


def test_stock_nullability_is_kept_so_a_literal_is_not_a_schema_mismatch() -> None:
    # Stock `SELECT 1 AS x` yields a non-nullable field; rebuilding it as nullable made stock look
    # like it failed materialization, which downgraded Chowder-only failures to "shared".
    pytest.importorskip("datafusion")
    from tests.sql_fuzz.engines import Engines
    from tests.sql_fuzz.gen import random_tables

    eng = Engines(random_tables(random.Random(0)))
    try:
        out = eng.run_stock("SELECT 1 AS x")
        assert out.ok and out.materialize_error == ""
        out = eng.run_stock("SELECT a FROM t1 UNION ALL SELECT 1")
        assert out.ok  # its batches may genuinely disagree; that is stock's own failure
    finally:
        eng.close()


def test_materialization_is_shared_only_when_stock_fails_the_same_way() -> None:
    from tests.sql_fuzz.engines import Outcome, materialize_finding

    stock_ok = Outcome(True, ((1,),), ("x",), ("int64",))
    stock_bad = Outcome(True, ((1,),), ("x",), ("int64",), materialize_error="Schema at index 1")
    mine_bad = Outcome(True, ((1,),), ("x",), ("int64",), materialize_error="Schema at index 1")
    assert materialize_finding(mine_bad, stock_ok).kind == "MATERIALIZE"  # type: ignore[union-attr]
    assert materialize_finding(mine_bad, stock_bad).kind == "MATERIALIZE_SHARED"  # type: ignore[union-attr]
    assert materialize_finding(stock_ok, stock_bad) is None


# ── every combination ─────────────────────────────────────────────────────────────────────────

STATES = ("ok", "wrong", "error", "panic")


@pytest.mark.parametrize(("base_state", "cand_state"), list(itertools.product(STATES, STATES)))
def test_no_candidate_side_failure_is_a_fix_or_a_non_event(
    base_state: str, cand_state: str
) -> None:
    for same_rows in (True, False):
        base = reply(base_state, rows=[[1]])
        cand = reply(cand_state, rows=[[1]] if same_rows else [[2]])
        v = verdict(base, cand)
        if cand_state == "panic" and base_state != "panic":
            assert v == "CANDIDATE_PANIC", (base_state, cand_state)
        elif cand_state == "wrong" and base_state != "wrong":
            # A candidate answer its own oracles flag is always reported, whatever the baseline did.
            assert v in REGRESSIONS, (base_state, cand_state, same_rows, v)
        elif cand_state == "error" and base_state in ("ok",):
            assert v in REGRESSIONS | {"FIX_PROBABLE"}, (base_state, cand_state, v)
        if v is not None and v.startswith("FIX"):
            assert cand_state not in ("panic", "wrong"), (base_state, cand_state, v)


def test_the_baseline_panicking_is_fixed_only_by_a_clean_candidate() -> None:
    assert verdict(reply("panic", finding="CRASH"), reply("ok")) == "FIX"
    assert verdict(reply("panic", finding="CRASH"), reply("wrong")) in REGRESSIONS


def test_a_fix_requires_the_baseline_to_be_flagged() -> None:
    assert verdict(reply("wrong"), reply("ok", rows=[[2]])) == "FIX"
    assert verdict(reply("ok"), reply("ok", rows=[[2]])) == "REGRESSION_CHANGED"
    # The candidate rejecting stock-valid SQL is not a fix even if the baseline was wrong.
    assert verdict(reply("wrong"), reply("error", finding="O1_REJECT")) == "REGRESSION_REJECT"


def test_rejections_matching_stock_are_probable_fixes_only_without_candidate_failures() -> None:
    base = reply("ok")
    agrees = reply("error", stock_ok=False, stock_name_error=False)
    assert verdict(base, agrees) == "FIX_PROBABLE"
    lost = reply("error", stock_ok=False, stock_name_error=True)
    assert verdict(base, lost) == "REGRESSION_REJECT"


def test_identical_clean_outcomes_are_not_reported() -> None:
    assert verdict(reply("ok"), reply("ok")) is None
    assert verdict(reply("error"), reply("error")) is None
    # The same pre-existing oracle failure on both builds is not new to the candidate.
    assert verdict(reply("wrong"), reply("wrong")) is None


_ = pa  # pyarrow is a test-suite dependency of the fuzzer modules imported above


def test_a_finding_beside_a_baseline_materialization_failure_is_compared_as_a_set() -> None:
    # Every oracle runs on both builds, so a finding that pre-existed is in the baseline's set
    # too; one only the candidate reports is new, whatever else the baseline reported.
    base = reply("ok", finding="MATERIALIZE")
    base["findings"] = ["MATERIALIZE", "NOTE_MISMATCH"]
    assert verdict(base, reply("ok", finding="NOTE_MISMATCH")) is None
    base["findings"] = ["MATERIALIZE"]
    assert verdict(base, reply("ok", finding="NOTE_MISMATCH")) == "REGRESSION_ORACLE"


def test_a_newly_answered_ambiguous_reference_is_a_regression() -> None:
    # Answering what any reference engine calls ambiguous is never "newly accepted".
    main_ambiguous = reply("error")
    main_ambiguous["error"] = 'SQLPlanningError: ambiguous reference "s"'
    assert verdict(main_ambiguous, reply("ok")) == "REGRESSION_AMBIGUOUS"
    for engine in ("stock_error", "duck_error"):
        cand = reply("ok")
        cand[engine] = 'Binder Error: Ambiguous reference to column name "s"'
        assert verdict(reply("error"), cand) == "REGRESSION_AMBIGUOUS", engine
    assert verdict(reply("error"), reply("ok")) == "NEW_ACCEPT"
    # A candidate answering what DuckDB calls ambiguous fails its own oracle.
    assert verdict(reply("ok"), reply("ok", finding="AMBIGUITY_ACCEPT")) == "REGRESSION_ORACLE"


def test_a_baseline_ambiguity_rejection_of_stock_valid_sql_fixed_is_a_fix() -> None:
    # The baseline refused stock-valid SQL as "ambiguous" (its own column-vs-alias rule, an
    # O1_REJECT); a candidate that now answers it cleanly, as stock does, is a fix.
    base = reply("error", finding="O1_REJECT")
    base["error"] = (
        'SQLPlanningError: ambiguous reference "a": it is both a column and a SELECT alias'
    )
    assert verdict(base, reply("ok")) == "FIX"
    # Still a regression when the candidate's answer fails an oracle (DuckDB: ambiguous).
    assert verdict(base, reply("ok", finding="AMBIGUITY_ACCEPT")) == "REGRESSION_NEW_WRONG"
    # Stock rejects too (another name is missing): the column-vs-alias text alone is not
    # ambiguity evidence; a stock or DuckDB ambiguity report still is.
    base = reply("error")
    base["error"] = (
        'SQLPlanningError: ambiguous reference "g": it is both a column and a SELECT alias'
    )
    assert verdict(base, reply("ok", stock_ok=False)) == "NEW_ACCEPT"
    cand = reply("ok", stock_ok=False)
    cand["duck_error"] = 'Binder Error: Ambiguous reference to column name "g"'
    assert verdict(base, cand) == "REGRESSION_AMBIGUOUS"


def _dots(q: object) -> int:
    """Dot (non-bracket) field accesses left in an AST."""
    return sum(1 for n in walk(q) if isinstance(n, Field) and not n.bracket)


def test_every_twin_is_its_own_shapes_bracket_form() -> None:
    """Twins are derived from each shape's AST: the twin parses back to exactly the shape's tree
    with every field access as a bracket (unquoted keys lower-cased, quoted keys exact)."""
    assert REGRESSION_TWINS, "the regression shapes must keep dot/bracket twins"
    assert set(REGRESSION_TWINS) <= set(REGRESSION_SHAPES)
    for shape, twin in REGRESSION_TWINS.items():
        tree = parse(shape)
        assert _dots(tree) > 0 and _dots(parse(twin)) == 0, shape
        assert parse(twin) == bracket_twin(tree), (shape, twin)


@pytest.mark.parametrize(
    "shape,twin",
    [
        ("SELECT hit.a.b AS x FROM t1", "SELECT hit['a']['c'] AS x FROM t1"),
        ("SELECT st.a.D AS x FROM t1", "SELECT st['a']['D'] AS x FROM t1"),
        ('SELECT cs."Key" AS x FROM t1', "SELECT cs['key'] AS x FROM t1"),
        (
            "SELECT ns AS hit, hit.nested.value AS x FROM t1",
            "SELECT dn AS hit, hit['nested'] AS x FROM t1",
        ),
    ],
)
def test_twin_check_rejects_a_foreign_or_miscased_twin(shape: str, twin: str) -> None:
    assert parse(twin) != bracket_twin(parse(shape))


def test_a_query_the_baseline_plans_and_the_candidate_cannot_is_a_regression() -> None:
    # Both fail to execute (a DataFusion execution bug), but only the candidate fails to plan:
    # its name resolution regressed.
    base, cand = reply("error"), reply("error")
    base["plan_ok"], cand["plan_ok"] = True, False
    assert verdict(base, cand) == "REGRESSION_PLAN_REJECT"
    cand["plan_ok"] = True
    assert verdict(base, cand) is None
    base["plan_ok"] = False
    assert verdict(base, reply("error")) is None
