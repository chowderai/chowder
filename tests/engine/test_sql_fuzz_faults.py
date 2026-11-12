"""Fault injection: every oracle, verdict and gate must report a defect injected into Chowder.

Each test wraps one engine set so that Chowder's answer to chosen queries is corrupted — wrong
rows, wrong names, wrong types on an empty result, a rejection, a panic (on the dot form or only
on its bracket twin), a failure to plan, a changed logical plan — and asserts the fuzzer reports
it: the single-build oracles (``classify_all``), the regression verdict between a clean baseline
and the faulty candidate (real worker replies), the name-resolution gates, and the CI signature
list (``known.py``), which must not excuse it.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pyarrow as pa
import pytest

pytest.importorskip("datafusion")
pytest.importorskip("duckdb")

import chowder

from tests.sql_fuzz import gates
from tests.sql_fuzz.engines import Engines, Outcome, classify_all
from tests.sql_fuzz.gen import random_tables
from tests.sql_fuzz.known import match, signatures
from tests.sql_fuzz.parse import parse
from tests.sql_fuzz.regress import verdict
from tests.sql_fuzz.worker import run_reply

Fault = Callable[[str, Outcome], Outcome]
REGRESSIONS = {
    "CANDIDATE_PANIC",
    "REGRESSION_ORACLE",
    "REGRESSION_REJECT",
    "REGRESSION_CHANGED",
    "REGRESSION_NEW_WRONG",
    "REGRESSION_AMBIGUOUS",
    "REGRESSION_PLAN_REJECT",
}

# Stock-valid; and a Chowder-only alias path with its bracket twin.
VALID = "SELECT a, s FROM t1"
EMPTY = "SELECT a AS x FROM t1 WHERE FALSE"
ALIAS_PATH = "SELECT named_struct('nested', named_struct('value', 7)) AS hit, hit.nested.value AS x"
ALIAS_TWIN = (
    "SELECT named_struct('nested', named_struct('value', 7)) AS hit, hit['nested']['value'] AS x"
)
LATERAL = "SELECT a AS x, x + 1 AS y FROM t1"


# ── faults ──────────────────────────────────────────────────────────────────────────────────


def wrong_rows(out: Outcome) -> Outcome:
    if not out.ok:
        return out
    rows = tuple((*r[:-1], "INJECTED") for r in out.rows) or (("INJECTED",) * len(out.names),)
    return replace(out, rows=rows)


def wrong_arithmetic(out: Outcome) -> Outcome:
    """The reviewer's injection: ``x + 1`` computed as ``x + 2``."""
    if not out.ok:
        return out
    rows = tuple((r[0], None if r[1] is None else r[1] + 1) for r in out.rows)
    return replace(out, rows=rows)


def renamed(out: Outcome) -> Outcome:
    return replace(out, names=("renamed", *out.names[1:])) if out.ok else out


def retyped(out: Outcome) -> Outcome:
    return replace(out, types=("decimal128(38, 9)", *out.types[1:])) if out.ok else out


def rejected(_: Outcome) -> Outcome:
    return Outcome(False, error="SQLPlanningError: injected rejection")


def panicked(_: Outcome) -> Outcome:
    return Outcome(False, error="PanicException: injected panic", panic=True)


def task_panicked(_: Outcome) -> Outcome:
    return Outcome(
        False,
        error='SQLExecutionError: blocking execution poll failed: task 7 panicked with message "x"',
        panic=True,
    )


def unmaterializable(out: Outcome) -> Outcome:
    return replace(out, materialize_error="injected: batch does not fit the plan schema")


def on(target: str, change: Callable[[Outcome], Outcome]) -> Fault:
    """Apply ``change`` to Chowder's answer to exactly ``target``."""
    return lambda sql, out: change(out) if sql == target else out


class FaultyEngines(Engines):
    """The three engines, with Chowder's answers (and optionally its plans) corrupted."""

    def __init__(
        self,
        tables: dict[str, pa.Table],
        fault: Fault | None = None,
        plan_fault: Callable[[str], str | None] | None = None,
    ) -> None:
        super().__init__(tables)
        self.fault = fault
        if plan_fault is not None:
            self.chowder = _ChowderPlans(self.chowder, plan_fault)

    def run_chowder(self, sql: str, loose: bool = False) -> Outcome:
        out = super().run_chowder(sql, loose)
        return self.fault(sql, out) if self.fault is not None else out


class PanicException(BaseException):
    """Stands in for pyo3's PanicException: a BaseException, not an Exception, matched by name."""


class _PanickingRelation:
    """A planned relation whose execution panics."""

    def __init__(self, inner: Any) -> None:
        self.schema = inner.schema

    def __iter__(self) -> Any:
        raise PanicException("injected execution panic")


class _ChowderPlans:
    """A ``chowder.Engine`` whose planning is corrupted: ``plan_fault(sql)`` returns ``"reject"``
    to fail planning, ``"panic"`` to panic while planning, ``"panic_execute"`` to panic while
    executing, ``"change"`` to alter the initial logical plan EXPLAIN reports, or None."""

    def __init__(self, inner: Any, plan_fault: Callable[[str], str | None]) -> None:
        self._inner, self._plan_fault = inner, plan_fault

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def sql(self, query: str) -> Any:
        # The proxy sees whole statements; EXPLAIN/SET prefixes tell statement kinds apart (the
        # query text itself is never edited).
        explained = query.removeprefix("EXPLAIN VERBOSE ")
        action = self._plan_fault(explained)
        if action == "reject":
            raise chowder.SQLError("injected planning failure")
        if action == "panic":
            raise PanicException("injected planning panic")
        result = self._inner.sql(query)
        if action == "panic_execute" and not query.startswith(("EXPLAIN", "SET")):
            return _PanickingRelation(result)
        if action == "change" and query.startswith("EXPLAIN VERBOSE "):
            return _Changed(result)
        return result


class _Changed:
    def __init__(self, result: Any) -> None:
        self._result = result

    def to_arrow_table(self) -> pa.Table:
        rows = self._result.to_arrow_table().to_pylist()
        for r in rows:
            if r["plan_type"] == "initial_logical_plan":
                r["plan"] += "\n  Filter: injected"
        return pa.Table.from_pylist(rows)


TABLES = random_tables(random.Random(0))


@pytest.fixture()
def clean() -> Any:
    eng = Engines(TABLES)
    yield eng
    eng.close()


def faulty(
    fault: Fault | None = None, plan_fault: Callable[[str], str | None] | None = None
) -> Any:
    return FaultyEngines(TABLES, fault, plan_fault)


def kinds(eng: Engines, sql: str, twin: str | None = None) -> set[str]:
    return {f.kind for f in classify_all(eng, sql, False, twin)}


# ── single-build oracles ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "sql,change,expected",
    [
        (VALID, wrong_rows, "O1_MISMATCH"),
        (VALID, renamed, "O1_NAMES"),
        (VALID, retyped, "O1_NAMES"),
        # Compare column names and types even for empty results.
        (EMPTY, renamed, "O1_NAMES"),
        (EMPTY, retyped, "O1_NAMES"),
        (VALID, rejected, "O1_REJECT"),
        (VALID, panicked, "CRASH"),
        (VALID, task_panicked, "CRASH"),
        (VALID, unmaterializable, "MATERIALIZE"),
        (LATERAL, wrong_arithmetic, "O2_MISMATCH"),
    ],
)
def test_single_build_oracles_report_each_fault(
    clean: Engines, sql: str, change: Callable[[Outcome], Outcome], expected: str
) -> None:
    assert expected not in kinds(clean, sql)
    eng = faulty(on(sql, change))
    try:
        assert expected in kinds(eng, sql)
    finally:
        eng.close()


@pytest.mark.parametrize("change,expected", [(rejected, "DOT_BRACKET"), (panicked, "CRASH")])
def test_a_twin_only_fault_beside_an_informational_finding_is_reported(
    clean: Engines, change: Callable[[Outcome], Outcome], expected: str
) -> None:
    # The alias path is Chowder-only (O2_ACCEPT_ONLY_CHOWDER, informational),
    # but the twin check must still run.
    assert "O2_ACCEPT_ONLY_CHOWDER" in kinds(clean, ALIAS_PATH, ALIAS_TWIN)
    eng = faulty(on(ALIAS_TWIN, change))
    try:
        found = kinds(eng, ALIAS_PATH, ALIAS_TWIN)
        assert expected in found and "O2_ACCEPT_ONLY_CHOWDER" in found
    finally:
        eng.close()


def test_no_finding_hides_another(clean: Engines) -> None:
    # A materialization failure and wrong rows on the same query: both reported.
    eng = faulty(on(VALID, lambda out: unmaterializable(wrong_rows(out))))
    try:
        assert {"MATERIALIZE", "O1_MISMATCH"} <= kinds(eng, VALID)
    finally:
        eng.close()


# ── CI signatures (known.py) ────────────────────────────────────────────────────────────────


def test_no_signature_excuses_an_injected_wrong_answer() -> None:
    # Wrong arithmetic without an alias collision must not be accepted as a known defect.
    eng = faulty(on(LATERAL, wrong_arithmetic))
    try:
        sigs = signatures(40)
        for f in classify_all(eng, LATERAL, False):
            finding = {"kind": f.kind, "detail": f.detail, "sql": LATERAL, "seed": 0}
            finding["query_index"] = 10_000  # a hand-written query: no generated AST
            if f.kind in ("O2_MISMATCH", "O1_MISMATCH", "NOTE_MISMATCH"):
                assert match(finding, sigs, eng) is None, f
    finally:
        eng.close()


# ── regression verdict (worker replies) ─────────────────────────────────────────────────────


def reply(eng: Engines, sql: str, twin: str | None = None) -> dict[str, object]:
    return run_reply(eng, sql, False, twin)


@pytest.mark.parametrize(
    "sql,twin,fault",
    [
        (VALID, None, on(VALID, wrong_rows)),
        (VALID, None, on(VALID, renamed)),
        (EMPTY, None, on(EMPTY, renamed)),
        (EMPTY, None, on(EMPTY, retyped)),
        (VALID, None, on(VALID, rejected)),
        (VALID, None, on(VALID, panicked)),
        (VALID, None, on(VALID, task_panicked)),
        (LATERAL, None, on(LATERAL, wrong_arithmetic)),
        (ALIAS_PATH, ALIAS_TWIN, on(ALIAS_TWIN, rejected)),
        (ALIAS_PATH, ALIAS_TWIN, on(ALIAS_TWIN, panicked)),
        (ALIAS_PATH, ALIAS_TWIN, on(ALIAS_TWIN, wrong_rows)),
    ],
)
def test_the_regression_oracle_reports_each_candidate_fault(
    clean: Engines, sql: str, twin: str | None, fault: Fault
) -> None:
    base = reply(clean, sql, twin)
    assert verdict(base, reply(clean, sql, twin)) is None
    eng = faulty(fault)
    try:
        assert verdict(base, reply(eng, sql, twin)) in REGRESSIONS
    finally:
        eng.close()


def test_a_twin_regression_beside_a_baseline_materialization_failure_is_a_regression() -> None:
    # Identical answers with a baseline dot-form failure and a newly failing candidate
    # twin indicate a regression, not a resolved defect (UNMASKED).
    base_eng = faulty(on(ALIAS_PATH, unmaterializable))
    cand_eng = faulty(
        lambda sql, out: (
            unmaterializable(out)
            if sql == ALIAS_PATH
            else rejected(out)
            if sql == ALIAS_TWIN
            else out
        )
    )
    try:
        base, cand = (
            reply(base_eng, ALIAS_PATH, ALIAS_TWIN),
            reply(cand_eng, ALIAS_PATH, ALIAS_TWIN),
        )
        assert base["rows"] == cand["rows"]
        assert verdict(base, cand) in REGRESSIONS
    finally:
        base_eng.close()
        cand_eng.close()


def test_a_query_only_the_baseline_plans_is_a_plan_regression(clean: Engines) -> None:
    # Fails to execute on both builds (DataFusion 54's map literal), plans only on the baseline.
    sql = "SELECT MAP {'k': a}['k'] AS m FROM t1"
    base = reply(clean, sql)
    assert not base["ok"] and base["plan_ok"]
    eng = faulty(plan_fault=lambda q: "reject" if q == sql else None)
    try:
        assert verdict(base, reply(eng, sql)) == "REGRESSION_PLAN_REJECT"
    finally:
        eng.close()


# ── name-resolution gates ───────────────────────────────────────────────────────────────────


def test_the_plan_gates_report_a_changed_plan() -> None:
    def factory(tables: dict[str, pa.Table]) -> Engines:
        return FaultyEngines(tables, plan_fault=lambda q: "change")

    report = gates.stock_identity(range(0, 1), 5, engines=factory)
    assert report.counts["PLAN_DIFFERS"] > 0
    report = gates.switch_off_identity(range(0, 1), 5, engines=factory)
    assert report.counts["PLAN_DIFFERS"] > 0


def test_the_plan_gates_report_a_planning_failure() -> None:
    def factory(tables: dict[str, pa.Table]) -> Engines:
        return FaultyEngines(tables, plan_fault=lambda q: "reject")

    report = gates.stock_identity(range(0, 1), 5, engines=factory)
    assert report.counts["CHOWDER_ONLY_ERROR"] > 0


def test_the_equivalence_gate_reports_a_wrong_chowder_only_answer() -> None:
    def factory(tables: dict[str, pa.Table]) -> Engines:
        return FaultyEngines(tables, fault=lambda sql, out: wrong_rows(out))

    report = gates.equivalence(range(0, 6), 25, engines=factory)
    assert report.counts["EQUIV_DIFF"] > 0
    assert report.counts["equiv_match"] == 0


def test_a_panic_inside_an_execution_task_is_a_panic_not_a_rejection() -> None:
    # Chowder reports a panic in an execution task as an ordinary SQLExecutionError.
    from tests.sql_fuzz.engines import _outcome

    def run() -> Any:
        raise chowder.SQLError(
            'blocking execution poll failed: task 34356 panicked with message "list array"'
        )

    assert _outcome(run, False).panic
    assert not _outcome(
        lambda: (_ for _ in ()).throw(chowder.SQLError("No field named k")), False
    ).panic


def test_a_changed_twin_answer_is_compared_across_builds() -> None:
    # Both builds already disagree between the dot form and its twin (the same DOT_BRACKET), so
    # the dot form's findings are identical; only the twin's own answer changed in the candidate.
    def twin_rows(tag: str) -> Fault:
        def change(out: Outcome) -> Outcome:
            return replace(out, rows=tuple((*r[:-1], tag) for r in out.rows))

        return on(ALIAS_TWIN, change)

    base_eng, cand_eng = faulty(twin_rows("BASE")), faulty(twin_rows("CANDIDATE"))
    try:
        base, cand = (
            reply(base_eng, ALIAS_PATH, ALIAS_TWIN),
            reply(cand_eng, ALIAS_PATH, ALIAS_TWIN),
        )
        assert base["findings"] == cand["findings"] and "DOT_BRACKET" in base["findings"]
        assert verdict(base, cand) == "REGRESSION_CHANGED"
    finally:
        base_eng.close()
        cand_eng.close()


# ── native panics: every phase, every side; the worker and the gates survive ────────────────


def panics(target: str, phase: str) -> Callable[[str], str | None]:
    return lambda q: phase if q == target else None


@pytest.mark.parametrize(
    "phase,label", [("panic", "plan panic"), ("panic_execute", "execute panic")]
)
def test_a_candidate_panic_in_any_phase_is_a_crash(clean: Engines, phase: str, label: str) -> None:
    base = reply(clean, VALID)
    eng = faulty(plan_fault=panics(VALID, phase))
    try:
        found = classify_all(eng, VALID, False)
        assert found[0].kind == "CRASH" and found[0].detail.startswith(label), found
        cand = reply(eng, VALID)
        assert cand["panic"] and "CRASH" in cand["findings"]  # type: ignore[operator]
        assert verdict(base, cand) == "CANDIDATE_PANIC"
    finally:
        eng.close()


@pytest.mark.parametrize("phase", ["panic", "panic_execute"])
def test_a_baseline_panic_in_any_phase_is_reported(clean: Engines, phase: str) -> None:
    eng = faulty(plan_fault=panics(VALID, phase))
    try:
        base = reply(eng, VALID)
        assert base["panic"] and "CRASH" in base["findings"]  # type: ignore[operator]
        assert verdict(base, reply(clean, VALID)) == "FIX"
    finally:
        eng.close()


@pytest.mark.parametrize("phase,label", [("panic", "(plan)"), ("panic_execute", "(execute)")])
def test_a_twin_panic_in_any_phase_is_a_crash(clean: Engines, phase: str, label: str) -> None:
    base = reply(clean, ALIAS_PATH, ALIAS_TWIN)
    eng = faulty(plan_fault=panics(ALIAS_TWIN, phase))
    try:
        found = classify_all(eng, ALIAS_PATH, False, ALIAS_TWIN)
        assert any(f.kind == "CRASH" and label in f.detail for f in found), found
        assert verdict(base, reply(eng, ALIAS_PATH, ALIAS_TWIN)) == "CANDIDATE_PANIC"
    finally:
        eng.close()


def test_the_planning_probe_reports_a_panic_instead_of_killing_the_worker() -> None:
    # The reviewed bug: Engine.sql panicking inside the worker's planning probe escaped
    # run_reply(). The query fails to execute without touching Chowder's planner (so the probe
    # runs), and only the probe's direct call into the planner panics.
    sql = "SELECT a FROM t1 WHERE a > 100"

    class ExecutionFails(FaultyEngines):
        def run_chowder(self, q: str, loose: bool = False) -> Outcome:
            if q == sql:
                return Outcome(False, error="SQLExecutionError: injected", phase="execute")
            return super().run_chowder(q, loose)

    eng = ExecutionFails(TABLES, plan_fault=panics(sql, "panic"))
    try:
        r = run_reply(eng, sql, False, None)
        assert r["panic"] and r["plan_ok"] is False, r
        assert r["findings"][0] == "CRASH" and "plan panic" in str(r["detail"]), r  # type: ignore[index]
    finally:
        eng.close()


def test_run_reply_turns_a_harness_failure_into_a_reply() -> None:
    class Broken(FaultyEngines):
        def run_duck(self, sql: str, query: Any = None) -> Outcome:
            raise PanicException("a panic outside the guarded engine calls")

    eng = Broken(TABLES)
    try:
        r = run_reply(eng, VALID, False, None)
        assert r["findings"] == ["CRASH"] and r["panic"]
    finally:
        eng.close()


def test_the_worker_survives_panics_and_harness_errors_and_answers_the_next_query() -> None:
    import io
    import json

    from tests.sql_fuzz.worker import serve

    class Broken(FaultyEngines):
        def run_duck(self, sql: str, query: Any = None) -> Outcome:
            if "bug" in sql:
                raise ValueError("a harness bug outside the guarded engine calls")
            if "raw_panic" in sql:
                raise PanicException("a panic outside the guarded engine calls")
            return super().run_duck(sql, query)

    def make(tables: dict[str, pa.Table]) -> Engines:
        return Broken(tables, plan_fault=panics(VALID, "panic"))

    requests = [
        {"op": "dataset", "seed": 0},
        {"op": "run", "sql": VALID, "ordered": False, "twin": None},
        {"op": "run", "sql": "SELECT 1 AS bug", "ordered": False, "twin": None},
        {"op": "run", "sql": "SELECT 1 AS raw_panic", "ordered": False, "twin": None},
        {"op": "run", "sql": "SELECT a FROM t1", "ordered": False, "twin": None},
    ]
    out = io.StringIO()
    serve([json.dumps(r) for r in requests], out, make)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert len(replies) == len(requests)
    assert "CRASH" in replies[1]["findings"]
    assert replies[2]["findings"] == ["HARNESS_ERROR"]
    assert replies[3]["findings"] == ["CRASH"]
    assert replies[4]["ok"] and replies[4]["findings"] == []


def test_the_worker_survives_a_dataset_that_cannot_be_built() -> None:
    import io
    import json

    from tests.sql_fuzz.worker import serve

    def make(tables: dict[str, pa.Table]) -> Engines:
        raise PanicException("injected panic building the engines")

    requests = [
        {"op": "dataset", "seed": 0},
        {"op": "run", "sql": VALID, "ordered": False, "twin": None},
    ]
    out = io.StringIO()
    serve([json.dumps(r) for r in requests], out, make)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert replies[0]["findings"] == ["CRASH"] and replies[1]["findings"] == ["HARNESS_ERROR"]


def test_the_plan_gates_report_a_planning_panic_and_continue() -> None:
    def factory(tables: dict[str, pa.Table]) -> Engines:
        return FaultyEngines(tables, plan_fault=lambda q: "panic")

    report = gates.stock_identity(range(0, 2), 3, engines=factory)
    assert report.counts["CRASH"] > 0 and sum(report.counts.values()) == 2 * (
        3 + len(gates.REGRESSION_SHAPES)
    )


def test_the_equivalence_gate_reports_rewrite_and_execution_panics_and_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"n": 0}
    real = gates.Rewriter.query

    def crash_once(self: Any, *args: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise gates.RewriteCrash("injected panic planning a derived table")
        return real(self, *args)

    monkeypatch.setattr(gates.Rewriter, "query", crash_once)
    report = gates.equivalence(range(0, 6), 25)
    assert report.counts["CRASH"] == 1 and report.counts["equiv_match"] > 0

    def factory(tables: dict[str, pa.Table]) -> Engines:
        return FaultyEngines(tables, plan_fault=lambda q: "panic_execute")

    report = gates.equivalence(range(0, 2), 10, engines=factory)
    assert report.counts["CRASH"] > 0


def test_the_rewriter_turns_a_planning_panic_into_a_rewrite_crash() -> None:
    eng = faulty(plan_fault=lambda q: "panic" if "LIMIT 0" in q else None)
    try:
        with pytest.raises(gates.RewriteCrash):
            gates.Rewriter(eng, eng.tables).output_names(parse("SELECT a FROM t1"))
    finally:
        eng.close()


def test_interrupts_still_propagate() -> None:
    from tests.sql_fuzz.engines import attempt

    for stop in (KeyboardInterrupt, SystemExit):

        def raise_it(stop: type[BaseException] = stop) -> None:
            raise stop()

        with pytest.raises(stop):
            attempt(raise_it)


def test_the_regression_tool_restarts_a_worker_that_dies(tmp_path: Any) -> None:
    import importlib.util
    import sys
    from pathlib import Path

    tool = Path(__file__).resolve().parents[2] / "tools" / "sql_fuzz_regress.py"
    spec = importlib.util.spec_from_file_location("sql_fuzz_regress", tool)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    fake = tmp_path / "worker.py"
    fake.write_text(
        "import json, os, sys\n"
        "for line in sys.stdin:\n"
        "    r = json.loads(line)\n"
        "    if r.get('sql') == 'die':\n"
        "        os._exit(134)\n"
        "    print(json.dumps({'ok': True, 'op': r['op']}), flush=True)\n"
    )

    class FakeWorker(module.Worker):  # type: ignore[name-defined,misc]
        def _start(self) -> None:
            import subprocess

            self.proc = subprocess.Popen(
                [sys.executable, str(fake)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )

    w = FakeWorker(sys.executable)
    try:
        assert w.call({"op": "dataset", "seed": 3})["ok"]
        died = w.call({"op": "run", "sql": "die", "ordered": False, "twin": None})
        assert died["findings"] == ["CRASH"] and "134" in died["error"]
        assert w.call({"op": "run", "sql": "SELECT 1", "ordered": False, "twin": None})["ok"]
        assert w.restarts == 1
    finally:
        w.close()


def test_a_panic_in_the_stock_type_probe_leaves_the_types_unverified() -> None:
    class StockProbePanics(FaultyEngines):
        def __init__(self, tables: dict[str, pa.Table]) -> None:
            super().__init__(tables)
            real = self.stock

            class Stock:
                def __getattr__(self, name: str) -> Any:
                    return getattr(real, name)

                def sql(self, query: str) -> Any:
                    if query.startswith("SELECT __q.*"):
                        raise PanicException("injected panic in the stock type probe")
                    return real.sql(query)

            self.stock = Stock()  # type: ignore[assignment]

    eng = StockProbePanics(TABLES)
    try:
        out = eng.run_stock(EMPTY)
        assert out.ok and not out.types_verified
        # Chowder's answer still compared on names; unverifiable types are reported, not hidden.
        assert "O1_NAMES" not in kinds(eng, EMPTY)
    finally:
        eng.close()


# ── structure, not strings (DuckDB rendering, alias scopes) ─────────────────────────────────

# Chowder-only (stock can't see the lateral alias `k`), with an array subscript inside
# named_struct: DuckDB must answer it, so Oracle 2 compares rows instead of noting it.
STRUCT_ARRAY = "SELECT 1 AS k, named_struct('value', [k, a][1]) AS x FROM t1"


def test_a_nested_named_struct_argument_still_gets_a_duckdb_comparison(clean: Engines) -> None:
    # Preserve `[a, b][1]` inside named_struct during translation; a broken rewrite
    # can turn an answer mismatch into O2_ACCEPT_ONLY_CHOWDER.
    assert clean.run_duck(STRUCT_ARRAY).ok
    assert kinds(clean, STRUCT_ARRAY) == set()
    eng = faulty(on(STRUCT_ARRAY, wrong_rows))
    try:
        assert "O2_MISMATCH" in kinds(eng, STRUCT_ARRAY)
    finally:
        eng.close()


def test_sql_outside_the_parsable_subset_is_a_harness_error_not_a_duckdb_rejection(
    clean: Engines,
) -> None:
    out = clean.run_duck("SELECT a FROM t1 WHERE a ILIKE 'x'")
    assert not out.ok and out.harness


RELATION_ALIASES = [
    # `s` is a relation alias, not a SELECT alias.
    "SELECT a AS x, x + 1 AS y FROM t1 AS s",
    # A relation alias, a CTE name and a derived-table alias equal to SELECT aliases.
    "SELECT a AS x, x + 1 AS y FROM t1 AS x",
    "WITH y AS (SELECT 1 AS k) SELECT a AS x, x + 1 AS y FROM t1, y",
    "SELECT d.a AS x, x + 1 AS d FROM (SELECT a FROM t1) AS d",
]


@pytest.mark.parametrize("sql", RELATION_ALIASES)
def test_relation_aliases_and_cte_names_never_excuse_a_wrong_answer(
    sql: str,
) -> None:
    from tests.sql_fuzz.parse import parse
    from tests.sql_fuzz.scopes import colliding_aliases

    assert colliding_aliases(parse(sql)) == []
    eng = faulty(on(sql, wrong_arithmetic))
    try:
        sigs = signatures(40)
        for f in classify_all(eng, sql, False):
            finding = {"kind": f.kind, "detail": f.detail, "sql": sql, "seed": 0}
            finding["query_index"] = 10_000  # hand-written: no generated AST to regenerate
            if f.kind in ("O2_MISMATCH", "O1_MISMATCH", "NOTE_MISMATCH"):
                assert match(finding, sigs, eng) is None, f
    finally:
        eng.close()


def test_an_unreferenced_collision_never_excuses_a_changed_answer() -> None:
    # `f` collides with a column but is never referenced, so the alias defect does
    # not apply and must not excuse the injected `y = x + 2` error.
    sql = "SELECT a AS x, x + 1 AS y, 0 AS f FROM t1"
    eng = faulty(on(sql, wrong_arithmetic))
    try:
        sigs = signatures(40)
        for f in classify_all(eng, sql, False):
            finding = {"kind": f.kind, "detail": f.detail, "sql": sql, "seed": 0}
            if f.kind in ("O2_MISMATCH", "O1_MISMATCH", "NOTE_MISMATCH"):
                assert match(finding | {"query_index": 10_000}, sigs, eng) is None, f
    finally:
        eng.close()


# The spec (#378, 1a48ff54): `expr.field` behaves like `expr['field']`, including stock's binding of
# an ambiguous root to the outer column (upstream #379). Stock rejects only the mixed spelling.
EXPR_FIELD_ON_AMBIGUOUS_ROOT = (
    "SELECT 1 FROM (SELECT named_struct('outer', named_struct('core', 3), 'q', 1) AS s FROM t1)"
    " AS o WHERE (EXISTS (SELECT 1 FROM t1, (SELECT 'outer' AS s FROM t1) AS b"
    " WHERE (S['outer'].core > 2)))"
)


def _ambiguity_findings(eng: Engines) -> list[dict[str, object]]:
    return [
        {"kind": f.kind, "detail": f.detail, "sql": EXPR_FIELD_ON_AMBIGUOUS_ROOT, "seed": 0}
        | {"query_index": 10_000}
        for f in classify_all(eng, EXPR_FIELD_ON_AMBIGUOUS_ROOT, False)
        if f.kind == "AMBIGUITY_ACCEPT"
    ]


def test_expr_field_on_an_ambiguous_root_is_spec_backed_only_with_stocks_rows() -> None:
    eng = faulty()
    try:
        found = _ambiguity_findings(eng)
        assert found, "the repro should be an AMBIGUITY_ACCEPT on this build"
        sigs = signatures(40)
        assert {match(f, sigs, eng).name for f in found} == {  # type: ignore[union-attr]
            "expr-field-as-bracket-on-ambiguous-root"
        }
    finally:
        eng.close()
    # The same query with a wrong answer: stock's all-bracket rows no longer match, so nothing
    # excuses it.
    eng = faulty(on(EXPR_FIELD_ON_AMBIGUOUS_ROOT, wrong_rows))
    try:
        sigs = signatures(40)
        assert all(match(f, sigs, eng) is None for f in _ambiguity_findings(eng))
    finally:
        eng.close()


# ── shared upstream panics in the equivalence gate ──────────────────────────────────────────

ONE_ROW = {
    "t1": pa.table({"id": [1, 2, 3], "a": [1, 2, 3]}),
    "t2": pa.table({"id": [1], "a": [1]}),
}
# Chowder-only (the alias `k`); its spec rewrite `MAP {'k': (a + 1)}['k'] ... WHERE (a = 1)` makes
# stock DataFusion panic deterministically ("list array" on a one-row batch, upstream 07).
MAP_ONE_ROW = "SELECT 1 AS k, MAP {'k': (a + k)}['k'] AS m FROM t1 WHERE (a = 1)"
LIST_ARRAY_PANIC = Outcome(
    False,
    error=(
        "SQLExecutionError: blocking execution poll failed: "
        'task 9 panicked with message "list array"'
    ),
    panic=True,
    phase="execute",
)


def test_a_panic_stock_shares_on_the_spec_rewrite_is_upstream() -> None:
    from tests.sql_fuzz.parse import parse

    eng = Engines(ONE_ROW)
    try:
        assert (
            gates._shared_panic(eng, parse(MAP_ONE_ROW), LIST_ARRAY_PANIC)
            == (gates.UPSTREAM_PANICS["list array"])
        )
    finally:
        eng.close()


def test_a_chowder_only_panic_fails_the_equivalence_gate_even_with_a_known_message() -> None:
    from tests.sql_fuzz.parse import parse

    eng = Engines(ONE_ROW)
    try:
        # Same message, but stock answers the rewrite: not shared, so not upstream.
        assert (
            gates._shared_panic(eng, parse("SELECT 1 AS k, (a + k) AS m FROM t1"), LIST_ARRAY_PANIC)
            is None
        )
    finally:
        eng.close()

    def factory(tables: dict[str, pa.Table]) -> Engines:
        return FaultyEngines(tables, fault=lambda sql, out: LIST_ARRAY_PANIC if out.ok else out)

    report = gates.equivalence(range(0, 6), 25, engines=factory)
    assert report.counts["CRASH"] > 0
    assert report.failures >= report.counts["CRASH"]


# ── one resolver: twins resolve qualifiers per scope ────────────────────────────────────────

ALIAS_HIT = "SELECT named_struct('v', a) AS hit, hit.v AS x FROM t1 WHERE {where}"
SCOPED = [
    # `hit` is a relation only inside the EXISTS.
    (ALIAS_HIT.format(where="EXISTS (SELECT 1 FROM t2 AS hit)"), "hit['v'] AS x"),
    (ALIAS_HIT.format(where="1 IN (SELECT 1 FROM t2 AS hit)"), "hit['v'] AS x"),
    (ALIAS_HIT.format(where="(SELECT count(*) FROM t2 AS hit) > 0"), "hit['v'] AS x"),
    (
        "SELECT named_struct('v', a) AS hit, hit.v AS x FROM t1, LATERAL (SELECT 1 AS k FROM t2 AS "
        "hit) AS l",
        "hit['v'] AS x",
    ),
    (
        "WITH hit AS (SELECT 1 AS v) SELECT named_struct('v', a) AS hit, hit.v AS x FROM t1",
        "hit['v']",
    ),
    (
        "SELECT named_struct('v', a) AS hit, hit.v AS x FROM t1 WHERE hit.v > 0 AND EXISTS "
        "(SELECT 1 FROM t2 AS hit WHERE hit.a = 1)",
        "WHERE ((hit['v'] > 0)",
    ),
    (
        "SELECT x FROM (SELECT named_struct('v', a) AS hit, hit.v AS x FROM t1) AS d, t2 AS hit",
        "hit['v'] AS x",
    ),
]


@pytest.mark.parametrize("sql,expected", SCOPED)
def test_twins_resolve_qualifiers_in_their_own_scope(sql: str, expected: str) -> None:
    from tests.sql_fuzz.parse import parse
    from tests.sql_fuzz.scopes import bracket_twin

    assert expected in bracket_twin(parse(sql)).sql()


def test_a_relation_visible_in_the_same_scope_keeps_its_qualified_dot() -> None:
    from tests.sql_fuzz.parse import parse
    from tests.sql_fuzz.scopes import bracket_twin

    sql = (
        "SELECT hit.a, hit.st.x FROM t1 AS hit WHERE EXISTS (SELECT 1 FROM t2 WHERE hit.st.y = '')"
    )
    twin = bracket_twin(parse(sql)).sql()
    assert "SELECT hit.a, hit.st['x']" in twin and "(hit.st['y'] = '')" in twin


def test_a_fault_in_the_twin_of_a_nested_scope_alias_is_reported(clean: Engines) -> None:
    from tests.sql_fuzz.parse import parse
    from tests.sql_fuzz.scopes import bracket_twin

    sql = SCOPED[0][0]
    twin = bracket_twin(parse(sql)).sql()
    assert twin != sql
    eng = faulty(on(twin, wrong_rows))
    try:
        assert "DOT_BRACKET" not in kinds(clean, sql, twin)
        assert "DOT_BRACKET" in kinds(eng, sql, twin)
    finally:
        eng.close()


# ── every signature predicts its output exactly ─────────────────────────────────────────────


def corrupted(sql: str, out: Outcome) -> Outcome:
    """Chowder's answer changed in the way a defect would change it: other rows, another error
    or another panic message."""
    if out.panic:
        return replace(out, error='PanicException: task 1 panicked with message "injected"')
    if not out.ok:
        return replace(out, error="SQLPlanningError: injected different error")
    return wrong_rows(out)


def _examples_by_signature(seeds: range) -> dict[str, dict[str, object]]:
    from tests.sql_fuzz.runner import run

    report = run(seeds, queries_per_seed=40, shrink_findings=False, max_per_signature=1)
    sigs, found = signatures(40), {}
    for f in report.all_findings:
        eng = Engines(random_tables(random.Random(int(str(f["seed"])))))
        try:
            sig = match(f, sigs, eng)
        finally:
            eng.close()
        if sig is not None and sig.name not in found:
            found[sig.name] = f
    return found


def test_no_signature_excuses_an_answer_that_differs_from_its_prediction() -> None:
    examples = _examples_by_signature(range(0, 12))
    assert len(examples) >= 4, sorted(examples)
    for name, finding in examples.items():
        _excused_only_when_exact(int(str(finding["seed"])), finding, name)


def _excused_only_when_exact(seed: int, finding: dict[str, object], name: str) -> None:
    """The signature excuses the clean finding, and not the same finding once Chowder's answer
    to either spelling alone is corrupted (each predictor is checked on its own)."""
    from tests.sql_fuzz.parse import parse
    from tests.sql_fuzz.scopes import bracket_twin

    sigs = [s for s in signatures(40) if s.name == name]
    sql = str(finding["sql"])
    twin = bracket_twin(parse(sql)).sql()
    clean_eng = Engines(random_tables(random.Random(seed)))
    try:
        assert any(s.matches(finding, clean_eng) for s in sigs), name
    finally:
        clean_eng.close()
    # A DOT_BRACKET finding is about both spellings; any other finding only about the query.
    for target in {sql, twin} if finding["kind"] == "DOT_BRACKET" else {sql}:
        bad_eng = FaultyEngines(
            random_tables(random.Random(seed)),
            fault=lambda q, out, target=target: corrupted(q, out) if q == target else out,
        )
        try:
            assert not any(s.matches(finding, bad_eng) for s in sigs), (name, target)
        finally:
            bad_eng.close()


def test_r6_on_a_mixed_path_is_predicted_by_the_dotted_prefix() -> None:
    sql = (
        "SELECT named_struct('inner', named_struct('deep', named_struct('nested', "
        "named_struct('value', 4, 'name', 'B'), 'v', 3), 'w', s), 'u', 1) AS public, "
        "coalesce('B', coalesce(public.inner.Deep['nested'].name, 'start')) AS s FROM t2"
    )
    finding = {"kind": "DOT_BRACKET", "sql": sql, "detail": "", "seed": 4, "query_index": 10_000}
    _excused_only_when_exact(4, finding, "r6-default-schema-first-part")


def test_a_stock_dot_bracket_disagreement_is_predicted_by_stock() -> None:
    # Upstream 04: stock accepts an unknown qualified ORDER BY name over provably empty input.
    sql = "SELECT * FROM t1 WHERE FALSE ORDER BY hit.nested.VALUE"
    finding = {"kind": "DOT_BRACKET", "sql": sql, "detail": "", "seed": 0, "query_index": 10_000}
    _excused_only_when_exact(0, finding, "stock-dot-bracket-disagreement")


def test_a_shared_panic_is_predicted_by_stocks_panic_message() -> None:
    eng = Engines(ONE_ROW)
    bad = FaultyEngines(ONE_ROW, fault=corrupted)
    try:
        detail = 'execute panic: SQLExecutionError: task 9 panicked with message "list array"'
        finding = {"kind": "CRASH", "sql": MAP_ONE_ROW, "detail": detail, "seed": 0}
        sig = next(s for s in signatures(40) if s.name == "upstream-shared-panic")
        assert sig.matches(finding | {"query_index": 10_000}, eng)
        other = finding | {"detail": 'task 9 panicked with message "injected"', "query_index": 0}
        assert not sig.matches(other, bad)
    finally:
        eng.close()
        bad.close()


def test_a_prediction_equals_a_panic_only_with_the_same_message() -> None:
    from tests.sql_fuzz.known import same

    def panic(message: str) -> Outcome:
        return Outcome(False, error=f'task 1 panicked with message "{message}"', panic=True)

    assert same(panic("list array"), panic("list array"), False)
    assert not same(panic("list array"), panic("other"), False)
    assert not same(panic("list array"), Outcome(False, error="SQLPlanningError: x"), False)
