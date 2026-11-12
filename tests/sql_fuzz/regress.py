"""Classifying one query's outcome on a baseline build against a candidate build.

Shared by ``tools/sql_fuzz_regress.py`` (the two-build regression oracle) and its unit tests.
Each side is a worker reply: ``ok``, ``panic``, ``error``, ``rows``, ``types``, ``names``,
``stock_ok``, ``stock_name_error``, ``plan_ok``, ``findings`` (every single-build oracle finding,
most severe first), ``finding`` (the first) and, for a query with a bracket twin, ``twin_reply``
(the twin answered as a query of its own).
"""

from __future__ import annotations

import re
import subprocess
from typing import Any

# Single-build verdicts that mean the build's answer is wrong (or should not exist).
WRONG = {
    "CRASH",
    "O1_MISMATCH",
    "O1_NAMES",
    "O2_MISMATCH",
    "NOTE_MISMATCH",
    "NOTE_ACCEPT",
    "DOT_BRACKET",
}


# Single-build verdicts that are failures of the build (as opposed to informational notes).
FAILURES = WRONG | {"O1_REJECT", "MATERIALIZE", "AMBIGUITY_ACCEPT", "HARNESS_ERROR"}
AMBIGUOUS = re.compile(r"ambiguous", re.I)
# A pre-binder baseline's own rule refusing a name that is both an input column and a SELECT alias.
# That is not an ambiguous reference: in standard SQL (and vendor/datafusion-sql/PROVENANCE.txt, R1)
# the column wins, so this text is not evidence that answering the query is wrong.
COLUMN_VS_ALIAS = re.compile(r"it is both a column and a SELECT alias")


def _same(base: dict[str, Any], cand: dict[str, Any]) -> bool:
    return (
        base["rows"] == cand["rows"]
        and base["types"] == cand["types"]
        and base.get("names") == cand.get("names")
    )


# Most severe first: the combined verdict of a query and its bracket twin is the more severe one.
RANK = (
    "CANDIDATE_PANIC",
    "REGRESSION_ORACLE",
    "REGRESSION_REJECT",
    "REGRESSION_CHANGED",
    "REGRESSION_NEW_WRONG",
    "REGRESSION_AMBIGUOUS",
    "REGRESSION_PLAN_REJECT",
    "FIX",
    "FIX_PROBABLE",
    "NEW_ACCEPT",
)


def _failures(reply: dict[str, Any]) -> set[str]:
    kinds = set(reply.get("findings") or ([reply["finding"]] if reply.get("finding") else []))
    if reply.get("panic"):
        kinds.add("CRASH")
    return kinds & FAILURES


def verdict(base: dict[str, Any], cand: dict[str, Any]) -> str | None:
    """One query (and its bracket twin, when both replies carry one) on the baseline and the
    candidate: the more severe of the two verdicts."""
    main = _verdict(base, cand)
    tb, tc = base.get("twin_reply"), cand.get("twin_reply")
    if tb is None and tc is None:
        return main
    if tb is None or tc is None:
        return "REGRESSION_ORACLE"  # one build lost (or gained) the twin: the harness differs
    twin = _verdict(tb, tc)
    ranked = [v for v in (main, twin) if v is not None]
    return min(ranked, key=RANK.index) if ranked else None


def _verdict(base: dict[str, Any], cand: dict[str, Any]) -> str | None:
    """One query on the baseline and the candidate. New candidate-side failures take priority;
    identical pre-existing findings
    on both sides can remain unchanged. Every single-build finding of each side
    is compared (a set, not only the first), so no finding hides another.

    | Verdict | Meaning |
    |---|---|
    | ``CANDIDATE_PANIC`` | the candidate panicked and the baseline didn't |
    | ``REGRESSION_ORACLE`` | the candidate fails a single-build oracle the baseline passed |
    | ``REGRESSION_REJECT`` | the baseline answered, the candidate rejects |
    | ``REGRESSION_CHANGED`` | both answered, differently (rows, types or names) |
    | ``REGRESSION_NEW_WRONG`` | the baseline rejected, the candidate answers and fails an oracle |
    | ``FIX`` | the baseline failed (an oracle, or a panic); the candidate is clean |
    | ``FIX_PROBABLE`` | the baseline answered what stock rejects for a non-name reason; the |
    |   | candidate rejects it too, cleanly |
    | ``REGRESSION_AMBIGUOUS`` | the baseline rejected, the candidate answers, and the baseline, |
    |   | stock DataFusion or DuckDB reports an ambiguous reference |
    | ``REGRESSION_PLAN_REJECT`` | both fail, but the baseline plans the query and the |
    |   | candidate doesn't (execution failed on both; planning is where names resolve) |
    | ``NEW_ACCEPT`` | the baseline rejected, the candidate answers and passes every oracle |
    """
    if cand["panic"]:
        return None if base["panic"] else "CANDIDATE_PANIC"
    cand_failures, base_failures = _failures(cand), _failures(base)
    cand_fails, base_fails = bool(cand_failures), bool(base_failures)
    if cand_failures - base_failures:
        # A failure the baseline doesn't have, whatever else either side reports.
        if not base["ok"] and cand["ok"]:
            return "REGRESSION_NEW_WRONG"
        if base["ok"] and not cand["ok"]:
            return "REGRESSION_REJECT"
        return "REGRESSION_ORACLE"
    if base["panic"]:
        return None if cand_fails else "FIX"
    if cand["ok"] and not base["ok"] and base_fails and not cand_fails:
        # The baseline's rejection failed an oracle (stock-valid SQL refused) and the candidate's
        # answer passes every oracle: a fix, whatever the baseline's error text says.
        return "FIX"
    if cand["ok"] and not base["ok"]:
        base_reason = "" if COLUMN_VS_ALIAS.search(base["error"]) else base["error"]
        reasons = (base_reason, cand.get("stock_error", ""), cand.get("duck_error", ""))
        if any(AMBIGUOUS.search(r or "") for r in reasons):
            # Main, stock DataFusion or DuckDB call the reference ambiguous: answering it is never
            # a convenience gained.
            return "REGRESSION_AMBIGUOUS"
    if base["ok"] and not cand["ok"]:
        if base_fails and not cand_fails:
            return "FIX"
        if not cand["stock_ok"] and not cand["stock_name_error"] and not cand_fails:
            # Stock DataFusion rejects it for a reason other than an unresolved name (a type
            # error, duplicate output names, an ambiguous column): the candidate now agrees with
            # stock.
            # This suggests a fix without proving the cause of baseline acceptance.
            return "FIX_PROBABLE"
        return "REGRESSION_REJECT"
    if base["ok"] and cand["ok"]:
        if _same(base, cand):
            return None
        if base_fails and not cand_fails:
            return "FIX"
        return "REGRESSION_CHANGED"
    if not base["ok"] and cand["ok"]:
        return "REGRESSION_NEW_WRONG" if cand_fails else "NEW_ACCEPT"
    if base.get("plan_ok") and cand.get("plan_ok") is False:
        return "REGRESSION_PLAN_REJECT"
    return None


# Heuristic drift exclusions, not a guarantee of build equivalence. Dependency
# versions are compared separately; excluded metadata/tools can still affect a build.
TEST_ONLY_PREFIXES = ("tests/", "tools/", "docs/", "assets/", "pyproject.toml", "uv.lock")


def base_drift(base: dict[str, Any], cand: dict[str, Any]) -> list[str]:
    """Reasons the two builds differ by more than the candidate's own change.

    A candidate cut from an older main inherits that main's dependency versions and bugs, which
    would otherwise show up here as regressions (e.g. a DataFusion fix the candidate lacks)."""
    problems = []
    if base["datafusion"] != cand["datafusion"]:
        problems.append(f"DataFusion {base['datafusion']} vs {cand['datafusion']}")
    if base["head"] and cand["head"]:
        # The baseline may carry test-only commits (this fuzzer's own branch); what must be shared
        # is everything that is built. Engine changes the candidate lacks are base drift.
        def git(*args: str) -> str:
            return subprocess.run(
                ["git", "-C", cand["root"], *args], capture_output=True, text=True, check=False
            ).stdout.strip()

        fork = git("merge-base", base["head"], cand["head"])
        missing = [
            path
            for path in git("diff", "--name-only", fork, base["head"]).splitlines()
            if not path.startswith(TEST_ONLY_PREFIXES) and not path.endswith(".md")
        ]
        if not fork:
            problems.append("the two builds share no history")
        elif missing:
            shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
            problems.append(
                f"the candidate {cand['head'][:10]} lacks baseline engine changes ({shown}); "
                "merge the baseline into it"
            )
    return problems
