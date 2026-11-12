"""Differential SQL fuzzing of Chowder's dialect layer, fixed seeds (CI-sized).

Oracle 1: whenever stock DataFusion (the release Cargo.lock links) runs a query, Chowder must
return the same rows, column names and types. Dialect rewrites must not alter stock-valid SQL.
Oracle 2: a query only Chowder accepts must agree with DuckDB, which shares the
lateral-alias convenience (DuckDB is a reference, not gospel).
``tools/sql_fuzz.py`` runs the same generator at large budgets.

Seeds are fixed, so a failure is reproducible:
``uv run python tools/sql_fuzz.py --seeds <seed>:<seed+1>``.
"""

from __future__ import annotations

import random
import warnings

import pytest

pytest.importorskip("datafusion")
pytest.importorskip("duckdb")

from tests.sql_fuzz.engines import Engines
from tests.sql_fuzz.gen import random_tables
from tests.sql_fuzz.known import match, signatures
from tests.sql_fuzz.runner import REGRESSION_SHAPES, run
from tests.sql_fuzz.versions import check_stock_version

# Correctness kinds (see tests/sql_fuzz/engines.py). O2_ACCEPT_ONLY_CHOWDER — a convenience DuckDB
# lacks — and MATERIALIZE_SHARED — a materialization failure stock DataFusion shares — are
# informational and not asserted.
FAILING_KINDS = {
    "CRASH",
    "HARNESS_ERROR",
    "MATERIALIZE",
    "O1_MISMATCH",
    "O1_REJECT",
    "O1_NAMES",
    "O2_MISMATCH",
    "NOTE_ACCEPT",
    "NOTE_MISMATCH",
    "DOT_BRACKET",
    "AMBIGUITY_ACCEPT",
}

PER_SEED = 40
SIGNATURES = signatures(PER_SEED)


class _Engines:
    """The engine set of one dataset seed at a time (findings arrive in seed order), for
    signatures that verify a finding by re-running it."""

    def __init__(self) -> None:
        self.seed: int | None = None
        self.eng: Engines | None = None

    def __call__(self, seed: int) -> Engines:
        if seed != self.seed or self.eng is None:
            self.close()
            self.seed, self.eng = seed, Engines(random_tables(random.Random(seed)))
        return self.eng

    def close(self) -> None:
        if self.eng is not None:
            self.eng.close()
            self.eng = None


def unexplained(findings: list[dict[str, object]]) -> tuple[list[dict[str, object]], set[str]]:
    """Failing findings no specific signature matches, and the signatures that matched."""
    engines = _Engines()
    missing, used = [], set()
    try:
        for f in findings:
            if f["kind"] not in FAILING_KINDS:
                continue
            sig = match(f, SIGNATURES, engines(int(str(f["seed"]))))
            if sig is None:
                missing.append(f)
            else:
                used.add(sig.name)
    finally:
        engines.close()
    return missing, used


def test_stock_oracle_matches_cargo_lock() -> None:
    check_stock_version()


def test_dialect_matches_stock_datafusion_and_duckdb() -> None:
    report = run(range(0, 30), queries_per_seed=PER_SEED, shrink_findings=True, max_per_signature=1)
    assert report.queries == 30 * (PER_SEED + len(REGRESSION_SHAPES))
    # Every finding of every query (not only the shrunk examples) must match a specific signature.
    missing, used = unexplained(report.all_findings)
    lines = [
        f"[{f['kind']}] seed={f['seed']} q={f['query_index']}: {f['sql']}\n    {f['detail']}"
        for f in missing
    ]
    assert not missing, "dialect differential findings:\n" + "\n".join(lines)
    stale = sorted({s.name for s in SIGNATURES} - used)
    if stale:
        warnings.warn(
            f"signatures not reproduced by the fixed seeds (fixed? remove them): {stale}",
            stacklevel=1,
        )
