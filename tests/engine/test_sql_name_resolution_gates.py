"""Name-resolution gates on fixed seeds (CI-sized), against a separate stock DataFusion build.

The reference is the ``datafusion`` pip package pinned to Cargo.lock's DataFusion version — a
build independent of Chowder's — so "switch off equals stock" and "every Chowder-only answer equals
its stock-valid rewrite" stay reproducible in CI (vendor/datafusion-sql/PROVENANCE.txt). Larger
budgets: ``uv run python tools/sql_fuzz_gates.py --gate switch-off --gate equivalence``.
"""

from __future__ import annotations

import pytest

pytest.importorskip("datafusion")
pytest.importorskip("duckdb")


from tests.sql_fuzz.gates import equivalence, switch_off_identity
from tests.sql_fuzz.versions import check_stock_version

SEEDS = range(0, 20)
PER_SEED = 40


@pytest.fixture(scope="module", autouse=True)
def _stock_matches_cargo_lock() -> None:
    check_stock_version()


def _failures(report: object) -> str:
    return "\n".join(
        f"[{ex['kind']}] seed={ex.get('seed')}: {ex.get('sql')}\n"
        f"    stock={str(ex.get('stock'))[:300]}\n    chowder={str(ex.get('chowder'))[:300]}"
        + (f"\n    rewrite={ex['rewrite']}" if "rewrite" in ex else "")
        for ex in report.examples  # type: ignore[attr-defined]
    )


def test_switch_off_plans_every_query_as_stock() -> None:
    report = switch_off_identity(SEEDS, PER_SEED)
    assert report.counts["identical_plan"] > 0 and report.counts["same_error"] > 0
    assert report.failures == 0, "switch off differs from stock DataFusion:\n" + _failures(report)


def test_chowder_only_answers_equal_their_stock_rewrite() -> None:
    report = equivalence(SEEDS, PER_SEED)
    assert report.counts["equiv_match"] > 0
    assert report.failures == 0, "Chowder-only answers differ from stock:\n" + _failures(report)
