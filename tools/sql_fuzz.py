"""Differential SQL fuzzer for Chowder's dialect layer.

Chowder must return exactly what stock DataFusion returns for any query stock DataFusion runs
(engineering invariant: dialect rewrites must not alter stock-valid SQL). Queries only Chowder accepts are
compared with DuckDB, which shares the lateral-alias convenience.

    uv run python tools/sql_fuzz.py --seeds 0:500 --per-seed 40 --out /tmp/fuzz.json

Requires the dev extra's ``datafusion`` (pinned to Cargo.lock's DataFusion version) and ``duckdb``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.sql_fuzz.runner import run  # noqa: E402
from tests.sql_fuzz.versions import check_stock_version  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0:50", help="start:stop seed range")
    parser.add_argument("--per-seed", type=int, default=40, help="queries per random dataset")
    parser.add_argument("--no-shrink", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    check_stock_version()
    start, stop = (int(x) for x in args.seeds.split(":"))
    began = time.monotonic()
    report = run(range(start, stop), args.per_seed, shrink_findings=not args.no_shrink)
    elapsed = time.monotonic() - began
    summary = {
        "queries": report.queries,
        "datasets": report.datasets,
        "seconds": round(elapsed, 1),
        "outcomes": dict(report.outcomes),
        "findings": report.findings,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "findings"}, indent=1))
    for f in report.findings:
        print(
            f"\n[{f['kind']}] seed={f['seed']} q={f['query_index']}\n  {f['sql']}\n  {str(f['detail'])[:400]}"
        )
    if args.out:
        args.out.write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
