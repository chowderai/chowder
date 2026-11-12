"""Single-build gates for binder-level name resolution (see tests/sql_fuzz/gates.py).

    uv run python tools/sql_fuzz_gates.py --gate switch-off --seeds 0:300 --per-seed 40

``stock-identity`` and ``switch-off`` compare initial logical plans with stock DataFusion;
``equivalence`` checks every query only Chowder answers against its mechanical stock-valid
rewrite. ``switch-off`` needs a build with the name-resolution switch
(``chowder.sql.name_resolution_extensions``).
Use a release build. Exits non-zero when a gate fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.sql_fuzz.gates import GATES  # noqa: E402
from tests.sql_fuzz.versions import check_stock_version  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", choices=sorted(GATES), action="append", required=True)
    parser.add_argument("--seeds", default="0:50", help="start:stop seed range")
    parser.add_argument("--per-seed", type=int, default=40, help="queries per random dataset")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    check_stock_version()
    start, stop = (int(x) for x in args.seeds.split(":"))
    results, failed = {}, False
    for gate in args.gate:
        began = time.monotonic()
        report = GATES[gate](range(start, stop), args.per_seed)
        results[gate] = {
            "seconds": round(time.monotonic() - began, 1),
            "counts": dict(sorted(report.counts.items())),
            "failures": report.failures,
            "examples": report.examples,
        }
        failed |= report.failures > 0
        print(gate, json.dumps(results[gate]["counts"], indent=1))
        for ex in report.examples[:10]:
            print(f"  [{ex['kind']}] seed={ex.get('seed')} {ex.get('sql')}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=1, default=str))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
