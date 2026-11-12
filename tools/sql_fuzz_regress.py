"""Regression oracle: the same generated queries on a baseline build and a candidate build.

Single-build stock/DuckDB comparisons, mechanical rewrites and dot/bracket checks
cover different properties. This oracle additionally compares the same queries across
two builds to detect behavioral changes, including Chowder conveniences:

| Verdict | Baseline | Candidate |
|---|---|---|
| ``REGRESSION_REJECT`` | answered | rejects |
| ``REGRESSION_CHANGED`` | answered | answers differently |
| ``REGRESSION_NEW_WRONG`` | rejected | answers, and its own oracles flag the answer |
| ``FIX`` | answer known-wrong by Oracle 1/2/twin | rejects it, or answers correctly |
| ``FIX_PROBABLE`` | answered a query stock rejects for a non-name reason | rejects it, like stock |
| ``NEW_ACCEPT`` | rejected | answers, and no oracle objects (an improvement) |

A baseline answer is known-wrong when the baseline's own oracles flagged it. Regressions are
shrunk against both builds and reproduce by seed.

Run both builds' interpreters with the native environment sourced:

    python tools/sql_fuzz_regress.py \\
        --baseline /path/to/baseline/.venv/bin/python \\
        --candidate /path/to/candidate/.venv/bin/python \\
        --seeds 0:600 --per-seed 40 --out /tmp/regress.json
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.sql_fuzz.gen import Gen  # noqa: E402
from tests.sql_fuzz.regress import base_drift, verdict  # noqa: E402
from tests.sql_fuzz.runner import (  # noqa: E402
    REGRESSION_ASTS,
    REGRESSION_SHAPES,
    REGRESSION_TWINS,
    total_order,
)
from tests.sql_fuzz.shrink import shrink  # noqa: E402
from tests.sql_fuzz.sqlast import bracket_twin  # noqa: E402


class Worker:
    """One build's worker process. A worker that dies (a native abort or a signal, which the
    worker's own guards can't catch) is restarted on the current dataset, and the request that
    killed it is answered as a crash."""

    def __init__(self, python: str) -> None:
        self.python = python
        self.dataset: dict[str, Any] | None = None
        self.restarts = 0
        self._start()

    def _start(self) -> None:
        self.proc = subprocess.Popen(
            [self.python, str(ROOT / "tests" / "sql_fuzz" / "worker.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            cwd=ROOT,
        )

    def _send(self, request: dict[str, Any]) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        try:
            self.proc.stdin.write(json.dumps(request) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            return ""
        return self.proc.stdout.readline()

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        if request["op"] == "dataset":
            self.dataset = request
        line = self._send(request)
        if line:
            return json.loads(line)  # type: ignore[no-any-return]
        code = self.proc.wait(timeout=60)
        self.restarts += 1
        if self.restarts > 50:
            raise RuntimeError(f"worker died {self.restarts} times; last exit status {code}")
        self._start()
        if self.dataset is not None and request is not self.dataset:
            self._send(self.dataset)
        if request["op"] != "run":
            return json.loads(self._send(request))  # type: ignore[no-any-return]
        message = f"worker process died (exit status {code}) answering this query"
        return {
            "ok": False,
            "panic": True,
            "error": message,
            "rows": [],
            "types": [],
            "names": [],
            "stock_ok": False,
            "stock_error": "",
            "duck_error": "",
            "stock_name_error": False,
            "plan_ok": False,
            "findings": ["CRASH"],
            "finding": "CRASH",
            "detail": message,
        }

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        self.proc.wait(timeout=60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--baseline", required=True, help="baseline build's python")
    parser.add_argument("--candidate", required=True, help="candidate build's python")
    parser.add_argument("--seeds", default="0:50")
    parser.add_argument("--per-seed", type=int, default=40)
    parser.add_argument(
        "--max-shrunk", type=int, default=3, help="shrunk examples per verdict signature"
    )
    parser.add_argument("--bias", choices=["nullability"], help="skew the generator")
    parser.add_argument(
        "--allow-base-drift",
        action="store_true",
        help="compare builds on different DataFusion versions or bases anyway (not recommended)",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    start, stop = (int(x) for x in args.seeds.split(":"))
    base, cand = Worker(args.baseline), Worker(args.candidate)
    builds = {"baseline": base.call({"op": "info"}), "candidate": cand.call({"op": "info"})}
    problems = base_drift(builds["baseline"], builds["candidate"])
    for side, info in builds.items():
        print(f"{side}: {info['head'][:10]} DataFusion {info['datafusion']} ({info['root']})")
    if problems:
        message = "builds are not on the same base: " + "; ".join(problems)
        if not args.allow_base_drift:
            base.close()
            cand.close()
            sys.exit(
                f"{message}.\nMerge the baseline into the candidate (or build the baseline at "
                "the candidate's merge-base) so base drift isn't reported as regressions, or "
                "pass --allow-base-drift."
            )
        print(f"WARNING: {message}", file=sys.stderr)
    counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    per_signature: Counter[str] = Counter()
    began = time.monotonic()
    queries = 0
    try:
        for seed in range(start, stop):
            base.call({"op": "dataset", "seed": seed})
            cand.call({"op": "dataset", "seed": seed})
            for j in range(args.per_seed + len(REGRESSION_SHAPES)):
                if j < args.per_seed:
                    q = Gen(random.Random((seed << 20) | j), bias=args.bias).query()
                    sql, ordered, twin = q.sql(), total_order(q), bracket_twin(q).sql()
                else:
                    q = None
                    sql = REGRESSION_SHAPES[j - args.per_seed]
                    ordered, twin = total_order(REGRESSION_ASTS[sql]), REGRESSION_TWINS.get(sql)
                request = {"op": "run", "sql": sql, "ordered": ordered, "twin": twin}
                b, c = base.call(request), cand.call(request)
                queries += 1
                for side, reply in (("baseline", b), ("candidate", c)):
                    if str(reply["finding"]).startswith("MATERIALIZE"):
                        counts[f"{side}_{reply['finding']}"] += 1
                v = verdict(b, c)
                if v is None:
                    continue
                counts[v] += 1
                signature = f"{v}:{(c['error'] or b['error'])[:60]}"
                per_signature[signature] += 1
                if per_signature[signature] > args.max_shrunk:
                    continue
                small = sql
                if q is not None and v.startswith("REGRESSION"):

                    def still(candidate: object, want: str = v) -> bool:
                        r = {
                            "op": "run",
                            "sql": candidate.sql(),  # type: ignore[attr-defined]
                            "ordered": total_order(candidate),  # type: ignore[arg-type]
                            "twin": bracket_twin(candidate).sql(),  # type: ignore[arg-type]
                        }
                        return verdict(base.call(r), cand.call(r)) == want

                    shrunk = shrink(q, still, budget=300)
                    small = shrunk.sql()  # type: ignore[attr-defined]
                    r = {
                        "op": "run",
                        "sql": small,
                        "ordered": total_order(shrunk),  # type: ignore[arg-type]
                        "twin": bracket_twin(shrunk).sql(),  # type: ignore[arg-type]
                    }
                    b, c = base.call(r), cand.call(r)
                examples.append(
                    {
                        "verdict": v,
                        "seed": seed,
                        "query_index": j,
                        "sql": small,
                        "original_sql": sql,
                        "baseline": {
                            k: b.get(k) for k in ("ok", "error", "rows", "finding", "findings")
                        },
                        "candidate": {
                            k: c.get(k)
                            for k in (
                                "ok",
                                "error",
                                "rows",
                                "finding",
                                "findings",
                                "stock_error",
                                "duck_error",
                            )
                        },
                    }
                )
    finally:
        base.close()
        cand.close()
    summary = {
        "builds": builds,
        "queries": queries,
        "seconds": round(time.monotonic() - began, 1),
        "verdicts": dict(counts),
        "examples": examples,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "examples"}, indent=1))
    for e in examples:
        print(f"\n[{e['verdict']}] seed={e['seed']} q={e['query_index']}\n  {e['sql']}")
        print(f"  baseline:  {json.dumps(e['baseline'], default=str)[:300]}")
        print(f"  candidate: {json.dumps(e['candidate'], default=str)[:300]}")
    if args.out:
        args.out.write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
