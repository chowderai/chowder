"""Enforce independent opendataloader-bench quality floors.

Keeping this outside the workflow makes the release invariant unit-testable and gives local bench
runs the exact same gate as CI.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path

METRICS = ("overall_mean", "nid_mean", "teds_mean", "mhs_mean")


def check_scores(evaluation: Path, floors: dict[str, float]) -> list[str]:
    """Return human-readable failures; an empty list means every floor passed."""
    data = json.loads(evaluation.read_text(encoding="utf-8"))
    scores = data["metrics"]["score"]
    failures: list[str] = []
    for metric in METRICS:
        score = float(scores[metric])
        floor = floors[metric]
        if not math.isfinite(floor):
            failures.append(f"{metric} floor is not finite: {floor}")
        elif not math.isfinite(score):
            failures.append(f"{metric} is not finite: {score}")
        elif score < floor:
            failures.append(f"{metric}={score:.4f} < floor={floor:.4f}")
    return failures


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    for metric in METRICS:
        parser.add_argument(f"--{metric.removesuffix('_mean')}-floor", type=float, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    floors = {metric: getattr(args, f"{metric.removesuffix('_mean')}_floor") for metric in METRICS}
    try:
        failures = check_scores(args.evaluation, floors)
        data = json.loads(args.evaluation.read_text(encoding="utf-8"))
        scores = data["metrics"]["score"]
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"::error::Invalid benchmark evaluation: {exc}")
        return 2

    if failures:
        for failure in failures:
            print(f"::error::Bench regression: {failure}")
        return 1

    summary = ", ".join(
        f"{metric}={float(scores[metric]):.4f} >= {floors[metric]:.4f}" for metric in METRICS
    )
    print(f"::notice::Bench passed: {summary}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
