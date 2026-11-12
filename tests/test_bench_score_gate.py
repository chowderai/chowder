from __future__ import annotations

import json
from pathlib import Path

from tools.check_bench_scores import METRICS, check_scores, main


def _evaluation(tmp_path: Path, **overrides: float) -> Path:
    scores = {
        "overall_mean": 0.9346,
        "nid_mean": 0.9576,
        "teds_mean": 0.9404,
        "mhs_mean": 0.8707,
    }
    scores.update(overrides)
    path = tmp_path / "evaluation.json"
    path.write_text(json.dumps({"metrics": {"score": scores}}), encoding="utf-8")
    return path


def test_bench_gate_enforces_each_metric_independently(tmp_path: Path) -> None:
    floors = dict.fromkeys(METRICS, 0.0)
    for metric in METRICS:
        evaluation = _evaluation(tmp_path, **{metric: 0.4})
        failures = check_scores(evaluation, {**floors, metric: 0.5})
        assert failures == [f"{metric}=0.4000 < floor=0.5000"]


def test_bench_gate_rejects_incomplete_evaluation(tmp_path: Path, capsys) -> None:
    evaluation = _evaluation(tmp_path)
    data = json.loads(evaluation.read_text())
    del data["metrics"]["score"]["mhs_mean"]
    evaluation.write_text(json.dumps(data))

    rc = main(
        [
            str(evaluation),
            "--overall-floor",
            "0.925",
            "--nid-floor",
            "0.948",
            "--teds-floor",
            "0.931",
            "--mhs-floor",
            "0.862",
        ]
    )
    assert rc == 2
    assert "Invalid benchmark evaluation" in capsys.readouterr().out


def test_bench_gate_rejects_non_finite_floor(tmp_path: Path) -> None:
    failures = check_scores(
        _evaluation(tmp_path),
        {**dict.fromkeys(METRICS, 0.0), "mhs_mean": float("nan")},
    )
    assert failures == ["mhs_mean floor is not finite: nan"]
