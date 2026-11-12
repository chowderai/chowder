"""Resource accounting from synthetic observations; no device/runtime initialization."""

from pathlib import Path

import pytest
from chowder.runtime import hardware


def test_readers_and_model_planners_share_one_host_observation(monkeypatch):
    from chowder.onnx import planning as onnx
    from chowder.whisper import planning as whisper

    observations = []
    sentinel = object()

    def detect():
        observations.append(True)
        return sentinel

    hardware.planning_hardware.cache_clear()
    monkeypatch.setattr(hardware, "detect_hardware", detect)
    try:
        assert hardware.planning_hardware() is sentinel
        assert onnx._planning_hardware() is sentinel
        assert whisper._planning_hardware() is sentinel
        assert observations == [True]
    finally:
        hardware.planning_hardware.cache_clear()


@pytest.mark.parametrize("reverse", [False, True])
def test_cgroup_headroom_respects_every_constraining_ancestor(monkeypatch, reverse):
    gib = 1 << 30
    paths = [
        (Path("child-limit"), Path("child-used"), "cgroup-v2"),
        (Path("parent-limit"), Path("parent-used"), "cgroup-v2"),
    ]
    values = {
        Path("child-limit"): 8 * gib,
        Path("child-used"): gib,
        Path("parent-limit"): 16 * gib,
        Path("parent-used"): 15 * gib,
    }
    monkeypatch.setattr(
        hardware, "_linux_cgroup_memory_paths", lambda: paths[::-1] if reverse else paths
    )
    monkeypatch.setattr(hardware, "_read_memory_value", values.get)
    assert hardware._linux_cgroup_memory(32 * gib) == (8 * gib, gib, "cgroup-v2")


@pytest.mark.parametrize(
    ("limit", "used", "expected"),
    [
        (8, 2, (8, 6, "cgroup-v1")),
        (8, 9, (8, 0, "cgroup-v1")),
        (8, None, (8, None, "cgroup-v1")),
        (None, 2, (None, None, None)),
        (1 << 61, 2, (None, None, None)),
        (32, 2, (None, None, None)),
    ],
)
def test_cgroup_missing_unlimited_and_exhausted_memory(monkeypatch, limit, used, expected):
    paths = [(Path("limit"), Path("used"), "cgroup-v1")]
    monkeypatch.setattr(hardware, "_linux_cgroup_memory_paths", lambda: paths)
    monkeypatch.setattr(
        hardware, "_read_memory_value", {Path("limit"): limit, Path("used"): used}.get
    )
    assert hardware._linux_cgroup_memory(32) == expected
