"""The one-owner ONNX Runtime invariant, and the diagnoses that guard its edges.

Chowder's dependency shape keeps exactly one distribution owning the ``onnxruntime/`` import
package per platform: ``onnxruntime-gpu`` on Linux x86-64 (its CPU execution provider is complete,
so the ``[cuda]`` extra is an augmentation, never a swap), ``onnxruntime`` everywhere else. Both
distributions write the same package directory, so an environment holding both is install-order
accidental — the state ``_ort.py`` warns about rather than one any chowder install can produce.
"""

from __future__ import annotations

import platform
import sys

import chowder._ort as _ort
import pytest


def test_exactly_one_distribution_owns_the_runtime() -> None:
    recorded = [name for name, _ in _ort._recorded_ort_distributions()]
    if sys.platform == "linux" and platform.machine() == "x86_64":
        expected = ["onnxruntime-gpu"]
    else:
        expected = ["onnxruntime"]
    assert recorded == expected, (
        f"the environment must hold exactly {expected}, found {recorded} — the two distributions "
        "overwrite the same package directory, so this env's runtime is install-order accidental"
    )


def test_contamination_is_diagnosed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _ort,
        "_recorded_ort_distributions",
        lambda: [("onnxruntime", "1.26.0"), ("onnxruntime-gpu", "1.26.0")],
    )
    with pytest.warns(RuntimeWarning, match="both onnxruntime and onnxruntime-gpu"):
        _ort._warn_if_contaminated()


def test_recorded_but_absent_state_is_diagnosed_with_the_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metadata present, package directory gone — the state a foreign install/uninstall leaves.
    The warning must carry a repair command naming the surviving distribution."""
    monkeypatch.setattr(
        _ort, "_recorded_ort_distributions", lambda: [("onnxruntime-gpu", "1.26.0")]
    )
    with pytest.warns(RuntimeWarning) as caught:
        _ort._diagnose_missing_runtime()
    messages = [str(item.message) for item in caught]
    assert any("package directory is missing" in m for m in messages)
    assert any("--reinstall-package onnxruntime-gpu" in m for m in messages)


def test_version_floor_uses_the_oldest_recorded_distribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a contaminated dual-recorded env, metadata cannot say which distribution owns the
    shared package directory — the OLDEST recorded version must govern the floor warning."""
    monkeypatch.setattr(
        _ort,
        "_recorded_ort_distributions",
        lambda: [("onnxruntime", "1.26.0"), ("onnxruntime-gpu", "1.20.0")],
    )
    with pytest.warns(RuntimeWarning) as caught:
        _ort._warn_if_unsupported("/fake/libonnxruntime.so")
    messages = [str(item.message) for item in caught]
    assert any("onnxruntime-gpu 1.20.0" in m for m in messages), messages
