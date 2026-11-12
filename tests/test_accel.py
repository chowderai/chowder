"""``chowder.accel`` — hardware-accelerator detection + the accel policy the native model seams use.

Pure-unit: monkeypatches the available-provider list so nothing real loads. Covers the
``CHOWDER_ACCEL`` override, ``auto`` preference order, and ``_resolve_native_accel`` as inputs to
production provider/config planning for native model runtimes.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import chowder.accel as accel
import pytest
from chowder.accel import Accelerator


def _providers(*names: str):
    return lambda: tuple(names)


def test_cpu_override_forces_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHOWDER_ACCEL", "cpu")
    monkeypatch.setattr(
        accel, "_available_providers", _providers("CoreMLExecutionProvider", "CPUExecutionProvider")
    )
    assert accel.detect_accelerator() is Accelerator.NONE


def test_auto_prefers_cuda_then_coreml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHOWDER_ACCEL", raising=False)
    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(
        accel,
        "_available_providers",
        _providers("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"),
    )
    assert accel.detect_accelerator() is Accelerator.CUDA
    monkeypatch.setattr(
        accel, "_available_providers", _providers("CoreMLExecutionProvider", "CPUExecutionProvider")
    )
    assert accel.detect_accelerator() is Accelerator.COREML
    monkeypatch.setattr(accel, "_available_providers", _providers("CPUExecutionProvider"))
    assert accel.detect_accelerator() is Accelerator.NONE


def test_auto_requires_a_visible_device_for_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """The provider is a wheel fact; with ``onnxruntime-gpu`` as the sole Linux x86-64
    distribution, every CPU-only box lists CUDA. Automatic policy must also require the machine
    fact."""
    monkeypatch.delenv("CHOWDER_ACCEL", raising=False)
    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 0)
    monkeypatch.setattr(
        accel, "_available_providers", _providers("CUDAExecutionProvider", "CPUExecutionProvider")
    )
    assert accel.detect_accelerator() is Accelerator.NONE
    monkeypatch.setattr(
        accel,
        "_available_providers",
        _providers("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"),
    )
    assert accel.detect_accelerator() is Accelerator.COREML, "no device → next preference"


def test_explicit_cuda_skips_the_device_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """``CHOWDER_ACCEL=cuda`` is an override: attempt CUDA strictly and let the native
    registration record the truthful failure, rather than silently resolving the override to
    NONE."""
    monkeypatch.setenv("CHOWDER_ACCEL", "cuda")
    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 0)
    monkeypatch.setattr(
        accel, "_available_providers", _providers("CUDAExecutionProvider", "CPUExecutionProvider")
    )
    assert accel.detect_accelerator() is Accelerator.CUDA


def test_explicit_mode_unavailable_falls_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHOWDER_ACCEL", "cuda")
    monkeypatch.setattr(
        accel, "_available_providers", _providers("CoreMLExecutionProvider", "CPUExecutionProvider")
    )
    assert accel.detect_accelerator() is Accelerator.NONE


def test_cuda_preload_import_failure_is_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(accel, "_cuda_preloaded", False)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)

    with pytest.warns(RuntimeWarning, match="cannot import onnxruntime"):
        accel._preload_cuda_libs()


def test_cuda_preload_runtime_failure_is_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_preload(**_kwargs: object) -> None:
        raise RuntimeError("synthetic preload failure")

    monkeypatch.setattr(accel, "_cuda_preloaded", False)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(preload_dlls=fail_preload))

    with pytest.warns(RuntimeWarning, match="synthetic preload failure"):
        accel._preload_cuda_libs()


def test_cuda_preload_requires_the_supported_runtime_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(accel, "_cuda_preloaded", False)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    for _ in range(2):
        with pytest.raises(AttributeError, match="preload_dlls"):
            accel._preload_cuda_libs()
        assert not accel._cuda_preloaded


def test_resolve_native_accel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHOWDER_ACCEL", raising=False)
    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(
        accel, "_available_providers", _providers("CoreMLExecutionProvider", "CPUExecutionProvider")
    )
    assert accel._resolve_native_accel(coreml_ok=True, cuda_ok=True) == "coreml"
    assert accel._resolve_native_accel(coreml_ok=False, cuda_ok=True) == "cpu"
    monkeypatch.setattr(
        accel, "_available_providers", _providers("CUDAExecutionProvider", "CPUExecutionProvider")
    )
    assert accel._resolve_native_accel(coreml_ok=False, cuda_ok=True) == "cuda"
    monkeypatch.setattr(
        accel, "_available_providers", _providers("CoreMLExecutionProvider", "CPUExecutionProvider")
    )
    assert accel._resolve_native_accel(coreml_ok=False, cuda_ok=True) == "cpu"


def test_coreml_cache_is_variant_scoped(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    assert accel._coreml_cache_dir("heron-dynamic-all-v1") == (
        tmp_path / "coreml" / "heron-dynamic-all-v1"
    )


def test_acceleration_status_reports_effective_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    import chowder._native as native
    from chowder.onnx.planning import OnnxRuntimeState
    from chowder.pdf import acceleration as pdf_acceleration

    backend = SimpleNamespace(
        explicit_providers=False, providers=("CoreMLExecutionProvider",), status=lambda: {}
    )
    plan = SimpleNamespace(
        backend_config=backend, native_json='{"plan":"test"}', fingerprint="test"
    )
    function = SimpleNamespace(
        workload=lambda _: plan,
        runtime=SimpleNamespace(available_providers=("CoreMLExecutionProvider",)),
    )
    monkeypatch.setattr(OnnxRuntimeState, "resolve", lambda *_: function)
    monkeypatch.setattr(native, "mnn_ocr_status", lambda _: None)
    monkeypatch.setattr(
        accel, "_available_providers", _providers("CoreMLExecutionProvider", "CPUExecutionProvider")
    )
    monkeypatch.setattr(
        native,
        "heron_acceleration_status",
        lambda requested: (
            "coreml" if requested == plan.native_json else pytest.fail("noncanonical lookup"),
            "coreml",
            "all",
            "dynamic",
            47,
            803,
            949,
            None,
        ),
    )
    status = pdf_acceleration.acceleration_status()
    assert status["heron"] == {
        "requested": "coreml",
        "effective": "coreml",
        "compute_units": "all",
        "shape_mode": "dynamic",
        "partitions": 47,
        "nodes_supported": 803,
        "nodes_total": 949,
        "coverage": 803 / 949,
        "fallback_reason": None,
    }


def test_device_count_probes_past_an_erroring_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """A loadable libcudart answering with an error status (a newer toolkit than the driver
    supports) must not mask a later runtime that can actually count the GPU."""
    import ctypes

    monkeypatch.setattr(accel, "_cuda_devices", None)
    monkeypatch.setattr(accel, "_cuda_runtime_lib_dirs", list)

    class _Erroring:
        @staticmethod
        def cudaGetDeviceCount(ref: object) -> int:
            return 35  # cudaErrorInsufficientDriver

    class _Working:
        @staticmethod
        def cudaGetDeviceCount(ref) -> int:  # type: ignore[no-untyped-def]
            ref._obj.value = 2
            return 0

    fakes = {"libcudart.so.13": _Erroring(), "libcudart.so.12": _Working()}
    monkeypatch.setattr(ctypes, "CDLL", lambda name: fakes[name])
    assert accel._cuda_device_count() == 2
