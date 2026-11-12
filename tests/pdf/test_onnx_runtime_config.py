"""Central ONNX Runtime resolution without loading a model."""

from __future__ import annotations

import json
from collections import OrderedDict

import chowder
import pytest
from chowder.pdf import onnx_runtime as runtime


def test_automatic_provider_policy_is_model_specific(monkeypatch: pytest.MonkeyPatch) -> None:
    import chowder.accel as accel

    config = chowder.OnnxRuntimeConfig(intra_op_num_threads=3)

    # The resolver honours each model's ``coreml_ok`` / ``cuda_ok`` declaration; the declarations
    # live in ``chowder.pdf.onnx_contracts``. CoreML: heron only. CUDA: every parse model.
    monkeypatch.setattr(
        accel,
        "_resolve_native_accel",
        lambda *, coreml_ok, cuda_ok: "coreml" if coreml_ok else "cpu",
    )
    assert runtime.resolve_onnx_runtime(config, model="heron").providers == (
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    )
    for model in ("triage", "tatr", "ocr"):
        assert runtime.resolve_onnx_runtime(config, model=model).providers == (
            "CPUExecutionProvider",
        )

    monkeypatch.setattr(
        accel,
        "_resolve_native_accel",
        lambda *, coreml_ok, cuda_ok: "cuda" if cuda_ok else "cpu",
    )
    for model in ("heron", "triage", "tatr", "ocr"):
        assert runtime.resolve_onnx_runtime(config, model=model).providers == (
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        )


def test_explicit_unavailable_provider_fails_before_model_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime, "_available_providers", lambda: ("CPUExecutionProvider",))
    config = chowder.OnnxRuntimeConfig(providers=("CUDAExecutionProvider",))

    with pytest.raises(ValueError, match=r"unavailable: CUDAExecutionProvider"):
        runtime.resolve_onnx_runtime(config, model="heron")


def test_provider_validation_uses_native_runtime_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder.onnx import planning
    from chowder.runtime import onnx_identity

    identity = planning.OnnxRuntimeIdentity(
        version="1.99.custom",
        build_info="custom CUDA build",
        available_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        library_path="/custom/libonnxruntime.so",
        library_sha256="a" * 64,
    )
    monkeypatch.setattr(onnx_identity, "runtime_identity", lambda: identity)

    resolved = runtime.resolve_onnx_runtime(
        chowder.OnnxRuntimeConfig(providers=("CUDAExecutionProvider",)),
        model="heron",
    )

    assert resolved.providers == ("CUDAExecutionProvider",)


def test_native_plan_preserves_canonical_session_and_provider_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runtime,
        "_available_providers",
        lambda: ("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    config = chowder.OnnxRuntimeConfig(
        providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        provider_options={"CUDAExecutionProvider": {"device_id": 1, "gpu_mem_limit": 1024}},
        intra_op_num_threads=2,
        inter_op_num_threads=1,
        execution_mode="ORT_PARALLEL",
        graph_optimization_level="ORT_ENABLE_EXTENDED",
    )

    resolved = runtime.resolve_onnx_runtime(config, model="tatr")
    native = json.loads(resolved.native_json)
    assert native == {
        "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "provider_options": {"CUDAExecutionProvider": {"device_id": 1, "gpu_mem_limit": 1024}},
        "explicit_providers": True,
        "intra_op_num_threads": 2,
        "inter_op_num_threads": 1,
        "execution_mode": "ORT_PARALLEL",
        "graph_optimization_level": "ORT_ENABLE_EXTENDED",
    }


def test_explicit_configs_get_distinct_bounded_pipeline_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder.arrow._producer import document
    from chowder.pdf.stages.empty_page import EmptyPageStage
    from chowder.pipeline import Pipeline

    built: list[chowder.OnnxRuntimeConfig] = []

    def fake_build(*, progress=None, onnx_runtime=None):  # type: ignore[no-untyped-def]
        del progress
        built.append(onnx_runtime.config)
        return Pipeline.linear([EmptyPageStage()])

    monkeypatch.setattr(document, "build_pdf_pipeline", fake_build)
    monkeypatch.setattr(document, "_configured_pipelines", OrderedDict())
    one = chowder.OnnxRuntimeConfig(intra_op_num_threads=1)
    two = chowder.OnnxRuntimeConfig(intra_op_num_threads=2)

    first = document.get_pipeline(onnx_runtime=one)
    assert document.get_pipeline(onnx_runtime=one) is first
    assert document.get_pipeline(onnx_runtime=two) is not first
    assert built == [one, two]
