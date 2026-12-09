from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import chowder
import pytest
from chowder.llm.model_spec import LlamaModelContract, LlmModel
from chowder.llm.models import INFER_LLAMA_CPP, QWEN3_VL_EMBED_LLAMA_CPP
from chowder.llm.runtime_config import LocalRuntimeState
from chowder.llm.workloads import WorkloadId


def test_local_runtime_mapping_normalizes_to_typed_immutable_config() -> None:
    config = chowder.LocalRuntimeConfig(
        llama_cpp={"parallel": 8, "flash_attn": "auto"},
        onnx_runtime={"providers": ["CoreMLExecutionProvider", "CPUExecutionProvider"]},
        transcription={
            "model": "/models/ggml-large-v3-turbo.bin",
            "whisper_cpp": {"use_gpu": True, "flash_attn": True, "threads": 6},
        },
    )

    assert config.llama_cpp == chowder.LlamaCppConfig(parallel=8, flash_attn="auto")
    assert config.onnx_runtime.providers == (
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    )
    assert config.transcription == chowder.LocalTranscriptionConfig(
        model="/models/ggml-large-v3-turbo.bin",
        whisper_cpp=chowder.WhisperCppConfig(use_gpu=True, flash_attn=True, threads=6),
    )
    with pytest.raises(FrozenInstanceError):
        config.llama_cpp.parallel = 2  # type: ignore[misc]


def test_local_runtime_owns_complete_serialization() -> None:
    config = chowder.LocalRuntimeConfig(
        llama_cpp={"parallel": 6},
        onnx_runtime={"providers": ["CPUExecutionProvider"]},
        transcription={"model": "/models/whisper.bin"},
    )

    assert config.requested() == {
        "llama_cpp": {"parallel": 6},
        "onnx_runtime": {"providers": ["CPUExecutionProvider"]},
        "transcription": {
            "whisper_cpp": {},
            "model": "/models/whisper.bin",
        },
    }


def test_local_runtime_rejects_backend_aliases_and_model_registries() -> None:
    with pytest.raises(ValueError, match="n_parallel"):
        chowder.LocalRuntimeConfig(llama_cpp={"n_parallel": 8})
    # Chowder serves its own managed models: there is no model registry or route binding.
    with pytest.raises(TypeError, match="models"):
        chowder.LocalRuntimeConfig(models={})  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="routes"):
        chowder.LocalRuntimeConfig(routes={})  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="models"):
        chowder.Engine(local_runtime={"models": {}}, progress=False)
    assert not hasattr(chowder, "LocalModelConfig")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT embed('hello', 'org/repo')",
        "SELECT infer('hello', 'q', 'BOOLEAN', 'legal')",
        "SELECT infer('hello', 'q', 'VARCHAR', 'legal')",
    ],
)
def test_ai_functions_take_no_model_selector(sql: str) -> None:
    with chowder.Engine(progress=False) as engine, pytest.raises(chowder.SQLPlanningError):
        engine.sql(sql)


@pytest.mark.parametrize("vision", [False, True])
def test_cold_embed_defers_model_acquisition_until_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vision: bool
) -> None:
    import hashlib

    from chowder.llm.models import artifacts
    from chowder.runtime import release_catalog as catalog_module
    from PIL import Image

    from tests._gguf import gguf_bytes, kv_string, kv_u32
    from tests.test_release_catalog import _MemorySource

    catalog = catalog_module.release_catalog()
    target = catalog.target(artifacts.EMBED_MAIN)
    variant = catalog.variant(target.id)
    item = variant.selected_file()
    dimension = variant.metadata["embedding_length"]
    # Use a different header width so acquisition stops before starting the native model.
    payload = gguf_bytes(
        [kv_string("general.architecture", "qwen3"), kv_u32("qwen3.embedding_length", 32)]
    )
    digest = hashlib.sha256(payload).hexdigest()
    fixture = replace(
        item, path=item.path.replace(item.sha256, digest), sha256=digest, size=len(payload)
    )
    target = replace(target, variants=(replace(variant, files=(fixture,)),))
    catalog = replace(catalog, targets={**catalog.targets, target.id: target})
    source = _MemorySource(payload)
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)
    monkeypatch.setattr(artifacts, "release_catalog", lambda: catalog)
    monkeypatch.setattr(catalog_module, "configured_artifact_source", lambda **_: source)

    sql = "SELECT embed('hello').output AS embedding"
    if vision:
        photo = tmp_path / "photo.png"
        Image.new("RGB", (32, 32)).save(photo)
        sql = f"SELECT embed(image).output AS embedding FROM read_images('{photo}')"

    with chowder.Engine(cache_dir=tmp_path / "results", progress=False) as engine:
        relation = engine.sql(sql)
        try:
            assert relation.schema.field("embedding").type.list_size == dimension
            relation.explain()
            assert source.downloaded == []
            assert engine._host.resident_models() == []
            with pytest.raises(
                chowder.SQLExecutionError,
                match=f"release manifest declares {dimension}, GGUF declares 32",
            ):
                relation.to_arrow_table()
        finally:
            relation.close()

    assert source.downloaded == [fixture.path]


def _test_model(path: Path, *, name: str = "test") -> LlmModel:
    path.write_bytes(b"not-a-real-gguf-but-stable-for-fingerprinting")
    return LlmModel(
        name=name,
        gguf_path=path,
        runtime=QWEN3_VL_EMBED_LLAMA_CPP,
        contract=LlamaModelContract(),
    )


def test_onnx_runtime_rejects_noncanonical_or_ambiguous_configuration() -> None:
    with pytest.raises(ValueError, match="unsupported ONNX Runtime provider"):
        chowder.OnnxRuntimeConfig(providers=("CUDA",))
    with pytest.raises(ValueError, match="must be last"):
        chowder.OnnxRuntimeConfig(providers=("CPUExecutionProvider", "CUDAExecutionProvider"))
    with pytest.raises(ValueError, match="ORT_SEQUENTIAL"):
        chowder.OnnxRuntimeConfig(execution_mode="parallel")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="GraphOptimizationLevel"):
        chowder.OnnxRuntimeConfig(graph_optimization_level="all")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be a string, integer, float, or boolean"):
        chowder.OnnxRuntimeConfig(
            providers=("CUDAExecutionProvider",),
            provider_options={"CUDAExecutionProvider": {"device_id": {"nested": 1}}},
        )
    with pytest.raises(ValueError, match="requires an explicit providers list"):
        chowder.OnnxRuntimeConfig(provider_options={"CUDAExecutionProvider": {"device_id": 1}})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_onnx_provider_options_reject_nonfinite_values(value: float) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        chowder.OnnxRuntimeConfig(
            providers=("CPUExecutionProvider",),
            provider_options={"CPUExecutionProvider": {"option": value}},
        )


def test_whisper_runtime_rejects_noncanonical_or_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="gpu_device"):
        chowder.WhisperCppConfig(gpu_device=-1)
    with pytest.raises(ValueError, match="threads"):
        chowder.WhisperCppConfig(threads=0)
    with pytest.raises(ValueError, match="use_gpu"):
        chowder.WhisperCppConfig(use_gpu=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="concurrency"):
        chowder.LocalTranscriptionConfig(concurrency=2)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="concurrency"):
        chowder.LocalRuntimeConfig(transcription={"concurrency": 2})
    with pytest.raises(ValueError, match="non-empty local file path"):
        chowder.LocalTranscriptionConfig(model=" ")
    with pytest.raises(ValueError, match="n_threads"):
        chowder.LocalTranscriptionConfig(whisper_cpp={"n_threads": 4})


@pytest.mark.parametrize(
    ("factory", "field"),
    [
        (lambda: chowder.LlamaCppConfig(parallel=1.5), "parallel"),  # type: ignore[arg-type]
        (lambda: chowder.LlamaCppConfig(threads=0), "threads"),
        (lambda: chowder.LlamaCppConfig(threads_batch=1.5), "threads_batch"),  # type: ignore[arg-type]
        (lambda: chowder.LlamaCppConfig(cache_ram=1.5), "cache_ram"),  # type: ignore[arg-type]
        (lambda: chowder.LlamaCppConfig(image_max_tokens=0), "image_max_tokens"),
        (
            lambda: chowder.OnnxRuntimeConfig(intra_op_num_threads=1.5),  # type: ignore[arg-type]
            "intra_op_num_threads",
        ),
    ],
)
def test_integer_runtime_fields_reject_floats_at_construction(factory: object, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        factory()  # type: ignore[operator]


def test_backend_default_fields_may_remain_omitted() -> None:
    plan = LocalRuntimeState(chowder.LocalRuntimeConfig()).plan(
        WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP
    )

    assert plan.backend_config.threads is None
    assert plan.backend_config.threads_batch is None


def test_canonical_llama_thread_overrides_reach_the_launch_plan() -> None:
    plan = LocalRuntimeState(
        chowder.LocalRuntimeConfig(llama_cpp={"threads": 6, "threads_batch": 10})
    ).plan(WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP)

    assert plan.backend_config.threads == 6
    assert plan.backend_config.threads_batch == 10
    assert plan.requested["threads"] == 6
    assert plan.requested["threads_batch"] == 10


def test_route_accepts_a_ctx_size_below_the_workload_contract(tmp_path: Path) -> None:
    """A smaller-than-default ``ctx_size`` is the user's call, not a validation error.

    The removed check compared ``ctx_size`` against ``required_context_per_request`` directly.
    That is the wrong comparison — under ``--kv-unified`` ``ctx_size`` is one pool SHARED by every
    slot, so the real requirement is ``ctx_size >= parallel * max_tokens_per_sequence``
    (upstream's ``T*P``: https://github.com/ggml-org/llama.cpp/discussions/4130). Comparing a
    total against a per-request value admitted configurations that silently drop rows while
    rejecting small-but-valid ones, so it blocked manual tuning without buying safety.
    """

    state = LocalRuntimeState(chowder.LocalRuntimeConfig(llama_cpp={"ctx_size": 8192}))

    spec = state.apply(
        _test_model(tmp_path / "general.gguf"), WorkloadId.INFER_GENERAL, INFER_LLAMA_CPP
    )

    assert spec.runtime.ctx_size == 8192


def test_launch_plan_preserves_explicit_fields_without_capacity_substitutions() -> None:
    state = LocalRuntimeState(
        chowder.LocalRuntimeConfig(llama_cpp={"parallel": 6, "ctx_size": 8192})
    )

    plan = state.plan(WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP)

    assert not hasattr(plan, "fallback_configs")
    assert plan.backend_config.parallel == 6
    assert plan.backend_config.ctx_size == 8192


def test_explicit_parallel_and_ubatch_define_the_single_launch_configuration() -> None:
    plan = LocalRuntimeState(
        chowder.LocalRuntimeConfig(llama_cpp={"parallel": 3, "ubatch_size": 1024})
    ).plan(WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP)

    assert not hasattr(plan, "fallback_configs")
    assert plan.backend_config.parallel == 3
    assert plan.backend_config.ubatch_size == 1024
