from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from chowder.llm.model_spec import LlamaModelContract, LlmModel
from chowder.llm.models import (
    BOOLEAN_LLAMA_CPP,
    INFER_LLAMA_CPP,
    QWEN3_VL_EMBED_LLAMA_CPP,
)
from chowder.llm.runtime_config import HardwareProfile, LocalRuntimeState
from chowder.llm.workloads import WorkloadId
from chowder.model_runtime import LlamaCppConfig, LocalRuntimeConfig

from tests._gguf import gguf_bytes, kv_string, kv_u32


def _model_file(path: Path) -> Path:
    path.write_bytes(
        gguf_bytes(
            [
                kv_string("general.architecture", "qwen3"),
                kv_u32("qwen3.embedding_length", 1024),
                kv_u32("qwen3.block_count", 24),
                kv_u32("qwen3.attention.head_count", 16),
                kv_u32("qwen3.attention.head_count_kv", 8),
                kv_u32("qwen3.attention.key_length", 64),
                kv_u32("qwen3.attention.value_length", 64),
            ]
        )
    )
    return path


def _embed_model(path: Path, *, name: str = "embed:test") -> LlmModel:
    return LlmModel(
        name=name,
        gguf_path=_model_file(path),
        runtime=QWEN3_VL_EMBED_LLAMA_CPP,
        contract=LlamaModelContract(embedding=True),
    )


def test_retained_profiles_match_the_documented_hardware_evidence() -> None:
    expected = {
        WorkloadId.EMBED: (12_288, 1, 12_288, 2048),
        WorkloadId.INFER_GENERAL: (49_152, 4, 2048, 512),
        WorkloadId.INFER_BOOLEAN: (51_200, 4, 2048, 512),
    }
    profiles = {
        WorkloadId.EMBED: QWEN3_VL_EMBED_LLAMA_CPP,
        WorkloadId.INFER_GENERAL: INFER_LLAMA_CPP,
        WorkloadId.INFER_BOOLEAN: BOOLEAN_LLAMA_CPP,
    }

    assert {
        workload: (config.ctx_size, config.parallel, config.batch_size, config.ubatch_size)
        for workload, config in profiles.items()
    } == expected


def test_every_local_ai_route_accepts_a_12288_token_request() -> None:
    """A document of about 10,000 tokens fits every managed local AI route (prompt plus output
    for infer), under split KV, where each slot gets ctx_size // parallel tokens. Registered
    embedders keep their four-slot profile; callers raise ctx_size per model for long inputs."""
    from chowder.llm.models.boolean import BOOLEAN_MAX_PROMPT_TOKENS
    from chowder.llm.models.embed import EMBED_MAX_CONTEXT_TOKENS
    from chowder.llm.models.infer import INFER_MAX_CONTEXT_TOKENS

    limits = {INFER_MAX_CONTEXT_TOKENS, EMBED_MAX_CONTEXT_TOKENS, BOOLEAN_MAX_PROMPT_TOKENS}
    assert limits == {12_288}
    for profile, per_request in (
        (INFER_LLAMA_CPP, INFER_MAX_CONTEXT_TOKENS),
        (QWEN3_VL_EMBED_LLAMA_CPP, EMBED_MAX_CONTEXT_TOKENS),
        (BOOLEAN_LLAMA_CPP, BOOLEAN_MAX_PROMPT_TOKENS + 1),
    ):
        assert profile.ctx_size // profile.parallel >= per_request
    # An embedding input must fit one logical batch.
    assert QWEN3_VL_EMBED_LLAMA_CPP.batch_size >= EMBED_MAX_CONTEXT_TOKENS


def test_explicit_gpu_layers_cannot_bypass_llama_gpu_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _embed_model(tmp_path / "model.gguf")
    config = LocalRuntimeConfig(llama_cpp=LlamaCppConfig(gpu_layers="all"))
    monkeypatch.delenv("CHOWDER_LLAMA_GPU", raising=False)
    gpu_state = LocalRuntimeState(config)
    gpu_model = gpu_state.apply(model, WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP)

    monkeypatch.setenv("CHOWDER_LLAMA_GPU", "0")
    cpu_state = LocalRuntimeState(config)
    cpu_model = cpu_state.apply(model, WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP)

    assert gpu_model.runtime_fingerprint != cpu_model.runtime_fingerprint
    assert gpu_model.llama_gpu_enabled is True
    assert gpu_model.runtime.gpu_layers == "all"
    assert cpu_model.llama_gpu_enabled is False
    assert cpu_model.runtime.gpu_layers == 0
    assert not hasattr(cpu_model, "runtime_fallbacks")
    cpu_plan = cpu_state.plan(WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP)
    assert cpu_plan.backend_config.gpu_layers == 0
    assert cpu_plan.requested["gpu_layers"] == "all"
    assert cpu_plan.explanation["llama_gpu_enabled"] is False


def test_resolved_config_is_part_of_model_plan_identity(tmp_path: Path) -> None:
    model = _embed_model(tmp_path / "model.gguf")
    default = LocalRuntimeState(LocalRuntimeConfig()).apply(
        model, WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP
    )
    explicit = LocalRuntimeState(LocalRuntimeConfig(llama_cpp=LlamaCppConfig(parallel=3))).apply(
        model, WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP
    )

    assert default.runtime_fingerprint != explicit.runtime_fingerprint
    assert default.runtime.parallel == QWEN3_VL_EMBED_LLAMA_CPP.parallel == 1
    assert explicit.runtime.parallel == 3
    assert explicit.runtime_source == "explicit"


def test_resolved_plans_do_not_leak_between_models(tmp_path: Path) -> None:
    first = _embed_model(tmp_path / "first.gguf", name="embed:first")
    second_path = _model_file(tmp_path / "second.gguf")
    second_path.write_bytes(second_path.read_bytes() + b"distinct-model")
    second = replace(first, name="embed:second", gguf_path=second_path)
    state = LocalRuntimeState(LocalRuntimeConfig())

    first_resolved = state.apply(first, WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP)
    second_resolved = state.apply(second, WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP)

    # Compare against an independent plan under the same machine/environment
    # policy; an explicit process-wide GPU opt-out legitimately resolves to CPU.
    independent = LocalRuntimeState(LocalRuntimeConfig()).apply(
        second, WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP
    )
    assert second_resolved.runtime == independent.runtime
    assert second_resolved.runtime_source == "profiled"
    assert second_resolved.runtime_fingerprint != first_resolved.runtime_fingerprint

    def resident(fingerprint: str | None, parallel: int, source: str) -> dict[str, Any]:
        return {
            "effective": {"parallel": parallel},
            "concurrency": parallel,
            "source": source,
            "fingerprint": fingerprint,
        }

    status = state.status(
        {
            WorkloadId.EMBED: [
                resident(first_resolved.runtime_fingerprint, 1, "profiled"),
                resident(second_resolved.runtime_fingerprint, 1, "profiled"),
            ]
        }
    )["functions"]["embed"]
    assert status["state"] == "multiple_residents"
    assert status["effective"] is None
    target = status["targets"][WorkloadId.EMBED.value]
    assert target["fingerprint"] is None
    assert len(target["instances"]) == 2


def test_effective_llama_status_preserves_selected_source(tmp_path: Path) -> None:
    model = _embed_model(tmp_path / "model.gguf")
    state = LocalRuntimeState(LocalRuntimeConfig())
    selected = state.apply(model, WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP)
    assert selected.runtime_fingerprint is not None
    resident = {
        "effective": selected.runtime.requested(),
        "concurrency": selected.runtime.parallel,
        "source": "profiled",
        "fingerprint": selected.runtime_fingerprint,
    }

    status = state.status({WorkloadId.EMBED: [resident]})["functions"]["embed"]
    target = status["targets"][WorkloadId.EMBED.value]

    assert status["source"] == "profiled"
    assert "fallback_reason" not in status
    assert "fallback_candidates" not in target
    assert target["source"] == "profiled"
    assert target["instances"][0]["source"] == "profiled"


def test_profiled_plan_explains_deterministic_selection(tmp_path: Path) -> None:
    model = _embed_model(tmp_path / "model.gguf")
    state = LocalRuntimeState(LocalRuntimeConfig())

    state.apply(model, WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP)
    explanation = state.plan(WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP).explanation

    assert explanation["selection_reason"] == "measured_conservative_profile"
    assert explanation["profile"] == "measured_conservative_baseline"
    assert explanation["hardware"]["identity"] == state.hardware.identity
    assert not any("calibrat" in key or "candidate" in key for key in explanation)


def test_hardware_fingerprint_is_exact_but_status_does_not_expose_host_id() -> None:
    base = HardwareProfile(
        platform="linux",
        os_release="6.8.0",
        machine="x86_64",
        hardware_model=None,
        processor="Example CPU",
        ram_bytes=64 * (1 << 30),
        available_ram_bytes=48 * (1 << 30),
        accelerator="cuda",
        accelerator_devices=("Example GPU",),
        cpu_count=32,
        host_signature="private-host-a",
    )

    assert replace(base, available_ram_bytes=8 * (1 << 30)).identity == base.identity
    assert replace(base, processor="Different CPU").identity != base.identity
    assert replace(base, accelerator_devices=("Different GPU",)).identity != base.identity
    assert replace(base, accelerator_backend_version="555.42").identity != base.identity
    assert replace(base, host_signature="private-host-b").identity != base.identity
    assert "host_signature" not in base.status()


def test_shared_multimodal_resident_fingerprint_is_load_order_independent(
    tmp_path: Path,
) -> None:
    main = _model_file(tmp_path / "main.gguf")
    projector = _model_file(tmp_path / "projector.gguf")
    text = LlmModel(
        name="embed",
        gguf_path=main,
        runtime=QWEN3_VL_EMBED_LLAMA_CPP,
        contract=LlamaModelContract(embedding=True),
        runtime_identity="projector:fixed-identity",
    )
    vision = LlmModel(
        name="embed",
        gguf_path=main,
        runtime=QWEN3_VL_EMBED_LLAMA_CPP,
        contract=LlamaModelContract(embedding=True, mmproj=projector),
        runtime_identity="projector:fixed-identity",
    )
    text_state = LocalRuntimeState(LocalRuntimeConfig())
    vision_state = LocalRuntimeState(LocalRuntimeConfig())

    text_state.apply(text, WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP)
    vision_state.apply(vision, WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP)

    assert (
        text_state.plan(WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP).fingerprint
        == vision_state.plan(WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP).fingerprint
    )
