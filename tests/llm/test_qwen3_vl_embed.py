"""Qwen3-VL embedding model/configuration contract (hermetic)."""

from __future__ import annotations

from pathlib import Path

import chowder
import pytest
from chowder.llm.models import artifacts
from chowder.llm.models.embed import (
    QWEN3_VL_EMBED_LLAMA_CPP,
    QWEN3_VL_MIN_LLAMA_BUILD,
    embed_model,
    resolve_embed_dim,
)

from tests._gguf import write_minimal_gguf


def _qwen_artifacts(monkeypatch: pytest.MonkeyPatch, tmp_path, *, dim: int = 2048):
    model = tmp_path / "Qwen3-VL-Embedding-2B-Q4_K_M.gguf"
    projector = tmp_path / "mmproj-Qwen3-VL-Embedding-2B-F16.gguf"
    write_minimal_gguf(model, embedding_length=dim)
    projector.write_bytes(b"projector")
    monkeypatch.setenv("CHOWDER_TEST_EMBED_MAIN_FILE", str(model))
    monkeypatch.setenv("CHOWDER_TEST_EMBED_MMPROJ_FILE", str(projector))
    return model, projector


def test_embed_dimension_refreshes_when_same_path_is_replaced(monkeypatch, tmp_path) -> None:
    model, _projector = _qwen_artifacts(monkeypatch, tmp_path, dim=2048)
    assert resolve_embed_dim() == 2048
    replacement = tmp_path / "replacement.gguf"
    write_minimal_gguf(replacement, embedding_length=1024)
    replacement.replace(model)
    assert resolve_embed_dim() == 1024


def test_qwen3_vl_default_text_and_image_share_main_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    model, projector = _qwen_artifacts(monkeypatch, tmp_path)

    text = embed_model()
    image = embed_model(vision=True)

    assert text.gguf_path == image.gguf_path == model
    assert text.runtime == QWEN3_VL_EMBED_LLAMA_CPP
    assert text.contract.mmproj is None
    assert text.runtime.ctx_size == 12_288
    assert text.runtime.ubatch_size == 2048
    assert image.contract.mmproj == projector
    assert image.contract.embedding is True
    assert image.runtime.parallel == 1
    assert image.runtime.kv_unified is None
    assert image.runtime.ctx_size == 12_288
    assert image.runtime.ubatch_size == 2048
    assert text.runtime.flash_attn == image.runtime.flash_attn == "on"
    assert image.contract.min_llama_build == QWEN3_VL_MIN_LLAMA_BUILD == 10_360
    assert image.contract.pooling == "last"
    assert resolve_embed_dim() == 2048


@pytest.mark.parametrize(
    ("present", "missing"),
    [
        ("CHOWDER_TEST_EMBED_MAIN_FILE", "CHOWDER_TEST_EMBED_MMPROJ_FILE"),
        ("CHOWDER_TEST_EMBED_MMPROJ_FILE", "CHOWDER_TEST_EMBED_MAIN_FILE"),
    ],
)
def test_the_embed_test_seam_must_be_paired(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, present: str, missing: str
) -> None:
    monkeypatch.setenv(present, str(tmp_path / "only-one.gguf"))
    monkeypatch.delenv(missing, raising=False)
    with pytest.raises(ValueError, match="one compatibility unit"):
        embed_model()


def test_embed_config_defaults_to_unified_space() -> None:
    assert chowder.EmbedConfig().normalize is True


def test_managed_server_defaults_enforce_supported_build_and_leave_kv_layout_unset() -> None:
    from chowder.llm.model_spec import LLAMA_SERVER_MIN_BUILD, MANAGED_LLAMA_CPP_DEFAULTS
    from chowder.llm.models.boolean import BOOLEAN_CONTRACT, BOOLEAN_LLAMA_CPP
    from chowder.llm.models.embed import QWEN3_VL_EMBED_CONTRACT
    from chowder.llm.models.infer import INFER_CONTRACT, INFER_LLAMA_CPP

    assert LLAMA_SERVER_MIN_BUILD == 10_360
    # Unset, not True: Chowder inherits the pinned build's KV layout rather than pinning one.
    # Upstream's default moved to split in ggml-org/llama.cpp#14363 and neither layout wins on
    # every corpus, so a pin here would silently override a build-level decision.
    assert MANAGED_LLAMA_CPP_DEFAULTS.kv_unified is None
    for contract in (BOOLEAN_CONTRACT, INFER_CONTRACT, QWEN3_VL_EMBED_CONTRACT):
        assert contract.min_llama_build == LLAMA_SERVER_MIN_BUILD
    for runtime in (BOOLEAN_LLAMA_CPP, INFER_LLAMA_CPP, QWEN3_VL_EMBED_LLAMA_CPP):
        assert runtime.kv_unified is None


def test_native_embed_batch_observes_cancellation_between_windows() -> None:
    from chowder._native import AiServingRuntime, embed_batch

    from tests.engine._mock_inference import MockInference

    mock = MockInference()
    mock.start()
    checks = 0

    def cancelled() -> bool:
        nonlocal checks
        checks += 1
        return checks > 1

    try:
        with pytest.raises(InterruptedError, match="cancelled"):
            embed_batch(
                mock.url,
                ["first", "second", "third"],
                True,
                "qwen3-vl-chat-v1",
                concurrency=1,
                cancel_check=cancelled,
                runtime=AiServingRuntime(max_inflight=1),
            )
        assert checks == 2, "the callback must run again after the first transport window"
    finally:
        mock.stop()


def test_conversion_pipeline_locks_toolchain_and_enforces_published_hashes() -> None:
    root = Path(__file__).resolve().parents[2]
    script = (root / "tools/convert_qwen3_vl_embedding.sh").read_text()
    checksums = {
        line.split()[0]
        for line in (root / "tools/model-provenance/qwen3-vl-embedding-2b/SHA256SUMS")
        .read_text()
        .splitlines()
    }
    lock_lines = [
        line
        for line in (root / "tools/requirements-qwen3-vl-convert.lock").read_text().splitlines()
        if line and not line.startswith("#")
    ]

    assert checksums <= set(script.split('"'))
    assert {
        artifacts.managed_sha256(artifacts.EMBED_MAIN),
        artifacts.managed_sha256(artifacts.EMBED_PROJECTOR),
    } == checksums
    assert 'quantizer="${LLAMA_DIR}/build/bin/llama-quantize"' in script
    assert "LLAMA_QUANTIZE" not in script
    assert "-DGGML_NATIVE=OFF" in script
    assert "-DGGML_METAL=OFF" in script
    assert "-DGGML_BLAS=OFF" in script
    assert script.count("verify_artifact ") == 2
    assert lock_lines and all("==" in requirement for requirement in lock_lines)
