"""Integration test: the Rust embed transport (`_native.embed_batch`) produces well-formed
embedding end to end against a real llama-server — it does the HTTP `/v1/embeddings`, reads the raw
vector, and L2-normalizes it, all in Rust.

There is no Python client any more, so we assert the structural guarantees DIRECTLY: the native
width (`resolve_embed_dim()`), finite float32 values, unit L2 norm (the transport normalizes when
asked), and that two related texts are more similar than two unrelated ones. The GPU forward pass
is NOT bit-deterministic (Metal reductions), so we assert structure + direction, not exact values.

Gated: spawns a real llama-server on the managed Qwen3-VL GGUF.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_QWEN3_VL_EMBED") != "1",
    reason="set CHOWDER_TEST_QWEN3_VL_EMBED=1 to run the managed Qwen3-VL GGUF",
)


def test_rust_embed_transport_produces_well_formed_vectors() -> None:
    from chowder import LocalRuntimeConfig
    from chowder._native import AiServingRuntime, LocalModelManager, embed_batch
    from chowder.llm.models import QWEN3_VL_EMBED_LLAMA_CPP
    from chowder.llm.models.embed import embed_model, resolve_embed_dim
    from chowder.llm.runtime_config import LocalRuntimeState
    from chowder.llm.workloads import WorkloadId

    dim = resolve_embed_dim()  # the model's native width, read from the GGUF metadata
    # The direct native-manager seam skips Engine setup, so reproduce production's runtime-plan
    # handoff explicitly. The plan resolves the managed llama-server and freezes its verified path
    # on the model spec that Rust consumes instead of relying on PATH or a process-wide override.
    model = LocalRuntimeState(LocalRuntimeConfig()).apply(
        embed_model(),
        WorkloadId.EMBED,
        QWEN3_VL_EMBED_LLAMA_CPP,
    )
    assert model.server_binary is not None
    manager = LocalModelManager(idle_seconds=0)
    url, lease, concurrency = manager.pin("test:embed-transport", lambda: model)
    assert concurrency == model.runtime.parallel
    runtime = AiServingRuntime(max_inflight=concurrency)
    try:

        def embed(text: str) -> np.ndarray:
            result = embed_batch(
                url, [text], True, "qwen3-vl-chat-v1", concurrency=1, runtime=runtime
            )
            assert result["error"] == [None]
            v = np.asarray(result["vector"][0], dtype=np.float32)
            assert v.shape == (dim,), f"width {v.shape} != ({dim},)"
            assert np.all(np.isfinite(v)), "embedding has non-finite values"
            assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-4, "vector not L2-normalized"
            return v

        finance_a = embed("Quarterly revenue grew on strong product demand.")
        finance_b = embed("Operating margins improved as sales accelerated.")
        unrelated = embed("Photosynthesis converts sunlight into chemical energy.")

        # Unit vectors → cosine is just the dot product. Related texts must sit closer.
        related = float(finance_a @ finance_b)
        far = float(finance_a @ unrelated)
        assert related > far, f"related cosine {related:.3f} not > unrelated {far:.3f}"
    finally:
        lease.release()
        manager.close()
