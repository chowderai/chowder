"""Hermetic end-to-end coverage for the unified text + image embed route."""

from __future__ import annotations

import base64
import math
from typing import Any

import chowder
import pyarrow as pa
import pytest

from tests.engine._mock_inference import _NATIVE_DIM, _StubBackedServer, mock_backed_by


def test_qwen3_vl_embed_unifies_text_and_image_through_one_served_space() -> None:
    image = b"\x89PNG\r\n\x1a\nprototype-image"
    seen: list[str] = []

    def unified_embed(value: str) -> list[float]:
        seen.append(value)
        vector = [0.0] * 1024
        # The test server represents a shared semantic space: the query text and its matching image
        # resolve to the same direction. The wire assertion below proves the image did not go
        # through a modality-specific fallback.
        vector[0] = 1.0
        return vector

    with mock_backed_by(embed=unified_embed) as engine:
        engine._session.register_memtable(  # type: ignore[attr-defined]
            "pics", pa.table({"image": pa.array([image], type=pa.large_binary())})
        )
        standalone_text = (
            engine.sql("SELECT embed('a red circle') AS text_embedding")
            .to_arrow_table()
            .to_pylist()[0]["text_embedding"]
        )
        query = """
            SELECT
              embed('a red circle') AS text_embedding,
              embed(image) AS image_embedding,
              sim(embed('a red circle')['output'], embed(image)['output']) AS similarity
            FROM pics
        """
        assert "AiProjectExec" in engine._session.physical_plan_string(query)  # type: ignore[attr-defined]
        row = engine.sql(query).to_arrow_table().to_pylist()[0]

    text = row["text_embedding"]
    vision = row["image_embedding"]
    assert len(text["output"]) == len(vision["output"]) == 1024
    assert text["model"] == vision["model"]
    # Query shape must not alter text provenance. Image provenance additionally versions the
    # projector because changing it changes only image vectors.
    assert text["model_id"] == standalone_text["model_id"]
    assert text["model_id"] != vision["model_id"]
    assert math.isclose(row["similarity"], 1.0, abs_tol=1e-6)
    prompt_prefix = "<|im_start|>system\nRepresent the user's input.<|im_end|>\n<|im_start|>user\n"
    prompt_suffix = "<|im_end|>\n<|im_start|>assistant\n"
    assert f"{prompt_prefix}a red circle{prompt_suffix}" in seen
    assert ("image:" + base64.b64encode(image).decode()) in seen


def test_unified_space_is_the_engine_default() -> None:
    with mock_backed_by() as engine:
        assert engine._embed_config == chowder.EmbedConfig()  # type: ignore[attr-defined]


def test_llama_invalid_image_embedding_rejection_stays_on_its_row() -> None:
    bad = b"not-an-image"
    good = b"\x89PNG\r\n\x1a\nvalid-enough-for-the-mock"
    bad_base64 = base64.b64encode(bad).decode()

    def reject_bad_image(kind: str, request: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
        if kind == "embed" and bad_base64 in str(request):
            return 400, {
                "error": {
                    "code": 400,
                    "type": "invalid_request_error",
                    "message": "Failed to format input: Failed to load image or audio file",
                }
            }
        return None

    server = _StubBackedServer(reject_request=reject_bad_image)
    with mock_backed_by(server=server) as engine:
        engine._session.register_memtable(  # type: ignore[attr-defined]
            "pics", pa.table({"image": pa.array([bad, good], type=pa.large_binary())})
        )
        envs = (
            engine.sql("SELECT embed(image) AS out FROM pics")
            .to_arrow_table()
            .column("out")
            .to_pylist()
        )

    assert envs[0]["output"] is None
    assert "Failed to load image or audio file" in envs[0]["error"]
    assert envs[1]["error"] is None
    assert len(envs[1]["output"]) == 1024


def test_llama_text_embedding_rejection_stays_on_its_row() -> None:
    rejected_text = "ROW-EXCEEDS-CONTEXT"

    def reject_overlong_text(
        kind: str, request: dict[str, Any]
    ) -> tuple[int, dict[str, Any]] | None:
        if kind == "embed" and rejected_text in str(request):
            return 400, {
                "error": {
                    "code": 400,
                    "type": "exceed_context_size_error",
                    "message": "Request exceeds the available context size",
                }
            }
        return None

    server = _StubBackedServer(reject_request=reject_overlong_text)
    with mock_backed_by(server=server) as engine:
        engine._session.register_memtable(  # type: ignore[attr-defined]
            "docs", pa.table({"content": [rejected_text, "short text"]})
        )
        envs = (
            engine.sql("SELECT embed(content) AS out FROM docs")
            .to_arrow_table()
            .column("out")
            .to_pylist()
        )

    assert envs[0]["output"] is None
    assert "exceeds the available context size" in envs[0]["error"]
    assert envs[1]["error"] is None
    assert len(envs[1]["output"]) == 1024


def test_embed_uses_its_effective_parallel_above_the_managed_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resident launch plan, not the provisional managed route, owns backpressure too."""
    from chowder._native import PyGenProvider

    from tests.engine._mock_inference import _StubBackedServer

    parallel = 8
    monkeypatch.delenv("CHOWDER_AI_PROJECT_BUFFER", raising=False)
    docs = pa.table({"content": [f"distinct {i}" for i in range(parallel * 2)]})
    runtime = chowder.LocalRuntimeConfig(llama_cpp={"parallel": parallel})
    stub = _StubBackedServer(
        embed=lambda _: [0.1] * _NATIVE_DIM,
        hold_until_inflight=parallel + 1,
    )
    with mock_backed_by(server=stub, local_runtime=runtime) as engine:

        def factory(hints) -> object:
            for batch in docs.to_batches():
                yield batch if hints.columns is None else batch.select(hints.columns)

        engine._session.register_table("default_docs", PyGenProvider(docs.schema, factory))
        engine.sql("SELECT embed(content) FROM default_docs").to_arrow_table()

    assert stub.peak_inflight == parallel, (
        f"the resident p{parallel} plan admitted {stub.peak_inflight} concurrent requests"
    )
