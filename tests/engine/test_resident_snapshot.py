"""A resident model's file-derived values are captured at its cold load and used by every query on
it; a file changed on disk takes effect only at the next cold load (review of #356)."""

from __future__ import annotations

import os
from pathlib import Path

from tests._gguf import write_minimal_gguf
from tests.engine._mock_inference import (
    _isolated_result_cache,
    _native_model_mock_env,
    _StubBackedServer,
)


def test_a_warm_embed_model_keeps_the_dimension_of_its_cold_load(tmp_path: Path):
    """Planning a query on a warm embed model must use the width the resident was loaded with.
    Rereading the file would declare the replaced GGUF's width while the resident server still
    returns the old one, failing every row."""
    import chowder

    gguf = tmp_path / "embed.gguf"
    write_minimal_gguf(gguf, embedding_length=1024)
    server = _StubBackedServer(embed=lambda text: [1.0] * 1024)
    server.start()
    try:
        with _native_model_mock_env(server.url), _isolated_result_cache():
            os.environ["CHOWDER_TEST_EMBED_MAIN_FILE"] = str(gguf)
            engine = chowder.Engine()
            try:
                first = engine.sql("SELECT embed('alpha') AS v").to_arrow_table().to_pylist()
                assert first[0]["v"]["error"] is None
                assert len(first[0]["v"]["output"]) == 1024

                # Replace the file while the 1024-wide model stays resident.
                write_minimal_gguf(gguf, embedding_length=2048)
                second = engine.sql("SELECT embed('beta') AS v").to_arrow_table().to_pylist()
                assert second[0]["v"]["error"] is None, second[0]["v"]["error"]
                assert len(second[0]["v"]["output"]) == 1024
            finally:
                engine.close()
    finally:
        server.stop()


def test_a_vision_first_resident_carries_its_snapshot_to_text_planning(tmp_path: Path):
    """An image call may load the shared resident first; the width captured by that load is what a
    later text call plans with, and a non-resident selector reads nothing captured."""
    from chowder.engine._engine import _embed_pin_factory
    from chowder.llm.model_spec import LlamaModelContract, LlmModel, ModelProvenanceResolver
    from chowder.llm.models.embed import embedding_dimension

    gguf = tmp_path / "embed.gguf"
    write_minimal_gguf(gguf, embedding_length=1024)
    projector = tmp_path / "mmproj.gguf"
    write_minimal_gguf(projector)
    resident: set[str] = set()

    class _Lease:
        def release(self) -> None:
            pass

    class _Host:
        def pin(self, name: str, fn, vision: bool = False) -> tuple:
            if name not in resident:
                fn()
                resident.add(name)
            return ("http://127.0.0.1:1", _Lease(), 4)

        def resident_satisfies(self, name: str, vision: bool = False) -> bool:
            return name in resident

    def model_fn(alias: str | None = None, vision: bool = False) -> LlmModel:
        contract = LlamaModelContract(mmproj=projector if vision else None)
        return LlmModel(name="embed", gguf_path=gguf, contract=contract)

    pin = _embed_pin_factory(
        _Host(), model_fn, ModelProvenanceResolver(model_fn, companion=embedding_dimension)
    )
    assert pin.resident_companion() is None, "nothing resident: the caller reads the file"
    pin(vision=True)
    write_minimal_gguf(gguf, embedding_length=2048)
    assert pin.resident_companion() == 1024
    resident.clear()
    assert pin.resident_companion() is None
