"""Real-model acceptance test for Qwen3-VL text + image embeddings.

Gated because the managed GGUF pair is roughly 2 GB and the test starts llama-server.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import chowder
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_QWEN3_VL_EMBED") != "1",
    reason="set CHOWDER_TEST_QWEN3_VL_EMBED=1 to download and run the Qwen3-VL GGUF pair",
)


def test_real_qwen3_vl_text_image_space_and_retrieval(tmp_path: Path) -> None:
    from PIL import Image, ImageDraw

    for name, shape in (("circle", "circle"), ("square", "square")):
        image = Image.new("RGB", (224, 224), "white")
        draw = ImageDraw.Draw(image)
        if shape == "circle":
            draw.ellipse((36, 36, 188, 188), fill="red")
        else:
            draw.rectangle((36, 36, 188, 188), fill="blue")
        image.save(tmp_path / f"{name}.png")

    with chowder.Engine() as engine:
        # Exercise the production lifecycle: a text-only query starts the responsive 2048 ubatch
        # resident, then the first image query upgrades that same logical model to its projector
        # without increasing the physical micro-batch (the desktop-memory regression guard).
        text_only = (
            engine.sql("SELECT embed('a red circle') AS embedding").to_arrow_table().to_pylist()
        )
        assert text_only[0]["embedding"]["error"] is None
        embeddings = (
            engine.sql(
                "SELECT source, embed(image) AS image_embedding, "
                "embed('a red circle') AS text_embedding "
                f"FROM read_images('{tmp_path}/*.png') ORDER BY source"
            )
            .to_arrow_table()
            .to_pylist()
        )
        ranked = (
            engine.sql(
                "SELECT source, "
                "sim(embed(image).output, embed('a red circle').output) AS score "
                f"FROM read_images('{tmp_path}/*.png') ORDER BY score DESC"
            )
            .to_arrow_table()
            .to_pylist()
        )

    assert len(embeddings) == 2
    for row in embeddings:
        image_env = row["image_embedding"]
        text_env = row["text_embedding"]
        assert image_env["error"] is None and text_env["error"] is None
        assert image_env["model"] == text_env["model"]
        assert image_env["model_id"] != text_env["model_id"]
        assert len(image_env["output"]) == len(text_env["output"]) > 0
        assert math.isclose(sum(x * x for x in image_env["output"]), 1.0, abs_tol=1e-3)
        assert math.isclose(sum(x * x for x in text_env["output"]), 1.0, abs_tol=1e-3)
    assert Path(ranked[0]["source"]).name == "circle.png", ranked
