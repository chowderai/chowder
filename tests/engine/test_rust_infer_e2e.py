"""Real-model structured and visual inference through the native projection operator.

Check grammar-constrained types, envelope provenance/timings, null handling and image
arrival at the projector. Exact generative Boolean answer quality is not a software
invariant. Enable with CHOWDER_TEST_INFER_MODEL=1 and the configured model artifacts.
"""

from __future__ import annotations

import os

import chowder
import pyarrow as pa
import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("CHOWDER_TEST_INFER_MODEL"),
    reason="set CHOWDER_TEST_INFER_MODEL=1 to spawn a real llama-server on the infer GGUF",
)

_DOCS = pa.table(
    {
        "content": [
            "Acme Corp reported revenue of 42 million dollars in the third quarter.",
            "Globex Industries posted revenue of 7 million dollars for the same period.",
            None,
        ],
        "row": [0, 1, 2],
    }
)
# Keep every leaf's constrained language finite. A free-form VARCHAR is allowed to emit an
# arbitrarily long JSON string, so a tiny real model can legally repeat text until the generation
# ceiling even while llama.cpp's grammar is working correctly. The enum still lowers to Chowder's
# VARCHAR output type, while its two permitted values make this a deterministic grammar test. INT
# is likewise bounded to its canonical 32-bit range by the inference type contract.
_SCHEMA = "STRUCT<company ENUM('Acme Corp', 'Globex Industries'), revenue_millions INT>"


def _server_log(engine: chowder.Engine) -> str:
    """The resident llama-servers' recent stderr: per-request slot assignment and prompt-cache
    reuse, so a failure that never reproduces on demand still carries its evidence."""
    host = engine._host
    sections = [
        f"--- llama-server {name!r} stderr tail ---\n" + "".join(host._stderr_tail(name))[-8000:]
        for name in host.resident_models()
    ]
    return "\n".join(sections) or "(no resident llama-server)"


def _register(engine: chowder.Engine, name: str, table: pa.Table) -> None:
    from chowder._native import PyGenProvider

    def factory(hints) -> object:
        columns = hints.columns
        for b in table.to_batches():
            yield b if columns is None else b.select(columns)

    engine._session.register_table(name, PyGenProvider(table.schema, factory))


def test_infer_constrained_decoding_conforms_to_the_declared_struct() -> None:
    query = (
        "SELECT row, infer(content, 'Extract the company exactly as written and its revenue in "
        "millions.', "
        f"{_SCHEMA}) AS env FROM docs ORDER BY row"
    )
    with chowder.Engine() as engine:
        _register(engine, "docs", _DOCS)

        plan = engine._session.physical_plan_string(query)
        assert "AiProjectExec" in plan, f"projection rule did not fire:\n{plan}"

        out = engine.sql(query).to_arrow_table()
        # This assertion failed twice on CI with bit-identical wrong output for row 0 (row 1's
        # company, near-zero confidence) and never reproduced in ~1,000 local, CI and stress runs.
        # Keep the server's own record of how the two concurrent requests were scheduled.
        server_log = _server_log(engine)

    env_type = out.schema.field("env").type
    output_type = env_type.field("output").type
    assert [output_type.field(i).name for i in range(output_type.num_fields)] == [
        "company",
        "revenue_millions",
    ], f"declared struct not honored: {output_type}"

    env = out.column("env").to_pylist()
    inferred, null_row = env[:2], env[2]

    for e in inferred:
        assert e["error"] is None, f"unexpected per-row error: {e['error']}"
        assert e["output"] is not None, f"no output: {e}"
        assert set(e["output"]) == {"company", "revenue_millions"}, e["output"]
        rev = e["output"]["revenue_millions"]
        assert rev is None or isinstance(rev, int), f"INT field decoded as {type(rev)}: {rev}"
        assert e["error"] is None, f"real token scoring failed: {e}"
        assert e["confidence"] is not None, f"real token scoring returned no confidence: {e}"
        assert set(e["confidence"]) == {"company", "revenue_millions"}
        assert all(
            isinstance(score, float) and 0.0 < score <= 1.0 for score in e["confidence"].values()
        ), e["confidence"]

    # Both values are stated plainly in the documents, so a working extraction finds them. These
    # are assertions a stub server cannot make meaningfully. Constraining the company to the two
    # source values also ensures the grammar has no unbounded string leaf that can consume the
    # generation budget without completing the object.
    companies = [e["output"]["company"] for e in inferred]
    revenues = [e["output"]["revenue_millions"] for e in inferred]
    assert companies == ["Acme Corp", "Globex Industries"], (
        f"extraction wrong: {companies} (env={inferred})\n{server_log}"
    )
    assert revenues == [42, 7], f"extraction wrong: {revenues} (env={inferred})\n{server_log}"

    for e in inferred:
        assert e["model"], f"no model provenance: {e}"
        assert e["input_ms"] is not None and e["output_ms"] is not None, e

    assert null_row["output"] is None and null_row["error"] is None, null_row


def test_vlm_infer_reads_a_real_image() -> None:
    """The VLM face against a real projector: ``infer(image, …)`` over an actual encoded image.

    The existing image-infer tests are hermetic — they pass unopenable placeholder bytes to a mock
    that ignores content, so they prove the plumbing (signature → vision detection → pin → content
    build) but never that a model SAW the image. This uses a real PNG with one unmistakable property
    and asserts the model reports it through both a structured schema and root-Boolean constrained
    decoding, which are the parts only a real projector can answer.

    Skipped when the projector isn't cached: it is a separate artifact from the infer GGUF.
    """
    import io

    pytest.importorskip("PIL", reason="Pillow is needed to synthesize the test image")
    from chowder.llm.models.infer import infer_model
    from PIL import Image, ImageDraw

    # Opt-in projector resolution errors must fail the test; skip only an absent projector.
    mmproj = infer_model(vision=True).contract.mmproj
    if not mmproj or not os.path.exists(mmproj):
        pytest.skip("vision projector not cached (pre-fetch model.infer.projector)")

    buf = io.BytesIO()
    image = Image.new("RGB", (256, 256), "white")
    ImageDraw.Draw(image).ellipse((32, 32, 224, 224), fill=(220, 20, 20))
    image.save(buf, format="PNG")
    img_table = pa.table(
        {
            "image": pa.array([b"not-an-image", buf.getvalue()], type=pa.large_binary()),
            "row": [0, 1],
        }
    )
    query = (
        "SELECT row, infer(image, 'What color is the large circle in this image?', "
        "'STRUCT<color VARCHAR>') AS env FROM pics ORDER BY row"
    )
    bool_query = (
        "SELECT "
        "infer(image, 'Does this image contain a red circle?', BOOL) AS red, "
        "infer(image, 'Does this image contain an elephant?', BOOL) AS elephant "
        "FROM pics WHERE row = 1"
    )
    with chowder.Engine() as engine:
        _register(engine, "pics", img_table)

        plan = engine._session.physical_plan_string(query)
        assert "AiProjectExec" in plan, f"projection rule did not fire for an image infer:\n{plan}"

        envs = engine.sql(query).to_arrow_table().column("env").to_pylist()
        bool_plan = engine._session.physical_plan_string(bool_query)
        assert "AiProjectExec" in bool_plan, (
            f"projection rule did not fire for image BOOL inference:\n{bool_plan}"
        )
        bools = engine.sql(bool_query).to_arrow_table().to_pylist()[0]

    invalid, env = envs
    assert invalid["output"] is None, invalid
    assert "Failed to load image or audio file" in invalid["error"], invalid
    assert env["error"] is None, f"per-row error on the VLM path: {env['error']}"
    assert env["output"] is not None and "color" in env["output"], env
    assert env["confidence"] is not None and 0.0 < env["confidence"]["color"] <= 1.0, env
    color = (env["output"]["color"] or "").lower()
    assert "red" in color, f"the model did not see the red circle (got {color!r}) — env={env}"

    red = bools["red"]
    elephant = bools["elephant"]
    assert red["error"] is None and elephant["error"] is None, bools
    for answer in (red, elephant):
        assert isinstance(answer["output"], bool), answer
        assert answer["confidence"] is not None, answer
        assert answer["error"] is None, answer
