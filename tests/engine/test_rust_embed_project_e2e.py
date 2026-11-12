"""End-to-end: SELECT embed(content) runs through the Rust projection.

The function-agnostic `AiProjectExec` dispatches an `embed` call to the Rust embed transport just
like `infer` — appends a vector envelope column GIL-free. Verifies the rule fires, the vectors are
the right dim + unit-norm (normalized), and a null input yields a null vector. (Inference is the
Rust transport in every position — there is no Python `embed` UDF.)

Gated: spawns a real llama-server on the managed Qwen3-VL GGUF.
"""

from __future__ import annotations

import math
import os

import chowder
import pyarrow as pa
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_QWEN3_VL_EMBED") != "1",
    reason="set CHOWDER_TEST_QWEN3_VL_EMBED=1 to run the managed Qwen3-VL GGUF",
)

_DOCS = pa.table(
    {
        "content": ["the cat sat on the mat", "quarterly revenue grew", None],
        "page": [0, 1, 2],
    }
)
_DIM = 2048


def test_select_embed_runs_through_rust_projection_not_the_udf() -> None:
    query = "SELECT page, embed(content)['output'] AS v FROM docs ORDER BY page"
    with chowder.Engine() as engine:
        from chowder._native import PyGenProvider

        def factory(hints) -> object:
            columns = hints.columns
            for b in _DOCS.to_batches():
                yield b if columns is None else b.select(columns)

        engine._session.register_table("docs", PyGenProvider(_DOCS.schema, factory))

        assert "AiProjectExec" in engine._session.physical_plan_string(query)
        out = engine.sql(query).to_arrow_table()

    vectors = dict(zip(out.column("page").to_pylist(), out.column("v").to_pylist(), strict=True))
    for page in (0, 1):
        v = vectors[page]
        assert v is not None and len(v) == _DIM, f"page {page}: bad vector"
        assert abs(math.sqrt(sum(x * x for x in v)) - 1.0) < 1e-4, f"page {page} not unit-norm"
    assert vectors[2] is None, "null content should yield a null vector"
