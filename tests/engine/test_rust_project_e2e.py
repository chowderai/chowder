"""Real Boolean-model projection: plan selection, answers and envelope provenance.

Enable with CHOWDER_TEST_INFER_BOOLEAN_MODEL=1 and the configured Boolean GGUF.
"""

from __future__ import annotations

import os

import chowder
import pyarrow as pa
import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("CHOWDER_TEST_INFER_BOOLEAN_MODEL"),
    reason=(
        "set CHOWDER_TEST_INFER_BOOLEAN_MODEL=1 to spawn a real llama-server on the boolean GGUF"
    ),
)

_DOCS = pa.table(
    {
        "content": [
            "The dog chased the ball across the green park.",
            "The quarterly earnings report showed rising profits.",
            "A flock of birds flew south as the winter approached.",
            "The compiler emitted three warnings during the build.",
        ],
        "page": [0, 1, 2, 3],
    }
)
_QUESTION = "Is this text about animals?"
_EXPECTED_TRUE_PAGES = {0, 2}


def _register(engine: chowder.Engine, name: str, table: pa.Table) -> None:
    from chowder._native import PyGenProvider

    def factory(hints) -> object:
        columns = hints.columns
        for b in table.to_batches():
            yield b if columns is None else b.select(columns)

    engine._session.register_table(name, PyGenProvider(table.schema, factory))


def test_select_infer_runs_through_rust_projection() -> None:
    query = f"SELECT page, infer(content, '{_QUESTION}', BOOL) AS env FROM docs ORDER BY page"
    with chowder.Engine() as engine:
        _register(engine, "docs", _DOCS)

        plan = engine._session.physical_plan_string(query)
        assert "AiProjectExec" in plan, f"projection rule did not fire:\n{plan}"

        out = engine.sql(query).to_arrow_table()
        env = out.column("env").to_pylist()

    pages = out.column("page").to_pylist()
    true_pages = {p for p, e in zip(pages, env, strict=True) if e["output"] is True}
    assert true_pages == _EXPECTED_TRUE_PAGES, f"got {true_pages}, env={env}"

    for e in env:
        assert e["model"], f"missing model provenance: {e}"
        assert len(e["model_id"]) == 12, f"missing compact model_id: {e}"
        assert e["input_tokens"] is not None and e["input_tokens"] > 0, (
            f"missing input token usage: {e}"
        )
