"""End-to-end: the AI conveyor's Rust-native inference transport.

A real ``chowder.Engine()`` (real typed route-registry/runtime pinning) runs
``WHERE infer(content, 'q', BOOL)['output']`` over a synthetic docs table. Two things must hold:

1. **Correctness** — the matched rows are exactly the documents the question is true of.
2. **The conveyor operator fired** — the plan rewrites the WHERE into ``AiFilterExec``, so
   the per-row inference runs GIL-free through the Rust transport (reqwest on tokio), pinning the
   model through its typed route runtime. Inference is the Rust transport in EVERY position — there
   is no Python
   UDF predicate to fall back to (the one-path capstone removed it).

Gated: spawns a real llama-server on the boolean GGUF (needs the model + HF_TOKEN). Run with
``CHOWDER_TEST_INFER_BOOLEAN_MODEL=1``.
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

# Unambiguous documents so a temp-0 model verdict is deterministic: rows 0 + 2 are about animals,
# rows 1 + 3 are not. (Indexed by ``page`` so the assertion is order-independent.)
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
_EXPECTED_PAGES = {0, 2}


def _register(engine: chowder.Engine, name: str, table: pa.Table) -> None:
    from chowder._native import PyGenProvider

    def factory(hints) -> object:
        columns = hints.columns
        for b in table.to_batches():
            yield b if columns is None else b.select(columns)

    engine._session.register_table(name, PyGenProvider(table.schema, factory))


def test_where_infer_runs_through_rust_transport() -> None:
    with chowder.Engine() as engine:
        _register(engine, "docs", _DOCS)

        query = (
            f"SELECT content, page FROM docs WHERE infer(content, '{_QUESTION}', BOOL)['output']"
        )
        res = engine.sql(query)
        assert "AiFilterExec" in res.explain()
        out = res.to_arrow_table()

        assert set(out.column("page").to_pylist()) == _EXPECTED_PAGES
