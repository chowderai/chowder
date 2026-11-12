"""End-to-end: a per-row question COLUMN routes through the Rust transport (shape-gen).

``infer(content, q_col, BOOL)`` — where the question is a per-row column, not a literal (the
question-matrix shape) — is first-class. With a real model host both the filter and projection
operators resolve the question per row and run the Rust transport. Verifies the rule fires and the
classifications are correct. (Inference is the Rust transport in every position — no Python UDF.)

Gated: spawns a real llama-server on the Boolean GGUF. Run with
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

# Rows 0/2 ask about animals and rows 1/3 about finance; the checked-in documents
# produce True, True, False, True (row 3 is also financial text).
_DOCS = pa.table(
    {
        "content": [
            "A pack of wolves crossed the snowy ridge.",
            "Operating margins widened on lower costs.",
            "The orchestra tuned before the symphony.",
            "Revenue and EBITDA both beat guidance.",
        ],
        "q": [
            "Is this about animals?",
            "Is this about finance?",
            "Is this about animals?",
            "Is this about finance?",
        ],
        "page": [0, 1, 2, 3],
    }
)
_EXPECTED = {0: True, 1: True, 2: False, 3: True}


def _register(engine: chowder.Engine, name: str, table: pa.Table) -> None:
    from chowder._native import PyGenProvider

    def factory(hints) -> object:
        columns = hints.columns
        for b in table.to_batches():
            yield b if columns is None else b.select(columns)

    engine._session.register_table(name, PyGenProvider(table.schema, factory))


def test_per_row_question_projection_uses_rust() -> None:
    query = "SELECT page, infer(content, q, BOOL)['output'] AS hit FROM docs ORDER BY page"
    with chowder.Engine() as engine:
        _register(engine, "docs", _DOCS)
        assert "AiProjectExec" in engine._session.physical_plan_string(query)
        out = engine.sql(query).to_arrow_table()
    got = dict(zip(out.column("page").to_pylist(), out.column("hit").to_pylist(), strict=True))
    assert got == _EXPECTED, got


def test_per_row_question_filter_uses_rust() -> None:
    query = "SELECT page FROM docs WHERE infer(content, q, BOOL)['output'] ORDER BY page"
    with chowder.Engine() as engine:
        _register(engine, "docs", _DOCS)
        assert "AiFilterExec" in engine._session.physical_plan_string(query)
        out = engine.sql(query).to_arrow_table()
    expected_pages = {p for p, hit in _EXPECTED.items() if hit}
    assert set(out.column("page").to_pylist()) == expected_pages
