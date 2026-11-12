"""End-to-end: exotic filter predicate shapes route through the unified Rust conveyor.

The conveyor used to hand anything beyond a single canonical `infer(c,'q', BOOL)['output']` to the
Python UDF — negation, comparisons, multiple AI conjuncts. The unified rule now rewrites the
canonical
`infer` calls exercised here in the predicate to an envelope column and evaluates the rest (`NOT`,
`= true`,
`AND`) via `PhysicalExpr` over the augmented row, so these shapes run GIL-free in Rust; unsupported
shapes can decline to stock
FilterExec with the native scalar UDF. Each case
asserts the operator fired and the result is correct. (Inference is the Rust transport in every
position — there is no Python UDF predicate to fall back to.)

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

# Deliberately explicit labels: this is a Rust predicate-routing test, not a benchmark of whether a
# small generative classifier infers that wolves and fish are animals from indirect prose.
_DOCS = pa.table(
    {
        "content": [
            "This text is about animals, specifically a pack of grey wolves. "
            "It is not about money.",
            "This text is about money and finance: quarterly revenue and profit. No animals.",
            "This text is about animals, specifically a school of silver fish. "
            "It is not financial.",
            "This text is about money and finance: an annual budget and dividend. No animals.",
        ],
        "page": [0, 1, 2, 3],
    }
)
_ANIMAL = "Is this text about animals?"
_MONEY = "Is this text about money or finance?"


def _register(engine: chowder.Engine) -> None:
    from chowder._native import PyGenProvider

    def factory(hints) -> object:
        columns = hints.columns
        for b in _DOCS.to_batches():
            yield b if columns is None else b.select(columns)

    engine._session.register_table("docs", PyGenProvider(_DOCS.schema, factory))


def _run(query: str) -> set[int]:
    """Run ``query`` → the result pages. Asserts the conveyor operator fired (so the predicate runs
    GIL-free on the Rust transport)."""
    with chowder.Engine() as engine:
        _register(engine)
        assert "AiFilterExec" in engine._session.physical_plan_string(query)
        out = engine.sql(query).to_arrow_table()
    return set(out.column("page").to_pylist())


def test_negation_runs_in_rust() -> None:
    pages = _run(f"SELECT page FROM docs WHERE NOT infer(content, '{_ANIMAL}', BOOL)['output']")
    assert pages == {1, 3}, pages


def test_comparison_runs_in_rust() -> None:
    pages = _run(f"SELECT page FROM docs WHERE infer(content, '{_ANIMAL}', BOOL)['output'] = true")
    assert pages == {0, 2}, pages


def test_multiple_ai_conjuncts_run_in_rust() -> None:
    pages = _run(
        f"SELECT page FROM docs WHERE infer(content, '{_ANIMAL}', BOOL)['output'] "
        f"AND NOT infer(content, '{_MONEY}', BOOL)['output']"
    )
    assert pages == {0, 2}, pages
