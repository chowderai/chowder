"""Constant AI calls are computed ONCE, not once per row (``AiProjectExec``).

Each constant AI call (like ``embed('a query')``) is identical for every row.
``AiProjectRule`` deduplicates identical calls into one appended column (structural CSE), and
``AiProjectExec`` now computes a constant column ONCE (a single inference over a dummy 1-row batch)
and fans the result to all rows, instead of one inference per row.

These assert the raw inference count against the mock on a fresh test engine:
a constant ``embed('q')`` over N rows requires one HTTP inference. The headline
reuse — ``embed('q').output AS qe, similarity(qe, v)`` — comes from chowder's sibling-alias sugar
inlining ``qe`` into ``similarity``; DataFusion's CSE can't dedup it (embed is Volatile), but the
rule's per-call dedup plus this compute-once do.
"""

from __future__ import annotations

import pyarrow as pa
from chowder._native import PyGenProvider

from tests.engine._mock_inference import mock_backed_by, qwen_embedding_user_text


def _register(engine: object, name: str, table: pa.Table) -> None:
    def factory(hints) -> object:
        columns = hints.columns
        for batch in table.to_batches():
            yield batch if columns is None else batch.select(columns)

    engine._session.register_table(name, PyGenProvider(table.schema, factory))  # type: ignore[attr-defined]


def _vec_table(n: int) -> pa.Table:
    return pa.table({"v": pa.array([[0.5] * 1024] * n, type=pa.list_(pa.float32(), 1024))})


def test_constant_embed_reused_via_alias_infers_once() -> None:
    """A constant query embedding reused via a sibling alias: ``embed('a query')`` is inferred ONCE
    over N rows (not per row, not twice), and ``similarity`` is correct for every row."""
    calls: list[str] = []

    def embed_fn(text: str) -> list[float]:
        calls.append(qwen_embedding_user_text(text))
        return [0.5] * 1024

    with mock_backed_by(embed=embed_fn) as engine:
        _register(engine, "vt", _vec_table(5))
        out = engine.sql(
            "SELECT embed('a query').output AS qe, similarity(qe, v) AS s FROM vt"
        ).to_arrow_table()
    assert out.num_rows == 5
    assert calls == ["a query"]
    assert all(abs(s - 1.0) < 1e-4 for s in out.column("s").to_pylist())


def test_constant_embed_projection_infers_once() -> None:
    """A constant ``embed('q')`` projected over N rows. The input columns are pruned away, so it is
    computed over a 0-column dummy row. Still ONE inference, still forms the operator."""
    calls: list[str] = []

    def embed_fn(text: str) -> list[float]:
        calls.append(qwen_embedding_user_text(text))
        return [0.5] * 1024

    q = "SELECT embed('a query').output AS e FROM vt"
    with mock_backed_by(embed=embed_fn) as engine:
        _register(engine, "vt", _vec_table(6))
        assert "AiProjectExec" in engine._session.physical_plan_string(q)
        out = engine.sql(q).to_arrow_table()
    assert out.num_rows == 6
    assert calls == ["a query"]


def test_mixed_constant_and_per_row_column() -> None:
    """A constant ``embed('q')`` and a per-row ``embed(content)`` in ONE projection: the constant
    infers once, the per-row column infers per row, and output stays in input order."""
    calls: list[str] = []

    def embed_fn(text: str) -> list[float]:
        calls.append(qwen_embedding_user_text(text))
        return [0.5] * 1024

    doc_tbl = pa.table({"content": ["alpha", "beta", "gamma", "delta"]})
    with mock_backed_by(embed=embed_fn) as engine:
        _register(engine, "docs", doc_tbl)
        out = engine.sql(
            "SELECT content, embed('a query').output AS q, embed(content).output AS d FROM docs"
        ).to_arrow_table()
    assert out.num_rows == 4
    assert calls.count("a query") == 1
    per_row = sorted(c for c in calls if c != "a query")
    assert per_row == ["alpha", "beta", "delta", "gamma"]
    assert len(calls) == 5  # 1 constant + 4 distinct per-row
    assert out.column("content").to_pylist() == ["alpha", "beta", "gamma", "delta"]


def test_volatile_arg_is_not_treated_as_constant() -> None:
    """A call that LOOKS constant but has a per-row volatile arg (``random()``) must NOT be computed
    once — column-free is not the same as constant. It runs per row."""
    calls: list[str] = []

    def embed_fn(text: str) -> list[float]:
        calls.append(qwen_embedding_user_text(text))
        return [0.5] * 1024

    tbl = pa.table({"content": ["a", "b", "c", "d"]})
    with mock_backed_by(embed=embed_fn) as engine:
        _register(engine, "docs", tbl)
        engine.sql("SELECT embed(CAST(random() AS VARCHAR)).output AS e FROM docs").to_arrow_table()
    assert len(calls) == 4  # per row (random() is volatile → the call is not constant), not once
