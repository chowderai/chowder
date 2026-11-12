"""DataFusion SQL invariants preserved by the AI operators (`AiProjectExec` / `AiFilterExec`).

The AI operators run `embed`/`infer` as scalar UDFs but must still behave like stock
`ProjectionExec`/`FilterExec`. These pin the observable ones:

- an empty scan / `LIMIT 0` runs NO inference (no inference for empty operator input);
- a fully-constant `WHERE` predicate is computed ONCE (declines the per-row conveyor, applies the
  constant boolean via the stock `FilterExec`), all-pass or all-none.

(Contract properties not observable under the current rule ordering — `maintains_input_order`,
ordering equivalence, `required_input_distribution`, `EmissionType`, `cardinality_effect` — are
covered by the full regression suite.)
"""

from __future__ import annotations

import pyarrow as pa
from chowder._native import PyGenProvider
from chowder.ai_envelope import ModelProvenance

from tests.engine._mock_inference import BooleanResult, mock_backed_by


def _register(engine: object, name: str, table: pa.Table) -> None:
    def factory(hints) -> object:
        columns = hints.columns
        for batch in table.to_batches():
            yield batch if columns is None else batch.select(columns)

    engine._session.register_table(name, PyGenProvider(table.schema, factory))  # type: ignore[attr-defined]


class _KeywordAsk:
    """Minimal infer stub: True iff the document contains ``keyword``; counts classifications."""

    def __init__(self, keyword: str) -> None:
        self.keyword = keyword
        self.rows_classified = 0

    def batch(self, items: object) -> list[BooleanResult]:
        items = list(items)  # type: ignore[arg-type]
        self.rows_classified += len(items)
        return [
            BooleanResult(answer=self.keyword in (d or "").lower(), confidence=None, raw_token=None)
            for (_q, d) in items
        ]

    @property
    def provenance(self) -> ModelProvenance:
        return ModelProvenance(model="stub", model_hash="h")


def _counting_embed() -> tuple[list, object]:
    calls: list = []

    def embed_fn(text: str) -> list[float]:
        calls.append(text)
        return [0.5] * 1024

    return calls, embed_fn


def test_empty_input_runs_no_inference() -> None:
    calls, embed_fn = _counting_embed()
    empty = pa.table({"content": pa.array([], type=pa.string())})
    with mock_backed_by(embed=embed_fn) as engine:
        _register(engine, "e", empty)
        out = engine.sql("SELECT embed('q').output AS e FROM e").to_arrow_table()
    assert out.num_rows == 0
    assert calls == []


def test_limit_zero_runs_no_inference() -> None:
    calls, embed_fn = _counting_embed()
    tbl = pa.table({"content": ["a", "b", "c"]})
    with mock_backed_by(embed=embed_fn) as engine:
        _register(engine, "t", tbl)
        out = engine.sql("SELECT embed('q').output AS e FROM t LIMIT 0").to_arrow_table()
    assert out.num_rows == 0
    assert calls == []


def test_empty_input_per_row_runs_no_inference() -> None:
    calls, embed_fn = _counting_embed()
    empty = pa.table({"content": pa.array([], type=pa.string())})
    with mock_backed_by(embed=embed_fn) as engine:
        _register(engine, "e", empty)
        out = engine.sql("SELECT embed(content).output AS e FROM e").to_arrow_table()
    assert out.num_rows == 0
    assert calls == []


def test_constant_where_predicate_declines_conveyor() -> None:
    """A fully-constant `WHERE infer('const','q', BOOL)` is NOT the per-row conveyor: it's the stock
    `FilterExec` evaluating the constant boolean once — all rows pass (TRUE) or none (FALSE)."""
    ask = _KeywordAsk("firm")
    tbl = pa.table({"content": ["a firm here", "nope", "another firm"]})
    with mock_backed_by(ask) as engine:
        _register(engine, "t", tbl)
        q_true = "SELECT content FROM t WHERE infer('a firm', 'q', BOOL)['output']"
        q_false = "SELECT content FROM t WHERE infer('nope', 'q', BOOL)['output']"
        assert "AiFilterExec" not in engine._session.physical_plan_string(q_true)
        assert engine.sql(q_true).to_arrow_table().num_rows == 3
        assert engine.sql(q_false).to_arrow_table().num_rows == 0
        per_row = "SELECT content FROM t WHERE infer(content, 'q', BOOL)['output']"
        assert "AiFilterExec" in engine._session.physical_plan_string(per_row)
