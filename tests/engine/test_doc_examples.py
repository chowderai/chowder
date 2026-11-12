"""The documented quickstart query shapes must plan and run. README.md, chowder/__init__, and
Engine's docstring all lead with them; these once all errored (bare
``WHERE infer(..., BOOL)`` — a non-boolean envelope struct — and a historical ``WHERE hit``
alias-scoping failure). Pinned here over a mock so the flagship examples can't rot again; the
envelope's
``['output']`` subscript and .output access select the predicate field. Current
Chowder binder extensions also support SELECT aliases in WHERE."""

from __future__ import annotations

import pyarrow as pa
from chowder.ai_envelope import ModelProvenance

from tests.engine._mock_inference import BooleanResult, mock_backed_by


class _Ask:
    """The `.batch` stub shape the mock server drives (one verdict per (question, doc) pair)."""

    def __init__(self, fn):  # type: ignore[no-untyped-def]
        self._fn = fn

    def batch(self, items):  # type: ignore[no-untyped-def]
        return [
            BooleanResult(answer=self._fn(q, d), confidence=None, raw_token=None) for q, d in items
        ]

    @property
    def provenance(self) -> ModelProvenance:
        return ModelProvenance(model="stub", model_hash="h")


def test_documented_where_boolean_output_shape_plans_and_runs() -> None:
    with mock_backed_by(_Ask(lambda q, d: "alpha" in d)) as engine:
        docs = pa.table({"page": [1, 2], "content": ["alpha", "beta"]})  # noqa: F841
        out = engine.sql(
            "SELECT page, content FROM docs "
            "WHERE infer(content, 'mentions a consulting firm?', BOOL)['output'] LIMIT 5"
        ).to_arrow_table()
    assert out.column("content").to_pylist() == ["alpha"]


def test_documented_projection_alias_shape_plans_and_runs() -> None:
    with mock_backed_by(_Ask(lambda q, d: True)) as engine:
        docs = pa.table({"content": ["alpha"]})  # noqa: F841
        out = engine.sql(
            "SELECT *, infer(content, 'q?', BOOL) AS hit FROM docs "
            "WHERE infer(content, 'q?', BOOL)['output'] LIMIT 5"
        ).to_arrow_table()
    assert out.num_rows == 1
    assert out.column("hit")[0]["output"].as_py() is True
