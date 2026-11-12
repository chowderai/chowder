"""End-to-end integration tests for the ``similarity`` / ``sim`` SQL UDFs.

``similarity(a, b)`` (alias ``sim``) computes cosine similarity between two ``FixedSizeList<numeric,
N>`` vectors — the shape ``embed(text).output`` produces. It is a plain, non-AI cheap UDF (like
``tokenize``), so it needs no model / llama-server: a plain ``chowder.Engine()`` over
a hand-built fixed-size-list table exercises the whole native cosine path (contiguous buffer, rayon,
zero-norm → NULL). The vectors are deliberately un-normalized to prove cosine ignores magnitude.
"""

from __future__ import annotations

import math

import pyarrow as pa
import pytest

# Two aligned fixed_size_list<float32, 2> columns, chosen so the cosines are exact/known:
#   row 0: (1,0) vs (1,0)   → 1.0   (identical direction)
#   row 1: (1,0) vs (0,1)   → 0.0   (orthogonal)
#   row 2: (1,0) vs (-2,0)  → -1.0  (opposite; magnitude 2 ignored)
#   row 3: (1,1) vs (1,0)   → 1/√2  (45°, un-normalized inputs)
#   row 4: null  vs (1,0)   → null  (null vector propagates)
#   row 5: (0,0) vs (1,0)   → null  (zero magnitude → cosine undefined)
_A = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0], None, [0.0, 0.0]]
_B = [[1.0, 0.0], [0.0, 1.0], [-2.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]


def _fsl(rows: list[list[float] | None]) -> pa.Array:
    return pa.array(rows, type=pa.list_(pa.float32(), 2))


_TABLE = pa.table({"a": _fsl(_A), "b": _fsl(_B)})


def _register(engine: object, table: pa.Table = _TABLE, name: str = "vecs") -> None:
    from chowder._native import PyGenProvider

    def factory(hints) -> object:
        columns = hints.columns
        for batch in table.to_batches():
            yield batch if columns is None else batch.select(columns)

    engine._session.register_table(name, PyGenProvider(table.schema, factory))  # type: ignore[attr-defined]


def test_cosine_values_and_null_handling() -> None:
    """The exact cosines for the six known rows, including the two NULL cases."""
    import chowder

    with chowder.Engine(progress=False) as engine:
        _register(engine)
        got = (
            engine.sql("SELECT similarity(a, b) AS s FROM vecs")
            .to_arrow_table()
            .column("s")
            .to_pylist()
        )

    expected = [1.0, 0.0, -1.0, 1.0 / math.sqrt(2.0), None, None]
    assert len(got) == len(expected)
    for g, e in zip(got, expected, strict=True):
        if e is None:
            assert g is None
        else:
            assert g is not None and abs(g - e) < 1e-6


@pytest.mark.parametrize("dtype", [pa.float32(), pa.float64(), pa.int32()])
@pytest.mark.parametrize("scalar", [False, True])
def test_null_vector_components_propagate(dtype, scalar) -> None:
    import chowder

    vectors = pa.table(
        {
            "a": pa.array([[1, 0], [None, 1], [1, None]], type=pa.list_(dtype, 2)),
            "b": pa.array([[1, None], [0, 1], [1, 0]], type=pa.list_(dtype, 2)),
        }
    )
    with chowder.Engine(progress=False) as engine:
        _register(engine, vectors)
        right = "CAST([NULL, 1] AS FLOAT[2])" if scalar else "b"
        assert engine.sql(f"SELECT sim(a, {right}) AS s FROM vecs").to_arrow_table().column(
            "s"
        ).to_pylist() == [None, None, None]


def test_sim_alias_matches_similarity() -> None:
    """``sim`` is a pure alias — identical results, and both usable in one query."""
    import chowder

    with chowder.Engine(progress=False) as engine:
        _register(engine)
        rows = (
            engine.sql("SELECT similarity(a, b) AS full, sim(a, b) AS short FROM vecs")
            .to_arrow_table()
            .to_pylist()
        )
    for r in rows:
        assert r["full"] == r["short"]


def test_returns_float64() -> None:
    """The output column is Float64 regardless of the (float32) input width."""
    import chowder

    with chowder.Engine(progress=False) as engine:
        _register(engine)
        schema = engine.sql("SELECT sim(a, b) AS s FROM vecs").to_arrow_table().schema
    assert pa.types.is_float64(schema.field("s").type)


def test_integer_vectors_supported() -> None:
    """Integer element types are accepted (cast to a common float); cosine works on all reals."""
    import chowder

    tbl = pa.table(
        {
            "a": pa.array([[3, 0, 0], [1, 1, 0]], type=pa.list_(pa.int8(), 3)),
            "b": pa.array([[9, 0, 0], [0, 1, 0]], type=pa.list_(pa.int8(), 3)),
        }
    )
    with chowder.Engine(progress=False) as engine:
        _register(engine, tbl, "ivecs")
        got = (
            engine.sql("SELECT sim(a, b) AS s FROM ivecs").to_arrow_table().column("s").to_pylist()
        )
    assert abs(got[0] - 1.0) < 1e-6  # (3,0,0) vs (9,0,0): same direction
    assert abs(got[1] - 1.0 / math.sqrt(2.0)) < 1e-6  # (1,1,0) vs (0,1,0)


def test_width_mismatch_is_an_error() -> None:
    """Two vectors of different width N can't be compared — a clear plan-time error."""
    import chowder

    tbl = pa.table(
        {
            "a": pa.array([[1.0, 0.0]], type=pa.list_(pa.float32(), 2)),
            "b": pa.array([[1.0, 0.0, 0.0]], type=pa.list_(pa.float32(), 3)),
        }
    )
    with chowder.Engine(progress=False) as engine:
        _register(engine, tbl, "mismatch")
        with pytest.raises(Exception, match=r"(?i)same width|width"):
            engine.sql("SELECT sim(a, b) FROM mismatch").to_arrow_table()
