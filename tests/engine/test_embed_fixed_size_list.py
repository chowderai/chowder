"""The `embed` fixed-size-vector contract (hermetic).

`embed(text).output` is a `fixed_size_list<float32, N>` whose `N` is resolved at PLAN time from the
local GGUF metadata or negotiated remote geometry (config-driven, never hardcoded). These tests pin
the three properties the
fixed-size type buys over a variable `List`:

1. the declared `N` is enforced — a transport vector of the wrong width is a per-row ERROR, never a
   silently-resized list (the Arrow C-Data FFI invariant: declared width == built width);
2. an unresolvable dimension is a clear PLAN-time error, never a fallback to a variable list;
3. a combined child buffer is a contiguous `n × N` matrix (chunked results may use several buffers)
— what SIMD / vector-index consumers want.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import gettempdir

import pyarrow as pa
import pytest
from chowder.runtime.artifact_reference import ResolvedArtifact

from tests.engine._mock_inference import mock_backed_by

_DOCS = pa.table({"content": ["alpha", "beta gamma", None], "page": [0, 1, 2]})


def _register(engine: object) -> None:
    from chowder._native import PyGenProvider

    def factory(hints) -> object:
        columns = hints.columns
        for b in _DOCS.to_batches():
            yield b if columns is None else b.select(columns)

    engine._session.register_table("docs", PyGenProvider(_DOCS.schema, factory))  # type: ignore[attr-defined]


def test_wrong_width_vector_is_a_per_row_error_not_a_resized_list() -> None:
    """The mock returns 512-wide vectors while the (dummy) GGUF declares 1024 — every row becomes a
    null output + an "embed dimension mismatch" error, so the built array still matches the declared
    `fixed_size_list<…,1024>` (the FFI never sees a width drift)."""
    with mock_backed_by(embed=lambda text: [0.3] * 512) as engine:
        _register(engine)
        out = engine.sql(
            "SELECT embed(content)['output'] AS v, embed(content) AS env FROM docs"
        ).to_arrow_table()

    assert pa.types.is_fixed_size_list(out.schema.field("v").type)
    assert (
        out.schema.field("v").type.list_size == 1024
    )  # declared from the GGUF, not the 512 vector
    assert out.column("v").to_pylist() == [None, None, None]
    errors = [row["error"] for row in out.column("env").to_pylist()]
    assert errors[0] is not None and "dimension mismatch" in errors[0]
    assert "512" in errors[0] and "1024" in errors[0]
    assert errors[2] is None  # a null-input row is null output + null error, not a mismatch


def test_unresolvable_dimension_errors_at_plan_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model whose file carries no GGUF metadata can't have its width resolved — planning `embed`
    errors clearly (it never falls back to a variable-width list)."""
    import chowder.llm.models.embed as embed_mod

    bad = Path(gettempdir()) / "chowder_not_a_gguf.bin"
    bad.write_bytes(b"this is not a gguf file")
    monkeypatch.setattr(
        embed_mod, "_resolve_qwen3_vl_resource", lambda *, projector: ResolvedArtifact.local(bad)
    )

    with mock_backed_by(embed=lambda text: [0.3] * 1024) as engine:
        _register(engine)
        with pytest.raises(Exception, match=r"(?i)dimension|resolve|gguf"):
            engine.sql("SELECT embed(content)['output'] AS v FROM docs").to_arrow_table()


def test_embed_column_is_a_contiguous_matrix() -> None:
    """The fixed-size column flattens to one contiguous `n x N` float buffer — a consumer reshapes
    it into a matrix for SIMD / a vector index, no per-row stitching. Equal-length variable List
    values can also share this layout;
    FixedSizeList guarantees width in the type and avoids per-row offsets."""
    import numpy as np

    with mock_backed_by(embed=lambda text: [0.25] * 1024) as engine:
        _register(engine)
        out = engine.sql(
            "SELECT embed(content)['output'] AS v FROM docs WHERE content IS NOT NULL"
        ).to_arrow_table()

    col = out.column("v").combine_chunks()
    assert pa.types.is_fixed_size_list(col.type) and col.type.list_size == 1024
    flat = col.values.to_numpy(zero_copy_only=False)
    assert flat.shape == (len(col) * 1024,)
    matrix = flat.reshape(len(col), 1024)
    assert matrix.shape == (2, 1024)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4)
