"""The module-level ``chowder.sql(...)`` convenience — the DuckDB-style default-engine entry.

``chowder.sql(q)`` runs on a lazily-created, process-global default :class:`~chowder.Engine` (reused
across calls), so no ``Engine()`` need be constructed. Hermetic — ``SELECT``s with no AI function
spawn no model. The autouse fixture resets the global default after each test so the shared process
state can't leak between them."""

from __future__ import annotations

import chowder
import pyarrow as pa
import pytest


@pytest.fixture(autouse=True)
def _reset_default():
    chowder.close()
    yield
    chowder.close()


def test_sql_runs_without_explicit_engine() -> None:
    result = chowder.sql("SELECT 42 AS x")
    assert isinstance(result, chowder.Relation)
    assert result.to_arrow_table().column("x").to_pylist() == [42]


def test_default_engine_is_a_reused_singleton() -> None:
    e1 = chowder.default_engine()
    chowder.sql("SELECT 1")
    assert chowder.default_engine() is e1, "the default engine is created once and reused"


def test_close_resets_the_default() -> None:
    e1 = chowder.default_engine()
    chowder.close()
    assert chowder.default_engine() is not e1, "close() resets → a fresh engine next time"
    assert chowder.sql("SELECT 7 AS y").to_arrow_table().column("y").to_pylist() == [7]


def test_close_is_noop_when_never_created() -> None:
    chowder.close()
    chowder.close()


def test_in_scope_frame_autocapture_through_chowder_sql() -> None:
    """A bare table name resolves to a same-named frame-local (DuckDB-style replacement scan) — the
    `chowder.sql` wrapper must forward the USER's stack frame, not its own, or `t` isn't found."""
    t = pa.table({"a": [1, 2, 3], "b": ["x", "y", "x"]})  # noqa: F841 (referenced by SQL)
    out = chowder.sql("SELECT b, count(*) AS n FROM t GROUP BY b ORDER BY b").to_arrow_table()
    assert dict(zip(out.column("b").to_pylist(), out.column("n").to_pylist(), strict=True)) == {
        "x": 2,
        "y": 1,
    }


def test_sql_matches_default_engine_sql() -> None:
    a = chowder.sql("SELECT 1 AS x").to_arrow_table()
    b = chowder.default_engine().sql("SELECT 1 AS x").to_arrow_table()
    assert a.equals(b)


def test_clear_cache_preserves_artifacts_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    import chowder.engine._default as defaults

    class StubEngine:
        def clear_cache(self, *, artifacts: bool) -> bool:
            return artifacts

    monkeypatch.setattr(defaults, "default_engine", StubEngine)

    assert chowder.clear_cache() is False
    assert chowder.clear_cache(artifacts=True) is True
