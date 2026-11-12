"""Lazy process-global Engine behind module-level SQL convenience functions.

The default instance is reused across calls. Use an explicit ``Engine`` for custom
configuration and lifecycle. Local LLM servers start when query execution needs AI functions.
Document parsing
can load ONNX/MNN models independently of ``infer`` or ``embed``.
"""

from __future__ import annotations

import sys
import threading

from chowder.engine._engine import CacheClearSnapshot, Engine
from chowder.engine._relation import SqlResult

# Guard singleton creation/reset on every call; lock cost is negligible per query.
_default: Engine | None = None
_lock = threading.Lock()


def default_engine() -> Engine:
    """The process-global default :class:`~chowder.Engine`, created on first use (local, default
    config) and reused thereafter — the engine behind :func:`sql`. Exposed (like DuckDB's
    ``default_connection()``) so the default can be inspected or fed in-scope frames::

        chowder.default_engine().status()

    For anything you'd configure (a ``cache_dir``, a remote ``location=``, an explicit lifecycle),
    construct your own ``chowder.Engine(...)`` instead."""
    global _default
    with _lock:
        if _default is None:
            _default = Engine()
        return _default


def sql(query: str) -> SqlResult:
    """Plan ``query`` on the process-global default engine, returning a lazy
    :class:`~chowder.Relation` for read-only SQL or a single-use
    :class:`~chowder.StatementResult` for a side-effecting statement::

        import chowder

        chowder.sql("SELECT 42 AS x")                 # no Engine() to construct
        df = chowder.sql("SELECT * FROM read_documents('docs/*.pdf') LIMIT 5").to_polars()

    Identical to ``chowder.default_engine().sql(query)``. Creating or displaying a relation does
    not read rows, load a model, or run inference; iteration and materializers are the explicit
    execution boundaries. The default engine is created on first call and reused; use
    ``chowder.Engine()`` directly for configuration or an explicit lifecycle, and :func:`close`
    to release the default (and any model server it spawned)."""
    # Forward the USER's frame (our caller) so in-scope table auto-capture reads their locals, not
    # this wrapper's frame. `engine.sql` captures `_getframe(1)` = here; `_sql` takes it directly.
    return default_engine()._sql(query, sys._getframe(1))


def clear_cache(*, artifacts: bool = False) -> CacheClearSnapshot:
    """Clear Chowder's durable results — the zero-ceremony entry,
    identical to ``chowder.default_engine().clear_cache()``::

        import chowder

        chowder.clear_cache()                    # results only; model weights survive
        chowder.clear_cache(artifacts=True)      # results + Chowder-owned runtime artifacts

    Preserves artifact roots by default — the gigabytes of model weights and the managed
    ``llama-server`` binary — so re-running a query recomputes instead of re-downloading. Pass
    ``artifacts=True`` to clear those Chowder-owned artifacts too (see :meth:`Engine.clear_cache`).
    A custom cache location is an ``Engine(cache_dir=...)`` concern — clear that engine's cache
    with ``engine.clear_cache()``."""
    return default_engine().clear_cache(artifacts=artifacts)


def interrupt() -> None:
    """Stop queries currently running on the process-global default engine.

    Unlike :func:`default_engine`, this never creates an engine merely to cancel it. The operation
    is thread-safe and is a no-op when the default engine has not been used yet.
    """
    with _lock:
        engine = _default
    if engine is not None:
        engine.interrupt()


def close() -> None:
    """Close and reset the default engine, releasing whatever it holds (incl. a spawned
    ``llama-server``). The next :func:`sql` lazily creates a fresh one. A no-op if the default was
    never created. Your own ``chowder.Engine(...)`` instances are untouched — this closes only the
    module-level default."""
    global _default
    with _lock:
        engine, _default = _default, None
    if engine is not None:
        engine.close()
