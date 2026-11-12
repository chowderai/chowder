"""``chowder.engine`` — the query engine: chowder's own in-process SQL engine on DataFusion.

This package is the Python side of the engine — the :class:`Engine` handle, the
:class:`~chowder.engine._relation.Relation`, the compute backends (local / Flight-remote),
the Flight serving, and the AI-function metadata. The SQL planner + operators themselves
live in the Rust ext (``src/session/`` / ``src/operators/``).

:class:`Engine` is the first-class, configurable handle (``engine = chowder.Engine()``):
``engine.sql(...)`` runs SQL over chowder's AI operators, and the ``engine.read_*`` source loaders
(``read_documents`` / ``read_images`` / ``read_videos`` / ``read_audio`` / ``read_text`` /
``read_json`` / ``read_csv`` / ``read_parquet`` / ``read_mcap``) are the only
non-SQL conveniences. ``chowder.sql(...)`` is the zero-ceremony
entry over a lazily-created process-global default engine (see :mod:`chowder.engine._default`)
— a SQL entry point, **not** a per-function Python API (AI stays SQL-only).

Not to be confused with :mod:`chowder.pipeline`, the domain-neutral streaming pipeline
framework (Stage/Pipeline/WorkUnit) the parse path is built on. See
``python/chowder/engine/_engine.py``.
"""

from __future__ import annotations

from chowder._embed_config import EmbedConfig
from chowder._native import SQLError, SQLExecutionError, SQLPlanningError
from chowder.engine._engine import Engine
from chowder.engine._relation import Relation, SqlResult, StatementResult

__all__ = [
    "EmbedConfig",
    "Engine",
    "Relation",
    "SQLError",
    "SQLExecutionError",
    "SQLPlanningError",
    "SqlResult",
    "StatementResult",
]
