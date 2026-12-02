"""Chowder — a local-first, Arrow-native **AI-native SQL engine for multimodal data**
(documents, images, video, audio, and datasets under one SQL surface), on chowder's **own**
in-process engine on Apache DataFusion. Multimodal sources (``read_documents`` / ``read_images``
/ ``read_videos`` / ``read_audio`` / ``read_text`` / ``read_json`` / ``read_csv`` /
``read_parquet``) feed SQL-only AI functions (``infer`` / ``embed``),
the non-AI ``tokenize`` functions, and the ``neighbors`` / ``clusterize`` kNN operators.

The zero-ceremony entry — ``chowder.sql(...)`` runs on a lazily-created default engine
(the DuckDB-style default-connection convenience)::

    import chowder

    chowder.sql("SELECT 42 AS x")                      # no Engine() to construct
    df = chowder.sql(
        "SELECT page_number, content FROM read_documents('contracts/*.pdf') "
        "WHERE infer(content, 'mentions a consulting firm?', BOOLEAN)['output'] LIMIT 5"
    ).to_polars()                                    # or .to_arrow_table() / .to_pandas()

For configuration (a ``cache_dir``, a remote ``location=``, an explicit lifecycle),
``chowder.Engine(...)`` is the first-class handle — ``chowder.sql`` is exactly
``chowder.default_engine().sql``::

    with chowder.Engine() as engine:
        docs = engine.sql("SELECT * FROM read_documents('docs/*.pdf') LIMIT 5")
        docs                                         # inert schema + execution guidance
        df = docs.to_polars()                        # explicit execution + materialization

``read_documents('glob')`` is a streaming table function (a ``LIMIT`` short-circuits
the parse); ``infer(text, 'q?', BOOLEAN)`` / ``embed(text)`` are SQL scalar functions over a
**lazily-spawned** local ``llama-server`` (no AI in the query ⇒ no model). AI functions
are SQL-only — there is no per-function Python API. DuckDB is an Arrow *consumer* at the
edge (federation / vss / fts), not the host. ``import chowder`` stays light — engine deps
load lazily.

The v0.1 compatibility surface is the root package, :mod:`chowder.engine`, the documented SQL
functions, and documented table functions. Implementation packages such as :mod:`chowder.pdf`,
:mod:`chowder.llm`, and :mod:`chowder.pipeline` remain experimental and are not compatibility
surfaces.

See ``python/chowder/engine/_engine.py`` for the engine architecture + DX, and
``README.md`` for the overview.
"""

from __future__ import annotations

import logging as _logging
from collections.abc import Mapping as _Mapping
from typing import Any as _Any

from chowder._ort import use_wheel_onnxruntime as _use_wheel_onnxruntime

# Standard library contract: Chowder emits records, while the host application owns levels,
# handlers, and formatting. NullHandler prevents logging.lastResort from presenting library output.
_logging.getLogger(__name__).addHandler(_logging.NullHandler())

# Point native sessions at the wheel’s runtime so Python and Rust use the same kernels.
# Discovery is import-free and idempotent; see chowder/_ort.py.
_use_wheel_onnxruntime()

from chowder._cancel import QueryCancelledError  # noqa: E402
from chowder._display import display  # noqa: E402
from chowder._native import (  # noqa: E402
    SQLError,
    SQLExecutionError,
    SQLPlanningError,
)
from chowder.engine import (  # noqa: E402
    EmbedConfig,
    Engine,
    Relation,
    SqlResult,
    StatementResult,
)
from chowder.engine._default import (  # noqa: E402
    clear_cache,
    close,
    default_engine,
    interrupt,
    sql,
)
from chowder.llm.host import ModelMemoryError  # noqa: E402
from chowder.model_runtime import (  # noqa: E402
    LlamaCppConfig,
    LocalRuntimeConfig,
    LocalTranscriptionConfig,
    OnnxRuntimeConfig,
    WhisperCppConfig,
)
from chowder.progress import (  # noqa: E402
    ProgressMode,
)
from chowder.reader_config import ReaderConfig  # noqa: E402

# Join native workers before releasing model caches at this atexit point, before
# ggml-Metal's static destructor asserts they are empty. Never move this teardown
# into a Rust Drop under GC; see src/python_bridge/finalization.rs.


def _shutdown_native_runtime() -> None:
    import sys as _sys

    native = _sys.modules.get("chowder._native")
    try:
        if native is not None:  # never import the extension during teardown
            # Native code owns worker/model teardown so a pending Ctrl-C cannot split it.
            native.release_model_caches()
    finally:
        # Callers retire before their shared render pool. Do not import unused readers
        # at exit, and still reap children if native teardown reports an interruption.
        render_pool = _sys.modules.get("chowder.pdf._render_pool")
        if render_pool is not None:
            render_pool.shutdown_render_pool()


import atexit as _atexit  # noqa: E402

# Ordinary atexit runs after Python joins its non-daemon threads. A threading shutdown
# hook would cancel their active queries too early and reject first imports in those threads.
_atexit.register(_shutdown_native_runtime)


__version__ = "0.1.0.post1"

__all__ = [
    "EmbedConfig",
    "Engine",
    "LlamaCppConfig",
    "LocalRuntimeConfig",
    "LocalTranscriptionConfig",
    "ModelMemoryError",
    "OnnxRuntimeConfig",
    "ProgressMode",
    "QueryCancelledError",
    "ReaderConfig",
    "Relation",
    "SQLError",
    "SQLExecutionError",
    "SQLPlanningError",
    "SqlResult",
    "StatementResult",
    "WhisperCppConfig",
    "clear_cache",
    "close",
    "default_engine",
    "display",
    "interrupt",
    "serve",
    "sql",
]


def serve(
    location: str | None = None,
    *,
    protocol: str | None = None,
    local_runtime: LocalRuntimeConfig | _Mapping[str, _Any] | None = None,
    reader_config: ReaderConfig | _Mapping[str, _Any] | None = None,
) -> None:
    """Run a chowder Flight server until interrupted (blocks the calling thread)::

        import chowder

        # run a standalone chowder server (e.g. on a host a remote client reaches):
        chowder.serve(location="grpc://127.0.0.1:8816")

    This is the remote half of the hybrid model: an operator runs it, and a client
    flips to it with ``chowder.Engine(location=…, token=…)`` — ``read_documents`` (parse)
    runs on this server zero-config, while the AI-aware planner stays client-side.
    Serving the AI functions (``infer``/``embed``) additionally requires
    pointing the server at an inference tier via ``CHOWDER_INFER_BOOLEAN_INFERENCE_URL`` /
    ``CHOWDER_EMBED_INFERENCE_URL`` / ``CHOWDER_INFER_INFERENCE_URL`` (see
    ``chowder.serving``); without one, an AI call against the hosted server errors with
    a clear message. ``chowder.Engine()`` (no location) is fully in-process and does
    not need this. ``protocol`` defaults to ``"flight"`` (the engine's own
    native Rust Arrow Flight transport).

    ``local_runtime`` is owned by this server process, not by connected clients. It configures the
    server's local PDF ONNX sessions and Whisper transcription resident; Cloud/upstream AI engine
    settings remain server deployment concerns and are never accepted through Flight.
    ``reader_config`` bounds independent sources per server-side reader, separately
    from native decoder threads, document stages and model-request concurrency.
    Durable query-result caching belongs to the client ``Engine(cache_dir=...)``;
    this compute server has no result-cache setting.

    **Local by default, secure on the network.** Loopback (the default) is
    anonymous/plaintext; a non-loopback bind requires ``CHOWDER_FLIGHT_TOKEN``, the account
    key clients must send as ``chowder-account-key`` (it must not contain ``.``)
    (+ TLS via ``CHOWDER_FLIGHT_TLS_CERT``/``_KEY``) or the explicit
    ``CHOWDER_ALLOW_INSECURE_BIND`` opt-in. Needs ``HF_TOKEN`` for the parse models.
    """
    from chowder.serving import DEFAULT_LOCATION, DEFAULT_PROTOCOL, run_server

    run_server(
        location or DEFAULT_LOCATION,
        protocol=protocol or DEFAULT_PROTOCOL,
        local_runtime=local_runtime,
        reader_config=reader_config,
    )
