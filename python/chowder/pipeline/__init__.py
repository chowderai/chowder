"""Internal, experimental streaming-pipeline implementation.

The execution substrate the parse path is built on (scatter → stage → gather, pipeline-parallel).
Domain-neutral: this package MUST NOT import from ``chowder.pdf`` (or any other domain layer) — the
layer-discipline test enforces it (``tests/test_layer_discipline.py``). Not to be confused with
``chowder.engine`` (the SQL query engine, where ``Engine`` lives). It is importable for Chowder's
own implementation and tests, but is not part of the v0.1 compatibility surface.

See ``python/chowder/pipeline/pipeline.py`` for the full spec.
"""

from chowder.pipeline.budget import (
    EXPLODE_CEILING_KEY,
    EXPLODE_TRUNCATED_KEY,
    ROW_BUDGET_KEY,
    RowBudget,
)
from chowder.pipeline.builtin import BroadcastStage, IdentityStage, MapStage
from chowder.pipeline.concurrent_map import ConcurrentMapStage
from chowder.pipeline.errors import ErrorEnvelope
from chowder.pipeline.pipeline import DEFAULT_CHANNEL, DagNode, Pipeline
from chowder.pipeline.stage import Stage, StageProtocol, stage
from chowder.pipeline.tagged import Tagged
from chowder.pipeline.work_unit import WorkUnit

__all__ = [
    "DEFAULT_CHANNEL",
    "EXPLODE_CEILING_KEY",
    "EXPLODE_TRUNCATED_KEY",
    "ROW_BUDGET_KEY",
    "BroadcastStage",
    "ConcurrentMapStage",
    "DagNode",
    "ErrorEnvelope",
    "IdentityStage",
    "MapStage",
    "Pipeline",
    "RowBudget",
    "Stage",
    "StageProtocol",
    "Tagged",
    "WorkUnit",
    "stage",
]
