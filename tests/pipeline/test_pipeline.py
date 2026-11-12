"""Tests for ``Pipeline``: linear composition, DAG, validation, sharding."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import pytest
from chowder.pipeline import (
    BroadcastStage,
    DagNode,
    IdentityStage,
    MapStage,
    Pipeline,
    Stage,
    Tagged,
)


def test_pipeline_linear_basic() -> None:
    p = Pipeline.linear(
        [
            MapStage[int, int](lambda x: x + 1),
            MapStage[int, int](lambda x: x * 2),
        ]
    )
    assert len(p.nodes) == 2
    assert len(p.edges) == 1
    assert p.is_linear()


def test_pipeline_linear_rejects_empty() -> None:
    with pytest.raises(ValueError, match="at least one Stage"):
        Pipeline.linear([])


def test_pipeline_from_dag_basic() -> None:
    p = Pipeline.from_dag(
        {
            "src": IdentityStage[int](),
            "next": DagNode(IdentityStage[int](), after=("src",)),
        }
    )
    assert len(p.nodes) == 2
    assert len(p.edges) == 1
    assert p.is_linear()


def test_pipeline_from_dag_branching() -> None:

    class Router(Stage[int, Tagged[int]]):
        def run(self, stream: Iterable[int]) -> Iterator[Tagged[int]]:
            for x in stream:
                yield Tagged("EVEN" if x % 2 == 0 else "ODD", x)

    p = Pipeline.from_dag(
        {
            "src": IdentityStage[int](),
            "route": DagNode(Router(), after=("src",)),
            "even": DagNode(IdentityStage[int](), after=("route",), channel="EVEN"),
            "odd": DagNode(IdentityStage[int](), after=("route",), channel="ODD"),
            "merge": DagNode(IdentityStage[int](), after=("even", "odd")),
        }
    )
    assert not p.is_linear()
    assert len(p.nodes) == 5


def test_pipeline_from_dag_rejects_unknown_after() -> None:
    with pytest.raises(ValueError, match="not in the DAG"):
        Pipeline.from_dag(
            {
                "a": DagNode(IdentityStage[int](), after=("nonexistent",)),
            }
        )


def test_pipeline_from_dag_rejects_cycles() -> None:
    with pytest.raises(ValueError, match="cycle"):
        Pipeline.from_dag(
            {
                "a": DagNode(IdentityStage[int](), after=("b",)),
                "b": DagNode(IdentityStage[int](), after=("a",)),
            }
        )


def test_pipeline_from_dag_rejects_empty() -> None:
    with pytest.raises(ValueError, match="at least one node"):
        Pipeline.from_dag({})


def test_pipeline_pipe_operator_extends_linear() -> None:
    p1 = Pipeline.linear(
        [
            MapStage[int, int](lambda x: x + 1),
            MapStage[int, int](lambda x: x * 2),
        ]
    )
    p2 = p1 | MapStage[int, int](lambda x: x - 3)
    assert len(p2.nodes) == 3
    assert p2.is_linear()


def test_pipeline_pipe_operator_rejects_branching() -> None:
    """Pipeline | Stage on non-linear pipeline raises (ambiguous semantics)."""
    p_branched = Pipeline.from_dag(
        {
            "src": IdentityStage[int](),
            "a": DagNode(IdentityStage[int](), after=("src",)),
            "b": DagNode(IdentityStage[int](), after=("src",)),
        }
    )
    with pytest.raises(TypeError, match="only works on linear pipelines"):
        _ = p_branched | IdentityStage[int]()


def test_append_preserves_reverse_declared_chain_and_channel() -> None:
    source, tail, appended = IdentityStage(), IdentityStage(), IdentityStage()
    original = Pipeline.from_dag(
        {
            "IdentityStage": DagNode(tail, after=("source",), channel="selected"),
            "source": source,
        }
    )
    result = original | appended
    assert result.is_linear()
    assert result.nodes["source"].stage is source
    assert result.nodes["IdentityStage"].stage is tail
    assert result.nodes["IdentityStage_2"].stage is appended
    assert result.edges == (
        ("source", "IdentityStage", "selected"),
        ("IdentityStage", "IdentityStage_2", "default"),
    )
    assert len(original.nodes) == 2


def test_appended_reverse_declared_named_channel_executes_in_graph_order() -> None:
    from chowder._native import run_pipeline

    original = Pipeline.from_dag(
        {
            "double": DagNode(MapStage(lambda x: x * 2), after=("source",), channel="selected"),
            "source": BroadcastStage(["selected"]),
        }
    )
    appended = original | MapStage(lambda x: x + 1)
    assert list(run_pipeline(appended, [2, 3])) == [5, 7]
