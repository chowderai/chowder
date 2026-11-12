"""``Pipeline`` — composition of Stages into linear chains or branching DAGs.

Two construction styles:

- ``Pipeline.linear([s1, s2, s3])`` — straight chain.
- ``Pipeline.from_dag({...})``     — DAG with branching via ``Tagged`` channels.

Plus ``s1 | s2 | s3`` operator sugar for the linear case (defined on Stage).

A Pipeline is a *description* of the data flow — it doesn't execute. The native ``flume`` runtime
(``src/pipeline_rt.rs``) consumes a Pipeline and runs its Stages, one OS thread each, over bounded
channels.

Compose-time validation enforced here: the DAG must be acyclic, and every edge must name a node
that exists.

See ``python/chowder/pipeline/pipeline.py``, "Runtime semantics".
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from chowder.pipeline.stage import Stage

DEFAULT_CHANNEL = "default"
"""The output channel a Stage yields to when it doesn't tag its output.

A Stage that yields a bare value writes to this channel; ``Tagged(channel, value)`` picks another.
The native runtime carries the same constant on the Rust side (``src/pipeline_rt.rs``)."""


@dataclass(frozen=True, slots=True)
class DagNode:
    """One node in a Pipeline DAG.

    - ``stage``    — the Stage to run at this node.
    - ``after``    — the upstream node name(s) this node consumes from.
                     Empty/None for source nodes.
    - ``channel``  — when consuming from a Stage that emits ``Tagged`` values,
                     subscribe only to this channel. Default ``"default"``.
    """

    stage: Stage[Any, Any]
    after: tuple[str, ...] = ()
    channel: str = DEFAULT_CHANNEL

    @classmethod
    def from_value(cls, value: Stage[Any, Any] | DagNode) -> DagNode:
        if isinstance(value, DagNode):
            return value
        return cls(stage=value)


@dataclass(frozen=True)
class Pipeline:
    """A description of a Stage DAG. The native runtime consumes this and schedules it.

    Use ``Pipeline.linear`` or ``Pipeline.from_dag`` to construct; do not
    instantiate ``Pipeline`` directly (the internal representation may change).
    """

    nodes: dict[str, DagNode]
    """Map of node name → DagNode. Node order is preserved (Python 3.7+ dict
    insertion order); for linear pipelines this is the execution order.
    """

    edges: tuple[tuple[str, str, str], ...] = field(default_factory=tuple)
    """Directed edges: (from_node, to_node, channel)."""

    @classmethod
    def linear(cls, stages: Iterable[Stage[Any, Any]]) -> Pipeline:
        """Build a straight chain: stages[0] → stages[1] → ... → stages[-1]."""
        stage_list = list(stages)
        if not stage_list:
            raise ValueError("Pipeline.linear requires at least one Stage")

        nodes: dict[str, DagNode] = {}
        edges: list[tuple[str, str, str]] = []
        prev_name: str | None = None
        for i, st in enumerate(stage_list):
            name = _node_name(st, i)
            while name in nodes:
                name = f"{name}_{i}"
            after = (prev_name,) if prev_name else ()
            nodes[name] = DagNode(stage=st, after=after)
            if prev_name is not None:
                edges.append((prev_name, name, DEFAULT_CHANNEL))
            prev_name = name

        return cls(nodes=nodes, edges=tuple(edges))

    @classmethod
    def from_dag(cls, dag: dict[str, Stage[Any, Any] | DagNode]) -> Pipeline:
        """Build a DAG from a {name: Stage | DagNode} mapping.

        Plain ``Stage`` values become source nodes (no upstream); ``DagNode``
        values can declare ``after=...`` and ``channel=...``.
        """
        if not dag:
            raise ValueError("Pipeline.from_dag requires at least one node")

        nodes: dict[str, DagNode] = {name: DagNode.from_value(value) for name, value in dag.items()}

        edges: list[tuple[str, str, str]] = []
        for name, node in nodes.items():
            for upstream in node.after:
                if upstream not in nodes:
                    raise ValueError(
                        f"node {name!r} declares after={upstream!r} "
                        f"but {upstream!r} is not in the DAG"
                    )
                edges.append((upstream, name, node.channel))

        _validate_acyclic(nodes, edges)

        return cls(nodes=nodes, edges=tuple(edges))

    def __or__(self, other: Stage[Any, Any]) -> Pipeline:
        """Append a Stage to the end of a linear pipeline."""
        if not self.is_linear():
            raise TypeError(
                "Pipeline.__or__ only works on linear pipelines; "
                "use Pipeline.from_dag for branching."
            )
        upstream = {src for src, _, _ in self.edges}
        tail = next(name for name in self.nodes if name not in upstream)
        name = _node_name(other, len(self.nodes))
        while name in self.nodes:
            name = f"{name}_{len(self.nodes)}"
        return Pipeline.from_dag({**self.nodes, name: DagNode(other, after=(tail,))})

    def is_linear(self) -> bool:
        """True if the DAG is ONE straight chain: each node ≤ 1 upstream and
        ≤ 1 downstream, AND exactly N-1 edges (connectivity — a multi-entry
        forest has ≤1 degrees everywhere yet is not a chain; chaining its
        disconnected nodes would silently pipe one entry into another).
        """
        if len(self.edges) != len(self.nodes) - 1:
            return False
        in_count: dict[str, int] = dict.fromkeys(self.nodes, 0)
        out_count: dict[str, int] = dict.fromkeys(self.nodes, 0)
        for src, dst, _ in self.edges:
            out_count[src] += 1
            in_count[dst] += 1
        return all(c <= 1 for c in in_count.values()) and all(c <= 1 for c in out_count.values())


def _node_name(stage: Stage[Any, Any], index: int) -> str:
    """Default node name from Stage's name, using stage_index when the name is empty."""
    base = stage.stage_name
    return base if base else f"stage_{index}"


def _validate_acyclic(
    nodes: dict[str, DagNode],
    edges: list[tuple[str, str, str]],
) -> None:
    """DFS cycle check. Raises ValueError if any cycle is found."""
    graph: dict[str, list[str]] = {n: [] for n in nodes}
    for src, dst, _ in edges:
        graph[src].append(dst)

    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = dict.fromkeys(nodes, WHITE)

    def visit(node: str, path: list[str]) -> None:
        color[node] = GRAY
        path.append(node)
        for neighbor in graph[node]:
            if color[neighbor] == GRAY:
                cycle = [*path[path.index(neighbor) :], neighbor]
                raise ValueError(f"Pipeline DAG has a cycle: {' -> '.join(cycle)}")
            if color[neighbor] == WHITE:
                visit(neighbor, path)
        path.pop()
        color[node] = BLACK

    for n in nodes:
        if color[n] == WHITE:
            visit(n, [])
