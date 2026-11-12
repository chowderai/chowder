"""Domain-neutral pipeline integration using integer payloads.

Explode lists, double each child and reduce by parent without importing PDF code.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from chowder.pipeline import Pipeline, Stage, WorkUnit


class IntListExplode(Stage[WorkUnit[list[int]], WorkUnit[int]]):
    """Explode one parent into ordered children with parent_id, sequence, and
    total_in_parent set as in DecomposeStage. See engine-architecture.md,
    "Grain transitions", for the production contract."""

    def run(self, stream: Iterable[WorkUnit[list[int]]]) -> Iterator[WorkUnit[int]]:
        for parent in stream:
            children = list(parent.payload)
            for i, payload in enumerate(children):
                yield WorkUnit(
                    payload=payload,
                    parent_id=parent.unit_id,
                    sequence=i,
                    total_in_parent=len(children),
                )


class SumReduce(Stage[WorkUnit[int], WorkUnit[int]]):
    """Grain-fixture reduce: buffer by parent_id, emit the sum at the fence (the
    plain-Stage sibling of IntListExplode above; ReducerStage is the
    canonical production reduce)."""

    def run(self, stream: Iterable[WorkUnit[int]]) -> Iterator[WorkUnit[int]]:
        buffers: dict[str, list[WorkUnit[int]]] = {}
        for unit in stream:
            buf = buffers.setdefault(unit.parent_id, [])
            buf.append(unit)
            if len(buf) >= unit.total_in_parent:
                yield WorkUnit(
                    payload=sum(u.payload for u in buf),
                    parent_id=unit.parent_id,
                    sequence=0,
                    total_in_parent=1,
                )
                del buffers[unit.parent_id]


class DoubleEachUnit(Stage[WorkUnit[int], WorkUnit[int]]):
    """Stand-in for per-item processing work (e.g., per-page parsing).

    Because the explode/reduce primitives use WorkUnit metadata for routing,
    the per-item Stage can't naively use MapStage(int → int) — it must keep
    parent_id and sequence intact while transforming the payload.
    """

    def run(self, stream: Iterable[WorkUnit[int]]) -> Iterator[WorkUnit[int]]:
        for unit in stream:
            yield WorkUnit(
                payload=unit.payload * 2,
                parent_id=unit.parent_id,
                sequence=unit.sequence,
                total_in_parent=unit.total_in_parent,
                metadata=unit.metadata,
                unit_id=unit.unit_id,
            )


def test_demo_pipeline_composes() -> None:
    explode = IntListExplode()
    process = DoubleEachUnit()
    reduce_stage = SumReduce()

    pipeline = Pipeline.linear([explode, process, reduce_stage])

    assert len(pipeline.nodes) == 3
    assert len(pipeline.edges) == 2
    assert pipeline.is_linear()


def test_demo_pipeline_runs_via_manual_chaining() -> None:
    """Sprint E1 acceptance: end-to-end on WorkUnit[int].

    When this was written no pipeline driver existed yet (Sprint E2), so it chains the Stage
    generators by hand ; the current runtime instead uses bounded flume channels and stage
    threads. It is kept because it isolates the primitives from the driver.

    The point of this test: prove the engine primitives are sufficient to
    express a working multi-grain streaming pipeline with zero PDF code.
    """
    sources: list[WorkUnit[list[int]]] = [
        WorkUnit(payload=[1, 2, 3], parent_id="dataset"),
        WorkUnit(payload=[10, 20], parent_id="dataset"),
    ]

    explode = IntListExplode()
    process = DoubleEachUnit()
    reduce_stage = SumReduce()

    out = list(reduce_stage.run(process.run(explode.run(iter(sources)))))

    assert len(out) == 2
    payload_by_parent = {u.parent_id: u.payload for u in out}
    # First doc: [1,2,3] doubled = [2,4,6], summed = 12
    # Second doc: [10,20] doubled = [20,40], summed = 60
    assert sorted(payload_by_parent.values()) == [12, 60]


def test_demo_pipeline_runs_via_the_native_runtime() -> None:
    """Same demo, but driven by the real thing — the native ``flume`` runtime, one OS thread per
    Stage over bounded channels. This is what the hand-chained variant above is a model OF: the
    manual chain proves the primitives compose, this proves the driver runs them.
    """
    from chowder._native import run_pipeline

    sources: list[WorkUnit[list[int]]] = [
        WorkUnit(payload=[1, 2, 3], parent_id="d"),
    ]
    pipeline = Pipeline.linear([IntListExplode(), DoubleEachUnit(), SumReduce()])

    results = list(run_pipeline(pipeline, iter(sources)))

    assert len(results) == 1
    assert results[0].payload == 12


def test_demo_pipeline_uses_no_pdf_code() -> None:
    """Belt + suspenders: scan this module's source for any ``chowder.pdf`` imports.

    Combined with ``tests/test_layer_discipline.py``, this demonstrates that
    a pipeline built entirely from engine primitives works without the PDF
    layer for this integer pipeline, independently of PDF code.
    """
    import ast
    from pathlib import Path

    source = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=__file__)

    pdf_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("chowder.pdf"):
                    pdf_imports.append(alias.name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.startswith("chowder.pdf")
        ):
            pdf_imports.append(node.module)

    assert not pdf_imports, (
        f"demo pipeline test should use no chowder.pdf code; found imports of: {pdf_imports}"
    )
