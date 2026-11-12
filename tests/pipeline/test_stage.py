"""Tests for the ``Stage`` ABC, ``StageProtocol``, and the ``@stage`` decorator."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from chowder.pipeline import (
    IdentityStage,
    MapStage,
    Stage,
    StageProtocol,
    stage,
)


def test_stage_subclass_runs() -> None:
    class Doubler(Stage[int, int]):
        def run(self, stream: Iterable[int]) -> Iterator[int]:
            for x in stream:
                yield x * 2

    s = Doubler()
    assert list(s.run([1, 2, 3])) == [2, 4, 6]


def test_stage_decorator_basic() -> None:
    @stage
    def add_one(stream: Iterable[int]) -> Iterator[int]:
        for x in stream:
            yield x + 1

    assert isinstance(add_one, Stage)
    assert list(add_one.run([1, 2, 3])) == [2, 3, 4]


def test_stage_decorator_with_kwargs() -> None:
    @stage(input_capacity=50)
    def stateful(stream: Iterable[int]) -> Iterator[int]:
        yield from stream

    assert isinstance(stateful, Stage)
    assert type(stateful).input_capacity == 50


def test_stage_class_attrs_have_defaults() -> None:
    class S(Stage[int, int]):
        def run(self, stream: Iterable[int]) -> Iterator[int]:
            yield from stream

    assert S.input_capacity == 100


def test_stage_subclass_can_override_class_attrs() -> None:
    class S(Stage[int, int]):
        input_capacity = 250

        def run(self, stream: Iterable[int]) -> Iterator[int]:
            yield from stream

    assert S.input_capacity == 250


def test_stage_protocol_satisfied_by_subclass() -> None:
    s: StageProtocol[int, int] = MapStage(lambda x: x + 1)
    assert s is not None


def test_identity_stage() -> None:
    s = IdentityStage[int]()
    assert list(s.run([1, 2, 3])) == [1, 2, 3]


def test_map_stage() -> None:
    s = MapStage[int, int](lambda x: x * 10)
    assert list(s.run([1, 2, 3])) == [10, 20, 30]


def test_stage_pipe_operator_creates_pipeline() -> None:
    from chowder.pipeline import Pipeline

    s1 = MapStage[int, int](lambda x: x + 1)
    s2 = MapStage[int, int](lambda x: x * 2)
    pipeline = s1 | s2

    assert isinstance(pipeline, Pipeline)
    assert pipeline.is_linear()
    assert len(pipeline.nodes) == 2


def test_stage_pipe_operator_chains() -> None:
    s1 = MapStage[int, int](lambda x: x + 1)
    s2 = MapStage[int, int](lambda x: x * 2)
    s3 = MapStage[int, int](lambda x: x - 3)
    pipeline = s1 | s2 | s3

    assert len(pipeline.nodes) == 3
    assert pipeline.is_linear()
