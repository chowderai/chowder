"""``Stage`` — the engine's foundational composition primitive.

A Stage is a typed, streaming transformation: takes ``Iterable[T_in]``, yields
``Iterable[T_out]``. Stages compose via Pipeline; Stages communicate ONLY via
channels — the native runtime (``src/pipeline_rt.rs``) runs each Stage on its own
OS thread and owns the plumbing, so a Stage never touches a channel itself.

Three forms:

1. **Stateful: subclass `Stage` ABC.** For Stages that hold state across the
   stream (Reducer, Router, anything with side-effecting init).
2. **Stateless: ``@stage`` decorator on a generator function.** Most user code.
3. **Protocol: structural typing.** Accepts objects with ``input_capacity`` and ``run()``
   without subclassing; ``@stage`` adapts generator functions to Stage objects.

See ``python/chowder/pipeline/pipeline.py``, "Core types" → "Stage[I, O]".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, ClassVar, Protocol

if TYPE_CHECKING:
    from chowder.pipeline.pipeline import Pipeline


class Stage[T_in, T_out](ABC):
    """ABC for a streaming transformation. See module docstring."""

    input_capacity: ClassVar[int] = 100
    """Bounded channel capacity for this Stage's input. Backpressure: when full,
    an upstream send blocks. Default 100 is a starting point; override for
    Stages that benefit from larger or smaller buffering.
    """

    @abstractmethod
    def run(self, stream: Iterable[T_in]) -> Iterable[T_out]:
        """Take an input stream; yield output items.

        For generic stages, the runtime invokes this once per execution with a generator that
        pulls from the input queue. Implementers should ``yield`` items as
        they're produced; do not buffer the entire input. Use ``yield from``
        when delegating to another generator. Native-marked stages use item/finish bridges
        instead of invoking Python ``run()``.
        """

    @property
    def stage_name(self) -> str:
        """Short identifier used in error envelopes and logs. Defaults to the
        class name; override or set on instance for compositions.
        """
        return type(self).__name__

    def __or__[U](self, other: Stage[T_out, U]) -> Pipeline:
        # Imported here to break the cycle: pipeline.py imports Stage.
        from chowder.pipeline.pipeline import Pipeline

        return Pipeline.linear([self, other])


class StageProtocol[T_in, T_out](Protocol):
    """Structural-typing version of Stage. Useful for type-checking objects
    with ``input_capacity`` and ``run()`` without subclassing the ABC.
    """

    input_capacity: int

    def run(self, stream: Iterable[T_in]) -> Iterable[T_out]: ...


def stage[T_in, T_out](
    fn: Callable[[Iterable[T_in]], Iterable[T_out]] | None = None,
    /,
    *,
    input_capacity: int = 100,
) -> (
    Stage[T_in, T_out] | Callable[[Callable[[Iterable[T_in]], Iterable[T_out]]], Stage[T_in, T_out]]
):
    """Decorator that wraps a generator function as a Stage instance.

    Usage::

        @stage
        def add_one(stream):
            for item in stream:
                yield item + 1

        @stage(input_capacity=50)
        def stateful_thing(stream):
            ...

    The wrapped function becomes a Stage *instance* (not a class), ready to
    slot into a Pipeline.
    """

    def wrap(
        f: Callable[[Iterable[T_in]], Iterable[T_out]],
    ) -> Stage[T_in, T_out]:
        class _DecoratedStage(Stage[T_in, T_out]):
            def run(self, stream: Iterable[T_in]) -> Iterable[T_out]:
                return f(stream)

            @property
            def stage_name(self) -> str:
                return f.__name__

        _DecoratedStage.input_capacity = input_capacity
        _DecoratedStage.__name__ = f.__name__
        _DecoratedStage.__qualname__ = f"stage({f.__qualname__})"
        return _DecoratedStage()

    if fn is None:
        return wrap
    return wrap(fn)
