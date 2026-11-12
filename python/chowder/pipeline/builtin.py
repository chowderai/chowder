"""Reference Stage implementations: ``IdentityStage``, ``MapStage``, ``BroadcastStage``.

Useful for testing the engine and as building blocks in user pipelines that
don't need anything fancier.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

from chowder.pipeline.stage import Stage
from chowder.pipeline.tagged import Tagged


class IdentityStage[T](Stage[T, T]):
    """Pass-through. Useful as a placeholder or a test scaffold."""

    def run(self, stream: Iterable[T]) -> Iterator[T]:
        yield from stream


class MapStage[T_in, T_out](Stage[T_in, T_out]):
    """Apply a function to each item; yield the result."""

    def __init__(self, fn: Callable[[T_in], T_out]) -> None:
        self._fn = fn

    def run(self, stream: Iterable[T_in]) -> Iterator[T_out]:
        for item in stream:
            yield self._fn(item)


class BroadcastStage[T](Stage[T, Tagged[T]]):
    """Broadcast each item to every named channel.

    Useful for fan-out (multiple downstream Stages each see every item).
    Compare with a normal Router that emits each item to exactly one channel.
    """

    def __init__(self, channels: list[str]) -> None:
        if not channels:
            raise ValueError("BroadcastStage requires at least one channel")
        self._channels = list(channels)

    def run(self, stream: Iterable[T]) -> Iterator[Tagged[T]]:
        for item in stream:
            for channel in self._channels:
                yield Tagged(channel=channel, value=item)
