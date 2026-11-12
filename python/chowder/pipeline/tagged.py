"""``Tagged[T]`` — the branching mechanism.

A Stage emits ``Tagged(channel, value)`` to route to a specific downstream
successor. The native runtime demuxes per channel into separate output channels;
downstream Stages subscribe by channel name in the Pipeline composition.

See ``python/chowder/pipeline/pipeline.py``, "Tagged routing".
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Tagged[T]:
    """A value tagged for routing to a named output channel.

    Stage authors yield ``Tagged(channel, value)``; the runtime routes it to
    the queue named ``channel``. The downstream Stage sees the unwrapped
    value — it doesn't know it was routed.
    """

    channel: str
    value: T
