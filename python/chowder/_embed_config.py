"""Import-light ``EmbedConfig`` definition, re-exported from the root package.

Keep this module stdlib-only so constructing configuration does not load the model stack.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EmbedConfig:
    """Output shaping for ``embed``; model and server selection remain engine-owned."""

    normalize: bool = True
    """L2-normalize vectors so dot product equals cosine similarity."""
