"""Private workload identities behind Chowder's public AI function routes."""

from __future__ import annotations

from enum import StrEnum


class WorkloadId(StrEnum):
    """A separately planned local model workload, never a public configuration route."""

    EMBED = "embed"
    INFER_BOOLEAN = "infer_boolean"
    INFER_GENERAL = "infer_general"

    @property
    def operation(self) -> str:
        return "embed" if self is WorkloadId.EMBED else "infer"

    @property
    def route(self) -> str:
        """The public resident-target binding this private workload resolves through."""
        return "infer:bool" if self is WorkloadId.INFER_BOOLEAN else self.operation


__all__ = ["WorkloadId"]
