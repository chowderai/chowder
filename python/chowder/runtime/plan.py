"""Small primitives shared by backend-specific launch planners.

This module deliberately contains no model, provider, or lifecycle policy.  llama.cpp, ONNX
Runtime, and whisper.cpp do not have interchangeable launch mechanics; only canonical identity and
the requested/planned/effective status vocabulary are shared.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

PlanSource = Literal["conservative", "explicit", "fallback"]


def canonical_fingerprint(namespace: str, version: int, material: Any) -> str:
    """Hash one versioned, JSON-serializable decision identity.

    Including the namespace and format version prevents two planners with structurally similar
    payloads from accidentally sharing evidence.  Compact canonical JSON makes fingerprints stable
    across processes and Python mapping insertion order.
    """

    payload = {
        "namespace": namespace,
        "version": version,
        "material": material,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class PlanMetadata:
    """Backend-neutral decision provenance carried by an exact launch plan."""

    source: PlanSource
    requested: dict[str, Any]
    fingerprint: str
    explanation: dict[str, Any]
    fallback_reason: str | None = None

    def status(self, effective: dict[str, Any] | None = None) -> dict[str, Any]:
        fallback_reason = (
            effective.get("fallback_reason") if effective is not None else self.fallback_reason
        )
        return {
            "source": "fallback" if fallback_reason else self.source,
            "requested": dict(self.requested),
            "fingerprint": self.fingerprint,
            "explanation": dict(self.explanation),
            "fallback_reason": fallback_reason,
        }


__all__ = ["PlanMetadata", "PlanSource", "canonical_fingerprint"]
