"""Domain-neutral model provenance for the Rust-built AI output envelope.

``ModelProvenance`` carries the model name and full content hash resolved at model load.
Rust retains the full hash for integrity and emits its first 12 lowercase hexadecimal
characters as ``model_id``. Envelope construction and confidence semantics live in
``src/ai/envelope.rs``; this module imports neither PDF nor LLM implementation layers.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelProvenance:
    """The internal per-model provenance resolved at model selection/load rather than per row.

    ``model`` is stamped onto the public envelope. A valid computed content-SHA-256
    ``model_hash`` supplies its compact ``model_id``; the full hash remains internal. Both default
    to ``None`` when a stub or unresolved model has no exact provenance."""

    model: str | None = None
    model_hash: str | None = None
