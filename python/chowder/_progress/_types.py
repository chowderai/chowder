"""Shared progress protocol types and identity/display helpers."""

from __future__ import annotations

import hashlib
import math
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol

ProgressMode = Literal["auto", "tty", "plain", "json", "off"]
ProgressScope = Literal["consume", "maintenance"]
ProgressEventType = Literal["started", "updated", "finished", "notice"]
ProgressStatus = Literal["running", "success", "failed", "cancelled"]
TerminationReason = Literal[
    "completed",
    "consumer_stopped",
    "limit_reached",
    "interrupt",
    "error",
]
type MetricValue = int | float | str | bool | None


def download_total(value: object) -> int | None:
    """Normalize a provider's unknown/invalid byte denominator, not a known empty phase."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    total = round(value)
    return total if total > 0 else None


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    """One query or phase lifecycle event, or a one-time query notice.

    Rendered output uses ``phase_id``, ``kind``, and the sanitized ``label``. ``sequence`` is
    monotonic in delivery order within one ``run_id``. ``scope`` distinguishes explicit query
    consumption from standalone maintenance that has no enclosing query lifecycle.

    ``metrics`` accumulate over the phase's life (a ``finished`` event carries the phase total; the
    query's ``finished`` carries every phase's metrics merged when the run is a query). **Each
    metric states its grain, because they differ and do NOT sum to ``completed``** — the AI
    counters are the reason: the engine dedups identical inputs within a batch and consults the
    results cache before calling a model, so "rows" and "things the model saw" are genuinely
    different quantities.

    Primary ``completed`` counts are semantic and phase-specific:

    - source readers count settled source objects (documents, images, videos, audio files, or MCAPs)
    - AI UDFs count input rows
    - one-shot model phases count models
    - managed artifact transfers count streamed bytes

    A multi-row source therefore never exposes its Arrow row shape as its primary unit. Video
    frames, audio windows, document pages, and text lines are secondary work metrics.

    Per ROW emitted or consumed:

    - ``rows_out`` — result rows delivered to the consumer (query phase only)
    - ``rows_read`` — source rows emitted by a non-document reader
    - ``error_rows`` — input rows whose final AI envelope has a non-null error, including
      duplicates and confidence-only errors with valid output; ordinary null inputs do not count
    - ``deduplicated_rows`` — rows collapsed onto an identical input within one batch
    - ``null_rows`` — rows with a null argument (a null envelope, never model work)

    Per DOCUMENT (deduped by source, so a multi-shard doc counts once):

    - ``pages`` is the exception — it sums over EVERY shard, so a sharded doc's page total is whole
    - ``cached_documents`` / ``parsed_documents`` / ``metadata_documents``

    Per MEDIA source:

    - ``frames`` / ``windows`` — emitted video/audio rows
    - ``media_seconds`` — input timeline duration actually processed; the renderer may humanize it

    Per MCAP source:

    - ``messages`` — message rows emitted by the native scan

    Per SOURCE settlement:

    - ``filtered_sources`` — rejected by a pushed source-manifest predicate before expensive work
    - ``skipped_sources`` — unreadable, oversize, or otherwise unusable sources

    Per CACHE unit:

    - ``cache_hits`` — distinct AI inputs or whole-media transcripts served from the persistent
      results cache; its phase fixes the grain (model input for AI, media source for readers)

    Per DISTINCT AI input (post-dedup, which is what the model actually sees):

    - ``input_tokens`` / ``input_token_observations`` — authoritative fresh prompt or embedding
      input-token totals and the number of results that supplied them
    - ``output_tokens`` / ``output_token_observations`` — authoritative fresh generated-token
      totals and the number of inference results that supplied them
    - ``tokens`` / ``token_observations`` — exact tokenization totals and the number of non-null
      rows that supplied them; every observation counter distinguishes zero from absent

    Per MODEL — two different quantities, which is why they are two names:

    - ``models_prepared`` / ``model_prepare_failures`` — AI RUNTIME builds. One per AI call site per
      query, warm ones included (an already-resident model still builds a runtime), so this counts
      preparation, not loading.
    - ``models_loaded`` / ``model_load_failures`` (kind ``model_load``, plus a ``model_route``
      string) — weights actually being loaded: the host spawning a server and waiting for it. This
      is what the interactive display shows, because it is the only one that ever costs time.

    Per ARTIFACT phase (descriptive scalar metadata, not counters or a query inventory):

    - ``artifact_name`` / ``artifact_origin`` / ``artifact_scope`` — the declared resource's name,
      origin, and file/group scope, shared across download, verification, and load
    - ``artifact_key`` — opaque source-coordinate correlation key, never content/cache identity
    - ``artifact_source`` — sanitized transport context when a transfer supplies it

    ``rate`` remains canonical primary units/second for machine consumers. For semantic item work,
    the interactive renderer presents its reciprocal as human-scaled time/item so notation never
    flips merely because a run crosses one item per second. Row UDFs also show the direct rate.
    Byte transfers retain the conventional bytes/second orientation.
    """

    completed: int
    total: int | None
    unit: str
    elapsed_s: float
    rate: float
    schema_version: int = 5
    run_id: str = ""
    sequence: int = 0
    event: ProgressEventType = "updated"
    status: ProgressStatus = "running"
    termination_reason: TerminationReason | None = None
    phase_id: str = ""
    kind: str = ""
    label: str = ""
    timestamp_s: float = 0.0
    metrics: Mapping[str, MetricValue] = field(default_factory=dict)
    scope: ProgressScope = "consume"


class ProgressSink(Protocol):
    """The small reporting interface shared by producers and native polling."""

    @property
    def run_id(self) -> str: ...

    def start(self) -> None: ...

    def announce_remote_ai(self) -> None: ...

    def start_phase(
        self,
        phase: str,
        *,
        total: int | None,
        unit: str,
        kind: str | None = None,
        label: str | None = None,
        phase_id: str | None = None,
        metrics: Mapping[str, MetricValue] | None = None,
        unique: bool = False,
    ) -> str: ...

    def advance(
        self,
        phase_id: str,
        n: int = 1,
        *,
        metrics: Mapping[str, MetricValue] | None = None,
    ) -> None: ...

    def mark_phase_termination(
        self,
        phase_id: str,
        termination_reason: TerminationReason,
    ) -> None: ...

    def finish_phase(
        self,
        phase_id: str,
        *,
        status: ProgressStatus = "success",
        termination_reason: TerminationReason | None = None,
        error: str | None = None,
    ) -> None: ...

    def advance_output(self, n: int) -> None: ...

    def close(
        self,
        *,
        status: ProgressStatus = "success",
        termination_reason: TerminationReason = "completed",
        error: str | None = None,
    ) -> None: ...


def safe_text(value: str) -> str:
    """Return a single-line, terminal-safe display string."""
    out: list[str] = []
    for char in value:
        if char == "\n":
            out.append("\\n")
        elif char == "\r":
            out.append("\\r")
        elif char == "\t":
            out.append(" ")
        elif unicodedata.category(char).startswith("C"):
            out.append("?")
        else:
            out.append(char)
    return "".join(out).strip()


def safe_kind(value: str) -> str:
    """Normalize a phase kind for stable machine identifiers."""
    safe = "".join(
        char if (char.isascii() and char.isalnum()) or char == "_" else "_"
        for char in value.lower()
    )
    return safe.strip("_") or "phase"


def stable_phase_id(kind: str, identity: str) -> str:
    """Build a compact deterministic identifier without exposing ``identity``."""
    digest = hashlib.sha256(identity.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"{safe_kind(kind)}.{digest}"
