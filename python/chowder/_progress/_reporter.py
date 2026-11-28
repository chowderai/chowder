"""Thread-safe progress reporters and event aggregation."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from chowder._progress._renderers import effective_progress_mode, make_renderer
from chowder._progress._types import (
    MetricValue,
    ProgressEvent,
    ProgressEventType,
    ProgressMode,
    ProgressScope,
    ProgressSink,
    ProgressStatus,
    TerminationReason,
    safe_kind,
    safe_text,
    stable_phase_id,
)

_log = logging.getLogger("chowder.progress")


@dataclass
class _Phase:
    phase_id: str
    kind: str
    label: str
    total: int | None
    unit: str
    started: float
    completed: int = 0
    metrics: dict[str, MetricValue] = field(default_factory=dict)
    termination_reason: TerminationReason | None = None
    last_update_emitted: float = 0.0


def _note_denominator_drift(
    phase: _Phase, status: ProgressStatus, reason: TerminationReason
) -> None:
    """Safety valve for a bar that lied: a phase that ran to completion must land exactly on its
    declared total.

    Totals are plan-time facts (exact DataFusion statistics) while ``completed`` is the work
    actually observed, so a mismatch under ``termination_reason="completed"`` means some evaluation
    path skipped or repeated rows the declaration did not account for (a new lazy-evaluation seam
    after a DataFusion upgrade, for example). Progress must never break or noisily decorate a
    successful query, so this only logs at debug level; the tokenizer sentinel test asserts the same
    invariant loudly.
    """
    if status != "success" or reason != "completed" or phase.total is None:
        return
    if phase.completed != phase.total:
        _log.debug(
            "phase_id=%r kind=%s label=%r finished at %d/%d %s with "
            "termination_reason='completed'; its declared total did not match the work observed",
            phase.phase_id,
            phase.kind,
            phase.label,
            phase.completed,
            phase.total,
            phase.unit,
        )


class ProgressReporter:
    """Thread-safe event hub shared by sources and counted UDF phases.

    Consume runs emit an outer query lifecycle. Maintenance runs retain identical child-phase
    events and rendering without inventing an enclosing query.
    """

    def __init__(
        self,
        *,
        mode: ProgressMode = "auto",
        scope: ProgressScope = "consume",
    ) -> None:
        mode = effective_progress_mode(mode)
        self._renderer = make_renderer(mode)
        # State transitions and delivery share one lock: shutdown must not overtake an event
        # whose phase was already added, advanced, or removed. Reentrancy permits sink callbacks.
        self._lock = threading.RLock()
        self._renderer_closed = False
        self._phases: dict[str, _Phase] = {}
        self._finished_metrics: dict[str, MetricValue] = {}
        self._phase_instances: dict[str, int] = {}
        self._query_lifecycle = scope != "maintenance"
        self._run_id = f"{'q' if self._query_lifecycle else 'm'}_{uuid.uuid4().hex}"
        self._scope = scope
        self._started = time.monotonic()
        self._query_started = False
        self._closed = False
        self._output_rows = 0
        # Tqdm deliberately has no query-level bar. Avoid manufacturing lifecycle objects that its
        # first branch discards; plain/json retain the machine-readable query framing and summary.
        self._query_lifecycle_events = mode in {"plain", "json", "off"}
        self._phase_update_interval = 1.0 if mode in {"plain", "json"} else 0.1
        if mode == "off":
            # Direct `off` construction is a recording seam; production uses NullReporter.
            self._phase_update_interval = 0.0
        self._sequence = 0

    @property
    def run_id(self) -> str:
        return self._run_id

    def _event(
        self,
        phase: _Phase,
        *,
        event: ProgressEventType,
        status: ProgressStatus = "running",
        termination_reason: TerminationReason | None = None,
    ) -> ProgressEvent:
        elapsed = max(time.monotonic() - phase.started, 0.0)
        return ProgressEvent(
            completed=phase.completed,
            total=phase.total,
            unit=phase.unit,
            elapsed_s=elapsed,
            rate=(phase.completed / elapsed) if elapsed > 0 else 0.0,
            run_id=self._run_id,
            event=event,
            status=status,
            termination_reason=termination_reason,
            phase_id=phase.phase_id,
            kind=phase.kind,
            label=phase.label,
            timestamp_s=time.time(),
            metrics=dict(phase.metrics),
            scope=self._scope,
        )

    def _emit(self, event: ProgressEvent) -> None:
        """Serialize delivery, assign sequence numbers, and isolate observer failures."""
        with self._lock:
            if self._renderer_closed:
                return
            self._sequence += 1
            event = replace(event, sequence=self._sequence)
            try:
                self._renderer.emit(event)
            except Exception as exc:
                _log.warning("renderer raised %r; disabling display", exc)
                self._close_renderer()

    def _close_renderer(self) -> None:
        """Close once under the reporter lock, including failure and reentrant cleanup."""
        if not self._renderer_closed:
            self._renderer_closed = True
            with contextlib.suppress(Exception):
                self._renderer.close()

    def start(self) -> None:
        with self._lock:
            if self._query_started or self._closed:
                return
            self._query_started = True
            if not self._query_lifecycle or not self._query_lifecycle_events:
                return
            query = _Phase(
                phase_id="query",
                kind="query",
                label="Chowder query",
                total=None,
                unit="row",
                started=self._started,
            )
            event = self._event(query, event="started")
            self._emit(event)

    def announce_remote_ai(self) -> None:
        with self._lock:
            if self._closed:
                return
            notice = _Phase(
                phase_id="query",
                kind="query",
                label="Running AI compute on the remote server",
                total=None,
                unit="row",
                started=self._started,
                completed=self._output_rows,
            )
            self._emit(self._event(notice, event="updated"))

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
    ) -> str:
        self.start()
        resolved_kind = safe_kind(kind or phase.lower())
        base_id = phase_id or stable_phase_id(resolved_kind, phase)
        with self._lock:
            if self._closed:
                return base_id
            if unique:
                instance = self._phase_instances.get(base_id, 0) + 1
                self._phase_instances[base_id] = instance
                resolved_id = base_id if instance == 1 else f"{base_id}.{instance}"
            else:
                resolved_id = base_id
            existing = self._phases.get(resolved_id)
            if existing is not None:
                existing.total = total
                changed = False
                if label is not None:
                    safe_label = safe_text(label)
                    if safe_label and safe_label != existing.label:
                        existing.label = safe_label
                        changed = True
                if metrics:
                    existing.metrics.update(metrics)
                event = self._event(existing, event="updated") if changed else None
            else:
                item = _Phase(
                    phase_id=resolved_id,
                    kind=resolved_kind,
                    label=safe_text(label or phase) or resolved_kind.replace("_", " ").title(),
                    total=total,
                    unit=unit,
                    started=time.monotonic(),
                    metrics=dict(metrics or {}),
                )
                self._phases[resolved_id] = item
                event = self._event(item, event="started")
            if event is not None:
                self._emit(event)
        return resolved_id

    def advance(
        self,
        phase_id: str,
        n: int = 1,
        *,
        metrics: Mapping[str, MetricValue] | None = None,
    ) -> None:
        with self._lock:
            phase = self._phases.get(phase_id)
            if phase is None or self._closed:
                return
            phase.completed += max(0, n)
            if metrics:
                _merge_metrics(phase.metrics, metrics)
            now = time.monotonic()
            if now - phase.last_update_emitted < self._phase_update_interval:
                event = None
            else:
                phase.last_update_emitted = now
                event = self._event(phase, event="updated")
            if event is not None:
                self._emit(event)

    def advance_output(self, n: int) -> None:
        if n <= 0 or not self._query_lifecycle_events:
            return
        self.start()
        with self._lock:
            if self._closed:
                return
            self._output_rows += n

    def mark_phase_termination(
        self,
        phase_id: str,
        termination_reason: TerminationReason,
    ) -> None:
        """Remember a source-execution terminal fact until the phase can close safely.

        A pushed LIMIT can be known before bounded in-flight workers have stopped. Recording the
        reason separately lets those workers finish accounting without keeping the final event
        ambiguous. Query failure/cancellation still takes precedence at :meth:`close`.
        """
        with self._lock:
            phase = self._phases.get(phase_id)
            if phase is None or self._closed:
                return
            phase.termination_reason = termination_reason

    def finish_phase(
        self,
        phase_id: str,
        *,
        status: ProgressStatus = "success",
        termination_reason: TerminationReason | None = None,
        error: str | None = None,
    ) -> None:
        """Finish one independently meaningful phase before the query itself ends.

        Downloads may fail and fall back while the query succeeds, and model loads should close as
        soon as loading returns. Their status therefore cannot be inferred from the eventual query
        status.
        """
        with self._lock:
            if self._closed:
                return
            phase = self._phases.pop(phase_id, None)
            if phase is None:
                return
            if error is not None:
                phase.metrics["error"] = safe_text(error)
            _merge_metrics(self._finished_metrics, _numeric(phase.metrics))
            if termination_reason is not None:
                phase_reason = termination_reason
            elif status == "success":
                phase_reason = phase.termination_reason or "completed"
            else:
                phase_reason = "error"
            _note_denominator_drift(phase, status, phase_reason)
            event = self._event(
                phase,
                event="finished",
                status=status,
                termination_reason=phase_reason,
            )
            self._emit(event)

    def close(
        self,
        *,
        status: ProgressStatus = "success",
        termination_reason: TerminationReason = "completed",
        error: str | None = None,
    ) -> None:
        self.start()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            aggregate: dict[str, MetricValue] = {"rows_out": self._output_rows}
            _merge_metrics(aggregate, self._finished_metrics)
            phase_events: list[ProgressEvent] = []
            for phase in self._phases.values():
                # Aggregate only numeric metrics; labels remain attached to their phases.
                _merge_metrics(aggregate, _numeric(phase.metrics))
                phase_reason = termination_reason
                if status == "success" and phase.termination_reason is not None:
                    # An execution-authored fact is stronger than count inference. In particular an
                    # unknown-total source can report a pushed LIMIT even though it has no
                    # denominator. Query failure/cancellation still wins through `status` above.
                    phase_reason = phase.termination_reason
                _note_denominator_drift(phase, status, phase_reason)
                phase_events.append(
                    # Phase-only consumers still need the termination reason.
                    self._event(
                        phase,
                        event="finished",
                        status=status,
                        termination_reason=phase_reason,
                    )
                )
            if error is not None:
                aggregate["error"] = safe_text(error)
            query_event: ProgressEvent | None = None
            if self._query_lifecycle and self._query_lifecycle_events:
                query = _Phase(
                    phase_id="query",
                    kind="query",
                    label="Chowder query",
                    total=None,
                    unit="row",
                    started=self._started,
                    completed=self._output_rows,
                    metrics=aggregate,
                )
                query_event = self._event(
                    query,
                    event="finished",
                    status=status,
                    termination_reason=termination_reason,
                )
            # Final events still reach the renderer after _closed stops producers. Delivery and
            # renderer shutdown stay in the same critical section as the terminal state change.
            for event in phase_events:
                self._emit(event)
            if query_event is not None:
                self._emit(query_event)
            self._close_renderer()


def _numeric(metrics: Mapping[str, MetricValue]) -> dict[str, MetricValue]:
    """The summable subset of a phase's metrics — see the aggregate in
    :meth:`ProgressReporter.close`."""
    return {
        name: value
        for name, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _merge_metrics(target: dict[str, MetricValue], updates: Mapping[str, MetricValue]) -> None:
    for name, value in updates.items():
        old = target.get(name, 0)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and isinstance(old, (int, float))
            and not isinstance(old, bool)
        ):
            target[name] = old + value
        else:
            target[name] = value


class NullReporter:
    """The zero-cost implementation used when progress display is disabled."""

    @property
    def run_id(self) -> str:
        return ""

    def start(self) -> None:
        return

    def announce_remote_ai(self) -> None:
        return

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
    ) -> str:
        del phase, total, unit, kind, label, metrics, unique
        return phase_id or ""

    def advance(
        self,
        phase_id: str,
        n: int = 1,
        *,
        metrics: Mapping[str, MetricValue] | None = None,
    ) -> None:
        del phase_id, n, metrics
        return

    def advance_output(self, n: int) -> None:
        del n
        return

    def mark_phase_termination(
        self,
        phase_id: str,
        termination_reason: TerminationReason,
    ) -> None:
        del phase_id, termination_reason
        return

    def finish_phase(
        self,
        phase_id: str,
        *,
        status: ProgressStatus = "success",
        termination_reason: TerminationReason | None = None,
        error: str | None = None,
    ) -> None:
        del phase_id, status, termination_reason, error
        return

    def close(
        self,
        *,
        status: ProgressStatus = "success",
        termination_reason: TerminationReason = "completed",
        error: str | None = None,
    ) -> None:
        del status, termination_reason, error
        return


def make_reporter(
    *,
    mode: ProgressMode = "off",
    scope: ProgressScope = "consume",
) -> ProgressSink:
    if mode == "off":
        return NullReporter()
    return ProgressReporter(mode=mode, scope=scope)
