"""Failure-isolated phase operations shared by progress producers."""

from __future__ import annotations

import logging
from collections.abc import Mapping

from chowder._cancel import QueryCancelledError
from chowder._progress._reporter import NullReporter
from chowder._progress._routing import ProgressRouter, _ProgressTarget
from chowder._progress._types import MetricValue, ProgressSink, ProgressStatus, TerminationReason

_log = logging.getLogger("chowder.progress")


def resolve_reporter(progress: _ProgressTarget) -> ProgressSink:
    """Resolve whatever a loader happens to hold into a reporter it can call unconditionally.

    Long-lived providers carry a ``ProgressRouter`` and resolve it from the current execution;
    query-local pipelines may already carry a concrete sink. No caller can observe or overwrite an
    unrelated drain's reporter."""
    reporter = progress._resolve_current() if isinstance(progress, ProgressRouter) else progress
    return reporter if reporter is not None else NullReporter()


def _finish_phase(
    reporter: ProgressSink,
    phase_id: str,
    *,
    status: ProgressStatus = "success",
    termination_reason: TerminationReason | None = None,
    error: str | None = None,
) -> None:
    """Finish a phase through the current sink contract, isolating observer failures."""
    try:
        reporter.finish_phase(
            phase_id,
            status=status,
            termination_reason=termination_reason,
            error=error,
        )
    except Exception as exc:
        _log.warning(
            "reporter finish_phase raised %r; ignoring observer failure",
            exc,
        )


def _mark_phase_termination(
    reporter: ProgressSink,
    phase_id: str,
    termination_reason: TerminationReason,
) -> None:
    """Persist a terminal phase fact without letting an observer affect source execution."""
    try:
        reporter.mark_phase_termination(phase_id, termination_reason)
    except Exception as exc:
        _log.warning(
            "reporter mark_phase_termination raised %r; ignoring observer failure",
            exc,
        )


def _start_phase(
    reporter: ProgressSink,
    phase: str,
    *,
    total: int | None,
    unit: str,
    kind: str,
    label: str,
    phase_id: str,
    metrics: Mapping[str, MetricValue] | None = None,
) -> str | None:
    """Start an observer phase without allowing a custom sink to affect execution."""
    try:
        return reporter.start_phase(
            phase,
            total=total,
            unit=unit,
            kind=kind,
            label=label,
            phase_id=phase_id,
            metrics=metrics,
            unique=True,
        )
    except Exception as exc:
        _log.warning(
            "reporter start_phase raised %r; ignoring observer failure",
            exc,
        )
        return None


def _advance_phase(
    reporter: ProgressSink,
    phase_id: str | None,
    n: int,
    *,
    metrics: Mapping[str, MetricValue] | None = None,
) -> None:
    """Advance an observer phase without allowing a custom sink to affect execution."""
    if phase_id is None:
        return
    try:
        reporter.advance(phase_id, n, metrics=metrics)
    except Exception as exc:
        _log.warning(
            "reporter advance raised %r; ignoring observer failure",
            exc,
        )


def _exception_outcome(exc_type: object) -> tuple[ProgressStatus, TerminationReason]:
    """Classify an exceptional phase exit exactly as the enclosing drain does."""
    if not isinstance(exc_type, type):
        return "failed", "error"
    if issubclass(exc_type, KeyboardInterrupt):
        return "cancelled", "interrupt"
    if issubclass(exc_type, InterruptedError):
        # QueryCancelledError deliberately subclasses InterruptedError, while the superclass also
        # represents ordinary EINTR-mapped I/O failures.
        if issubclass(exc_type, QueryCancelledError):
            return "cancelled", "interrupt"
        return "failed", "error"
    if issubclass(exc_type, GeneratorExit):
        return "cancelled", "consumer_stopped"
    return "failed", "error"
