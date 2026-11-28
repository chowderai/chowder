"""Execution-drain ownership for reporters and native counter monitoring."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Protocol

from chowder._progress._native import RowMonitor, UdfSnapshot
from chowder._progress._phases import _exception_outcome
from chowder._progress._routing import ProgressRouter
from chowder._progress._types import (
    ProgressScope,
    ProgressSink,
    ProgressStatus,
    TerminationReason,
)

_log = logging.getLogger("chowder.progress")


class _NativeSourceProgress(Protocol):
    def snapshot(self) -> dict[str, tuple[int, ...]]: ...


class ExecutionProgress:
    """Own one execution's reporter, router binding, and optional native-counter monitor."""

    def __init__(
        self,
        router: ProgressRouter,
        snapshot: UdfSnapshot,
        *,
        execution_id: int,
        scope: ProgressScope = "consume",
        counted: bool,
        native_source: bool,
        source_progress: _NativeSourceProgress | None,
        remote_ai_dispatched: Callable[[], bool] | None = None,
    ) -> None:
        self._router = router
        self._execution_id = execution_id
        self._scope = scope
        self._snapshot = snapshot
        self._counted = counted
        self._native_source = native_source
        self._source_progress = source_progress
        self._remote_ai_dispatched = remote_ai_dispatched
        self._reporter: ProgressSink | None = None
        self._monitor: RowMonitor | None = None
        self._track_output = False
        self._pending_output_rows = 0

    def __enter__(self) -> ExecutionProgress:
        config = self._router.config
        if config.effective_mode == "off":
            return self
        try:
            reporter = config.reporter(scope=self._scope)
        except Exception as exc:
            _log.warning(
                "reporter failed to construct (%r); continuing without telemetry",
                exc,
            )
            return self
        try:
            self._router._publish(self._execution_id, reporter)
        except Exception as exc:
            _log.warning(
                "reporter failed to bind to execution (%r); continuing without telemetry",
                exc,
            )
            return self
        try:
            reporter.start()
        except Exception as exc:
            self._router._withdraw(self._execution_id, reporter)
            _log.warning(
                "reporter failed to start (%r); continuing without telemetry",
                exc,
            )
            return self
        self._reporter = reporter
        self._track_output = config.effective_mode in {"plain", "json"}
        if self._counted or self._native_source or self._remote_ai_dispatched is not None:
            try:
                self._monitor = RowMonitor(
                    self._snapshot if self._counted else None,
                    self._reporter,
                    source_snapshot=(
                        self._source_progress.snapshot
                        if self._native_source and self._source_progress is not None
                        else None
                    ),
                    remote_ai_dispatched=self._remote_ai_dispatched,
                )
                self._monitor.start()
            except Exception as exc:
                self._monitor = None
                _log.warning(
                    "native progress monitor failed to start (%r); "
                    "continuing without native telemetry",
                    exc,
                )
        return self

    def advance_output(self, rows: int) -> None:
        if not self._track_output or self._reporter is None or rows <= 0:
            return
        self._pending_output_rows += rows

    @property
    def tracks_output(self) -> bool:
        """Whether this renderer retains the query's final output-row count."""
        return self._track_output

    def _flush_output(self) -> None:
        reporter = self._reporter
        rows, self._pending_output_rows = self._pending_output_rows, 0
        if reporter is not None and rows > 0:
            reporter.advance_output(rows)

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        del traceback
        if self._monitor is not None:
            try:
                self._monitor.stop()
            except Exception as monitor_error:
                _log.warning(
                    "native progress monitor failed to stop (%r)",
                    monitor_error,
                )
            self._monitor = None
        if self._reporter is None:
            return
        # `issubclass`, not `is`: a consumer's own KeyboardInterrupt/GeneratorExit subclass and a
        # QueryCancelledError subclass must retain their control-flow classification.
        if exc_type is None:
            status: ProgressStatus = "success"
            reason: TerminationReason = "completed"
        else:
            status, reason = _exception_outcome(exc_type)
        reporter = self._reporter
        try:
            self._flush_output()
        except Exception as output_error:
            _log.warning("reporter failed to flush output (%r)", output_error)
        # Withdraw before closing so late loaders cannot receive a terminal reporter.
        self._router._withdraw(self._execution_id, reporter)
        try:
            reporter.close(
                status=status,
                termination_reason=reason,
                error=type(exc).__name__ if exc is not None else None,
            )
        except Exception as close_error:
            _log.warning("reporter failed to close (%r)", close_error)
        finally:
            self._reporter = None
            self._track_output = False
