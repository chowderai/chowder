"""Progress configuration and execution-scoped reporter routing."""

from __future__ import annotations

import logging
import threading
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field

from chowder._cancel import current_cancel_token
from chowder._config import env_choice
from chowder._progress._renderers import effective_progress_mode
from chowder._progress._reporter import make_reporter
from chowder._progress._types import ProgressMode, ProgressScope, ProgressSink

_log = logging.getLogger("chowder.progress")

PROGRESS_ENV_VAR = "CHOWDER_PROGRESS"

_PROGRESS_VALUES: Mapping[str, ProgressMode] = {
    "0": "off",
    "false": "off",
    "no": "off",
    "off": "off",
    "1": "auto",
    "true": "auto",
    "yes": "auto",
    "on": "auto",
    "auto": "auto",
    "tty": "tty",
    "plain": "plain",
    "json": "json",
}


def resolve_progress_mode(explicit: bool | str | None) -> ProgressMode:
    """Resolve an explicit mode or ``CHOWDER_PROGRESS`` using Chowder's shared env policy."""
    value: bool | str = (
        explicit
        if explicit is not None
        else env_choice(PROGRESS_ENV_VAR, "auto", _PROGRESS_VALUES, blank="off")
    )
    if isinstance(value, bool):
        return "auto" if value else "off"
    normalized = value.strip().lower()
    if not normalized:
        return "off"
    if normalized in _PROGRESS_VALUES:
        return _PROGRESS_VALUES[normalized]
    raise ValueError(f"invalid progress mode {value!r}; expected auto, tty, plain, json, or off")


@dataclass(frozen=True, slots=True)
class ProgressConfig:
    """Progress settings shared with providers without retaining the Engine."""

    mode: ProgressMode = "off"

    @property
    def effective_mode(self) -> ProgressMode:
        return effective_progress_mode(self.mode)

    def reporter(self, *, scope: ProgressScope = "consume") -> ProgressSink:
        return make_reporter(mode=self.effective_mode, scope=scope)


_INERT = ProgressConfig()


@dataclass
class ProgressRouter:
    """Engine-independent leaf routing work to the reporter for its exact execution.

    Providers and cached model pipelines retain this object for the Engine lifetime, but reporters
    live only for one drain. The stable execution id comes from Chowder's existing query context;
    concurrent and retained drains therefore occupy separate dictionary entries instead of
    replacing one process-wide "current reporter" slot.
    """

    config: ProgressConfig = _INERT
    # Routing is a weak index; the drain remains the reporter's sole lifetime owner.
    _active: weakref.WeakValueDictionary[int, ProgressSink] = field(
        default_factory=weakref.WeakValueDictionary, init=False, repr=False
    )
    _reported_route_gaps: set[str] = field(default_factory=set, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def _publish(self, execution_id: int, reporter: ProgressSink) -> None:
        with self._lock:
            if execution_id in self._active:
                raise RuntimeError(f"progress run {execution_id} is already active")
            self._active[execution_id] = reporter

    def _withdraw(self, execution_id: int, reporter: ProgressSink) -> None:
        with self._lock:
            if self._active.get(execution_id) is reporter:
                self._active.pop(execution_id, None)

    def reporter_for(self, execution_id: int | None = None) -> ProgressSink | None:
        if execution_id is None:
            execution_id = _current_execution_id()
        if execution_id is None:
            return None
        with self._lock:
            return self._active.get(execution_id)

    def _resolve_current(self) -> ProgressSink | None:
        """Resolve query-bound work and diagnose a missing execution carrier once.

        ``reporter_for`` stays a quiet inspection API. ``resolve_reporter`` calls this checked
        path because a long-lived router is meaningful only while query work is executing. A
        missing identity or binding remains non-fatal telemetry loss, but it must not be silent:
        that is how a new thread/async/process boundary reveals that it failed to propagate the
        execution token.
        """
        execution_id = _current_execution_id()
        if execution_id is None:
            if self.config.mode != "off":
                self._warn_route_gap(
                    "identity",
                    "query work reached Chowder progress without an execution identity; "
                    "progress from this concurrency boundary will be omitted",
                )
            return None
        with self._lock:
            reporter = self._active.get(execution_id)
        if reporter is None and self.config.mode != "off":
            self._warn_route_gap(
                "binding",
                f"query work for execution {execution_id} has no bound progress reporter; "
                "progress from this lifecycle boundary will be omitted",
            )
        return reporter

    def _warn_route_gap(self, kind: str, message: str) -> None:
        """Emit at most one diagnostic per gap kind for this Engine-owned router."""
        with self._lock:
            if kind in self._reported_route_gaps:
                return
            self._reported_route_gaps.add(kind)
        _log.warning("%s", message)


type _ProgressTarget = ProgressRouter | ProgressSink | None


def _current_execution_id() -> int | None:
    """Resolve the exact execution across Python-source and native-AI boundaries."""
    token = current_cancel_token()
    value = getattr(token, "progress_id", None)
    if isinstance(value, int):
        return value
    # Native model pins and Python sources share the same execution identity.
    from chowder._native import current_execution_id

    value = current_execution_id()
    return value if isinstance(value, int) else None
