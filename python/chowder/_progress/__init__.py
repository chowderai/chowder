"""Internal progress telemetry for Chowder's lazy query streams.

The package is an implementation boundary. Public configuration remains available from
:mod:`chowder.progress`; reporters, routing, lifecycle helpers, and renderers carry no
compatibility guarantee.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from chowder._progress import _types as _type_api

MetricValue = _type_api.MetricValue
ProgressEvent = _type_api.ProgressEvent
ProgressEventType = _type_api.ProgressEventType
ProgressMode = _type_api.ProgressMode
ProgressScope = _type_api.ProgressScope
ProgressSink = _type_api.ProgressSink
ProgressStatus = _type_api.ProgressStatus
TerminationReason = _type_api.TerminationReason
download_total = _type_api.download_total
safe_kind = _type_api.safe_kind
safe_text = _type_api.safe_text
stable_phase_id = _type_api.stable_phase_id

if TYPE_CHECKING:
    # isort: off
    from chowder._progress._artifacts import (
        acquire_once as acquire_once,
        announce_download as announce_download,
        announce_load as announce_load,
        announce_verification as announce_verification,
        preload_once as preload_once,
    )
    from chowder._progress._execution import ExecutionProgress as ExecutionProgress
    from chowder._progress._phases import (
        _advance_phase as _advance_phase,
        _exception_outcome as _exception_outcome,
        _finish_phase as _finish_phase,
        _mark_phase_termination as _mark_phase_termination,
        _start_phase as _start_phase,
        resolve_reporter as resolve_reporter,
    )
    from chowder._progress._reporter import (
        NullReporter as NullReporter,
        ProgressReporter as ProgressReporter,
        make_reporter as make_reporter,
    )
    from chowder._progress._routing import (
        ProgressConfig as ProgressConfig,
        ProgressRouter as ProgressRouter,
        resolve_progress_mode as resolve_progress_mode,
    )
    # isort: on

__all__ = ["ProgressMode"]

_LAZY_EXPORTS = {
    "_advance_phase": "_phases",
    "_exception_outcome": "_phases",
    "_finish_phase": "_phases",
    "_mark_phase_termination": "_phases",
    "_start_phase": "_phases",
    "acquire_once": "_artifacts",
    "announce_download": "_artifacts",
    "announce_load": "_artifacts",
    "announce_verification": "_artifacts",
    "ExecutionProgress": "_execution",
    "make_reporter": "_reporter",
    "NullReporter": "_reporter",
    "preload_once": "_artifacts",
    "ProgressConfig": "_routing",
    "ProgressReporter": "_reporter",
    "ProgressRouter": "_routing",
    "resolve_progress_mode": "_routing",
    "resolve_reporter": "_phases",
}


def __getattr__(name: str) -> Any:
    """Load implementation seams only when a caller asks for them."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"{__name__}.{module_name}")
    value = getattr(module, name)
    globals()[name] = value
    return value
