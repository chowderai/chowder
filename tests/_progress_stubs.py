"""A recording progress sink, shared by the tests that assert on model-load narration.

A REAL ``ProgressReporter`` with a recording renderer, not a hand-rolled ``ProgressSink`` — the
Protocol has six methods and a fake that implements the two a given test calls would sail through a
signature change that the production reporter catches. (Same construction as
``tests/test_progress.py``'s own ``_recording_reporter``; this module is where the loaders' tests,
which live in three different packages, share it.)
"""

from __future__ import annotations

from chowder._progress import (
    ProgressEvent,
    ProgressReporter,
    ProgressScope,
    ProgressSink,
)


class _Recorder:
    def __init__(self, events: list[ProgressEvent]) -> None:
        self._events = events

    def emit(self, event: ProgressEvent) -> None:
        self._events.append(event)

    def close(self) -> None:
        return


def recording_reporter(
    *,
    scope: ProgressScope = "consume",
) -> tuple[ProgressSink, list[ProgressEvent]]:
    """A live reporter plus the list its renderer appends every event to."""
    events: list[ProgressEvent] = []
    reporter = ProgressReporter(mode="off", scope=scope)
    reporter._renderer = _Recorder(events)
    return reporter, events


def model_loads(events: list[ProgressEvent]) -> list[tuple[str, object]]:
    """The ``(label, route)`` of each model load ANNOUNCED — i.e. each one that opened a bracket."""
    return [
        (event.label, event.metrics.get("model_route"))
        for event in events
        if event.kind == "model_load" and event.event == "started"
    ]
