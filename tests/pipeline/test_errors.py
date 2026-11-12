"""Tests for ``ErrorEnvelope[T]``."""

from __future__ import annotations

import gc
import weakref

from chowder.pipeline import ErrorEnvelope


def test_error_envelope_holds_item_and_exception() -> None:
    exc = ValueError("bad item")
    env: ErrorEnvelope[int] = ErrorEnvelope(item=42, exception=exc, stage_name="X")
    assert env.item == 42
    assert env.exception is exc
    assert env.stage_name == "X"


class _Carrier:
    """Simulate the historical carrier-lifetime credit bug. Current source
    retirement must return credits explicitly even if a carrier is retained."""


def _failing_stage(item: object) -> ErrorEnvelope[object]:
    try:
        raise RuntimeError("tatr: run: CUBLAS failure 3: the resource allocation failed")
    except RuntimeError as exc:
        return ErrorEnvelope(item=item, exception=exc, stage_name="TableStage")


def test_an_envelope_held_by_its_callers_frame_does_not_keep_that_frame_alive() -> None:
    # Assembly collects a nested TableStage run into a local list. A traceback would link the
    # failing frame back to that caller, closing a cycle through the envelope that the collector
    # cannot traverse: the caller's page carrier, and its admission credit, would never be freed.
    def caller() -> weakref.ref[_Carrier]:
        carrier = _Carrier()
        outputs = [_failing_stage(None)]
        first = outputs[0]
        assert isinstance(first, ErrorEnvelope)
        return weakref.ref(carrier)

    carrier = caller()
    gc.collect()
    assert carrier() is None


def test_an_envelope_drops_tracebacks_along_the_whole_exception_chain() -> None:
    try:
        try:
            raise OSError("artifact read failed")
        except OSError as inner:
            raise RuntimeError("tatr: load failed") from inner
    except RuntimeError as outer:
        env: ErrorEnvelope[None] = ErrorEnvelope(item=None, exception=outer, stage_name="X")
    exc = env.exception
    assert isinstance(exc, RuntimeError)
    assert exc.__traceback__ is None
    assert exc.__cause__ is not None and exc.__cause__.__traceback__ is None
    assert exc.__context__ is exc.__cause__
    assert repr(exc) == "RuntimeError('tatr: load failed')"


def test_an_envelope_keeps_the_dropped_traceback_as_a_note_outside_str_and_repr() -> None:
    env = _failing_stage(None)
    exc = env.exception
    assert exc.__traceback__ is None
    notes = getattr(exc, "__notes__", [])
    assert len(notes) == 1
    assert "_failing_stage" in notes[0] and "raise RuntimeError" in notes[0]
    assert str(exc) == "tatr: run: CUBLAS failure 3: the resource allocation failed"
    assert "Traceback" not in repr(exc)
    # A second envelope over the same exception adds nothing: its traceback is already gone.
    ErrorEnvelope(item=None, exception=exc, stage_name="TableStage")
    assert exc.__notes__ == notes


def test_an_envelope_drops_tracebacks_of_exception_group_members() -> None:
    def member() -> ValueError:
        try:
            raise ValueError("page 3")
        except ValueError as exc:
            return exc

    group = ExceptionGroup("several crops failed", [member(), member()])
    assert group.__traceback__ is None  # never raised: only its members have frames
    env: ErrorEnvelope[None] = ErrorEnvelope(item=None, exception=group, stage_name="X")
    for exc in env.exception.exceptions:
        assert exc.__traceback__ is None
        (note,) = exc.__notes__
        assert "in member" in note and 'raise ValueError("page 3")' in note


def test_an_exception_that_refuses_detaching_still_makes_an_envelope() -> None:
    class Stubborn(RuntimeError):
        def __setattr__(self, name: str, value: object) -> None:
            raise AttributeError(name)

    try:
        raise Stubborn("immutable")
    except Stubborn as exc:
        raised = exc
        env: ErrorEnvelope[None] = ErrorEnvelope(item=None, exception=exc, stage_name="X")
    assert env.exception is raised
