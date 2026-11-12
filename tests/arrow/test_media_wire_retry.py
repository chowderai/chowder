"""Retry only an explicit stale rejection before any source bytes or results."""

import json
from types import SimpleNamespace

import pytest
from chowder._flight_contract import STALE_WHISPER_REVISION, refusal_code
from chowder._native import SQLExecutionError
from chowder.arrow._producer import media_wire


def _refusal(code: str, reason: str = "transcription policy changed; reconnect") -> Exception:
    """The typed error the native client raises for a server's refusal: reason only, code apart."""
    error = SQLExecutionError(reason)
    error.status, error.code = "UNKNOWN", code
    return error


@pytest.mark.parametrize(
    "phase",
    [
        "before_input",
        "native_before_input",
        "native_after_input",
        "after_result",
        "twice",
        "other",
        "lookalike_text",
        "other_refusal",
        "wrapped",
    ],
)
def test_stale_retry_is_bounded_and_pre_input_only(monkeypatch, phase):
    attempts, refreshes = [], []

    def refresh(error):
        refreshes.append(str(error))
        return object()

    scan = SimpleNamespace(whisper_plan_pin=SimpleNamespace(refresh_after_stale=refresh))

    def attempt(*args, **kwargs):
        assert kwargs["source_readahead"] == 5 * 1024 * 1024
        attempts.append(1)
        if len(attempts) == 2 and phase != "twice":
            yield "refreshed result"
            return
        if phase.startswith("native_"):
            kwargs["native_attempt"].append(
                SimpleNamespace(source_touched=phase == "native_after_input")
            )
        if phase == "after_result":
            yield "already delivered"
        if phase == "other":
            raise RuntimeError("ordinary failure")
        if phase == "lookalike_text":
            # A local error mentioning the code is not the server's refusal.
            raise RuntimeError(f"{STALE_WHISPER_REVISION}: changed")
        if phase == "other_refusal":
            raise _refusal("CAPACITY_FULL", "capacity is full")
        if phase == "wrapped":
            # A source worker re-raising the refusal inside its own error.
            raise RuntimeError("blob read worker failed") from _refusal(STALE_WHISPER_REVISION)
        raise _refusal(STALE_WHISPER_REVISION)

    monkeypatch.setattr(media_wire, "_remote_batches_once", attempt)
    batches = media_wire.remote_batches(
        1, "source", "audio", scan, source_readahead=5 * 1024 * 1024
    )
    retried = {"before_input", "native_before_input", "wrapped"}
    if phase in retried:
        assert list(batches) == ["refreshed result"]
    else:
        with pytest.raises(RuntimeError):
            list(batches)
    assert len(attempts) == (2 if phase in retried | {"twice"} else 1)
    assert len(refreshes) == int(phase in retried | {"twice"})


@pytest.mark.parametrize("value", [[], "invalid", None])
def test_capability_probe_rejects_invalid_shape(value):
    transport = SimpleNamespace(capabilities=lambda: json.dumps(value))
    with pytest.raises(RuntimeError, match="invalid media capabilities"):
        media_wire.media_capabilities(transport)


@pytest.mark.parametrize("value", [None, True, 0, -1, 1.5, "4"])
def test_media_source_window_requires_a_positive_integer(value):
    with pytest.raises(RuntimeError, match="source concurrency limit"):
        media_wire.source_window_limit({"limits": {"media_source_window": value}})


def test_absent_media_source_ceiling_is_unknown_not_a_transcription_slot_count():
    assert media_wire.source_window_limit({"limits": {}, "max_inflight_transcriptions": 8}) is None
    assert media_wire.source_window_limit({"limits": {"media_source_window": 3}}) == 3


def test_scan_capabilities_reuses_snapshot_without_an_extra_network_call(monkeypatch):
    snapshot = {"limits": {"media_source_window": 2}}
    scan = SimpleNamespace(remote_capabilities=snapshot)

    def forbidden(*args):
        pytest.fail("a source repeated its reader's capability request")

    monkeypatch.setattr(media_wire, "media_capabilities", forbidden)
    assert media_wire.scan_capabilities(scan, None) is snapshot


def test_stale_retry_refreshes_instead_of_reusing_the_scan_snapshot(monkeypatch):
    snapshot = {"limits": {"media_source_window": 2}}
    scan = SimpleNamespace(
        remote_capabilities=snapshot,
        whisper_plan_pin=SimpleNamespace(refresh_after_stale=lambda error: object()),
    )
    observed = []

    def attempt(*args, **kwargs):
        observed.append(kwargs["capabilities"])
        if len(observed) == 1:
            raise _refusal(STALE_WHISPER_REVISION)
        yield "ok"

    monkeypatch.setattr(media_wire, "_remote_batches_once", attempt)
    assert list(media_wire.remote_batches(0, "a", "audio", scan)) == ["ok"]
    assert observed == [snapshot, None]


def test_refusal_code_reads_only_typed_server_refusals():
    assert refusal_code(_refusal("PLAN_INACTIVE")) == "PLAN_INACTIVE"
    assert refusal_code(RuntimeError("PLAN_INACTIVE: subscribe to continue")) is None
    untyped = SQLExecutionError("no server status")
    assert refusal_code(untyped) is None
    # Other exceptions' `code` attributes (HTTP errors, OS errors) are not refusal codes.
    stray = RuntimeError("http")
    stray.code = 503  # type: ignore[attr-defined]
    assert refusal_code(stray) is None
    try:
        try:
            raise _refusal("CREDITS_EXHAUSTED")
        except SQLExecutionError:
            raise RuntimeError("worker failed")  # noqa: B904 - implicit context on purpose
    except RuntimeError as outer:
        assert refusal_code(outer) == "CREDITS_EXHAUSTED"
    loop = RuntimeError("a")
    loop.__cause__ = RuntimeError("b")
    loop.__cause__.__cause__ = loop
    assert refusal_code(loop) is None
