"""Progress lifecycles for model artifacts and process-cached loads."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Hashable, Iterator
from typing import Literal

from chowder._keyed_lock import KeyedLocks
from chowder._progress._phases import (
    _advance_phase,
    _exception_outcome,
    _finish_phase,
    _start_phase,
    resolve_reporter,
)
from chowder._progress._reporter import NullReporter
from chowder._progress._routing import _ProgressTarget
from chowder._progress._types import MetricValue, download_total, safe_text, stable_phase_id
from chowder.runtime.artifact_reference import (
    ArtifactAction,
    ArtifactReference,
    artifact_label,
    artifact_source_label,
)


def _artifact_phase_details(
    action: ArtifactAction, label: str | ArtifactReference, route: str | None
) -> tuple[str, str, dict[str, MetricValue]]:
    """Construct one action/resource label and its stable phase metadata."""
    if isinstance(label, ArtifactReference):
        metrics = label.metrics()
        identity = label.progress_key()
    else:
        metrics = {}
        identity = label
    label = artifact_label(action, label)
    if route:
        metrics["model_route"] = safe_text(route)
    return label, identity, metrics


@contextlib.contextmanager
def announce_download(
    progress: _ProgressTarget,
    label: str | ArtifactReference,
    *,
    total: int | None,
    source: str | None = None,
    route: str | None = None,
    unit: Literal["byte", "artifact"] = "byte",
) -> Iterator[Callable[[int], None] | None]:
    """Report a transfer in bytes, or one coarse repository acquisition.

    Byte transports advance after each chunk. Coarse acquisitions use an unknown total and
    advance once after success; renderers show only the label and elapsed time. With
    progress disabled, ``None`` tells the transport adapter that no Chowder events are needed; the
    adapter remains responsible for suppressing provider-owned UI. The phase finishes independently
    because a failed managed-runtime download may legitimately fall back while its query succeeds.
    """
    reporter = resolve_reporter(progress)
    if isinstance(reporter, NullReporter):
        yield None
        return
    phase_label, identity, metrics = _artifact_phase_details("Download", label, route)
    if source:
        metrics["artifact_source"] = artifact_source_label(source)
    # Never publish a zero-byte denominator followed by positive progress.
    resolved_total = download_total(total)
    phase_id = _start_phase(
        reporter,
        "download",
        total=resolved_total,
        unit=unit,
        kind="download",
        label=phase_label,
        phase_id=stable_phase_id("download", f"{route or ''}\0{identity}"),
        metrics=metrics,
    )
    if phase_id is None:
        yield None
        return

    try:
        yield lambda size: _advance_phase(reporter, phase_id, size)
    except BaseException as exc:
        status, reason = _exception_outcome(type(exc))
        _finish_phase(
            reporter,
            phase_id,
            status=status,
            termination_reason=reason,
            error=safe_text(str(exc)) or type(exc).__name__,
        )
        raise
    else:
        _finish_phase(reporter, phase_id)


@contextlib.contextmanager
def announce_load(
    progress: _ProgressTarget,
    label: str | ArtifactReference,
    *,
    route: str | None = None,
) -> Iterator[None]:
    """Bracket a REAL model load, so the display can show the gap it opens.

    The seam for currently announced loads — the ``llama-server`` host and Whisper. Native
    ONNX loads remain within page work. Two rules make the phase worth showing, and
    both belong to the CALLER:

    - **announce from the code that performs the load**, not from something upstream that merely
      might trigger one;
    - **enter this bracket only when a load is actually about to happen.** A warm hit that
      announces itself is worse than silence: it trains the reader to ignore the bar that matters.
      A loader whose model sits in a process cache should reach for :func:`preload_once`, which
      makes that rule structural rather than a convention each caller re-implements.

    Artifact callers pass the reference retained by resolution; plain strings remain available
    for non-artifact preparation failures. ``route`` names the requesting SQL operation.
    Failures close the phase while the original exception propagates to its caller.
    """
    phase_label, identity, metrics = _artifact_phase_details("Load", label, route)
    reporter = resolve_reporter(progress)
    phase_id = _start_phase(
        reporter,
        "model_load",
        total=1,
        unit="model",
        kind="model_load",
        label=phase_label,
        phase_id=stable_phase_id("model_load", f"{route or ''}\0{identity}"),
        metrics=metrics,
    )
    try:
        yield
    except BaseException as exc:
        _advance_phase(
            reporter,
            phase_id,
            0,
            metrics={"models_loaded": 0, "model_load_failures": 1},
        )
        if phase_id is not None:
            status, reason = _exception_outcome(type(exc))
            _finish_phase(
                reporter,
                phase_id,
                status=status,
                termination_reason=reason,
                error=safe_text(str(exc)) or type(exc).__name__,
            )
        raise
    else:
        _advance_phase(
            reporter,
            phase_id,
            1,
            metrics={"models_loaded": 1, "model_load_failures": 0},
        )
        if phase_id is not None:
            _finish_phase(reporter, phase_id)


@contextlib.contextmanager
def announce_verification(
    progress: _ProgressTarget,
    label: str | ArtifactReference,
    *,
    total: int | None,
    route: str | None = None,
) -> Iterator[Callable[[int], None]]:
    """Report one content verification in bytes without letting telemetry affect the read."""
    phase_label, identity, metrics = _artifact_phase_details("Verify", label, route)
    reporter = resolve_reporter(progress)
    phase_id = _start_phase(
        reporter,
        "verify",
        total=total,
        unit="byte",
        kind="verify",
        label=phase_label,
        phase_id=stable_phase_id("verify", f"{route or ''}\0{identity}"),
        metrics=metrics,
    )
    try:
        yield lambda size: _advance_phase(reporter, phase_id, size)
    except BaseException as exc:
        if phase_id is not None:
            status, reason = _exception_outcome(type(exc))
            _finish_phase(
                reporter,
                phase_id,
                status=status,
                termination_reason=reason,
                error=safe_text(str(exc)) or type(exc).__name__,
            )
        raise
    else:
        if phase_id is not None:
            _finish_phase(reporter, phase_id)


#: Active loads only: the pool retires locks after the final holder/waiter.
_LOAD_LOCK_POOL = KeyedLocks[Hashable]()


def preload_once(
    progress: _ProgressTarget,
    *,
    label: str | ArtifactReference,
    lock_key: Hashable,
    route: str | None = None,
    resident: Callable[[], bool],
    load: Callable[[], None],
) -> None:
    """Load a process-cached model if it isn't already there, announcing only if it really loads.

    The shape every in-process loader needs, in one place: ask the cache that OWNS residency, and
    enter :func:`announce_load` only on the miss. Written out per caller it was three lines and a
    convention — and a convention whose failure mode is silent, because forgetting the guard costs
    nothing visible until a warm run starts chattering about loads it didn't do. Here it is
    structural: entering the bracket warm is not something a caller can express.

    ``resident``/``load`` are thunks over the native pair (``*_model_resident`` / ``preload_*``)
    for the model in question. Residency is never mirrored in Python — a second source of truth for
    something only that cache knows is exactly the drift this avoids.

    ``lock_key`` comes from the native resident identity, never the display label.
    SINGLE-FLIGHT per model, because the bare check-then-act is a race the media loops actually run
    into: the bounded media source workers may resolve the same model concurrently,
    and on a cold cache every one of them sees "not resident" (the native cache's
    placeholder is invisible to ``peek``) and announces the same load. The native side still
    single-flights the WORK, so the cost was N duplicate progress phases, not N loads. The waiters
    re-check inside the lock and return the moment the winner is done."""
    if resident():
        return
    with _LOAD_LOCK_POOL.hold(lock_key):
        if resident():
            return
        with announce_load(progress, label, route=route):
            load()


def acquire_once[T](
    progress: _ProgressTarget,
    *,
    label: str | ArtifactReference | Callable[[], str | ArtifactReference],
    lock_key: Hashable,
    route: str | None = None,
    resident: Callable[[], bool],
    acquire: Callable[[], T],
) -> T:
    """Acquire a lifetime token for a process-cached model, announcing only a cold acquire.

    Unlike :func:`preload_once`, a warm call still invokes ``acquire``: the returned token owns the
    exact native model instance for the caller's lifetime, so an eviction between this pin and the
    runtime build cannot turn into a second hidden load. ``acquire`` itself is idempotent — on a
    warm cache it clones the resident model's ``Arc`` rather than loading weights.

    A callable ``label`` is resolved only after the single-flight's second residency check.  Local
    llama pins use that seam to resolve one exact model spec on a genuine cold miss, derive the
    human label from the same spec, and hand that object to the loader. ``lock_key`` is always
    required: stable resident identity, not display text, is the concurrency key. A preparation
    failure still opens and closes a failed load phase under the stable fallback label.
    """
    with _LOAD_LOCK_POOL.hold(lock_key):
        if resident():
            return acquire()
        try:
            resolved_label = label() if callable(label) else label
        except BaseException:
            with announce_load(progress, route or str(lock_key), route=route):
                raise
        with announce_load(progress, resolved_label, route=route):
            return acquire()
