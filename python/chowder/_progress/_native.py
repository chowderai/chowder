"""Decode and poll Chowder's native UDF progress counters."""

from __future__ import annotations

import functools
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chowder._native import _PythonWorker

from chowder._progress._phases import _mark_phase_termination
from chowder._progress._types import ProgressSink, stable_phase_id

_log = logging.getLogger(__name__)
_MIN_INTERVAL_S = 0.1
_NATIVE_COUNTER_SCHEMA = 6
_NATIVE_COUNTER_ARITY = 17
_NATIVE_SOURCE_COUNTER_SCHEMA = 2
_NATIVE_SOURCE_COUNTER_ARITY = 6
_PHASE_TERMINATION_KEY = "phase:"
_UDF_ACTION_LABELS = {
    "infer": "Infer",
    "embed": "Embed",
    "tokenize": "Tokenize",
    "tokens": "Tokenize",
    "udf": "Udf",
}

UdfCounts = Sequence[int]
UdfSnapshot = Callable[[], Mapping[str, UdfCounts]]
SourceCounts = tuple[int, ...]
SourceSnapshot = Callable[[], dict[str, SourceCounts]]


@dataclass(frozen=True, slots=True)
class UdfCounters:
    """Named decoding boundary for the compact native counter vector."""

    activations: int = 0
    rows: int = 0
    cache_hits: int = 0
    deduplicated_rows: int = 0
    null_rows: int = 0
    input_tokens: int = 0
    input_token_observations: int = 0
    output_tokens: int = 0
    output_token_observations: int = 0
    tokens: int = 0
    token_observations: int = 0
    preparations_started: int = 0
    preparations_completed: int = 0
    preparations_failed: int = 0
    total_rows: int | None = None
    error_rows: int = 0


ZERO_COUNTERS = UdfCounters()


@dataclass(frozen=True, slots=True)
class SourceCounters:
    """Named decoding boundary for one native source kind's compact counter tuple."""

    activations: int = 0
    sources: int = 0
    messages: int = 0
    total_sources: int = 0
    limit_reached: bool = False


ZERO_SOURCE_COUNTERS = SourceCounters()


@functools.lru_cache(maxsize=16)
def _warn_counter_shape(length: int, version: int | None) -> None:
    _log.warning(
        "unsupported native progress snapshot shape (length=%d, version=%r); ignoring its counters",
        length,
        version,
    )


def decode_counts(value: UdfCounts) -> UdfCounters:
    """Decode one call site's native counter vector — the ONE place its shape is interpreted.

    The Python decoder and native counter producer share a versioned schema. Decode only
    snapshots with the expected version and arity; unsupported layouts warn once and contribute
    no counters rather than mislabeling them.
    """
    raw = tuple(value)
    if len(raw) == _NATIVE_COUNTER_ARITY and raw[0] == _NATIVE_COUNTER_SCHEMA:
        encoded_total = raw[15]
        return UdfCounters(
            activations=raw[1],
            rows=raw[2],
            cache_hits=raw[3],
            deduplicated_rows=raw[4],
            null_rows=raw[5],
            input_tokens=raw[6],
            input_token_observations=raw[7],
            output_tokens=raw[8],
            output_token_observations=raw[9],
            tokens=raw[10],
            token_observations=raw[11],
            preparations_started=raw[12],
            preparations_completed=raw[13],
            preparations_failed=raw[14],
            error_rows=raw[16],
            total_rows=encoded_total - 1 if encoded_total else None,
        )
    _warn_counter_shape(len(raw), raw[0] if raw else None)
    return ZERO_COUNTERS


@functools.lru_cache(maxsize=16)
def _warn_source_counter_shape(length: int, version: int | None) -> None:
    _log.warning(
        "unsupported native source progress snapshot shape "
        "(length=%d, version=%r); ignoring its counters",
        length,
        version,
    )


def decode_source_counts(value: SourceCounts) -> SourceCounters:
    """Decode only the current native-source tuple, failing closed on a stale build."""
    raw = tuple(value)
    if len(raw) == _NATIVE_SOURCE_COUNTER_ARITY and raw[0] == _NATIVE_SOURCE_COUNTER_SCHEMA:
        return SourceCounters(
            activations=raw[1],
            sources=raw[2],
            messages=raw[3],
            total_sources=raw[4],
            limit_reached=bool(raw[5]),
        )
    _warn_source_counter_shape(len(raw), raw[0] if raw else None)
    return ZERO_SOURCE_COUNTERS


def _udf_kind(raw_label: str) -> str:
    head = raw_label.split("(", 1)[0].strip().lower()
    return head if head in {"infer", "embed", "tokenize", "tokens"} else "udf"


class RowMonitor:
    """Poll native UDF and source counters into reporter phases on one background thread.

    Composition avoids sharing an attribute namespace with CPython's version-specific
    ``threading.Thread`` internals.
    """

    def __init__(
        self,
        snapshot: UdfSnapshot | None,
        reporter: ProgressSink,
        *,
        source_snapshot: SourceSnapshot | None = None,
        remote_ai_dispatched: Callable[[], bool] | None = None,
        interval: float = _MIN_INTERVAL_S,
    ) -> None:
        self._snapshot = snapshot
        self._source_snapshot = source_snapshot
        self._remote_ai_dispatched = remote_ai_dispatched
        self._reporter = reporter
        self._interval = interval
        self._stop = threading.Event()
        self._last: dict[str, UdfCounters] = {}
        self._source_last: dict[str, SourceCounters] = {}
        self._identities: dict[str, tuple[str, str, str]] = {}
        self._thread: _PythonWorker | None = None

    def start(self) -> None:
        from chowder._native import _start_python_worker

        if self._thread is not None:
            raise RuntimeError("progress monitor already started")
        self._thread = _start_python_worker(self._run, self._stop.set, "chowder-native-progress")

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._tick()
        self._tick()

    def _identity(self, raw_label: str) -> tuple[str, str, str]:
        """Resolve a call site's kind and stable preparation/UDF phase identifiers."""
        identity = self._identities.get(raw_label)
        if identity is not None:
            return identity
        kind = _udf_kind(raw_label)
        identity = (
            kind,
            stable_phase_id("model_prepare", raw_label),
            stable_phase_id(kind, raw_label),
        )
        self._identities[raw_label] = identity
        return identity

    def _tick(self) -> None:
        if self._remote_ai_dispatched is not None and self._remote_ai_dispatched():
            self._remote_ai_dispatched = None
            self._reporter.announce_remote_ai()
        self._tick_udfs()
        self._tick_sources()

    def _tick_udfs(self) -> None:
        if self._snapshot is None:
            return
        try:
            counts = self._snapshot()
        except Exception as exc:
            _log.warning(
                "udf progress snapshot failed (%r); disabling UDF telemetry",
                exc,
            )
            self._snapshot = None
            return
        active: dict[str, tuple[UdfCounters, UdfCounters, str, str, str]] = {}
        by_action: dict[str, list[str]] = {}
        for raw_label in sorted(counts):
            current = decode_counts(counts[raw_label])
            previous = self._last.get(raw_label, ZERO_COUNTERS)
            if current.preparations_started <= 0 and current.activations <= 0:
                self._last[raw_label] = current
                continue
            kind, prep_id, udf_id = self._identity(raw_label)
            active[raw_label] = (current, previous, kind, prep_id, udf_id)
            by_action.setdefault(_UDF_ACTION_LABELS[kind], []).append(raw_label)

        displays = {
            raw_label: action if len(labels) == 1 else f"{action} {index}/{len(labels)}"
            for action, labels in by_action.items()
            for index, raw_label in enumerate(labels, start=1)
        }
        for raw_label, (current, previous, kind, prep_id, udf_id) in active.items():
            display = displays[raw_label]
            self._report_preparation(display, prep_id, current, previous)
            self._report_udf(raw_label, display, kind, udf_id, current, previous)
            self._last[raw_label] = current

    def _tick_sources(self) -> None:
        if self._source_snapshot is None:
            return
        try:
            counts = self._source_snapshot()
        except Exception as exc:
            _log.warning(
                "source progress snapshot failed (%r); disabling native-source telemetry",
                exc,
            )
            self._source_snapshot = None
            return
        for kind in sorted(counts):
            current = decode_source_counts(counts[kind])
            previous = self._source_last.get(kind, ZERO_SOURCE_COUNTERS)
            if current.activations <= 0:
                # Discard pre-activation samples so they cannot consume a terminal transition.
                continue
            if kind.startswith(_PHASE_TERMINATION_KEY):
                phase_id = kind.removeprefix(_PHASE_TERMINATION_KEY)
                if phase_id and current.limit_reached and not previous.limit_reached:
                    # The producer owns this phase; native execution contributes termination only.
                    _mark_phase_termination(self._reporter, phase_id, "limit_reached")
                self._source_last[kind] = current
                continue
            if kind != "mcap":
                _warn_unknown_source_kind(kind)
                self._source_last[kind] = current
                continue
            phase_id = "source.read.mcap"
            self._reporter.start_phase(
                "Read",
                total=current.total_sources,
                unit="mcap",
                kind="read",
                label="Read MCAP",
                phase_id=phase_id,
            )
            messages = current.messages - previous.messages
            settled = current.sources - previous.sources
            metrics = {"messages": messages, "rows_read": messages} if messages > 0 else None
            if settled > 0 or metrics:
                self._reporter.advance(phase_id, max(0, settled), metrics=metrics)
            if current.limit_reached and not previous.limit_reached:
                # Optional observers must not break the native source path.
                _mark_phase_termination(self._reporter, phase_id, "limit_reached")
            self._source_last[kind] = current

    def _report_preparation(
        self,
        display: str,
        phase_id: str,
        current: UdfCounters,
        previous: UdfCounters,
    ) -> None:
        if current.preparations_started <= 0:
            return
        self._reporter.start_phase(
            "model_prepare",
            total=current.preparations_started,
            unit="model",
            kind="model_prepare",
            label=display,
            phase_id=phase_id,
        )
        completed = current.preparations_completed + current.preparations_failed
        old_completed = previous.preparations_completed + previous.preparations_failed
        if completed <= old_completed:
            return
        self._reporter.advance(
            phase_id,
            completed - old_completed,
            metrics={
                "models_prepared": current.preparations_completed - previous.preparations_completed,
                "model_prepare_failures": current.preparations_failed
                - previous.preparations_failed,
            },
        )

    def _report_udf(
        self,
        raw_label: str,
        display: str,
        kind: str,
        phase_id: str,
        current: UdfCounters,
        previous: UdfCounters,
    ) -> None:
        if current.activations <= 0:
            return
        self._reporter.start_phase(
            raw_label,
            total=current.total_rows,
            unit="row",
            kind=kind,
            label=display,
            phase_id=phase_id,
        )
        metrics = {
            name: value - getattr(previous, name)
            for name, value in (
                ("cache_hits", current.cache_hits),
                ("deduplicated_rows", current.deduplicated_rows),
                ("null_rows", current.null_rows),
                ("error_rows", current.error_rows),
            )
            if value > getattr(previous, name)
        }
        for token_name, observation_field, observation_metric in (
            ("input_tokens", "input_token_observations", "input_token_observations"),
            ("output_tokens", "output_token_observations", "output_token_observations"),
            ("tokens", "token_observations", "token_observations"),
        ):
            token_delta = getattr(current, token_name) - getattr(previous, token_name)
            if token_delta > 0:
                # Token totals and observations are separate relaxed atomics. Publish each
                # positive delta independently so a torn poll cannot permanently consume half of
                # the pair when ``previous`` advances to this snapshot.
                metrics[token_name] = token_delta
            observation_delta = getattr(current, observation_field) - getattr(
                previous, observation_field
            )
            if observation_delta > 0:
                # A zero-token observation is still authoritative.
                metrics.setdefault(token_name, 0)
                metrics[observation_metric] = observation_delta
        rows = current.rows - previous.rows
        if rows > 0 or metrics:
            self._reporter.advance(phase_id, max(0, rows), metrics=metrics)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


@functools.lru_cache(maxsize=16)
def _warn_unknown_source_kind(kind: str) -> None:
    _log.warning(
        "native source kind %r has no display contract; ignoring its counters",
        kind,
    )
