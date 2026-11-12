"""Unit tests for internal progress telemetry — events, renderers, native polling, and config.

These are pure (no Engine, no parse): they exercise the event hub, renderers, and configuration
directly. The parse-loop integration (events from a real ``iter_document_batches``) lives in
``tests/arrow/test_producer.py``; the Engine wiring in ``tests/engine/test_progress_engine.py``.
"""

from __future__ import annotations

import io
import json
from contextlib import nullcontext
from pathlib import Path
from typing import ClassVar

import chowder._progress as P
import pytest
from chowder._progress import _renderers as renderers
from chowder._progress._artifacts import _LOAD_LOCK_POOL
from chowder._progress._native import (
    _NATIVE_COUNTER_ARITY,
    _NATIVE_COUNTER_SCHEMA,
    RowMonitor,
    decode_counts,
    decode_source_counts,
)

from tests._progress_stubs import recording_reporter as _recording_reporter


def _udf_counts(*, activations: int = 1, rows: int = 0) -> tuple[int, ...]:
    counts = [0] * _NATIVE_COUNTER_ARITY
    counts[0] = _NATIVE_COUNTER_SCHEMA
    counts[1] = activations
    counts[2] = rows
    return tuple(counts)


class _ModeRecorder:
    def __init__(self, events: list[P.ProgressEvent], closed: list[bool]) -> None:
        self._events = events
        self._closed = closed

    def emit(self, event: P.ProgressEvent) -> None:
        self._events.append(event)

    def close(self) -> None:
        self._closed.append(True)


def _recording_mode_reporter(
    monkeypatch: pytest.MonkeyPatch,
    mode: P.ProgressMode,
) -> tuple[P.ProgressReporter, list[P.ProgressEvent], list[bool]]:
    import chowder._progress._reporter as reporter_module

    events: list[P.ProgressEvent] = []
    closed: list[bool] = []
    monkeypatch.setattr(
        reporter_module,
        "make_renderer",
        lambda _mode: _ModeRecorder(events, closed),
    )
    return P.ProgressReporter(mode=mode), events, closed


def test_pre_release_progress_holder_is_absent() -> None:
    assert "ProgressHolder" not in P.__all__
    assert not hasattr(P, "ProgressHolder")


def test_resolve_reporter_preserves_a_concrete_query_sink() -> None:
    reporter, _events = _recording_reporter()
    assert P.resolve_reporter(reporter) is reporter


def test_reporter_fans_events_to_renderer() -> None:
    r, events = _recording_reporter()
    phase_id = r.start_phase("parse", total=3, unit="doc")
    r.advance(phase_id)
    r.advance(phase_id)
    r.close()
    updates = [e for e in events if e.event == "updated" and e.kind != "query"]
    assert [e.completed for e in updates] == [1, 2]
    last = updates[-1]
    assert last.kind == "parse" and last.total == 3 and last.unit == "doc"
    assert last.rate > 0
    assert [(e.kind, e.event) for e in events[:2]] == [
        ("query", "started"),
        ("parse", "started"),
    ]
    assert events[-1].kind == "query" and events[-1].event == "finished"


def test_limit_reached_is_a_producer_fact_for_an_unknown_total_phase() -> None:
    reporter, events = _recording_reporter()
    phase_id = reporter.start_phase(
        "Read", total=None, unit="video", kind="read", phase_id="source.read.video"
    )
    reporter.advance(phase_id, 1)
    reporter.mark_phase_termination(phase_id, "limit_reached")
    reporter.close()

    phase_done = next(
        event for event in events if event.phase_id == phase_id and event.event == "finished"
    )
    query_done = next(
        event for event in events if event.kind == "query" and event.event == "finished"
    )
    assert phase_done.total is None
    assert phase_done.status == "success"
    assert phase_done.termination_reason == "limit_reached"
    assert query_done.termination_reason == "completed"


def test_independent_phase_finish_retains_a_recorded_limit() -> None:
    reporter, events = _recording_reporter()
    phase_id = reporter.start_phase("Read", total=None, unit="video", kind="read")
    reporter.advance(phase_id, 1)
    reporter.mark_phase_termination(phase_id, "limit_reached")
    reporter.finish_phase(phase_id)
    reporter.close()

    phase_done = next(
        event for event in events if event.phase_id == phase_id and event.event == "finished"
    )
    assert phase_done.status == "success"
    assert phase_done.termination_reason == "limit_reached"


def test_query_failure_overrides_a_recorded_phase_limit() -> None:
    reporter, events = _recording_reporter()
    phase_id = reporter.start_phase("Read", total=None, unit="video", kind="read")
    reporter.mark_phase_termination(phase_id, "limit_reached")
    reporter.close(status="failed", termination_reason="error")

    phase_done = next(
        event for event in events if event.phase_id == phase_id and event.event == "finished"
    )
    assert phase_done.status == "failed"
    assert phase_done.termination_reason == "error"


def test_independently_finished_download_retains_its_own_completion() -> None:
    reporter, events = _recording_reporter()
    with P.announce_download(reporter, "runtime", total=10) as advance:
        assert advance is not None
        advance(5)
    reporter.close()

    download_done = next(
        event for event in events if event.kind == "download" and event.event == "finished"
    )
    assert download_done.completed == 5
    assert download_done.termination_reason == "completed"


def test_advance_on_unstarted_phase_is_noop() -> None:
    r, events = _recording_reporter()
    r.advance("parse")
    assert events == []
    r.close()


def test_null_reporter_is_inert() -> None:
    r = P.NullReporter()
    phase_id = r.start_phase("parse", total=5, unit="doc")
    r.advance(phase_id)
    r.finish_phase(phase_id)
    r.close()


def test_make_reporter_is_null_only_when_display_is_off() -> None:
    assert isinstance(P.make_reporter(mode="off"), P.NullReporter)
    assert not isinstance(P.make_reporter(mode="auto"), P.NullReporter)


def test_phase_only_reporter_does_not_fabricate_query_events(capsys) -> None:
    reporter = P.ProgressReporter(mode="json", scope="maintenance")
    phase_id = reporter.start_phase("Download runtime", total=7, unit="byte", kind="download")
    reporter.advance(phase_id, 7)
    reporter.close()

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert [(event["kind"], event["event"]) for event in events] == [
        ("download", "started"),
        ("download", "updated"),
        ("download", "finished"),
    ]
    assert all(event["run_id"].startswith("m_") for event in events)


def test_progress_mode_resolution(monkeypatch) -> None:
    monkeypatch.delenv("CHOWDER_PROGRESS", raising=False)
    assert P.resolve_progress_mode(None) == "auto"
    assert P.resolve_progress_mode(False) == "off"
    assert P.resolve_progress_mode(True) == "auto"
    for off in ("0", "false", "no", "off", "", " OFF "):
        monkeypatch.setenv("CHOWDER_PROGRESS", off)
        assert P.resolve_progress_mode(None) == "off", off
    monkeypatch.setenv("CHOWDER_PROGRESS", "1")
    assert P.resolve_progress_mode(None) == "auto"
    assert P.resolve_progress_mode(False) == "off"
    assert P.resolve_progress_mode("json") == "json"
    assert P.resolve_progress_mode("plain") == "plain"


def test_router_keeps_reporters_isolated_by_execution() -> None:
    router = P.ProgressRouter(P.ProgressConfig(mode="auto"))
    rep = P.make_reporter(mode="auto")
    other = P.make_reporter(mode="auto")
    router._publish(11, rep)
    router._publish(12, other)
    assert router.reporter_for(11) is rep
    assert router.reporter_for(12) is other
    assert router.reporter_for(13) is None
    router._withdraw(11, rep)
    assert router.reporter_for(11) is None
    assert router.reporter_for(12) is other


def test_router_does_not_own_a_reporter_lifetime() -> None:
    import gc
    import weakref

    router = P.ProgressRouter(P.ProgressConfig(mode="auto"))
    reporter = P.make_reporter(mode="auto")
    ref = weakref.ref(reporter)
    router._publish(11, reporter)

    del reporter
    gc.collect()

    assert ref() is None
    assert router.reporter_for(11) is None


def test_router_reports_missing_execution_boundary_once(caplog) -> None:
    router = P.ProgressRouter(P.ProgressConfig(mode="auto"))

    with caplog.at_level("WARNING", logger="chowder.progress"):
        assert isinstance(P.resolve_reporter(router), P.NullReporter)
        assert isinstance(P.resolve_reporter(router), P.NullReporter)

    messages = [record.message for record in caplog.records]
    assert len(messages) == 1
    assert "without an execution identity" in messages[0]


def test_router_reports_missing_lifecycle_binding_once(caplog) -> None:
    from chowder._cancel import QueryCancelToken, bind_cancel_token, reset_cancel_token

    router = P.ProgressRouter(P.ProgressConfig(mode="auto"))
    token = QueryCancelToken()
    reset = bind_cancel_token(token)
    try:
        with caplog.at_level("WARNING", logger="chowder.progress"):
            assert isinstance(P.resolve_reporter(router), P.NullReporter)
            assert isinstance(P.resolve_reporter(router), P.NullReporter)
    finally:
        reset_cancel_token(reset)

    messages = [record.message for record in caplog.records]
    assert len(messages) == 1
    assert f"execution {token.progress_id} has no bound progress reporter" in messages[0]


def test_disabled_router_keeps_missing_execution_boundary_silent(caplog) -> None:
    router = P.ProgressRouter(P.ProgressConfig(mode="off"))

    with caplog.at_level("WARNING", logger="chowder.progress"):
        assert isinstance(P.resolve_reporter(router), P.NullReporter)

    assert not caplog.records


def test_row_monitor_starts_a_bar_per_call_site_at_activation() -> None:
    # The monitor starts when activations rise this query, then advances by the row delta. Two infer
    # prompts → two independent phases. stop() does a final tick, so the last counts are
    # deterministic.
    class Rec:  # records the monitor's two reporter calls: start_phase (the bar) and advance (rows)
        def __init__(self) -> None:
            self.started: list[tuple[str, str]] = []
            self.advanced: list[tuple[str, int]] = []

        def start_phase(self, phase: str, *, total: object, unit: str, **_: object) -> str:
            phase_id = str(_.get("phase_id"))
            self.started.append((phase, phase_id))
            return phase_id

        def advance(self, phase_id: str, n: int = 1, **_: object) -> None:
            self.advanced.append((phase_id, n))

    rec = Rec()
    counts: list[dict[str, tuple[int, ...]]] = [{}]
    monitor = RowMonitor(lambda: counts[0], reporter=rec, interval=0.01)
    counts[0] = {
        "infer(c, 'a?', BOOLEAN)": _udf_counts(rows=5),
        "infer(c, 'b?', BOOLEAN)": _udf_counts(rows=2),
        # Activated mid-first-batch: a bar at 0, no rows yet.
        "tokenize(Qwen/Qwen3.5-0.8B)": _udf_counts(),
    }
    monitor.start()
    monitor.stop()

    assert sum(phase.startswith("infer(") for phase, _phase_id in rec.started) == 2
    assert sum(phase.startswith("tokenize(") for phase, _phase_id in rec.started) == 1
    assert len({phase_id for _phase, phase_id in rec.started}) == 3
    total: dict[str, int] = {}
    for phase_id, n in rec.advanced:
        total[phase_id] = total.get(phase_id, 0) + n
    assert sorted(total.values()) == [2, 5]
    tokenize_id = next(phase_id for phase, phase_id in rec.started if phase.startswith("tokenize("))
    assert tokenize_id not in total  # 0 rows → started but never advanced


@pytest.mark.parametrize("source", [False, True])
def test_delayed_monitor_snapshot_cannot_emit_after_reporter_close(monkeypatch, source) -> None:
    import sys
    import threading

    reporter, events, closed = _recording_mode_reporter(monkeypatch, "json")
    entered, release = threading.Event(), threading.Event()
    unhandled = []
    monkeypatch.setattr(sys, "unraisablehook", lambda args: unhandled.append(args.exc_value))

    def snapshot():
        entered.set()
        assert release.wait(10)
        if source:
            return {"mcap": (2, 1, 1, 1, 1, 0)}
        return {"infer(c, 'q', BOOLEAN)": _udf_counts(rows=1)}

    monitor = RowMonitor(
        None if source else snapshot,
        reporter,
        source_snapshot=snapshot if source else None,
        interval=0.001,
    )
    reporter.start()
    monitor.start()
    try:
        assert entered.wait(5)
        monitor.stop()  # The snapshot remains blocked beyond the two-second join.
        assert monitor._thread is not None and monitor._thread.is_alive()
        reporter.close()
        final_events = list(events)
        assert closed == [True]
    finally:
        release.set()
        if monitor._thread is not None:
            monitor._thread.join(timeout=5)
    assert not monitor._thread.is_alive()
    assert events == final_events
    assert closed == [True]
    assert unhandled == []


def test_call_site_display_ordinals_are_deterministic() -> None:
    """Multiple call sites use stable fractions independent of native snapshot order.

    The snapshot arrives as a dict built from Rust's ``HashMap``, whose iteration order is not
    deterministic, so display positions are derived from sorted call-site identities."""

    class Rec:
        def __init__(self) -> None:
            self.labels: dict[str, str] = {}

        def start_phase(self, phase: str, **kw: object) -> str:
            phase_id = str(kw.get("phase_id"))
            self.labels.setdefault(phase_id, str(kw.get("label")))
            return phase_id

        def advance(self, phase_id: str, n: int = 1, **_: object) -> None:
            return

    def labels_for(order: tuple[str, ...]) -> dict[str, str]:
        """Run one monitor whose snapshot yields `order`, and return phase_id -> display label."""
        rec = Rec()
        counts: list[dict[str, tuple[int, ...]]] = [{}]
        monitor = RowMonitor(lambda: counts[0], reporter=rec, interval=0.01)  # type: ignore[arg-type]
        counts[0] = {label: _udf_counts(rows=3) for label in order}
        monitor.start()
        monitor.stop()
        return dict(rec.labels)

    site_a, site_b = "infer(c, 'a?', BOOLEAN)", "infer(c, 'b?', BOOLEAN)"
    first = labels_for((site_a, site_b))  # both HashMap orders
    second = labels_for((site_b, site_a))

    assert first == second, f"display ordinals flipped with snapshot order: {first} vs {second}"
    assert sorted(first.values()) == ["Infer 1/2", "Infer 2/2"]


def test_token_functions_share_one_human_action_without_merging_machine_kinds() -> None:
    class Rec:
        def __init__(self) -> None:
            self.started: dict[str, tuple[str, str]] = {}

        def start_phase(self, phase: str, **kw: object) -> str:
            phase_id = str(kw.get("phase_id"))
            self.started[phase] = (str(kw.get("label")), str(kw.get("kind")))
            return phase_id

        def advance(self, phase_id: str, n: int = 1, **_: object) -> None:
            return

    single = Rec()
    RowMonitor(
        lambda: {"tokens(passage, 'model')": _udf_counts(rows=1)},
        reporter=single,
    )._tick()  # type: ignore[arg-type]
    assert single.started == {"tokens(passage, 'model')": ("Tokenize", "tokens")}

    rec = Rec()
    counts = {
        "tokenize(passage, 'model')": _udf_counts(rows=1),
        "tokens(passage, 'model')": _udf_counts(rows=1),
    }
    RowMonitor(lambda: counts, reporter=rec)._tick()  # type: ignore[arg-type]

    assert rec.started == {
        "tokenize(passage, 'model')": ("Tokenize 1/2", "tokenize"),
        "tokens(passage, 'model')": ("Tokenize 2/2", "tokens"),
    }


def test_single_call_site_has_no_ordinal_and_relabels_if_another_appears() -> None:
    class Rec:
        def __init__(self) -> None:
            self.labels: dict[str, str] = {}

        def start_phase(self, phase: str, **kw: object) -> str:
            phase_id = str(kw.get("phase_id"))
            self.labels[phase_id] = str(kw.get("label"))
            return phase_id

        def advance(self, phase_id: str, n: int = 1, **_: object) -> None:
            return

    rec = Rec()
    counts: dict[str, tuple[int, ...]] = {}
    monitor = RowMonitor(lambda: counts, reporter=rec)  # type: ignore[arg-type]
    counts["infer(c, 'a?', BOOLEAN)"] = _udf_counts(rows=1)
    monitor._tick()
    assert set(rec.labels.values()) == {"Infer"}

    counts["infer(c, 'b?', BOOLEAN)"] = _udf_counts(rows=1)
    monitor._tick()
    assert set(rec.labels.values()) == {"Infer 1/2", "Infer 2/2"}


def test_current_native_counter_schema_decodes_at_one_named_boundary() -> None:
    counters = decode_counts((6, 3, 5, 1, 2, 1, 90, 2, 9, 2, 7, 2, 1, 1, 0, 3271, 2))
    assert counters.activations == 3
    assert counters.rows == 5
    assert counters.cache_hits == 1
    assert counters.deduplicated_rows == 2
    assert counters.null_rows == 1
    assert counters.input_tokens == 90
    assert counters.input_token_observations == 2
    assert counters.output_tokens == 9
    assert counters.output_token_observations == 2
    assert counters.tokens == 7
    assert counters.token_observations == 2
    assert counters.preparations_started == 1
    assert counters.preparations_completed == 1
    assert counters.preparations_failed == 0
    assert counters.error_rows == 2
    assert counters.total_rows == 3270
    assert not hasattr(counters, "model_inputs")
    assert not hasattr(counters, "processed_tokens")


@pytest.mark.parametrize(
    "torn,settled",
    [
        (
            (6, 1, 0, 0, 0, 0, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            (6, 1, 0, 0, 0, 0, 100, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        ),
        (
            (6, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            (6, 1, 0, 0, 0, 0, 100, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        ),
    ],
)
def test_row_monitor_preserves_token_totals_across_torn_atomic_snapshots(
    torn: tuple[int, ...], settled: tuple[int, ...]
) -> None:
    """The two relaxed token counters may become visible in either order between polls."""
    reporter, events = _recording_reporter()
    current = {"infer(c, 'q?', BOOLEAN)": (6, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)}
    monitor = RowMonitor(lambda: current, reporter=reporter)

    monitor._tick()
    current["infer(c, 'q?', BOOLEAN)"] = torn
    monitor._tick()
    current["infer(c, 'q?', BOOLEAN)"] = settled
    monitor._tick()
    reporter.close()

    final = [event for event in events if event.kind == "infer" and event.event == "finished"][-1]
    assert final.metrics["input_tokens"] == 100
    assert final.metrics["input_token_observations"] == 1


def test_native_source_monitor_uses_query_local_handle_and_mcap_contract() -> None:
    """A fast native scan may finish before the monitor starts; its query handle preserves it."""
    reporter, events = _recording_reporter()
    current = {"mcap": (2, 1, 2, 11, 3, 1)}
    monitor = RowMonitor(
        None,
        reporter,
        source_snapshot=lambda: current,
        interval=0.01,
    )
    monitor.start()
    monitor.stop()
    reporter.close()

    phase = [event for event in events if event.phase_id == "source.read.mcap"]
    assert phase
    final = phase[-1]
    assert final.event == "finished" and final.kind == "read"
    assert final.label == "Read MCAP" and final.unit == "mcap"
    assert final.completed == 2 and final.total == 3
    assert final.metrics["messages"] == 11
    assert final.metrics["rows_read"] == 11
    assert final.termination_reason == "limit_reached"


def test_native_source_monitor_does_not_treat_mcap_work_settlement_as_exhaustion() -> None:
    reporter, events = _recording_reporter()
    current = {"mcap": (2, 1, 1, 4, 1, 1)}
    monitor = RowMonitor(
        None,
        reporter,
        source_snapshot=lambda: current,
        interval=3600,
    )

    monitor.start()
    monitor.stop()
    reporter.close()

    final = [event for event in events if event.phase_id == "source.read.mcap"][-1]
    assert final.completed == final.total == 1
    assert final.metrics["messages"] == 4
    assert final.termination_reason == "limit_reached"


def test_native_source_monitor_does_not_consume_a_preactivation_limit_edge() -> None:
    """A relaxed activation read may briefly trail the already-published terminal latch."""
    reporter, events = _recording_reporter()
    current = {"mcap": (2, 0, 0, 0, 1, 1)}
    monitor = RowMonitor(None, reporter, source_snapshot=lambda: current, interval=3600)

    monitor._tick_sources()
    current["mcap"] = (2, 1, 0, 1, 1, 1)
    monitor._tick_sources()
    reporter.close()

    final = [event for event in events if event.phase_id == "source.read.mcap"][-1]
    assert final.metrics["messages"] == 1
    assert final.termination_reason == "limit_reached"


def test_native_source_monitor_marks_the_exact_existing_python_phase() -> None:
    reporter, events = _recording_reporter()
    phase_id = reporter.start_phase(
        "Read",
        total=None,
        unit="document",
        kind="parse",
        label="Read documents",
        phase_id="source.documents",
    )
    current = {"phase:source.documents": (2, 1, 0, 0, 0, 1)}
    monitor = RowMonitor(
        None,
        reporter,
        source_snapshot=lambda: current,
        interval=3600,
    )

    monitor.start()
    monitor.stop()
    reporter.close()

    source_events = [event for event in events if event.phase_id == phase_id]
    assert len([event for event in source_events if event.event == "started"]) == 1
    assert not [event for event in source_events if event.event == "updated"]
    assert source_events[-1].termination_reason == "limit_reached"


def test_native_source_counter_schema_has_one_decoder() -> None:
    counters = decode_source_counts((2, 2, 3, 40, 5, 1))
    assert counters.activations == 2
    assert counters.sources == 3
    assert counters.messages == 40
    assert counters.total_sources == 5
    assert counters.limit_reached
    assert decode_source_counts((2, 2, 3, 40, 5)).sources == 0  # current version, wrong arity
    assert decode_source_counts((1, 2, 3, 40, 5, 0)).sources == 0  # right arity, wrong version


def test_long_label_is_preserved_without_ellipsis() -> None:
    long_label = (
        "infer(content, 'a very long prompt that runs on well past the bar width limit', BOOLEAN)"
    )

    r, events = _recording_reporter()
    phase_id = r.start_phase(long_label, total=None, unit="row")
    r.advance(phase_id)
    r.close()
    udf_events = [e for e in events if e.phase_id == phase_id]
    assert udf_events and all(e.label == long_label for e in udf_events)


class _FakeTqdm:
    """A tqdm stand-in that records every bar constructed."""

    instances: ClassVar[list[_FakeTqdm]] = []
    writes: ClassVar[list[str]] = []

    def __init__(self, **kwargs: object) -> None:
        class Layout:
            display = ""

        class Widget:
            def __init__(self) -> None:
                self.layout = Layout()

        class Container:
            children = (Widget(), Widget(), Widget())

        self.kwargs = kwargs
        self.container = Container()
        self.total = kwargs.get("total")
        self.leave = kwargs.get("leave")
        self.n = 0
        self.postfix = ""
        self.desc = str(kwargs.get("desc"))
        self.closed = False
        _FakeTqdm.instances.append(self)

    def set_description_str(self, value: str, **_: object) -> None:
        self.desc = value

    def set_postfix_str(self, value: str, **_: object) -> None:
        self.postfix = value

    def update(self, n: int) -> None:
        self.n += n

    def refresh(self) -> None:
        return

    def close(self) -> None:
        self.closed = True

    def __str__(self) -> str:
        return f"{self.desc}: {self.n}/{self.total}"

    @classmethod
    def write(cls, value: str, **_: object) -> None:
        cls.writes.append(value)


def _fake_tqdm_renderer(monkeypatch) -> renderers.TqdmRenderer:
    _FakeTqdm.instances = []
    _FakeTqdm.writes = []
    monkeypatch.setattr(renderers, "_get_tqdm_cls", lambda: _FakeTqdm)
    return renderers.TqdmRenderer()


@pytest.mark.parametrize("mode", ["auto", "tty"])
def test_tqdm_modes_use_tqdm_when_stderr_is_captured(monkeypatch, mode: str) -> None:
    monkeypatch.setattr(renderers.sys, "stderr", io.StringIO())
    monkeypatch.setattr(renderers, "_get_tqdm_cls", lambda: _FakeTqdm)

    renderer = renderers.make_renderer(mode)  # type: ignore[arg-type]

    assert isinstance(renderer, renderers.TqdmRenderer)


def test_explicit_line_and_off_modes_bypass_tqdm(monkeypatch) -> None:
    def fail_if_called() -> None:
        raise AssertionError("explicit non-tqdm modes must not construct tqdm")

    monkeypatch.setattr(renderers, "_get_tqdm_cls", fail_if_called)

    plain = renderers.make_renderer("plain")
    json_lines = renderers.make_renderer("json")
    off = renderers.make_renderer("off")

    assert isinstance(plain, renderers.LineRenderer)
    assert isinstance(json_lines, renderers.LineRenderer)
    assert isinstance(off, renderers.NullRenderer)


def _event(**overrides: object) -> P.ProgressEvent:
    fields: dict[str, object] = {
        "completed": 0,
        "total": None,
        "unit": "row",
        "elapsed_s": 0.0,
        "rate": 0.0,
        "event": "started",
        "kind": "infer",
        "phase_id": "infer.a",
        "label": "Infer",
    }
    fields.update(overrides)
    return P.ProgressEvent(**fields)  # type: ignore[arg-type]


def test_tqdm_omits_query_and_runtime_preparation_phases(monkeypatch) -> None:
    """Query and warm-runtime lifecycle events remain machine telemetry only."""
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(kind="query", phase_id="query", label="Chowder query"))
    renderer.emit(_event(kind="model_prepare", total=1, unit="model", phase_id="prepare.a"))
    assert _FakeTqdm.instances == []

    renderer.emit(_event(total=1))
    assert len(_FakeTqdm.instances) == 1
    bar = _FakeTqdm.instances[0]
    bar_format = str(bar.kwargs["bar_format"])
    assert bar_format.index("{desc}") < bar_format.index("{bar}")
    assert "…" not in bar.desc and "..." not in bar.desc
    assert "position" not in bar.kwargs, "tqdm must recycle positions across sequential phases"


def test_tqdm_refresh_cadence_is_time_based_not_adaptive(monkeypatch) -> None:
    """Real tqdm must repaint slow rows and metric-only events after a cache burst."""
    from tqdm import std

    now = 0.0
    frames: list[tuple[int, str | None]] = []

    class RecordingTqdm(std.tqdm):
        # Drive the real refresh gate with a fake clock, without a background monitor or sleeps.
        monitor_interval = 0

        def display(self, *args, **kwargs):
            frames.append((self.n, self.postfix))
            return True

    monkeypatch.setattr(std, "time", lambda: now)
    monkeypatch.setattr(renderers, "_get_tqdm_cls", lambda: RecordingTqdm)
    monkeypatch.setattr(renderers, "_in_notebook", lambda: False)
    renderer = renderers.TqdmRenderer()
    try:
        renderer.emit(_event(total=1_000))
        now += 2 * renderers._MIN_INTERVAL_S
        renderer.emit(_event(event="updated", total=1_000, completed=100))
        assert [n for n, _ in frames] == [0, 100]

        # Even after the burst, a single slow row repaints; updates within the interval do not.
        now += renderers._MIN_INTERVAL_S / 2
        renderer.emit(_event(event="updated", total=1_000, completed=101))
        assert len(frames) == 2
        now += 2 * renderers._MIN_INTERVAL_S
        renderer.emit(_event(event="updated", total=1_000, completed=102))
        assert [n for n, _ in frames] == [0, 100, 102]

        # Tokens, pages, and cache metrics can change without completing another primary item.
        metric_event = _event(
            event="updated", total=1_000, completed=102, metrics={"cache_hits": 100}
        )
        now += renderers._MIN_INTERVAL_S / 2
        renderer.emit(metric_event)
        assert len(frames) == 3
        now += 2 * renderers._MIN_INTERVAL_S
        renderer.emit(metric_event)
        assert len(frames) == 4
        assert frames[-1] == (102, "100 cache hits")
    finally:
        renderer.close()


def test_tqdm_unknown_semantic_total_is_a_count_up_line_without_a_bar(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(kind="source", label="Read images", unit="image", total=None))

    bar = _FakeTqdm.instances[0]
    assert bar.total is None
    assert bar.kwargs["bar_format"] == "{desc}: {n_fmt} [{elapsed}{postfix}]"


def test_notebook_unknown_total_hides_only_tqdm_progress_widget(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    monkeypatch.setattr(renderers, "_in_notebook", lambda: True)

    renderer.emit(_event(kind="infer", total=None))
    renderer.emit(
        _event(
            kind="infer",
            total=None,
            event="updated",
            completed=11,
            elapsed_s=0.5,
            rate=22.0,
        )
    )

    assert len(_FakeTqdm.instances) == 1, "unknown totals retain the same tqdm renderer"
    count = _FakeTqdm.instances[0]
    assert count.kwargs["dynamic_ncols"] is False
    assert count.kwargs["bar_format"] == "{desc}: {n_fmt} [{elapsed}{postfix}]{bar}"
    assert count.container.children[1].layout.display == "none"
    assert count.n == 11
    assert count.postfix == "45ms/row, 22.0 rows/s"

    renderer.emit(_event(phase_id="embed.a", kind="embed", label="Embed", total=12))
    assert len(_FakeTqdm.instances) == 2, "known notebook totals retain a real tqdm bar"
    known = _FakeTqdm.instances[1]
    assert known.kwargs["dynamic_ncols"] is True
    assert known.container.children[1].layout.display == ""


def test_notebook_unknown_total_falls_back_if_tqdm_widget_shape_changes(
    monkeypatch, caplog
) -> None:
    class ChangedWidgetTqdm(_FakeTqdm):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(**kwargs)
            self.container.children = ()

    _FakeTqdm.instances = []
    monkeypatch.setattr(renderers, "_get_tqdm_cls", lambda: ChangedWidgetTqdm)
    monkeypatch.setattr(renderers, "_in_notebook", lambda: True)
    renderers._warn_notebook_widget_shape.cache_clear()  # type: ignore[attr-defined]
    renderer = renderers.TqdmRenderer()

    with caplog.at_level("WARNING"):
        renderer.emit(_event(kind="infer", total=None))

    count = _FakeTqdm.instances[0]
    assert count.kwargs["dynamic_ncols"] is False
    assert "tqdm notebook widget layout changed" in caplog.text


def test_tqdm_unknown_byte_total_is_a_count_up_line_with_byte_rate(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(kind="download", label="Download artifact", unit="byte", total=None))

    bar = _FakeTqdm.instances[0]
    assert bar.total is None
    assert bar.kwargs["bar_format"] == ("{desc}: {n_fmt}{unit} [{elapsed}, {rate_fmt}{postfix}]")


def test_model_load_uses_an_immediate_real_unit_bar(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    load: dict[str, object] = {
        "kind": "model_load",
        "unit": "model",
        "total": 1,
        "phase_id": "load.a",
        "label": "Load Qwen3-4B-Q4_K_M",
        "metrics": {"model_route": "infer"},
    }
    renderer.emit(_event(**load))
    assert len(_FakeTqdm.instances) == 1
    bar = _FakeTqdm.instances[0]
    assert bar.desc == "Load Qwen3-4B-Q4_K_M"
    assert bar.total == 1 and bar.n == 0 and bar.leave is True

    renderer.emit(
        _event(
            **{**load, "metrics": {"models_loaded": 1, "model_load_failures": 0}},
            event="updated",
            completed=1,
            elapsed_s=6.25,
        )
    )
    assert bar.n == 1

    renderer.emit(_event(**load, event="finished", completed=1, status="success"))
    assert bar.closed and renderer._bars == {}


def test_verification_uses_one_scaled_byte_count_up(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(
        _event(
            kind="verify",
            phase_id="verify.a",
            label="Verify layout model",
            unit="byte",
            total=2 << 20,
        )
    )
    bar = _FakeTqdm.instances[0]
    assert bar.kwargs["unit"] == "B"
    assert bar.kwargs["unit_scale"] is True
    assert bar.kwargs["unit_divisor"] == 1000
    assert bar.total is None
    assert bar.desc == "Verify model artifacts"
    assert "{percentage" not in str(bar.kwargs["bar_format"])
    assert "{rate_fmt}" not in str(bar.kwargs["bar_format"])
    assert "{elapsed}" not in str(bar.kwargs["bar_format"])


def test_verification_display_does_not_charge_idle_query_time(monkeypatch) -> None:
    from tqdm import std

    now = 1_000.0
    frames: list[str] = []

    class RecordingTqdm(std.tqdm):
        monitor_interval = 0

        def display(self, *args, **kwargs):
            frames.append(str(self))
            return True

    monkeypatch.setattr(std, "time", lambda: now)
    monkeypatch.setattr(renderers, "_get_tqdm_cls", lambda: RecordingTqdm)
    monkeypatch.setattr(renderers, "_in_notebook", lambda: False)
    renderer = renderers.TqdmRenderer()
    verification = {"kind": "verify", "phase_id": "verify.a", "unit": "byte", "total": 1_000_000}
    try:
        renderer.emit(_event(**verification))
        now += 1.0
        renderer.emit(
            _event(
                **verification,
                event="finished",
                status="success",
                completed=1_000_000,
                elapsed_s=1.0,
                rate=1_000_000.0,
            )
        )
        assert frames[-1] == "Verify model artifacts: 1.00MB, 1 verified"

        # Parsing continues for ten minutes after hashing. Closing the shared row must not
        # turn a one-second hash into a ten-minute verification with a much lower byte rate.
        now += 600.0
    finally:
        renderer.close()
    assert frames[-1] == "Verify model artifacts: 1.00MB, 1 verified"


@pytest.mark.parametrize("notebook", [False, True])
def test_verification_row_aggregates_interleaved_files_and_retains_failures(
    monkeypatch, notebook
) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    monkeypatch.setattr(renderers, "_in_notebook", lambda: notebook)

    def emit(phase, event="started", completed=0, status="running"):
        renderer.emit(
            _event(
                kind="verify",
                phase_id=phase,
                unit="byte",
                total=10,
                event=event,
                completed=completed,
                status=status,
                metrics={"artifact_name": phase},
            )
        )

    emit("a")
    emit("b")
    emit("a", "updated", 4)
    emit("b", "updated", 3)
    emit("a", "finished", 10, "success")
    assert _FakeTqdm.instances[0].postfix == "1 verified, 1 active, b"
    emit("b", "finished", 7, "failed")
    emit("c")
    emit("c", "finished", 2, "cancelled")

    assert len(_FakeTqdm.instances) == 1
    bar = _FakeTqdm.instances[0]
    assert bar.n == 19 and bar.total is None and not bar.closed
    assert bar.postfix == "1 verified, 1 failed, 1 cancelled"
    if notebook:
        assert bar.container.children[1].layout.display == "none"
    renderer.close()
    assert bar.closed and renderer._bars == {}


@pytest.mark.parametrize("verification_first", [False, True])
@pytest.mark.parametrize("finish_source_first", [False, True])
@pytest.mark.parametrize("source_kind", ["read", "parse"])
def test_verification_terminal_summary_precedes_sources_without_stale_rows(
    monkeypatch, verification_first, finish_source_first, source_kind
) -> None:
    import re

    from tqdm import std

    output = io.StringIO()
    monkeypatch.setattr(renderers.sys, "stderr", output)
    monkeypatch.setattr(renderers, "_get_tqdm_cls", lambda: std.tqdm)
    monkeypatch.setattr(renderers, "_in_notebook", lambda: False)
    renderer = renderers.TqdmRenderer()
    source = dict(
        kind=source_kind, phase_id="source", label="Read documents", unit="document", total=3
    )
    verify = dict(kind="verify", phase_id="verify.a", label="Verify a", unit="byte", total=10)
    try:
        for phase in [verify, source] if verification_first else [source, verify]:
            renderer.emit(_event(**phase))
        if finish_source_first:
            renderer.emit(_event(**source, event="finished", status="success", completed=3))
        renderer.emit(_event(**verify, event="finished", status="success", completed=10))
        # Another lazy artifact must reuse the aggregate even if its source has already finished.
        verify["phase_id"] = "verify.b"
        renderer.emit(_event(**verify))
        renderer.emit(_event(**verify, event="finished", status="failed", completed=4))
        if not finish_source_first:
            renderer.emit(_event(**source, event="finished", status="success", completed=3))
    finally:
        renderer.close()
    output.write("PROMPT>")

    # Interpret tqdm's carriage returns and cursor motion on a wide terminal. Counting strings
    # in the raw stream cannot distinguish redraws from stale rows or prompt overprinting.
    rows: dict[int, list[str]] = {}
    x = y = 0
    for token in re.findall(r"\x1b\[[0-9;]*[A-Za-z]|[^\x1b]", output.getvalue()):
        if token.startswith("\x1b["):
            assert token[-1] in {"A", "B"}, f"unhandled terminal command {token!r}"
            distance = int(token[2:-1] or "1")
            y = max(0, y - distance) if token[-1] == "A" else y + distance
        elif token == "\r":
            x = 0
        elif token == "\n":
            y += 1
            x = 0
        else:
            row = rows.setdefault(y, [])
            row.extend(" " for _ in range(x - len(row) + 1))
            row[x] = token
            x += 1
    lines = ["".join(rows.get(index, [])).rstrip() for index in range(max(rows) + 1)]
    assert len(lines) == 3
    assert lines[0] == "Verify model artifacts: 14.0B, 1 verified, 1 failed"
    assert lines[1].startswith("Read documents: 100%|") and "3/3" in lines[1]
    assert lines[2] == "PROMPT>"


@pytest.mark.parametrize("delayed_event", ["started", "updated", "finished"])
def test_reporter_delivers_in_flight_events_before_renderer_close(
    monkeypatch, delayed_event
) -> None:
    import threading

    renderer = _fake_tqdm_renderer(monkeypatch)
    reporter, events = _recording_reporter()
    recorder_emit = reporter._renderer.emit

    original_render = renderer.emit

    def record(event):
        recorder_emit(event)
        original_render(event)

    monkeypatch.setattr(renderer, "emit", record)
    reporter._renderer = renderer
    stalled, resume = threading.Event(), threading.Event()
    closing, closed = threading.Event(), threading.Event()
    original_emit = reporter._emit

    def delayed_emit(event):
        if (
            threading.current_thread() is worker
            and event.kind == "verify"
            and event.event == delayed_event
        ):
            stalled.set()
            assert resume.wait(5)
        original_emit(event)

    monkeypatch.setattr(reporter, "_emit", delayed_emit)

    def verify():
        phase = reporter.start_phase("Verify", kind="verify", unit="byte", total=3)
        reporter.advance(phase, 3)
        reporter.finish_phase(phase)

    def close():
        closing.set()
        reporter.close(status="cancelled", termination_reason="interrupt")
        closed.set()

    worker = threading.Thread(target=verify)
    closer = threading.Thread(target=close)
    worker.start()
    try:
        assert stalled.wait(5)
        closer.start()
        assert closing.wait(5)
        assert not closed.wait(0.05), "shutdown overtook an event awaiting delivery"
    finally:
        resume.set()
        worker.join(5)
        if closer.ident is not None:
            closer.join(5)
    assert not worker.is_alive()
    assert not closer.is_alive() and closed.is_set()
    assert events[-1].kind == "query" and events[-1].event == "finished"
    assert events[-1].status == "cancelled"
    verification = [event for event in events if event.kind == "verify"]
    assert verification[0].event == "started" and verification[-1].event == "finished"
    assert delayed_event in [event.event for event in verification]
    if delayed_event == "finished":
        assert verification[-1].status == "success"
    assert renderer._bars == {}
    assert all(bar.closed for bar in _FakeTqdm.instances)


def test_fast_model_load_is_not_held_behind_a_display_timer(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    load = {"kind": "model_load", "phase_id": "load.a", "unit": "model", "label": "layout model"}
    renderer.emit(_event(total=1, **load))
    assert len(_FakeTqdm.instances) == 1
    renderer.emit(
        _event(**load, event="updated", completed=1, elapsed_s=0.02, metrics={"models_loaded": 1})
    )
    assert _FakeTqdm.instances[0].n == 1


def test_announce_load_closes_its_bar_before_the_query_finishes(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    reporter = P.ProgressReporter(mode="off")
    reporter._renderer = renderer  # type: ignore[assignment]

    with P.announce_load(reporter, "layout model", route="read_documents"):
        pass

    assert len(_FakeTqdm.instances) == 1
    assert _FakeTqdm.instances[0].closed
    assert renderer._bars == {}
    reporter.close()


def test_nested_model_load_moves_to_scrollback_without_closing_source_bar(monkeypatch) -> None:
    monkeypatch.setattr(renderers, "_in_notebook", lambda: False)
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(kind="source", phase_id="source", label="Read documents", total=3))
    renderer.emit(
        _event(
            kind="model_load",
            phase_id="load",
            label="Load layout model",
            total=1,
            unit="model",
        )
    )
    source, load = _FakeTqdm.instances

    renderer.emit(
        _event(
            kind="model_load",
            phase_id="load",
            label="Load layout model",
            total=1,
            completed=1,
            unit="model",
            event="finished",
        )
    )

    assert not source.closed
    assert load.closed and load.leave is False
    assert _FakeTqdm.writes == ["Load layout model: 1/1"]
    assert set(renderer._bars) == {"source"}


def test_download_bar_uses_bytes_and_one_transfer_rate(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    download = {
        "kind": "download",
        "phase_id": "download.runtime",
        "unit": "byte",
        "total": 18_100_000,
        "label": "Download llama-server runtime",
    }
    renderer.emit(_event(**download))
    bar = _FakeTqdm.instances[0]
    assert bar.desc == "Download llama-server runtime"
    assert bar.kwargs["unit"] == "B"
    assert bar.kwargs["unit_scale"] is True
    assert bar.kwargs["unit_divisor"] == 1000
    bar_format = str(bar.kwargs["bar_format"])
    assert "{rate_fmt}" in bar_format and "{postfix}" in bar_format
    assert "{n_fmt}{unit}/{total_fmt}{unit}" in bar_format

    renderer.emit(_event(**download, event="updated", completed=1_048_576, elapsed_s=0.5))
    assert bar.n == 1_048_576 and bar.postfix == ""
    renderer.emit(
        _event(
            **download,
            event="finished",
            completed=1_048_576,
            elapsed_s=0.5,
            status="failed",
        )
    )
    assert bar.closed and bar.postfix == "failed"


def test_decimal_byte_format_spells_out_mb() -> None:
    from tqdm import tqdm

    rendered = tqdm.format_meter(
        18_100_000,
        18_100_000,
        1.0,
        unit="B",
        unit_scale=True,
        unit_divisor=1000,
        bar_format="{n_fmt}{unit}/{total_fmt}{unit} [{rate_fmt}]",
    )
    assert rendered == "18.1MB/18.1MB [18.1MB/s]"


def test_successful_limit_bar_is_kept_with_a_subtle_postfix(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    event = {
        "kind": "read",
        "phase_id": "source.read.video",
        "label": "Read videos",
        "total": None,
        "unit": "video",
    }
    renderer.emit(_event(**event))
    renderer.emit(
        _event(
            **event,
            completed=1,
            event="finished",
            status="success",
            termination_reason="limit_reached",
        )
    )
    bar = _FakeTqdm.instances[0]
    assert bar.closed and bar.leave is True
    assert bar.postfix.endswith("limit")


def test_terminal_event_clears_a_stale_tqdm_postfix(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    event = {"kind": "infer", "phase_id": "infer.a", "label": "Infer", "total": 2}
    renderer.emit(_event(**event))
    renderer.emit(_event(**event, completed=1, event="updated", metrics={"cache_hits": 1}))
    assert _FakeTqdm.instances[0].postfix
    renderer.emit(_event(**event, completed=0, event="finished", status="success", metrics={}))
    assert _FakeTqdm.instances[0].postfix == ""


def test_announce_download_finishes_independently_of_query() -> None:
    reporter, events = _recording_reporter()
    with P.announce_download(
        reporter,
        "llama-server runtime for local inference",
        total=7,
        source="https://artifacts.chowder.ai/runtime",
    ) as advance:
        assert advance is not None
        advance(3)
        advance(4)

    finished = [event for event in events if event.kind == "download" and event.event == "finished"]
    assert len(finished) == 1
    assert finished[0].completed == 7 and finished[0].status == "success"
    assert finished[0].termination_reason == "completed"

    reporter.close(status="failed", termination_reason="error")
    assert finished[0].status == "success", "later query failure must not rewrite the transfer"


def test_announce_download_normalizes_zero_total_to_unknown() -> None:
    reporter, events = _recording_reporter()
    with P.announce_download(reporter, "model", total=0) as advance:
        assert advance is not None
        advance(3)

    downloads = [event for event in events if event.kind == "download"]
    assert downloads[0].total is None
    assert downloads[-1].completed == 3
    assert downloads[-1].total is None


@pytest.mark.parametrize("total", [0, -1])
def test_download_counter_and_phase_share_normalized_totals(total: int) -> None:
    from chowder.runtime._transfer_progress import TransferProgress

    reporter, events = _recording_reporter()
    with P.announce_download(reporter, "model", total=total) as advance:
        transfer = TransferProgress(total=total, advance=advance)
        transfer.update(3)
        transfer.close()
    downloads = [event for event in events if event.kind == "download"]
    assert transfer.total is None
    assert all(event.total is None for event in downloads)
    assert downloads[-1].completed == 3


def test_empty_verification_retains_a_known_zero_total(tmp_path: Path) -> None:
    from chowder.runtime.artifact_progress import ArtifactProgress
    from chowder.runtime.artifact_reference import LocalArtifactReference

    path = tmp_path / "empty.bin"
    path.touch()
    reporter, events = _recording_reporter()
    with ArtifactProgress(reporter, "infer").verifying(
        LocalArtifactReference.from_path(path), path
    ) as advance:
        from chowder.runtime.artifact_identity import identify_local_artifact

        identify_local_artifact(path, advance=advance)
    verification = [event for event in events if event.kind == "verify"]
    assert verification
    assert verification[-1].total == verification[-1].completed == 0


def test_announce_download_records_failure_even_if_caller_falls_back() -> None:
    reporter, events = _recording_reporter()
    with pytest.raises(OSError), P.announce_download(reporter, "runtime", total=10):
        raise OSError("offline")

    finished = [event for event in events if event.kind == "download" and event.event == "finished"]
    assert len(finished) == 1
    assert finished[0].status == "failed"
    assert finished[0].termination_reason == "error"
    assert finished[0].metrics["error"] == "offline"


def test_announce_download_preserves_interrupt_cancellation() -> None:
    reporter, events = _recording_reporter()
    with (
        pytest.raises(KeyboardInterrupt),
        P.announce_download(reporter, "runtime", total=10),
    ):
        raise KeyboardInterrupt

    finished = [event for event in events if event.kind == "download" and event.event == "finished"]
    assert len(finished) == 1
    assert finished[0].status == "cancelled"
    assert finished[0].termination_reason == "interrupt"
    assert finished[0].metrics["error"] == "KeyboardInterrupt"


def test_announce_download_omits_transport_callback_when_progress_is_off() -> None:
    with P.announce_download(None, "runtime", total=10) as advance:
        assert advance is None


def test_inactive_artifact_verification_does_not_stat(tmp_path: Path) -> None:
    from chowder.runtime.artifact_progress import ArtifactProgress
    from chowder.runtime.artifact_reference import LocalArtifactReference

    missing = tmp_path / "missing.gguf"

    with ArtifactProgress(P.NullReporter(), "infer").verifying(
        LocalArtifactReference.from_path(missing), missing
    ) as advance:
        assert advance is None


def test_artifact_verification_without_reads_does_not_stat(tmp_path: Path, monkeypatch) -> None:
    from chowder.runtime.artifact_progress import ArtifactProgress
    from chowder.runtime.artifact_reference import LocalArtifactReference

    path = tmp_path / "cached.gguf"
    reference = LocalArtifactReference.from_path(path)
    reporter, events = _recording_reporter()

    def unexpected_stat(*_args, **_kwargs):
        pytest.fail("a silent hash memo hit must not trigger a presentation-only stat")

    monkeypatch.setattr(Path, "stat", unexpected_stat)
    with ArtifactProgress(reporter, "infer").verifying(reference, path) as advance:
        assert callable(advance)

    assert not [event for event in events if event.kind == "verify"]


def test_active_artifact_verification_preserves_file_errors(tmp_path: Path) -> None:
    from chowder.runtime.artifact_identity import identify_local_artifact
    from chowder.runtime.artifact_progress import ArtifactProgress
    from chowder.runtime.artifact_reference import LocalArtifactReference

    missing = tmp_path / "missing.gguf"
    reference = LocalArtifactReference.from_path(missing)
    reporter, events = _recording_reporter()
    with (
        pytest.raises(FileNotFoundError),
        ArtifactProgress(reporter, "infer").verifying(reference, missing) as advance,
    ):
        identify_local_artifact(missing, advance=advance)
    verification = [event for event in events if event.kind == "verify"]
    assert [(event.event, event.status) for event in verification] == [
        ("started", "running"),
        ("finished", "failed"),
    ]
    assert verification[-1].total is None


@pytest.mark.parametrize("failure", ["size", "cached_digest"])
def test_verification_reports_failures_without_a_read(tmp_path, monkeypatch, failure) -> None:
    import time
    from types import SimpleNamespace

    from chowder.runtime import artifact_identity
    from chowder.runtime.artifact_progress import ArtifactProgress
    from chowder.runtime.artifact_reference import LocalArtifactReference
    from chowder.runtime.model_artifact import (
        ArtifactMismatch,
        ArtifactVerification,
        verify_artifact_file,
    )

    path = tmp_path / "model.bin"
    path.write_bytes(b"bad")
    clock = time.time_ns() + 20_000_000_000
    monkeypatch.setattr(artifact_identity, "time", SimpleNamespace(time_ns=lambda: clock))
    artifact_identity.identify_local_artifact(path)

    def unexpected_read(*args, **kwargs):
        pytest.fail("this verification should fail without hashing")

    monkeypatch.setattr(artifact_identity, "_hash_file", unexpected_read)
    reporter, events = _recording_reporter()
    with (
        pytest.raises(ArtifactMismatch),
        ArtifactProgress(reporter, "infer").verifying(
            LocalArtifactReference.from_path(path), path
        ) as advance,
    ):
        verify_artifact_file(
            path,
            ArtifactVerification("test", "0" * 64, 4 if failure == "size" else 3),
            family="test",
            advance=advance,
        )
    verification = [event for event in events if event.kind == "verify"]
    assert [(event.event, event.status, event.completed) for event in verification] == [
        ("started", "running", 0),
        ("finished", "failed", 0),
    ]
    assert "error" in verification[-1].metrics


@pytest.mark.parametrize("replacement", [None, b"tiny"])
def test_verification_uses_reader_snapshot_after_symlink_changes(
    tmp_path, monkeypatch, replacement
) -> None:
    from chowder.runtime import artifact_identity
    from chowder.runtime.artifact_progress import ArtifactProgress
    from chowder.runtime.artifact_reference import LocalArtifactReference

    blob = tmp_path / "blob"
    blob.write_bytes(b"x" * 3_000_000)
    path = tmp_path / "model.gguf"
    path.symlink_to(blob)
    real_hash = artifact_identity._hash_file

    def change_snapshot(path_to_hash, advance=None):
        path.unlink()
        if replacement is not None:
            other = tmp_path / "other"
            other.write_bytes(replacement)
            path.symlink_to(other)
        return real_hash(path_to_hash, advance)

    monkeypatch.setattr(artifact_identity, "_hash_file", change_snapshot)
    reporter, events = _recording_reporter()
    with ArtifactProgress(reporter, "infer").verifying(
        LocalArtifactReference.from_path(path), path
    ) as advance:
        identity = artifact_identity.identify_local_artifact(path, advance=advance)
    verification = [event for event in events if event.kind == "verify"]
    assert verification[-1].status == "success"
    assert verification[-1].completed == verification[-1].total == identity.size_bytes == 3_000_000


def test_verification_first_update_reports_real_bytes(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from chowder._progress import _reporter
    from chowder.runtime.artifact_identity import identify_local_artifact
    from chowder.runtime.artifact_progress import ArtifactProgress
    from chowder.runtime.artifact_reference import LocalArtifactReference

    path = tmp_path / "model.bin"
    path.write_bytes(b"x" * (3 << 20))
    monkeypatch.setattr(
        _reporter, "time", SimpleNamespace(monotonic=lambda: 1_000.0, time=lambda: 1_000.0)
    )
    reporter, events = _recording_reporter()
    reporter._phase_update_interval = 1.0
    with ArtifactProgress(reporter, "infer").verifying(
        LocalArtifactReference.from_path(path), path
    ) as advance:
        identify_local_artifact(path, advance=advance)
    verification = [event for event in events if event.kind == "verify"]
    assert [(event.event, event.completed) for event in verification] == [
        ("started", 0),
        ("updated", 1 << 20),
        ("finished", 3 << 20),
    ]


def test_artifact_scope_preserves_missing_execution_diagnostic(caplog) -> None:
    from chowder.runtime.artifact_progress import (
        announcing_artifact_downloads,
        current_artifact_progress,
    )

    router = P.ProgressRouter(P.ProgressConfig(mode="auto"))
    with (
        caplog.at_level("WARNING", logger="chowder.progress"),
        announcing_artifact_downloads(router, route="infer"),
    ):
        progress = current_artifact_progress()

    assert progress is not None
    assert isinstance(progress.reporter, P.NullReporter)
    assert [record.message for record in caplog.records] == [
        "query work reached Chowder progress without an execution identity; "
        "progress from this concurrency boundary will be omitted"
    ]


def test_bar_postfix_reports_cache_hits_without_model_inputs(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(total=2))
    counts: dict[str, object] = {"cache_hits": 0}
    renderer.emit(_event(event="updated", completed=1, total=2, metrics=counts))
    assert _FakeTqdm.instances[0].postfix == ""
    counts = {"cache_hits": 3}
    renderer.emit(_event(event="updated", completed=2, total=2, metrics=counts))
    assert _FakeTqdm.instances[0].postfix == "3 cache hits"
    # And the counts themselves carry no unit noun — tqdm's `{unit}` is a fixed string, so it read
    # "500/500 row"; the noun lives in the description and Chowder's latency postfix.
    assert "{unit}" not in str(_FakeTqdm.instances[0].kwargs["bar_format"])


@pytest.mark.parametrize("count,expected", [(0, ""), (1, "1 error"), (3, "3 errors")])
def test_bar_reports_nonzero_error_rows(monkeypatch, count, expected) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(total=3))
    renderer.emit(_event(event="updated", completed=3, total=3, metrics={"error_rows": count}))
    assert _FakeTqdm.instances[0].postfix == expected


def test_row_monitor_publishes_late_error_counts_without_double_counting() -> None:
    reporter, events = _recording_reporter()
    counts = list(_udf_counts(rows=3))
    monitor = RowMonitor(lambda: {"infer(c, 'q', BOOLEAN)": counts}, reporter=reporter)
    monitor._tick()
    counts[16] = 2  # Envelope classification can become visible after processed rows.
    monitor._tick()
    monitor._tick()
    reporter.close()
    phase = next(e for e in events if e.kind == "infer" and e.event == "finished")
    assert phase.completed == 3
    assert phase.metrics["error_rows"] == 2
    assert events[-1].metrics["error_rows"] == 2


@pytest.mark.parametrize(
    ("elapsed_s", "completed", "unit", "expected"),
    [
        (0.0004, 1, "row", "400µs/row"),
        (0.73, 1, "image", "730ms/image"),
        (3.2, 1, "document", "3.2s/document"),
        (150.0, 2, "video", "1.2min/video"),
        (7200.0, 2, "video", "1.0h/video"),
    ],
)
def test_tty_latency_has_one_stable_time_per_item_orientation(
    monkeypatch, elapsed_s: float, completed: int, unit: str, expected: str
) -> None:
    """Human progress never flips between item/s and s/item merely because a run crossed 1 Hz."""
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(total=completed, unit=unit, kind="read"))
    renderer.emit(
        _event(
            event="updated",
            total=completed,
            completed=completed,
            elapsed_s=elapsed_s,
            unit=unit,
            kind="read",
        )
    )
    bar = _FakeTqdm.instances[0]
    assert bar.postfix == expected
    assert "{rate_fmt}" not in str(bar.kwargs["bar_format"])


def test_tty_infer_shows_row_rate_and_authoritative_input_output_tokens(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(total=10, kind="infer"))
    renderer.emit(
        _event(
            event="updated",
            total=10,
            completed=4,
            elapsed_s=2.0,
            rate=2.0,
            kind="infer",
            metrics={
                "input_tokens": 4_000,
                "input_token_observations": 3,
                "output_tokens": 636,
                "output_token_observations": 3,
                "cache_hits": 1,
            },
        )
    )
    assert _FakeTqdm.instances[0].postfix == (
        "500ms/row, 2.0 rows/s, 4,000 input tokens, 636 output tokens, 1 cache hit"
    )


def test_tty_embed_distinguishes_zero_input_tokens_from_unavailable_telemetry(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(total=1, kind="embed"))
    renderer.emit(
        _event(
            event="updated",
            total=1,
            completed=1,
            elapsed_s=1.0,
            rate=1.0,
            kind="embed",
            metrics={},
        )
    )
    assert _FakeTqdm.instances[0].postfix == "1.0s/row, 1.0 rows/s"
    renderer.emit(
        _event(
            event="updated",
            total=2,
            completed=2,
            elapsed_s=2.0,
            rate=1.0,
            kind="embed",
            metrics={"input_tokens": 0, "input_token_observations": 1},
        )
    )
    assert _FakeTqdm.instances[0].postfix == "1.0s/row, 1.0 rows/s, 0 input tokens"


@pytest.mark.parametrize("kind", ["tokenize", "tokens"])
def test_tty_token_udfs_show_exact_token_counts(monkeypatch, kind: str) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(total=2, kind=kind))
    renderer.emit(
        _event(
            event="updated",
            total=2,
            completed=2,
            elapsed_s=0.5,
            rate=4.0,
            kind=kind,
            metrics={"tokens": 3, "token_observations": 2},
        )
    )
    assert _FakeTqdm.instances[0].postfix == "250ms/row, 4.0 rows/s, 3 tokens"


def test_tty_udf_metrics_only_tick_does_not_show_zero_row_rate(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(total=1, kind="infer"))
    renderer.emit(
        _event(
            event="updated",
            completed=0,
            elapsed_s=1.0,
            rate=0.0,
            kind="infer",
            metrics={"cache_hits": 1},
        )
    )
    assert _FakeTqdm.instances[0].postfix == "1 cache hit"


def test_tty_documents_show_document_and_page_latency(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(total=15, unit="document", label="Read documents"))
    renderer.emit(
        _event(
            event="updated",
            total=15,
            completed=7,
            elapsed_s=84.0,
            unit="document",
            label="Read documents",
            metrics={"pages": 161, "cached_documents": 1},
        )
    )
    assert _FakeTqdm.instances[0].postfix == "12.0s/document, 522ms/page, 161 pages, 1 cached"


def test_tty_documents_hide_page_latency_until_a_page_exists(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(total=1, unit="document", label="Read documents"))
    renderer.emit(
        _event(
            event="updated",
            total=1,
            completed=1,
            elapsed_s=3.2,
            unit="document",
            label="Read documents",
            metrics={"pages": 0},
        )
    )
    assert _FakeTqdm.instances[0].postfix == "3.2s/document"


def test_tty_humanizes_media_seconds_as_secondary_work(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(_event(total=2, unit="video", label="Read videos"))
    renderer.emit(
        _event(
            event="updated",
            total=2,
            completed=2,
            elapsed_s=74.0,
            unit="video",
            label="Read videos",
            metrics={"frames": 612, "media_seconds": 6120.0},
        )
    )
    assert _FakeTqdm.instances[0].postfix == "37.0s/video, 1.7h media, 612 frames"


def test_tty_renders_mcap_as_time_per_mcap_with_messages_only(monkeypatch) -> None:
    renderer = _fake_tqdm_renderer(monkeypatch)
    renderer.emit(
        _event(
            total=5,
            unit="mcap",
            label="Read MCAP",
            kind="read",
            phase_id="source.read.mcap",
        )
    )
    renderer.emit(
        _event(
            event="updated",
            total=5,
            completed=3,
            elapsed_s=12.6,
            unit="mcap",
            label="Read MCAP",
            kind="read",
            phase_id="source.read.mcap",
            metrics={"messages": 1_800_000, "bytes_read": 2_400_000_000},
        )
    )
    assert _FakeTqdm.instances[0].postfix == "4.2s/mcap, 1,800,000 messages"


def test_control_characters_never_reach_display_label() -> None:
    r, events = _recording_reporter()
    raw = "infer(content, 'bad\r\n\x1b[2Jprompt', BOOLEAN)"
    phase_id = r.start_phase(raw, total=None, unit="row", label=raw)
    r.advance(phase_id)
    r.close()
    displayed = [e.label for e in events if e.phase_id == phase_id]
    assert displayed
    assert all(
        "\r" not in label and "\n" not in label and "\x1b" not in label for label in displayed
    )


def test_query_lifecycle_has_stable_run_and_terminal_summary() -> None:
    r, events = _recording_reporter()
    phase_id = r.start_phase("Read", total=10, unit="row", kind="read", phase_id="source.read")
    r.advance(phase_id, 3)
    r.advance_output(2)
    r.close()
    assert {e.run_id for e in events} == {r.run_id}
    finished = events[-1]
    assert finished.kind == "query" and finished.event == "finished"
    assert finished.status == "success"
    assert finished.termination_reason == "completed"
    assert finished.metrics["rows_out"] == 2
    # A reason is TERMINAL information: it rides every `finished` event (so a consumer filtering to
    # one phase still learns why the query ended) and nothing before one.
    assert all(e.termination_reason is None for e in events if e.event != "finished")
    assert all(e.termination_reason == "completed" for e in events if e.event == "finished")


def test_query_cancellation_has_explicit_reason() -> None:
    r, events = _recording_reporter()
    phase_id = r.start_phase("Read", total=10, unit="row")
    r.advance(phase_id, 3)
    r.close(status="cancelled", termination_reason="consumer_stopped")
    assert events[-1].status == "cancelled"
    assert events[-1].termination_reason == "consumer_stopped"


def test_unique_phase_instances_do_not_merge_same_kind_scans() -> None:
    r, events = _recording_reporter()
    first = r.start_phase("Read", total=2, unit="image", phase_id="source.read.image", unique=True)
    second = r.start_phase("Read", total=3, unit="image", phase_id="source.read.image", unique=True)
    r.advance(first)
    r.advance(second, 2)
    r.close()
    updates = [event for event in events if event.event == "updated" and event.kind != "query"]
    assert first != second
    assert {(event.phase_id, event.completed, event.total) for event in updates} == {
        (first, 1, 2),
        (second, 2, 3),
    }


@pytest.mark.parametrize("close_fails", [False, True])
def test_renderer_failure_does_not_break_query(caplog, close_fails) -> None:
    calls = []

    class BrokenRenderer:
        def emit(self, _event: P.ProgressEvent) -> None:
            calls.append("emit")
            raise OSError("stderr closed")

        def close(self) -> None:
            calls.append("close")
            if close_fails:
                raise OSError("close failed")

    r = P.ProgressReporter(mode="off")
    r._renderer = BrokenRenderer()  # type: ignore[assignment]
    with caplog.at_level("WARNING"):
        phase_id = r.start_phase("Read", total=1, unit="row")
        r.advance(phase_id)
        r.close()
        r.close()
    assert r._closed is True
    assert calls == ["emit", "close"]
    assert "renderer raised" in caplog.text


def test_tty_mode_skips_query_events_and_output_accounting(monkeypatch) -> None:
    reporter, events, _closed = _recording_mode_reporter(monkeypatch, "tty")
    for _ in range(10_000):
        reporter.advance_output(1)

    phase_id = reporter.start_phase("Read", total=1, unit="row")
    reporter.advance(phase_id)
    reporter.close()

    assert events and all(event.kind != "query" for event in events)


def test_missing_tqdm_resolves_to_plain_before_event_policy(monkeypatch) -> None:
    renderers.effective_progress_mode.cache_clear()
    monkeypatch.setattr(renderers.importlib.util, "find_spec", lambda _name: None)
    try:
        assert P.ProgressConfig(mode="auto").effective_mode == "plain"
        reporter, events, _closed = _recording_mode_reporter(monkeypatch, "auto")
        reporter.start()
        reporter.advance_output(2)
        reporter.close()
    finally:
        renderers.effective_progress_mode.cache_clear()

    assert [(event.kind, event.event) for event in events] == [
        ("query", "started"),
        ("query", "finished"),
    ]
    assert events[-1].completed == 2
    assert events[-1].metrics["rows_out"] == 2


def test_phase_updates_are_coalesced_before_rendering(monkeypatch) -> None:
    import chowder._progress._reporter as reporter_module

    monkeypatch.setattr(reporter_module.time, "monotonic", lambda: 10.0)
    reporter, events, _closed = _recording_mode_reporter(monkeypatch, "json")
    phase_id = reporter.start_phase("Read", total=10_000, unit="row")
    for _ in range(10_000):
        reporter.advance(phase_id)
    reporter.close()

    updates = [event for event in events if event.phase_id == phase_id and event.event == "updated"]
    assert len(updates) == 1 and updates[0].completed == 1
    assert events[-2].phase_id == phase_id and events[-2].completed == 10_000
    assert events[-1].kind == "query" and events[-1].event == "finished"


def test_reporter_close_renders_terminal_event_before_returning(monkeypatch) -> None:
    reporter, events, closed = _recording_mode_reporter(monkeypatch, "json")
    reporter.advance_output(1)
    reporter.close()

    assert closed == [True]
    assert events[-1].kind == "query" and events[-1].event == "finished"
    assert events[-1].completed == 1


def test_line_mode_execution_progress_reports_only_final_rows_for_tiny_batches(
    monkeypatch,
) -> None:
    reporter, events = _recording_reporter()
    monkeypatch.setattr(P.ProgressConfig, "reporter", lambda *_args, **_kwargs: reporter)
    execution_progress = P.ExecutionProgress(
        P.ProgressRouter(P.ProgressConfig(mode="json")),
        lambda: {},
        execution_id=23,
        counted=False,
        native_source=False,
        source_progress=object(),
    )

    with execution_progress:
        for _ in range(10_000):
            execution_progress.advance_output(1)

    updates = [
        event.completed for event in events if event.kind == "query" and event.event == "updated"
    ]
    assert updates == []
    assert events[-1].completed == 10_000
    assert events[-1].metrics["rows_out"] == 10_000


@pytest.mark.parametrize("query_fails", [False, True])
def test_output_flush_failure_cannot_replace_result_or_skip_reporter_cleanup(
    monkeypatch, caplog, query_fails
) -> None:
    reporter, events = _recording_reporter()
    monkeypatch.setattr(P.ProgressConfig, "reporter", lambda *_args, **_kwargs: reporter)

    def fail_output(_rows):
        raise RuntimeError("output observer failed")

    monkeypatch.setattr(reporter, "advance_output", fail_output)
    router = P.ProgressRouter(P.ProgressConfig(mode="json"))
    progress = P.ExecutionProgress(
        router,
        lambda: {},
        execution_id=23,
        counted=False,
        native_source=False,
        source_progress=object(),
    )
    with (
        pytest.raises(ValueError, match="query failure") if query_fails else nullcontext(),
        progress,
    ):
        progress.advance_output(1)
        if query_fails:
            raise ValueError("query failure")
    assert router.reporter_for(23) is None
    assert not progress.tracks_output
    assert events[-1].event == "finished"
    assert events[-1].status == ("failed" if query_fails else "success")
    assert "output observer failed" in caplog.text


def test_plain_renderer_is_sparse_single_line_and_ansi_free(capsys) -> None:
    r = P.ProgressReporter(mode="plain")
    phase_id = r.start_phase("raw\x1b[2J", total=2, unit="row", label="Safe\nlabel")
    r.advance(phase_id, metrics={"cache_hits": 1})
    r.close()
    lines = capsys.readouterr().err.splitlines()
    assert lines and all(line.startswith("chowder.progress ") for line in lines)
    assert all("\x1b" not in line and "\r" not in line for line in lines)
    assert any("event=finished" in line and "kind=query" in line for line in lines)
    assert any("metric.cache_hits=1" in line for line in lines)


@pytest.mark.parametrize("mode", ["plain", "json"])
def test_line_renderers_expose_a_limit_aware_phase_reason(mode: P.ProgressMode, capsys) -> None:
    reporter = P.ProgressReporter(mode=mode)
    phase_id = reporter.start_phase(
        "Read", total=None, unit="video", kind="read", phase_id="source.read.video"
    )
    reporter.advance(phase_id)
    reporter.mark_phase_termination(phase_id, "limit_reached")
    reporter.close()

    lines = capsys.readouterr().err.splitlines()
    if mode == "json":
        events = [json.loads(line) for line in lines]
        source_done = next(
            event
            for event in events
            if event["phase_id"] == phase_id and event["event"] == "finished"
        )
        assert source_done["termination_reason"] == "limit_reached"
    else:
        assert any(
            f"phase={phase_id}" in line
            and "event=finished" in line
            and "reason=limit_reached" in line
            for line in lines
        )


def test_json_renderer_emits_versioned_ndjson(capsys) -> None:
    r = P.ProgressReporter(mode="json")
    phase_id = r.start_phase(
        "Read", total=1, unit="image", kind="read", phase_id="source.read.image"
    )
    r.advance(phase_id)
    r.close()
    payloads = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert payloads and all(payload["schema_version"] == 5 for payload in payloads)
    assert all(payload["scope"] == "consume" for payload in payloads)
    assert [payload["sequence"] for payload in payloads] == list(range(1, len(payloads) + 1))
    assert payloads[-1]["kind"] == "query" and payloads[-1]["event"] == "finished"
    assert payloads[-1]["termination_reason"] == "completed"


def test_renderer_delivery_is_ordered_and_deterministic() -> None:
    r, events = _recording_reporter()
    phase_id = r.start_phase("p", total=1, unit="row")
    r.advance(phase_id)
    r.close()
    assert [event.sequence for event in events] == list(range(1, len(events) + 1))
    assert events[-1].event == "finished" and events[-1].kind == "query"


def test_announce_load_reports_one_phase_and_its_outcome() -> None:
    r, events = _recording_reporter()
    with P.announce_load(r, "layout model", route="read_documents"):
        pass
    with pytest.raises(RuntimeError), P.announce_load(r, "bad model"):
        raise RuntimeError("no such file")

    loads = [e for e in events if e.kind == "model_load"]
    started = [e for e in loads if e.event == "started"]
    assert [e.label for e in started] == ["Load layout model", "Load bad model"]
    assert started[0].metrics["model_route"] == "read_documents"
    assert "model_route" not in started[1].metrics
    done = {e.label: e.metrics for e in loads if e.event == "updated"}
    assert done["Load layout model"]["models_loaded"] == 1
    assert done["Load bad model"]["model_load_failures"] == 1
    finished = {e.label: e for e in loads if e.event == "finished"}
    assert finished["Load layout model"].status == "success"
    assert finished["Load bad model"].status == "failed"
    assert finished["Load bad model"].completed == 0
    assert finished["Load bad model"].termination_reason == "error"
    assert finished["Load bad model"].metrics["error"] == "no such file"

    r.close()
    assert len([e for e in events if e.kind == "model_load" and e.event == "finished"]) == 2


def test_missing_sink_lifecycle_method_is_reported_without_failing_work(caplog) -> None:
    class IncompleteSink:
        run_id = "incomplete"

        def start(self) -> None:
            pass

        def start_phase(self, phase: str, **kwargs: object) -> str:
            del phase, kwargs
            return "load"

        def advance(self, phase_id: str, n: int = 1, **kwargs: object) -> None:
            del phase_id, n, kwargs

        def advance_output(self, n: int) -> None:
            del n

        def close(self, **kwargs: object) -> None:
            del kwargs

    with P.announce_load(IncompleteSink(), "layout model"):  # type: ignore[arg-type]
        pass
    assert "finish_phase" in caplog.text
    assert "ignoring observer failure" in caplog.text


def test_phase_termination_marker_contract_failures_are_observer_safe(caplog) -> None:
    class IncompleteSink:
        pass

    class BrokenMarker:
        def mark_phase_termination(self, _phase_id: str, _reason: str) -> None:
            raise RuntimeError("marker offline")

    P._mark_phase_termination(  # type: ignore[arg-type]
        IncompleteSink(), "source.read.video", "limit_reached"
    )
    assert "mark_phase_termination" in caplog.text
    assert "ignoring observer failure" in caplog.text
    P._mark_phase_termination(  # type: ignore[arg-type]
        BrokenMarker(), "source.read.video", "limit_reached"
    )
    assert "marker offline" in caplog.text


def test_announce_load_observer_failure_never_replaces_the_model_error() -> None:
    class InvalidFinishSignature:
        run_id = "custom"

        def start(self) -> None:
            pass

        def start_phase(self, phase: str, **kwargs: object) -> str:
            del phase, kwargs
            return "load"

        def advance(self, phase_id: str, n: int = 1, **kwargs: object) -> None:
            del phase_id, n, kwargs

        def advance_output(self, n: int) -> None:
            del n

        def finish_phase(self, phase_id: str) -> None:
            del phase_id

        def close(self, **kwargs: object) -> None:
            del kwargs

    with (
        pytest.raises(RuntimeError, match="actionable model failure"),
        P.announce_load(InvalidFinishSignature(), "layout model"),  # type: ignore[arg-type]
    ):
        raise RuntimeError("actionable model failure")


def test_announce_load_runs_when_the_observer_cannot_start() -> None:
    class BrokenStart:
        run_id = "custom"

        def start(self) -> None:
            pass

        def start_phase(self, phase: str, **kwargs: object) -> str:
            del phase, kwargs
            raise RuntimeError("observer offline")

        def advance(self, phase_id: str, n: int = 1, **kwargs: object) -> None:
            raise AssertionError("no phase was started")

        def advance_output(self, n: int) -> None:
            del n

        def close(self, **kwargs: object) -> None:
            del kwargs

    ran = False
    with P.announce_load(BrokenStart(), "layout model"):  # type: ignore[arg-type]
        ran = True
    assert ran


def test_announce_load_without_a_reporter_is_inert() -> None:
    # Between drains, and whenever progress is off, the holder carries no reporter. The bracket has
    # to stay a pass-through there — every loader wraps its real work in it.
    ran = False
    with P.announce_load(None, "some model"):
        ran = True
    assert ran


def test_preload_once_announces_a_concurrently_raced_load_exactly_once() -> None:
    """The media loops call this from concurrent source-window workers, and on
    a cold cache every one of them sees "not resident" — the native cache's in-flight placeholder is
    invisible to a ``peek``. Without single-flighting HERE that was N duplicate load phases."""
    import threading

    reporter, events = _recording_reporter()
    started = threading.Barrier(4)
    loads: list[int] = []
    resident = threading.Event()

    def load() -> None:
        loads.append(1)
        resident.set()

    def worker() -> None:
        started.wait(timeout=5)
        P.preload_once(
            reporter,
            label=f"whisper alias {threading.current_thread().name}",
            lock_key="whisper-plan",
            route="transcription",
            resident=resident.is_set,
            load=load,
        )

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    reporter.close()

    assert loads == [1], "the load itself must run once"
    announced = [e for e in events if e.kind == "model_load" and e.event == "started"]
    assert len(announced) == 1, f"one load, one phase — got {len(announced)}"
    assert "whisper-plan" not in _LOAD_LOCK_POOL.active


def test_acquire_once_returns_a_fresh_lease_without_reannouncing_a_warm_model() -> None:
    reporter, events = _recording_reporter()
    resident = False
    leases: list[object] = []

    def acquire() -> object:
        nonlocal resident
        resident = True
        lease = object()
        leases.append(lease)
        return lease

    first = P.acquire_once(
        reporter,
        label="whisper model repo/model",
        lock_key="whisper-plan",
        route="transcribe",
        resident=lambda: resident,
        acquire=acquire,
    )
    second = P.acquire_once(
        reporter,
        label="whisper model repo/model",
        lock_key="whisper-plan",
        route="transcribe",
        resident=lambda: resident,
        acquire=acquire,
    )

    assert (first, second) == tuple(leases) and first is not second
    assert len([e for e in events if e.kind == "model_load" and e.event == "started"]) == 1
    assert "whisper-plan" not in _LOAD_LOCK_POOL.active


def test_acquire_once_honors_a_falsy_explicit_lock_key() -> None:
    label = "model with a separate display label"

    def acquire() -> object:
        assert 0 in _LOAD_LOCK_POOL.active
        assert label not in _LOAD_LOCK_POOL.active
        return object()

    P.acquire_once(
        None,
        label=label,
        lock_key=0,
        resident=lambda: False,
        acquire=acquire,
    )
    assert 0 not in _LOAD_LOCK_POOL.active


@pytest.mark.parametrize("label", ["display name", lambda: "display name"])
def test_acquire_once_requires_resident_identity_not_display_label(label) -> None:
    with pytest.raises(TypeError, match="lock_key"):
        P.acquire_once(None, label=label, resident=lambda: False, acquire=object)


def test_a_failed_load_also_retires_its_single_flight_lock() -> None:
    label = "whisper model broken"

    def fail() -> None:
        assert "broken-plan" in _LOAD_LOCK_POOL.active
        raise RuntimeError("bad weights")

    with pytest.raises(RuntimeError, match="bad weights"):
        P.preload_once(None, label=label, lock_key="broken-plan", resident=lambda: False, load=fail)
    assert "broken-plan" not in _LOAD_LOCK_POOL.active


def test_a_route_never_reaches_the_terminal_unsanitized() -> None:
    """A route can carry a registered SQL alias, and the renderer writes it straight out.

    ``start_phase`` sanitizes ``label`` but never metrics.
    """
    reporter, events = _recording_reporter()
    with P.announce_load(reporter, "m", route="embed:evil\r\n\x1b[2Jrepo"):
        pass
    reporter.close()
    routes = [e.metrics["model_route"] for e in events if e.kind == "model_load"]
    assert routes and all(
        "\r" not in r and "\n" not in r and "\x1b" not in r  # type: ignore[operator]
        for r in routes
    )


@pytest.mark.parametrize(
    ("completed", "finish", "expect_drift"),
    [
        (10, {}, False),
        (4, {}, True),  # under-ran with a plain completion: the bar lied
        (13, {}, True),  # over-ran: the denominator missed an evaluation
        (4, {"termination_reason": "limit_reached"}, False),
        (4, {"status": "error", "error": "boom"}, False),
    ],
)
def test_denominator_drift_valve_logs_only_an_unexplained_mismatch(
    caplog, completed: int, finish: dict, expect_drift: bool
) -> None:
    """A finished bar must land on its declared total unless a termination reason explains why it
    stopped early. Drift is a progress-only defect, so it is a debug log — never user-facing."""
    reporter = P.ProgressReporter(mode="off")
    phase_id = reporter.start_phase(
        "tokens(x)", total=10, unit="row", kind="tokens", label="Tokens"
    )
    reporter.advance(phase_id, completed)
    with caplog.at_level("DEBUG", logger="chowder.progress"):
        reporter.finish_phase(phase_id, **finish)
        reporter.close()

    drift = [r for r in caplog.records if "declared total did not match" in r.message]
    assert bool(drift) is expect_drift, [r.message for r in caplog.records]
    if drift:
        assert drift[0].levelname == "DEBUG"
        assert f"{completed}/10 row" in drift[0].message
        assert f"phase_id={phase_id!r}" in drift[0].message
        assert "kind=tokens label='Tokens'" in drift[0].message


def test_denominator_drift_valve_covers_phases_left_open_at_query_close(caplog) -> None:
    reporter = P.ProgressReporter(mode="off")
    phase_id = reporter.start_phase(
        "tokens(x)", total=10, unit="row", kind="tokens", label="Tokens"
    )
    reporter.advance(phase_id, 3)
    with caplog.at_level("DEBUG", logger="chowder.progress"):
        reporter.close()  # phase never explicitly finished; close() finalizes it as completed
    assert any("3/10 row" in r.message for r in caplog.records), [r.message for r in caplog.records]


def test_coarse_repository_download_has_no_byte_count_rate_or_percentage(monkeypatch) -> None:
    for notebook in (False, True):
        renderer = _fake_tqdm_renderer(monkeypatch)
        monkeypatch.setattr(renderers, "_in_notebook", lambda notebook=notebook: notebook)
        renderer.emit(_event(kind="download", label="Download model", unit="artifact"))
        renderer.emit(
            _event(kind="download", unit="artifact", event="updated", completed=1, rate=1.0)
        )
        bar = _FakeTqdm.instances[0]
        assert bar.kwargs["bar_format"] == "{desc} [{elapsed}{postfix}]" + (
            "{bar}" if notebook else ""
        )
        assert bar.postfix == ""
        if notebook:
            assert bar.container.children[1].layout.display == "none"
        renderer.close()


def test_retained_progress_monitor_retires_before_python_finalization():
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent("""
        import atexit, threading
        retired = threading.Event()
        atexit.register(lambda: print("retired:", retired.is_set(), flush=True))
        from chowder._progress._native import RowMonitor
        entered, release = threading.Event(), threading.Event()
        def snapshot():
            entered.set()
            assert release.wait(10)
            retired.set()
            return {}
        monitor = RowMonitor(snapshot, None, interval=0.001)
        monitor.start()
        assert entered.wait(5)
        monitor.stop()
        assert not retired.is_set(), "query-side stop must remain bounded"
        atexit.register(release.set)
    """)
    completed = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "retired: True", completed.stderr
