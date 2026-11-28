"""Human and machine renderers for progress events."""

from __future__ import annotations

import functools
import importlib.util
import json
import logging
import sys
import threading
import time
from dataclasses import fields as dataclass_fields
from dataclasses import replace
from typing import Any, ClassVar, Protocol

from chowder._progress._types import ProgressEvent, ProgressMode

_log = logging.getLogger(__name__)
_MIN_INTERVAL_S = 0.1
_LOG_INTERVAL_S = 1.0


@functools.lru_cache(maxsize=2)
def effective_progress_mode(mode: ProgressMode) -> ProgressMode:
    """Resolve the documented missing-tqdm fallback before event policy is selected."""
    if mode not in {"auto", "tty"}:
        return mode
    try:
        return mode if importlib.util.find_spec("tqdm") is not None else "plain"
    except (ImportError, ValueError):
        return "plain"


class Renderer(Protocol):
    def emit(self, event: ProgressEvent) -> None: ...

    def close(self) -> None: ...


class NullRenderer:
    def emit(self, event: ProgressEvent) -> None:
        return

    def close(self) -> None:
        return


@functools.lru_cache(maxsize=1)
def _get_tqdm_cls() -> Any:
    try:
        from tqdm.auto import tqdm as _base  # type: ignore[import-untyped]
    except ImportError:
        _log.warning("tqdm not installed; falling back to plain progress")
        return None

    class _Tqdm(_base):  # type: ignore[misc]
        def __delattr__(self, attr: str) -> None:
            try:
                super().__delattr__(attr)
            except AttributeError:
                if attr != "_lock":
                    raise

    return _Tqdm


def _in_notebook() -> bool:
    ipython = sys.modules.get("IPython")
    get_ipython = getattr(ipython, "get_ipython", None)
    shell = get_ipython() if callable(get_ipython) else None
    return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"


@functools.lru_cache(maxsize=1)
def _warn_notebook_widget_shape() -> None:
    _log.warning(
        "tqdm notebook widget layout changed; "
        "unknown-total progress may retain its small informational indicator"
    )


class TqdmRenderer:
    """Interactive renderer: immediate displays for real, observable work.

    Known-total phases use graphical bars. Unknown-total phases use count-up lines: without a
    denominator, a filled bar, percentage, and ETA would communicate progress that Chowder does not
    know. Source scans, per-call-site AI work, and model loads have individual displays. Loads
    count one model; verification shares a cumulative row counting bytes actually read.
    Rendering starts with the phase itself — there is no timer that delays a ready result merely to
    decide whether progress was worth showing.

    There is deliberately **no query-level bar**. It could never do more than animate (a lazy
    stream has no total — counting one would mean pre-walking the input, which the whole design
    forbids), and everything it showed is already on the phase bars underneath it: the AI bar's own
    elapsed/rate IS the query's progress on an AI query. The query LIFECYCLE is unaffected — it
    stays in the event stream, where ``plain``/``json`` carry started/finished, ``rows_out``, and
    the termination reason for machine consumers."""

    #: Metric → (singular, plural) postfix nouns.
    _METRIC_NOUNS: ClassVar[dict[str, tuple[str, str]]] = {
        "pages": ("page", "pages"),
        "frames": ("frame", "frames"),
        "windows": ("window", "windows"),
        "lines": ("line", "lines"),
        "messages": ("message", "messages"),
        "cached_documents": ("cached", "cached"),
        "cache_hits": ("cache hit", "cache hits"),
        "error_rows": ("error", "errors"),
        "filtered_sources": ("filtered", "filtered"),
        "skipped_sources": ("skipped", "skipped"),
    }
    _DETAIL_ORDER: ClassVar[tuple[str, ...]] = (
        "media_seconds",
        "pages",
        "frames",
        "windows",
        "lines",
        "messages",
        "cache_hits",
        "error_rows",
        "filtered_sources",
        "skipped_sources",
    )
    _TOKEN_DETAILS: ClassVar[dict[str, tuple[tuple[str, str, tuple[str, str]], ...]]] = {
        "infer": (
            ("input_tokens", "input_token_observations", ("input token", "input tokens")),
            ("output_tokens", "output_token_observations", ("output token", "output tokens")),
        ),
        "embed": (("input_tokens", "input_token_observations", ("input token", "input tokens")),),
        "tokenize": (("tokens", "token_observations", ("token", "tokens")),),
        "tokens": (("tokens", "token_observations", ("token", "tokens")),),
    }

    def __init__(self) -> None:
        cls = _get_tqdm_cls()
        if cls is None:
            raise RuntimeError("tqdm unavailable")
        self._cls = cls
        self._bars: dict[str, Any] = {}
        self._verification_active: dict[str, ProgressEvent] = {}
        self._verified_files = 0
        self._verification_failures = 0
        self._verification_cancelled = 0
        self._source_summaries: list[str] = []

    _VERIFICATION_BAR = "\0verification"

    def _emit_verification(self, event: ProgressEvent) -> None:
        """Reuse one count-up row for lazily discovered verification work in this run.

        The eventual file/byte total is unknown: conditional models can be resolved later in
        parsing. Keep per-file denominators and outcomes in the original events, and aggregate
        only the interactive presentation without prefetching artifacts to invent a percentage.
        """
        bar = self._bars.get(self._VERIFICATION_BAR)
        if event.event == "started":
            self._verification_active[event.phase_id] = event
            if bar is None:
                bar = self._phase_bar(replace(event, label="Verify model artifacts", total=None))
                self._bars[self._VERIFICATION_BAR] = bar
        if bar is None or event.phase_id not in self._verification_active:
            return
        previous = self._verification_active[event.phase_id].completed
        self._verification_active[event.phase_id] = event
        if event.event == "finished":
            self._verification_active.pop(event.phase_id)
            if event.status == "success":
                self._verified_files += 1
            elif event.status == "cancelled":
                self._verification_cancelled += 1
            else:
                self._verification_failures += 1
        details = [f"{self._verified_files} verified"]
        if self._verification_failures:
            details.append(f"{self._verification_failures} failed")
        if self._verification_cancelled:
            details.append(f"{self._verification_cancelled} cancelled")
        if self._verification_active:
            details.append(f"{len(self._verification_active)} active")
            active = (
                next(reversed(self._verification_active.values()))
                if event.event == "finished"
                else event
            )
            name = active.metrics.get("artifact_name")
            if name:
                details.append(str(name))
        bar.set_postfix_str(", ".join(details), refresh=False)
        bar.update(max(0, event.completed - previous))
        if event.event == "finished":
            bar.refresh()

    @staticmethod
    def _is_byte_progress(event: ProgressEvent) -> bool:
        return event.unit == "byte"

    def _phase_bar(self, event: ProgressEvent) -> Any:
        # Let tqdm recycle positions; explicit monotonic positions leave growing terminal gaps.
        byte_progress = self._is_byte_progress(event)
        notebook_count_up = event.total is None and _in_notebook()
        if event.kind == "download" and event.unit == "artifact":
            bar_format = "{desc} [{elapsed}{postfix}]"
        elif event.kind == "verify":
            # This cumulative row stays open across unrelated parsing work. Its wall clock is
            # not verification time; per-file events retain the meaningful elapsed/rate values.
            bar_format = "{desc}: {n_fmt}{unit}{postfix}"
        elif byte_progress and event.total is not None:
            bar_format = (
                "{desc}: {percentage:3.0f}%|{bar}| "
                "{n_fmt}{unit}/{total_fmt}{unit} "
                "[{elapsed}<{remaining}, {rate_fmt}{postfix}]"
            )
        elif byte_progress:
            bar_format = "{desc}: {n_fmt}{unit} [{elapsed}, {rate_fmt}{postfix}]"
        else:
            bar_format = (
                "{desc}: {percentage:3.0f}%|{bar}| "
                "{n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]"
                if event.total is not None
                else "{desc}: {n_fmt} [{elapsed}{postfix}]"
            )
        # The notebook renderer needs `{bar}` as its left/right label split point.
        if notebook_count_up:
            bar_format += "{bar}"
        bar = self._cls(
            total=event.total,
            desc=event.label,
            unit="B" if byte_progress else event.unit,
            unit_scale=byte_progress,
            unit_divisor=1000,
            leave=True,
            file=sys.stderr,
            disable=False,
            mininterval=_MIN_INTERVAL_S,
            # Adaptive miniters can let a cache-hit burst suppress later inference updates.
            # Exactly zero also lets metric-only update(0) reach tqdm's time-based
            # refresh check; any positive row threshold blocks that check at delta=0.
            miniters=0,
            # Avoid a full-width notebook widget for unknown totals before hiding it below.
            dynamic_ncols=not notebook_count_up,
            bar_format=bar_format,
        )
        if notebook_count_up:
            self._hide_notebook_progress_widget(bar)
        return bar

    @staticmethod
    def _hide_notebook_progress_widget(bar: Any) -> None:
        """Hide tqdm.notebook's IProgress child while retaining its themed label container."""
        container = getattr(bar, "container", None)
        children: Any = getattr(container, "children", ()) or ()
        progress = children[1] if len(children) == 3 else None
        layout = getattr(progress, "layout", None)
        if layout is None:
            _warn_notebook_widget_shape()
            return
        layout.display = "none"

    def emit(self, event: ProgressEvent) -> None:
        if event.event == "notice":
            self._cls.write(event.label, file=sys.stderr)
            return
        if event.kind == "query":
            return  # the query has no bar — see the class docstring; the lifecycle is event-only
        if event.kind == "model_prepare":
            # Model preparation is telemetry; model loading owns the user-visible phase.
            return
        if event.kind == "verify":
            self._emit_verification(event)
            return
        bar = self._bars.get(event.phase_id)
        if event.event == "started":
            if bar is None:
                self._bars[event.phase_id] = self._phase_bar(event)
            else:
                bar.total = event.total
                bar.set_description_str(event.label, refresh=False)
                bar.refresh()
            return
        if bar is None:
            return
        if event.event == "updated":
            bar.total = event.total
            bar.set_description_str(event.label, refresh=False)
            details = (
                []
                if event.kind == "download" or self._is_byte_progress(event)
                else self._details(event)
            )
            if details:
                bar.set_postfix_str(", ".join(details), refresh=False)
            bar.update(max(0, event.completed - int(bar.n)))
        elif event.event == "finished":
            bar.total = event.total
            bar.set_description_str(event.label, refresh=False)
            bar.update(max(0, event.completed - int(bar.n)))
            details = (
                []
                if event.kind == "download" or self._is_byte_progress(event)
                else self._details(event)
            )
            if event.termination_reason == "limit_reached":
                details.append("limit")
            if event.status != "success":
                details.append(event.status)
            bar.set_postfix_str(", ".join(details), refresh=False)
            self._bars.pop(event.phase_id, None)
            if (
                event.kind in {"read", "parse", "source"}
                and self._VERIFICATION_BAR in self._bars
                and not _in_notebook()
            ):
                # The cumulative verification row can still change after this source finishes.
                # Capture the source's final timing now, then print it below that row at close.
                self._source_summaries.append(str(bar))
                bar.leave = False
                bar.close()
            elif self._bars and not _in_notebook():
                # Move completed nested phases to scrollback before redrawing live source bars.
                final = str(bar)
                bar.leave = False
                bar.close()
                self._cls.write(final, file=sys.stderr)
            else:
                bar.close()

    @classmethod
    def _details(cls, event: ProgressEvent) -> list[str]:
        """Stable item latency plus semantic work.

        Document progress also derives page latency from the same elapsed clock and duration
        formatter, e.g. ``1.2s/document, 120ms/page, 42 pages``.

        A zero is dropped rather than shown. These counters are emitted unconditionally by the
        source loop, so a corpus with no cache hits reported ``0 cached`` on every bar for the
        whole query — a column of zeros that says exactly what its absence would."""
        details = []
        latency = cls._latency(event)
        if latency is not None:
            details.append(latency)
            pages = event.metrics.get("pages")
            if (
                event.unit == "document"
                and isinstance(pages, (int, float))
                and not isinstance(pages, bool)
            ):
                page_latency = cls._duration_per_item(event.elapsed_s, pages, "page")
                if page_latency is not None:
                    details.append(page_latency)
        if event.kind in cls._TOKEN_DETAILS and event.unit == "row":
            if event.completed > 0 and event.elapsed_s > 0:
                details.append(cls._per_second(event.rate, "rows"))
            details.extend(cls._token_details(event))
        order = {name: index for index, name in enumerate(cls._DETAIL_ORDER)}
        for name in sorted(event.metrics, key=lambda item: (order.get(item, len(order)), item)):
            value = event.metrics[name]
            if (
                name == "media_seconds"
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                if value > 0:
                    details.append(cls._media_duration(float(value)))
                continue
            nouns = cls._METRIC_NOUNS.get(name)
            if nouns is None or isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            count = int(value)
            if count == 0:
                continue
            details.append(f"{count:,} {nouns[0] if count == 1 else nouns[1]}")
        return details

    @classmethod
    def _token_details(cls, event: ProgressEvent) -> list[str]:
        """Render only authoritative cumulative token counts for this UDF's semantic contract."""
        details = []
        for token_name, observation_name, nouns in cls._TOKEN_DETAILS.get(event.kind, ()):
            observations = event.metrics.get(observation_name)
            tokens = event.metrics.get(token_name)
            if (
                isinstance(observations, (int, float))
                and not isinstance(observations, bool)
                and observations > 0
                and isinstance(tokens, (int, float))
                and not isinstance(tokens, bool)
                and tokens >= 0
            ):
                count = int(tokens)
                details.append(f"{count:,} {nouns[0] if count == 1 else nouns[1]}")
        return details

    @classmethod
    def _latency(cls, event: ProgressEvent) -> str | None:
        """Average wall time per primary item with a stable orientation and readable scale."""
        return cls._duration_per_item(event.elapsed_s, event.completed, event.unit)

    @staticmethod
    def _duration_per_item(elapsed_s: float, completed: int | float, unit: str) -> str | None:
        """Average wall time at one semantic grain, using the renderer's shared human scale."""
        if completed <= 0 or elapsed_s <= 0:
            return None
        seconds = elapsed_s / completed
        if seconds < 0.001:
            amount, suffix = seconds * 1_000_000, "µs"
            value = f"{amount:.0f}"
        elif seconds < 1:
            amount, suffix = seconds * 1_000, "ms"
            value = f"{amount:.0f}"
        elif seconds < 60:
            value, suffix = f"{seconds:.1f}", "s"
        elif seconds < 3600:
            value, suffix = f"{seconds / 60:.1f}", "min"
        else:
            value, suffix = f"{seconds / 3600:.1f}", "h"
        return f"{value}{suffix}/{unit}"

    @staticmethod
    def _media_duration(seconds: float) -> str:
        """Canonical media seconds rendered compactly without changing the event protocol."""
        if seconds < 60:
            return f"{seconds:.0f}s media"
        if seconds < 3600:
            return f"{seconds / 60:.1f}m media"
        return f"{seconds / 3600:.1f}h media"

    @staticmethod
    def _per_second(rate: float, unit: str) -> str:
        """Render direct throughput without tqdm's reciprocal-unit switching."""
        if rate < 0.01:
            value = f"{rate:.3f}"
        elif rate < 1:
            value = f"{rate:.2f}"
        elif rate < 100:
            value = f"{rate:.1f}"
        else:
            value = f"{rate:,.0f}"
        return f"{value} {unit}/s"

    def close(self) -> None:
        # Clear every live terminal position before writing the final lines. Closing a
        # leave=True bar at position > 0 otherwise leaves a stale duplicate below the cursor.
        verification = self._bars.pop(self._VERIFICATION_BAR, None)
        bars = ([verification] if verification is not None else []) + list(self._bars.values())
        finals = []
        for bar in bars:
            if not _in_notebook():
                finals.append(str(bar))
                bar.leave = False
            bar.close()
        if finals:
            # tqdm's clear at a nonzero position can leave the column after its blank fill.
            sys.stderr.write("\r")
        for final in finals + self._source_summaries:
            self._cls.write(final, file=sys.stderr)
        self._bars.clear()
        self._source_summaries.clear()
        self._verification_active.clear()
        self._verified_files = 0
        self._verification_failures = 0
        self._verification_cancelled = 0


class LineRenderer:
    """Sparse ANSI-free renderer for logs and agents."""

    def __init__(self, *, as_json: bool) -> None:
        self._as_json = as_json
        self._last: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def emit(self, event: ProgressEvent) -> None:
        with self._lock:
            now = time.monotonic()
            if event.event == "updated":
                key = (event.run_id, event.phase_id)
                last = self._last.get(key, 0.0)
                if now - last < _LOG_INTERVAL_S:
                    return
                self._last[key] = now
            self._write(event)

    def _write(self, event: ProgressEvent) -> None:
        line = self._json(event) if self._as_json else self._plain(event)
        print(line, file=sys.stderr, flush=True)

    @staticmethod
    def _json(event: ProgressEvent) -> str:
        payload = {item.name: getattr(event, item.name) for item in dataclass_fields(event)}
        payload["metrics"] = dict(event.metrics)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _plain(event: ProgressEvent) -> str:
        parts = [
            "chowder.progress",
            f"run={event.run_id}",
            f"seq={event.sequence}",
            f"event={event.event}",
            f"phase={event.phase_id}",
            f"kind={event.kind}",
            f"scope={event.scope}",
            f"label={json.dumps(event.label, ensure_ascii=False)}",
            f"status={event.status}",
            f"completed={event.completed}",
        ]
        if event.total is not None:
            parts.append(f"total={event.total}")
        parts.extend(
            (
                f"unit={event.unit}",
                f"elapsed_s={event.elapsed_s:.3f}",
                f"rate={event.rate:.3f}",
            )
        )
        if event.termination_reason is not None:
            parts.append(f"reason={event.termination_reason}")
        parts.extend(
            f"metric.{name}={json.dumps(value, ensure_ascii=False)}"
            for name, value in sorted(event.metrics.items())
        )
        return " ".join(parts)

    def close(self) -> None:
        return


def make_renderer(mode: ProgressMode) -> Renderer:
    if mode == "off":
        return NullRenderer()
    if mode == "plain":
        return LineRenderer(as_json=False)
    if mode == "json":
        return LineRenderer(as_json=True)
    try:
        return TqdmRenderer()
    except RuntimeError:
        return LineRenderer(as_json=False)
