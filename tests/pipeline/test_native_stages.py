"""Compare both drivers of native stages: flume DAG execution and Stage.run pulling.

Both use accept/poll/flush, but driver disagreement is a real integration failure.
Sabotaging the Python run method proves flume invokes the native implementation
independently. Generic stages live in pipeline_rt; PDF stages use its registered resolver.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from chowder._cancel import QueryCancelledError
from chowder._native import _test_flush_calls, run_native_stage, run_pipeline
from chowder.pdf.model_download import ModelArtifactError
from chowder.pdf.stages.empty_page import EmptyPageStage
from chowder.pdf.stages.page_router import (
    EMPTY_CHANNEL,
    ERROR_CHANNEL,
    FAST_CHANNEL,
    HYBRID_CHANNEL,
    PageRouterStage,
)
from chowder.pdf.types import Page, PageClass, PageResult, TriageDecision
from chowder.pipeline import ErrorEnvelope, Pipeline, Stage, WorkUnit


def _unit(seq: int = 0, **metadata: Any) -> WorkUnit[Page]:
    return WorkUnit(
        payload=Page(pdf_bytes=b"%PDF-1.4\n"),
        parent_id="doc",
        sequence=seq,
        total_in_parent=3,
        metadata=dict(metadata),
    )


def _drain(pipeline: Pipeline, units: list[Any]) -> list[Any]:
    return list(run_pipeline(pipeline, iter(units)))


def test_the_native_path_is_really_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sabotage the Python ``run()``: if the pipeline still produces output, Rust ran it.

    This is the test that would fail if `__native_stage__` were dropped, misspelled, or the
    runtime's lookup regressed — every other assertion here would keep passing on the Python path.
    """

    def _explode(self: Any, stream: Any) -> Any:
        raise AssertionError("the Python run() must not be called for a native stage")

    monkeypatch.setattr(EmptyPageStage, "run", _explode)

    out = _drain(Pipeline.linear([EmptyPageStage()]), [_unit()])

    assert len(out) == 1
    assert isinstance(out[0].payload, PageResult)


def test_empty_page_agrees_across_both_drivers() -> None:
    unit = _unit(seq=2)
    native = _drain(Pipeline.linear([EmptyPageStage()]), [unit])
    pulled = list(EmptyPageStage().run(iter([unit])))

    assert len(native) == len(pulled) == 1
    got, want = native[0], pulled[0]
    assert got.payload.content == want.payload.content == ()
    assert got.payload.worker_id == want.payload.worker_id
    assert got.payload.elapsed_s == want.payload.elapsed_s == 0.0
    assert (got.parent_id, got.sequence, got.total_in_parent, got.unit_id) == (
        unit.parent_id,
        unit.sequence,
        unit.total_in_parent,
        unit.unit_id,
    )


def test_empty_page_passes_error_envelopes_through() -> None:
    env: ErrorEnvelope[Any] = ErrorEnvelope(
        item=_unit(), exception=RuntimeError("upstream"), stage_name="x"
    )
    out = _drain(Pipeline.linear([EmptyPageStage()]), [env])
    assert len(out) == 1
    assert isinstance(out[0], ErrorEnvelope)
    assert out[0] is env or out[0].stage_name == "x"


class _FailingNativeOcrStage(Stage[Any, Any]):
    __native_stage__ = "ocr"

    def __init__(self, error: Exception) -> None:
        self.error = error

    def run(self, stream: Any) -> Any:  # pragma: no cover - native dispatch must win
        raise AssertionError("native OCR dispatch was not used")

    def _run_ocr(self, _payload: Any) -> Any:
        raise self.error


def test_native_ocr_keeps_row_local_inference_failure_isolated() -> None:
    [out] = _drain(Pipeline.linear([_FailingNativeOcrStage(RuntimeError("bad pixels"))]), [_unit()])

    assert isinstance(out, ErrorEnvelope)
    assert str(out.exception) == "bad pixels"


def test_native_ocr_surfaces_systemic_model_artifact_failure() -> None:
    with pytest.raises(ModelArtifactError, match="missing OCR graph"):
        _drain(
            Pipeline.linear([_FailingNativeOcrStage(ModelArtifactError("missing OCR graph"))]),
            [_unit()],
        )


@pytest.mark.parametrize("driver", ["pull", "pipeline"])
@pytest.mark.parametrize(
    "kind", ["ocr", "render", "probe", "text_extract", "bitmap_rects", "fast_parse", "triage"]
)
@pytest.mark.parametrize(
    "error_type", [QueryCancelledError, KeyboardInterrupt, SystemExit, asyncio.CancelledError]
)
def test_native_page_stages_do_not_envelope_cancellation(monkeypatch, driver, kind, error_type):
    error = error_type("stage cancellation sentinel")

    def fail(*args, **kwargs):
        raise error

    class FailingStage(Stage):
        __native_stage__ = kind
        _config = SimpleNamespace(dpi=144.0, batch_size=1, pdf_bytes_metadata_key="page_pdf_bytes")
        _run_ocr = staticmethod(fail)
        _infer_batch = staticmethod(fail)

        def _classify_or_render(self, *args):
            return object(), None

        def _preprocess(self, value):
            return value

        def run(self, stream):
            return run_native_stage(self, stream)

    seams = {
        "render": "chowder.pdf.stages.render.render_page_to_image",
        "probe": "chowder.pdf.stages.triage._pdfium_classify_or_render",
        "text_extract": "chowder.pdf.stages.text_extract._extract_text",
        "bitmap_rects": "chowder.pdf.stages.bitmap_rects._extract_bitmap_rects",
        "fast_parse": "chowder.pdf.stages.fast_parse._extract_content_blocks",
    }
    if kind in seams:
        monkeypatch.setattr(seams[kind], fail)
    if kind == "render":
        from chowder.pdf.stages.render import RenderConfig, RenderStage

        stage = RenderStage(RenderConfig(concurrency=1))
    elif kind == "probe":
        from chowder.pdf.stages.triage import ProbeStage

        stage = ProbeStage(concurrency=1)
    else:
        stage = FailingStage()
    unit = _unit(page_pdf_bytes=b"stub")
    with pytest.raises(error_type, match="stage cancellation sentinel"):
        if driver == "pull":
            list(stage.run([unit]))
        else:
            _drain(Pipeline.linear([stage]), [unit])


@pytest.mark.parametrize(
    ("label", "channel"),
    [
        (PageClass.FAST, FAST_CHANNEL),
        (PageClass.EMPTY, EMPTY_CHANNEL),
        (PageClass.HYBRID, HYBRID_CHANNEL),
        # SCAN routes to HYBRID deliberately — layout + targeted OCR is what a scan needs.
        (PageClass.SCAN, HYBRID_CHANNEL),
    ],
    ids=lambda v: getattr(v, "name", v),
)
def test_page_router_routes_by_triage_label(label: PageClass, channel: str) -> None:
    unit = _unit(triage=TriageDecision(label=label, source="cnn"))
    pipeline = Pipeline.linear([PageRouterStage()])
    out = _drain(pipeline, [unit])

    # A linear pipeline wires only "default", so a routed item lands nowhere unless the channel is
    # wired; read the ROUTING off the pull driver, which surfaces it as a `Tagged`.
    pulled = list(PageRouterStage().run(iter([unit])))
    assert len(pulled) == 1
    assert pulled[0].channel == channel
    assert out == [] or out[0] is unit


def test_page_router_sends_a_page_without_triage_to_the_error_channel() -> None:
    """Missing triage metadata is a programmer error (upstream must be TriageStage) — it must not
    be misrouted silently."""
    pulled = list(PageRouterStage().run(iter([_unit()])))
    assert len(pulled) == 1
    assert pulled[0].channel == ERROR_CHANNEL
    assert isinstance(pulled[0].value, ErrorEnvelope)
    assert "TriageDecision" in str(pulled[0].value.exception)


def _page_bytes() -> bytes:
    """A real single-page PDF — the sensor stages need one, not a stub."""
    import io
    from pathlib import Path as _Path

    import pypdfium2 as pdfium

    fixture = _Path("tests/data/synthetic-text-one-page.pdf")
    with pdfium.PdfDocument(fixture.read_bytes()) as doc:  # type: ignore[attr-defined]
        page_pdf = pdfium.PdfDocument.new()
        page_pdf.import_pages(doc, [0])
        buf = io.BytesIO()
        page_pdf.save(buf)
        return buf.getvalue()


def test_bitmap_rects_runs_natively_and_agrees_across_both_drivers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder.pdf.stages.bitmap_rects import BitmapRectsStage

    page_bytes = _page_bytes()
    unit: WorkUnit[Any] = WorkUnit(
        payload=Page(pdf_bytes=page_bytes),
        parent_id="doc",
        metadata={"page_pdf_bytes": page_bytes, "render_dpi": 144.0},
    )

    native = _drain(Pipeline.linear([BitmapRectsStage()]), [unit])
    pulled = list(BitmapRectsStage().run(iter([unit])))
    assert len(native) == len(pulled) == 1
    assert native[0].metadata["bitmap_rects"] == pulled[0].metadata["bitmap_rects"]

    monkeypatch.setattr(
        BitmapRectsStage,
        "run",
        lambda self, stream: (_ for _ in ()).throw(
            AssertionError("the Python run() must not be called for a native stage")
        ),
    )
    assert len(_drain(Pipeline.linear([BitmapRectsStage()]), [unit])) == 1


def test_sensor_stage_wiring_bug_propagates_but_a_bad_page_is_enveloped() -> None:
    """The two failure kinds have DIFFERENT fates, and inverting them is how one bad page takes
    down a run: a missing bytes key is a pipeline-wiring bug (propagates), a corrupt page is a
    per-item data failure (enveloped)."""
    from chowder.pdf.stages.text_extract import TextExtractStage

    missing_key: WorkUnit[Any] = WorkUnit(payload=Page(pdf_bytes=b"x"), parent_id="doc")
    with pytest.raises(RuntimeError, match="page_pdf_bytes"):
        _drain(Pipeline.linear([TextExtractStage()]), [missing_key])

    corrupt: WorkUnit[Any] = WorkUnit(
        payload=Page(pdf_bytes=b"not a pdf"),
        parent_id="doc",
        metadata={"page_pdf_bytes": b"not a pdf"},
    )
    out = _drain(Pipeline.linear([TextExtractStage()]), [corrupt])
    assert len(out) == 1
    assert isinstance(out[0], ErrorEnvelope)


def test_text_extract_runs_natively_and_agrees_across_both_drivers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder.pdf.stages.text_extract import TextExtractStage

    page_bytes = _page_bytes()

    unit: WorkUnit[Any] = WorkUnit(
        payload=Page(pdf_bytes=page_bytes),
        parent_id="doc",
        metadata={"page_pdf_bytes": page_bytes, "render_dpi": 144.0},
    )

    native = _drain(Pipeline.linear([TextExtractStage()]), [unit])
    pulled = list(TextExtractStage().run(iter([unit])))
    assert len(native) == len(pulled) == 1

    got, want = native[0].metadata["text_extract"], pulled[0].metadata["text_extract"]
    assert (got.page_width_px, got.page_height_px, got.render_dpi) == (
        want.page_width_px,
        want.page_height_px,
        want.render_dpi,
    )
    assert len(got.chars) == len(want.chars) > 0
    assert list(got.chars) == list(want.chars)

    monkeypatch.setattr(
        TextExtractStage,
        "run",
        lambda self, stream: (_ for _ in ()).throw(
            AssertionError("the Python run() must not be called for a native stage")
        ),
    )
    again = _drain(Pipeline.linear([TextExtractStage()]), [unit])
    assert len(again) == 1


def test_render_runs_natively_and_agrees_across_both_drivers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RenderStage REPLACES the payload (Page -> ImagePayload) rather than only annotating
    metadata, so this checks the payload upgrade and all three stamped keys, not just the pixels."""
    import numpy as np
    from chowder.pdf.stages.render import RenderStage
    from chowder.pdf.types import ImagePayload

    page_bytes = _page_bytes()
    unit: WorkUnit[Any] = WorkUnit(payload=Page(pdf_bytes=page_bytes), parent_id="doc")

    native = _drain(Pipeline.linear([RenderStage()]), [unit])
    pulled = list(RenderStage().run(iter([unit])))
    assert len(native) == len(pulled) == 1
    got, want = native[0], pulled[0]

    assert isinstance(got.payload, ImagePayload)
    assert np.array_equal(np.asarray(got.payload.data), np.asarray(want.payload.data))
    assert np.array_equal(np.asarray(got.metadata["page_image"]), np.asarray(want.payload.data))
    assert got.metadata["page_pdf_bytes"] == page_bytes
    assert got.metadata["render_dpi"] == want.metadata["render_dpi"] == 144.0
    # Same image object on the payload and the metadata — peers must not re-render.
    assert got.metadata["page_image"] is got.payload.data

    monkeypatch.setattr(
        RenderStage,
        "run",
        lambda self, stream: (_ for _ in ()).throw(
            AssertionError("the Python run() must not be called for a native stage")
        ),
    )
    assert len(_drain(Pipeline.linear([RenderStage()]), [unit])) == 1


def test_a_stateful_stage_flushes_at_stream_end() -> None:
    """The streaming half of the contract: a stage may buffer across items and emit from
    ``flush()`` when the input is exhausted. This is what a REDUCER needs and what a
    per-item-only contract could not express."""

    class _BufferAll(EmptyPageStage):
        __native_stage__ = "__buffer_all_test__"

    units = [_unit(seq=i) for i in range(3)]
    out = _drain(Pipeline.linear([_BufferAll()]), units)

    assert [u.sequence for u in out] == [0, 1, 2]


def test_the_flush_does_not_run_after_a_cancel() -> None:
    """A cancelled run must NOT flush: emitting half-assembled state as if it were complete is
    exactly the corruption the reducer's fence exists to prevent.

    Driven through the real cancel path: an observer parks after one item reaches the buffering
    stage, then closing the run must wake it through the shared cancel token without flushing.
    """
    import threading

    from chowder._cancel import is_cancelled

    seen: list[int] = []

    class _CountingSink(Stage):
        def run(self, stream):  # type: ignore[no-untyped-def]
            for item in stream:
                seen.append(1)
                yield item

    class _BufferAll(EmptyPageStage):
        __native_stage__ = "__buffer_all_test__"

    class _ObserveCancel(Stage):
        def run(self, stream):  # type: ignore[no-untyped-def]
            for i, item in enumerate(stream):
                if i > 0:
                    observer_parked.set()
                    while not is_cancelled():
                        if abort.wait(timeout=0.01):
                            return
                    observer_saw_cancel.set()
                    return
                yield item

    observer_parked = threading.Event()
    observer_saw_cancel = threading.Event()
    abort = threading.Event()

    _test_flush_calls(True)
    units = (_unit(seq=i) for i in range(200))
    stages = [_ObserveCancel(), _BufferAll(), _CountingSink()]
    run = iter(run_pipeline(Pipeline.linear(stages), units))
    assert observer_parked.wait(timeout=5), "source never fed in-flight work to the pipeline"
    assert seen == [], "sanity: a buffering stage emits nothing before the stream ends"

    closed = threading.Event()

    def close() -> None:
        run.close()
        closed.set()

    closer = threading.Thread(target=close, name="close-buffered-pipeline", daemon=True)
    closer.start()
    assert closed.wait(timeout=5), "cancelled buffered pipeline did not unwind"
    closer.join(timeout=5)
    assert not closer.is_alive()
    observed = observer_saw_cancel.wait(timeout=5)
    abort.set()  # unblock the observer on failure so its detached worker cannot leak
    assert observed, "the in-flight stage never observed cancellation"

    # Observe whether finish ran, not whether its items reached the sink: cancellation
    # already blocks sends, which could hide an incorrect flush and its side effects.
    assert _test_flush_calls(False) == 0, "a cancelled run must not run the stream-end flush"


def test_a_clean_end_does_flush() -> None:
    """The other side of the same contract, so the test above can't pass by the flush never
    running at all."""

    seen: list[int] = []

    class _CountingSink(Stage):
        def run(self, stream):  # type: ignore[no-untyped-def]
            for item in stream:
                seen.append(1)
                yield item

    class _BufferAll(EmptyPageStage):
        __native_stage__ = "__buffer_all_test__"

    _test_flush_calls(True)
    units = [_unit(seq=i) for i in range(5)]
    assert len(_drain(Pipeline.linear([_BufferAll(), _CountingSink()]), units)) == 5
    assert seen == [1] * 5
    assert _test_flush_calls(False) == 1, "a clean end must run the flush exactly once"


def test_fast_parse_runs_natively_and_agrees_across_both_drivers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The FAST route's whole parse. Unlike the sensors this catches BROADLY — the extraction is a
    chowder-owned subsystem, so one pathological page is isolated rather than killing a 200-page
    parse — and it swaps the payload for a PageResult while preserving carrier identity."""
    from chowder.pdf.stages.fast_parse import FastParseStage
    from chowder.pdf.types import PageResult

    unit: WorkUnit[Any] = WorkUnit(
        payload=Page(pdf_bytes=_page_bytes()), parent_id="d", sequence=3, total_in_parent=7
    )
    native = _drain(Pipeline.linear([FastParseStage()]), [unit])
    pulled = list(FastParseStage().run(iter([unit])))
    assert len(native) == len(pulled) == 1

    got, want = native[0].payload, pulled[0].payload
    assert isinstance(got, PageResult)
    assert len(got.content) == len(want.content) > 0
    assert [(b.kind, b.text, b.bbox, b.bbox_px) for b in got.content] == [
        (b.kind, b.text, b.bbox, b.bbox_px) for b in want.content
    ]
    assert (got.worker_id, got.page_width_px, got.page_height_px, got.render_dpi) == (
        want.worker_id,
        want.page_width_px,
        want.page_height_px,
        want.render_dpi,
    )
    assert (native[0].parent_id, native[0].sequence, native[0].total_in_parent) == ("d", 3, 7)

    monkeypatch.setattr(
        FastParseStage,
        "run",
        lambda self, stream: (_ for _ in ()).throw(
            AssertionError("the Python run() must not be called for a native stage")
        ),
    )
    assert len(_drain(Pipeline.linear([FastParseStage()]), [unit])) == 1


def test_fast_parse_isolates_a_pathological_page() -> None:
    """The broad catch: bad bytes become an ErrorEnvelope carrying the exception, not a crash and
    not a silently empty page."""
    from chowder.pdf.stages.fast_parse import FastParseStage

    bad: WorkUnit[Any] = WorkUnit(payload=Page(pdf_bytes=b"not a pdf"), parent_id="d")
    out = _drain(Pipeline.linear([FastParseStage()]), [bad])
    assert len(out) == 1
    assert isinstance(out[0], ErrorEnvelope)
    assert out[0].exception is not None


# The DAG that reproduces the deadlock, run in a CHILD process (see the test below for why).
_GIL_DEADLOCK_PROBE = """
import time
from chowder._native import run_pipeline
from chowder.pdf.stages.empty_page import EmptyPageStage
from chowder.pdf.types import Page
from chowder.pipeline import Pipeline, Stage, WorkUnit

class _BufferAll(EmptyPageStage):
    __native_stage__ = "__buffer_all_test__"

class _SlowPythonSink(Stage):  # a Python generator: it provably cannot run without the GIL
    def run(self, stream):
        for item in stream:
            time.sleep(0.0005)
            yield item

N = 300  # > the 100-deep channel, so the flush's sends must block partway
units = [
    WorkUnit(payload=Page(pdf_bytes=b"%PDF-1.4\\n"), parent_id="doc", sequence=i, total_in_parent=N)
    for i in range(N)
]
out = list(run_pipeline(Pipeline.linear([_BufferAll(), _SlowPythonSink()]), iter(units)))
print("DRAINED", len(out))
"""


def test_a_native_stages_blocked_send_releases_the_gil() -> None:
    """A native stage parked on a FULL downstream channel must not be holding the GIL.

    This is a deadlock test, not a performance one. The consumer of that channel is another stage
    worker, which may need the GIL to make progress — so a producer that parks while holding it
    stops the whole interpreter. Slow progress is not the failure mode; total wedge is.

    It cost a hung 200-PDF bench to find: `decompose` parked in `send_cancelable` holding the GIL
    while `triage` sat in `take_gil` after its ONNX call. The Python-generator worker and the feeder
    had always detached around their sends; the native-stage path did not, Native stages now carry
    the production parse path, while the runtime
    still supports Python-generator stages and assembly uses Python orchestration.

    **Why a subprocess.** When this regresses, the wedge takes the GIL with it — the test's own
    assert, a `join(timeout=…)`, and even a signal-based pytest timeout are all Python code that
    can never be scheduled again. Run in-process, a regression HANGS the suite instead of failing
    it. The child gets a hard wall-clock kill from the parent, which stays healthy enough to report.
    """
    import subprocess
    import sys

    try:
        done = subprocess.run(
            [sys.executable, "-c", _GIL_DEADLOCK_PROBE],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            "the run WEDGED: a native stage's blocked send is holding the GIL, so the downstream "
            "Python stage can never drain the channel the send is blocked on"
        )
    assert done.returncode == 0, f"the probe failed:\n{done.stderr[-2000:]}"
    assert "DRAINED 300" in done.stdout, done.stdout
