"""The Python coordinator and native block join share one lifecycle and error contract."""

from __future__ import annotations

import asyncio
import io
import threading
from collections.abc import Callable, Iterator
from typing import Any

import pypdfium2 as pdfium
import pytest
from chowder._cancel import QueryCancelledError
from chowder._native import run_pipeline
from chowder.pdf._pdfium import pdfium_lock
from chowder.pdf.model_download import ModelArtifactError
from chowder.pdf.stages.assembly import AssemblyConfig, AssemblyStage
from chowder.pdf.text import PageTextCtx, open_page_text
from chowder.pdf.types import (
    BBoxPx,
    BitmapRects,
    ImagePayload,
    LayoutDetection,
    LayoutLabel,
    LayoutResult,
    OCRResult,
    OCRSpan,
    TableStructureResult,
    TextExtractResult,
)
from chowder.pipeline import ErrorEnvelope, Pipeline, WorkUnit
from PIL import Image


@pytest.fixture
def page_ctx() -> Iterator[PageTextCtx]:
    with pdfium_lock():
        pdf = pdfium.PdfDocument.new()
        page = pdf.new_page(100.0, 100.0)
        buf = io.BytesIO()
        pdf.save(buf)
        page.close()
        pdf.close()
    ctx = open_page_text(buf.getvalue(), 72.0)
    try:
        yield ctx
    finally:
        ctx.close()


def _unit(ctx: PageTextCtx, label: LayoutLabel = LayoutLabel.TEXT) -> WorkUnit[LayoutResult]:
    return WorkUnit(
        payload=LayoutResult(
            detections=(
                LayoutDetection(label=label, bbox=BBoxPx((0.0, 0.0, 100.0, 100.0)), confidence=0.9),
            ),
            image_width=100,
            image_height=100,
        ),
        parent_id="document",
        sequence=0,
        total_in_parent=1,
        metadata={
            "text_extract": TextExtractResult(
                chars=(), page_width_px=100, page_height_px=100, render_dpi=72.0
            ),
            "bitmap_rects": BitmapRects(
                rects=(), page_width_px=100, page_height_px=100, render_dpi=72.0
            ),
            "page_image": Image.new("RGB", (100, 100)),
            "page_pdf_bytes": ctx.pdf_bytes,
            "render_dpi": 72.0,
            "page_session": ctx.session,
        },
    )


def _stage(concurrency: int, action: Callable[[str], None]) -> AssemblyStage:
    class OCR:
        def _run_ocr(self, image: ImagePayload) -> OCRResult:
            action("ocr")
            return OCRResult(
                spans=(
                    OCRSpan(
                        text="recognized text",
                        bbox=BBoxPx((10.0, 10.0, 90.0, 30.0)),
                        confidence=0.9,
                    ),
                ),
                image_width=image.data.width,
                image_height=image.data.height,
            )

    class Table:
        def run(self, stream: Any) -> Any:
            action("table")
            [unit] = stream
            return [
                unit.replace(
                    payload=TableStructureResult(detections=(), image_width=100, image_height=100)
                )
            ]

    return AssemblyStage(
        AssemblyConfig(concurrency=concurrency, ocr_render_dpi=72.0),
        ocr_stage=OCR(),  # type: ignore[arg-type]
        table_stage=Table(),  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("high_dpi", [False, True])
@pytest.mark.parametrize("failure_at", [None, "ocr", "blocks"])
def test_owned_ocr_render_closes_without_closing_source(
    page_ctx: PageTextCtx,
    monkeypatch: pytest.MonkeyPatch,
    high_dpi: bool,
    failure_at: str | None,
) -> None:
    from dataclasses import replace

    import chowder.pdf.stages.assembly as module
    from chowder.pdf.types import OCRTarget

    def action(where: str) -> None:
        if where == failure_at:
            raise ValueError("render ownership sentinel")

    stage = _stage(1, action)
    stage._config = replace(stage._config, ocr_render_dpi=144.0 if high_dpi else 72.0)
    unit = _unit(page_ctx)
    renders = []

    def render(*_args: Any, **_kwargs: Any) -> Any:
        result = Image.new("RGB", (200, 200))
        renders.append(result)
        return result

    def blocks(**_kwargs: Any) -> Any:
        action("blocks")
        return [], 0, 0

    target = OCRTarget(bbox_px=BBoxPx((0.0, 0.0, 100.0, 100.0)), reason="full_page_scan")
    monkeypatch.setattr(module, "render_page_to_image", render)
    monkeypatch.setattr(module, "compute_ocr_targets", lambda **_: [target, target])
    monkeypatch.setattr(stage, "_build_blocks", blocks)
    try:
        result = stage._process_one(unit)
        assert isinstance(result, ErrorEnvelope) is (failure_at is not None)
        assert len(renders) == int(high_dpi)
        for image in renders:
            with pytest.raises(ValueError, match="closed image"):
                image.getpixel((0, 0))
        unit.metadata["page_image"].getpixel((0, 0))
    finally:
        unit.metadata["page_image"].close()
        for image in renders:
            image.close()


def _drain(stage: AssemblyStage, items: list[Any], driver: str) -> list[Any]:
    if driver == "pipeline":
        return list(run_pipeline(Pipeline.linear([stage]), iter(items)))
    return list(stage.run(items))


@pytest.mark.parametrize("concurrency", [1, 2])
@pytest.mark.parametrize("driver", ["pull", "pipeline"])
@pytest.mark.parametrize("failure_at", ["ocr", "table"])
@pytest.mark.parametrize(
    "error_type",
    [
        ValueError,
        ModelArtifactError,
        QueryCancelledError,
        asyncio.CancelledError,
        KeyboardInterrupt,
    ],
)
def test_model_failures_preserve_identity_and_close_session(
    page_ctx: PageTextCtx,
    concurrency: int,
    driver: str,
    failure_at: str,
    error_type: type[BaseException],
) -> None:
    error = error_type("assembly sentinel")

    def action(where: str) -> None:
        if where == failure_at:
            raise error

    stage = _stage(concurrency, action)
    unit = _unit(page_ctx, LayoutLabel.TABLE)
    if error_type is ValueError:
        [out] = _drain(stage, [unit], driver)
        assert isinstance(out, ErrorEnvelope)
        assert out.item is unit
        assert out.exception is error
    else:
        with pytest.raises(error_type, match="assembly sentinel") as caught:
            _drain(stage, [unit], driver)
        assert caught.value is error
    # The carrier is deliberately retained: GC must not be required to close the native page.
    with pytest.raises(RuntimeError, match="closed"):
        page_ctx.session.frame()


@pytest.mark.parametrize("driver", ["pull", "pipeline"])
def test_missing_metadata_closes_upstream_session(page_ctx: PageTextCtx, driver: str) -> None:
    stage = _stage(2, lambda _: None)
    unit = _unit(page_ctx)
    metadata = dict(unit.metadata)
    del metadata["bitmap_rects"]
    unit = unit.replace(metadata=metadata)
    [out] = _drain(stage, [unit], driver)
    assert isinstance(out, ErrorEnvelope)
    assert isinstance(out.exception, KeyError)
    with pytest.raises(RuntimeError, match="closed"):
        page_ctx.session.frame()


@pytest.mark.parametrize("driver", ["pull", "pipeline"])
def test_success_keeps_carrier_and_closes_session(page_ctx: PageTextCtx, driver: str) -> None:
    unit = _unit(page_ctx)
    [out] = _drain(_stage(2, lambda _: None), [unit], driver)
    assert not isinstance(out, ErrorEnvelope)
    assert out.unit_id == unit.unit_id
    assert (out.parent_id, out.sequence, out.total_in_parent) == ("document", 0, 1)
    assert out.metadata["page_result"] is out.payload
    assert [block.text for block in out.payload.content] == ["recognized text"]
    with pytest.raises(RuntimeError, match="closed"):
        page_ctx.session.frame()


@pytest.mark.parametrize("driver", ["pull", "pipeline"])
def test_incoming_error_passes_through(page_ctx: PageTextCtx, driver: str) -> None:
    def unexpected(_: str) -> None:
        pytest.fail("a model was invoked for an incoming error")

    env = ErrorEnvelope(item=_unit(page_ctx), exception=ValueError("upstream"), stage_name="layout")
    assert _drain(_stage(2, unexpected), [env], driver) == [env]


@pytest.mark.parametrize("driver", ["pull", "pipeline"])
def test_page_model_work_is_concurrent_and_bounded(page_ctx: PageTextCtx, driver: str) -> None:
    barrier = threading.Barrier(2, timeout=5)
    lock = threading.Lock()
    live = peak = 0

    def action(_: str) -> None:
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        barrier.wait()
        with lock:
            live -= 1

    contexts = [open_page_text(page_ctx.pdf_bytes, 72.0) for _ in range(6)]
    try:
        items = [
            _unit(ctx).replace(sequence=i, total_in_parent=6) for i, ctx in enumerate(contexts)
        ]
        out = _drain(_stage(2, action), items, driver)
        assert peak == 2
        assert sorted(unit.sequence for unit in out) == list(range(6))
        assert all(unit.payload.content[0].text == "recognized text" for unit in out)
        for ctx in contexts:
            with pytest.raises(RuntimeError, match="closed"):
                ctx.session.frame()
    finally:
        for ctx in contexts:
            ctx.close()


@pytest.mark.parametrize("concurrency", [1, 2])
def test_pipeline_close_cancels_model_work_and_releases_session(
    page_ctx: PageTextCtx, concurrency: int
) -> None:
    from chowder._cancel import is_cancelled

    started = threading.Event()
    finished = threading.Event()
    abort = threading.Event()

    def action(_: str) -> None:
        started.set()
        while not is_cancelled():
            if abort.wait(timeout=0.01):
                raise RuntimeError("test aborted before cancellation reached the model")
        raise asyncio.CancelledError("model observed pipeline cancellation")

    stage = _stage(concurrency, action)
    original = stage._process_one

    def processed(item: Any) -> Any:
        try:
            return original(item)
        finally:
            finished.set()

    stage._process_one = processed  # type: ignore[method-assign]
    run = iter(run_pipeline(Pipeline.linear([stage]), iter([_unit(page_ctx)])))
    try:
        assert started.wait(timeout=5), "the model did not start"
        run.close()
        assert finished.wait(timeout=5), "the model did not observe cancellation"
        with pytest.raises(RuntimeError, match="closed"):
            page_ctx.session.frame()
    finally:
        abort.set()
        run.close()
        finished.wait(timeout=5)
