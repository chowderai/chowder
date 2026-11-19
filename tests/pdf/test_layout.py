"""Real-model LayoutStage integration over the PDF corpus.

Require nonempty detections, valid labels, bounded boxes and thresholded scores.
Inspect the returned detections for exact counts, boxes and model quality.
"""

from __future__ import annotations

import io
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from chowder.pdf.rendering import render_page_to_image
from chowder.pdf.stages.layout import LayoutStage, _load_id_to_label
from chowder.pdf.types import ImagePayload, LayoutLabel, LayoutResult
from chowder.pipeline import ErrorEnvelope, WorkUnit

from tests._pdf_corpus import requires_pdf_models

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_PDFS = sorted(p for p in _DATA_DIR.iterdir() if p.suffix.lower() == ".pdf")


@pytest.fixture(scope="module")
def layout_stage() -> LayoutStage:
    """Reuse one lazy LayoutStage fixture per test module; native pools manage model sessions."""
    return LayoutStage()


def _extract_page_bytes(pdf_path: Path, page_no_0idx: int) -> bytes:
    src = pdfium.PdfDocument(str(pdf_path))
    try:
        dst = pdfium.PdfDocument.new()
        dst.import_pages(src, [page_no_0idx])
        buf = io.BytesIO()
        dst.save(buf)
        return buf.getvalue()
    finally:
        src.close()


def _image_work_unit(pdf_path: Path, page_no_0idx: int) -> WorkUnit[ImagePayload]:
    page_bytes = _extract_page_bytes(pdf_path, page_no_0idx)
    pil = render_page_to_image(page_bytes, dpi=144.0)
    return WorkUnit(
        payload=ImagePayload(data=pil),
        parent_id=f"{pdf_path.stem}",
        sequence=page_no_0idx,
        total_in_parent=1,
    )


@requires_pdf_models
@pytest.mark.parametrize("pdf_path", _PDFS, ids=lambda p: p.stem)
def test_layout_stage_runs_on_first_page(pdf_path: Path, layout_stage: LayoutStage) -> None:
    unit = _image_work_unit(pdf_path, page_no_0idx=0)
    [result] = list(layout_stage.run(iter([unit])))
    assert isinstance(result, WorkUnit), (
        f"Expected a WorkUnit[LayoutResult], got {type(result).__name__}"
    )
    assert isinstance(result.payload, LayoutResult)
    lr = result.payload
    assert lr.image_width == unit.payload.data.width
    assert lr.image_height == unit.payload.data.height
    assert len(lr.detections) > 0, (
        f"no detections on {pdf_path.name} page 1 — likely a model-load or preprocessing regression"
    )


@requires_pdf_models
@pytest.mark.parametrize("pdf_path", _PDFS, ids=lambda p: p.stem)
def test_layout_detections_have_valid_bboxes_and_labels(
    pdf_path: Path, layout_stage: LayoutStage
) -> None:
    """Every detection should be inside the image's bounds, have a
    valid ``LayoutLabel``, and meet the score threshold."""
    unit = _image_work_unit(pdf_path, page_no_0idx=0)
    image_w = unit.payload.data.width
    image_h = unit.payload.data.height

    [result] = list(layout_stage.run(iter([unit])))
    assert isinstance(result, WorkUnit)
    lr = result.payload
    assert isinstance(lr, LayoutResult)
    assert lr.detections, f"{pdf_path.name}: zero detections — the per-det loop below is vacuous"

    for i, det in enumerate(lr.detections):
        assert isinstance(det.label, LayoutLabel), (
            f"{pdf_path.name} det[{i}] has non-enum label: {det.label!r}"
        )
        l, t, r, b = det.bbox
        assert 0.0 <= l < r <= image_w + 1e-3, (
            f"{pdf_path.name} det[{i}] bbox l/r out of bounds: bbox={det.bbox} image_w={image_w}"
        )
        assert 0.0 <= t < b <= image_h + 1e-3, (
            f"{pdf_path.name} det[{i}] bbox t/b out of bounds: bbox={det.bbox} image_h={image_h}"
        )
        assert det.confidence >= 0.30, (
            f"{pdf_path.name} det[{i}] confidence {det.confidence} "
            f"below default score_threshold 0.30"
        )


def test_layout_stage_forwards_error_envelopes(layout_stage: LayoutStage) -> None:
    """``ErrorEnvelope`` inputs pass through unmodified — standard
    stage contract."""
    from PIL import Image as _PIL

    env: ErrorEnvelope = ErrorEnvelope(
        item=WorkUnit(
            payload=ImagePayload(data=_PIL.new("RGB", (100, 100))),
            parent_id="x",
        ),
        exception=RuntimeError("upstream failure"),
        stage_name="upstream",
    )
    [out] = list(layout_stage.run(iter([env])))
    assert out is env


@pytest.mark.parametrize("body", [None, "{}", '{"id2label":{}}'])
def test_layout_requires_its_model_label_contract(tmp_path: Path, body: str | None) -> None:
    config = tmp_path / "config.json"
    if body is not None:
        config.write_text(body)
    with pytest.raises((FileNotFoundError, ValueError)):
        _load_id_to_label(config)


def test_unknown_layout_labels_warn_before_they_are_dropped(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    config.write_text('{"id2label":{"0":"text","1":"future_label"}}')

    with pytest.warns(RuntimeWarning, match="future_label.*will be dropped"):
        labels = _load_id_to_label(config)

    assert labels == {0: LayoutLabel.TEXT}


@requires_pdf_models
def test_layout_reports_effective_acceleration(layout_stage: LayoutStage) -> None:
    """A provider being installed is not proof that Heron actually uses it.

    Exercise one real inference, then pin the public diagnostic contract. On CoreML, also require
    the dynamic/all-units configuration and reject the partial-offload regression when ORT exposes
    graph coverage.
    """
    from chowder.pdf.acceleration import acceleration_status

    unit = _image_work_unit(_DATA_DIR / "synthetic-cropbox-7-pages.pdf", page_no_0idx=0)
    [result] = list(layout_stage.run(iter([unit])))
    assert isinstance(result, WorkUnit)

    status = acceleration_status()["heron"]
    assert status["requested"] == layout_stage._accel
    assert status["effective"] in {"cpu", "cuda", "coreml"}
    if status["effective"] == "coreml":
        assert status["compute_units"] == "all"
        assert status["shape_mode"] == "dynamic"
        coverage = status["coverage"]
        assert coverage is None or coverage >= 0.5
        assert status["fallback_reason"] is None


def test_bboxes_intersect_sub_pixel_tolerance() -> None:
    """Adjacent Heron detections with only sub-pixel overlap must remain distinct.

    A 0.01-px overlap caused Form 10-Q footnote loss and orphan duplication
    (Issue #6). The one-pixel tolerance must hold through _dedupe_layout,
    not merely in an isolated intersection helper.
    """
    from chowder.pdf.stages.layout import _dedupe_layout
    from chowder.pdf.types import BBoxPx, LayoutDetection, LayoutLabel

    # Form 10-Q p5: footnote-4 (top) + footnote-5 (below) raw heron bboxes.
    # Sub-pixel overlap on y: 1070.175 - 1070.165 = 0.01 px. Not real overlap.
    fn4 = LayoutDetection(
        label=LayoutLabel.FOOTNOTE,
        bbox=BBoxPx((66.408, 1053.985, 648.775, 1070.175)),
        confidence=0.9,
    )
    fn5 = LayoutDetection(
        label=LayoutLabel.FOOTNOTE,
        bbox=BBoxPx((65.664, 1070.165, 1059.055, 1087.392)),
        confidence=0.8,
    )
    assert len(_dedupe_layout([fn4, fn5])) == 2, (
        "Adjacent line-by-line heron detections (sub-pixel float-noise overlap) must both "
        "survive; otherwise we lose footnote 5 — see Form 10-Q p5 / Issue #6."
    )

    # Sanity: REAL overlap still dedups, so the tolerance can't be passing by never firing.
    a = LayoutDetection(
        label=LayoutLabel.TEXT, bbox=BBoxPx((100.0, 200.0, 500.0, 400.0)), confidence=0.9
    )
    b = LayoutDetection(
        label=LayoutLabel.TEXT, bbox=BBoxPx((110.0, 210.0, 490.0, 390.0)), confidence=0.8
    )
    assert len(_dedupe_layout([a, b])) == 1


def test_dedupe_layout_drops_duplicate_container_detections() -> None:
    """When heron emits two overlapping TABLE detections (typically a
    high-confidence full-region bbox plus a low-confidence sub-region
    bbox covering a portion of it), keeping both produces the same
    logical table TWICE in the assembled output. The dedup must drop
    the lower-confidence duplicate so only one TATR pass runs on the
    region.

    Models BoolQ arXiv p3 Table 1 (T0 (215,125)-(975,483) conf 0.84
    plus T1 (214,349)-(976,483) conf 0.58, where T1 covers the bottom
    half of T0). The pre-fix container-vs-container case slipped
    through as ``parent-child, defer to pass-2``, and pass-2 only
    filtered non-containers, so both TABLE bboxes survived."""
    from chowder.pdf.stages.layout import _dedupe_layout
    from chowder.pdf.types import BBoxPx, LayoutDetection

    full = LayoutDetection(
        label=LayoutLabel.TABLE,
        bbox=BBoxPx((215.0, 125.0, 975.0, 483.0)),
        confidence=0.84,
    )
    bottom_half = LayoutDetection(
        label=LayoutLabel.TABLE,
        bbox=BBoxPx((214.0, 349.0, 976.0, 483.0)),
        confidence=0.58,
    )
    kept = _dedupe_layout([full, bottom_half])
    assert len(kept) == 1, (
        f"duplicate container TABLE detections must collapse to one; got {len(kept)}"
    )
    assert kept[0] is full, "must retain the higher-confidence detection"


def test_dedupe_layout_keeps_disjoint_tables() -> None:
    """Sanity guard for the dup-container fix: two non-overlapping
    TABLE detections (genuinely distinct tables on the same page) must
    both survive — the duplicate-container special case requires containment.
    General overlap deduplication remains a separate rule."""
    from chowder.pdf.stages.layout import _dedupe_layout
    from chowder.pdf.types import BBoxPx, LayoutDetection

    upper = LayoutDetection(
        label=LayoutLabel.TABLE,
        bbox=BBoxPx((100.0, 100.0, 500.0, 300.0)),
        confidence=0.9,
    )
    lower = LayoutDetection(
        label=LayoutLabel.TABLE,
        bbox=BBoxPx((100.0, 400.0, 500.0, 600.0)),
        confidence=0.8,
    )
    kept = _dedupe_layout([upper, lower])
    assert len(kept) == 2, f"disjoint TABLE detections must both survive; got {len(kept)}"


def test_dedupe_layout_keeps_non_container_children_of_table() -> None:
    """Existing parent-child contract: a non-container detection
    (e.g., text inside a TABLE region) is dropped in pass-2 because
    TATR rediscovers it at cell resolution. Verifies the pass-1
    ``defer to pass-2`` branch still fires for the mixed-class case
    and the dup-container rule didn't accidentally subsume it."""
    from chowder.pdf.stages.layout import _dedupe_layout
    from chowder.pdf.types import BBoxPx, LayoutDetection

    table = LayoutDetection(
        label=LayoutLabel.TABLE,
        bbox=BBoxPx((100.0, 100.0, 500.0, 500.0)),
        confidence=0.9,
    )
    cell_text = LayoutDetection(
        label=LayoutLabel.TEXT,
        bbox=BBoxPx((150.0, 200.0, 300.0, 220.0)),
        confidence=0.85,
    )
    kept = _dedupe_layout([table, cell_text])
    assert len(kept) == 1 and kept[0] is table, (
        "non-container child of a kept TABLE must be filtered in pass-2"
    )


@requires_pdf_models
def test_layout_stage_handles_trivial_image(layout_stage: LayoutStage) -> None:
    """A blank / near-blank image produces a well-formed
    ``LayoutResult`` (likely with 0 detections, but shouldn't crash)."""
    from PIL import Image as _PIL

    blank = _PIL.new("RGB", (300, 400), color=(255, 255, 255))
    unit: WorkUnit[ImagePayload] = WorkUnit(
        payload=ImagePayload(data=blank),
        parent_id="blank",
        sequence=0,
        total_in_parent=1,
    )
    [result] = list(layout_stage.run(iter([unit])))
    assert isinstance(result, WorkUnit)
    assert isinstance(result.payload, LayoutResult)
    assert result.payload.image_width == 300
    assert result.payload.image_height == 400
