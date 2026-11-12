"""Triage coverage for model-free pdfium pre-checks and real batched CNN inference.

EMPTY/SCAN checks run without models. Model-dependent cases verify per-page decisions,
ordering and routing probabilities when the managed artifact is available.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pytest
from chowder.pdf._pdfium import pdfium_lock
from chowder.pdf.stages.triage import (
    TriageConfig,
    TriageStage,
    _pdfium_classify_or_render,
)
from chowder.pdf.types import Page, PageClass, TriageDecision
from chowder.pipeline import ErrorEnvelope, WorkUnit

from tests.pdf._helpers import single_page_pdf_bytes as _single_page_bytes

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# Pages with no extractable characters; kept out of the text-bearing render goldens in DATA_DIR.
NO_TEXT_DIR = DATA_DIR / "no-text"

RECSYS = DATA_DIR / "synthetic-cropbox-7-pages.pdf"
GWH = DATA_DIR / "synthetic-text-one-page.pdf"

requires_hf_token = pytest.mark.skipif(
    not os.environ.get("HF_TOKEN"),
    reason="TriageStage downloads from the private Glancelot model repo; set HF_TOKEN to run.",
)


def _empty_pdf_bytes() -> bytes:
    """A minimum-viable single-page PDF with zero text and zero image
    objects — used to exercise the EMPTY pre-check branch."""
    import io

    with pdfium_lock():
        pdf = pdfium.PdfDocument.new()
        pdf.new_page(612.0, 792.0)
        buf = io.BytesIO()
        pdf.save(buf)
        pdf.close()
        return buf.getvalue()


def _make_unit(pdf_bytes: bytes, *, sequence: int = 0) -> WorkUnit[Page]:
    return WorkUnit(
        payload=Page(pdf_bytes=pdf_bytes),
        parent_id="doc",
        sequence=sequence,
        total_in_parent=1,
        metadata={},
    )


def test_pre_check_commits_empty_for_blank_page() -> None:
    """A page with zero text + zero images + zero chars must commit
    EMPTY. The CNN never sees these — they aren't visual decisions."""
    page = Page(pdf_bytes=_empty_pdf_bytes())
    decision, session = _pdfium_classify_or_render(page, scan_image_area_threshold=0.95)
    session.close()

    assert isinstance(decision, TriageDecision)
    assert decision.label is PageClass.EMPTY
    assert decision.source == "pdfium_empty"
    assert decision.routing_prob is None
    assert decision.threshold is None


def test_pre_check_defers_text_page_to_cnn() -> None:
    """A normal text page (any from our corpus) must NOT commit
    EMPTY/SCAN — the production probe returns a thumbnail for the CNN,
    without performing inference."""
    page = Page(pdf_bytes=_single_page_bytes(RECSYS, page_index=0))
    thumbnail, session = _pdfium_classify_or_render(page, scan_image_area_threshold=0.95)
    try:
        assert not isinstance(thumbnail, TriageDecision)
        assert thumbnail.mode == "RGB"
        assert thumbnail.size == (224, 224)
        thumbnail.close()
    finally:
        session.close()


@requires_hf_token
def test_triage_stage_emits_decision_per_page() -> None:
    """Every input WorkUnit must come back with a TriageDecision on
    its metadata, and ordering must match the input stream."""
    stage = TriageStage()
    units = [_make_unit(_single_page_bytes(RECSYS, page_index=i), sequence=i) for i in range(3)]
    out = list(stage.run(units))

    assert len(out) == len(units)
    for i, item in enumerate(out):
        assert isinstance(item, WorkUnit)
        assert item.sequence == i
        decision = item.metadata.get("triage")
        assert isinstance(decision, TriageDecision)
        assert decision.label in (
            PageClass.FAST,
            PageClass.HYBRID,
            PageClass.SCAN,
            PageClass.EMPTY,
        )


@requires_hf_token
def test_triage_stage_cnn_branch_populates_probability() -> None:
    """Pages that go through the CNN must carry routing_prob in [0, 1]
    plus the threshold and model_version. Pages that committed via the
    pdfium pre-check carry None on those fields."""
    stage = TriageStage()
    unit = _make_unit(_single_page_bytes(RECSYS, page_index=0))
    out = list(stage.run([unit]))

    decision = out[0].metadata["triage"]
    if decision.source == "cnn":
        assert decision.routing_prob is not None
        assert 0.0 <= decision.routing_prob <= 1.0
        assert decision.threshold is not None
        assert decision.model_version == "triage-cnn"
    else:
        assert decision.routing_prob is None
        assert decision.threshold is None


@requires_hf_token
def test_triage_stage_batches_across_pages() -> None:
    """With batch_size=2 and 5 deferred-to-CNN pages, the stage must
    still emit one decision per page in the original order. Batch
    boundaries are an internal concern — output stays 1:1 with input."""
    stage = TriageStage(TriageConfig(batch_size=2))
    pdf_paths = [RECSYS, GWH, RECSYS, GWH, RECSYS]
    units = [
        _make_unit(_single_page_bytes(p, page_index=0), sequence=i) for i, p in enumerate(pdf_paths)
    ]
    out = list(stage.run(units))

    assert len(out) == 5
    assert [u.sequence for u in out] == [0, 1, 2, 3, 4]
    for u in out:
        assert isinstance(u.metadata["triage"], TriageDecision)


@requires_hf_token
def test_triage_stage_really_batches_the_session_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Batching is the whole reason this stage buffers: the CNN costs ~3 ms/image at batch 1 and
    ~0.3 ms at batch 32. The order test above passes just as well if every page ran its own session
    call — so COUNT the calls, don't just check the output shape.

    5 CNN-bound pages at batch_size=2 → calls of 2, 2, then a 1-page tail flush at end of stream."""
    stage = TriageStage(TriageConfig(batch_size=2))
    sizes: list[int] = []
    real = stage._infer_batch

    def counting(arrs: list[Any]) -> list[float]:
        sizes.append(len(arrs))
        return real(arrs)

    monkeypatch.setattr(stage, "_infer_batch", counting)

    pdf_paths = [RECSYS, GWH, RECSYS, GWH, RECSYS]
    units = [
        _make_unit(_single_page_bytes(p, page_index=0), sequence=i) for i, p in enumerate(pdf_paths)
    ]
    out = list(stage.run(units))

    assert len(out) == 5
    assert sizes == [2, 2, 1], f"expected batched session calls of 2/2/1, saw {sizes}"


@requires_hf_token
def test_triage_stage_passes_error_envelope_through() -> None:
    """``ErrorEnvelope`` from upstream must flow through untouched and
    must not reorder the surrounding successful units."""
    stage = TriageStage(TriageConfig(batch_size=4))
    unit_a = _make_unit(_single_page_bytes(RECSYS, page_index=0), sequence=0)
    err: ErrorEnvelope = ErrorEnvelope(
        item=WorkUnit(payload=b"x", parent_id="x"),
        exception=RuntimeError("upstream boom"),
        stage_name="DecomposeStage",
    )
    unit_b = _make_unit(_single_page_bytes(RECSYS, page_index=1), sequence=2)

    out = list(stage.run([unit_a, err, unit_b]))

    assert len(out) == 3
    assert isinstance(out[0], WorkUnit)
    assert out[1] is err
    assert isinstance(out[2], WorkUnit)
    assert out[0].sequence == 0
    assert out[2].sequence == 2


@requires_hf_token
def test_triage_stage_threshold_override_takes_effect() -> None:
    """A threshold override of 0.0 forces every CNN-routed page to
    HYBRID; an override of 1.0 forces FAST. The pre-check verdicts
    (EMPTY/SCAN) are unaffected because they don't consult τ."""
    unit = _make_unit(_single_page_bytes(RECSYS, page_index=0))

    high = TriageStage(TriageConfig(threshold_override=1.0))
    low = TriageStage(TriageConfig(threshold_override=0.0))

    high_decision = next(iter(high.run([unit]))).metadata["triage"]
    low_decision = next(iter(low.run([unit]))).metadata["triage"]

    if high_decision.source == "cnn":
        assert high_decision.label is PageClass.FAST
    if low_decision.source == "cnn":
        assert low_decision.label is PageClass.HYBRID


def test_vector_only_page_commits_scan() -> None:
    """Vector-only content needs HYBRID OCR regardless of the CNN prediction."""
    from chowder.pdf.stages.triage import _classify_from_stats, _PageStats

    vector_only = _PageStats(
        text_count=0,
        image_count=0,
        image_area_sum=0.0,
        page_area=500_000.0,
        char_count=0,
        graphic_count=7,
    )
    decision = _classify_from_stats(vector_only, 0.8)
    assert decision is not None and decision.label is PageClass.SCAN
    assert decision.source == "pdfium_no_text"


def test_truly_empty_page_still_commits_empty() -> None:
    """Zero of EVERYTHING (text, images, chars, graphics) is the genuine blank page — the cheap
    EMPTY commit stays (EmptyPageStage's 'no text, no images, no graphics' docstring is now
    actually checked)."""
    from chowder.pdf.stages.triage import _classify_from_stats, _PageStats

    blank = _PageStats(
        text_count=0,
        image_count=0,
        image_area_sum=0.0,
        page_area=500_000.0,
        char_count=0,
        graphic_count=0,
    )
    decision = _classify_from_stats(blank, 0.8)
    assert decision is not None and decision.label.name == "EMPTY"


@pytest.mark.parametrize("fixture", ["triage-outlined-text.pdf", "triage-scan-with-margins.pdf"])
def test_real_no_text_content_commits_scan_and_routes_hybrid(fixture):
    from chowder.pdf._pdfium import native_pdfium
    from chowder.pdf.stages import HYBRID_CHANNEL, PageRouterStage

    page = Page(pdf_bytes=(NO_TEXT_DIR / fixture).read_bytes())
    decision, session = _pdfium_classify_or_render(page, scan_image_area_threshold=0.95)
    try:
        _, images, image_area, page_area, chars, graphics, _, _ = native_pdfium(session.stats)
        assert chars == 0
        assert images > 0 or graphics > 0
        assert image_area / page_area < 0.95
        assert isinstance(decision, TriageDecision)
        assert decision.label is PageClass.SCAN
        assert decision.source == "pdfium_no_text"
        unit = _make_unit(page.pdf_bytes)
        unit.metadata["triage"] = decision
        routed = list(PageRouterStage().run([unit]))
        assert len(routed) == 1 and routed[0].channel == HYBRID_CHANNEL
    finally:
        session.close()


@pytest.mark.parametrize("chars", [0, 1])
@pytest.mark.parametrize("images,graphics", [(1, 0), (0, 1), (1, 1)])
def test_visible_content_routes_by_extractable_characters(chars, images, graphics):
    from chowder.pdf.stages.triage import _classify_from_stats, _PageStats

    stats = _PageStats(
        text_count=1,  # Text objects alone do not imply any extractable characters.
        image_count=images,
        image_area_sum=10.0,
        page_area=100.0,
        char_count=chars,
        graphic_count=graphics,
    )
    decision = _classify_from_stats(stats, 0.95)
    if chars:
        assert decision is None
    else:
        assert decision is not None and decision.label is PageClass.SCAN
        assert decision.source == "pdfium_no_text"


def test_full_page_scan_keeps_existing_source():
    from chowder.pdf.stages.triage import _classify_from_stats, _PageStats

    decision = _classify_from_stats(
        _PageStats(text_count=0, image_count=1, image_area_sum=100, page_area=100, char_count=0),
        0.95,
    )
    assert decision is not None and decision.label is PageClass.SCAN
    assert decision.source == "pdfium_scan"


@pytest.mark.parametrize("fixture", ["triage-outlined-text.pdf", "triage-scan-with-margins.pdf"])
def test_no_text_content_bypasses_cnn(monkeypatch, tmp_path, fixture):
    from tests.pdf._helpers import stub_triage_artifacts

    stub_triage_artifacts(monkeypatch, tmp_path)
    stage = TriageStage()

    def unexpected_cnn(thumbnails):
        pytest.fail("No-text image/vector content must never depend on a CNN prediction")

    monkeypatch.setattr(stage, "_infer_batch", unexpected_cnn)
    output = list(stage.run([_make_unit((NO_TEXT_DIR / fixture).read_bytes())]))
    assert len(output) == 1
    try:
        decision = output[0].metadata["triage"]
        assert decision.label is PageClass.SCAN
        assert decision.source == "pdfium_no_text"
    finally:
        output[0].metadata["page_session"].close()
