"""Native OCRStage integration over real rendered PDF pages.

Check nonempty recognition, valid geometry/confidence, error passthrough and blank
images. Inspect the returned spans for exact text, boxes and model quality.
"""

from __future__ import annotations

import io
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from chowder.pdf.rendering import render_page_to_image
from chowder.pdf.stages.ocr import OCRStage
from chowder.pdf.text import strip_control_nonchars
from chowder.pdf.types import ImagePayload, OCRResult
from chowder.pipeline import ErrorEnvelope, WorkUnit

from tests._pdf_corpus import corpus_pdf, requires_pdf_corpus, requires_pdf_models

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_PDFS = sorted(p for p in _DATA_DIR.iterdir() if p.suffix.lower() == ".pdf")


@pytest.fixture(scope="module")
def ocr_stage() -> OCRStage:
    """Reuse one lazy OCRStage fixture per module. Runtime initialization selects
    the backend; the ONNX path uses detector and recognizer sessions."""
    return OCRStage()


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
def test_ocr_stage_runs_on_first_page(pdf_path: Path, ocr_stage: OCRStage) -> None:
    unit = _image_work_unit(pdf_path, page_no_0idx=0)
    [result] = list(ocr_stage.run(iter([unit])))
    assert isinstance(result, WorkUnit), (
        f"Expected a WorkUnit[OCRResult], got {type(result).__name__}"
    )
    assert isinstance(result.payload, OCRResult)
    out = result.payload
    assert out.image_width == unit.payload.data.width
    assert out.image_height == unit.payload.data.height
    assert len(out.spans) > 0, (
        f"no spans on {pdf_path.name} page 1 — likely a model-load or preprocessing regression"
    )


@requires_pdf_models
@pytest.mark.parametrize("pdf_path", _PDFS, ids=lambda p: p.stem)
def test_ocr_spans_have_valid_bboxes_and_text(pdf_path: Path, ocr_stage: OCRStage) -> None:
    """Every span should be inside image bounds, have non-empty text,
    and confidence in [0, 1]."""
    unit = _image_work_unit(pdf_path, page_no_0idx=0)
    image_w = unit.payload.data.width
    image_h = unit.payload.data.height

    [result] = list(ocr_stage.run(iter([unit])))
    assert isinstance(result, WorkUnit)
    out = result.payload
    assert isinstance(out, OCRResult)
    assert out.spans, f"{pdf_path.name}: zero OCR spans — the per-span loop below is vacuous"

    for i, span in enumerate(out.spans):
        assert span.text != "", f"{pdf_path.name} span[{i}] has empty text"
        assert 0.0 <= span.confidence <= 1.0, (
            f"{pdf_path.name} span[{i}] confidence {span.confidence} outside [0, 1]"
        )
        l, t, r, b = span.bbox
        assert 0.0 <= l < r <= image_w + 1e-3, (
            f"{pdf_path.name} span[{i}] bbox l/r out of bounds: bbox={span.bbox} image_w={image_w}"
        )
        assert 0.0 <= t < b <= image_h + 1e-3, (
            f"{pdf_path.name} span[{i}] bbox t/b out of bounds: bbox={span.bbox} image_h={image_h}"
        )


def test_ocr_stage_forwards_error_envelopes(ocr_stage: OCRStage) -> None:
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
    [out] = list(ocr_stage.run(iter([env])))
    assert out is env


@requires_pdf_models
def test_ocr_stage_handles_blank_image(ocr_stage: OCRStage) -> None:
    """A blank white image produces a well-formed ``OCRResult``
    (typically with 0 spans) — must not crash."""
    from PIL import Image as _PIL

    blank = _PIL.new("RGB", (300, 400), color=(255, 255, 255))
    unit: WorkUnit[ImagePayload] = WorkUnit(
        payload=ImagePayload(data=blank),
        parent_id="blank",
        sequence=0,
        total_in_parent=1,
    )
    [result] = list(ocr_stage.run(iter([unit])))
    assert isinstance(result, WorkUnit)
    assert isinstance(result.payload, OCRResult)
    assert result.payload.image_width == 300
    assert result.payload.image_height == 400


def test_ocr_span_text_is_control_char_sanitized(monkeypatch: pytest.MonkeyPatch) -> None:
    """OCR-recognized text funnels through the same ``strip_control_nonchars``
    chokepoint as pdfium text: a control codepoint in the engine's output is
    removed before it becomes an ``OCRSpan`` (so it can never reach
    ``ContentBlock.text`` via the OCR path). The recognizer can't emit these from
    its fixed dictionary, so we stub the native ``ocr_page`` to inject one — this
    locks the single-chokepoint guarantee against a future OCR-source swap."""
    import chowder._native
    from PIL import Image as _PIL

    # This test replaces the ONNX entry point specifically. Keep it independent of the platform's
    # automatic MNN choice so the mocked boundary remains the boundary under test.
    monkeypatch.setenv("CHOWDER_OCR_ENGINE", "onnx")
    ocr_stage = OCRStage()
    # Native OCR is stubbed below; artifact paths are inert test inputs too.
    monkeypatch.setattr(ocr_stage, "_ensure_runtime", lambda: ("det", "rec", "dict"))

    # Two identical detection boxes inside a 200x200 (square → no letterbox)
    # image; the first recognized string carries a U+0002 control char. The
    # native ``ocr_page`` returns ``((left, top, right, bottom), text, score)``.
    box = (10.0, 10.0, 100.0, 50.0)
    monkeypatch.setattr(
        chowder._native,
        "ocr_page",
        lambda *_args, **_kwargs: [
            (box, "EEA\x02regulations", 0.9),
            (box, "clean text", 0.95),
        ],
    )

    result = ocr_stage._run_ocr(ImagePayload(data=_PIL.new("RGB", (200, 200), (255, 255, 255))))

    assert len(result.spans) == 2
    assert result.spans[0].text == "EEAregulations"
    assert result.spans[1].text == "clean text"
    assert all(strip_control_nonchars(s.text) == s.text for s in result.spans)


def test_letterbox_pad_no_op_on_well_formed_input() -> None:
    """Already-square-enough input is returned unchanged."""
    from chowder.pdf.stages.ocr import _letterbox_pad
    from PIL import Image as _PIL

    img = _PIL.new("RGB", (200, 200))
    out, pad_x, pad_y = _letterbox_pad(img, min_short_side=60, max_aspect=4.0)
    assert out is img
    assert pad_x == 0 and pad_y == 0


def test_letterbox_pad_grows_short_side_to_min() -> None:
    """A 100×40 input (h<60) is padded vertically to ≥60 px tall."""
    from chowder.pdf.stages.ocr import _letterbox_pad
    from PIL import Image as _PIL

    img = _PIL.new("RGB", (100, 40))
    out, pad_x, pad_y = _letterbox_pad(img, min_short_side=60, max_aspect=4.0)
    assert pad_x == 0
    assert pad_y > 0
    out_w, out_h = out.size
    assert out_w == 100
    assert out_h >= 60


def test_letterbox_pad_bounds_aspect_horizontal() -> None:
    """A 500×50 strip (w/h=10) is padded vertically to bring aspect ≤ 4."""
    from chowder.pdf.stages.ocr import _letterbox_pad
    from PIL import Image as _PIL

    img = _PIL.new("RGB", (500, 50))
    out, pad_x, pad_y = _letterbox_pad(img, min_short_side=60, max_aspect=4.0)
    out_w, out_h = out.size
    assert pad_x == 0
    assert pad_y > 0
    assert out_w == 500
    assert out_w / out_h <= 4.0 + 1e-6


def test_letterbox_pad_bounds_aspect_vertical() -> None:
    """A 50×500 strip (h/w=10) is padded horizontally — same rule, other axis."""
    from chowder.pdf.stages.ocr import _letterbox_pad
    from PIL import Image as _PIL

    img = _PIL.new("RGB", (50, 500))
    out, pad_x, pad_y = _letterbox_pad(img, min_short_side=60, max_aspect=4.0)
    out_w, out_h = out.size
    assert pad_y == 0
    assert pad_x > 0
    assert out_h == 500
    assert out_h / out_w <= 4.0 + 1e-6


def test_letterbox_pad_combines_min_side_and_aspect() -> None:
    """A 163×23 crop (the MotherDuck pathology) is padded so BOTH
    constraints hold: shorter side ≥ 60 AND aspect ≤ 4."""
    from chowder.pdf.stages.ocr import _letterbox_pad
    from PIL import Image as _PIL

    img = _PIL.new("RGB", (163, 23))
    out, _pad_x, _pad_y = _letterbox_pad(img, min_short_side=60, max_aspect=4.0)
    out_w, out_h = out.size
    assert min(out_w, out_h) >= 60
    assert max(out_w, out_h) / min(out_w, out_h) <= 4.0 + 1e-6


def test_unpad_bbox_translates_to_original_coords() -> None:
    """A bbox in padded-image coords comes back in original-image coords
    after subtracting pad offsets and clamping to original bounds."""
    from chowder.pdf.stages.ocr import _unpad_bbox
    from chowder.pdf.types import BBoxPx

    # Padded image is 200×100 (image_w/h=160/60 + 20 pad each side).
    # Span at padded (30, 25) → (180, 75) maps to original (10, 5) → (160, 55).
    out = _unpad_bbox(
        BBoxPx((30.0, 25.0, 180.0, 75.0)),
        pad_x=20,
        pad_y=20,
        image_w=160,
        image_h=60,
    )
    assert out == BBoxPx((10.0, 5.0, 160.0, 55.0))


def test_unpad_bbox_clamps_spans_extending_into_padding() -> None:
    """A bbox that touches the padding region is clamped to the original
    image bounds rather than dropped."""
    from chowder.pdf.stages.ocr import _unpad_bbox
    from chowder.pdf.types import BBoxPx

    # bbox right edge extends 10 px into the right pad; should clamp to image_w.
    out = _unpad_bbox(
        BBoxPx((10.0, 5.0, 200.0, 55.0)),
        pad_x=20,
        pad_y=20,
        image_w=160,
        image_h=60,
    )
    assert out is not None
    _l, _t, r, _b = out
    assert r == 160.0


def test_unpad_bbox_drops_spans_entirely_in_padding() -> None:
    """A bbox entirely in the letterbox band returns None (the
    detector occasionally hallucinates structure in the constant-color
    padding strip; we drop those)."""
    from chowder.pdf.stages.ocr import _unpad_bbox
    from chowder.pdf.types import BBoxPx

    # bbox is fully in the top padding (y<20).
    out = _unpad_bbox(
        BBoxPx((30.0, 5.0, 50.0, 18.0)),
        pad_x=20,
        pad_y=20,
        image_w=160,
        image_h=60,
    )
    assert out is None


@requires_pdf_models
@requires_pdf_corpus("Guide to BI in the Agentic Era.pdf")
def test_ocr_stage_recovers_text_on_pathologically_narrow_strip(
    ocr_stage: OCRStage,
) -> None:
    """End-to-end regression for the PP-OCRv4 det aspect-ratio bug.

    Renders the bottom ~1 inch of the "Guide to BI" PDF — a 163×23-px
    strip containing the "MotherDuck" wordmark with no embedded text
    layer. Without letterbox padding, RapidOCR's detector fragments
    this into garbage like ``('e', 'P', 'y')``; with padding it
    returns a single ``"MotherDuck"`` span at high confidence.

    Checks that *some* span on the strip has confidence ≥ 0.9 — that's
    the 0.999 detection of the wordmark when the failure mode is
    avoided. Without padding, the highest-confidence fragment is
    typically ~0.55–0.65, so 0.9 cleanly separates fixed-vs-broken
    behavior without overfitting to the exact recognizer output."""
    from PIL import Image as _PIL

    pdf_path = corpus_pdf("Guide to BI in the Agentic Era.pdf")
    if not pdf_path.exists():
        pytest.skip(f"{pdf_path.name} not in tests/data/")

    page_bytes = _extract_page_bytes(pdf_path, page_no_0idx=0)
    full_page = render_page_to_image(page_bytes, dpi=144.0)
    # Same crop our pipeline produces on the page-footer layout block.
    strip: _PIL.Image = full_page.crop((142, 1469, 305, 1492))
    assert strip.size == (163, 23)

    unit: WorkUnit[ImagePayload] = WorkUnit(
        payload=ImagePayload(data=strip),
        parent_id="motherduck-strip",
        sequence=0,
        total_in_parent=1,
    )
    [result] = list(ocr_stage.run(iter([unit])))
    assert isinstance(result, WorkUnit)
    out = result.payload
    assert isinstance(out, OCRResult)
    # OCRResult dimensions should match the *original* (un-padded)
    # crop — letterbox is internal to OCRStage.
    assert out.image_width == 163
    assert out.image_height == 23
    assert any(s.confidence >= 0.9 for s in out.spans), (
        "letterbox padding regressed: no high-confidence detection on the "
        f"MotherDuck strip — got spans {[(s.text, s.confidence) for s in out.spans]}"
    )


def _fake_ocr_plan(*, explicit_providers: bool = False):
    from types import SimpleNamespace

    return SimpleNamespace(backend_config=SimpleNamespace(explicit_providers=explicit_providers))


@pytest.mark.parametrize(
    ("accel", "expected"),
    (("auto", True), ("coreml", True), ("cpu", False), ("cuda", False)),
)
def test_mnn_ocr_automatic_policy_on_apple_silicon(
    accel: str, expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chowder.pdf.stages.ocr as module

    monkeypatch.setattr(module.sys, "platform", "darwin")
    monkeypatch.setattr(module.platform, "machine", lambda: "arm64")
    monkeypatch.delenv("CHOWDER_OCR_ENGINE", raising=False)
    monkeypatch.setenv("CHOWDER_ACCEL", accel)
    assert module._use_mnn_engine(_fake_ocr_plan()) is expected


def test_explicit_onnx_provider_contract_wins_over_mnn_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chowder.pdf.stages.ocr as module

    monkeypatch.setattr(module.sys, "platform", "darwin")
    monkeypatch.setattr(module.platform, "machine", lambda: "arm64")
    monkeypatch.setenv("CHOWDER_OCR_ENGINE", "mnn")
    assert module._use_mnn_engine(_fake_ocr_plan(explicit_providers=True)) is False


def test_mnn_ocr_force_is_rejected_off_apple_silicon(monkeypatch: pytest.MonkeyPatch) -> None:
    import chowder.pdf.stages.ocr as module

    monkeypatch.setattr(module.sys, "platform", "linux")
    monkeypatch.setattr(module.platform, "machine", lambda: "x86_64")
    monkeypatch.setenv("CHOWDER_OCR_ENGINE", "mnn")
    assert module._use_mnn_engine(_fake_ocr_plan()) is False


@pytest.mark.parametrize("needs_padding", [False, True])
@pytest.mark.parametrize("serialization_fails", [False, True])
def test_ocr_releases_owned_padding_without_closing_input(
    monkeypatch: pytest.MonkeyPatch, needs_padding: bool, serialization_fails: bool
) -> None:
    import chowder.pdf.stages.ocr as module
    from PIL import Image

    source = Image.new("RGB", (20, 20) if needs_padding else (100, 100), "white")
    padded, x, y = module._letterbox_pad(source, min_short_side=60, max_aspect=4.0)
    monkeypatch.setattr(module, "_letterbox_pad", lambda *_args, **_kwargs: (padded, x, y))
    stage = OCRStage()
    monkeypatch.setattr(stage, "_ensure_mnn_runtime", lambda: lambda *_args: [])
    if serialization_fails:

        def fail_bytes():
            raise RuntimeError("synthetic serialization failure")

        monkeypatch.setattr(padded, "tobytes", fail_bytes)
    try:
        if serialization_fails:
            with pytest.raises(RuntimeError, match="synthetic serialization"):
                stage._run_ocr(ImagePayload(data=source))
        else:
            assert stage._run_ocr(ImagePayload(data=source)).spans == ()
        assert source.getpixel((0, 0)) == (255, 255, 255)
        if needs_padding:
            with pytest.raises(ValueError, match="closed image"):
                padded.getpixel((0, 0))
    finally:
        source.close()
        padded.close()


def test_mnn_artifact_failure_propagates_without_onnx_substitution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chowder.pdf.stages.ocr as module
    import chowder.runtime.release_catalog as release_catalog
    from chowder.runtime.model_artifact import ArtifactResolutionError

    monkeypatch.setattr(module, "_use_mnn_engine", lambda _plan: True)
    monkeypatch.setattr(
        release_catalog,
        "resolve_release_file",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ArtifactResolutionError("synthetic managed MNN runtime failure")
        ),
    )

    stage = OCRStage()
    with pytest.raises(ArtifactResolutionError, match="synthetic managed MNN") as raised:
        stage._load_mnn_runtime()
    assert any("CHOWDER_OCR_ENGINE=onnx" in note for note in raised.value.__notes__)


@pytest.mark.parametrize(
    "missing_model", ["OCR_DETECTOR_MNN", "OCR_RECOGNIZER_MNN", "OCR_DICTIONARY"]
)
def test_mnn_model_failure_carries_provisioning_note(monkeypatch, missing_model):
    import chowder.pdf.stages.ocr as module
    import chowder.runtime.release_catalog as release_catalog
    from chowder.pdf.model_download import ModelArtifactError

    monkeypatch.setattr(module, "_use_mnn_engine", lambda _plan: True)
    monkeypatch.setattr(
        release_catalog, "resolve_release_file", lambda *_args, **_kwargs: "runtime"
    )
    failure = ModelArtifactError("synthetic managed MNN model failure")
    attempted = []

    def ensure_model(model):
        attempted.append(model)
        if model == getattr(module, missing_model):
            raise failure
        return "cached-model"

    monkeypatch.setattr(module, "ensure_model", ensure_model)
    with pytest.raises(ModelArtifactError) as raised:
        OCRStage()._load_mnn_runtime()
    assert raised.value is failure
    assert any("CHOWDER_OCR_ENGINE=onnx" in note for note in failure.__notes__)
    expected = [module.OCR_DETECTOR_MNN, module.OCR_RECOGNIZER_MNN, module.OCR_DICTIONARY]
    assert attempted == expected[: expected.index(getattr(module, missing_model)) + 1]


def test_mnn_inference_failure_never_substitutes_onnx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chowder._native
    from chowder._native import MnnInferenceError
    from PIL import Image as _PIL

    mnn_calls = 0
    onnx_calls = 0

    def fail_mnn(*_args):
        nonlocal mnn_calls
        mnn_calls += 1
        raise MnnInferenceError("synthetic Metal failure")

    def run_onnx(*_args):
        nonlocal onnx_calls
        onnx_calls += 1
        return [((10.0, 10.0, 80.0, 35.0), "fallback", 0.9)]

    stage = OCRStage()
    monkeypatch.setattr(stage, "_ensure_mnn_runtime", lambda: fail_mnn)
    monkeypatch.setattr(stage, "_ensure_runtime", lambda: ("det", "rec", "dict"))
    monkeypatch.setattr(chowder._native, "ocr_page", run_onnx)
    image = ImagePayload(data=_PIL.new("RGB", (100, 100), "white"))

    try:
        for _ in range(2):
            with pytest.raises(MnnInferenceError, match="synthetic Metal failure"):
                stage._run_ocr(image)
        assert mnn_calls == 2
        assert onnx_calls == 0
    finally:
        image.data.close()


def test_mnn_failure_preserves_stage_error_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    from chowder._native import MnnInferenceError
    from PIL import Image

    stage = OCRStage()

    def fail_mnn(*_args):
        raise MnnInferenceError("selected MNN backend failed")

    monkeypatch.setattr(stage, "_ensure_mnn_runtime", lambda: fail_mnn)
    with Image.new("RGB", (100, 100), "white") as image:
        unit = WorkUnit(payload=ImagePayload(data=image), parent_id="mnn-error")
        [result] = list(stage.run(iter([unit])))
        assert isinstance(result, ErrorEnvelope)
        assert isinstance(result.exception, MnnInferenceError)
        assert "selected MNN backend failed" in str(result.exception)
