"""Unit tests for the OCR-targeting policy (``compute_ocr_targets``).

The full-page short circuit and three regional candidate rules. Each rule is exercised in isolation
against synthetic LayoutResult /
TextExtractResult / BitmapRects inputs so the test runs in
milliseconds (no heron, no TATR, no OCR — just the targeting math).
The full e2e behavior (with real models on real PDFs) is in
``tests/pdf/test_hybrid_path_end_to_end.py``."""

from __future__ import annotations

from chowder.pdf.stages.ocr_targeting import (
    compute_ocr_targets,
    overlay_is_ocr_readable,
)
from chowder.pdf.types import (
    BBoxPt,
    BBoxPx,
    BitmapRect,
    BitmapRects,
    LayoutDetection,
    LayoutLabel,
    LayoutResult,
    OCRTarget,
    TextExtractResult,
    TextToken,
)
from chowder.pipeline import WorkUnit
from PIL import Image as _PIL

# A single non-glyphless char tucked into the page corner, off any
# layout region used by these tests. Its sole purpose is to defeat
# rule 0 (full-page OCR on scanned/glyphless pages) so the other
# rules can be exercised in isolation. Tests that *do* want rule 0
# pass ``text_chars=()`` explicitly.
_DEFAULT_NON_GLYPHLESS_CHAR = TextToken(
    text="x",
    bbox=BBoxPx((1.0, 1.0, 2.0, 2.0)),
)


def _make_input(
    *,
    layout_detections: tuple[LayoutDetection, ...],
    text_chars: tuple[TextToken, ...] = (_DEFAULT_NON_GLYPHLESS_CHAR,),
    bitmap_rects: tuple[BitmapRect, ...] = (),
    page_size: tuple[int, int] = (1000, 1000),
) -> WorkUnit[LayoutResult]:
    """Synthesize a WorkUnit[LayoutResult] carrying the sensor outputs on
    metadata; ``_targets`` reads payload + metadata into compute_ocr_targets."""
    layout = LayoutResult(
        detections=layout_detections,
        image_width=page_size[0],
        image_height=page_size[1],
    )
    text_extract = TextExtractResult(
        chars=text_chars,
        page_width_px=page_size[0],
        page_height_px=page_size[1],
        render_dpi=144.0,
    )
    rects = BitmapRects(
        rects=bitmap_rects,
        page_width_px=page_size[0],
        page_height_px=page_size[1],
        render_dpi=144.0,
    )
    page_image = _PIL.new("RGB", page_size, (255, 255, 255))
    return WorkUnit(
        payload=layout,
        unit_id="page-unit-1",
        parent_id="doc-unit-1",
        sequence=0,
        total_in_parent=1,
        metadata={
            "page_image": page_image,
            "text_extract": text_extract,
            "bitmap_rects": rects,
        },
    )


def _det(label: LayoutLabel, bbox: BBoxPx, conf: float = 0.9) -> LayoutDetection:
    return LayoutDetection(label=label, bbox=bbox, confidence=conf)


def _zero_pt() -> BBoxPt:
    """Stand-in pt bbox for synthetic tests — the targeting rule doesn't
    consult ``bbox_pt`` so any value is fine."""
    return BBoxPt((0.0, 0.0, 1.0, 1.0))


def _targets(
    item: WorkUnit[LayoutResult],
    *,
    picture_min_area_px: float = 100 * 100,
    bitmap_rect_min_area_px: float = 100 * 100,
    bitmap_rect_layout_overlap_threshold: float = 0.5,
) -> list[OCRTarget]:
    """Run the pure full-page and regional targeting policy on a synthetic input."""
    return compute_ocr_targets(
        layout=item.payload,
        text_extract=item.metadata["text_extract"],
        bitmap_rects=item.metadata["bitmap_rects"],
        picture_min_area_px=picture_min_area_px,
        bitmap_rect_min_area_px=bitmap_rect_min_area_px,
        bitmap_rect_layout_overlap_threshold=bitmap_rect_layout_overlap_threshold,
    )


def test_rule0_no_chars_fires_full_page_scan() -> None:
    """Bare scanner-produced PDF: zero pdfium chars on the page →
    one full-page OCR target. Any layout detections are ignored at
    this layer (rule 0 short-circuits)."""
    item = _make_input(
        layout_detections=(_det(LayoutLabel.PICTURE, BBoxPx((100.0, 100.0, 500.0, 500.0))),),
        text_chars=(),
    )
    targets = _targets(item)
    assert len(targets) == 1
    assert targets[0].reason == "full_page_scan"
    assert targets[0].bbox_px == BBoxPx((0.0, 0.0, 1000.0, 1000.0))


def test_rule0_sanitized_placeholders_do_not_suppress_full_page_scan() -> None:
    """Geometry-only placeholders are not readable text-layer coverage."""
    placeholder = TextToken(
        text="",
        bbox=BBoxPx((100.0, 100.0, 110.0, 120.0)),
        sanitized=True,
    )
    item = _make_input(layout_detections=(), text_chars=(placeholder,))

    targets = _targets(item)

    assert len(targets) == 1
    assert targets[0].reason == "full_page_scan"


def test_rule0_all_invisible_trm_fires_full_page_scan() -> None:
    """PDF rendering mode 3 marks invisible text independently of the producer’s
    font names. This fixture checks that signal for an OCR text layer."""
    invisible_chars = tuple(
        TextToken(
            text=ch,
            bbox=BBoxPx((10.0 + 10 * i, 50.0, 18.0 + 10 * i, 70.0)),
            text_render_mode=3,
        )
        for i, ch in enumerate("scan")
    )
    item = _make_input(
        layout_detections=(_det(LayoutLabel.TEXT, BBoxPx((10.0, 50.0, 200.0, 70.0))),),
        text_chars=invisible_chars,
    )
    targets = _targets(item)
    assert len(targets) == 1
    assert targets[0].reason == "full_page_scan"


def test_rule0_glyphless_font_fallback_fires_when_trm_unknown() -> None:
    """When pdfium can't determine TRM (returns ``None``) we fall
    back to the glyphless-font marker check — covers the tesseract
    case on PDFs where the FFI lookup happens to fail."""
    glyphless_chars = tuple(
        TextToken(
            text=ch,
            bbox=BBoxPx((10.0 + 10 * i, 50.0, 18.0 + 10 * i, 70.0)),
            font_name="GlyphLessFont",
            text_render_mode=None,
        )
        for i, ch in enumerate("scan")
    )
    item = _make_input(
        layout_detections=(_det(LayoutLabel.TEXT, BBoxPx((10.0, 50.0, 200.0, 70.0))),),
        text_chars=glyphless_chars,
    )
    targets = _targets(item)
    assert len(targets) == 1
    assert targets[0].reason == "full_page_scan"


def test_rule0_mixed_visible_chars_does_not_fire() -> None:
    """If even one char has a visible TRM (0=fill, 1=stroke,
    2=fill+stroke), the page isn't a pure scan — fall through to
    rules 1/2/3. Guards against accidentally nuking partially-
    scanned PDFs (typed cover + scanned exhibits)."""
    mixed_chars = (
        TextToken(
            text="x",
            bbox=BBoxPx((10.0, 50.0, 18.0, 70.0)),
            text_render_mode=3,
        ),
        TextToken(
            text="y",
            bbox=BBoxPx((20.0, 50.0, 28.0, 70.0)),
            text_render_mode=0,
        ),
    )
    item = _make_input(
        layout_detections=(_det(LayoutLabel.TEXT, BBoxPx((10.0, 50.0, 200.0, 70.0))),),
        text_chars=mixed_chars,
    )
    targets = _targets(item)
    assert all(t.reason != "full_page_scan" for t in targets)


def test_rule1_large_picture_fires() -> None:
    """A PICTURE region above the size threshold produces one
    ``OCRTarget`` with reason ``picture``.

    Post-refactor: the target's ``bbox_px`` is the connected-
    component bbox after dilation, which contains the original
    region with up to ``cc_dilation_px`` of margin on each side.
    Assert containment rather than equality."""
    item = _make_input(
        layout_detections=(_det(LayoutLabel.PICTURE, BBoxPx((100.0, 100.0, 500.0, 500.0))),)
    )
    targets = _targets(item)
    assert len(targets) == 1
    assert targets[0].reason == "picture"
    l, t, r, b = targets[0].bbox_px
    assert l <= 100.0 and t <= 100.0 and r >= 500.0 and b >= 500.0


def test_rule1_small_picture_skipped() -> None:
    """With this helper’s configured picture-area threshold, small decorative
    PICTURE regions are skipped."""
    item = _make_input(
        layout_detections=(
            # 50×50 = 2500 px², below the helper default 100×100 = 10000 px².
            _det(LayoutLabel.PICTURE, BBoxPx((10.0, 10.0, 60.0, 60.0))),
        )
    )
    assert _targets(item) == []


def test_rule1_picture_threshold_configurable() -> None:
    """Lowering ``picture_min_area_px`` lets smaller pictures
    through. Callers supply this threshold explicitly; production can use zero."""
    item = _make_input(
        layout_detections=(_det(LayoutLabel.PICTURE, BBoxPx((10.0, 10.0, 60.0, 60.0))),)
    )
    assert len(_targets(item, picture_min_area_px=100)) == 1


def test_rule2_empty_text_region_fires() -> None:
    """Layout said TEXT but text-extract found nothing inside the
    region (classic outlined-text / Type 3 font case). Fires rule 2.

    A dummy char outside the region keeps rule 0 from short-
    circuiting — we want to exercise rule 2 here, not rule 0."""
    item = _make_input(
        layout_detections=(_det(LayoutLabel.TEXT, BBoxPx((100.0, 100.0, 400.0, 200.0))),),
    )
    targets = _targets(item)
    assert len(targets) == 1
    assert targets[0].reason == "empty_text_region"


def test_rule2_text_covered_region_does_not_fire() -> None:
    """A TEXT region with a readable text token whose centroid lands inside
    its bbox doesn't fire — text layer covers it."""
    region_bbox = BBoxPx((100.0, 100.0, 400.0, 200.0))
    # A char with centroid inside the region.
    char = TextToken(
        text="x",
        bbox=BBoxPx((150.0, 130.0, 158.0, 144.0)),
    )
    item = _make_input(
        layout_detections=(_det(LayoutLabel.TEXT, region_bbox),),
        text_chars=(char,),
    )
    assert _targets(item) == []


def test_rule2_sanitized_placeholder_is_not_region_text_coverage() -> None:
    """An undecodable glyph must leave the region eligible for OCR rescue."""
    region_bbox = BBoxPx((100.0, 100.0, 400.0, 200.0))
    placeholder = TextToken(
        text="",
        bbox=BBoxPx((150.0, 130.0, 158.0, 144.0)),
        sanitized=True,
    )
    readable_outside = TextToken(text="x", bbox=BBoxPx((1.0, 1.0, 2.0, 2.0)))
    item = _make_input(
        layout_detections=(_det(LayoutLabel.TEXT, region_bbox),),
        text_chars=(placeholder, readable_outside),
    )

    targets = _targets(item)

    assert len(targets) == 1
    assert targets[0].reason == "empty_text_region"


def test_rule2_runs_for_each_text_label() -> None:
    """Rule 2 fires for every label in the text-ish set, not just
    TEXT. Catches a regression where the set gets accidentally
    narrowed."""
    text_labels = (
        LayoutLabel.TEXT,
        LayoutLabel.TITLE,
        LayoutLabel.SECTION_HEADER,
        LayoutLabel.CAPTION,
        LayoutLabel.LIST_ITEM,
        LayoutLabel.PAGE_HEADER,
        LayoutLabel.PAGE_FOOTER,
        LayoutLabel.FOOTNOTE,
        LayoutLabel.DOCUMENT_INDEX,
    )
    for i, label in enumerate(text_labels):
        bbox = BBoxPx((100.0 * i, 100.0, 100.0 * i + 80.0, 200.0))
        item = _make_input(layout_detections=(_det(label, bbox),))
        targets = _targets(item)
        assert len(targets) == 1, f"Label {label.name} didn't fire rule 2"
        assert targets[0].reason == "empty_text_region"


def test_rule2_skips_excluded_labels() -> None:
    """PICTURE (handled by rule 1) and TABLE (handled by the TATR
    structure path) are excluded from rule 2. Every other heron
    label fires rule 2 when text-extract is empty — the previous
    whitelist silently dropped scanned ``form`` / ``code`` /
    ``checkbox`` etc. pages."""
    for label in (LayoutLabel.PICTURE, LayoutLabel.TABLE):
        bbox = BBoxPx((100.0, 100.0, 400.0, 200.0))
        item = _make_input(layout_detections=(_det(label, bbox),))
        # PICTURE may still fire as rule 1 (above threshold); we
        # only assert rule 2 didn't fire.
        targets = _targets(item)
        assert all(t.reason != "empty_text_region" for t in targets), (
            f"Label {label.name} unexpectedly fired rule 2"
        )


def test_rule2_fires_for_form_label_on_scanned_pages() -> None:
    """The original whitelist excluded ``FORM`` and silently dropped
    scanned form pages (heron's typical label for a full-page form
    with no pdfium text layer). Confirm the inverted blacklist
    fires rule 2 for FORM / KEY_VALUE_REGION / FORMULA / CODE /
    CHECKBOX_* — all labels that may contain recoverable text on
    scanned pages."""
    formerly_excluded = (
        LayoutLabel.FORM,
        LayoutLabel.KEY_VALUE_REGION,
        LayoutLabel.FORMULA,
        LayoutLabel.CODE,
        LayoutLabel.CHECKBOX_SELECTED,
        LayoutLabel.CHECKBOX_UNSELECTED,
    )
    for label in formerly_excluded:
        bbox = BBoxPx((100.0, 100.0, 400.0, 200.0))
        item = _make_input(layout_detections=(_det(label, bbox),))
        targets = _targets(item)
        assert any(t.reason == "empty_text_region" for t in targets), (
            f"Label {label.name} unexpectedly skipped rule 2"
        )


def test_rule3_uncovered_bitmap_rect_fires() -> None:
    """A pdfium image XObject outside any layout region fires rule 3.

    Post-refactor: the bbox is the dilated connected-component
    bounding box, which contains the original bitmap rect with
    margin on each side."""
    rect = BitmapRect(
        bbox_pt=_zero_pt(),
        bbox_px=BBoxPx((500.0, 500.0, 700.0, 700.0)),
    )
    item = _make_input(
        layout_detections=(),
        bitmap_rects=(rect,),
    )
    targets = _targets(item)
    assert len(targets) == 1
    assert targets[0].reason == "uncovered_bitmap_rect"
    l, t, r, b = targets[0].bbox_px
    assert l <= 500.0 and t <= 500.0 and r >= 700.0 and b >= 700.0


def test_rule3_covered_bitmap_rect_skipped() -> None:
    """A bitmap rect substantially inside a layout region (e.g.,
    PICTURE) is not separately OCR'd — rule 1 will have already
    targeted it via the picture region."""
    big_picture = BBoxPx((400.0, 400.0, 800.0, 800.0))
    rect = BitmapRect(
        bbox_pt=_zero_pt(),
        bbox_px=BBoxPx((500.0, 500.0, 700.0, 700.0)),  # fully inside big_picture
    )
    item = _make_input(
        layout_detections=(_det(LayoutLabel.PICTURE, big_picture),),
        bitmap_rects=(rect,),
    )
    targets = _targets(item)
    # Rule 1 fires on the picture; rule 3 does NOT fire on the
    # already-covered rect. Total = 1, reason = picture.
    assert len(targets) == 1
    assert targets[0].reason == "picture"


def test_rule3_small_bitmap_rect_skipped() -> None:
    """Below ``bitmap_rect_min_area_px``, an uncovered rect in this helper configuration is
    skipped (decorative gradients, ruling lines)."""
    tiny_rect = BitmapRect(
        bbox_pt=_zero_pt(),
        bbox_px=BBoxPx((10.0, 10.0, 50.0, 50.0)),  # 1600 px², below the helper default 10000
    )
    item = _make_input(
        layout_detections=(),
        bitmap_rects=(tiny_rect,),
    )
    assert _targets(item) == []


def _chars(text: str) -> tuple[TextToken, ...]:
    return tuple(
        TextToken(text=ch, bbox=BBoxPx((float(i), 0.0, float(i) + 1.0, 1.0)))
        for i, ch in enumerate(text)
    )


def test_overlay_readable_latin_text() -> None:
    """A Latin overlay is readable -> Rule 0 may discard + re-OCR
    (e.g. medical_healthcare_33's garbled Latin overlay)."""
    assert overlay_is_ocr_readable(_chars("Decedent: PERRY, MATTHEW LANGFORD")) is True


def test_overlay_not_readable_tamil_text() -> None:
    """A Tamil overlay is NOT readable by the Latin recognizer, so it
    must be kept rather than discarded for OCR (Internet-Archive Scribe
    scans: discarding loses 32k correct Tamil chars to Latin garbage)."""
    assert overlay_is_ocr_readable(_chars("சவுந்தரேச தயாநிதியே")) is False


def test_overlay_readable_digits_and_punct_only() -> None:
    """No letters at all (page numbers, form rules) -> readable; OCR
    handles digits/punctuation fine, so the discard trade still holds."""
    assert overlay_is_ocr_readable(_chars("123.45 / 67-89")) is True


def test_overlay_majority_vote_mostly_nonlatin_with_some_latin() -> None:
    """A predominantly non-Latin overlay with a few stray Latin letters
    (page furniture, ISBN) is still kept — majority-of-letters vote."""
    assert overlay_is_ocr_readable(_chars("சவுந்தரேச தயாநிதியே ISBN")) is False


# Compare native connected components against scipy as an independent oracle;
# scipy remains a test-only dependency.


def _scipy_components(
    rects: list[tuple[float, float, float, float]], page_w: int, page_h: int
) -> list[tuple[float, float, float, float]]:
    """The exact mask + label + find_objects the Python implementation did."""
    import numpy as np
    from scipy.ndimage import find_objects, label

    if page_w <= 0 or page_h <= 0 or not rects:
        return []
    mask = np.zeros((page_h, page_w), dtype=bool)
    for left, top, right, bottom in rects:
        il, it = max(0, round(left)), max(0, round(top))
        ir, ib = min(page_w, round(right)), min(page_h, round(bottom))
        if ir <= il or ib <= it:
            continue
        mask[it:ib, il:ir] = True
    labeled, n = label(mask)
    if n == 0:
        return []
    return [
        (float(s[1].start), float(s[0].start), float(s[1].stop), float(s[0].stop))
        for s in find_objects(labeled)
        if s is not None
    ]


def test_component_coordinates_use_half_even_rounding() -> None:
    from chowder._native import ocr_target_components

    for start in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5):
        end = start + 4
        expected = (float(max(0, round(start))),) * 2 + (float(round(end)),) * 2
        assert ocr_target_components([(start, start, end, end)], 20, 20) == [expected]


def test_corner_touch_stays_two_components() -> None:
    """scipy's default structuring element is the 4-neighborhood, so rects meeting only at a CORNER
    are separate crops. An 8-connected labeling would silently merge them into one larger one."""
    from chowder._native import ocr_target_components

    rects = [(0.0, 0.0, 5.0, 5.0), (5.0, 5.0, 10.0, 10.0)]
    assert len(ocr_target_components(rects, 20, 20)) == 2
    assert ocr_target_components(rects, 20, 20) == _scipy_components(rects, 20, 20)


def test_nested_component_crops_do_not_duplicate_pixels() -> None:
    from chowder.pdf.stages.ocr_targeting import _merge_candidates_via_cc

    rects = [
        (0.0, 0.0, 10.0, 2.0),
        (0.0, 0.0, 2.0, 10.0),
        (0.0, 8.0, 10.0, 10.0),
        (5.0, 4.0, 7.0, 6.0),
    ]
    candidates = [(BBoxPx(rect), "uncovered_bitmap_rect") for rect in rects[:-1]]
    candidates.append((BBoxPx(rects[-1]), "picture"))
    targets = _merge_candidates_via_cc(candidates, page_w=20, page_h=20)
    assert [(target.bbox_px, target.reason) for target in targets] == [
        ((0.0, 0.0, 10.0, 10.0), "picture")
    ]


def test_edge_adjacent_rects_are_one_component() -> None:
    """Half-open pixel ranges mean `[0,5)` and `[5,10)` are 4-adjacent, not disjoint."""
    from chowder._native import ocr_target_components

    rects = [(0.0, 0.0, 5.0, 5.0), (5.0, 0.0, 10.0, 5.0)]
    assert len(ocr_target_components(rects, 20, 20)) == 1
    assert ocr_target_components(rects, 20, 20) == _scipy_components(rects, 20, 20)


def test_components_match_scipy_including_order() -> None:
    """Fuzz. ORDER matters as much as the boxes: `find_objects` returns one slice per label and
    scipy numbers labels by first appearance in raster scan, which is the order the targets are
    emitted in. A component's leftmost pixel need not be on its topmost row (an L-shaped union), so
    an implementation that sorts by `(min_row, min_col)` diverges here."""
    import random

    from chowder._native import ocr_target_components

    rng = random.Random(1234)
    for _ in range(200):
        page_w, page_h = rng.randint(1, 60), rng.randint(1, 60)
        rects = []
        for _ in range(rng.randint(0, 8)):
            left = rng.uniform(-5, page_w + 5)
            top = rng.uniform(-5, page_h + 5)
            rects.append((left, top, left + rng.uniform(0, 25), top + rng.uniform(0, 25)))
        reference = _scipy_components(rects, page_w, page_h)
        actual = ocr_target_components(rects, page_w, page_h)

        def overlap(a, b):
            return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

        assert not any(overlap(a, b) for i, a in enumerate(actual) for b in actual[i + 1 :])
        for left, top, right, bottom in reference:
            assert (
                sum(a <= left and b <= top and c >= right and d >= bottom for a, b, c, d in actual)
                == 1
            ), "every component must belong to exactly one crop"
        if not any(overlap(a, b) for i, a in enumerate(reference) for b in reference[i + 1 :]):
            assert actual == reference, "disjoint crops preserve scipy's label order"
