"""Semantic PDF-page previews in ``chowder.display()``."""

from __future__ import annotations

import base64
import re
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import pyarrow as pa
import pytest
from chowder._display import _documents as documents_module
from chowder._display import _images as images_module
from chowder._display._api import _render_table_html
from chowder.arrow.schema import PAGE_SCHEMA
from chowder.pdf import rendering as rendering_module
from chowder.pdf import visualization as visualization_module
from chowder.pdf.coords import PageCoords, pt_to_px
from chowder.pdf.rendering import _PdfDocumentRenderSession, _PdfPageRenderPlan
from chowder.pdf.types import BBoxPt, BBoxPx
from chowder.pdf.visualization import SemanticOverlay, annotate_semantic_blocks
from PIL import Image

_DATA = Path(__file__).parent / "data"
_ONE_PAGE_PDF = _DATA / "synthetic-text-one-page.pdf"
_MULTI_PAGE_PDF = _DATA / "synthetic-text-67-pages.pdf"
_CROPBOX_PDF = _DATA / "synthetic-cropbox-7-pages.pdf"
_BBOX = [72.0, 72.0, 306.0, 720.0]


def test_import_chowder_keeps_pdf_preview_stack_lazy() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import chowder; "
            "print(any(name in sys.modules for name in "
            "('PIL', 'pypdfium2', 'chowder.pdf.rendering', 'chowder.pdf.visualization')))",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert completed.stdout.strip() == "False"


def _block(
    *,
    kind: str = "text",
    has_ocr: bool = False,
    bbox: list[float] | None = None,
) -> dict[str, object]:
    return {
        "kind": kind,
        "content": "content",
        "bbox": _BBOX if bbox is None else bbox,
        "has_ocr": has_ocr,
        "repeated_boilerplate": False,
    }


def _page_table(
    source: str | Path,
    *,
    page_numbers: tuple[int, ...] = (1,),
    blocks: list[dict[str, object]] | None = None,
) -> pa.Table:
    page_blocks = [_block()] if blocks is None else blocks
    rows = [
        {
            "source": str(source),
            "page_number": page_number,
            "page_count": max(page_numbers),
            "content": "content",
            "blocks": page_blocks,
            "has_table": any(block["kind"] == "table" for block in page_blocks),
            "has_image": any(block["kind"] == "picture" for block in page_blocks),
            "has_ocr": any(block["has_ocr"] for block in page_blocks),
            "incomplete": False,
            "metadata": {
                "routing": "FAST",
                "error": None,
                "n_chars": 7,
                "elapsed_s": 0.01,
                "cached": False,
            },
        }
        for page_number in page_numbers
    ]
    return pa.Table.from_pylist(rows, schema=PAGE_SCHEMA)


def _source_cell(rendered: str) -> str:
    marker = '<td class="chowder-cell chowder-cell-document-source '
    return rendered.split(marker, 1)[1].split("</td>", 1)[0]


def _embedded_image(rendered: str) -> Image.Image:
    match = re.search(r'src="data:(image/(?:jpeg|png|webp));base64,([^"]+)"', rendered)
    assert match is not None
    image = Image.open(BytesIO(base64.b64decode(match.group(2))))
    image.load()
    return image


def _assert_full_page_matches_raster(plan: _PdfPageRenderPlan, image: Image.Image) -> None:
    coords = plan.coords
    left, top, right, bottom = pt_to_px(BBoxPt(coords.cropbox), coords)
    assert (left, top) == pytest.approx((0.0, 0.0), abs=1e-9)
    # Pdfium allocates with ceil(point_dimension * scale), while the coordinate transform remains
    # continuous. The far edge may therefore end within the raster's final sub-pixel column/row.
    assert 0.0 <= image.width - right < 1.0
    assert 0.0 <= image.height - bottom < 1.0


@pytest.mark.parametrize("backend", ["arrow", "batch", "pandas", "polars"])
@pytest.mark.parametrize("projected", [False, True])
def test_document_source_cell_places_annotated_page_below_path(
    backend: str, projected: bool
) -> None:
    table = _page_table(_ONE_PAGE_PDF)
    if projected:
        table = table.select(["source", "page_number", "blocks"])
    if backend == "arrow":
        value = table
    elif backend == "batch":
        value = table.to_batches()[0]
    elif backend == "pandas":
        value = table.to_pandas()
    else:
        polars = pytest.importorskip("polars")
        value = polars.from_arrow(table)

    rendered = _render_table_html(value)
    cell = _source_cell(rendered)
    image = _embedded_image(cell)

    path_position = cell.index(str(_ONE_PAGE_PDF))
    image_position = cell.index('<img class="chowder-image"')
    assert path_position < image_position
    assert "Page 1 of" not in cell
    assert "HYBRID" not in cell and "FAST" not in cell
    assert 'alt="Annotated PDF page image (' in cell
    assert image.width <= 1024 and image.height <= 768
    assert image.width > 512 or image.height > 384
    image_tag = re.search(
        r'<img class="chowder-image" [^>]*width="(\d+)" height="(\d+)" '
        r'style="max-width: (\d+)px; max-height: (\d+)px;"',
        cell,
    )
    assert image_tag is not None
    display_width, display_height, max_width, max_height = (
        int(value) for value in image_tag.groups()
    )
    expected_scale = min(1.0, 512 / image.width, 384 / image.height)
    assert (display_width, display_height) == (
        max(1, round(image.width * expected_scale)),
        max(1, round(image.height * expected_scale)),
    )
    assert (max_width, max_height) == (512, 384)
    assert 'style="max-width: 512px"' in cell
    assert 'loading="lazy" decoding="async"' in cell
    assert "data:image/jpeg;base64," not in cell
    assert image.width / display_width == pytest.approx(2.0, rel=0.01)
    assert image.height / display_height == pytest.approx(2.0, rel=0.01)


@pytest.mark.parametrize("backend", ["arrow", "batch", "pandas", "polars"])
def test_blank_document_page_still_gets_a_page_preview(backend: str) -> None:
    table = _page_table(_ONE_PAGE_PDF, blocks=[])
    if backend == "arrow":
        value = table
    elif backend == "batch":
        value = table.to_batches()[0]
    elif backend == "pandas":
        value = table.to_pandas()
    else:
        polars = pytest.importorskip("polars")
        value = polars.from_arrow(table)

    rendered = _render_table_html(value)

    assert '<td class="chowder-cell chowder-cell-document-source ' in rendered
    assert '<img class="chowder-image"' in _source_cell(rendered)


@pytest.mark.parametrize("backend", ["arrow", "batch", "pandas", "polars"])
def test_null_document_blocks_still_get_a_page_preview(backend: str) -> None:
    table = _page_table(_ONE_PAGE_PDF).set_column(
        PAGE_SCHEMA.get_field_index("blocks"),
        "blocks",
        pa.array([None], type=PAGE_SCHEMA.field("blocks").type),
    )
    if backend == "arrow":
        value = table
    elif backend == "batch":
        value = table.to_batches()[0]
    elif backend == "pandas":
        value = table.to_pandas()
    else:
        polars = pytest.importorskip("polars")
        value = polars.from_arrow(table)

    rendered = _render_table_html(value)

    assert '<img class="chowder-image"' in _source_cell(rendered)


def test_document_preview_rejects_a_page_above_its_specific_pixel_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_render(_page: object, _plan: _PdfPageRenderPlan) -> Image.Image:
        raise AssertionError("oversized PDF preview must be rejected before rendering")

    monkeypatch.setattr(rendering_module, "_render_open_page", forbidden_render)

    rendered = _render_table_html(
        _page_table(_ONE_PAGE_PDF),
        image_width=1024,
        image_height=768,
    )

    assert "exceeds the decoded pixel limit" in rendered


def test_document_previews_enforce_their_cumulative_pixel_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coords = PageCoords((0.0, 0.0, 1.0, 1.0), 72.0)

    def fixed_plan(
        _page: object,
        page_index: int,
        max_width: int,
        max_height: int,
    ) -> _PdfPageRenderPlan:
        assert max_width > 0 and max_height > 0
        return _PdfPageRenderPlan(page_index, 1.0, 1000, 1000, coords)

    def tiny_render(_page: object, _plan: _PdfPageRenderPlan) -> Image.Image:
        return Image.new("RGB", (1, 1), "white")

    monkeypatch.setattr(rendering_module, "_plan_open_page", fixed_plan)
    monkeypatch.setattr(rendering_module, "_render_open_page", tiny_render)

    rendered = _render_table_html(_page_table(_ONE_PAGE_PDF, page_numbers=(1,) * 17))

    assert rendered.count('<img class="chowder-image"') == 16
    assert "display decoded-image budget reached" in rendered


def test_document_columns_can_be_projected_in_a_different_order() -> None:
    table = _page_table(_ONE_PAGE_PDF).select(["blocks", "content", "source", "page_number"])

    rendered = _render_table_html(table)

    assert '<img class="chowder-image"' in _source_cell(rendered)


def test_document_overlay_uses_reading_order_and_crop_aware_point_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocks = [
        _block(kind="title", bbox=[72.0, 650.0, 400.0, 740.0]),
        _block(kind="table", has_ocr=True, bbox=[90.0, 100.0, 500.0, 600.0]),
    ]
    captured: list[SemanticOverlay] = []

    def record(image: Image.Image, overlays: list[SemanticOverlay]) -> Image.Image:
        captured.extend(overlays)
        return image

    monkeypatch.setattr(visualization_module, "annotate_semantic_blocks", record)

    _render_table_html(_page_table(_ONE_PAGE_PDF, blocks=blocks))

    with _PdfDocumentRenderSession(_ONE_PAGE_PDF) as session:
        plan = session.plan_page(0, max_width=1024, max_height=768)
    assert [(overlay.order, overlay.kind, overlay.source) for overlay in captured] == [
        (1, "title", None),
        (2, "table", None),
    ]
    expected = pt_to_px(BBoxPt(tuple(blocks[0]["bbox"])), plan.coords)  # type: ignore[arg-type]
    assert captured[0].bbox == expected


def test_document_overlay_inspects_only_a_bounded_number_of_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[SemanticOverlay] = []

    def record(image: Image.Image, overlays: list[SemanticOverlay]) -> Image.Image:
        captured.extend(overlays)
        return image

    monkeypatch.setattr(visualization_module, "annotate_semantic_blocks", record)
    blocks = [_block(kind="text") for _ in range(200)]

    _render_table_html(_page_table(_ONE_PAGE_PDF, blocks=blocks))

    assert len(captured) == documents_module._MAX_DOCUMENT_PREVIEW_BLOCKS
    assert captured[0].order == 1
    assert captured[-1].order == documents_module._MAX_DOCUMENT_PREVIEW_BLOCKS


def test_generic_source_columns_do_not_trigger_pdf_io(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(_self: object) -> None:
        raise AssertionError("generic source columns must not open a PDF")

    monkeypatch.setattr(rendering_module._PdfDocumentRenderSession, "__enter__", forbidden)
    table = pa.table(
        {
            "source": [str(_ONE_PAGE_PDF)],
            "page_number": [1],
            "blocks": [[1, 2, 3]],
        }
    )

    rendered = _render_table_html(table)

    assert '<td class="chowder-cell chowder-cell-document-source ' not in rendered
    assert str(_ONE_PAGE_PDF) in rendered


def test_unsupported_document_source_never_fetches_during_display(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(_self: object) -> None:
        raise AssertionError("display must not open remote document sources")

    monkeypatch.setattr(rendering_module._PdfDocumentRenderSession, "__enter__", forbidden)

    def no_block_inspection(_value: object) -> None:
        raise AssertionError("remote rows must not inspect page blocks for a preview")

    monkeypatch.setattr(documents_module, "_page_blocks", no_block_inspection)

    rendered = _render_table_html(_page_table("ftp://private-bucket/report.pdf"))

    assert "ftp://private-bucket/report.pdf" in rendered
    assert '<td class="chowder-cell chowder-cell-document-source ' not in rendered
    assert "data:image/" not in rendered


def test_missing_local_pdf_is_a_cell_local_preview_omission(tmp_path: Path) -> None:
    missing = tmp_path / "missing.pdf"

    rendered = _render_table_html(_page_table(missing))
    cell = _source_cell(rendered)

    assert str(missing) in cell
    assert "PDF page image omitted · local source unavailable" in cell


def test_corrupt_local_pdf_is_a_cell_local_preview_omission(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"not a PDF")

    cell = _source_cell(_render_table_html(_page_table(corrupt)))

    assert str(corrupt) in cell
    assert "PDF page image omitted · local source unavailable" in cell


def test_out_of_range_page_is_a_cell_local_preview_omission() -> None:
    rendered = _render_table_html(_page_table(_ONE_PAGE_PDF, page_numbers=(2,)))

    assert "PDF page image omitted · page unavailable" in _source_cell(rendered)


def test_unrepresentable_preview_dimension_stays_cell_local() -> None:
    rendered = _render_table_html(_page_table(_ONE_PAGE_PDF), image_width=10**400)

    assert "PDF page image omitted · page unavailable" in _source_cell(rendered)


def test_document_source_path_is_html_escaped(tmp_path: Path) -> None:
    source = tmp_path / "<report&>.pdf"
    source.write_bytes(_ONE_PAGE_PDF.read_bytes())

    cell = _source_cell(_render_table_html(_page_table(source)))

    assert "&lt;report&amp;&gt;.pdf" in cell
    assert "<report&>.pdf" not in cell


def test_document_source_path_preserves_whitespace(tmp_path: Path) -> None:
    source = tmp_path / "report  final.pdf"
    source.write_bytes(_ONE_PAGE_PDF.read_bytes())

    rendered = _render_table_html(_page_table(source))
    source_text_rule = rendered.split(
        ".chowder-cell-document-source .chowder-text {",
        1,
    )[1].split("}", 1)[0]

    assert "report  final.pdf" in _source_cell(rendered)
    assert "white-space: pre-wrap;" in source_text_rule


def test_document_source_path_never_expands_user_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_expanduser(_path: Path) -> Path:
        raise AssertionError("display source data must not expand user directories")

    monkeypatch.setattr(Path, "expanduser", forbidden_expanduser)

    rendered = _render_table_html(_page_table("~definitely-not-a-user/report.pdf"))

    assert "~definitely-not-a-user/report.pdf" in rendered
    assert '<td class="chowder-cell chowder-cell-document-source ' not in rendered


def test_pdf_render_runtime_failure_stays_cell_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failed_render(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("rendered frame exceeded plan")

    monkeypatch.setattr(_PdfDocumentRenderSession, "render_page_if_admitted", failed_render)

    cell = _source_cell(_render_table_html(_page_table(_ONE_PAGE_PDF)))

    assert str(_ONE_PAGE_PDF) in cell
    assert "PDF page image omitted · render failed" in cell


@pytest.mark.parametrize("error", [OSError("font failed"), MemoryError("allocation failed")])
def test_pdf_overlay_failure_stays_cell_local(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    def failed_annotation(_image: Image.Image, _overlays: list[SemanticOverlay]) -> None:
        raise error

    monkeypatch.setattr(visualization_module, "annotate_semantic_blocks", failed_annotation)

    cell = _source_cell(_render_table_html(_page_table(_ONE_PAGE_PDF)))

    assert str(_ONE_PAGE_PDF) in cell
    assert "PDF page image omitted · annotation failed" in cell


def test_oversized_python_source_is_rejected_before_encoding() -> None:
    class EncodingForbidden(str):
        def encode(self, *_args: object, **_kwargs: object) -> bytes:
            raise AssertionError("oversized source must not be encoded")

    source = EncodingForbidden("x" * (documents_module._MAX_PDF_SOURCE_PATH_BYTES + 1))

    assert documents_module._source_text(source) is None


def test_invalid_arrow_classifier_text_is_rejected() -> None:
    offsets = pa.py_buffer(
        (0).to_bytes(4, "little", signed=True) + (1).to_bytes(4, "little", signed=True)
    )
    invalid = pa.Array.from_buffers(pa.string(), 1, [None, offsets, pa.py_buffer(b"\xff")])

    assert documents_module._arrow_block_classifier_text(invalid[0]) is None


def test_overflowing_pandas_bbox_is_skipped() -> None:
    table = _page_table(_ONE_PAGE_PDF).to_pandas()
    table.at[0, "blocks"] = [_block(bbox=[10**10_000, 0.0, 1.0, 2.0])]

    rendered = _render_table_html(table)

    assert '<img class="chowder-image"' in _source_cell(rendered)


def test_document_is_opened_once_for_multiple_visible_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opens = 0
    real_enter = rendering_module._PdfDocumentRenderSession.__enter__

    def recording_enter(
        session: rendering_module._PdfDocumentRenderSession,
    ) -> rendering_module._PdfDocumentRenderSession:
        nonlocal opens
        opens += 1
        return real_enter(session)

    monkeypatch.setattr(rendering_module._PdfDocumentRenderSession, "__enter__", recording_enter)

    rendered = _render_table_html(
        _page_table(_MULTI_PAGE_PDF, page_numbers=(1, 2)),
        max_rows=2,
    )

    assert opens == 1
    assert rendered.count('<td class="chowder-cell chowder-cell-document-source ') == 2
    assert rendered.count('<img class="chowder-image"') == 2


def test_row_limit_precedes_pdf_rendering(monkeypatch: pytest.MonkeyPatch) -> None:
    rendered_pages = 0
    real_render = rendering_module._render_open_page

    def recording_render(
        page: object,
        plan: _PdfPageRenderPlan,
    ) -> Image.Image:
        nonlocal rendered_pages
        rendered_pages += 1
        return real_render(page, plan)

    monkeypatch.setattr(rendering_module, "_render_open_page", recording_render)

    rendered = _render_table_html(
        _page_table(_MULTI_PAGE_PDF, page_numbers=(1, 2)),
        max_rows=1,
    )

    assert rendered_pages == 1
    assert "Showing 1 of 2 rows" in rendered


def test_pdf_raster_budget_is_reserved_before_rendering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(images_module, "_MAX_TOTAL_DECODE_WORK_PIXELS", 1)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("inadmissible PDF raster must not be rendered")

    monkeypatch.setattr(rendering_module, "_render_open_page", forbidden)

    rendered = _render_table_html(_page_table(_ONE_PAGE_PDF))

    assert "PDF page image omitted · display decoded-image budget reached" in rendered


def test_pdf_pixel_budget_is_independent_of_generic_image_usage() -> None:
    context = documents_module._RenderContext(256, 192)
    context.decoded_image_pixels = documents_module._MAX_TOTAL_PDF_PREVIEW_PIXELS
    plan = _PdfPageRenderPlan(
        page_index=0,
        scale=1.0,
        width=100,
        height=100,
        coords=PageCoords((0.0, 0.0, 100.0, 100.0), 72.0),
    )

    omission = documents_module._reserve_pdf_raster_work(plan, context=context)

    assert omission is None
    assert context.pdf_preview_pixels == 10_000


def test_pdf_document_session_closes_after_table_render(monkeypatch: pytest.MonkeyPatch) -> None:
    closes = 0
    real_close = rendering_module._PdfDocumentRenderSession.close

    def recording_close(session: rendering_module._PdfDocumentRenderSession) -> None:
        nonlocal closes
        closes += 1
        real_close(session)

    monkeypatch.setattr(rendering_module._PdfDocumentRenderSession, "close", recording_close)

    _render_table_html(_page_table(_ONE_PAGE_PDF))

    assert closes == 1


def test_pdf_document_session_lru_bounds_open_documents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = [tmp_path / f"document-{index}.pdf" for index in range(5)]
    source_bytes = _ONE_PAGE_PDF.read_bytes()
    for path in paths:
        path.write_bytes(source_bytes)

    active = 0
    peak = 0
    real_enter = rendering_module._PdfDocumentRenderSession.__enter__
    real_close = rendering_module._PdfDocumentRenderSession.close

    def recording_enter(
        session: rendering_module._PdfDocumentRenderSession,
    ) -> rendering_module._PdfDocumentRenderSession:
        nonlocal active, peak
        entered = real_enter(session)
        active += 1
        peak = max(peak, active)
        return entered

    def recording_close(session: rendering_module._PdfDocumentRenderSession) -> None:
        nonlocal active
        if session._document is not None:  # type: ignore[attr-defined]
            active -= 1
        real_close(session)

    monkeypatch.setattr(rendering_module._PdfDocumentRenderSession, "__enter__", recording_enter)
    monkeypatch.setattr(rendering_module._PdfDocumentRenderSession, "close", recording_close)
    table = pa.concat_tables([_page_table(path) for path in paths])

    _render_table_html(table)

    # A replacement is opened successfully before committing eviction of a cached document.
    assert peak == documents_module._MAX_OPEN_DOCUMENTS + 1
    assert active == 0


def test_projecting_blocks_out_of_visible_slice_preserves_column_limit_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(_self: object) -> None:
        raise AssertionError("hidden semantic dependencies must not be inspected")

    monkeypatch.setattr(rendering_module._PdfDocumentRenderSession, "__enter__", forbidden)

    rendered = _render_table_html(_page_table(_ONE_PAGE_PDF), max_columns=2)

    assert '<td class="chowder-cell chowder-cell-document-source ' not in rendered
    assert "Showing 2 of 10 columns" in rendered


def test_semantic_overlay_clips_boxes_and_skips_invalid_geometry() -> None:
    image = Image.new("RGB", (100, 80), "white")
    overlays = [
        SemanticOverlay(1, "table", "table_grid", BBoxPx((-20.0, -10.0, 80.0, 70.0))),
        SemanticOverlay(2, "text", "text_extract", BBoxPx((1.0, 1.0, float("nan"), 2.0))),
        SemanticOverlay(3, "text", "text_extract", BBoxPx((20.0, 20.0, 20.0, 40.0))),
    ]

    returned = annotate_semantic_blocks(image, overlays)

    assert returned is image
    assert any(
        image.getpixel((x, y)) == (220, 20, 60)
        for y in range(image.height)
        for x in range(image.width)
    )


def test_semantic_overlay_uses_compact_label_font(monkeypatch: pytest.MonkeyPatch) -> None:
    requested_sizes: list[int] = []
    real_overlay_font = visualization_module.overlay_font

    def record_size(size: int):
        requested_sizes.append(size)
        return real_overlay_font(size)

    monkeypatch.setattr(visualization_module, "overlay_font", record_size)

    annotate_semantic_blocks(
        Image.new("RGB", (296, 384), "white"),
        [SemanticOverlay(1, "text", "text_extract", BBoxPx((10.0, 10.0, 200.0, 80.0)))],
    )

    assert requested_sizes == [8]


def test_semantic_overlay_uses_solid_borders_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[str] = []

    def record_border(
        _draw: object,
        _bbox: object,
        _color: tuple[int, int, int],
        *,
        style: str,
        width: int,
    ) -> None:
        assert width >= 1
        observed.append(style)

    monkeypatch.setattr(visualization_module, "_draw_overlay_border", record_border)
    annotate_semantic_blocks(
        Image.new("RGB", (100, 80), "white"),
        [SemanticOverlay(1, "table", "table_grid", BBoxPx((5.0, 5.0, 90.0, 70.0)))],
    )

    assert observed == ["solid"]


def test_semantic_overlay_accepts_diagnostic_width_and_default_color(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[tuple[int, int, int], str, int]] = []

    def record_border(
        _draw: object,
        _bbox: object,
        color: tuple[int, int, int],
        *,
        style: str,
        width: int,
    ) -> None:
        observed.append((color, style, width))

    monkeypatch.setattr(visualization_module, "_draw_overlay_border", record_border)
    annotate_semantic_blocks(
        Image.new("RGB", (100, 80), "white"),
        [SemanticOverlay(1, "unknown", "table_grid", BBoxPx((5.0, 5.0, 90.0, 70.0)))],
        border_widths={"table_grid": 4},
        source_border_styles={"table_grid": "double"},
        default_color=(200, 200, 200),
    )

    assert observed == [((200, 200, 200), "double", 4)]


def test_pdf_render_plan_matches_the_bounded_output_frame() -> None:
    with _PdfDocumentRenderSession(_ONE_PAGE_PDF) as session:
        plan = session.plan_page(0, max_width=512, max_height=384)
        image = session.render_page(plan)

    assert image.size == (plan.width, plan.height)
    assert image.width <= 512 and image.height <= 384
    full_page = BBoxPt(plan.coords.cropbox)
    assert pt_to_px(full_page, plan.coords) == pytest.approx(
        BBoxPx(
            (
                0.0,
                0.0,
                plan.coords.rendered_w_pt * plan.scale,
                plan.coords.rendered_h_pt * plan.scale,
            )
        )
    )


def test_pdf_render_uses_rgb_bitmap_and_limited_image_cache() -> None:
    render_options: dict[str, object] = {}

    class FakeBitmap:
        def to_pil(self) -> Image.Image:
            return Image.new("RGB", (2, 3), "white")

        def close(self) -> None:
            return None

    class FakePage:
        def render(self, **options: object) -> FakeBitmap:
            render_options.update(options)
            return FakeBitmap()

        def close(self) -> None:
            return None

    class FakeDocument:
        def __getitem__(self, _page_index: int) -> FakePage:
            return FakePage()

    session = _PdfDocumentRenderSession("unused.pdf")
    session._document = FakeDocument()
    plan = _PdfPageRenderPlan(
        page_index=0,
        scale=1.0,
        width=2,
        height=3,
        coords=PageCoords((0.0, 0.0, 2.0, 3.0), 72.0),
    )

    image = session.render_page(plan)

    assert image.size == (2, 3)
    assert render_options == {
        "scale": 1.0,
        "rev_byteorder": True,
        "limit_image_cache": True,
    }


def test_rejected_pdf_render_frame_is_closed() -> None:
    class OversizedImage:
        width = 3
        height = 4
        closed = False

        def close(self) -> None:
            self.closed = True

    image = OversizedImage()
    plan = _PdfPageRenderPlan(
        page_index=0,
        scale=1.0,
        width=2,
        height=4,
        coords=PageCoords((0.0, 0.0, 2.0, 4.0), 72.0),
    )

    with pytest.raises(RuntimeError, match="exceeded its admitted frame"):
        rendering_module._accept_rendered_frame(image, plan)  # type: ignore[arg-type]

    assert image.closed


def test_pdf_plan_and_admitted_render_share_one_page_load() -> None:
    events: list[str] = []

    class FakeBitmap:
        def to_pil(self) -> Image.Image:
            return Image.new("RGB", (200, 100), "white")

        def close(self) -> None:
            events.append("bitmap-close")

    class FakePage:
        def get_size(self) -> tuple[float, float]:
            return 200.0, 100.0

        def get_cropbox(self, *, fallback_ok: bool) -> tuple[float, float, float, float]:
            assert fallback_ok
            return 0.0, 0.0, 200.0, 100.0

        def get_rotation(self) -> int:
            return 0

        def render(self, **_options: object) -> FakeBitmap:
            assert events == ["load", "admit"]
            events.append("render")
            return FakeBitmap()

        def close(self) -> None:
            events.append("page-close")

    class FakeDocument:
        def __len__(self) -> int:
            return 1

        def __getitem__(self, page_index: int) -> FakePage:
            assert page_index == 0
            events.append("load")
            return FakePage()

    session = _PdfDocumentRenderSession("unused.pdf")
    session._document = FakeDocument()

    plan, image, omission = session.render_page_if_admitted(
        0,
        max_width=200,
        max_height=100,
        admit=lambda _plan: events.append("admit") or None,
    )

    assert omission is None
    assert image is not None
    assert image.size == (plan.width, plan.height) == (200, 100)
    assert events == ["load", "admit", "render", "bitmap-close", "page-close"]


def test_pdf_render_plan_uses_inset_cropbox_as_overlay_origin() -> None:
    with _PdfDocumentRenderSession(_CROPBOX_PDF) as session:
        plan = session.plan_page(0, max_width=512, max_height=384)
        image = session.render_page(plan)

    assert plan.coords.cropbox == pytest.approx((30.0, 30.0, 597.0, 804.0))
    _assert_full_page_matches_raster(plan, image)


def test_pdf_render_plan_and_overlay_frame_follow_page_rotation(tmp_path: Path) -> None:
    from tests.pdf.test_page_rotation import _LINES, _sideways_rotated_pdf

    source = tmp_path / "rotated.pdf"
    source.write_bytes(_sideways_rotated_pdf(_LINES))

    with _PdfDocumentRenderSession(source) as session:
        plan = session.plan_page(0, max_width=512, max_height=384)
        image = session.render_page(plan)

    assert plan.coords.rotation == 90
    assert image.width > image.height
    _assert_full_page_matches_raster(plan, image)
