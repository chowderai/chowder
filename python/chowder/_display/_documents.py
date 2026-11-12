"""Bounded row-aware previews for materialized Chowder document-page rows."""

from __future__ import annotations

import operator
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chowder._display._cells import _render_cell
from chowder._display._core import (
    _SURROGATE_CODE_POINTS,
    _ArrowCell,
    _RenderContext,
    _RenderedCell,
    _TableData,
)
from chowder._display._document_sources import _DocumentSourceBudget, _PreviewSourceLimit
from chowder._display._images import (
    _encode_raster_preview,
    _image_omitted,
    _RasterImage,
    _render_image,
    _reserve_raster_work,
)
from chowder._display._structured import _arrow_string_source_prefix

if TYPE_CHECKING:
    from chowder.pdf.rendering import _PdfDocumentRenderSession, _PdfPageRenderPlan
    from chowder.pdf.types import BBoxPt

_DOCUMENT_FIELDS = ("source", "page_number", "blocks")
_MAX_PDF_SOURCE_PATH_BYTES = 16 * 1024
_MAX_BLOCK_CLASSIFIER_BYTES = 128
_MAX_DOCUMENT_PREVIEW_BLOCKS = 128
_MAX_OPEN_DOCUMENTS = 4
_MAX_PDF_PREVIEW_PIXELS = 4_000_000
_MAX_TOTAL_PDF_PREVIEW_PIXELS = 16_000_000
_MAX_PREFERRED_LOSSLESS_PDF_BYTES = 256 * 1024
_PDF_PREVIEW_DISPLAY_SCALE = 2
_PDF_PREVIEW_RASTER_SCALE = 2


@dataclass(frozen=True, slots=True)
class _DocumentPageColumns:
    source: int
    page_number: int
    blocks: int


@dataclass(frozen=True, slots=True)
class _PageBlock:
    order: int
    kind: str
    bbox: BBoxPt


def _header_index(headers: tuple[str, ...], name: str) -> int | None:
    indices = [index for index, header in enumerate(headers) if header == name]
    return indices[0] if len(indices) == 1 else None


def _arrow_string_type(pa: Any, data_type: Any) -> bool:
    return bool(
        pa.types.is_string(data_type)
        or pa.types.is_large_string(data_type)
        or getattr(pa.types, "is_string_view", lambda _value: False)(data_type)
    )


def _semantic_arrow_type(pa: Any, actual: Any, canonical: Any) -> bool:
    """Compare a materialized type with Chowder's canonical type.

    Polars may widen Arrow utf8/list containers without changing their semantics. Everything else,
    including struct field order and fixed-size bbox length, must match the public page schema.
    """
    if _arrow_string_type(pa, canonical):
        return _arrow_string_type(pa, actual)
    if pa.types.is_list(canonical):
        return bool(
            (pa.types.is_list(actual) or pa.types.is_large_list(actual))
            and _semantic_arrow_type(pa, actual.value_type, canonical.value_type)
        )
    if pa.types.is_fixed_size_list(canonical):
        return bool(
            pa.types.is_fixed_size_list(actual)
            and actual.list_size == canonical.list_size
            and _semantic_arrow_type(pa, actual.value_type, canonical.value_type)
        )
    if pa.types.is_struct(canonical):
        if not pa.types.is_struct(actual) or len(actual) != len(canonical):
            return False
        return all(
            actual_field.name == canonical_field.name
            and _semantic_arrow_type(pa, actual_field.type, canonical_field.type)
            for actual_field, canonical_field in zip(actual, canonical, strict=True)
        )
    return bool(actual.equals(canonical))


def _arrow_document_shape(row: tuple[Any, ...], columns: _DocumentPageColumns) -> bool:
    import pyarrow as pa

    from chowder.arrow.schema import PAGE_SCHEMA

    source = row[columns.source]
    page_number = row[columns.page_number]
    blocks = row[columns.blocks]
    if not all(isinstance(value, _ArrowCell) for value in (source, page_number, blocks)):
        return False
    return bool(
        _semantic_arrow_type(pa, source.scalar.type, PAGE_SCHEMA.field("source").type)
        and _semantic_arrow_type(
            pa,
            page_number.scalar.type,
            PAGE_SCHEMA.field("page_number").type,
        )
        and _semantic_arrow_type(pa, blocks.scalar.type, PAGE_SCHEMA.field("blocks").type)
    )


def _python_block_shape(value: Any) -> bool:
    if value is None or isinstance(value, (str, bytes, bytearray, Mapping)):
        return False
    try:
        count = len(value)
    except TypeError:
        return False
    if count == 0:
        return False
    try:
        block = value[0]
    except (IndexError, KeyError, TypeError):
        return False
    from chowder.arrow.schema import BLOCK_TYPE

    return (
        isinstance(block, Mapping)
        and len(block) == len(BLOCK_TYPE)
        and all(field.name in block for field in BLOCK_TYPE)
    )


def _python_page_number(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        page_number = operator.index(value)
    except TypeError:
        return None
    return page_number if page_number > 0 else None


def _document_page_columns(table: _TableData) -> _DocumentPageColumns | None:
    """Recognize the exact multi-column document-page shape, never a lone column name."""
    indices = [_header_index(table.headers, name) for name in _DOCUMENT_FIELDS]
    if any(index is None for index in indices):
        return None
    source, page_number, blocks = (int(index) for index in indices if index is not None)
    columns = _DocumentPageColumns(source, page_number, blocks)
    if not table.rows:
        return None
    # Arrow and Polars guarantee one stable column type across the slice.
    if _arrow_document_shape(table.rows[0], columns):
        return columns

    # Pandas lacks Arrow metadata, so require one complete non-empty block mapping.
    for row in table.rows:
        source_value = row[source]
        page_value = row[page_number]
        if (
            isinstance(source_value, str)
            and _python_page_number(page_value) is not None
            and _python_block_shape(row[blocks])
        ):
            return columns
    # Recognize all-empty Pandas pages only through the complete canonical page schema.
    from chowder.arrow.schema import PAGE_COLUMN_NAMES

    if tuple(table.headers) == PAGE_COLUMN_NAMES and all(
        isinstance(row[source], str) and _python_page_number(row[page_number]) is not None
        for row in table.rows
    ):
        return columns
    return None


def _source_text(value: Any) -> str | None:
    if isinstance(value, _ArrowCell):
        scalar = value.scalar
        if not scalar.is_valid:
            return None
        source_text, copied, total = _arrow_string_source_prefix(
            scalar,
            _MAX_PDF_SOURCE_PATH_BYTES + 1,
        )
        if copied != total or total > _MAX_PDF_SOURCE_PATH_BYTES:
            return None
        if _SURROGATE_CODE_POINTS.search(source_text) is not None:
            return None
        return source_text
    if not isinstance(value, str):
        return None
    # Reject oversized paths before allocating their UTF-8 encoding.
    if len(value) > _MAX_PDF_SOURCE_PATH_BYTES:
        return None
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return value if len(encoded) <= _MAX_PDF_SOURCE_PATH_BYTES else None


def _page_index(value: Any) -> int | None:
    if isinstance(value, _ArrowCell):
        scalar = value.scalar
        if not scalar.is_valid:
            return None
        page_number = int(scalar.as_py())
    else:
        normalized = _python_page_number(value)
        if normalized is None:
            return None
        page_number = normalized
    return page_number - 1 if page_number > 0 else None


def _bbox_from_values(values: Any, *, arrow: bool) -> BBoxPt | None:
    from chowder.pdf.types import BBoxPt

    try:
        if len(values) != 4:
            return None
        components = [
            float(values[index].as_py() if arrow else values[index]) for index in range(4)
        ]
    except (IndexError, OverflowError, TypeError, ValueError):
        return None
    return BBoxPt((components[0], components[1], components[2], components[3]))


def _arrow_bbox(value: Any) -> BBoxPt | None:
    return _bbox_from_values(value.values, arrow=True) if value.is_valid else None


def _python_bbox(value: Any) -> BBoxPt | None:
    return _bbox_from_values(value, arrow=False)


def _arrow_block_classifier_text(value: Any) -> str | None:
    """Read one bounded Arrow block kind without copying the complete string."""
    if not value.is_valid:
        return None
    rendered, copied, total = _arrow_string_source_prefix(
        value,
        _MAX_BLOCK_CLASSIFIER_BYTES + 1,
    )
    if (
        copied != total
        or total > _MAX_BLOCK_CLASSIFIER_BYTES
        or _SURROGATE_CODE_POINTS.search(rendered) is not None
    ):
        return None
    return rendered


def _python_block_classifier_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    prefix = value[: _MAX_BLOCK_CLASSIFIER_BYTES + 1]
    try:
        size = len(prefix.encode("utf-8"))
    except UnicodeEncodeError:
        return None
    return value if len(value) == len(prefix) and size <= _MAX_BLOCK_CLASSIFIER_BYTES else None


def _arrow_page_blocks(value: _ArrowCell) -> list[_PageBlock] | None:
    scalar = value.scalar
    # The table-level Arrow recognizer has already proved this stable column type against the
    # canonical PAGE_SCHEMA. Keep only row-local validity and bounded-value checks here.
    if not scalar.is_valid:
        return []
    values = scalar.values
    blocks: list[_PageBlock] = []
    for index in range(min(len(values), _MAX_DOCUMENT_PREVIEW_BLOCKS)):
        block = values[index]
        if not block.is_valid:
            continue
        kind_value = block["kind"]
        bbox = _arrow_bbox(block["bbox"])
        kind = _arrow_block_classifier_text(kind_value)
        if bbox is None or kind is None:
            continue
        blocks.append(
            _PageBlock(
                order=index + 1,
                kind=kind,
                bbox=bbox,
            )
        )
    return blocks


def _python_page_blocks(value: Any) -> list[_PageBlock] | None:
    if value is None:
        return []
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        return None
    try:
        count = len(value)
    except TypeError:
        return None
    blocks: list[_PageBlock] = []
    for index in range(min(count, _MAX_DOCUMENT_PREVIEW_BLOCKS)):
        try:
            block = value[index]
        except (IndexError, KeyError, TypeError):
            return None
        if not isinstance(block, Mapping):
            return None
        kind = _python_block_classifier_text(block.get("kind"))
        bbox = _python_bbox(block.get("bbox"))
        if kind is None or bbox is None:
            continue
        blocks.append(_PageBlock(index + 1, kind, bbox))
    return blocks


def _page_blocks(value: Any) -> list[_PageBlock] | None:
    if isinstance(value, _ArrowCell):
        return _arrow_page_blocks(value)
    return _python_page_blocks(value)


def _local_pdf_path(source: str) -> Path | None:
    if "\x00" in source or "://" in source or source.startswith("~"):
        return None
    # Chowder-produced source values do not need display-time user-directory expansion. Reject a
    # data-supplied ``~`` prefix before pypdfium2 can expand it internally.
    path = Path(source)
    if path.suffix.lower() != ".pdf":
        return None
    return path


def _remote_pdf_source(source: str) -> bool:
    if "\x00" in source or "://" not in source or not source.lower().endswith(".pdf"):
        return False
    from chowder.engine._backends import _is_remote_doc_glob

    return _is_remote_doc_glob(source)


def _preview_unavailable(reason: str) -> _RenderedCell:
    return _image_omitted("PDF page", reason)


def _reserve_pdf_raster_work(
    plan: _PdfPageRenderPlan,
    *,
    context: _RenderContext,
) -> str | None:
    pixels = plan.width * plan.height
    omission = _reserve_raster_work(
        plan.width,
        plan.height,
        pixels * 3,
        context=context,
        max_pixels=_MAX_PDF_PREVIEW_PIXELS,
        max_total_pixels=_MAX_TOTAL_PDF_PREVIEW_PIXELS,
        current_total_pixels=context.pdf_preview_pixels,
    )
    if omission is None:
        context.pdf_preview_pixels += pixels
    return omission


class _DocumentPreviewRenderer:
    """Per-display bounded PDF session cache and source-cell renderer."""

    def __init__(self, context: _RenderContext) -> None:
        self._context = context
        self._sessions: OrderedDict[str, _PdfDocumentRenderSession] = OrderedDict()
        self._failed_paths: dict[str, str] = {}
        self._source_budget = _DocumentSourceBudget()

    def __enter__(self) -> _DocumentPreviewRenderer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        while self._sessions:
            _key, session = self._sessions.popitem(last=False)
            session.close()

    def _session(self, key: str, *, remote: bool) -> _PdfDocumentRenderSession | None:
        from pypdfium2._helpers.misc import PdfiumError

        from chowder._cancel import QueryCancelledError
        from chowder.pdf.rendering import _PdfDocumentRenderSession

        existing = self._sessions.pop(key, None)
        if existing is not None:
            self._sessions[key] = existing
            return existing
        if key in self._failed_paths:
            return None
        session = None
        try:
            payload = self._source_budget.read(key) if remote else key
            session = _PdfDocumentRenderSession(payload)
            session.__enter__()
        except QueryCancelledError:
            raise
        except _PreviewSourceLimit as error:
            self._failed_paths[key] = str(error)
            return None
        except (OSError, PdfiumError, RuntimeError, ValueError):
            if session is not None:
                session.close()
            self._failed_paths[key] = (
                "remote source unavailable" if remote else "local source unavailable"
            )
            return None
        # Open the replacement before evicting a usable document. Failed acquisition/admission
        # or PDF opening must not force later rows to fetch a cached source again.
        if len(self._sessions) >= _MAX_OPEN_DOCUMENTS:
            _old_key, old_session = self._sessions.popitem(last=False)
            old_session.close()
        self._sessions[key] = session
        return session

    def render_source_cell(
        self,
        source_value: Any,
        page_number_value: Any,
        blocks_value: Any,
    ) -> _RenderedCell:
        path_cell = _render_cell(source_value, context=self._context)
        source = _source_text(source_value)
        page_index = _page_index(page_number_value)
        path = _local_pdf_path(source) if source is not None else None
        remote = source is not None and _remote_pdf_source(source)
        if (path is None and not remote) or page_index is None or source is None:
            return path_cell
        blocks = _page_blocks(blocks_value)
        if blocks is None:
            return path_cell

        key = source if remote else str(path)
        session = self._session(key, remote=remote)
        if session is None:
            preview = _preview_unavailable(self._failed_paths[key])
            return self._combine(path_cell, preview)

        from pypdfium2._helpers.misc import PdfiumError

        from chowder.pdf.coords import pt_to_px
        from chowder.pdf.visualization import SemanticOverlay, annotate_semantic_blocks

        display_size = (
            self._context.image_width * _PDF_PREVIEW_DISPLAY_SCALE,
            self._context.image_height * _PDF_PREVIEW_DISPLAY_SCALE,
        )
        try:
            plan, image, work_omission = session.render_page_if_admitted(
                page_index,
                max_width=display_size[0] * _PDF_PREVIEW_RASTER_SCALE,
                max_height=display_size[1] * _PDF_PREVIEW_RASTER_SCALE,
                admit=lambda candidate: _reserve_pdf_raster_work(
                    candidate,
                    context=self._context,
                ),
            )
        except (IndexError, ValueError):
            preview = _preview_unavailable("page unavailable")
            return self._combine(path_cell, preview)
        except (OSError, PdfiumError, RuntimeError):
            preview = _preview_unavailable("render failed")
            return self._combine(path_cell, preview)
        if work_omission is not None:
            return self._combine(path_cell, _preview_unavailable(work_omission))
        if image is None:  # Defensive narrowing for a future render-session implementation.
            return self._combine(path_cell, _preview_unavailable("render failed"))

        try:
            overlays = [
                SemanticOverlay(
                    block.order,
                    block.kind,
                    # The public schema carries no provenance label; the notebook overlay does
                    # not style by one either.
                    None,
                    pt_to_px(block.bbox, plan.coords),
                )
                for block in blocks
            ]
            annotate_semantic_blocks(image, overlays)
        except (
            MemoryError,
            OSError,
            OverflowError,
            RuntimeError,
            TypeError,
            UnicodeError,
            ValueError,
        ):
            image.close()
            preview = _preview_unavailable("annotation failed")
            return self._combine(path_cell, preview)
        raster = _RasterImage(
            "image/png",
            "Annotated PDF page",
            image.width,
            image.height,
            image.width,
            image.height,
            False,
        )
        prepared = _encode_raster_preview(
            image,
            raster,
            (("WEBP", "image/webp"), ("JPEG", "image/jpeg")),
            lossless_webp=True,
            prefer_first_below_bytes=_MAX_PREFERRED_LOSSLESS_PDF_BYTES,
        )
        if prepared.payload is None:
            prepared = _encode_raster_preview(
                image,
                raster,
                (("PNG", "image/png"),),
            )
        return self._combine(
            path_cell,
            _render_image(
                prepared,
                context=self._context,
                display_size=display_size,
            ),
        )

    def _combine(self, path: _RenderedCell, preview: _RenderedCell) -> _RenderedCell:
        return _RenderedCell(
            "chowder-cell-document-source",
            '<div class="chowder-document-source" '
            f'style="max-width: '
            f'{self._context.image_width * _PDF_PREVIEW_DISPLAY_SCALE}px">'
            f'<div class="chowder-document-source-path">{path.content}</div>'
            f'<div class="chowder-document-source-preview">{preview.content}</div>'
            "</div>",
            "compact",
        )
