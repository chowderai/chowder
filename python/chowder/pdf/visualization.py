"""Shared static visualization of Chowder semantic blocks on a rendered PDF page."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from PIL import ImageDraw, ImageFont
from PIL.Image import Image as PILImage

from chowder.pdf.types import BBoxPx


@dataclass(frozen=True, slots=True)
class SemanticOverlay:
    """One reading-ordered semantic region in rendered page-pixel coordinates."""

    order: int
    kind: str
    source: str | None
    bbox: BBoxPx
    label: str | None = None


_KIND_COLORS: dict[str, tuple[int, int, int]] = {
    "text": (30, 144, 255),
    "title": (0, 100, 0),
    "section_header": (34, 139, 34),
    "list_item": (0, 191, 255),
    "caption": (255, 140, 0),
    "footnote": (148, 0, 211),
    "page_header": (169, 169, 169),
    "page_footer": (128, 128, 128),
    "picture": (255, 215, 0),
    "table": (220, 20, 60),
    "document_index": (138, 43, 226),
    "code": (139, 69, 19),
    "formula": (255, 20, 147),
    "key_value_region": (255, 69, 0),
    "form": (75, 0, 130),
    "checkbox_selected": (0, 128, 0),
    "checkbox_unselected": (128, 0, 0),
}
_DEFAULT_COLOR = (90, 90, 90)
BorderStyle = Literal["solid", "dashed", "double", "dotted"]
PROVENANCE_BORDER_STYLES: dict[str, BorderStyle] = {
    "text_extract": "solid",
    "ocr": "dashed",
    "table_grid": "double",
    "mixed": "solid",
    "none": "dotted",
}


def color_for_kind(
    kind: str,
    *,
    default: tuple[int, int, int] = _DEFAULT_COLOR,
) -> tuple[int, int, int]:
    """Stable overlay color for one public block kind."""
    return _KIND_COLORS.get(kind, default)


@lru_cache(maxsize=8)
def overlay_font(size: int):  # type: ignore[no-untyped-def]
    """Return the shared cached overlay font for diagnostic legends and annotations."""
    for path in (
        Path("/System/Library/Fonts/Helvetica.ttc"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_segmented_rect(
    draw: ImageDraw.ImageDraw,
    bbox: tuple[float, float, float, float],
    color: tuple[int, int, int],
    *,
    width: int,
    segment: int,
    gap: int,
) -> None:
    left, top, right, bottom = bbox
    x = left
    while x < right:
        end = min(x + segment, right)
        draw.line([(x, top), (end, top)], fill=color, width=width)
        draw.line([(x, bottom), (end, bottom)], fill=color, width=width)
        x = end + gap
    y = top
    while y < bottom:
        end = min(y + segment, bottom)
        draw.line([(left, y), (left, end)], fill=color, width=width)
        draw.line([(right, y), (right, end)], fill=color, width=width)
        y = end + gap


def _draw_overlay_border(
    draw: ImageDraw.ImageDraw,
    bbox: tuple[float, float, float, float],
    color: tuple[int, int, int],
    *,
    style: BorderStyle,
    width: int,
) -> None:
    if style == "dashed":
        _draw_segmented_rect(draw, bbox, color, width=width, segment=10, gap=8)
    elif style == "dotted":
        _draw_segmented_rect(draw, bbox, color, width=width, segment=2, gap=5)
    elif style == "double":
        draw.rectangle(bbox, outline=color, width=width)
        left, top, right, bottom = bbox
        inset = max(2, width + 1)
        if right - left > inset * 2 and bottom - top > inset * 2:
            draw.rectangle(
                (left + inset, top + inset, right - inset, bottom - inset),
                outline=color,
                width=1,
            )
    else:
        draw.rectangle(bbox, outline=color, width=width)


def _clipped_bbox(
    bbox: BBoxPx,
    image: PILImage,
) -> tuple[float, float, float, float] | None:
    values = tuple(float(value) for value in bbox)
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        return None
    left, top, right, bottom = values
    left = min(float(image.width - 1), max(0.0, left))
    right = min(float(image.width - 1), max(0.0, right))
    top = min(float(image.height - 1), max(0.0, top))
    bottom = min(float(image.height - 1), max(0.0, bottom))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def annotate_semantic_blocks(
    image: PILImage,
    blocks: list[SemanticOverlay],
    *,
    border_widths: Mapping[str, int] | None = None,
    source_border_styles: Mapping[str, BorderStyle] | None = None,
    default_color: tuple[int, int, int] = _DEFAULT_COLOR,
) -> PILImage:
    """Draw bounded semantic boxes and reading-order labels in place on ``image``.

    Borders are uniformly solid unless the caller supplies a source-to-style mapping. The notebook
    display keeps the simple default; diagnostic tools opt into provenance styling explicitly.
    """
    draw = ImageDraw.Draw(image, "RGBA")
    short_axis = max(1, min(image.width, image.height))
    font = overlay_font(max(8, min(15, round(short_axis * 0.028))))
    scaled_border_width = max(2, round(short_axis / 220))

    for block in blocks:
        bbox = _clipped_bbox(block.bbox, image)
        if bbox is None:
            continue
        color = color_for_kind(block.kind, default=default_color)
        border_width = (
            scaled_border_width
            if border_widths is None or block.source is None
            else max(1, border_widths.get(block.source, 2))
        )
        _draw_overlay_border(
            draw,
            bbox,
            color,
            style=(
                "solid"
                if source_border_styles is None or block.source is None
                else source_border_styles.get(block.source, "dotted")
            ),
            width=border_width,
        )

        label = (
            block.label if block.label is not None else f"{block.order} {block.kind[:32].upper()}"
        )
        text_box = draw.textbbox((0, 0), label, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        pad_x, pad_y = 4, 2
        chip_width = min(image.width, text_width + pad_x * 2)
        chip_height = min(image.height, text_height + pad_y * 2)
        left, top, _, _ = bbox
        chip_left = min(max(0.0, left), max(0.0, image.width - chip_width))
        chip_top = min(max(0.0, top), max(0.0, image.height - chip_height))
        chip = (
            chip_left,
            chip_top,
            chip_left + chip_width,
            chip_top + chip_height,
        )
        draw.rectangle(chip, fill=(*color, 224))
        luminance = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        text_color = (0, 0, 0, 255) if luminance >= 145 else (255, 255, 255, 255)
        draw.text(
            (chip_left + pad_x, chip_top + pad_y - text_box[1]),
            label,
            fill=text_color,
            font=font,
        )

    return image
