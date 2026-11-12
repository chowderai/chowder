"""Bounded raster-image and binary-value rendering."""

from __future__ import annotations

import base64
import math
import warnings
from dataclasses import dataclass
from io import SEEK_CUR, SEEK_END, SEEK_SET, BytesIO, RawIOBase
from typing import Any, BinaryIO, cast

from chowder._display._core import _BINARY_PREVIEW_BYTES, _RenderContext, _RenderedCell

_MAX_PREVIEW_IMAGE_BYTES = 8 * 1024 * 1024
_MAX_TOTAL_IMAGE_BYTES = 16 * 1024 * 1024
_MAX_ICC_PROFILE_BYTES = 64 * 1024
_MAX_IMAGE_PIXELS = 64_000_000
_MAX_DECODED_IMAGE_BYTES = 256 * 1024 * 1024
_MAX_TOTAL_DECODE_WORK_PIXELS = 256_000_000
_MAX_TOTAL_DECODE_WORK_BYTES = 768 * 1024 * 1024
_IMAGE_SIGNATURE_BYTES = 24
_PNG_PREVIEW_MODES = frozenset({"1", "L", "LA", "P", "I", "I;16", "I;16L", "RGB", "RGBA"})
_ALPHA_PREVIEW_MODES = frozenset({"LA", "La", "PA", "RGBA", "RGBa"})
_WIDE_NUMERIC_TIFF_MODES = frozenset({"F", "I"})
_JPEG_SOURCE_FORMATS = frozenset({"JPEG", "MPO"})


@dataclass(frozen=True, slots=True)
class _RasterImage:
    mime: str
    label: str
    source_width: int
    source_height: int
    preview_width: int
    preview_height: int
    multi_frame: bool


@dataclass(frozen=True, slots=True)
class _PreparedRaster:
    image: _RasterImage
    payload: bytes | None
    omission_reason: str | None = None


class _ReadOnlyBuffer(RawIOBase):
    """A seekable file view over an existing contiguous buffer without an eager full copy."""

    def __init__(self, source: Any) -> None:
        super().__init__()
        self._view: memoryview | None = memoryview(source).cast("B")
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed buffer")
        return self._position

    def seek(self, offset: int, whence: int = SEEK_SET) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed buffer")
        view = self._view
        if view is None:
            raise ValueError("I/O operation on closed buffer")
        if whence == SEEK_SET:
            base = 0
        elif whence == SEEK_CUR:
            base = self._position
        elif whence == SEEK_END:
            base = len(view)
        else:
            raise ValueError(f"unsupported seek mode: {whence}")
        position = base + offset
        if position < 0:
            raise ValueError(f"negative seek position: {position}")
        # Pillow probes may seek beyond EOF, as BytesIO permits.
        self._position = position
        return position

    def readinto(self, target: Any) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed buffer")
        view = self._view
        if view is None:
            raise ValueError("I/O operation on closed buffer")
        output = memoryview(target).cast("B")
        count = min(len(output), max(0, len(view) - self._position))
        if count:
            output[:count] = view[self._position : self._position + count]
            self._position += count
        return count

    def close(self) -> None:
        view = self._view
        if view is not None:
            self._view = None
            view.release()
        super().close()


def _sniff_raster_image(data: bytes) -> tuple[str, str] | None:
    """Return the source raster MIME and label from conservative magic-byte checks."""
    if len(data) >= 24 and data.startswith(b"\x89PNG\r\n\x1a\n") and data[12:16] == b"IHDR":
        return "image/png", "PNG"
    if len(data) >= 4 and data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", "JPEG"
    if len(data) >= 13 and data[:6] in {b"GIF87a", b"GIF89a"}:
        return "image/gif", "GIF"
    if len(data) >= 16 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp", "WebP"
    if (
        len(data) >= 18
        and data.startswith(b"BM")
        and int.from_bytes(data[14:18], "little") in {12, 16, 40, 52, 56, 64, 108, 124}
    ):
        return "image/bmp", "BMP"
    if len(data) >= 4 and data[:4] in {b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"}:
        return "image/tiff", "TIFF"
    return None


def _render_binary_preview(size: int, preview_bytes: bytes) -> _RenderedCell:
    preview = preview_bytes[:_BINARY_PREVIEW_BYTES].hex()
    suffix = "…" if size > _BINARY_PREVIEW_BYTES else ""
    size_label = f"{size:,} byte{'s' if size != 1 else ''}"
    return _RenderedCell(
        "chowder-cell-binary",
        '<span class="chowder-binary">'
        f"Binary · {size_label} · <code>{preview}{suffix}</code>"
        "</span>",
    )


def _image_omitted(label: str, reason: str) -> _RenderedCell:
    return _RenderedCell(
        "chowder-cell-omitted",
        f'<span class="chowder-omitted">{label} image omitted · {reason}</span>',
    )


def _payload_limit(size: int, label: str, context: _RenderContext) -> _RenderedCell | None:
    if size > _MAX_PREVIEW_IMAGE_BYTES:
        return _image_omitted(label, f"preview size {size:,} bytes exceeds the display limit")
    if context.image_bytes + size > _MAX_TOTAL_IMAGE_BYTES:
        return _image_omitted(label, "display image budget reached")
    return None


def _source_payload_limit(
    size: int,
    label: str,
    context: _RenderContext,
) -> _RenderedCell | None:
    if size > context.max_image_bytes:
        return _image_omitted(
            label,
            f"source size {size:,} bytes exceeds max_image_bytes={context.max_image_bytes:,}",
        )
    return None


def _normalize_wide_numeric_preview(image: Any) -> Any | None:
    """Map finite 32-bit integer or floating samples to a visible 8-bit grayscale range."""
    minimum, maximum = (float(value) for value in image.getextrema())
    if not math.isfinite(minimum) or not math.isfinite(maximum):
        return None
    if maximum > minimum:
        scale = 255.0 / (maximum - minimum)
        return image.point(
            lambda value, minimum=minimum, scale=scale: (value - minimum) * scale
        ).convert("L")

    if image.mode == "F" and 0.0 <= minimum <= 1.0:
        fill = round(minimum * 255.0)
    else:
        fill = round(min(255.0, max(0.0, minimum)))
    return image.point(lambda _value, fill=fill: fill).convert("L")


def _has_alpha_channel(image: Any) -> bool:
    """Return whether a Pillow mode has alpha without confusing Lab's ``A`` color channel."""
    return image.mode in _ALPHA_PREVIEW_MODES


def _estimated_decoded_image_bytes(image: Any) -> int:
    """Conservatively estimate Pillow's decoded raster storage from dimensions and mode."""
    mode = str(image.mode)
    try:
        bands = max(1, len(image.getbands()))
    except Exception:
        bands = 4
    if mode == "1":
        bytes_per_pixel = 1
    elif ";16" in mode:
        bytes_per_pixel = 2 * bands
    elif mode in {"I", "F"} or ";32" in mode:
        bytes_per_pixel = 4 * bands
    else:
        bytes_per_pixel = bands
    return int(image.width) * int(image.height) * bytes_per_pixel


def _reserve_raster_work(
    width: int,
    height: int,
    decoded_bytes: int,
    *,
    context: _RenderContext,
    max_pixels: int | None = None,
    max_total_pixels: int | None = None,
    current_total_pixels: int | None = None,
) -> str | None:
    """Reserve one bounded raster operation against the shared display work budget.

    Returns an omission reason without mutating the counters when the operation is inadmissible.
    The caller must reserve before decoding or rendering so an oversized operation never happens
    merely to discover that its output cannot be displayed. Caller-specific per-operation and
    category-total pixel limits can only tighten the live shared limits. A caller that supplies a
    category total owns incrementing that counter after a successful reservation.
    """
    pixels = width * height
    if max_pixels is not None and pixels > min(max_pixels, _MAX_IMAGE_PIXELS):
        return f"{width:,}×{height:,} exceeds the decoded pixel limit"
    if decoded_bytes > _MAX_DECODED_IMAGE_BYTES:
        return f"estimated decoded size {decoded_bytes:,} bytes exceeds the limit"
    if max_total_pixels is not None:
        category_pixels = (
            context.decoded_image_pixels if current_total_pixels is None else current_total_pixels
        )
        if category_pixels + pixels > min(max_total_pixels, _MAX_TOTAL_DECODE_WORK_PIXELS):
            return "display decoded-image budget reached"
    if (
        context.decoded_image_pixels + pixels > _MAX_TOTAL_DECODE_WORK_PIXELS
        or context.decoded_image_bytes + decoded_bytes > _MAX_TOTAL_DECODE_WORK_BYTES
    ):
        return "display decoded-image budget reached"
    context.decoded_image_pixels += pixels
    context.decoded_image_bytes += decoded_bytes
    return None


def _encode_raster_preview(
    thumbnail: Any,
    image: _RasterImage,
    preview_candidates: tuple[tuple[str, str], ...],
    *,
    icc_profile: bytes | None = None,
    lossless_webp: bool = False,
    prefer_first_success: bool = False,
    prefer_first_below_bytes: int | None = None,
) -> _PreparedRaster:
    """Encode an already-bounded raster through the common browser-preview policy.

    ``prefer_first_success`` treats candidates as ordered fallbacks so only one successful encoded
    payload is retained. ``prefer_first_below_bytes`` does the same only when the first candidate is
    already within that payload target; otherwise the default comparison preserves the smallest.
    """
    best_candidate: tuple[bytes, str] | None = None
    for candidate_index, (candidate_format, candidate_mime) in enumerate(preview_candidates):
        try:
            output = BytesIO()
            if candidate_format == "JPEG":
                save_options: dict[str, Any] = {"quality": 85}
            elif candidate_format == "WEBP":
                save_options = {"lossless": True, "method": 0} if lossless_webp else {"quality": 85}
            else:
                save_options = {}
            if icc_profile is not None and candidate_format in {"JPEG", "PNG", "WEBP"}:
                save_options["icc_profile"] = icc_profile
            thumbnail.save(output, format=candidate_format, **save_options)
        except Exception:
            # Optional codecs fail differently; another browser-safe candidate may still work.
            continue
        candidate = (output.getvalue(), candidate_mime)
        if prefer_first_success or (
            candidate_index == 0
            and prefer_first_below_bytes is not None
            and len(candidate[0]) <= prefer_first_below_bytes
        ):
            best_candidate = candidate
            break
        if best_candidate is None or len(candidate[0]) < len(best_candidate[0]):
            best_candidate = candidate
    if best_candidate is None:
        return _PreparedRaster(image, None, "preview encoding failed")
    payload, preview_mime = best_candidate
    selected_image = _RasterImage(
        preview_mime,
        image.label,
        image.source_width,
        image.source_height,
        image.preview_width,
        image.preview_height,
        image.multi_frame,
    )
    return _PreparedRaster(selected_image, payload)


def _prepare_raster_image(
    source: Any,
    expected: tuple[str, str],
    *,
    context: _RenderContext,
) -> _PreparedRaster | None:
    """Decode one safe, EXIF-oriented frame and return a bounded browser preview."""
    from PIL import Image, ImageOps

    expected_mime, expected_label = expected
    format_mimes = {
        "BMP": "image/bmp",
        "GIF": "image/gif",
        "JPEG": "image/jpeg",
        "MPO": "image/jpeg",
        "PNG": "image/png",
        "TIFF": "image/tiff",
        "WEBP": "image/webp",
    }
    thumbnail: Any
    image: _RasterImage
    detected_format: str
    preview_format: str
    preview_candidates: tuple[tuple[str, str], ...]
    icc_profile: bytes | None = None
    try:
        with warnings.catch_warnings():
            # Chowder applies its own lower source-pixel ceiling after reading the dimensions.
            # Pillow's still-higher DecompressionBombError remains active. Suppress Python warnings
            # from malformed inputs; native codecs can write diagnostics directly to process stderr,
            # outside Python's warnings API.
            warnings.simplefilter("ignore")
            with _ReadOnlyBuffer(source) as reader, Image.open(cast(BinaryIO, reader)) as decoded:
                detected_format = str(decoded.format).upper()
                detected_mime = format_mimes.get(detected_format)
                if detected_mime != expected_mime:
                    return None
                embedded_profile = decoded.info.get("icc_profile")
                source_has_transparency = "transparency" in decoded.info or _has_alpha_channel(
                    decoded
                )
                if (
                    isinstance(embedded_profile, bytes)
                    and len(embedded_profile) <= _MAX_ICC_PROFILE_BYTES
                ):
                    icc_profile = embedded_profile
                stored_width, stored_height = decoded.size
                if stored_width <= 0 or stored_height <= 0:
                    return None
                orientation = decoded.getexif().get(0x0112, 1)
                swaps_axes = orientation in {5, 6, 7, 8}
                # TIFF applies orientation during load; other plugins leave it for ImageOps.
                decoder_applies_orientation = detected_format == "TIFF"
                source_width, source_height = (
                    (stored_height, stored_width)
                    if swaps_axes and not decoder_applies_orientation
                    else (stored_width, stored_height)
                )
                multi_frame = bool(getattr(decoded, "is_animated", False))
                source_pixels = source_width * source_height
                empty_image = _RasterImage(
                    expected_mime,
                    expected_label,
                    source_width,
                    source_height,
                    0,
                    0,
                    multi_frame,
                )
                if source_pixels > _MAX_IMAGE_PIXELS:
                    dimensions = f"{source_width:,}×{source_height:,}"
                    return _PreparedRaster(
                        empty_image,
                        None,
                        f"{dimensions} exceeds the decoded pixel limit",
                    )

                target = (context.image_width * 2, context.image_height * 2)
                if detected_format in _JPEG_SOURCE_FORMATS:
                    # Configure JPEG-family downsampling before allocating decoded RGB pixels.
                    # draft expects stored-orientation dimensions; EXIF transpose runs
                    # later, so swap the display target axes for rotated orientations.
                    decoder_target = (target[1], target[0]) if swaps_axes else target
                    decoded.draft("RGB", decoder_target)

                decode_work_bytes = _estimated_decoded_image_bytes(decoded)
                work_omission = _reserve_raster_work(
                    decoded.width,
                    decoded.height,
                    decode_work_bytes,
                    context=context,
                )
                if work_omission is not None:
                    return _PreparedRaster(
                        empty_image,
                        None,
                        work_omission,
                    )

                # Shrink before deferred EXIF transpose to avoid another full-size raster.
                decoded.load()
                remaining_orientation = decoded.getexif().get(0x0112, 1)
                remaining_swaps_axes = remaining_orientation in {5, 6, 7, 8}
                thumbnail_target = (target[1], target[0]) if remaining_swaps_axes else target
                decoded.thumbnail(thumbnail_target, Image.Resampling.LANCZOS)
                ImageOps.exif_transpose(decoded, in_place=True)
                thumbnail = decoded.copy()
                preview_format = detected_format
                preview_mime = expected_mime
                if detected_format in _JPEG_SOURCE_FORMATS:
                    # MPO is a multi-picture JPEG container. The static display contract emits its
                    # first frame as an ordinary browser-safe JPEG preview.
                    preview_format = "JPEG"
                    preview_mime = "image/jpeg"
                    if thumbnail.mode not in {"L", "RGB"}:
                        thumbnail = thumbnail.convert("RGB")
                elif detected_format == "BMP":
                    # BMP is not a dependable notebook-browser data-URL format. PNG preserves its
                    # common bilevel, palette, grayscale, color, and alpha modes without artifacts.
                    preview_format = "PNG"
                    preview_mime = "image/png"
                    if thumbnail.mode in {"I;16B", "I;16N"}:
                        thumbnail = thumbnail.convert("I;16")
                    elif thumbnail.mode not in _PNG_PREVIEW_MODES:
                        output_mode = "RGBA" if _has_alpha_channel(thumbnail) else "RGB"
                        thumbnail = thumbnail.convert(output_mode)
                elif detected_format == "TIFF":
                    # Normalize wide TIFF samples before choosing a browser-safe encoding.
                    if thumbnail.mode in _WIDE_NUMERIC_TIFF_MODES:
                        normalized = _normalize_wide_numeric_preview(thumbnail)
                        if normalized is None:
                            return _PreparedRaster(
                                empty_image,
                                None,
                                "non-finite numeric samples cannot be previewed",
                            )
                        thumbnail = normalized
                        icc_profile = None
                    if thumbnail.mode in {"I;16B", "I;16N"}:
                        thumbnail = thumbnail.convert("I;16")
                    use_png = thumbnail.mode != "RGB" and (
                        thumbnail.mode in _PNG_PREVIEW_MODES or _has_alpha_channel(thumbnail)
                    )
                    if use_png:
                        preview_format = "PNG"
                        preview_mime = "image/png"
                        if thumbnail.mode not in _PNG_PREVIEW_MODES:
                            thumbnail = thumbnail.convert("RGBA")
                    else:
                        preview_format = "JPEG"
                        preview_mime = "image/jpeg"
                        if thumbnail.mode != "RGB":
                            thumbnail = thumbnail.convert("RGB")
                preview_candidates = ((preview_format, preview_mime),)
                if (
                    detected_format == "PNG"
                    and thumbnail.mode in {"L", "RGB"}
                    and not source_has_transparency
                ):
                    # Choose the smaller bounded encoding for opaque PNG previews.
                    preview_candidates = (("PNG", "image/png"), ("JPEG", "image/jpeg"))
                image = _RasterImage(
                    preview_mime,
                    expected_label,
                    source_width,
                    source_height,
                    thumbnail.width,
                    thumbnail.height,
                    multi_frame,
                )
    except Exception:  # Pillow's malformed-input exception surface varies by decoder plugin.
        return None

    # Preserve candidate order on ties so lossless PNG wins unless JPEG is smaller.
    return _encode_raster_preview(
        thumbnail,
        image,
        preview_candidates,
        icc_profile=icc_profile,
    )


def _render_image(
    prepared: _PreparedRaster,
    *,
    context: _RenderContext,
    display_size: tuple[int, int] | None = None,
) -> _RenderedCell:
    image = prepared.image
    if prepared.omission_reason is not None:
        return _image_omitted(image.label, prepared.omission_reason)
    data = prepared.payload
    if data is None:
        return _image_omitted(image.label, "preview unavailable")
    payload_omission = _payload_limit(len(data), image.label, context)
    if payload_omission is not None:
        return payload_omission

    context.image_bytes += len(data)
    encoded = base64.b64encode(data).decode("ascii")
    source_dimensions = f"{image.source_width:,}×{image.source_height:,}"
    preview_dimensions = f"{image.preview_width:,}×{image.preview_height:,}"
    alt_details = f"{source_dimensions} source, {preview_dimensions} preview"
    if image.multi_frame:
        alt_details += ", first frame of multi-frame source"
    alt = f"{image.label} image ({alt_details})"
    display_bound_width, display_bound_height = display_size or (
        context.image_width,
        context.image_height,
    )
    display_scale = min(
        1.0,
        display_bound_width / image.preview_width,
        display_bound_height / image.preview_height,
    )
    display_width = max(1, round(image.preview_width * display_scale))
    display_height = max(1, round(image.preview_height * display_scale))
    loading = ' loading="lazy" decoding="async"' if display_size is not None else ""
    return _RenderedCell(
        "chowder-cell-image",
        '<img class="chowder-image" '
        f'src="data:{image.mime};base64,{encoded}" alt="{alt}" '
        f'width="{display_width}" height="{display_height}" '
        f'style="max-width: {display_bound_width}px; '
        f'max-height: {display_bound_height}px;"{loading}>',
    )


def _render_binary_value(
    value: bytes | bytearray | memoryview,
    *,
    context: _RenderContext,
) -> _RenderedCell:
    byte_view: memoryview | None = None
    if isinstance(value, bytes):
        size = len(value)
        prefix = value[:_IMAGE_SIGNATURE_BYTES]
    elif isinstance(value, bytearray):
        size = len(value)
        prefix = bytes(value[:_IMAGE_SIGNATURE_BYTES])
    else:
        size = value.nbytes
        try:
            byte_view = value.cast("B")
        except TypeError:
            prefix = b""
        else:
            prefix = byte_view[:_IMAGE_SIGNATURE_BYTES].tobytes()

    signature = _sniff_raster_image(prefix)
    if signature is None:
        return _render_binary_preview(size, prefix)
    _mime, label = signature
    payload_omission = _source_payload_limit(size, label, context)
    if payload_omission is not None:
        return payload_omission
    if isinstance(value, bytes):
        source: Any = value
    elif isinstance(value, bytearray):
        # Snapshot mutable buffers before passing them to a third-party decoder.
        source = bytes(value)
    elif byte_view is not None and byte_view.readonly:
        source = byte_view
    elif byte_view is not None:
        source = byte_view.tobytes()
    else:  # A non-contiguous memoryview cannot have produced a recognized signature.
        return _image_omitted(label, "invalid or unsupported image data")
    prepared = _prepare_raster_image(source, signature, context=context)
    if prepared is None:
        return _image_omitted(label, "invalid or unsupported image data")
    return _render_image(prepared, context=context)
