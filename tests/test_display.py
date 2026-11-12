"""Portable rich display for materialized Pandas, Polars, and Arrow tables."""

from __future__ import annotations

import base64
import html
import re
from collections.abc import Mapping
from io import BytesIO
from types import SimpleNamespace

import chowder
import pyarrow as pa
import pytest
from chowder._display import _adapters as adapters_module
from chowder._display import _api as api_module
from chowder._display import _cells as cells_module
from chowder._display import _core as core_module
from chowder._display import _images as images_module
from chowder._display import _render as render_module
from chowder._display import _schema as schema_module
from chowder._display import _structured as structured_module
from chowder._display._api import _render_table_html
from PIL import Image, ImageCms, ImageOps


def _image_bytes(format_name: str) -> bytes:
    image = Image.new("RGB", (3, 2), (24, 96, 180))
    output = BytesIO()
    image.save(output, format=format_name)
    return output.getvalue()


def _animated_gif_bytes(*, frames: int, size: tuple[int, int] = (3, 2)) -> bytes:
    images = [Image.new("RGB", size, (index, 96, 180)) for index in range(frames)]
    output = BytesIO()
    images[0].save(
        output,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=10,
        loop=0,
    )
    return output.getvalue()


def _embedded_image_bytes(rendered: str, mime: str) -> bytes:
    encoded = rendered.split(f'src="data:{mime};base64,', 1)[1].split('"', 1)[0]
    return base64.b64decode(encoded)


@pytest.mark.parametrize("kind", ["arrow_table", "record_batch", "pandas", "polars"])
def test_supported_materialized_table_inputs(kind: str) -> None:
    values = {"name": ["alpha", "beta"], "value": [1, 2]}
    if kind == "arrow_table":
        obj = pa.table(values)
    elif kind == "record_batch":
        obj = pa.record_batch(values)
    elif kind == "pandas":
        pandas = pytest.importorskip("pandas")
        obj = pandas.DataFrame(values)
    else:
        polars = pytest.importorskip("polars")
        obj = polars.DataFrame(values)

    rendered = _render_table_html(obj)

    assert '<table class="chowder-table">' in rendered
    assert "alpha" in rendered and "beta" in rendered
    assert "2 rows" in rendered


@pytest.mark.parametrize("kind", ["arrow_table", "record_batch", "pandas", "polars"])
def test_wide_tables_render_a_bounded_number_of_columns(kind: str) -> None:
    values = {
        **{f"visible_{index}": [index] for index in range(core_module._DEFAULT_MAX_COLUMNS)},
        "hidden_sentinel": [999],
    }
    if kind == "arrow_table":
        obj = pa.table(values)
    elif kind == "record_batch":
        obj = pa.record_batch(values)
    elif kind == "pandas":
        pandas = pytest.importorskip("pandas")
        obj = pandas.DataFrame(values)
    else:
        polars = pytest.importorskip("polars")
        obj = polars.DataFrame(values)

    rendered = _render_table_html(obj)

    assert rendered.count('<th class="chowder-header ') == core_module._DEFAULT_MAX_COLUMNS
    assert "hidden_sentinel" not in rendered
    assert f"Showing {core_module._DEFAULT_MAX_COLUMNS} of {len(values)} columns" in rendered


@pytest.mark.parametrize("kind", ["arrow_table", "record_batch", "pandas", "polars"])
def test_max_columns_controls_the_visible_slice(kind: str) -> None:
    values = {"first": [1], "second": [2], "omitted": [3]}
    if kind == "arrow_table":
        obj = pa.table(values)
    elif kind == "record_batch":
        obj = pa.record_batch(values)
    elif kind == "pandas":
        pandas = pytest.importorskip("pandas")
        obj = pandas.DataFrame(values)
    else:
        polars = pytest.importorskip("polars")
        obj = polars.DataFrame(values)

    rendered = _render_table_html(obj, max_columns=2)

    assert ">first</span>" in rendered
    assert ">second</span>" in rendered
    assert ">omitted</span>" not in rendered
    assert "Showing 2 of 3 columns" in rendered


def test_oversized_headers_have_a_bounded_inline_preview() -> None:
    header = "<&" * (core_module._MAX_HEADER_CHARS + 100)
    omitted = len(header) - core_module._MAX_HEADER_CHARS

    rendered = _render_table_html(pa.table({header: pa.array([], type=pa.int8())}))

    assert html.escape(header, quote=True) not in rendered
    assert f"{omitted:,} additional header characters omitted" in rendered
    assert len(rendered) < 10_000


def test_pandas_container_cells_skip_elementwise_missing_value_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pandas = pytest.importorskip("pandas")
    dataframe = pandas.DataFrame({"values": pandas.Series([[1, 2, 3]], dtype=object)})
    real_isna = pandas.isna

    def scalar_isna(value: object) -> object:
        assert not isinstance(value, list)
        return real_isna(value)

    monkeypatch.setattr(pandas, "isna", scalar_isna)

    rendered = _render_table_html(dataframe)

    assert "[1, 2, 3]" in rendered


def test_python_container_repr_only_visits_a_bounded_number_of_items() -> None:
    repr_calls = 0

    class CountingValue:
        def __repr__(self) -> str:
            nonlocal repr_calls
            repr_calls += 1
            return "value"

    rendered = core_module._safe_repr([CountingValue() for _ in range(1_000)])

    assert repr_calls <= core_module._MAX_REPR_ITEMS
    assert "..." in rendered


@pytest.mark.parametrize(
    ("format_name", "mime"),
    [
        ("JPEG", "image/jpeg"),
        ("PNG", "image/png"),
        ("WEBP", "image/webp"),
        ("GIF", "image/gif"),
    ],
)
def test_recognized_raster_bytes_render_as_data_url(format_name: str, mime: str) -> None:
    data = _image_bytes(format_name)

    rendered = _render_table_html(pa.table({"payload": [data]}))
    preview = _embedded_image_bytes(rendered, mime)

    assert '<img class="chowder-image"' in rendered
    assert (
        '<th class="chowder-header chowder-column-compact" scope="col">'
        '<span class="chowder-header-name">payload</span>' in rendered
    )
    with Image.open(BytesIO(preview)) as decoded:
        assert decoded.format == format_name
        assert decoded.size == (3, 2)
    assert 'style="max-width: 256px; max-height: 192px;"' in rendered


def test_photographic_png_uses_the_smaller_jpeg_preview() -> None:
    image = Image.effect_noise((640, 480), 96).convert("RGB")
    output = BytesIO()
    image.save(output, format="PNG")

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, "image/jpeg")

    assert 'alt="PNG image (' in rendered
    with Image.open(BytesIO(preview)) as decoded:
        assert decoded.format == "JPEG"
        assert decoded.size == (512, 384)


def test_photographic_png_rows_do_not_exhaust_the_default_output_budget() -> None:
    image = Image.effect_noise((640, 480), 96).convert("RGB")
    output = BytesIO()
    image.save(output, format="PNG")

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()] * 20}))

    assert rendered.count('<img class="chowder-image"') == 20
    assert "display output budget reached" not in rendered


def test_flat_opaque_png_keeps_the_smaller_lossless_preview() -> None:
    image = Image.new("RGB", (640, 480), (24, 96, 180))
    output = BytesIO()
    image.save(output, format="PNG")

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, "image/png")

    with Image.open(BytesIO(preview)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.size == (512, 384)


def test_lossless_webp_preview_policy_preserves_exact_pixels() -> None:
    image = Image.effect_noise((160, 120), 48).convert("RGB")
    prepared = images_module._encode_raster_preview(
        image,
        images_module._RasterImage("image/png", "Test", 160, 120, 160, 120, False),
        (("WEBP", "image/webp"), ("PNG", "image/png")),
        lossless_webp=True,
        prefer_first_success=True,
    )

    assert prepared.payload is not None
    assert prepared.image.mime in {"image/webp", "image/png"}
    with Image.open(BytesIO(prepared.payload)) as decoded:
        assert decoded.convert("RGB").tobytes() == image.tobytes()


def test_first_success_preview_policy_does_not_retain_later_candidates() -> None:
    attempted_formats: list[str] = []

    class RecordingImage:
        def save(self, output: BytesIO, *, format: str, **_options: object) -> None:
            attempted_formats.append(format)
            output.write(format.encode())

    prepared = images_module._encode_raster_preview(
        RecordingImage(),
        images_module._RasterImage("image/png", "Test", 1, 1, 1, 1, False),
        (("WEBP", "image/webp"), ("PNG", "image/png")),
        lossless_webp=True,
        prefer_first_success=True,
    )

    assert attempted_formats == ["WEBP"]
    assert prepared.payload == b"WEBP"
    assert prepared.image.mime == "image/webp"


def test_first_success_preview_policy_falls_back_after_encoder_failure() -> None:
    attempted_formats: list[str] = []

    class RecordingImage:
        def save(self, output: BytesIO, *, format: str, **_options: object) -> None:
            attempted_formats.append(format)
            if format == "WEBP":
                raise OSError("WebP unavailable")
            output.write(format.encode())

    prepared = images_module._encode_raster_preview(
        RecordingImage(),
        images_module._RasterImage("image/png", "Test", 1, 1, 1, 1, False),
        (("WEBP", "image/webp"), ("PNG", "image/png")),
        lossless_webp=True,
        prefer_first_success=True,
    )

    assert attempted_formats == ["WEBP", "PNG"]
    assert prepared.payload == b"PNG"
    assert prepared.image.mime == "image/png"


def test_small_preferred_preview_skips_later_candidates() -> None:
    attempted_formats: list[str] = []

    class RecordingImage:
        def save(self, output: BytesIO, *, format: str, **_options: object) -> None:
            attempted_formats.append(format)
            output.write(b"small")

    prepared = images_module._encode_raster_preview(
        RecordingImage(),
        images_module._RasterImage("image/png", "Test", 1, 1, 1, 1, False),
        (("WEBP", "image/webp"), ("JPEG", "image/jpeg")),
        lossless_webp=True,
        prefer_first_below_bytes=5,
    )

    assert attempted_formats == ["WEBP"]
    assert prepared.payload == b"small"
    assert prepared.image.mime == "image/webp"


def test_photographic_pdf_candidate_prefers_compact_jpeg() -> None:
    image = Image.effect_noise((1024, 768), 96).convert("RGB")
    prepared = images_module._encode_raster_preview(
        image,
        images_module._RasterImage("image/png", "PDF", 1024, 768, 1024, 768, False),
        (("WEBP", "image/webp"), ("JPEG", "image/jpeg")),
        lossless_webp=True,
        prefer_first_below_bytes=256 * 1024,
    )

    assert prepared.payload is not None
    assert prepared.image.mime == "image/jpeg"


def test_generic_image_markup_remains_eager() -> None:
    rendered = _render_table_html(pa.table({"payload": [_image_bytes("PNG")]}))

    assert '<img class="chowder-image"' in rendered
    assert 'loading="lazy"' not in rendered
    assert 'decoding="async"' not in rendered


def test_png_transparency_is_never_reencoded_as_jpeg() -> None:
    image = Image.new("RGBA", (640, 480), (24, 96, 180, 96))
    output = BytesIO()
    image.save(output, format="PNG")

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))

    assert "data:image/png;base64," in rendered
    assert "data:image/jpeg;base64," not in rendered


def test_png_color_key_transparency_is_never_reencoded_as_jpeg() -> None:
    image = Image.new("L", (640, 480), 96)
    output = BytesIO()
    image.save(output, format="PNG", transparency=96)

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))

    assert "data:image/png;base64," in rendered
    assert "data:image/jpeg;base64," not in rendered


def test_multipicture_jpeg_uses_a_static_browser_safe_jpeg_preview() -> None:
    frames = [Image.new("RGB", (600, 400), color) for color in ((24, 96, 180), (180, 96, 24))]
    output = BytesIO()
    frames[0].save(output, format="MPO", save_all=True, append_images=frames[1:])

    with Image.open(BytesIO(output.getvalue())) as source:
        assert source.format == "MPO"
        assert source.n_frames == 2

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, "image/jpeg")

    with Image.open(BytesIO(preview)) as decoded:
        assert decoded.format == "JPEG"
        assert getattr(decoded, "n_frames", 1) == 1
        assert decoded.size == (512, 341)
    assert "first frame of multi-frame source" in rendered


@pytest.mark.parametrize(("format_name", "mime"), [("PNG", "image/png"), ("WEBP", "image/webp")])
def test_common_animated_rasters_emit_one_static_first_frame(
    format_name: str,
    mime: str,
) -> None:
    frames = [Image.new("RGB", (32, 24), color) for color in ((24, 96, 180), (180, 96, 24))]
    output = BytesIO()
    frames[0].save(
        output,
        format=format_name,
        save_all=True,
        append_images=frames[1:],
        duration=10,
        loop=0,
    )

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, mime)

    with Image.open(BytesIO(preview)) as decoded:
        assert getattr(decoded, "n_frames", 1) == 1
    assert "first frame of multi-frame source" in rendered


@pytest.mark.parametrize(
    ("mode", "expected_mime", "expected_format"),
    [
        ("RGB", "image/jpeg", "JPEG"),
        ("RGBA", "image/png", "PNG"),
        ("I;16", "image/png", "PNG"),
    ],
)
def test_tiff_sources_render_as_browser_safe_previews(
    mode: str,
    expected_mime: str,
    expected_format: str,
) -> None:
    image = Image.new(mode, (12, 8), 1)
    output = BytesIO()
    image.save(output, format="TIFF")

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, expected_mime)

    assert 'alt="TIFF image (' in rendered
    assert (
        '<th class="chowder-header chowder-column-compact" scope="col">'
        '<span class="chowder-header-name">payload</span>' in rendered
    )
    with Image.open(BytesIO(preview)) as decoded:
        assert decoded.format == expected_format
        assert decoded.size == (12, 8)


@pytest.mark.parametrize(
    ("mode", "values"),
    [
        ("F", [index / 255 for index in range(256)]),
        ("I", [100_000 + index * 1_000 for index in range(256)]),
    ],
)
def test_wide_numeric_tiff_sources_are_normalized_for_preview(
    mode: str,
    values: list[float] | list[int],
) -> None:
    image = Image.new(mode, (16, 16))
    image.putdata(values)
    output = BytesIO()
    image.save(output, format="TIFF")

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, "image/png")

    with Image.open(BytesIO(preview)) as decoded:
        decoded.load()
        assert decoded.mode == "L"
        assert decoded.getextrema() == (0, 255)


def test_nonfinite_numeric_tiff_is_omitted_cell_locally() -> None:
    image = Image.new("F", (2, 2))
    image.putdata([float("nan"), 0.0, 0.5, 1.0])
    output = BytesIO()
    image.save(output, format="TIFF")

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))

    assert '<img class="chowder-image"' not in rendered
    assert "non-finite numeric samples cannot be previewed" in rendered


@pytest.mark.parametrize(
    ("mode", "color", "expected_mime", "expected_format"),
    [
        ("LAB", (128, 128, 128), "image/jpeg", "JPEG"),
        ("PA", (1, 128), "image/png", "PNG"),
    ],
)
def test_tiff_color_and_alpha_modes_use_compatible_encoders(
    mode: str,
    color: int | tuple[int, ...],
    expected_mime: str,
    expected_format: str,
) -> None:
    image = Image.new(mode, (12, 8), color)
    if mode == "PA":
        image.putpalette([channel for value in range(256) for channel in (value, value, value)])
    output = BytesIO()
    image.save(output, format="TIFF")

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, expected_mime)

    assert "preview encoding failed" not in rendered
    with Image.open(BytesIO(preview)) as decoded:
        assert decoded.format == expected_format
        assert decoded.size == (12, 8)
        if mode == "PA":
            assert decoded.mode == "RGBA"
            assert decoded.getpixel((0, 0))[3] == 128


@pytest.mark.parametrize("mode", ["1", "P", "RGB"])
def test_bmp_sources_render_as_browser_safe_png_previews(mode: str) -> None:
    image = Image.new(mode, (12, 8), 1)
    if mode == "P":
        image.putpalette([channel for value in range(256) for channel in (value, value, value)])
    output = BytesIO()
    image.save(output, format="BMP")

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, "image/png")

    assert 'alt="BMP image (' in rendered
    assert "data:image/bmp" not in rendered
    with Image.open(BytesIO(preview)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.size == (12, 8)


def test_bmp_signature_requires_a_known_dib_header() -> None:
    prefix = bytearray(24)
    prefix[:2] = b"BM"
    prefix[14:18] = (40).to_bytes(4, "little")

    assert images_module._sniff_raster_image(bytes(prefix)) == ("image/bmp", "BMP")

    prefix[14:18] = (13).to_bytes(4, "little")
    assert images_module._sniff_raster_image(bytes(prefix)) is None


@pytest.mark.parametrize("signature", [b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"])
def test_classic_and_bigtiff_signatures_are_recognized(signature: bytes) -> None:
    assert images_module._sniff_raster_image(signature) == ("image/tiff", "TIFF")


def test_long_text_promotes_a_mixed_image_column_to_rich() -> None:
    pandas = pytest.importorskip("pandas")
    table = pandas.DataFrame(
        {"payload": [_image_bytes("PNG"), "A long description. " * 20]},
        dtype=object,
    )

    rendered = _render_table_html(table)

    assert '<img class="chowder-image"' in rendered
    assert (
        '<th class="chowder-header chowder-column-rich" scope="col">'
        '<span class="chowder-header-name">payload</span>' in rendered
    )


def test_null_and_multiple_image_rows_render_independently() -> None:
    first = _image_bytes("PNG")
    second = _image_bytes("JPEG")
    table = pa.table({"payload": [first, None, second]})

    rendered = _render_table_html(table)

    assert rendered.count('<img class="chowder-image"') == 2
    assert '<span class="chowder-null">null</span>' in rendered


def test_non_image_binary_and_malformed_image_have_explicit_representations() -> None:
    ordinary = bytes(range(64))
    malformed_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".ljust(24, b"\x00")

    rendered = _render_table_html(pa.table({"payload": [ordinary, malformed_png]}))

    assert '<img class="chowder-image"' not in rendered
    assert rendered.count('<span class="chowder-binary">') == 1
    assert ordinary.hex() not in rendered
    assert "Binary · 64 bytes" in rendered
    assert "PNG image omitted · invalid or unsupported image data" in rendered


def test_truncated_animated_gif_stays_cell_local() -> None:
    truncated = _animated_gif_bytes(frames=4, size=(32, 32))[:119]

    rendered = _render_table_html(pa.table({"payload": [truncated]}))

    assert '<img class="chowder-image"' not in rendered
    assert "GIF image omitted · invalid or unsupported image data" in rendered


def test_truncated_jpeg_is_not_embedded() -> None:
    image = Image.effect_noise((300, 300), 100).convert("RGB")
    output = BytesIO()
    image.save(output, format="JPEG", quality=90)
    data = output.getvalue()
    truncated = data[: len(data) * 4 // 5]

    rendered = _render_table_html(pa.table({"payload": [truncated]}))

    assert '<img class="chowder-image"' not in rendered
    assert "JPEG image omitted · invalid or unsupported image data" in rendered


def test_tiff_truncation_stays_cell_local() -> None:
    source = _image_bytes("TIFF")

    for end in range(len(source) + 1):
        rendered = _render_table_html(pa.table({"payload": [source[:end]]}))
        assert '<td class="chowder-cell ' in rendered


def test_bmp_truncation_stays_cell_local() -> None:
    source = _image_bytes("BMP")

    for end in range(len(source) + 1):
        rendered = _render_table_html(pa.table({"payload": [source[:end]]}))
        assert '<td class="chowder-cell ' in rendered


def test_large_images_are_embedded_as_small_thumbnails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = Image.effect_noise((1_200, 900), 100).convert("RGB")
    output = BytesIO()
    image.save(output, format="JPEG", quality=90)
    source = output.getvalue()
    monkeypatch.setattr(images_module, "_MAX_TOTAL_IMAGE_BYTES", len(source) * 2)

    rendered = _render_table_html(pa.table({"payload": [source] * 6}))
    thumbnail = _embedded_image_bytes(rendered, "image/jpeg")

    with Image.open(BytesIO(thumbnail)) as decoded:
        assert decoded.width <= core_module._DEFAULT_IMAGE_WIDTH * 2
        assert decoded.height <= core_module._DEFAULT_IMAGE_HEIGHT * 2
    assert len(thumbnail) < len(source)
    assert rendered.count('<img class="chowder-image"') == 6
    assert "display image budget reached" not in rendered
    assert 'width="256" height="192"' in rendered


def test_default_video_frame_preview_is_large_and_aspect_preserving() -> None:
    image = Image.new("RGB", (1_280, 720), (24, 96, 180))
    output = BytesIO()
    image.save(output, format="JPEG", quality=90)

    rendered = _render_table_html(pa.table({"frame": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, "image/jpeg")

    assert 'width="256" height="144"' in rendered
    assert 'style="max-width: 256px; max-height: 192px;"' in rendered
    with Image.open(BytesIO(preview)) as decoded:
        assert decoded.size == (512, 288)


def test_raster_copy_happens_only_after_thumbnailing(monkeypatch: pytest.MonkeyPatch) -> None:
    image = Image.new("RGB", (1_200, 900), (24, 96, 180))
    output = BytesIO()
    image.save(output, format="PNG")
    copied_sizes: list[tuple[int, int]] = []
    real_copy = Image.Image.copy

    def recording_copy(value: Image.Image) -> Image.Image:
        copied_sizes.append(value.size)
        return real_copy(value)

    monkeypatch.setattr(Image.Image, "copy", recording_copy)

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))

    assert '<img class="chowder-image"' in rendered
    assert copied_sizes
    assert all(
        width <= core_module._DEFAULT_IMAGE_WIDTH * 2
        and height <= core_module._DEFAULT_IMAGE_HEIGHT * 2
        for width, height in copied_sizes
    )


def test_non_draft_raster_is_shrunk_before_exif_transpose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = Image.new("RGB", (1_200, 900), (24, 96, 180))
    exif = Image.Exif()
    exif[0x0112] = 6
    output = BytesIO()
    image.save(output, format="PNG", exif=exif)
    exif_input_sizes: list[tuple[int, int]] = []
    real_exif_transpose = ImageOps.exif_transpose

    def recording_exif_transpose(
        value: Image.Image,
        *,
        in_place: bool = False,
    ) -> Image.Image | None:
        exif_input_sizes.append(value.size)
        return real_exif_transpose(value, in_place=in_place)

    monkeypatch.setattr(ImageOps, "exif_transpose", recording_exif_transpose)

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))

    assert '<img class="chowder-image"' in rendered
    assert exif_input_sizes == [(384, 288)]
    assert "900×1,200 source, 288×384 preview" in rendered


def test_exif_orientation_is_applied_to_preview_dimensions() -> None:
    image = Image.new("RGB", (600, 400), (24, 96, 180))
    exif = Image.Exif()
    exif[0x0112] = 6
    output = BytesIO()
    image.save(output, format="JPEG", exif=exif)

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, "image/jpeg")

    with Image.open(BytesIO(preview)) as decoded:
        assert decoded.size == (256, 384)
        assert decoded.getexif().get(0x0112) is None
    assert "400×600 source, 256×384 preview" in rendered
    assert 'width="128" height="192"' in rendered


def test_tiff_decoder_orientation_keeps_visual_source_dimensions() -> None:
    image = Image.new("RGB", (600, 400), (24, 96, 180))
    exif = Image.Exif()
    exif[0x0112] = 6
    output = BytesIO()
    image.save(output, format="TIFF", exif=exif)

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, "image/jpeg")

    with Image.open(BytesIO(preview)) as decoded:
        assert decoded.size == (256, 384)
        assert decoded.getexif().get(0x0112) is None
    assert "400×600 source, 256×384 preview" in rendered
    assert 'width="128" height="192"' in rendered


def test_48_megapixel_jpegs_use_reduced_decoder_work() -> None:
    image = Image.new("L", (8_064, 6_048), 128)
    output = BytesIO()
    image.save(output, format="JPEG", quality=80)
    source = output.getvalue()

    rendered = _render_table_html(pa.table({"payload": [source] * 20}))

    assert rendered.count('<img class="chowder-image"') == 20
    assert "decoded-image budget reached" not in rendered
    assert "8,064×6,048 source" in rendered


def test_large_animated_gif_emits_one_static_first_frame() -> None:
    source = _animated_gif_bytes(frames=4, size=(600, 400))

    rendered = _render_table_html(pa.table({"payload": [source]}))
    preview = _embedded_image_bytes(rendered, "image/gif")

    with Image.open(BytesIO(preview)) as decoded:
        decoded.load()
        assert decoded.n_frames == 1
        assert decoded.width <= core_module._DEFAULT_IMAGE_WIDTH * 2
        assert decoded.height <= core_module._DEFAULT_IMAGE_HEIGHT * 2
    assert "first frame of multi-frame source" in rendered


def test_multi_page_tiff_emits_one_static_first_page() -> None:
    pages = [Image.new("RGB", (12, 8), color) for color in ((24, 96, 180), (180, 96, 24))]
    output = BytesIO()
    pages[0].save(output, format="TIFF", save_all=True, append_images=pages[1:])

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, "image/jpeg")

    with Image.open(BytesIO(preview)) as decoded:
        assert getattr(decoded, "n_frames", 1) == 1
    assert "first frame of multi-frame source" in rendered


def test_cmyk_jpeg_preview_is_browser_safe_rgb() -> None:
    image = Image.new("CMYK", (600, 400), (0, 128, 128, 0))
    output = BytesIO()
    image.save(output, format="JPEG")

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, "image/jpeg")

    with Image.open(BytesIO(preview)) as decoded:
        assert decoded.mode == "RGB"


def test_color_profile_is_preserved_in_reencoded_preview() -> None:
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    image = Image.new("RGB", (600, 400), (24, 96, 180))
    output = BytesIO()
    image.save(output, format="JPEG", icc_profile=profile)

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, "image/jpeg")

    with Image.open(BytesIO(preview)) as decoded:
        assert decoded.info.get("icc_profile") == profile


def test_oversized_color_profile_is_not_copied_into_preview() -> None:
    profile = b"x" * (images_module._MAX_ICC_PROFILE_BYTES + 1)
    image = Image.new("RGB", (600, 400), (24, 96, 180))
    output = BytesIO()
    image.save(output, format="JPEG", icc_profile=profile)

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))
    preview = _embedded_image_bytes(rendered, "image/jpeg")

    with Image.open(BytesIO(preview)) as decoded:
        assert "icc_profile" not in decoded.info


def test_preview_encode_failure_is_reported_as_an_image_omission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _image_bytes("PNG")

    def fail_save(*_args: object, **_kwargs: object) -> None:
        raise OSError("encoder unavailable")

    monkeypatch.setattr(Image.Image, "save", fail_save)

    rendered = _render_table_html(pa.table({"payload": [source]}))

    assert "PNG image omitted · preview encoding failed" in rendered
    assert '<span class="chowder-binary">' not in rendered


def test_binary_view_image_is_supported() -> None:
    binary_view = getattr(pa, "binary_view", None)
    if binary_view is None:
        pytest.skip("this PyArrow release does not expose BinaryView")
    data = _image_bytes("PNG")
    table = pa.Table.from_arrays([pa.array([data], type=binary_view())], names=["payload"])

    rendered = _render_table_html(table)

    assert "data:image/png;base64," in rendered


def test_arrow_nanosecond_timestamp_renders_without_python_conversion() -> None:
    table = pa.table(
        {
            "log_time": pa.array(
                [1_700_000_000_123_456_789],
                type=pa.timestamp("ns", tz="UTC"),
            )
        }
    )

    rendered = _render_table_html(table)

    assert "2023-11-14 22:13:20.123456789+00:00" in rendered

    class NoPythonConversion:
        is_valid = True
        type = pa.timestamp("ns", tz="UTC")
        value = 1_700_000_000_123_456_789

        def as_py(self) -> object:
            raise AssertionError("timestamp rendering must not call as_py()")

    rendered_cell = cells_module._render_arrow_cell(
        core_module._ArrowCell(NoPythonConversion()),
        context=core_module._RenderContext(128, 128),
    )
    assert "2023-11-14 22:13:20.123456789+00:00" in rendered_cell.content


def test_unavailable_arrow_timezone_does_not_mislabel_utc_wall_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(structured_module, "_arrow_timezone", lambda _name: None)
    table = pa.table(
        {
            "captured_at": pa.array(
                [1_700_000_000_123_456_789],
                type=pa.timestamp("ns", tz="Unavailable/Zone"),
            )
        }
    )

    rendered = _render_table_html(table)

    assert "1700000000123456789 ns since 1970-01-01" in rendered
    assert "timezone &#x27;Unavailable/Zone&#x27; unavailable" in rendered
    assert "2023-11-14" not in rendered


def test_polars_nanosecond_timestamp_keeps_submicrosecond_precision() -> None:
    polars = pytest.importorskip("polars")
    dataframe = polars.DataFrame(
        {"captured_at": polars.Series([1_700_000_000_123_456_789]).cast(polars.Datetime("ns"))}
    )

    rendered = _render_table_html(dataframe)

    assert "2023-11-14 22:13:20.123456789" in rendered


def test_arrow_cells_remain_deferred_until_their_rendering_limits_apply() -> None:
    table = pa.table({"payload": [b"x" * 1_000_000]})

    adapted = adapters_module._adapt_table(table, 20, 20)

    assert adapted is not None
    assert isinstance(adapted.rows[0][0], core_module._ArrowCell)


def test_oversized_arrow_image_is_omitted_without_copying_its_full_buffer() -> None:
    png_header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".ljust(24, b"\x00")
    source_limit = 1_024

    class PrefixBuffer:
        size = len(png_header)

        def to_pybytes(self) -> bytes:
            return png_header

    class OversizedBuffer:
        size = source_limit + 1

        def slice(self, offset: int, size: int) -> PrefixBuffer:
            assert offset == 0
            assert size == len(png_header)
            return PrefixBuffer()

        def to_pybytes(self) -> bytes:
            raise AssertionError("the full oversized Arrow buffer must not be copied")

    class Scalar:
        def as_buffer(self) -> OversizedBuffer:
            return OversizedBuffer()

    rendered = cells_module._render_arrow_binary(
        Scalar(),
        context=core_module._RenderContext(128, 128, source_limit),
    )

    assert "image omitted" in rendered.content
    assert f"exceeds max_image_bytes={source_limit:,}" in rendered.content


def test_admitted_arrow_image_reaches_decoder_without_a_full_buffer_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _image_bytes("PNG")

    class PrefixBuffer:
        size = min(len(source), images_module._IMAGE_SIGNATURE_BYTES)

        def to_pybytes(self) -> bytes:
            return source[: self.size]

    class Buffer:
        size = len(source)

        def slice(self, offset: int, size: int) -> PrefixBuffer:
            assert offset == 0
            assert size == PrefixBuffer.size
            return PrefixBuffer()

        def to_pybytes(self) -> bytes:
            raise AssertionError("the admitted Arrow image must not be copied eagerly")

    buffer = Buffer()
    decoded_sources: list[object] = []

    def recording_prepare(
        value: object,
        _signature: tuple[str, str],
        *,
        context: core_module._RenderContext,
    ) -> None:
        assert context.image_width == 128
        decoded_sources.append(value)
        return None

    monkeypatch.setattr(cells_module, "_prepare_raster_image", recording_prepare)

    class Scalar:
        def as_buffer(self) -> Buffer:
            return buffer

    rendered = cells_module._render_arrow_binary(
        Scalar(),
        context=core_module._RenderContext(128, 128),
    )

    assert decoded_sources == [buffer]
    assert "invalid or unsupported image data" in rendered.content


def test_read_only_image_buffer_supports_file_seek_semantics() -> None:
    with images_module._ReadOnlyBuffer(pa.py_buffer(b"abcdef")) as reader:
        assert reader.read(2) == b"ab"
        assert reader.seek(20) == 20
        assert reader.read() == b""
        assert reader.seek(-2, 2) == 4
        assert reader.read() == b"ef"


def test_large_arrow_nested_values_have_a_bounded_preview() -> None:
    table = pa.table({"values": [list(range(10_000))]})

    rendered = _render_table_html(table)

    assert '<div class="chowder-structured">[' in rendered
    for value in range(3):
        assert f"    {value}," in rendered
    assert "9999" not in rendered
    assert "…" in rendered
    assert f"Preview limited after {structured_module._MAX_STRUCTURED_NODES:,} values" in rendered
    assert len(rendered) < 30_000


def test_image_exceeding_decoded_pixel_limit_is_not_embedded() -> None:
    image = Image.new("1", (9_000, 8_000))
    output = BytesIO()
    image.save(output, format="PNG")

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()]}))

    assert '<img class="chowder-image"' not in rendered
    assert "9,000×8,000 exceeds the decoded pixel limit" in rendered


def test_cumulative_decoded_image_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _image_bytes("PNG")
    monkeypatch.setattr(images_module, "_MAX_TOTAL_DECODE_WORK_PIXELS", 11)

    rendered = _render_table_html(pa.table({"payload": [data, data]}))

    assert rendered.count('<img class="chowder-image"') == 1
    assert "display decoded-image budget reached" in rendered


def test_decoded_image_budget_accounts_for_pixel_storage_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = Image.new("RGBA", (3, 2), (24, 96, 180, 255))
    output = BytesIO()
    image.save(output, format="PNG")
    monkeypatch.setattr(images_module, "_MAX_TOTAL_DECODE_WORK_BYTES", 47)

    rendered = _render_table_html(pa.table({"payload": [output.getvalue()] * 2}))

    assert rendered.count('<img class="chowder-image"') == 1
    assert "display decoded-image budget reached" in rendered


def test_per_image_decoded_byte_limit_is_checked_before_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _image_bytes("PNG")
    monkeypatch.setattr(images_module, "_MAX_DECODED_IMAGE_BYTES", 17)

    rendered = _render_table_html(pa.table({"payload": [data]}))

    assert '<img class="chowder-image"' not in rendered
    assert "estimated decoded size 18 bytes exceeds the limit" in rendered


@pytest.mark.parametrize(
    ("mode", "bytes_per_pixel"),
    [("1", 1), ("L", 1), ("LA", 2), ("RGB", 3), ("RGBA", 4), ("I;16", 2), ("F", 4)],
)
def test_decoded_byte_estimate_tracks_pillow_mode(mode: str, bytes_per_pixel: int) -> None:
    image = Image.new(mode, (3, 2))

    assert images_module._estimated_decoded_image_bytes(image) == 6 * bytes_per_pixel


def test_cumulative_compressed_image_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _image_bytes("PNG")
    monkeypatch.setattr(images_module, "_MAX_TOTAL_IMAGE_BYTES", len(data) * 2 - 1)

    rendered = _render_table_html(pa.table({"payload": [data, data]}))

    assert rendered.count('<img class="chowder-image"') == 1
    assert "display image budget reached" in rendered


def test_large_non_image_buffer_only_renders_a_short_preview() -> None:
    payload = bytearray(b"x" * 1_000_000)

    rendered_cell = cells_module._render_cell(
        payload,
        context=core_module._RenderContext(128, 128),
    )

    assert "Binary · 1,000,000 bytes" in rendered_cell.content
    assert len(rendered_cell.content) < 200


def test_oversized_python_image_buffer_is_rejected_before_full_copy() -> None:
    class GuardedBytearray(bytearray):
        def __bytes__(self) -> bytes:
            raise AssertionError("the full oversized buffer must not be copied")

    header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".ljust(24, b"\x00")
    source_limit = 1_024
    payload = GuardedBytearray(header)
    payload.extend(b"\x00" * (source_limit + 1 - len(payload)))

    rendered_cell = cells_module._render_cell(
        payload,
        context=core_module._RenderContext(128, 128, source_limit),
    )

    assert "image omitted" in rendered_cell.content
    assert f"exceeds max_image_bytes={source_limit:,}" in rendered_cell.content


def test_row_limit_precedes_image_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bytes] = []
    real_b64encode = images_module.base64.b64encode

    def recording_b64encode(value: bytes) -> bytes:
        calls.append(value)
        return real_b64encode(value)

    monkeypatch.setattr(images_module.base64, "b64encode", recording_b64encode)
    visible = _image_bytes("PNG")
    omitted = _image_bytes("JPEG")

    rendered = _render_table_html(
        pa.table({"payload": [visible, omitted]}),
        max_rows=1,
    )

    assert len(calls) == 1
    assert "Showing 1 of 2 rows" in rendered
    assert base64.b64encode(omitted).decode("ascii") not in rendered


def test_short_long_and_multiline_strings_use_one_readable_renderer() -> None:
    long_text = "Long-form page content. " * 1_200
    table = pa.table({"content": ["short", "first line\nsecond line", long_text, None]})

    rendered = _render_table_html(table)

    assert '<div class="chowder-text">short</div>' in rendered
    assert "first line\nsecond line" in rendered
    assert "additional characters omitted" in rendered
    assert "max-height: 18rem" in rendered
    assert "white-space: pre-wrap" in rendered
    assert '<span class="chowder-null">null</span>' in rendered


@pytest.mark.parametrize("kind", ["arrow", "pandas", "polars"])
def test_visible_values_drive_compact_and_rich_column_sizing(kind: str) -> None:
    values = {
        "format": ["jpeg", "png"],
        "description": ["short", "A long description. " * 20],
        "notes": ["one line", "two\nlines"],
    }
    if kind == "arrow":
        table = pa.table(values)
    elif kind == "pandas":
        pandas = pytest.importorskip("pandas")
        table = pandas.DataFrame(values)
    else:
        polars = pytest.importorskip("polars")
        table = polars.DataFrame(values)

    rendered = _render_table_html(table)

    assert (
        '<th class="chowder-header chowder-column-compact" scope="col">'
        '<span class="chowder-header-name">format</span>' in rendered
    )
    assert (
        '<td class="chowder-cell chowder-cell-text chowder-column-compact">'
        '<div class="chowder-text">jpeg</div></td>' in rendered
    )
    assert (
        '<th class="chowder-header chowder-column-rich" scope="col">'
        '<span class="chowder-header-name">description</span>' in rendered
    )
    assert (
        '<th class="chowder-header chowder-column-rich" scope="col">'
        '<span class="chowder-header-name">notes</span>' in rendered
    )
    assert rendered.count("chowder-cell-text chowder-column-rich") == 4


def test_plain_text_layout_has_an_explicit_compact_boundary() -> None:
    compact = cells_module._render_text("x" * core_module._MAX_COMPACT_TEXT_CHARS)
    long = cells_module._render_text("x" * (core_module._MAX_COMPACT_TEXT_CHARS + 1))
    multiline = cells_module._render_text("x\ny")
    tabbed = cells_module._render_text("x\ty")

    assert compact.column_layout == "compact"
    assert long.column_layout == "rich"
    assert multiline.column_layout == "rich"
    assert tabbed.column_layout == "rich"


def test_column_sizing_never_uses_column_names() -> None:
    rendered = _render_table_html(
        pa.table(
            {
                "format": ["x" * (core_module._MAX_COMPACT_TEXT_CHARS + 1)],
                "content": ["jpeg"],
            }
        )
    )

    assert (
        '<th class="chowder-header chowder-column-rich" scope="col">'
        '<span class="chowder-header-name">format</span>' in rendered
    )
    assert (
        '<th class="chowder-header chowder-column-compact" scope="col">'
        '<span class="chowder-header-name">content</span>' in rendered
    )


def test_omitted_rows_do_not_influence_column_sizing() -> None:
    values = ["jpeg"] * core_module._DEFAULT_MAX_ROWS
    values.append("x" * (core_module._MAX_COMPACT_TEXT_CHARS + 1))

    rendered = _render_table_html(pa.table({"format": values}))

    assert (
        '<th class="chowder-header chowder-column-compact" scope="col">'
        '<span class="chowder-header-name">format</span>' in rendered
    )
    assert "Showing 20 of 21 rows" in rendered


def test_rich_cell_scrollers_fill_the_resolved_column_width() -> None:
    rendered = _render_table_html(
        pa.table({"label": [1], "text": ["long review " * 200], "details": [{"a": 1}]})
    )
    scope = render_module._DISPLAY_SCOPE_SELECTOR

    assert f"{scope} .chowder-column-compact {{\n  width: 1%;" in rendered
    assert f"{scope} .chowder-cell-null {{ white-space: nowrap; }}" in rendered
    assert (
        f"{scope} .chowder-text {{\n  box-sizing: border-box;\n  contain: inline-size;" in rendered
    )
    assert (
        "font-family: var(--jp-code-font-family, "
        "var(--vscode-editor-font-family, monospace));\n  font-size: 0.92em;" in rendered
    )
    assert "max-height: 18rem;\n  max-width: none;" in rendered
    assert "tab-size: 4;\n  white-space: pre-wrap;\n  width: 100%;\n}" in rendered
    assert (
        f"{scope} .chowder-column-compact .chowder-text {{\n"
        "  contain: none;\n  max-height: none;\n  min-width: 0;" in rendered
    )
    assert "overflow: visible;\n  white-space: nowrap;\n  width: auto;" in rendered
    assert (
        f"{scope} .chowder-structured {{\n  box-sizing: border-box;\n"
        "  contain: inline-size;" in rendered
    )
    assert "tab-size: 4;\n  white-space: pre-wrap;\n  width: 100%;\n}" in rendered
    assert "max-width: 38rem" not in rendered


def test_invalid_arrow_utf8_renders_replacement_character() -> None:
    offsets = pa.py_buffer(
        (0).to_bytes(4, "little", signed=True) + (1).to_bytes(4, "little", signed=True)
    )
    invalid_text = pa.Array.from_buffers(
        pa.string(),
        1,
        [None, offsets, pa.py_buffer(b"\xff")],
    )

    rendered = _render_table_html(pa.table({"content": invalid_text}))

    assert "�" in rendered


def test_invalid_arrow_utf8_is_not_treated_as_json() -> None:
    raw = b'{"value":"\xff"}'
    offsets = pa.py_buffer(
        (0).to_bytes(4, "little", signed=True) + len(raw).to_bytes(4, "little", signed=True)
    )
    invalid_json = pa.Array.from_buffers(
        pa.string(),
        1,
        [None, offsets, pa.py_buffer(raw)],
    )

    rendered = _render_table_html(pa.table({"content": invalid_json}))

    assert "chowder-cell-text" in rendered
    assert '<td class="chowder-cell chowder-cell-structured">' not in rendered
    assert "�" in rendered


def test_unpaired_surrogates_in_pandas_strings_are_replaced() -> None:
    pandas = pytest.importorskip("pandas")
    surrogate = chr(0xD800)
    dataframe = pandas.DataFrame({"content": pandas.Series([f"value-{surrogate}"], dtype=object)})

    rendered = _render_table_html(dataframe)

    assert surrogate not in rendered
    assert "value-�" in rendered
    rendered.encode("utf-8")


def test_long_arrow_string_reports_exact_omitted_source_bytes() -> None:
    rendered = _render_table_html(pa.table({"content": ["x" * 100_000]}))

    assert "80,000 additional source bytes omitted" in rendered


def test_long_invalid_utf8_reports_exact_omitted_source_bytes() -> None:
    size = 80_010
    offsets = pa.py_buffer(
        (0).to_bytes(4, "little", signed=True) + size.to_bytes(4, "little", signed=True)
    )
    invalid_text = pa.Array.from_buffers(
        pa.string(),
        1,
        [None, offsets, pa.py_buffer(b"\xff" * size)],
    )

    rendered = _render_table_html(pa.table({"content": invalid_text}))

    assert "60,010 additional source bytes omitted" in rendered


def test_final_escaped_cell_content_has_a_cumulative_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(render_module, "_MAX_TOTAL_CELL_CONTENT_BYTES", 256)
    table = pa.table(
        {
            "first": ["kept"],
            "expanding": ["&" * 1_000],
            "after": ["still rendered"],
        }
    )

    rendered = html.unescape(_render_table_html(table))

    assert ">kept<" in rendered
    assert "&" * 1_000 not in rendered
    assert ">still rendered<" in rendered
    assert rendered.count("Preview omitted · display output budget reached") == 1
    assert "1 cell preview omitted by display output budget" in rendered


def test_default_output_budget_bounds_escape_heavy_visible_table() -> None:
    value = "&" * core_module._MAX_TEXT_CHARS
    table = pa.table({f"column_{index}": [value] * 20 for index in range(20)})

    rendered = _render_table_html(table)

    assert "Preview omitted · display output budget reached" in rendered
    assert len(rendered.encode("utf-8")) < render_module._MAX_TOTAL_CELL_CONTENT_BYTES + 256_000


def test_structured_preview_uses_four_space_json_style_layout() -> None:
    value = {"a": 1, "b": [2, 3, 410], "c": {"d": "foo"}}
    expected = """{
    "a": 1,
    "b": [2, 3, 410],
    "c": {
        "d": "foo"
    }
}"""

    python_preview = structured_module._structured_preview(value)
    json_preview = structured_module._structured_preview(
        '{"a": 1, "b": [2, 3, 410], "c": {"d": "foo"}}'
    )

    assert python_preview == structured_module._StructuredPreview(expected, frozenset())
    assert json_preview == structured_module._StructuredPreview(expected, frozenset())


def test_escape_heavy_structured_key_uses_the_actual_output_budget() -> None:
    preview = structured_module._structured_preview({'"' * 256: 1})

    assert preview is not None
    assert preview.limits == frozenset()
    assert '\\"' * 256 in preview.text


def test_typical_large_inference_result_is_complete() -> None:
    entities = [{"entity": f"entity-{index}", "type": "person"} for index in range(100)]
    table = pa.table({"inference": [{"output": {"entities": entities}}]})

    rendered = html.unescape(_render_table_html(table))

    assert '"entity": "entity-0"' in rendered
    assert '"entity": "entity-99"' in rendered
    assert '<div class="chowder-truncated">' not in rendered


def test_structured_cells_use_plain_preformatted_wrapping() -> None:
    value = {"outer": {"description": "x" * 1_000}}
    preview = structured_module._structured_preview(value)
    rendered = _render_table_html(pa.table({"value": [value]}))

    assert preview is not None
    assert '\n        "description": "xxx' in preview.text
    assert "\n        &quot;description&quot;: &quot;xxx" in rendered
    assert "overflow-x: hidden" in rendered
    assert "overflow-y: auto" in rendered
    assert "overflow-wrap: anywhere" in rendered
    assert "white-space: pre-wrap" in rendered
    assert "chowder-entry" not in rendered
    assert "grid-template-columns" not in rendered


@pytest.mark.parametrize("kind", ["arrow", "pandas", "polars"])
def test_structured_values_share_layout_across_backends(kind: str) -> None:
    value = {"a": 1, "b": [2, 3, 410], "c": {"d": "foo"}}
    if kind == "arrow":
        obj = pa.table({"value": [value]})
    elif kind == "pandas":
        pandas = pytest.importorskip("pandas")
        obj = pandas.DataFrame({"value": pandas.Series([value], dtype=object)})
    else:
        polars = pytest.importorskip("polars")
        obj = polars.DataFrame({"value": [value]})

    rendered = html.unescape(_render_table_html(obj))

    assert "chowder-cell-structured" in rendered
    assert (
        '<th class="chowder-header chowder-column-rich" scope="col">'
        '<span class="chowder-header-name">value</span>' in rendered
    )
    assert '    "a": 1,' in rendered
    assert '    "b": [2, 3, 410],' in rendered
    assert '        "d": "foo"' in rendered


def test_arrow_lists_nested_in_pandas_structs_remain_structured() -> None:
    pytest.importorskip("pandas")
    numpy = pytest.importorskip("numpy")
    action_items = [
        "File a formal complaint with the compliance team",
        "Unsubscribe from future promotional mailings",
        "Request deletion of the profile after 24 months",
        "Provide a screenshot of the original email",
        "Contact the compliance team directly for follow-up",
    ]
    arrow = pa.table(
        {
            "analysis": [
                {
                    "output": {
                        "summary": "The customer confirmed satisfaction with the process.",
                        "action_items": action_items,
                    }
                }
            ]
        }
    )
    dataframe = arrow.to_pandas()

    assert isinstance(dataframe.loc[0, "analysis"]["output"]["action_items"], numpy.ndarray)

    rendered = html.unescape(_render_table_html(dataframe))

    assert '"action_items": [' in rendered
    for item in action_items:
        assert f'            "{item}"' in rendered
    assert "array(" not in rendered
    assert "dtype=object" not in rendered


def test_numpy_structured_arrays_are_indexed_lazily_and_bounded() -> None:
    numpy = pytest.importorskip("numpy")
    visits = 0

    class CountingArray(numpy.ndarray):
        def __new__(cls):  # type: ignore[no-untyped-def]
            return numpy.arange(10_000).view(cls)

        def __getitem__(self, index):  # type: ignore[no-untyped-def]
            nonlocal visits
            visits += 1
            return super().__getitem__(index)

        def tolist(self) -> list[object]:
            raise AssertionError("structured NumPy arrays must not be materialized")

    preview = structured_module._structured_preview({"items": CountingArray()})

    assert preview is not None and preview.truncated
    assert "nodes" in preview.limits
    assert visits <= structured_module._MAX_STRUCTURED_NODES
    assert "array(" not in preview.text


def test_numpy_nested_arrays_and_scalars_use_json_style_values() -> None:
    numpy = pytest.importorskip("numpy")
    preview = structured_module._structured_preview(
        {
            "numbers": numpy.array([[1, 2], [3, 4]]),
            "flag": numpy.bool_(True),
            "label": numpy.array("ready", dtype=object),
        }
    )

    assert preview is not None
    assert '"numbers": [\n        [1, 2],\n        [3, 4]\n    ]' in preview.text
    assert '"flag": true' in preview.text
    assert '"label": "ready"' in preview.text
    assert "np." not in preview.text
    assert "array(" not in preview.text


def test_numpy_array_cells_use_the_structured_renderer() -> None:
    pandas = pytest.importorskip("pandas")
    numpy = pytest.importorskip("numpy")
    dataframe = pandas.DataFrame(
        {"value": pandas.Series([numpy.array(["first", "second"])], dtype=object)}
    )

    rendered = html.unescape(_render_table_html(dataframe))

    assert "chowder-cell-structured" in rendered
    assert '["first", "second"]' in rendered
    assert "array(" not in rendered


def test_arrow_map_values_are_structured() -> None:
    map_values = pa.array(
        [[("a", 1), ("b", 2)]],
        type=pa.map_(pa.string(), pa.int64()),
    )
    rendered_map = html.unescape(_render_table_html(pa.table({"value": map_values})))

    assert '    "a": 1,' in rendered_map
    assert '    "b": 2' in rendered_map


def test_arrow_json_extension_values_are_structured() -> None:
    json_type = getattr(pa, "json_", None)
    if json_type is None:
        pytest.skip("PyArrow does not provide the arrow.json extension type")
    json_values = pa.array(['{"outer": {"inner": true}}'], type=json_type(pa.string()))
    rendered_json = html.unescape(_render_table_html(pa.table({"value": json_values})))

    assert '    "outer": {' in rendered_json
    assert '        "inner": true' in rendered_json


def test_arrow_container_extensions_stay_deferred_and_nested() -> None:
    conversion_calls = 0

    class DeferredListScalar(pa.ExtensionScalar):
        def as_py(self, *_args: object, **_kwargs: object) -> object:
            nonlocal conversion_calls
            conversion_calls += 1
            return [1, 2, 3]

    class DeferredListType(pa.ExtensionType):
        def __init__(self) -> None:
            super().__init__(pa.list_(pa.int64()), "chowder.test.deferred-list")

        def __arrow_ext_serialize__(self) -> bytes:
            return b""

        @classmethod
        def __arrow_ext_deserialize__(
            cls,
            _storage_type: pa.DataType,
            _serialized: bytes,
        ) -> DeferredListType:
            return cls()

        def __arrow_ext_scalar_class__(self) -> type[pa.ExtensionScalar]:
            return DeferredListScalar

    extension_type = DeferredListType()
    values = pa.ExtensionArray.from_storage(
        extension_type,
        pa.array([[1, 2, 3]], type=extension_type.storage_type),
    )
    nested = pa.StructArray.from_arrays([values], names=["items"])

    rendered = html.unescape(_render_table_html(pa.table({"value": nested})))

    assert '    "items": [1, 2, 3]' in rendered
    assert '"[1, 2, 3]"' not in rendered
    assert conversion_calls == 0


def test_arrow_fixed_shape_tensor_is_a_nested_structural_value() -> None:
    fixed_shape_tensor = getattr(pa, "fixed_shape_tensor", None)
    if fixed_shape_tensor is None:
        pytest.skip("this PyArrow release does not expose the canonical tensor type")
    tensor_type = fixed_shape_tensor(pa.int32(), [4])
    tensor = pa.ExtensionArray.from_storage(
        tensor_type,
        pa.array([[1, 2, 3, 4]], type=tensor_type.storage_type),
    )
    nested = pa.StructArray.from_arrays([tensor], names=["tensor"])

    rendered = html.unescape(_render_table_html(pa.table({"value": nested})))

    assert '    "tensor": [1, 2, 3, 4]' in rendered
    assert '"[1, 2, 3, 4]"' not in rendered


def test_arrow_scalar_extension_conversion_failure_uses_storage() -> None:
    class FailingScalar(pa.ExtensionScalar):
        def as_py(self, *_args: object, **_kwargs: object) -> object:
            raise NotImplementedError("no Python representation")

    class FailingType(pa.ExtensionType):
        def __init__(self) -> None:
            super().__init__(pa.int64(), "chowder.test.failing-scalar")

        def __arrow_ext_serialize__(self) -> bytes:
            return b""

        @classmethod
        def __arrow_ext_deserialize__(
            cls,
            _storage_type: pa.DataType,
            _serialized: bytes,
        ) -> FailingType:
            return cls()

        def __arrow_ext_scalar_class__(self) -> type[pa.ExtensionScalar]:
            return FailingScalar

    extension_type = FailingType()
    values = pa.ExtensionArray.from_storage(extension_type, pa.array([7]))
    nested = pa.StructArray.from_arrays([values], names=["inner"])

    rendered = html.unescape(
        _render_table_html(pa.table({"value": values, "nested": nested, "next": [8]}))
    )

    assert ">7<" in rendered
    assert '    "inner": 7' in rendered
    assert ">8<" in rendered
    assert structured_module._arrow_scalar_text(values[0]) == "7"


@pytest.mark.parametrize("extension_name", ["uuid", "bool8"])
def test_bounded_builtin_scalar_extensions_keep_semantic_values(extension_name: str) -> None:
    extension_factory = getattr(pa, extension_name, None)
    if extension_factory is None:
        pytest.skip(f"PyArrow does not provide the {extension_name} extension type")
    extension_type = extension_factory()
    if extension_name == "uuid":
        storage = pa.array(
            [bytes.fromhex("12345678123456781234567812345678")],
            type=extension_type.storage_type,
        )
        expected = "UUID('12345678-1234-5678-1234-567812345678')"
    else:
        storage = pa.array([1], type=extension_type.storage_type)
        expected = "True"
    values = pa.ExtensionArray.from_storage(extension_type, storage)

    rendered = html.unescape(_render_table_html(pa.table({"value": values})))

    assert f">{expected}<" in rendered


def test_unknown_scalar_extension_does_not_materialize_python_value() -> None:
    conversion_calls = 0

    class UnboundedScalar(pa.ExtensionScalar):
        def as_py(self, *_args: object, **_kwargs: object) -> object:
            nonlocal conversion_calls
            conversion_calls += 1
            return list(range(1_000_000))

    class UnboundedType(pa.ExtensionType):
        def __init__(self) -> None:
            super().__init__(pa.int8(), "chowder.test.unbounded-scalar")

        def __arrow_ext_serialize__(self) -> bytes:
            return b""

        @classmethod
        def __arrow_ext_deserialize__(
            cls,
            _storage_type: pa.DataType,
            _serialized: bytes,
        ) -> UnboundedType:
            return cls()

        def __arrow_ext_scalar_class__(self) -> type[pa.ExtensionScalar]:
            return UnboundedScalar

    extension_type = UnboundedType()
    values = pa.ExtensionArray.from_storage(extension_type, pa.array([7], type=pa.int8()))

    rendered = _render_table_html(pa.table({"value": values}))

    assert ">7<" in rendered
    assert conversion_calls == 0


def test_arrow_container_preview_failure_does_not_materialize_python_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversion_calls = 0

    class StructuredScalar:
        is_valid = True
        type = pa.list_(pa.int64())

        def as_py(self) -> object:
            nonlocal conversion_calls
            conversion_calls += 1
            return list(range(1_000_000))

    monkeypatch.setattr(structured_module, "_structured_preview", lambda _value: None)

    rendered = cells_module._render_arrow_cell(
        core_module._ArrowCell(StructuredScalar()),
        context=core_module._RenderContext(
            core_module._DEFAULT_IMAGE_WIDTH,
            core_module._DEFAULT_IMAGE_HEIGHT,
        ),
    )

    assert rendered.css_class == "chowder-cell-structured"
    assert "Structured preview unavailable" in rendered.content
    assert conversion_calls == 0


def test_oversized_arrow_json_uses_bounded_storage_without_materializing() -> None:
    json_type = getattr(pa, "json_", None)
    if json_type is None:
        pytest.skip("PyArrow does not provide the arrow.json extension type")
    value = '{"value":"' + "x" * (core_module._MAX_TEXT_CHARS * 4 + 100) + '"}'
    storage = pa.scalar(value, type=json_type(pa.string())).value

    class JsonScalar:
        is_valid = True
        type = json_type(pa.string())
        value = storage

        def as_py(self) -> object:
            raise AssertionError("oversized Arrow JSON must stay deferred")

    cell = core_module._ArrowCell(JsonScalar())

    assert structured_module._structured_preview(cell) is None

    rendered = cells_module._render_arrow_cell(
        cell,
        context=core_module._RenderContext(
            core_module._DEFAULT_IMAGE_WIDTH,
            core_module._DEFAULT_IMAGE_HEIGHT,
        ),
    )

    assert rendered.css_class == "chowder-cell-text"
    assert "additional source bytes omitted" in rendered.content


def test_inline_array_probe_bounds_misreported_list_subclasses() -> None:
    visits = 0

    class MisreportedList(list[int]):
        def __len__(self) -> int:
            return 1

        def __iter__(self):  # type: ignore[no-untyped-def]
            nonlocal visits
            while True:
                visits += 1
                yield visits

    preview = structured_module._structured_preview(MisreportedList([1, 2, 3]))

    assert preview == structured_module._StructuredPreview("[1, 2, 3]", frozenset())
    assert visits == 0


@pytest.mark.parametrize(
    "value",
    [
        "ordinary text",
        "123",
        "true",
        '"a JSON string scalar"',
        '{"incomplete":',
        "[1, 2, NaN]",
    ],
)
def test_non_container_or_invalid_json_strings_remain_plain_text(value: str) -> None:
    rendered = _render_table_html(pa.table({"value": [value]}))

    assert "chowder-cell-text" in rendered
    assert '<td class="chowder-cell chowder-cell-structured">' not in rendered


def test_json_parsing_preserves_duplicate_keys_and_number_tokens() -> None:
    preview = structured_module._structured_preview('{"a": 1e1000, "a": -0}')

    assert preview is not None
    assert preview.text.count('"a":') == 2
    assert "1e1000" in preview.text
    assert "-0" in preview.text


def test_oversized_json_string_is_not_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    value = '{"value": "' + "x" * structured_module._MAX_STRUCTURED_SOURCE_CHARS + '"}'

    def unexpected_parse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("oversized JSON must not be parsed")

    monkeypatch.setattr(structured_module.json, "loads", unexpected_parse)

    rendered = _render_table_html(pa.table({"value": [value]}))

    assert "chowder-cell-text" in rendered
    assert "additional characters omitted" in rendered


def test_deep_json_is_safely_truncated_without_failing_the_cell() -> None:
    value = "[" * 1_000 + "]" * 1_000

    rendered = _render_table_html(pa.table({"value": [value]}))

    assert "chowder-cell-structured" in rendered
    assert f"Preview limited at {structured_module._MAX_STRUCTURED_DEPTH} levels" in rendered


def test_structured_html_escapes_keys_and_values() -> None:
    value = '{"<img src=x onerror=alert(1)>": {"script": "<script>alert(2)</script>"}}'

    rendered = _render_table_html(pa.table({"value": [value]}))

    assert "<img src=x" not in rendered
    assert "<script>" not in rendered
    assert "&lt;img src=x onerror=alert(1)&gt;" in rendered
    assert "&lt;script&gt;alert(2)&lt;/script&gt;" in rendered


def test_structured_formatter_bounds_iteration_depth_and_output() -> None:
    visits = 0

    class CountingMapping(Mapping[str, int]):
        def __getitem__(self, key: str) -> int:
            return int(key)

        def __iter__(self):  # type: ignore[no-untyped-def]
            nonlocal visits
            for index in range(1_000):
                visits += 1
                yield str(index)

        def __len__(self) -> int:
            return 1_000

    deeply_nested: object = "leaf"
    for _ in range(structured_module._MAX_STRUCTURED_DEPTH + 10):
        deeply_nested = {"nested": deeply_nested}

    mapping_preview = structured_module._structured_preview(CountingMapping())
    depth_preview = structured_module._structured_preview(deeply_nested)
    escaped_preview = structured_module._structured_preview(
        {str(index): "\x00" * 5_000 for index in range(100)}
    )

    assert mapping_preview is not None and mapping_preview.truncated
    assert visits <= structured_module._MAX_STRUCTURED_NODES
    assert len(mapping_preview.text) <= structured_module._MAX_STRUCTURED_CHARS
    assert mapping_preview.text.startswith("{") and mapping_preview.text.endswith("}")
    assert depth_preview is not None and depth_preview.truncated
    assert "depth" in depth_preview.limits
    assert depth_preview.text.count("{") == depth_preview.text.count("}")
    assert escaped_preview is not None and escaped_preview.truncated
    assert "characters" in escaped_preview.limits
    assert len(escaped_preview.text) <= structured_module._MAX_STRUCTURED_CHARS


def test_arrow_structured_formatter_only_reads_bounded_children() -> None:
    visits = 0

    class Values:
        def __len__(self) -> int:
            return 1_000

        def __getitem__(self, index: int) -> pa.Scalar:
            nonlocal visits
            visits += 1
            return pa.scalar(index)

    class Scalar:
        is_valid = True
        type = pa.list_(pa.int64())
        values = Values()

        def as_py(self) -> object:
            raise AssertionError("a structured Arrow value must stay deferred")

    preview = structured_module._structured_preview(core_module._ArrowCell(Scalar()))

    assert preview is not None and preview.truncated
    assert "nodes" in preview.limits
    assert visits <= structured_module._MAX_STRUCTURED_NODES


def test_hidden_rows_and_columns_are_not_json_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    visible = '{"visible": true}'
    hidden_row = '{"hidden_row": true}'
    hidden_column = '{"hidden_column": true}'
    columns: dict[str, list[object]] = {"json": [visible, hidden_row]}
    for index in range(core_module._DEFAULT_MAX_COLUMNS - 1):
        columns[f"scalar_{index}"] = [index, index]
    columns["omitted_json"] = [hidden_column, hidden_column]
    parsed: list[str] = []
    real_loads = structured_module.json.loads

    def recording_loads(value: str, **options: object) -> object:
        parsed.append(value)
        return real_loads(value, **options)

    monkeypatch.setattr(structured_module.json, "loads", recording_loads)

    rendered = _render_table_html(pa.table(columns), max_rows=1)

    assert parsed == [visible]
    assert "Showing 1 of 2 rows" in rendered
    assert f"Showing {core_module._DEFAULT_MAX_COLUMNS} of {len(columns)} columns" in rendered


def test_markdown_syntax_remains_plain_text() -> None:
    text = """## Revenue

Revenue increased **14%** with *strong demand*.

- North America
- Europe

1. First
2. Second

[Report](https://example.com/report) and `inline_code`.

```python
print("safe")
```

| Region | Revenue |
| --- | ---: |
| Europe | 6 |
"""

    rendered = _render_table_html(pa.table({"content": [text]}))

    assert "## Revenue" in rendered
    assert "**14%**" in rendered
    assert "- North America" in rendered
    assert "[Report](https://example.com/report)" in rendered
    assert "`inline_code`" in rendered
    assert "<h2>" not in rendered
    assert "<strong>" not in rendered
    assert '<a href="https://example.com/report">' not in rendered


def test_plain_strings_preserve_markdown_like_characters_and_whitespace() -> None:
    values = [
        r"C:\Users\example-user\_tmp\*.pdf",
        "---",
        "    four-space indent line",
        "1. alpha\n2. beta",
    ]

    rendered = _render_table_html(pa.table({"content": values}))

    assert all(value in rendered for value in values)
    assert "<hr" not in rendered
    assert "<ol>" not in rendered
    assert "<pre>" not in rendered


def test_strings_cannot_inject_html_scripts_handlers_or_remote_images() -> None:
    malicious = """<script>alert(1)</script>
<img src=x onclick="alert(2)">
[click](javascript:alert(3))
![remote](https://example.com/tracker.png)
"""

    rendered = _render_table_html(pa.table({"content": [malicious]}))

    assert "<script" not in rendered
    assert "<img src=x" not in rendered
    assert 'href="javascript:' not in rendered
    assert 'src="https://example.com/tracker.png"' not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "[click](javascript:alert(3))" in rendered
    assert "![remote](https://example.com/tracker.png)" in rendered


def test_headers_and_ordinary_html_characters_are_escaped() -> None:
    table = pa.table({"<header>": ["<b>not HTML</b> & safe"]})

    rendered = _render_table_html(table)

    assert "&lt;header&gt;" in rendered
    assert "&lt;b&gt;not HTML&lt;/b&gt; &amp; safe" in rendered
    assert "<b>not HTML</b>" not in rendered


def test_scalars_nulls_and_nested_values_are_safe() -> None:
    table = pa.table(
        {
            "integer": [42],
            "floating": [3.5],
            "boolean": [True],
            "missing": [None],
            "nested": [[1, 2, 3]],
        }
    )

    rendered = _render_table_html(table)

    assert ">42<" in rendered
    assert ">3.5<" in rendered
    assert ">True<" in rendered
    assert '<span class="chowder-null">null</span>' in rendered
    assert "[1, 2, 3]" in rendered


def test_zero_rows() -> None:
    table = pa.table({"payload": pa.array([], type=pa.binary())})

    rendered = _render_table_html(table)

    assert "No rows" in rendered
    assert "0 rows" in rendered


def test_custom_image_dimensions() -> None:
    rendered = _render_table_html(
        pa.table({"payload": [_image_bytes("PNG")]}),
        image_width=96,
        image_height=72,
    )

    assert "max-width: 96px; max-height: 72px" in rendered


def test_max_image_bytes_configures_the_per_source_limit() -> None:
    source = _image_bytes("PNG")
    table = pa.table({"payload": [source]})

    omitted = _render_table_html(table, max_image_bytes=len(source) - 1)
    rendered = _render_table_html(table, max_image_bytes=len(source))

    assert "PNG image omitted" in omitted
    assert f"source size {len(source):,} bytes" in omitted
    assert f"exceeds max_image_bytes={len(source) - 1:,}" in omitted
    assert '<img class="chowder-image"' in rendered


def test_default_source_image_limit_is_32_mib() -> None:
    assert core_module._DEFAULT_MAX_IMAGE_BYTES == 2**25


@pytest.mark.parametrize(
    ("argument", "value", "error"),
    [
        ("max_rows", -1, ValueError),
        ("max_rows", True, TypeError),
        ("max_rows", core_module._MAX_VISIBLE_ROWS + 1, ValueError),
        ("max_columns", 0, ValueError),
        ("max_columns", True, TypeError),
        ("max_columns", core_module._MAX_VISIBLE_COLUMNS + 1, ValueError),
        ("image_width", 0, ValueError),
        ("image_height", 1.5, TypeError),
        ("max_image_bytes", 0, ValueError),
        ("max_image_bytes", True, TypeError),
    ],
)
def test_display_options_are_validated(
    argument: str, value: object, error: type[Exception]
) -> None:
    options = {argument: value}
    with pytest.raises(error):
        _render_table_html(pa.table({"x": [1]}), **options)  # type: ignore[arg-type]


def test_css_is_scoped_to_chowder_output() -> None:
    rendered = _render_table_html(pa.table({"x": [1]}))
    css = rendered.split("</style>", 1)[0]

    assert render_module._DISPLAY_SCOPE_SELECTOR in css
    assert "\n.chowder-display {" not in css
    expected_root = (
        f'<div class="chowder-display" data-chowder-display="{render_module._DISPLAY_STYLE_TOKEN}">'
    )
    assert expected_root in rendered
    assert "\ntable {" not in css
    assert "\ntd {" not in css
    assert "\nimg {" not in css
    assert "\npre {" not in css


def test_html_is_emitted_through_ipython(monkeypatch: pytest.MonkeyPatch) -> None:
    emitted: list[object] = []
    ipython = SimpleNamespace(
        HTML=lambda value: ("html", value),
        display=emitted.append,
    )
    monkeypatch.setattr(api_module, "_ipython_display_module", lambda: ipython)

    api_module._display_html("<p>preview</p>", object())

    assert emitted == [("html", "<p>preview</p>")]


def test_ordinary_objects_are_emitted_through_ipython(monkeypatch: pytest.MonkeyPatch) -> None:
    emitted: list[object] = []
    ipython = SimpleNamespace(display=emitted.append)
    monkeypatch.setattr(api_module, "_ipython_display_module", lambda: ipython)
    value = {"ordinary": "object"}

    api_module._display_normally(value)

    assert emitted == [value]


def test_public_display_emits_generated_html(monkeypatch: pytest.MonkeyPatch) -> None:
    emitted: list[str] = []
    monkeypatch.setattr(
        api_module,
        "_display_html",
        lambda rendered_html, fallback: emitted.append(rendered_html),
    )

    result = chowder.display(pa.table({"x": [1], "hidden": [2]}), max_columns=1)

    assert result is None
    assert len(emitted) == 1
    assert '<div class="chowder-display" data-chowder-display="' in emitted[0]
    assert ">hidden</span>" not in emitted[0]
    assert "Showing 1 of 2 columns" in emitted[0]


def test_public_display_enforces_the_visible_row_ceiling() -> None:
    with pytest.raises(ValueError, match="max_rows must be at most 256"):
        chowder.display(
            pa.table({"x": [1]}),
            max_rows=core_module._MAX_VISIBLE_ROWS + 1,
        )


def test_unsupported_object_delegates_to_normal_display(monkeypatch: pytest.MonkeyPatch) -> None:
    displayed: list[object] = []
    value = {"ordinary": "object"}
    monkeypatch.setattr(api_module, "_display_normally", displayed.append)

    result = chowder.display(value)

    assert result is None
    assert displayed == [value]


def test_relation_is_not_materialized_by_display(monkeypatch: pytest.MonkeyPatch) -> None:
    displayed: list[object] = []
    monkeypatch.setattr(api_module, "_display_normally", displayed.append)
    with chowder.Engine(progress=False) as engine:
        relation = engine.sql("SELECT 1 AS value")
        pending = relation._pending

        chowder.display(relation)

        assert displayed == [relation]
        assert relation._pending is pending


_HEADER_LABEL = re.compile(
    r'<span class="chowder-header-name">(?P<name>.*?)</span>'
    r'(?:<span class="chowder-header-type"(?: title="(?P<title>[^"]*)")?>(?P<type>.*?)</span>)?'
    r"</th>"
)


def _header_labels(rendered: str) -> dict[str, tuple[str | None, str | None]]:
    """Map each header name to its inline type label and hover text, ``None`` when absent."""
    return {
        html.unescape(match["name"]): (
            None if match["type"] is None else html.unescape(match["type"]),
            None if match["title"] is None else html.unescape(match["title"]),
        )
        for match in _HEADER_LABEL.finditer(rendered)
    }


def test_headers_label_columns_with_canonical_sql_types() -> None:
    table = pa.table(
        {
            "source": pa.array(["a.pdf"], type=pa.large_string()),
            "page_number": pa.array([1], type=pa.int64()),
            "image": pa.array([b"\x00"], type=pa.large_binary()),
            "score": pa.array([0.5], type=pa.float32()),
            "seen": pa.array([0], type=pa.timestamp("us", tz="UTC")),
            "tags": pa.array([["x"]], type=pa.list_(pa.string())),
            "bbox": pa.array([[0.0, 0.0, 1.0, 1.0]], type=pa.list_(pa.float64(), 4)),
        }
    )

    rendered = _render_table_html(table)
    labels = _header_labels(rendered)

    assert {name: label for name, (label, _) in labels.items()} == {
        "source": "VARCHAR",
        "page_number": "BIGINT",
        "image": "BINARY",
        "score": "FLOAT",
        "seen": "TIMESTAMP_TZ(6, 'UTC')",
        "tags": "ARRAY<VARCHAR>",
        "bbox": "DOUBLE[4]",
    }
    assert all(title is None for _, title in labels.values())
    assert (
        '<th class="chowder-header chowder-column-compact" scope="col">'
        '<span class="chowder-header-name">page_number</span>'
        '<span class="chowder-header-type">BIGINT</span></th>'
    ) in rendered


def test_nested_types_are_labeled_by_their_top_level_keyword() -> None:
    envelope = pa.struct(
        [
            ("output", pa.bool_()),
            ("confidence", pa.float32()),
            ("error", pa.string()),
            ("input_tokens", pa.int64()),
            ("model", pa.string()),
        ]
    )
    block = pa.struct(
        [("kind", pa.string()), ("text", pa.string()), ("bbox", pa.list_(pa.float64(), 4))]
    )
    table = pa.table(
        {
            "verdict": pa.array([None], type=envelope),
            "blocks": pa.array([None], type=pa.list_(block)),
            "grid": pa.array([None], type=pa.list_(block, 2)),
            "lookup": pa.array([None], type=pa.map_(pa.string(), block)),
            "pair": pa.array([None], type=pa.struct([("a", pa.int64())])),
        }
    )

    rendered = _render_table_html(table)
    labels = _header_labels(rendered)

    assert labels == {
        "verdict": ("STRUCT", None),
        "blocks": ("ARRAY<STRUCT>", None),
        "grid": ("STRUCT[2]", None),
        "lookup": ("MAP(VARCHAR, STRUCT)", None),
        "pair": ("STRUCT", None),
    }
    assert "output BOOLEAN" not in rendered
    assert 'class="chowder-header-type" title=' not in rendered


def test_type_labels_escape_markup_and_omit_field_names() -> None:
    nested = pa.struct([("<b>x</b>", pa.int64()), ("y", pa.string())])
    table = pa.table(
        {
            "cell": pa.array([None], type=nested),
            "tags": pa.array([None], type=pa.list_(pa.string())),
        }
    )

    rendered = _render_table_html(table)

    assert "<b>x</b>" not in rendered
    assert "x&lt;/b&gt;" not in rendered
    assert '<span class="chowder-header-type">STRUCT</span>' in rendered
    assert '<span class="chowder-header-type">ARRAY&lt;VARCHAR&gt;</span>' in rendered


def test_oversized_type_spellings_are_bounded() -> None:
    fields = [(f"field_{index:04d}", pa.int64()) for index in range(600)]
    zone = "Antarctica/" + "Station_" * 12
    table = pa.table(
        {
            "wide": pa.array([None], type=pa.struct(fields)),
            "seen": pa.array([0], type=pa.timestamp("ns", tz=zone)),
        }
    )

    rendered = _render_table_html(table)
    labels = _header_labels(rendered)

    assert labels["wide"] == ("STRUCT", None)
    assert "field_0000" not in rendered
    seen, title = labels["seen"]
    assert title is None
    assert seen is not None
    assert len(seen) == core_module._MAX_INLINE_TYPE_CHARS
    assert seen.startswith("TIMESTAMP_TZ(9, 'Antarctica/Station_") and seen.endswith("…")


def test_deep_schema_omits_type_labels_before_calling_the_native_formatter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chowder._native as native

    deeply_nested = pa.int64()
    for _ in range(schema_module._MAX_SCHEMA_TYPE_DEPTH + 1):
        deeply_nested = pa.list_(deeply_nested)
    table = pa.Table.from_arrays([pa.array([], type=deeply_nested)], names=["nested"])

    def unexpected_formatter(_schema: object) -> list[str]:
        raise AssertionError("an over-budget schema must not enter the recursive native formatter")

    monkeypatch.setattr(native, "format_sql_types", unexpected_formatter)

    rendered = _render_table_html(table, max_rows=0)

    assert _header_labels(rendered) == {"nested": (None, None)}
    assert "No rows" in rendered


def test_type_labels_follow_the_visible_column_slice() -> None:
    table = pa.table({"a": ["x"], "b": [1], "c": [1.5]})

    labels = _header_labels(_render_table_html(table, max_columns=2))

    assert labels == {"a": ("VARCHAR", None), "b": ("BIGINT", None)}


def test_type_labels_are_omitted_when_the_formatter_declines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chowder._native as native

    def refuse(schema: object) -> list[str]:
        raise TypeError("no formatter")

    monkeypatch.setattr(native, "format_sql_types", refuse)

    rendered = _render_table_html(pa.table({"a": [1]}))

    assert '<span class="chowder-header-type"' not in rendered
    assert '<span class="chowder-header-name">a</span></th>' in rendered
    assert '<span class="chowder-scalar">1</span>' in rendered


def test_polars_headers_use_the_same_canonical_types() -> None:
    polars = pytest.importorskip("polars")
    frame = polars.DataFrame({"name": ["a"], "count": [1], "ratio": [0.5], "tags": [["x"]]})

    labels = _header_labels(_render_table_html(frame))

    assert {name: label for name, (label, _) in labels.items()} == {
        "name": "VARCHAR",
        "count": "BIGINT",
        "ratio": "DOUBLE",
        "tags": "ARRAY<VARCHAR>",
    }


def test_pandas_headers_label_only_dtype_determined_types() -> None:
    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame(
        {
            "count": pandas.Series([1], dtype="int64"),
            "flag": pandas.Series([True], dtype="boolean"),
            "note": pandas.Series(["x"], dtype=pandas.ArrowDtype(pa.string())),
            "seen": pandas.Series(pandas.to_datetime(["2024-01-01"]), dtype="datetime64[ns]"),
            "kind": pandas.Series(["a"], dtype="category"),
            "mixed": pandas.Series([b"\x00"], dtype=object),
        }
    )

    labels = _header_labels(_render_table_html(frame))

    assert {name: label for name, (label, _) in labels.items()} == {
        "count": "BIGINT",
        "flag": "BOOLEAN",
        "note": "VARCHAR",
        "seen": "TIMESTAMP(9)",
        "kind": "VARCHAR",
        "mixed": None,
    }


def test_pandas_duplicate_column_names_keep_positional_type_labels() -> None:
    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame([[1, b"\x00"]], columns=["a", "a"])
    assert frame.dtypes.iloc[1].kind == "O"

    rendered = _render_table_html(frame)

    assert rendered.count('<span class="chowder-header-name">a</span>') == 2
    assert (
        '<span class="chowder-header-name">a</span>'
        '<span class="chowder-header-type">BIGINT</span></th>'
    ) in rendered
    assert '<span class="chowder-header-name">a</span></th>' in rendered


@pytest.mark.parametrize(
    ("spelling", "expected"),
    [
        ("BIGINT", "BIGINT"),
        ("ARRAY<VARCHAR>", "ARRAY<VARCHAR>"),
        ("TIMESTAMP_TZ(6, 'UTC')", "TIMESTAMP_TZ(6, 'UTC')"),
        ("STRUCT", "STRUCT"),
        ("STRUCT<\n    output BOOLEAN,\n    input_tokens BIGINT\n>", "STRUCT"),
        ("STRUCT<\n    a BIGINT\n>[4]", "STRUCT[4]"),
        ("ARRAY<STRUCT<\n        kind VARCHAR,\n        bbox DOUBLE[4]\n    >>", "ARRAY<STRUCT>"),
        ("MAP(VARCHAR, ARRAY<STRUCT<\n        a BIGINT\n    >>)", "MAP(VARCHAR, ARRAY<STRUCT>)"),
        (
            'STRUCT<\n    "odd>name" VARCHAR,\n    b STRUCT<\n        c DECIMAL(3, 1)\n    >\n>',
            "STRUCT",
        ),
        ("UNION(\n    a BIGINT,\n    b VARCHAR\n)", "UNION"),
        ("STRUCT<a BIGINT, b VARCHAR", "STRUCT"),
        ("ARRAY<ARRAY<VARCHAR> >[3]", "ARRAY<ARRAY<VARCHAR> >[3]"),
        ("TIMESTAMP_TZ(9, 'STRUCT<not a struct>')", "TIMESTAMP_TZ(9, 'STRUCT<not a struct>')"),
    ],
)
def test_high_level_sql_type_collapses_struct_and_union_bodies(
    spelling: str, expected: str
) -> None:
    assert schema_module._high_level_sql_type(spelling) == expected
