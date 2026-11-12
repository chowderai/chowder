"""Canonical Arrow schemas for visual sources.

``read_images`` is encoded-image grain: one file is one row. ``read_videos`` is sampled-window
grain: each row is one temporal window with a representative encoded JPEG image. They share the
visual payload fields, but not synthetic positional fields—a still image is not forced to pretend
it is frame zero of a one-frame video.

One ``read_images`` row:

  - ``source``      utf8   full path / URI of the source file (local path, or
                           the client-supplied ``s3://`` / ``hf://`` … name).
  - ``image``       large_binary  the ENCODED image bytes (the original file
                           bytes for a still; a JPEG-encoded frame for video).
                           ``large_binary`` (int64 offsets) so a batch of large
                           frames can't overflow a 2 GiB int32 offset buffer.
  - ``format``      utf8   the probed encoding — ``jpeg`` / ``png`` / ``webp``
                           / ``gif`` / ``bmp`` / ``tiff`` … (from the bytes'
                           header, NOT the filename extension). ``null`` if the
                           bytes couldn't be recognized.
  - ``width``       int32  pixel width from the header (``null`` if unprobed).
  - ``height``      int32  pixel height from the header (``null`` if unprobed).
  - ``size_bytes``  int64  the encoded byte length (== ``len(image)``).
  - ``metadata``    struct  the media diagnostics trait (``MEDIA_METADATA_TYPE``):
                           ``error`` is ``null`` iff every projected payload was
                           produced. A still that can't be read as an image
                           keeps its row and bytes with the probe's message.

A ``read_videos`` row adds the sampled-window coordinates, ``frame_timestamp_s``,
``image_content_id``, and ``transcript``. A window with no decodable frame is a
PLACEHOLDER row: empty ``image``, ``null`` probe fields and ``image_content_id``,
and ``error`` saying so. ``transcript`` is ``null`` when it could not be produced
(reason in ``error``) and an empty list when no speech started in the window.
A frame failure precedes a transcript failure in ``error``. See
``python/chowder/arrow/schema.py``.
"""

from __future__ import annotations

import pyarrow as pa

from chowder.arrow.schema import (
    MEDIA_METADATA_TYPE,
    _validate_columns,
    source_fields,
    temporal_window_fields,
)

VISUAL_PAYLOAD_FIELDS: tuple[pa.Field, ...] = (
    pa.field("image", pa.large_binary()),
    pa.field("format", pa.string()),
    pa.field("width", pa.int32()),
    pa.field("height", pa.int32()),
    pa.field("size_bytes", pa.int64()),
)
"""Canonical encoded-visual payload shared by still images and sampled video windows."""

IMAGE_SCHEMA: pa.Schema = pa.schema(
    [*source_fields(), *VISUAL_PAYLOAD_FIELDS, pa.field("metadata", MEDIA_METADATA_TYPE)]
)

IMAGE_COLUMN_NAMES: tuple[str, ...] = tuple(IMAGE_SCHEMA.names)

TRANSCRIPT_SEGMENT_TYPE: pa.DataType = pa.struct(
    [
        pa.field("start_s", pa.float64()),
        pa.field("end_s", pa.float64()),
        pa.field("text", pa.string()),
    ]
)
"""One transcribed audio segment — whisper's own timestamped span (``start_s``→``end_s``, seconds)
and its ``text``. The aural analog of ``PAGE_SCHEMA.BLOCK_TYPE``."""

# Video rows represent temporal windows, while `image_content_id` identifies derived frame bytes.
SAMPLED_VISUAL_FIELDS: tuple[pa.Field, ...] = (
    *temporal_window_fields(),
    pa.field("frame_timestamp_s", pa.float64()),
    pa.field("image_content_id", pa.string()),
    *VISUAL_PAYLOAD_FIELDS,
    pa.field("transcript", pa.list_(TRANSCRIPT_SEGMENT_TYPE)),
    pa.field("metadata", MEDIA_METADATA_TYPE),
)
"""Canonical sampled-window visual fields for finite videos."""

VIDEO_SCHEMA: pa.Schema = pa.schema(
    [
        *source_fields(),
        *SAMPLED_VISUAL_FIELDS,
    ]
)

VIDEO_COLUMN_NAMES: tuple[str, ...] = tuple(VIDEO_SCHEMA.names)


def validate_image_columns(columns: list[str] | None) -> list[str]:
    """Validate/normalize a ``read_images`` projection against ``IMAGE_SCHEMA``."""
    return _validate_columns(columns, IMAGE_COLUMN_NAMES)


def validate_video_columns(columns: list[str] | None) -> list[str]:
    """Validate/normalize a sampled-window ``read_videos`` projection."""
    return _validate_columns(columns, VIDEO_COLUMN_NAMES)
