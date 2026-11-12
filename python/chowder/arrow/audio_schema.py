"""Canonical Arrow schema for chowder's audio window-grain output (``read_audio``).

Sibling of ``chowder.arrow.image_schema`` (visual media) and ``chowder.arrow.schema`` (document
pages). The unifying row grain is a **window** — a ``window_s``-second slice of the timeline, the
SAME knob ``read_videos`` samples frames with (one uniform temporal grid across multimodal). A file
yields ``ceil(duration / window_s)`` window rows, so:

  - ``count(*)`` is cheap — the window count comes from the container's DURATION header, no decode
    and no transcription (the lazy-to-query-granularity moat);
  - a file is never silently dropped for lack of speech — a silent/music clip still emits its window
    rows, each with an empty ``transcript``;
  - long recordings don't become one giant row — they chunk into ``window_s``-second windows.

``transcript`` is the aural content from the selected transcription backend, projection-gated:
a query that doesn't select it never runs Whisper. ``UNNEST(transcript)`` recovers the individual
timestamped segments (the page→blocks pattern). See ``python/chowder/arrow/audio_schema.py``.

One row per window:

  - ``source``       utf8    path / URI of the audio file.
  - ``window_number`` int64   1-based SQL-facing ordinal of this window within the file.
  - ``window_count``  int64   total windows in the file = ``ceil(duration / window_s)``.
  - ``start_s``      float64 window start in seconds (``(window_number - 1) × window_s``).
  - ``end_s``        float64 window end (``min(window_number × window_s, duration_s)``).
  - ``duration_s``   float64 the file's full duration.
  - ``transcript``   list<struct{start_s, end_s, text}>  the aural segments (whisper's own
                             spans) that START in this window; empty when no speech does, and
                             ``null`` when the transcript could not be produced for this file.
  - ``metadata``     struct{error}  the media diagnostics trait (``MEDIA_METADATA_TYPE``):
                             ``error`` is ``null`` iff every projected payload was produced —
                             here, why ``transcript`` is ``null``. Projecting ``metadata`` alone
                             never runs transcription.
"""

from __future__ import annotations

import pyarrow as pa

from chowder.arrow.image_schema import TRANSCRIPT_SEGMENT_TYPE
from chowder.arrow.schema import (
    MEDIA_METADATA_TYPE,
    _validate_columns,
    source_fields,
    temporal_window_fields,
)

AUDIO_SCHEMA: pa.Schema = pa.schema(
    [
        *source_fields(),
        *temporal_window_fields(),
        pa.field("transcript", pa.list_(TRANSCRIPT_SEGMENT_TYPE)),
        pa.field("metadata", MEDIA_METADATA_TYPE),
    ]
)

AUDIO_COLUMN_NAMES: tuple[str, ...] = tuple(AUDIO_SCHEMA.names)


def validate_audio_columns(columns: list[str] | None) -> list[str]:
    """Validate/normalize a ``read_audio`` projection against ``AUDIO_SCHEMA``."""
    return _validate_columns(columns, AUDIO_COLUMN_NAMES)
