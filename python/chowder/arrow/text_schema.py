"""Canonical Arrow schema for chowder's text line-grain output (``read_text``).

Sibling of ``chowder.arrow.schema`` (document pages) and ``chowder.arrow.image_schema`` (visual
media). The unifying row grain is a **line** — the textual analog of a page/window:
``read_text('logs/*.txt')``
streams one row per line of every matching ``.txt`` / ``.log`` file (see ``TEXT_EXTS`` in
``chowder.arrow._source_kinds``).

read_text is a DataFusion-native custom file source. It reads incrementally through ``object_store``
and splits newline-aligned byte ranges when ``line_number`` is not needed. If the exact per-file
ordinal is projected or filtered, it keeps the file whole and lets DataFusion conditionally fan out
whole record batches instead. Memory is bounded by a byte chunk plus the longest line, and ``LIMIT``
is pushed into the native scan.

The schema composes the same source provenance trait as the other fixed-schema readers:

  - ``source``      utf8   full path / URI of the source file (Ray's ``path`` column).
  - ``line_number`` int64  1-based SQL-facing ordinal of this line within its source.
  - ``content``     utf8   the line's text, without its trailing newline (``\\n`` or ``\\r\\n``).
                           Decoded UTF-8 (BOM stripped, undecodable bytes → U+FFFD, never an error).

``line_count`` remains omitted: ``count(*)`` supplies it without repeating a file-level total on
every row. No whole-source identity is exposed because computing one would require reading all
bytes before the first line and defeat the reader's streaming contract.
"""

from __future__ import annotations

import pyarrow as pa

from chowder.arrow.schema import _validate_columns, source_fields

TEXT_SCHEMA: pa.Schema = pa.schema(
    [
        *source_fields(),
        pa.field("line_number", pa.int64()),
        pa.field("content", pa.string()),
    ]
)

TEXT_COLUMN_NAMES: tuple[str, ...] = tuple(TEXT_SCHEMA.names)


def validate_text_columns(columns: list[str] | None) -> list[str]:
    """Validate/normalize a ``read_text`` projection against ``TEXT_SCHEMA``."""
    return _validate_columns(columns, TEXT_COLUMN_NAMES)
