"""Canonical Arrow schema for chowder's page-grain output.

This is the single source of truth for the columns chowder emits over
the Arrow boundary (the DataFusion engine, the Flight server, and the
pure-Python API). Engine-specific glue must not redefine these — they
read the schema off the Arrow stream.

The table is an analytical base table (denormalized, write-once,
read-optimized — see ``python/chowder/arrow/schema.py``): page is the row,
the one-to-many page→blocks relation is a nested ``list<struct>``
column (not a join, not a row-explosion — ``UNNEST(blocks)`` serves the
block grain), and ``content`` is a materialized rendering of ``blocks``
(write-once means the two can't desync). **Source of truth = blocks.**

An admitted document whose page tree cannot be opened contributes one document-failure row:
``source`` is retained, ``page_number`` and ``page_count`` are NULL (unknown), ``content`` is
empty, ``blocks`` is empty, ``incomplete`` is true, and ``metadata.routing`` / ``metadata.error``
report FAILED and the failure reason. It is never cached. Metadata-only scans retain this row
and the exact ``count(*)`` probe counts it. Page predicates follow normal SQL NULL semantics.
Openable documents retain the page-grain contract below; a valid zero-page document stays empty.

One row per page:

  - ``source``       utf8   full path of the source document (local
                            filesystem path, or the client-supplied
                            name/URL — e.g. ``s3://…`` — on the blob path)
  - ``page_number``  int64  1-based SQL-facing page ordinal (GLOBAL — consistent
                            across the shards of a large document)
  - ``page_count``   int64  the source document's total page count. NOTE:
                            a complete, unfiltered scan of one openable
                            document emits exactly one row per page, so
                            ``count(*) == page_count`` for that scan
                            (a page that errors or is dropped is emitted as a
                            flagged placeholder row, not silently lost). This
                            is what makes ``count(*)`` cheap + exact from the
                            page-count probe (no parse). ``incomplete`` and ``metadata['error']``
                            identify
                            failures within an emitted unit. LIMIT/page ceilings
                            can produce a prefix; missing later shards can also
                            require comparing source coverage with ``page_count``. See
                            lazy-to-query-granularity.md.
  - ``content``      utf8   page-local markdown rendering of ``blocks``.
                            Structural blocks are blank-line-separated;
                            detected paragraph continuations within this
                            page join with a space. A continuation from the
                            next page stays in that next page's row.
  - ``blocks``       list<struct>  the page's content blocks in READING
                            ORDER (list position = order) — the
                            intelligently-derived page chunks. Fields:
                              - ``kind``  utf8   closed vocabulary
                                (``ContentBlock.kind``: text /
                                section_header / table / picture /
                                page_header / list_item / …)
                              - ``content``  utf8  the block's rendered
                                markdown fragment — the SAME
                                materialization used to compose page-level
                                ``content`` (composition may space-join
                                continuation fragments rather than simply
                                inserting ``\n\n``): tables and document_index
                                render from the structured grid,
                                headings carry their #-prefix, a bare
                                picture is the ``<!-- image -->``
                                placeholder; ``""`` when the block has
                                nothing renderable
                              - ``bbox``  list<float64>[4]  PDF points,
                                ``(l, b, r, t)``, bottom-left origin,
                                y-up — DPI-independent
                              - ``has_ocr``  bool  any of this block's text
                                came from OCR rather than the PDF text layer
                              - ``repeated_boilerplate``  bool  flagged
                                by the cross-page demote pass as a
                                repeated running header/footer (rendered
                                faithfully; filter on this to dedup)
  - ``has_table``    bool   any ``kind == 'table'`` block
  - ``has_image``    bool   any ``kind == 'picture'`` block
  - ``has_ocr``      bool   any ``blocks.has_ocr`` block (a scanned or
                            partly scanned page)
  - ``incomplete``   bool   this row's emission unit (the document, or
                            one shard of a >CHOWDER_SHARD_PAGES document) is
                            known-partial: budget-truncated (LIMIT
                            pushdown), or it contains ≥1 page that failed /
                            was dropped (emitted as a placeholder row with
                            ``metadata['error']`` set, so the page count
                            stays exact); never cached. ``WHERE incomplete``
                            is the cheap doc/shard-grain "is this document
                            trustworthy" check; the exact failed pages are
                            ``WHERE metadata['error'] IS NOT NULL``.
  - ``metadata``     struct  run diagnostics: how Chowder processed the page,
                            as opposed to what the page contains. These may
                            differ between two runs of the same query, which
                            is why they are not top-level columns. A typed
                            struct, not JSON, so ``metadata['field']`` works
                            in chowder SQL (DataFusion-core ships no JSON
                            functions). Fields:
                              - ``routing``   utf8     producing code path:
                                FAST / HYBRID / EMPTY / FAILED (a backfilled
                                placeholder for a page that errored or was
                                dropped — empty content)
                              - ``error``     utf8     NULL on every page
                                that was actually produced; on a FAILED
                                placeholder, a human-readable reason,
                                ``<step>: <ExceptionType>: <message>``
                                (see ``failure_message`` in
                                ``src/pdf/parse/parse_types.rs``). The
                                batch builder enforces the pairing: a
                                FAILED page must carry ``error``, a
                                produced page must not, and an envelope
                                holding a FAILED page must be
                                ``incomplete``. Shares
                                its NULL-iff-produced contract with the
                                ``metadata.error`` of ``read_images`` and
                                ``read_videos``.
                              - ``n_chars``   int32    shared pdfium
                                geometry-bearing glyph count for FAST and
                                HYBRID;
                                0 on EMPTY and FAILED rows
                              - ``elapsed_s`` float64  per-page processing
                                time reported by the worker
                              - ``cached``    bool     row came from the
                                external Arrow IPC result cache

Column-versus-``metadata`` placement and the reason ``blocks`` publishes a
``has_ocr`` boolean rather than the internal provenance enum are documented
once, in ``python/chowder/arrow/schema.py`` ("Column versus ``metadata``
placement").

Sharding is deliberately NOT exposed: shard boundaries are a function
of a parse-time config knob (``CHOWDER_SHARD_PAGES``), not a fact about the
document. ``page_number`` / ``page_count`` / ``incomplete`` carry everything
semantically real; the one shard-grain nuance is that ``incomplete`` is
stamped per emission unit (documented above).
"""

from __future__ import annotations

from collections.abc import Callable

import pyarrow as pa

BLOCK_TYPE: pa.DataType = pa.struct(
    [
        pa.field("kind", pa.string()),
        pa.field("content", pa.string()),
        pa.field("bbox", pa.list_(pa.float64(), 4)),
        pa.field("has_ocr", pa.bool_()),
        pa.field("repeated_boilerplate", pa.bool_()),
    ]
)
"""One content block (see the module docstring for field semantics)."""

METADATA_TYPE: pa.DataType = pa.struct(
    [
        pa.field("routing", pa.string()),
        pa.field("error", pa.string()),
        pa.field("n_chars", pa.int32()),
        pa.field("elapsed_s", pa.float64()),
        pa.field("cached", pa.bool_()),
    ]
)
"""Run diagnostics (typed struct — queryable via ``metadata['field']``)."""

MEDIA_METADATA_TYPE: pa.DataType = pa.struct(
    [
        pa.field("error", pa.string()),
    ]
)
"""The diagnostics trait shared by the image, video, and audio readers: ``metadata.error`` is
``NULL`` iff every projected payload of the row was produced, and otherwise a human-readable
reason. The row itself is always emitted, so ``count(*)`` never drifts from a content projection."""

SOURCE_FIELDS: tuple[pa.Field, ...] = (pa.field("source", pa.string()),)
"""Canonical source provenance, in canonical column order.

Content hashes are deliberately not part of source schemas: a whole-source digest would force
streaming readers to consume every byte before emitting their first row. Hashes used by internal
caches remain private implementation details.
"""

TEMPORAL_WINDOW_FIELDS: tuple[pa.Field, ...] = (
    pa.field("window_number", pa.int64()),
    pa.field("window_count", pa.int64()),
    pa.field("start_s", pa.float64()),
    pa.field("end_s", pa.float64()),
    pa.field("duration_s", pa.float64()),
)
"""Canonical sampled-window coordinates, shared by video, audio, and streams."""


def source_fields() -> list[pa.Field]:
    """A fresh list of the canonical finite-source provenance fields."""
    return list(SOURCE_FIELDS)


def temporal_window_fields() -> list[pa.Field]:
    """A fresh list of the canonical sampled-window fields."""
    return list(TEMPORAL_WINDOW_FIELDS)


PAGE_SCHEMA: pa.Schema = pa.schema(
    [
        *source_fields(),
        pa.field("page_number", pa.int64()),
        pa.field("page_count", pa.int64()),
        pa.field("content", pa.string()),
        pa.field("blocks", pa.list_(BLOCK_TYPE)),
        pa.field("has_table", pa.bool_()),
        pa.field("has_image", pa.bool_()),
        pa.field("has_ocr", pa.bool_()),
        pa.field("incomplete", pa.bool_()),
        pa.field("metadata", METADATA_TYPE),
    ]
)

PAGE_COLUMN_NAMES: tuple[str, ...] = tuple(PAGE_SCHEMA.names)


def _validate_columns(columns: list[str] | None, names: tuple[str, ...]) -> list[str]:
    """Validate and deduplicate a projection in canonical schema order.

    None selects all columns; unknown names raise ValueError. Shared by the per-kind
    validators so a projected stream always follows advertised schema order.
    """
    if columns is None:
        return list(names)
    valid = set(names)
    requested: set[str] = set()
    for c in columns:
        if c not in valid:
            raise ValueError(f"unknown column {c!r}; valid columns are {list(names)}")
        requested.add(c)
    return [c for c in names if c in requested]


def validate_page_columns(columns: list[str] | None) -> list[str]:
    """Validate/normalize a ``read_documents`` projection against ``PAGE_SCHEMA``."""
    return _validate_columns(columns, PAGE_COLUMN_NAMES)


def project_schema(columns: list[str] | None) -> pa.Schema:
    """The schema restricted to ``columns`` (canonical order; see
    ``validate_page_columns``). ``None`` → full schema."""
    cols = validate_page_columns(columns)
    return pa.schema([PAGE_SCHEMA.field(c) for c in cols])


def source_kind_schemas() -> dict[str, tuple[pa.Schema, Callable[[list[str] | None], list[str]]]]:
    """Every remote-servable source KIND → its ``(output schema, column validator)`` — the SINGLE
    registry the remote/Flight seam derives from: the engine hands the Rust session ``{kind:
    schema}`` (``_remote_source_schemas``) and the reference server projects a parse request's
    columns (``_parse_schema``). Adding a remote kind = ONE entry here, so the surfaces can't drift
    (the staleness the ``_source_kinds`` ext/name maps already prevent). ``read_json``/``read_csv``/
    ``read_parquet``/``read_mcap`` are Rust-native (never Flight). Lazy sibling imports keep the
    schema modules off the load path."""
    from chowder.arrow.audio_schema import AUDIO_SCHEMA, validate_audio_columns
    from chowder.arrow.image_schema import (
        IMAGE_SCHEMA,
        VIDEO_SCHEMA,
        validate_image_columns,
        validate_video_columns,
    )
    from chowder.arrow.text_schema import TEXT_SCHEMA, validate_text_columns

    return {
        "document": (PAGE_SCHEMA, validate_page_columns),
        "image": (IMAGE_SCHEMA, validate_image_columns),
        "video": (VIDEO_SCHEMA, validate_video_columns),
        "audio": (AUDIO_SCHEMA, validate_audio_columns),
        "text": (TEXT_SCHEMA, validate_text_columns),
    }
