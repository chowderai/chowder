"""Schema + projection-validation unit tests."""

from __future__ import annotations

import pytest
from chowder.arrow.audio_schema import AUDIO_SCHEMA
from chowder.arrow.image_schema import (
    IMAGE_SCHEMA,
    SAMPLED_VISUAL_FIELDS,
    VIDEO_SCHEMA,
    VISUAL_PAYLOAD_FIELDS,
)
from chowder.arrow.schema import (
    PAGE_COLUMN_NAMES,
    PAGE_SCHEMA,
    TEMPORAL_WINDOW_FIELDS,
    project_schema,
    source_kind_schemas,
    validate_page_columns,
)
from chowder.arrow.text_schema import TEXT_SCHEMA


def test_column_names_match_schema() -> None:
    assert tuple(PAGE_SCHEMA.names) == PAGE_COLUMN_NAMES
    assert "content" in PAGE_COLUMN_NAMES and "incomplete" in PAGE_COLUMN_NAMES


@pytest.mark.parametrize("kind", ["document", "image", "video", "audio", "text"])
def test_source_registry_has_one_projection_contract(kind: str) -> None:
    schema, validate = source_kind_schemas()[kind]
    assert validate(None) == schema.names
    assert validate([]) == []
    # All modalities use schema order and deduplicate the caller's request.
    assert validate(list(reversed(schema.names)) + schema.names) == schema.names
    with pytest.raises(ValueError, match="unknown column"):
        validate(["source", "not_a_column"])


def test_validate_page_columns_none_returns_all() -> None:
    assert validate_page_columns(None) == list(PAGE_COLUMN_NAMES)


def test_validate_page_columns_canonical_order() -> None:
    # Returned in canonical (schema) order regardless of request order, with
    # duplicates dropped. No request-order preservation: projecting consumers use canonical schema
    # positions; Flight and document producers
    # both select projected schemas/batches.
    assert validate_page_columns(["page_number", "source"]) == ["source", "page_number"]
    assert validate_page_columns(["page_number", "source", "page_number"]) == [
        "source",
        "page_number",
    ]


def test_validate_page_columns_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="unknown column"):
        validate_page_columns(["source", "nope"])


def test_project_schema_subset() -> None:
    schema = project_schema(["source", "has_table"])
    assert schema.names == ["source", "has_table"]


def test_fixed_schemas_compose_canonical_source_provenance() -> None:
    for schema in (
        PAGE_SCHEMA,
        IMAGE_SCHEMA,
        VIDEO_SCHEMA,
        AUDIO_SCHEMA,
        TEXT_SCHEMA,
    ):
        assert schema.names[0] == "source"
        assert "source_id" not in schema.names


def test_media_schemas_compose_explicit_shared_traits() -> None:
    sampled_visual = list(SAMPLED_VISUAL_FIELDS)
    assert list(VIDEO_SCHEMA)[1:] == sampled_visual

    temporal = list(TEMPORAL_WINDOW_FIELDS)
    assert list(VIDEO_SCHEMA)[1 : 1 + len(temporal)] == temporal
    assert list(AUDIO_SCHEMA)[1 : 1 + len(temporal)] == temporal

    visual = list(VISUAL_PAYLOAD_FIELDS)
    assert list(IMAGE_SCHEMA)[1 : 1 + len(visual)] == visual
    assert all(VIDEO_SCHEMA.field(field.name) == field for field in visual)


def test_sql_ordinals_are_one_based_int64_numbers() -> None:
    assert PAGE_SCHEMA.field("page_number").type.bit_width == 64
    assert TEXT_SCHEMA.field("line_number").type.bit_width == 64
    assert VIDEO_SCHEMA.field("window_number").type.bit_width == 64
    assert AUDIO_SCHEMA.field("window_number").type.bit_width == 64
    for schema in (PAGE_SCHEMA, TEXT_SCHEMA, VIDEO_SCHEMA, AUDIO_SCHEMA):
        assert not any(name.endswith("_index") for name in schema.names)


def test_still_images_do_not_expose_synthetic_temporal_coordinates() -> None:
    temporal = {"window_number", "window_count", "frame_timestamp_s", "start_s", "end_s"}
    assert temporal.isdisjoint(IMAGE_SCHEMA.names)


def test_media_readers_share_the_diagnostics_trait() -> None:
    """Images, video, and audio all end in the same ``metadata`` struct, whose ``error`` is NULL
    iff every projected payload of the row was produced (``tvf-schema-unity.md``)."""
    from chowder.arrow.schema import MEDIA_METADATA_TYPE

    for schema in (IMAGE_SCHEMA, VIDEO_SCHEMA, AUDIO_SCHEMA):
        assert schema.names[-1] == "metadata"
        assert schema.field("metadata").type == MEDIA_METADATA_TYPE
    assert [f.name for f in MEDIA_METADATA_TYPE] == ["error"]
