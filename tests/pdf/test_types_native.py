"""Canonical native document-value contracts; no legacy implementation oracle.

Static field/default fixtures pin constructor, equality, hashing, immutable collection,
replacement and serialization behavior independently of the native implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from inspect import signature
from types import MappingProxyType
from typing import Any

import pytest
from chowder.pdf.types import (
    BitmapRect,
    BitmapRects,
    ContentBlock,
    DocumentEnvelope,
    ImagePayload,
    LayoutDetection,
    LayoutLabel,
    LayoutResult,
    OCRResult,
    OCRSpan,
    OCRTarget,
    Page,
    PageClass,
    PageResult,
    TableCell,
    TableContent,
    TableDetection,
    TableGrid,
    TableLabel,
    TableStructureResult,
    TextExtractResult,
    TextLine,
    TextToken,
    TokenAssignment,
    TriageDecision,
)
from PIL import Image

BB = (1.0, 2.0, 3.0, 4.0)
LB = (0.0, 1.0, 2.0, 3.0)


@dataclass(frozen=True, slots=True)
class _Spec:
    """Declared field/default contract and representative constructor inputs."""

    native: type
    fields: tuple[str, ...]
    defaults: dict[str, Any]
    base: dict[str, Any]
    cases: dict[str, dict[str, Any]]
    # A field whose value differs, to prove equality is field-based rather than identity-based.
    differing: dict[str, Any]


_CELL = TableCell(0, 1, 0, 1, BB)
_TOK = TextToken(BB, "a")
_IMG = Image.new("RGB", (2, 2))
_IMG2 = Image.new("RGB", (3, 3))  # PIL compares images by CONTENT, so differ in size.
_LDET = LayoutDetection(LayoutLabel.TEXT, BB, 0.9)
_TDET = TableDetection(TableLabel.TABLE_ROW, BB, 0.7)
_SPAN = OCRSpan("hi", BB, 0.5)
_RECT = BitmapRect(BB, LB)
_GRID = TableGrid(1, 1, (0.0, 10.0), (0.0, 20.0), (_CELL,), BB, 100, 200)
_TABLE = TableContent(_GRID, {(0, 0): "a"}, 1, 0)
_BLOCK = ContentBlock("text", "Hello.", BB, LB)

_SPECS = (
    _Spec(
        native=TextToken,
        fields=(
            "bbox",
            "text",
            "bbox_loose",
            "font_weight",
            "font_name",
            "angle",
            "text_render_mode",
            "sanitized",
        ),
        defaults={
            "bbox_loose": None,
            "font_weight": None,
            "font_name": None,
            "angle": 0.0,
            "text_render_mode": None,
            "sanitized": False,
        },
        base={"bbox": BB, "text": "x"},
        cases={
            "defaults": {},
            "all_fields": {
                "bbox_loose": LB,
                "font_weight": 700,
                "font_name": "Arial-Bold",
                "angle": 1.5,
                "text_render_mode": 3,
                "sanitized": True,
            },
            "unicode": {"text": "é中", "font_name": "Årial"},
        },
        differing={"text": "y", "angle": 0.5, "sanitized": True},
    ),
    _Spec(
        native=TextLine,
        fields=(
            "bbox",
            "chars",
            "tokens",
        ),
        defaults={},
        base={"bbox": BB, "chars": (), "tokens": ()},
        cases={
            "empty": {},
            "populated": {
                "chars": (BB, LB),
                "tokens": (TextToken(BB, "a"), TextToken(LB, "b")),
            },
        },
        differing={"chars": (LB,)},
    ),
    _Spec(
        native=TableCell,
        fields=(
            "row_start",
            "row_end",
            "col_start",
            "col_end",
            "bbox",
            "is_column_header",
            "is_section_header",
            "is_spanning",
        ),
        defaults={"is_column_header": False, "is_section_header": False, "is_spanning": False},
        base={"row_start": 0, "row_end": 1, "col_start": 2, "col_end": 5, "bbox": BB},
        cases={
            "defaults": {},
            "flagged": {
                "is_column_header": True,
                "is_section_header": True,
                "is_spanning": True,
            },
        },
        differing={"row_end": 9, "is_spanning": True},
    ),
    _Spec(
        native=TableGrid,
        fields=(
            "n_rows",
            "n_cols",
            "row_separators",
            "col_separators",
            "cells",
            "table_bbox",
            "image_width",
            "image_height",
        ),
        defaults={},
        base={
            "n_rows": 1,
            "n_cols": 1,
            "row_separators": (0.0, 10.0),
            "col_separators": (0.0, 20.0),
            "cells": (_CELL,),
            "table_bbox": BB,
            "image_width": 100,
            "image_height": 200,
        },
        cases={
            "one_cell": {},
            "no_cells": {"cells": (), "n_rows": 0},
        },
        differing={"n_cols": 3, "image_height": 7},
    ),
    _Spec(
        native=TriageDecision,
        fields=(
            "label",
            "source",
            "routing_prob",
            "threshold",
            "model_version",
        ),
        defaults={"routing_prob": None, "threshold": None, "model_version": None},
        base={"label": PageClass.FAST, "source": "cnn"},
        cases={
            "defaults": {},
            "cnn": {"routing_prob": 0.75, "threshold": 0.5, "model_version": "triage-cnn-v2"},
            "precheck": {"label": PageClass.SCAN, "source": "pdfium_scan"},
        },
        differing={"label": PageClass.EMPTY, "routing_prob": 0.1},
    ),
    _Spec(
        native=ImagePayload,
        fields=("data",),
        defaults={},
        base={"data": _IMG},
        cases={"image": {}},
        differing={"data": _IMG2},
    ),
    _Spec(
        native=LayoutDetection,
        fields=(
            "label",
            "bbox",
            "confidence",
        ),
        defaults={},
        base={"label": LayoutLabel.TEXT, "bbox": BB, "confidence": 0.9},
        cases={"text": {}, "table": {"label": LayoutLabel.TABLE, "confidence": 0.1}},
        differing={"label": LayoutLabel.PICTURE, "confidence": 0.5},
    ),
    _Spec(
        native=LayoutResult,
        fields=(
            "detections",
            "image_width",
            "image_height",
        ),
        defaults={},
        base={"detections": (_LDET,), "image_width": 10, "image_height": 20},
        cases={"one": {}, "none": {"detections": ()}},
        differing={"image_width": 11},
    ),
    _Spec(
        native=TextExtractResult,
        fields=(
            "chars",
            "page_width_px",
            "page_height_px",
            "render_dpi",
        ),
        defaults={},
        base={
            "chars": (_TOK,),
            "page_width_px": 1224,
            "page_height_px": 1584,
            "render_dpi": 144.0,
        },
        cases={"one_char": {}, "no_text_layer": {"chars": ()}},
        differing={"render_dpi": 300.0},
    ),
    _Spec(
        native=BitmapRect,
        fields=(
            "bbox_pt",
            "bbox_px",
        ),
        defaults={},
        base={"bbox_pt": BB, "bbox_px": LB},
        cases={"both_frames": {}},
        differing={"bbox_px": BB},
    ),
    _Spec(
        native=BitmapRects,
        fields=(
            "rects",
            "page_width_px",
            "page_height_px",
            "render_dpi",
        ),
        defaults={},
        base={
            "rects": (_RECT,),
            "page_width_px": 1224,
            "page_height_px": 1584,
            "render_dpi": 144.0,
        },
        cases={"one": {}, "none": {"rects": ()}},
        differing={"page_height_px": 9},
    ),
    _Spec(
        native=OCRTarget,
        fields=(
            "bbox_px",
            "reason",
        ),
        defaults={},
        base={"bbox_px": BB, "reason": "picture"},
        cases={"picture": {}, "full_page": {"reason": "full_page_scan"}},
        differing={"reason": "empty_text_region"},
    ),
    _Spec(
        native=OCRSpan,
        fields=(
            "text",
            "bbox",
            "confidence",
        ),
        defaults={},
        base={"text": "hi", "bbox": BB, "confidence": 0.5},
        cases={"ascii": {}, "unicode": {"text": "é中"}},
        differing={"text": "bye", "confidence": 0.9},
    ),
    _Spec(
        native=OCRResult,
        fields=(
            "spans",
            "image_width",
            "image_height",
        ),
        defaults={},
        base={"spans": (_SPAN,), "image_width": 10, "image_height": 20},
        cases={"one": {}, "none": {"spans": ()}},
        differing={"image_height": 21},
    ),
    _Spec(
        native=TableDetection,
        fields=(
            "label",
            "bbox",
            "confidence",
        ),
        defaults={},
        base={"label": TableLabel.TABLE_ROW, "bbox": BB, "confidence": 0.7},
        cases={"row": {}, "spanning": {"label": TableLabel.TABLE_SPANNING_CELL}},
        differing={"label": TableLabel.TABLE_COLUMN},
    ),
    _Spec(
        native=TableStructureResult,
        fields=(
            "detections",
            "image_width",
            "image_height",
        ),
        defaults={},
        base={"detections": (_TDET,), "image_width": 10, "image_height": 20},
        cases={"one": {}, "none": {"detections": ()}},
        differing={"image_width": 99},
    ),
    _Spec(
        native=Page,
        fields=("pdf_bytes",),
        defaults={},
        base={"pdf_bytes": b"%PDF-1.7\n..."},
        cases={"bytes": {}},
        differing={"pdf_bytes": b"other"},
    ),
    _Spec(
        native=TokenAssignment,
        fields=(
            "cell_text",
            "unassigned",
            "n_chars_in_table",
            "n_chars_in_cells",
        ),
        defaults={},
        base={
            "cell_text": {(0, 0): "a", (0, 1): "b"},
            "unassigned": (),
            "n_chars_in_table": 2,
            "n_chars_in_cells": 2,
        },
        cases={
            "assigned": {},
            "with_unassigned": {"unassigned": (_TOK,), "n_chars_in_table": 3},
            "empty_map": {"cell_text": {}, "n_chars_in_table": 0, "n_chars_in_cells": 0},
        },
        differing={"n_chars_in_cells": 5, "cell_text": {(0, 0): "z"}},
    ),
    _Spec(
        native=TableContent,
        fields=(
            "grid",
            "cell_text",
            "n_chars_in_cells",
            "n_chars_unassigned",
        ),
        defaults={},
        base={
            "grid": _GRID,
            "cell_text": {(0, 0): "a"},
            "n_chars_in_cells": 1,
            "n_chars_unassigned": 0,
        },
        cases={"one_cell": {}},
        differing={"n_chars_unassigned": 4},
    ),
    _Spec(
        native=ContentBlock,
        fields=(
            "kind",
            "text",
            "bbox",
            "bbox_px",
            "source",
            "confidence",
            "table",
            "repeated_boilerplate",
        ),
        defaults={
            "source": "none",
            "confidence": None,
            "table": None,
            "repeated_boilerplate": False,
        },
        base={"kind": "text", "text": "Hello.", "bbox": BB, "bbox_px": LB},
        cases={
            "defaults": {},
            "all_fields": {
                "source": "table_grid",
                "confidence": 0.88,
                "table": _TABLE,
                "repeated_boilerplate": True,
            },
            "empty_text": {"kind": "table", "text": ""},
        },
        differing={"kind": "section_header", "repeated_boilerplate": True},
    ),
    _Spec(
        native=PageResult,
        fields=(
            "content",
            "worker_id",
            "elapsed_s",
            "page_width_px",
            "page_height_px",
            "render_dpi",
            "n_chars_in_page",
            "n_chars_assigned",
            "n_chars_unassigned",
            "route",
            "error",
        ),
        defaults={
            "content": (),
            "worker_id": "",
            "elapsed_s": 0.0,
            "page_width_px": 0,
            "page_height_px": 0,
            "render_dpi": 0.0,
            "n_chars_in_page": 0,
            "n_chars_assigned": 0,
            "n_chars_unassigned": 0,
            "route": "",
            "error": None,
        },
        base={},
        cases={
            "empty": {},
            "populated": {
                "content": [_BLOCK],
                "route": "FAST",
                "worker_id": "w-1",
                "elapsed_s": 0.25,
                "page_width_px": 1224,
                "page_height_px": 1584,
                "render_dpi": 144.0,
                "n_chars_in_page": 10,
                "n_chars_assigned": 9,
                "n_chars_unassigned": 1,
            },
        },
        differing={"route": "EMPTY", "worker_id": "w-2", "n_chars_in_page": 3},
    ),
    _Spec(
        native=DocumentEnvelope,
        fields=(
            "doc_id",
            "page_count",
            "pages",
            "incomplete",
            "page_offset",
            "pages_total",
            "source_unit_id",
            "shard_index",
        ),
        defaults={
            "pages": (),
            "incomplete": False,
            "page_offset": 0,
            "pages_total": None,
            "source_unit_id": None,
            "shard_index": None,
        },
        base={"doc_id": "doc-1", "page_count": 1},
        cases={
            "defaults": {},
            "with_pages": {"pages": [PageResult(content=[_BLOCK])]},
            "shard": {
                "incomplete": True,
                "page_offset": 8,
                "pages_total": 10,
                "source_unit_id": "unit-1",
                "shard_index": 1,
            },
        },
        differing={"doc_id": "doc-2", "shard_index": 3},
    ),
)

_IDS = [s.native.__name__ for s in _SPECS]
_FLAT = [(s, name) for s in _SPECS for name in s.cases]
_FLAT_IDS = [f"{s.native.__name__}-{name}" for s, name in _FLAT]


def _mk(spec: _Spec, cls: type, **kw: Any) -> Any:
    return cls(**{**spec.base, **kw})


def _expected(spec: _Spec, **overrides: Any) -> dict[str, Any]:
    values = {**spec.defaults, **spec.base, **overrides}
    assert set(values) == set(spec.fields)
    return {
        name: tuple(value)
        if isinstance(value, list)
        else MappingProxyType(value)
        if isinstance(value, dict)
        else value
        for name, value in values.items()
    }


@pytest.mark.parametrize("spec", _SPECS, ids=_IDS)
def test_native_constructor_fields_and_order(spec: _Spec) -> None:
    assert spec.native.__module__ == "chowder._native"
    assert tuple(signature(spec.native).parameters) == spec.fields
    expected = _expected(spec)
    assert spec.native(*(expected[name] for name in spec.fields)) == _mk(spec, spec.native)


@pytest.mark.parametrize(("spec", "case"), _FLAT, ids=_FLAT_IDS)
def test_fields_and_immutable_containers(spec: _Spec, case: str) -> None:
    expected = _expected(spec, **spec.cases[case])
    obj = _mk(spec, spec.native, **spec.cases[case])
    for name in spec.fields:
        value = getattr(obj, name)
        assert value == expected[name], name
        if isinstance(expected[name], tuple | MappingProxyType):
            assert type(value) is type(expected[name]), name


@pytest.mark.parametrize(("spec", "case"), _FLAT, ids=_FLAT_IDS)
def test_hash_and_equality_are_field_based(spec: _Spec, case: str) -> None:
    kw = spec.cases[case]
    first, second = _mk(spec, spec.native, **kw), _mk(spec, spec.native, **kw)
    assert first == second and first in [second]
    expected = _expected(spec, **kw)
    try:
        value_hash = hash(tuple(expected[name] for name in spec.fields))
    except TypeError:
        with pytest.raises(TypeError):
            hash(first)
    else:
        assert hash(first) == value_hash
        assert len({first, second}) == 1


@pytest.mark.parametrize("spec", _SPECS, ids=_IDS)
def test_differing_fields_compare_unequal(spec: _Spec) -> None:
    for name, value in spec.differing.items():
        assert _mk(spec, spec.native) != _mk(spec, spec.native, **{name: value}), name
    assert (_mk(spec, spec.native) == "not a parse type") is False


@pytest.mark.parametrize(("spec", "case"), _FLAT, ids=_FLAT_IDS)
def test_repr_names_every_field_in_order(spec: _Spec, case: str) -> None:
    expected = _expected(spec, **spec.cases[case])
    fields_repr = ", ".join(f"{name}={expected[name]!r}" for name in spec.fields)
    assert (
        repr(_mk(spec, spec.native, **spec.cases[case])) == f"{spec.native.__name__}({fields_repr})"
    )


@pytest.mark.parametrize("spec", _SPECS, ids=_IDS)
def test_is_immutable(spec: _Spec) -> None:
    obj = _mk(spec, spec.native)
    for name in spec.fields:
        with pytest.raises(AttributeError):
            setattr(obj, name, None)


def test_nested_types_are_shared_not_copied() -> None:
    grid = TableGrid(1, 1, (0.0, 1.0), (0.0, 1.0), (_CELL,), BB, 10, 20)
    assert grid.cells[0] is _CELL


@pytest.mark.parametrize("spec", _SPECS, ids=_IDS)
def test_replace_updates_only_requested_fields(spec: _Spec) -> None:
    original = _mk(spec, spec.native)
    for name, value in spec.differing.items():
        changed = original.replace(**{name: value})
        expected = _expected(spec, **{name: value})
        assert type(changed) is spec.native
        for field_name in spec.fields:
            assert getattr(changed, field_name) == expected[field_name]
        assert original == _mk(spec, spec.native)


@pytest.mark.parametrize("spec", _SPECS, ids=_IDS)
def test_replace_with_no_changes_is_an_equal_copy(spec: _Spec) -> None:
    obj = _mk(spec, spec.native)
    assert obj.replace() == obj
    assert obj.replace() is not obj


def test_replace_rejects_an_unknown_field() -> None:
    with pytest.raises(TypeError):
        TextToken(BB, "x").replace(nope=1)


@pytest.mark.parametrize(("spec", "case"), _FLAT, ids=_FLAT_IDS)
def test_round_trips_through_pickle(spec: _Spec, case: str) -> None:
    import copy
    import pickle

    obj = _mk(spec, spec.native, **spec.cases[case])
    assert pickle.loads(pickle.dumps(obj)) == obj
    assert copy.deepcopy(obj) == obj


def test_sequence_view_is_memoized() -> None:
    line = TextLine(BB, (BB, LB), (_TOK,))
    assert line.chars is line.chars
    result = TextExtractResult((_TOK,), 10, 20, 144.0)
    assert result.chars is result.chars
