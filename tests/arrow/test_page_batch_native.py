"""The batch assembly is Rust; these pin it against a frozen reference.

``_full_batches`` is interface code and ``src/pdf/parse/page_batch.rs`` is the implementation.
``goldens/*.arrow`` hold its expected RecordBatches for every case below.

Also pins the one real duplication the native path introduces: ``src/pdf/parse/page_batch.rs``
mirrors ``PAGE_SCHEMA`` in Rust, and the mirror has to stay equal field-for-field.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pytest
from chowder._native import native_page_schema
from chowder.arrow._producer import document as producer
from chowder.arrow.schema import PAGE_SCHEMA
from chowder.pdf.types import (
    BBoxPt,
    BBoxPx,
    ContentBlock,
    DocumentEnvelope,
    PageResult,
    TableCell,
    TableContent,
    TableGrid,
)

_PX = BBoxPx((0.0, 1.0, 2.0, 3.0))
_PT = BBoxPt((4.0, 5.0, 6.0, 7.0))


def _block(kind: str, text: str = "", **kw: object) -> ContentBlock:
    return ContentBlock(kind=kind, text=text, bbox=_PT, bbox_px=_PX, **kw)  # type: ignore[arg-type]


def _table_block(**kw: object) -> ContentBlock:
    cells = tuple(
        TableCell(i, i + 1, j, j + 1, _PX, is_column_header=(i == 0))
        for i in range(2)
        for j in range(2)
    )
    grid = TableGrid(2, 2, (0.0, 1.0, 2.0), (0.0, 1.0, 2.0), cells, _PX, 100, 100)
    table = TableContent(grid, {(0, 0): "H1", (0, 1): "H2", (1, 0): "a", (1, 1): "b"}, 4, 0)
    return _block("table", "", table=table, **kw)


def _page(**kw: object) -> PageResult:
    base: dict[str, object] = {
        "content": [
            _block("title", "A Title"),
            _block("text", "Body text."),
            _block("picture", "", source="ocr"),
            _table_block(),
            _block("list_item", "• item", source="mixed", repeated_boilerplate=True),
        ],
        "route": "HYBRID",
        "worker_id": "hybrid-1",
        "elapsed_s": 0.125,
        "render_dpi": 144.0,
        "n_chars_in_page": 42,
    }
    base.update(kw)
    return PageResult(**base)  # type: ignore[arg-type]


# One entry per shape that changes a COLUMN, not just a value.
ENVELOPES: dict[str, DocumentEnvelope] = {
    "single_page": DocumentEnvelope("d1", 1, [_page()]),
    "empty_doc": DocumentEnvelope("d2", 0, []),
    "page_with_no_blocks": DocumentEnvelope(
        "d3", 1, [PageResult(route="EMPTY", worker_id="empty-1")]
    ),
    "fast_page": DocumentEnvelope(
        "d4",
        1,
        [
            PageResult(
                content=[_block("text", "fast")],
                route="FAST",
                worker_id="fast-1",
                render_dpi=144.0,
                page_width_px=1224,
                page_height_px=1584,
                n_chars_in_page=4,
                n_chars_assigned=4,
            )
        ],
    ),
    "failed_placeholder": DocumentEnvelope(
        "d5",
        1,
        [PageResult(route="FAILED", worker_id="failed-reduce", error="layout: RuntimeError: boom")],
        incomplete=True,
    ),
    "shard": DocumentEnvelope(
        "d6#s1", 2, [_page(), _page()], page_offset=8, pages_total=10, shard_index=1
    ),
    "many_pages": DocumentEnvelope("d7", 5, [_page() for _ in range(5)]),
}

_CASES = [(name, n) for name in ENVELOPES for n in (1, 2, 1000)]
_IDS = [f"{name}-chunk{n}" for name, n in _CASES]


def _batches(env: DocumentEnvelope, max_batch_rows: int) -> list[pa.RecordBatch]:
    return list(producer._full_batches(env, source="s.pdf", max_batch_rows=max_batch_rows))


_GOLDEN_DIR = Path(__file__).parent / "goldens"
_MANIFEST = json.loads((_GOLDEN_DIR / "manifest.json").read_text())


def _golden(key: str) -> list[pa.RecordBatch]:
    with pa.OSFile(str(_GOLDEN_DIR / f"{key}.arrow"), "rb") as f, pa.ipc.open_file(f) as reader:
        return [reader.get_batch(i) for i in range(reader.num_record_batches)]


@pytest.mark.parametrize(("name", "max_batch_rows"), _CASES, ids=_IDS)
def test_matches_the_frozen_reference(name: str, max_batch_rows: int) -> None:
    key = f"{name}-chunk{max_batch_rows}"
    got = _batches(ENVELOPES[name], max_batch_rows)
    want = _golden(key)

    assert [b.num_rows for b in got] == _MANIFEST[key], "chunking must match"
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        assert g.schema.equals(PAGE_SCHEMA)
        assert g.equals(w), f"{key}: {g.to_pylist()} != {w.to_pylist()}"


def test_every_case_is_covered_by_a_golden() -> None:
    """A case added here without regenerating the fixtures would silently not be checked."""
    assert set(_MANIFEST) == {f"{name}-chunk{n}" for name, n in _CASES}


def test_the_native_schema_mirrors_page_schema() -> None:
    """``src/pdf/parse/page_batch.rs`` re-declares PAGE_SCHEMA; a column added on one
    side must fail here rather than at some later cast."""
    assert native_page_schema().equals(PAGE_SCHEMA)


def test_there_is_only_the_native_implementation() -> None:
    for gone in ("_page_fields", "_scan_blocks", "_block_is_ocr", "_page_routing"):
        assert not hasattr(producer, gone), f"{gone}: the Python assembly must be gone, not gated"
    src = Path(producer.__file__).read_text()
    assert "envelope_to_batches" in src, "_full_batches must delegate to the native assembly"
    assert "native_enabled" not in src, "no A/B switch — there is nothing to switch to"
    assert "RecordBatch.from_pylist(rows" not in src, "no page row may become a Python dict"


def test_the_native_assembly_is_an_iterator_not_a_sequence() -> None:
    """Arrow-first streaming is the engine's first commitment, and the native side has to keep it.

    Structural, because it is the property that was actually violated: an earlier revision returned
    every batch of the document at once, which held them all alive and delayed the first row until
    the LAST page had been rendered. This checks the iterator interface, not render timing: an
    iterator could
    precompute its batches. Separate instrumentation is needed to prove incremental rendering.
    """
    from chowder._native import envelope_to_batches

    env = DocumentEnvelope("d", 6, [_page() for _ in range(6)])
    it = envelope_to_batches(env, "s.pdf", 2)
    assert iter(it) is it, "must be its own iterator"
    assert not hasattr(it, "__len__"), "a length means the whole document was already assembled"
    assert next(it).num_rows == 2
    assert next(it).num_rows == 2


def test_batches_stream_and_a_consumer_can_stop_early() -> None:
    """``_full_batches`` supports chunk contents, resumability and close after one pull.
    These assertions do not instrument when later batches are computed."""
    n_pages, chunk = 20, 2
    env = DocumentEnvelope("d", n_pages, [_page() for _ in range(n_pages)])

    gen = producer._full_batches(env, source="s.pdf", max_batch_rows=chunk)
    first = next(gen)
    assert first.num_rows == chunk, "the first batch must arrive after one chunk, not the whole doc"
    assert first.column("page_number").to_pylist() == [1, 2]
    second = next(gen)
    assert second.column("page_number").to_pylist() == [3, 4]
    gen.close()


def test_an_ocr_filled_table_counts_toward_has_ocr_at_both_grains() -> None:
    """The assembler stamps a table whose cells came from OCR tokens ``source="ocr"`` (the
    text-layer grid path stamps ``table_grid``). ``blocks.has_ocr`` must follow the stamp and the
    page flag must be the OR of the block flags, so a scanned page holding only a table is
    ``has_ocr`` at both grains."""
    env = DocumentEnvelope(
        "d",
        2,
        [
            _page(content=[_block("text", "prose"), _table_block(source="ocr")]),
            _page(content=[_block("text", "prose"), _table_block(source="table_grid")]),
        ],
    )
    table = pa.Table.from_batches(_batches(env, 1000), schema=PAGE_SCHEMA)
    assert table.column("has_ocr").to_pylist() == [True, False]
    assert [[b["has_ocr"] for b in blocks] for blocks in table.column("blocks").to_pylist()] == [
        [False, True],
        [False, False],
    ]


@pytest.mark.parametrize(
    ("page", "match"),
    [
        (PageResult(route="FAILED", worker_id="failed-reduce"), "must carry `error`"),
        (PageResult(route="FAST", worker_id="fast-1", error="layout: RuntimeError: boom"), "FAST"),
        (PageResult(route="EMPTY", worker_id="empty-1", error="dropped"), "EMPTY"),
    ],
    ids=["failed-without-error", "fast-with-error", "empty-with-error"],
)
def test_route_and_error_must_agree_at_publication(page: PageResult, match: str) -> None:
    """``WHERE metadata['error'] IS NOT NULL`` is documented as the exact failed pages, so the
    batch builder rejects a FAILED page with no reason and a produced page carrying one."""
    env = DocumentEnvelope("d", 1, [page], incomplete=True)
    with pytest.raises(ValueError, match=match):
        _batches(env, 1000)


def test_an_envelope_with_a_failed_page_must_be_incomplete() -> None:
    """``incomplete`` is emission-unit grain: every row of a unit holding a FAILED page publishes
    ``incomplete = true``, so the contract is checked before the first batch, not per row."""
    env = DocumentEnvelope(
        "d", 2, [_page(), PageResult(route="FAILED", worker_id="failed-reduce", error="x")]
    )
    with pytest.raises(ValueError, match="must be marked incomplete"):
        _batches(env, 1000)


def test_page_numbers_are_global_across_a_shard() -> None:
    """``page_offset`` anchors a shard in its document, and ``pages_total`` is the DOC's count."""
    batches = _batches(ENVELOPES["shard"], 1000)
    table = pa.Table.from_batches(batches, schema=PAGE_SCHEMA)
    assert table.column("page_number").to_pylist() == [9, 10]
    assert table.column("page_count").to_pylist() == [10, 10]


def test_continuation_renders_as_prose_without_collapsing_sql_blocks() -> None:
    left = ContentBlock(
        kind="text",
        text="Operations and support expenses associated",
        bbox=BBoxPt((30.0, 20.0, 130.0, 0.0)),
        bbox_px=BBoxPx((30.0, 0.0, 130.0, 20.0)),
    )
    right = ContentBlock(
        kind="text",
        text="with plans offering HBO Max.",
        bbox=BBoxPt((300.0, 20.0, 400.0, 0.0)),
        bbox_px=BBoxPx((300.0, 0.0, 400.0, 20.0)),
    )
    env = DocumentEnvelope(
        "d", 1, [PageResult(content=[left, right], route="HYBRID", worker_id="hybrid-1")]
    )

    row = _batches(env, 64)[0].to_pylist()[0]

    assert row["content"] == (
        "Operations and support expenses associated with plans offering HBO Max."
    )
    assert [block["content"] for block in row["blocks"]] == [left.text, right.text]
    assert [block["bbox"] for block in row["blocks"]] == [list(left.bbox), list(right.bbox)]


def test_cross_page_continuation_stays_in_its_source_sql_row() -> None:
    first = _block("text", "split the Entertainment Group")
    second = _block("text", "into two separate business units.")
    env = DocumentEnvelope(
        "d",
        2,
        [
            PageResult(content=[first], route="HYBRID", worker_id="hybrid-1"),
            PageResult(content=[second], route="HYBRID", worker_id="hybrid-1"),
        ],
    )

    rows = pa.Table.from_batches(_batches(env, 64), schema=PAGE_SCHEMA).to_pylist()

    assert [row["content"] for row in rows] == [first.text, second.text]
    assert [[block["content"] for block in row["blocks"]] for row in rows] == [
        [first.text],
        [second.text],
    ]


def test_unknown_page_route_is_rejected_before_publication() -> None:
    env = DocumentEnvelope("d", 1, [PageResult(route="TYPO")])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=r"PageResult\.route must be"):
        _batches(env, 64)


@pytest.mark.parametrize("count", [2**31, -(2**31) - 1])
def test_character_count_cannot_wrap_at_arrow_publication(count: int) -> None:
    env = DocumentEnvelope("d", 1, [_page(n_chars_in_page=count)])
    with pytest.raises(ValueError, match=r"n_chars_in_page.*int32"):
        _batches(env, 64)


@pytest.mark.parametrize("count", [0, 2**31 - 1])
def test_character_count_preserves_representable_values(count: int) -> None:
    env = DocumentEnvelope("d", 1, [_page(n_chars_in_page=count)])
    assert _batches(env, 64)[0].column("metadata").field("n_chars").to_pylist() == [count]
