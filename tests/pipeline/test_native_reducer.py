"""The reducer runs in Rust (``src/pdf/parse/stages.rs``) — the first stage to use the
streaming contract.

A reducer is the case a per-item contract can't express: it buffers by parent, emits when a
parent's page fence is reached, and releases whatever is still buffered at stream end. So this
exercises the following fold cases — completion, ordering, interleaving, backfill, the two ERROR
grains, shard anchoring, late duplicates, the stream-end flush, and a cross-page paragraph
continuation that the reducer must preserve.

There is no Python reducer left to compare against; ``.run()`` is now a second DRIVER of the same
Rust fold (it pulls the stage in the calling thread, where ``run_pipeline`` pushes it through flume
channels). So what the comparison pins today is that the two drivers agree — in particular that the
end-of-stream release, which the pull driver reaches through ``poll`` and the flume worker through
its own loop, produces the same documents in the same order.
"""

from __future__ import annotations

from typing import Any

import pytest
from chowder._native import run_pipeline
from chowder.pdf.stages.decompose import (
    DOC_PAGES_TOTAL_KEY,
    DOC_UNIT_ID_KEY,
    SHARD_INDEX_KEY,
    SHARD_PAGE_OFFSET_KEY,
)
from chowder.pdf.stages.reduce import ReducerStage
from chowder.pdf.types import BBoxPt, BBoxPx, ContentBlock, PageResult
from chowder.pipeline import EXPLODE_TRUNCATED_KEY, ErrorEnvelope, Pipeline, WorkUnit

_PT = BBoxPt((0.0, 0.0, 1.0, 1.0))
_PX = BBoxPx((0.0, 0.0, 1.0, 1.0))


def _block(text: str) -> ContentBlock:
    return ContentBlock(kind="text", text=text, bbox=_PT, bbox_px=_PX)


def _page(seq: int, doc: str, total: int, text: str = "hello", **meta: Any) -> WorkUnit[Any]:
    metadata: dict[str, Any] = {DOC_PAGES_TOTAL_KEY: total}
    metadata.update(meta)
    return WorkUnit(
        payload=PageResult(content=[_block(text)], route="FAST", worker_id="fast-1"),
        parent_id=doc,
        sequence=seq,
        total_in_parent=total,
        metadata=metadata,
    )


CASES: dict[str, list[Any]] = {
    "one_doc_complete": [_page(0, "d", 2), _page(1, "d", 2)],
    "out_of_order": [_page(1, "d", 2), _page(0, "d", 2)],
    "two_docs_interleaved": [
        _page(0, "a", 2),
        _page(0, "b", 2),
        _page(1, "b", 2),
        _page(1, "a", 2),
    ],
    "missing_page_flush": [_page(0, "d", 3), _page(1, "d", 3)],
    "page_error_backfill": [
        _page(0, "d", 2),
        ErrorEnvelope(item=_page(1, "d", 2), exception=RuntimeError("boom"), stage_name="s"),
    ],
    "doc_level_error": [
        ErrorEnvelope(
            item=WorkUnit(payload=b"x", parent_id="d"),
            exception=RuntimeError("bad"),
            stage_name="s",
        )
    ],
    "truncated": [_page(0, "d", 1, **{EXPLODE_TRUNCATED_KEY: True})],
    "shard_anchors": [
        _page(
            i,
            "d#s1",
            2,
            **{SHARD_PAGE_OFFSET_KEY: 8, DOC_UNIT_ID_KEY: "orig", SHARD_INDEX_KEY: 1},
        )
        for i in range(2)
    ],
    "late_duplicate": [_page(0, "d", 1), _page(0, "d", 1)],
    # The reducer must preserve both source-page blocks; continuation joins only while rendering.
    "cross_page_continuation": [
        _page(0, "d", 2, "the Entertainment Group"),
        _page(1, "d", 2, "into two separate units."),
    ],
    "empty": [],
}


def _snapshot(items: list[Any]) -> list[Any]:
    out: list[Any] = []
    for item in items:
        if isinstance(item, ErrorEnvelope):
            out.append(("error", type(item.exception).__name__, item.stage_name))
            continue
        env = item.payload
        out.append(
            (
                env.doc_id,
                env.page_count,
                env.incomplete,
                env.page_offset,
                env.pages_total,
                env.source_unit_id,
                env.shard_index,
                tuple((p.worker_id, tuple(b.text for b in p.content)) for p in env.pages),
            )
        )
    return out


@pytest.mark.parametrize("name", list(CASES), ids=list(CASES))
def test_native_reducer_agrees_across_both_drivers(name: str) -> None:
    items = CASES[name]
    native = _snapshot(list(run_pipeline(Pipeline.linear([ReducerStage()]), iter(items))))
    pulled = _snapshot(list(ReducerStage().run(iter(items))))
    assert native == pulled


def test_the_native_path_is_really_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sabotage the Python ``run()``: a passing result can then only have come from Rust."""
    monkeypatch.setattr(
        ReducerStage,
        "run",
        lambda self, stream: (_ for _ in ()).throw(
            AssertionError("the Python run() must not be called for a native stage")
        ),
    )
    out = list(run_pipeline(Pipeline.linear([ReducerStage()]), iter(CASES["one_doc_complete"])))
    assert len(out) == 1
    assert out[0].payload.page_count == 2


def test_totality_every_doc_emits_exactly_its_page_count() -> None:
    """The property the backfill exists for: ``count(*) == pages_total`` for these full, unfiltered,
    untruncated
    accounting fixtures, however their pages resolved. A shape-only check would pass on a doc that
    emitted nothing."""
    for name in ("missing_page_flush", "page_error_backfill", "one_doc_complete"):
        out = list(run_pipeline(Pipeline.linear([ReducerStage()]), iter(CASES[name])))
        assert len(out) == 1, name
        env = out[0].payload
        assert len(env.pages) == env.page_count > 0, name


def test_cross_page_continuation_keeps_both_source_pages() -> None:
    out = list(
        run_pipeline(
            Pipeline.linear([ReducerStage()]),
            iter(CASES["cross_page_continuation"]),
        )
    )
    env = out[0].payload
    assert [block.text for block in env.pages[0].content] == ["the Entertainment Group"]
    assert [block.text for block in env.pages[1].content] == ["into two separate units."]
