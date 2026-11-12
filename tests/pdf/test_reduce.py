"""Unit tests for ``ReducerStage`` — page → doc reduce.

Synthetic ``PageResult`` inputs (no real ML) so the test runs in
milliseconds. The full e2e behavior with real models on real PDFs
is in ``tests/pdf/test_hybrid_path_end_to_end.py``."""

from __future__ import annotations

from typing import Any

from chowder.pdf.stages.reduce import ReducerStage
from chowder.pdf.types import BBoxPt, BBoxPx, ContentBlock, DocumentEnvelope, PageResult
from chowder.pipeline import ErrorEnvelope, WorkUnit

# Placeholder geometry is immaterial to these small reducer fixtures.
# Larger reductions can use geometry for cross-page boilerplate detection.
_PX = BBoxPx((0.0, 0.0, 1.0, 1.0))
_PT = BBoxPt((0.0, 1.0, 1.0, 0.0))


def _page(
    *, sequence: int, doc_id: str, total_pages: int, n_chars: int = 0
) -> WorkUnit[PageResult]:
    return WorkUnit(
        payload=PageResult(
            content=[
                ContentBlock(
                    kind="text",
                    text=f"Page {sequence} content.",
                    bbox=_PT,
                    bbox_px=_PX,
                )
            ],
            n_chars_in_page=n_chars,
            n_chars_assigned=n_chars,
            n_chars_unassigned=0,
        ),
        unit_id=f"{doc_id}-p{sequence}",
        parent_id=doc_id,
        sequence=sequence,
        total_in_parent=total_pages,
    )


def _envelopes(out: list[Any]) -> list[WorkUnit[DocumentEnvelope]]:
    return [
        item
        for item in out
        if isinstance(item, WorkUnit) and isinstance(item.payload, DocumentEnvelope)
    ]


def test_in_order_arrival_emits_complete_envelope() -> None:
    pages = [_page(sequence=i, doc_id="doc-A", total_pages=3) for i in range(3)]
    out = list(ReducerStage().run(iter(pages)))

    envs = _envelopes(out)
    assert len(envs) == 1
    env = envs[0].payload
    assert env.doc_id == "doc-A"
    assert env.page_count == 3
    assert env.incomplete is False
    assert [p.content[0].text for p in env.pages] == [
        "Page 0 content.",
        "Page 1 content.",
        "Page 2 content.",
    ]


def test_reducer_preserves_same_page_column_continuation_geometry() -> None:
    """Reducer must not absorb a right-column continuation into its left-column source block."""
    page = _page(sequence=0, doc_id="doc-continuation", total_pages=1).replace(
        payload=PageResult(
            content=[
                ContentBlock(
                    kind="text",
                    text="Operations and support expenses associated",
                    bbox=BBoxPt((10.0, 20.0, 110.0, 0.0)),
                    bbox_px=BBoxPx((10.0, 0.0, 110.0, 20.0)),
                ),
                ContentBlock(
                    kind="text",
                    text="with plans offering HBO Max.",
                    bbox=BBoxPt((300.0, 20.0, 400.0, 0.0)),
                    bbox_px=BBoxPx((300.0, 0.0, 400.0, 20.0)),
                ),
            ]
        )
    )

    env = _envelopes(list(ReducerStage().run(iter([page]))))[0].payload

    assert [block.text for block in env.pages[0].content] == [
        "Operations and support expenses associated",
        "with plans offering HBO Max.",
    ]
    assert env.pages[0].content[0].bbox_px == BBoxPx((10.0, 0.0, 110.0, 20.0))
    assert env.pages[0].content[1].bbox_px == BBoxPx((300.0, 0.0, 400.0, 20.0))


def test_out_of_order_arrival_emits_pages_in_sequence() -> None:
    """Multiprocess workers don't preserve page order. Reducer must
    sort by ``WorkUnit.sequence`` before assembling the envelope."""
    pages = [
        _page(sequence=2, doc_id="doc-B", total_pages=3),
        _page(sequence=0, doc_id="doc-B", total_pages=3),
        _page(sequence=1, doc_id="doc-B", total_pages=3),
    ]
    out = list(ReducerStage().run(iter(pages)))

    envs = _envelopes(out)
    assert len(envs) == 1
    env = envs[0].payload
    assert [p.content[0].text for p in env.pages] == [
        "Page 0 content.",
        "Page 1 content.",
        "Page 2 content.",
    ]


def test_multiple_docs_interleaved_emit_independently() -> None:
    pages = [
        _page(sequence=0, doc_id="doc-A", total_pages=2),
        _page(sequence=0, doc_id="doc-B", total_pages=2),
        _page(sequence=1, doc_id="doc-A", total_pages=2),
        _page(sequence=1, doc_id="doc-B", total_pages=2),
    ]
    out = list(ReducerStage().run(iter(pages)))

    envs = _envelopes(out)
    assert len(envs) == 2
    by_doc = {e.payload.doc_id: e.payload for e in envs}
    assert set(by_doc.keys()) == {"doc-A", "doc-B"}
    for env in by_doc.values():
        assert env.page_count == 2
        assert env.incomplete is False


def test_incomplete_doc_backfills_missing_page_to_stay_total() -> None:
    """Stream ends with only 2 of 3 expected pages (page 2 dropped without an error).
    For this unfiltered, untruncated, single-shard fixture, the reducer emits all 3 — the missing
    page backfilled
    as a flagged placeholder (empty content, ``worker_id='failed-…'``) — and marks the envelope
    ``incomplete=True``. Here missing pages are backfilled, so ``count(*) == pages_total``. See
    python/chowder/arrow/schema.py."""
    pages = [
        _page(sequence=0, doc_id="doc-C", total_pages=3),
        _page(sequence=1, doc_id="doc-C", total_pages=3),
    ]
    out = list(ReducerStage().run(iter(pages)))

    envs = _envelopes(out)
    assert len(envs) == 1
    env = envs[0].payload
    assert env.incomplete is True
    assert env.page_count == 3
    assert len(env.pages) == 3
    assert env.pages[2].route == "FAILED"
    assert env.pages[2].worker_id.startswith("failed")
    assert env.pages[2].content == ()
    # No exception was recorded for it, so the placeholder says so rather than carrying NULL.
    assert env.pages[2].error == "reduce: page was dropped by the parse pipeline without a result"
    assert env.pages[0].error is None and env.pages[1].error is None


def test_page_error_is_backfilled_to_keep_doc_total() -> None:
    """A page that ERRORED at a stage (an ErrorEnvelope wrapping the page unit, which carries the
    decompose page key) is accounted for and its slot backfilled — the doc still emits
    ``pages_total`` rows, the failed page a flagged placeholder, and the error is NOT passed
    through (it became a row). Emits as soon as all pages are resolved (no stream-end wait)."""

    from chowder.pdf.stages.decompose import DOC_PAGES_TOTAL_KEY

    page0 = _page(sequence=0, doc_id="doc-G", total_pages=2)
    failed_unit = _page(sequence=1, doc_id="doc-G", total_pages=2).replace(
        metadata={DOC_PAGES_TOTAL_KEY: 2}
    )
    err: ErrorEnvelope[Any] = ErrorEnvelope(
        item=failed_unit, exception=RuntimeError("stage boom"), stage_name="layout"
    )
    out = list(ReducerStage().run(iter([page0, err])))

    envs = _envelopes(out)
    assert len(envs) == 1
    env = envs[0].payload
    assert env.page_count == 2 and len(env.pages) == 2
    assert env.incomplete is True
    assert env.pages[1].route == "FAILED"
    assert env.pages[1].worker_id.startswith("failed")
    assert env.pages[1].error == "layout: RuntimeError: stage boom"
    assert env.pages[0].error is None
    assert not any(isinstance(x, ErrorEnvelope) for x in out)


def test_all_pages_fail_still_emits_total_rows() -> None:
    """Even when EVERY page of an openable doc fails, the reducer learns the page count from the
    error envelopes and emits ``pages_total`` flagged placeholder rows — so ``count(*)`` stays
    exact (== the pdfium page count) rather than collapsing the doc to zero rows."""

    from chowder.pdf.stages.decompose import DOC_PAGES_TOTAL_KEY

    errs: list[ErrorEnvelope[Any]] = [
        ErrorEnvelope(
            item=_page(sequence=i, doc_id="doc-H", total_pages=3).replace(
                metadata={DOC_PAGES_TOTAL_KEY: 3}
            ),
            exception=RuntimeError("boom"),
            stage_name="render",
        )
        for i in range(3)
    ]
    out = list(ReducerStage().run(iter(errs)))

    envs = _envelopes(out)
    assert len(envs) == 1
    env = envs[0].payload
    assert env.page_count == 3 and len(env.pages) == 3
    assert all(p.route == "FAILED" for p in env.pages)
    assert all(p.worker_id.startswith("failed") for p in env.pages)
    assert all(p.error == "render: RuntimeError: boom" for p in env.pages)
    assert env.incomplete is True


def test_budget_truncated_doc_emits_incomplete_via_normal_path() -> None:
    """A doc whose explode was cut short by a row budget arrives with
    ``total_in_parent`` == the truncated count and every page carrying
    ``EXPLODE_TRUNCATED_KEY``. It must complete through the NORMAL path — emitted
    as soon as its pages arrive, before the stream ends (no stream-end-flush
    metadata) — but tagged ``incomplete=True`` so it's never mistaken for (or
    cached as) the document's full parse."""

    from chowder.pipeline import EXPLODE_TRUNCATED_KEY

    truncated_pages = [
        _page(sequence=i, doc_id="doc-T", total_pages=2).replace(
            metadata={EXPLODE_TRUNCATED_KEY: True},
        )
        for i in range(2)
    ]
    # A following untruncated document checks output ordering and marker isolation.
    stream = [*truncated_pages, _page(sequence=0, doc_id="doc-U", total_pages=1)]
    out = list(ReducerStage().run(iter(stream)))

    envs = _envelopes(out)
    assert [e.payload.doc_id for e in envs] == ["doc-T", "doc-U"]
    truncated = envs[0]
    assert truncated.payload.incomplete is True
    assert truncated.payload.page_count == 2
    assert truncated.metadata == {}
    assert envs[1].payload.incomplete is False


def test_shard_anchors_thread_into_envelope() -> None:
    """Pages carrying the shard anchoring metadata (global page offset + the
    source doc's total page count) produce an envelope exposing both — on the
    normal completion path AND the stream-end flush."""

    from chowder.pdf.stages.decompose import (
        DOC_PAGES_TOTAL_KEY,
        DOC_UNIT_ID_KEY,
        SHARD_INDEX_KEY,
        SHARD_PAGE_OFFSET_KEY,
    )

    anchored = {
        SHARD_PAGE_OFFSET_KEY: 4,
        DOC_PAGES_TOTAL_KEY: 10,
        DOC_UNIT_ID_KEY: "unit-S",
        SHARD_INDEX_KEY: 1,
    }
    complete_shard = [
        _page(sequence=i, doc_id="doc-S#s1", total_pages=2).replace(metadata=dict(anchored))
        for i in range(2)
    ]
    # A second shard that never completes (1 of 2 pages) → stream-end flush.
    partial_shard = [
        _page(sequence=0, doc_id="doc-S#s2", total_pages=2).replace(
            metadata={SHARD_PAGE_OFFSET_KEY: 8, DOC_PAGES_TOTAL_KEY: 10},
        )
    ]
    out = list(ReducerStage().run(iter(complete_shard + partial_shard)))

    envs = {e.payload.doc_id: e.payload for e in _envelopes(out)}
    assert envs["doc-S#s1"].page_offset == 4
    assert envs["doc-S#s1"].pages_total == 10
    assert envs["doc-S#s1"].source_unit_id == "unit-S"
    assert envs["doc-S#s1"].shard_index == 1
    assert envs["doc-S#s1"].incomplete is False
    assert envs["doc-S#s2"].page_offset == 8
    assert envs["doc-S#s2"].pages_total == 10
    assert envs["doc-S#s2"].incomplete is True


def test_error_envelopes_pass_through() -> None:
    err: ErrorEnvelope[Any] = ErrorEnvelope(
        item="placeholder",
        exception=RuntimeError("upstream boom"),
        stage_name="upstream",
    )
    stream: list[WorkUnit[PageResult] | ErrorEnvelope[Any]] = [
        _page(sequence=0, doc_id="doc-D", total_pages=2),
        err,
        _page(sequence=1, doc_id="doc-D", total_pages=2),
    ]
    out = list(ReducerStage().run(iter(stream)))

    errs = [item for item in out if isinstance(item, ErrorEnvelope)]
    envs = _envelopes(out)
    assert len(errs) == 1
    assert errs[0].exception.args == ("upstream boom",)
    assert len(envs) == 1
    assert envs[0].payload.doc_id == "doc-D"


def test_late_arrival_after_emit_is_dropped() -> None:
    """Once a document envelope is emitted, late pages for it are silently dropped
    while its completed entry remains in the bounded deduplication window."""
    pages = [
        _page(sequence=0, doc_id="doc-E", total_pages=2),
        _page(sequence=1, doc_id="doc-E", total_pages=2),
        _page(sequence=2, doc_id="doc-E", total_pages=2),
    ]
    out = list(ReducerStage().run(iter(pages)))

    envs = _envelopes(out)
    assert len(envs) == 1
    assert envs[0].payload.page_count == 2


def test_doc_level_lossless_invariant_from_page_counters() -> None:
    """The doc-wide invariant is derivable from each PageResult's
    counters: sum(n_chars_in_page) == sum(n_chars_assigned) +
    sum(n_chars_unassigned). ReducerStage doesn't compute
    this — it's the consumer's responsibility — but the data must
    flow through untouched."""
    pages = [
        _page(sequence=0, doc_id="doc-F", total_pages=2, n_chars=100),
        _page(sequence=1, doc_id="doc-F", total_pages=2, n_chars=200),
    ]
    out = list(ReducerStage().run(iter(pages)))

    envs = _envelopes(out)
    assert len(envs) == 1
    env = envs[0].payload

    total_in_page = sum(p.n_chars_in_page for p in env.pages)
    total_assigned = sum(p.n_chars_assigned for p in env.pages)
    total_unassigned = sum(p.n_chars_unassigned for p in env.pages)

    assert total_in_page == 300
    assert total_in_page == total_assigned + total_unassigned


def test_completed_dedup_window_is_bounded_but_preserves_correctness(
    monkeypatch: Any,
) -> None:
    """`completed` is a bounded FIFO window, not O(#docs). With a tiny window, many
    distinct single-page docs each still emit EXACTLY once — the bound doesn't drop or duplicate
    normal docs under the exactly-once producer assumption. Late duplicates after eviction
    are outside this fixture’s guarantee."""
    # The native ReducerStage reads the window from CHOWDER_REDUCER_DEDUP_WINDOW at construction —
    # set the real knob (not a Python constant the native stage never reads) so the tiny window
    # actually takes effect and the eviction path is exercised.
    monkeypatch.setenv("CHOWDER_REDUCER_DEDUP_WINDOW", "2")
    pages = [_page(sequence=0, doc_id=f"doc-{i}", total_pages=1) for i in range(6)]
    envs = _envelopes(list(ReducerStage().run(iter(pages))))
    assert sorted(e.payload.doc_id for e in envs) == [f"doc-{i}" for i in range(6)]
    assert len(envs) == 6
