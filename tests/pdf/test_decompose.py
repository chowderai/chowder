"""Native DecomposeStage over small structured, text-heavy and larger PDF fixtures.

The public run method delegates to run_native_stage, so these also verify native
execution, page counting, streaming and corrupt-input error envelopes.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from chowder.pdf.stages import DecomposeStage
from chowder.pdf.types import Page
from chowder.pipeline import (
    EXPLODE_CEILING_KEY,
    EXPLODE_TRUNCATED_KEY,
    ROW_BUDGET_KEY,
    ErrorEnvelope,
    RowBudget,
    WorkUnit,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FORM_11K = DATA_DIR / "synthetic-text-10-pages.pdf"
RECSYS = DATA_DIR / "synthetic-cropbox-7-pages.pdf"
FORM_10Q = DATA_DIR / "synthetic-text-67-pages.pdf"


def _wrap(path: Path) -> WorkUnit[bytes]:
    return WorkUnit(payload=path.read_bytes(), parent_id=path.stem)


def _consume(
    stream: Iterable[object],
) -> tuple[list[WorkUnit[Page]], list[ErrorEnvelope[WorkUnit[bytes]]]]:
    """Drain a DecomposeStage output stream into (pages, errors) buckets."""
    pages: list[WorkUnit[Page]] = []
    errors: list[ErrorEnvelope[WorkUnit[bytes]]] = []
    for item in stream:
        if isinstance(item, ErrorEnvelope):
            errors.append(item)
        elif isinstance(item, WorkUnit):
            pages.append(item)
        else:
            raise AssertionError(f"unexpected output type: {type(item).__name__}")
    return pages, errors


def _expected_page_count(path: Path) -> int:
    pdf = pdfium.PdfDocument(str(path))
    try:
        return len(pdf)
    finally:
        pdf.close()


@pytest.mark.parametrize(
    "path",
    [pytest.param(FORM_11K, id="form-11k"), pytest.param(RECSYS, id="recsys")],
)
def test_decompose_emits_one_workunit_per_page(path: Path) -> None:
    parent = _wrap(path)
    expected = _expected_page_count(path)

    pages, errors = _consume(DecomposeStage().run([parent]))

    assert errors == []
    assert len(pages) == expected, f"expected {expected} pages, got {len(pages)}"


@pytest.mark.parametrize(
    "path",
    [pytest.param(FORM_11K, id="form-11k"), pytest.param(RECSYS, id="recsys")],
)
def test_decompose_attaches_correct_workunit_metadata(path: Path) -> None:
    parent = _wrap(path)
    pages, _ = _consume(DecomposeStage().run([parent]))

    expected = len(pages)
    for i, child in enumerate(pages):
        assert child.parent_id == parent.unit_id
        assert child.sequence == i
        assert child.total_in_parent == expected
        assert isinstance(child.payload, Page)


@pytest.mark.parametrize(
    "path",
    [pytest.param(FORM_11K, id="form-11k"), pytest.param(RECSYS, id="recsys")],
)
def test_decompose_children_are_self_contained_pdfs(path: Path) -> None:
    """Each emitted Page must be a valid standalone single-page PDF that
    PDFium can re-open without the parent.
    """
    parent = _wrap(path)
    pages, _ = _consume(DecomposeStage().run([parent]))

    for child in pages:
        single = pdfium.PdfDocument(child.payload.pdf_bytes)
        try:
            assert len(single) == 1, "decomposed page is not single-page"
            assert single[0].get_size()[0] > 0
        finally:
            single.close()


def test_decompose_handles_large_pdf_streamingly() -> None:
    """Partial-consumer sanity: stop after the first five page outputs and check metadata."""
    parent = _wrap(FORM_10Q)
    expected_total = _expected_page_count(FORM_10Q)
    assert expected_total > 20, f"{FORM_10Q.name} expected to be >20 pages; got {expected_total}"

    out_stream = DecomposeStage().run([parent])
    first_five: list[WorkUnit[Page]] = []
    for item in out_stream:
        assert isinstance(item, WorkUnit)
        first_five.append(item)
        if len(first_five) == 5:
            break

    assert len(first_five) == 5
    assert all(c.total_in_parent == expected_total for c in first_five)


def test_decompose_handles_multiple_documents() -> None:
    """Multiple parent PDFs in one stream — each gets its own parent_id and
    children are tagged correctly.
    """
    inputs = [_wrap(FORM_11K), _wrap(RECSYS)]
    pages, errors = _consume(DecomposeStage().run(inputs))

    assert errors == []
    parent_ids = {p.parent_id for p in pages}
    assert parent_ids == {inputs[0].unit_id, inputs[1].unit_id}


def test_decompose_wraps_malformed_pdf_in_error_envelope() -> None:
    """Garbage bytes → ErrorEnvelope, not a propagated exception.

    The downstream reducer treats envelopes as partial-doc markers; the
    pipeline keeps streaming.
    """
    malformed = WorkUnit(payload=b"this is not a PDF, not even close", parent_id="garbage")
    pages, errors = _consume(DecomposeStage().run([malformed]))

    assert pages == []
    assert len(errors) == 1
    assert errors[0].item is malformed
    assert errors[0].stage_name == "DecomposeStage"
    # The stage catches PdfiumError SPECIFICALLY; `isinstance(..., Exception)` is a tautology that
    # would also accept an API-drift AttributeError wrongly leaking through as a normal failure.
    assert isinstance(errors[0].exception, pdfium.PdfiumError)


def test_decompose_continues_after_one_failure() -> None:
    """A failure on one document doesn't stop the stream — subsequent good
    PDFs still decompose. Failure isolation is the whole point of envelope
    error handling.
    """
    inputs = [
        _wrap(FORM_11K),
        WorkUnit(payload=b"corrupt", parent_id="bad"),
        _wrap(RECSYS),
    ]
    pages, errors = _consume(DecomposeStage().run(inputs))

    assert len(errors) == 1
    assert errors[0].item.parent_id == "bad"

    parent_ids_with_pages = {p.parent_id for p in pages}
    assert parent_ids_with_pages == {inputs[0].unit_id, inputs[2].unit_id}


def _budgeted(path: Path, budget: RowBudget) -> WorkUnit[bytes]:
    return WorkUnit(
        payload=path.read_bytes(), parent_id=path.stem, metadata={ROW_BUDGET_KEY: budget}
    )


def test_budget_truncates_explode_to_grant() -> None:
    """A 3-row budget on a 10-page doc explodes exactly 3 pages — children
    carry the truncation marker (NOT the budget handle), ``total_in_parent``
    is the truncated count, and the budget is spent."""
    budget = RowBudget(3)
    total = _expected_page_count(FORM_11K)
    assert total > 3  # the fixture must actually exceed the budget

    pages, errors = _consume(DecomposeStage().run([_budgeted(FORM_11K, budget)]))

    assert errors == []
    assert len(pages) == 3
    for i, child in enumerate(pages):
        assert child.sequence == i
        assert child.total_in_parent == 3
        assert child.metadata["page_number"] == i + 1
        assert child.metadata[EXPLODE_TRUNCATED_KEY] is True
        assert ROW_BUDGET_KEY not in child.metadata
    assert budget.remaining == 0


def test_budget_covering_doc_means_no_truncation() -> None:
    """A budget larger than the document yields every page without a truncation
    marker, preserving eligibility for downstream caching."""
    budget = RowBudget(100)
    expected = _expected_page_count(FORM_11K)

    pages, errors = _consume(DecomposeStage().run([_budgeted(FORM_11K, budget)]))

    assert errors == []
    assert len(pages) == expected
    assert all(EXPLODE_TRUNCATED_KEY not in c.metadata for c in pages)
    assert all(c.total_in_parent == expected for c in pages)
    assert budget.remaining == 100 - expected


def test_exhausted_budget_skips_doc_without_opening() -> None:
    """With the quota spent, remaining docs are skipped entirely — not even
    opened. Garbage bytes prove it: opening them would raise/envelope."""
    budget = RowBudget(0)
    garbage = WorkUnit(
        payload=b"this is not a PDF", parent_id="g", metadata={ROW_BUDGET_KEY: budget}
    )
    pages, errors = _consume(DecomposeStage().run([garbage]))
    assert pages == []
    assert errors == []


def _page_capped(path: Path, ceiling: int) -> WorkUnit[bytes]:
    return WorkUnit(
        payload=path.read_bytes(), parent_id=path.stem, metadata={EXPLODE_CEILING_KEY: ceiling}
    )


def test_page_ceiling_caps_explode_to_leading_pages() -> None:
    """A page cap of 3 on a 10-page doc explodes exactly the LEADING 3 pages (1..3) — children
    carry the truncation marker (so the reducer emits the doc ``incomplete``, uncached),
    ``total_in_parent`` is the cap, and ``EXPLODE_CEILING_KEY`` never rides downstream. This is the
    ``read_documents WHERE page_number <= 3`` win: the ONNX parse of pages 4..N never runs."""
    total = _expected_page_count(FORM_11K)
    assert total > 3  # the fixture must exceed the cap for the test to mean anything

    pages, errors = _consume(DecomposeStage().run([_page_capped(FORM_11K, 3)]))

    assert errors == []
    assert len(pages) == 3
    for i, child in enumerate(pages):
        assert child.sequence == i
        assert child.total_in_parent == 3
        assert child.metadata["page_number"] == i + 1
        assert child.metadata[EXPLODE_TRUNCATED_KEY] is True
        assert EXPLODE_CEILING_KEY not in child.metadata


def test_page_ceiling_covering_doc_is_inert() -> None:
    """A cap at least as large as the document yields every page without a truncation
    marker and preserves the expected metadata."""
    total = _expected_page_count(FORM_11K)

    pages, errors = _consume(DecomposeStage().run([_page_capped(FORM_11K, total + 5)]))

    assert errors == []
    assert len(pages) == total
    assert all(EXPLODE_TRUNCATED_KEY not in c.metadata for c in pages)
    assert all(c.total_in_parent == total for c in pages)


def test_page_ceiling_is_per_document_not_stream_wide() -> None:
    """Unlike ``ROW_BUDGET_KEY`` (a stream-wide quota the first doc can exhaust), a page cap bounds
    EACH document independently — two docs each cap at 2 pages."""
    inputs = [_page_capped(FORM_11K, 2), _page_capped(RECSYS, 2)]

    pages, errors = _consume(DecomposeStage().run(inputs))

    assert errors == []
    first = [p for p in pages if p.parent_id == inputs[0].unit_id]
    second = [p for p in pages if p.parent_id == inputs[1].unit_id]
    assert len(first) == 2
    assert len(second) == 2
    assert all(c.metadata[EXPLODE_TRUNCATED_KEY] is True for c in first + second)


def test_page_ceiling_composes_with_row_budget() -> None:
    """Both bounds apply — the budget claims from the already-page-capped fan-out: a per-doc cap of
    5 AND a stream budget of 3 explodes ``min(5, 3) = 3`` pages, and the budget is spent."""
    budget = RowBudget(3)
    unit: WorkUnit[bytes] = WorkUnit(
        payload=FORM_11K.read_bytes(),
        parent_id=FORM_11K.stem,
        metadata={ROW_BUDGET_KEY: budget, EXPLODE_CEILING_KEY: 5},
    )

    pages, errors = _consume(DecomposeStage().run([unit]))

    assert errors == []
    assert len(pages) == 3
    assert budget.remaining == 0


def test_budget_spans_documents_in_one_stream() -> None:
    """One shared budget across docs: the first doc takes its full page count
    (complete, unmarked), the second only the remainder (truncated, marked)."""
    n_first = _expected_page_count(FORM_11K)
    budget = RowBudget(n_first + 2)
    inputs = [_budgeted(FORM_11K, budget), _budgeted(RECSYS, budget)]

    pages, errors = _consume(DecomposeStage().run(inputs))

    assert errors == []
    first = [p for p in pages if p.parent_id == inputs[0].unit_id]
    second = [p for p in pages if p.parent_id == inputs[1].unit_id]
    assert len(first) == n_first
    assert all(EXPLODE_TRUNCATED_KEY not in c.metadata for c in first)
    assert len(second) == 2
    assert all(c.metadata[EXPLODE_TRUNCATED_KEY] is True for c in second)
    assert all(c.total_in_parent == 2 for c in second)
    assert budget.exhausted


def test_unopenable_doc_reserves_one_failure_row() -> None:
    """An unopened document reserves its visible failure row; the rest funds real pages."""
    budget = RowBudget(5)
    inputs = [
        WorkUnit(payload=b"corrupt", parent_id="bad", metadata={ROW_BUDGET_KEY: budget}),
        _budgeted(RECSYS, budget),
    ]
    pages, errors = _consume(DecomposeStage().run(inputs))

    assert len(errors) == 1
    assert errors[0].item.parent_id == "bad"
    assert len(pages) == 4


def test_extraction_failure_refunds_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """A doc that opens but fails mid-extraction becomes an ErrorEnvelope and
    REFUNDS its claim — the failed claim funded no rows, so it must not starve
    the rest of the stream."""
    from chowder.pdf.stages import decompose as decompose_mod
    from pypdfium2._helpers.misc import PdfiumError

    # Inject at _extract_chunk_pages, which delegates to native pdfium_split_pages,
    # to check stage failure accounting at the extraction boundary.
    def _boom(parent_payload: bytes, indices: range) -> list[bytes]:
        raise PdfiumError("extract boom")

    monkeypatch.setattr(decompose_mod, "_extract_chunk_pages", _boom)
    budget = RowBudget(5)
    pages, errors = _consume(DecomposeStage().run([_budgeted(FORM_11K, budget)]))

    assert pages == []
    # Totality: one ANCHORED page-level envelope per claimed page (take=5) — the reducer
    # backfills 5 flagged rows, keeping count(*) == rows under the failure.
    assert len(errors) == 5
    assert [e.item.sequence for e in errors] == [0, 1, 2, 3, 4]
    assert budget.remaining == 5


def test_doc_over_shard_size_explodes_into_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    """A doc bigger than the shard size explodes into consecutive shard-keyed
    groups: local sequence/total per shard, GLOBAL page numbers, and the
    anchoring metadata (offset + doc total) on every child."""
    from chowder.pdf.stages import decompose as decompose_mod
    from chowder.pdf.stages.decompose import (
        DOC_PAGES_TOTAL_KEY,
        DOC_UNIT_ID_KEY,
        SHARD_INDEX_KEY,
        SHARD_PAGE_OFFSET_KEY,
    )

    monkeypatch.setattr(decompose_mod, "_shard_pages", lambda: 4)
    parent = _wrap(FORM_11K)
    total = _expected_page_count(FORM_11K)
    assert total == 10  # the shard math below assumes the 10-page fixture

    pages, errors = _consume(DecomposeStage().run([parent]))

    assert errors == []
    assert len(pages) == total
    assert [p.parent_id for p in pages] == (
        [f"{parent.unit_id}#s0"] * 4 + [f"{parent.unit_id}#s1"] * 4 + [f"{parent.unit_id}#s2"] * 2
    )
    assert [p.sequence for p in pages] == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
    assert [p.total_in_parent for p in pages] == [4] * 4 + [4] * 4 + [2] * 2
    assert [p.metadata["page_number"] for p in pages] == list(range(1, 11))
    assert [p.metadata[SHARD_PAGE_OFFSET_KEY] for p in pages] == [0] * 4 + [4] * 4 + [8] * 2
    assert all(p.metadata[DOC_PAGES_TOTAL_KEY] == total for p in pages)
    # Typed shard identity rides metadata — consumers never parse the fence key.
    assert all(p.metadata[DOC_UNIT_ID_KEY] == parent.unit_id for p in pages)
    assert [p.metadata[SHARD_INDEX_KEY] for p in pages] == [0] * 4 + [1] * 4 + [2] * 2
    assert all(EXPLODE_TRUNCATED_KEY not in p.metadata for p in pages)


def test_single_shard_doc_keeps_plain_parent_id() -> None:
    """A document within the shard size keeps its parent key without a ``#s`` suffix."""
    parent = _wrap(FORM_11K)
    pages, _ = _consume(DecomposeStage().run([parent]))
    assert all(p.parent_id == parent.unit_id for p in pages)
    assert all("#s" not in p.parent_id for p in pages)


def test_budget_and_shards_compose(monkeypatch: pytest.MonkeyPatch) -> None:
    """The budget claims the doc's grant up front; shards carve up the GRANT.
    Budget 6 over a 10-page doc at shard size 4 → shards of 4 + 2, every
    child truncation-marked (the doc as a whole is partial)."""
    from chowder.pdf.stages import decompose as decompose_mod

    monkeypatch.setattr(decompose_mod, "_shard_pages", lambda: 4)
    budget = RowBudget(6)
    parent = _budgeted(FORM_11K, budget)

    pages, errors = _consume(DecomposeStage().run([parent]))

    assert errors == []
    assert len(pages) == 6
    assert [p.total_in_parent for p in pages] == [4] * 4 + [2] * 2
    assert all(p.metadata[EXPLODE_TRUNCATED_KEY] is True for p in pages)
    assert budget.exhausted


def test_chunked_extraction_reopens_per_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Extraction proceeds in bounded chunks: ten pages at chunk size four produce
    three ``_extract_chunk_pages`` calls of sizes 4/4/2. These call counts check
    chunk boundaries, not the number of PDF parses inside the native helper."""
    from chowder.pdf.stages import decompose as decompose_mod

    monkeypatch.setattr(decompose_mod, "EXPLODE_CHUNK_PAGES", 4)
    real = decompose_mod._extract_chunk_pages
    chunks: list[int] = []

    def counting(parent_payload: bytes, indices: range) -> list[bytes]:
        chunks.append(len(indices))
        return real(parent_payload, indices)

    monkeypatch.setattr(decompose_mod, "_extract_chunk_pages", counting)

    pages, errors = _consume(DecomposeStage().run([_wrap(FORM_11K)]))
    assert errors == []
    assert len(pages) == 10
    assert chunks == [4, 4, 2], f"expected 3 chunked extractions, saw {chunks}"


def test_partial_consumer_extracts_only_the_chunks_it_pulls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pulling three pages must extract one chunk and stop.

    Counting extraction calls distinguishes demand-limited extraction from an eager
    fan-out. The earlier partial-consumer test checks outputs without these seam counts."""
    import itertools

    from chowder.pdf.stages import decompose as decompose_mod

    monkeypatch.setattr(decompose_mod, "EXPLODE_CHUNK_PAGES", 4)
    real = decompose_mod._extract_chunk_pages
    chunks: list[int] = []

    def counting(parent_payload: bytes, indices: range) -> list[bytes]:
        chunks.append(len(indices))
        return real(parent_payload, indices)

    monkeypatch.setattr(decompose_mod, "_extract_chunk_pages", counting)

    # 10 pages, chunk 4 → draining would extract [4, 4, 2]. Take 3 and walk away.
    taken = list(itertools.islice(DecomposeStage().run([_wrap(FORM_11K)]), 3))

    assert len(taken) == 3
    assert [p.sequence for p in taken] == [0, 1, 2]
    assert chunks == [4], f"a partial consumer must not extract the whole document, saw {chunks}"


def test_mid_doc_extraction_failure_keeps_emitted_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure mid-extraction (after chunks have streamed out) KEEPS the already-yielded
    pages AND emits one ANCHORED page-level ErrorEnvelope per unproduced page (sequence +
    total_in_parent + DOC_PAGES_TOTAL_KEY), so the reducer's accounting branch backfills
    flagged placeholders and count(*) == emitted rows holds even under failure. The old single
    document-level envelope carried no anchors, so a failed first chunk
    emitted a "0-page doc" while the probe counted the full page count). The unproduced
    remainder of the budget claim is still refunded."""
    from chowder.pdf.stages import decompose as decompose_mod

    monkeypatch.setattr(decompose_mod, "EXPLODE_CHUNK_PAGES", 4)
    real_extract = decompose_mod._extract_chunk_pages

    # Injected at the binding-agnostic seam (see test_extraction_failure_refunds_budget).
    def boom_at_6(parent_payload, indices):  # type: ignore[no-untyped-def]
        from pypdfium2._helpers.misc import PdfiumError

        if 6 in indices:
            raise PdfiumError("extract boom at page 6")
        return real_extract(parent_payload, indices)

    monkeypatch.setattr(decompose_mod, "_extract_chunk_pages", boom_at_6)
    budget = RowBudget(10)
    pages, errors = _consume(DecomposeStage().run([_budgeted(FORM_11K, budget)]))

    assert len(pages) == 4, "chunk 0 streamed before the failure; the failing chunk is dropped"
    # take=10, 4 produced → the 6 UNPRODUCED pages each get an anchored page-level envelope
    assert len(errors) == 6
    from chowder.pdf.stages.decompose import DOC_PAGES_TOTAL_KEY

    for want_seq, env in zip(range(4, 10), errors, strict=True):
        item = env.item
        assert item.sequence == want_seq and item.total_in_parent == 10
        assert DOC_PAGES_TOTAL_KEY in item.metadata, "the reducer's accounting anchor"
    # take=10, 4 produced → 6 refunded (the emitted pages' claim is spent: they became rows)
    assert budget.remaining == 6


def test_decompose_round_trip_preserves_page_count() -> None:
    """Decompose and re-merge must produce an importable PDF with the original
    total page count. This checks the count round-trip, not page content or order."""
    parent = _wrap(FORM_11K)
    pages, _ = _consume(DecomposeStage().run([parent]))
    expected = _expected_page_count(FORM_11K)

    merged = pdfium.PdfDocument.new()
    sources: list[pdfium.PdfDocument] = []
    try:
        for child in pages:
            src = pdfium.PdfDocument(child.payload.pdf_bytes)
            sources.append(src)
            merged.import_pages(src, [0])
        assert len(merged) == expected
    finally:
        merged.close()
        for src in sources:
            src.close()


def test_paced_budget_throttles_without_truncating(monkeypatch: pytest.MonkeyPatch) -> None:
    """A growable budget PACES the explode: with a live granter drip-feeding
    rows, every page explodes (no truncation marker, no incomplete), and the
    claims consumed match the pages produced."""
    import threading
    import time

    from chowder.pdf.stages import decompose as decompose_mod

    monkeypatch.setattr(decompose_mod, "EXPLODE_CHUNK_PAGES", 2)
    budget = RowBudget(0, growable=True)
    total = _expected_page_count(RECSYS)
    granted = 50
    stop = threading.Event()

    def _granter() -> None:  # drip 1 row at a time until the test is done
        left = granted
        while left and not stop.is_set():
            budget.grant(1)
            left -= 1
            time.sleep(0.002)

    t = threading.Thread(target=_granter, daemon=True)
    t.start()
    try:
        pages, errors = _consume(DecomposeStage().run([_budgeted(RECSYS, budget)]))
    finally:
        stop.set()
        t.join(timeout=5.0)

    assert errors == []
    assert len(pages) == total
    assert all(EXPLODE_TRUNCATED_KEY not in p.metadata for p in pages)


def test_paced_budget_valve_self_funds_when_grantor_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Liveness without a grantor: evidence arrives in emission-unit quanta,
    so a silent budget must not deadlock the explode — the anti-starvation
    valve self-funds each chunk after the patience window."""
    from chowder.pdf.stages import decompose as decompose_mod

    monkeypatch.setattr(decompose_mod, "EXPLODE_CHUNK_PAGES", 4)
    monkeypatch.setattr(decompose_mod, "_PACED_PATIENCE_S", 0.05)
    budget = RowBudget(0, growable=True)  # nobody will ever grant

    pages, errors = _consume(DecomposeStage().run([_budgeted(RECSYS, budget)]))

    assert errors == []
    assert len(pages) == _expected_page_count(RECSYS)
    assert all(EXPLODE_TRUNCATED_KEY not in p.metadata for p in pages)


def test_paced_budget_cancel_mid_wait_stops_promptly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled run aborts a paced wait instead of valve-funding it: the
    first funded chunk explodes, the next claim sees the cancel and stops —
    no error envelope, no further pages."""
    import threading

    from chowder._cancel import bind_cancel_token
    from chowder.pdf.stages import decompose as decompose_mod

    monkeypatch.setattr(decompose_mod, "EXPLODE_CHUNK_PAGES", 2)
    budget = RowBudget(0, growable=True)
    budget.grant(2)  # exactly one chunk's worth — the next claim must wait
    token = threading.Event()
    token.set()  # the run is already cancelled when the wait begins
    bind_cancel_token(token)
    try:
        pages, errors = _consume(DecomposeStage().run([_budgeted(RECSYS, budget)]))
    finally:
        bind_cancel_token(None)

    assert len(pages) == 2
    assert errors == []


def test_first_chunk_failure_still_yields_total_page_set_through_reducer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end totality guard: a ≤128-page doc whose first chunk
    fails used to emit ZERO rows while count(*) said N. Through Decompose → Reducer the doc
    must now emit exactly N flagged placeholder rows, marked incomplete."""
    from chowder.pdf.stages import decompose as decompose_mod
    from chowder.pdf.stages.reduce import ReducerStage
    from pypdfium2._helpers.misc import PdfiumError

    def _boom(parent_payload: bytes, indices: range) -> list[bytes]:
        raise PdfiumError("extract boom")

    monkeypatch.setattr(decompose_mod, "_extract_chunk_pages", _boom)
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(FORM_11K)
    try:
        n_pages = len(doc)
    finally:
        doc.close()
    assert n_pages > 0
    parent = WorkUnit(payload=FORM_11K.read_bytes(), parent_id=FORM_11K.stem)
    stream = DecomposeStage().run([parent])
    out = list(ReducerStage().run(stream))
    assert len(out) == 1, out
    env = out[0].payload
    assert env.page_count == n_pages and len(env.pages) == n_pages, (
        "a chunk-0 failure must still emit the doc's FULL page set as placeholders"
    )
    assert env.incomplete
    assert all(p.worker_id == "failed-reduce" for p in env.pages)
    assert all(p.route == "FAILED" for p in env.pages)


@pytest.mark.parametrize("cancelled", [False, True])
def test_unopenable_document_respects_paced_budget(monkeypatch, cancelled):
    import threading

    from chowder._cancel import bind_cancel_token, reset_cancel_token
    from chowder.pdf.stages import decompose as decompose_mod

    monkeypatch.setattr(decompose_mod, "_PACED_PATIENCE_S", 0.05)
    budget = RowBudget(0, growable=True)
    token = threading.Event()
    if cancelled:
        token.set()
    binding = bind_cancel_token(token)
    try:
        pages, errors = _consume(
            DecomposeStage().run(
                [WorkUnit(payload=b"corrupt", parent_id="bad", metadata={ROW_BUDGET_KEY: budget})]
            )
        )
    finally:
        reset_cancel_token(binding)
    assert pages == []
    assert len(errors) == (0 if cancelled else 1)
