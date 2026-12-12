"""The chowder DataFusion engine — ``chowder.Engine().sql(...)``.

Most tests use a deterministic stub classifier + synthetic Arrow tables, so they
run anywhere (no ``llama-server``, no ``HF_TOKEN``, no PDFs). Live Hub cases use
CHOWDER_TEST_HF_NETWORK (and a token for private data);
PDF/model integration cases retain their explicit suite gates.
"""

from __future__ import annotations

import http.server
import logging
import os
import threading
from collections.abc import Iterable

import chowder
import pyarrow as pa
import pytest
from _mock_inference import mock_backed_by
from _scheduler_probe import WindowSaturationGate
from chowder.ai_envelope import ModelProvenance
from chowder.arrow.schema import PAGE_COLUMN_NAMES

from tests.engine._mock_inference import BooleanResult


def _result(answer: bool) -> BooleanResult:
    return BooleanResult(answer=answer, confidence=None, raw_token=None)


# infer / embed emit the AI-function envelope struct {output, confidence, probabilities, error,
# input_tokens,
# input_ms, output_tokens, output_ms, model, model_id};
# ``_outputs`` pulls the ['output'] field of a result column for the value assertions, and
# ``_STUB_PROV`` is the provenance a stub ask stamps.
_STUB_PROV = ModelProvenance(model="stub-boolean", model_hash="a" * 64)


def _outputs(column: object) -> list:
    return [row["output"] for row in column.to_pylist()]  # type: ignore[attr-defined]


class KeywordAsk:
    """Deterministic stub: True iff the document contains ``keyword``. Counts the
    rows it actually classifies so a test can prove the AI-result cache dedupes the
    CSE double-call (``infer`` in both SELECT and WHERE)."""

    def __init__(self, keyword: str = "firm") -> None:
        self.keyword = keyword
        self.rows_classified = 0
        # One per mock callback invocation (the server sends one pair per request).
        self.batch_calls = 0

    def batch(self, items: Iterable[tuple[str, str]]) -> list[BooleanResult]:
        items = list(items)
        self.batch_calls += 1
        self.rows_classified += len(items)
        return [_result(self.keyword in (d or "").lower()) for (_q, d) in items]

    @property
    def provenance(self) -> ModelProvenance:
        return _STUB_PROV


def _register(engine: chowder.Engine, name: str, table: pa.Table) -> None:
    # Explicitly register a synthetic PyGen table to exercise infer without PDF parsing;
    # Engine.sql can also autocapture eligible frame tables.
    from chowder._native import PyGenProvider

    schema = table.schema

    def factory(hints) -> object:
        columns = hints.columns
        for b in table.to_batches():
            yield b if columns is None else b.select(columns)

    engine._session.register_table(name, PyGenProvider(schema, factory))


def _register_parquet(engine: chowder.Engine, name: str, table: pa.Table, tmp_path: object) -> None:
    """Write `table` to a parquet file and register it as a `ListingTable` named `name` — a FILE
    scan (whose scan absorbs projections), the counterpart to `_register`'s in-memory PyGen."""
    import pyarrow.parquet as pq

    path = tmp_path / f"{name}.parquet"  # type: ignore[operator]
    pq.write_table(table, path)
    engine._session.register_listing(name, [str(path)], "parquet", "", table.schema, pa.schema([]))


def _has_ai_op(plan: str) -> bool:
    """The AI-aware filter operator (``AiFilterExec``) fired — the continuous-feed rewrite of a
    ``WHERE infer(..., BOOL)``. (On a declined shape the plan keeps a stock ``FilterExec`` + the
    bare UDF instead, and this is False.)"""
    return "AiFilterExec" in plan


def _count_ai_ops(plan: str) -> int:
    return plan.count("AiFilterExec")


def test_sql_returns_streaming_relation(docs_table: pa.Table) -> None:
    with mock_backed_by(KeywordAsk()) as engine:
        _register(engine, "docs", docs_table)
        result = engine.sql("SELECT content, page FROM docs")
        assert isinstance(result, chowder.Relation)
        out = result.to_arrow_table()
        assert out.num_rows == 6
        assert out.schema.names == ["content", "page"]


def test_infer_in_select_and_where_with_limit(docs_table: pa.Table) -> None:
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", docs_table)
        out = engine.sql(
            "SELECT *, infer(content, 'mentions a firm?', BOOL) AS is_firm "
            "FROM docs WHERE infer(content, 'mentions a firm?', BOOL)['output'] LIMIT 2"
        ).to_arrow_table()
        assert out.num_rows == 2
        assert out.schema.names == ["content", "page", "is_firm"]
        assert _outputs(out.column("is_firm")) == [True, True]


def test_cse_double_call_is_memoized(docs_table: pa.Table) -> None:
    """``infer`` appears in both SELECT and WHERE — DataFusion evaluates it twice
    (Filter then Projection). The AI-result cache must make the projection pass a
    cache hit, so each unique document is classified exactly once."""
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", docs_table)
        engine.sql(
            "SELECT *, infer(content, 'q?', BOOL) AS x FROM docs "
            "WHERE infer(content, 'q?', BOOL)['output']"
        ).to_arrow_table()
    # 6 unique documents → 6 classifications, not 6 (filter) + matches (projection).
    assert ask.rows_classified == 6


def test_literal_infer_not_const_evaluated_at_plan_time(docs_table: pa.Table) -> None:
    """infer is registered Volatile, so DataFusion's const-evaluator must NOT fold an
    all-literal call at PLAN time. With Stable it folded ``infer('lit','q?', BOOL)`` to a
    literal during physical planning — running the model (and spawning the llama-server)
    inside ``physical_plan_string`` (documented inference-free) and bypassing the AI-aware
    operator's accounting."""
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", docs_table)
        plan = engine._session.physical_plan_string(
            "SELECT infer('a firm', 'q?', BOOL) AS x FROM docs"
        )
        assert ask.rows_classified == 0
        # The call survives into the physical plan (rewritten to the AI operator), not folded to a
        # literal at plan time — proving Volatile blocks the const-evaluator.
        assert "AiProjectExec" in plan


def test_ai_projection_over_file_scan_forms_operator(tmp_path) -> None:
    """A Boolean-infer + embed projection over a file-scan `ListingTable` must form
    `AiProjectExec` (the concurrent multi-model scheduler) and must NOT inline the AI UDFs into the
    parquet `DataSourceExec`. DataFusion's `ProjectionPushdown` absorbs a projection — INCLUDING our
    AI exprs — into a file scan via `try_pushdown_projection`, which deletes the `ProjectionExec`
    the rule matches → the models would run as serial per-batch UDFs (one progress bar, no pipeline
    parallelism). A `MemTable`/PyGen source refuses non-column projections, so the bug bit only
    file/object-store sources (e.g. `hf://` parquet, s3/gs); the early file-scan-scoped
    `AiProjectRule` claims the calls before pushdown can. Other tests cover this over PyGen; this is
    the file-scan regression."""
    tbl = pa.table({"question": ["q1", "q2", "q3"], "passage": ["p1", "p2", "p3"]})
    select = "SELECT *, infer(passage, question, BOOL) AS a, embed(passage) AS emb FROM t"
    # Bare, and with a LIMIT — the LIMIT puts a `LocalLimitExec` BETWEEN the projection and the scan
    # (an immediate-child-only check would miss it and pushdown would inline through the limit); the
    # rule walks the single-input chain down to the scan, so both must form `AiProjectExec`.
    with mock_backed_by(KeywordAsk()) as engine:
        _register_parquet(engine, "t", tbl, tmp_path)
        for query in (select, f"{select} LIMIT 2"):
            plan = engine._session.physical_plan_string(query)
            assert "AiProjectExec" in plan, query
            scan = next(ln for ln in plan.splitlines() if "DataSourceExec" in ln)
            # The AI calls live in AiProjectExec, NOT inlined into the parquet scan's projection.
            assert "infer(" not in scan and "embed(" not in scan, query


def test_file_scan_preserves_conveyor_early_exit(tmp_path) -> None:
    """The key property: over a file source, a `WHERE infer(.., BOOL) LIMIT k` predicate
    still drives the streaming conveyor with early-exit, and an `embed(..)` projection runs ONLY on
    the LIMIT survivors — identical to a non-file source. Counts ACTUAL inferences (not plan shape):
    of 12 rows, `infer` must classify far fewer (the conveyor stops once k matches are found) and
    `embed` must run ~k times, not 12. Guards against the file-scan projection rule accidentally
    dragging every row through inference (defeating the moat)."""
    rows = [f"{'firm ' if i % 2 == 0 else ''}doc {i}" for i in range(12)]
    tbl = pa.table({"content": rows, "page": list(range(12))})
    embed_calls = {"n": 0}

    def embed_cb(text: str) -> list[float]:
        embed_calls["n"] += 1
        return [float(len(text))] * 8

    ask = KeywordAsk("firm")
    with mock_backed_by(ask, embed=embed_cb) as engine:
        _register_parquet(engine, "src", tbl, tmp_path)
        out = engine.sql(
            "SELECT *, embed(content) AS e FROM src "
            "WHERE infer(content, 'firm?', BOOL)['output'] LIMIT 2"
        ).to_arrow_table()
    assert out.num_rows == 2
    assert ask.rows_classified < 12, "conveyor classified every row — early-exit defeated"
    assert embed_calls["n"] <= 4, (
        "embed ran on more than the LIMIT survivors — projection not gated"
    )


class _UnknownAsk:
    """Stub: the model answers ``unknown`` for every row (e.g. an unanswerable
    question over an unrelated document) → ``BooleanResult.answer is None``."""

    def batch(self, items: Iterable[tuple[str, str]]) -> list[BooleanResult]:
        return [BooleanResult(answer=None, confidence=0.985, raw_token="unknown") for _ in items]

    @property
    def provenance(self) -> ModelProvenance:
        return _STUB_PROV


def test_infer_unknown_maps_to_sql_null(docs_table: pa.Table) -> None:
    """An ``unknown`` verdict surfaces as SQL ``NULL`` in the column — three-valued
    logic — not a fabricated False. ``WHERE infer(..., BOOL).output`` then excludes it (null is
    not true) and ``infer(..., BOOL).output IS NULL`` targets it."""
    with mock_backed_by(_UnknownAsk()) as engine:
        _register(engine, "docs", docs_table)
        tbl = engine.sql(
            "SELECT *, infer(content, 'elephants?', BOOL) AS hit FROM docs"
        ).to_arrow_table()
        # unknown → null OUTPUT (not a null struct): every row still carries an envelope.
        assert _outputs(tbl.column("hit")) == [None] * docs_table.num_rows
        assert tbl.column("hit").null_count == 0


def test_infer_unknown_is_excluded_by_where(docs_table: pa.Table) -> None:
    """SQL three-valued logic: ``WHERE infer(..., BOOL).output`` keeps no rows when every verdict
    is ``unknown`` (NULL is not TRUE)."""
    with mock_backed_by(_UnknownAsk()) as engine:
        _register(engine, "docs", docs_table)
        out = engine.sql(
            "SELECT content FROM docs WHERE infer(content, 'q?', BOOL)['output']"
        ).to_arrow_table()
        assert out.num_rows == 0


def test_read_documents_bad_args_raise(docs_table: pa.Table) -> None:
    with mock_backed_by(KeywordAsk()) as engine:
        _register(engine, "docs", docs_table)
        for bad in ("read_documents(123)", "read_documents(NULL)", "read_documents('')"):
            with pytest.raises(Exception, match="read_documents"):
                engine.sql(f"SELECT * FROM {bad}")
        with pytest.raises(Exception, match="read_documents"):
            engine.sql("SELECT * FROM docs, LATERAL read_documents(content)")


def test_read_documents_empty_glob_streams_zero_rows() -> None:
    # A valid glob that matches no files plans + executes without parsing anything.
    with (
        mock_backed_by(KeywordAsk()) as engine,
        pytest.warns(RuntimeWarning, match="matched no files"),
    ):
        out = engine.sql("SELECT * FROM read_documents('/no/such/dir/*.pdf')").to_arrow_table()
        assert out.num_rows == 0
        assert out.schema.names == list(PAGE_COLUMN_NAMES)


def test_close_is_idempotent_and_blocks_use() -> None:
    engine = chowder.Engine()
    engine.close()
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.sql("SELECT 1")


def test_engine_is_collectable_when_dropped() -> None:
    """A dropped Engine (notebook ``engine = chowder.Engine()`` re-run) must become
    garbage-collectable so its ``llama-server`` is reaped — not pinned until process
    exit. The trap: the ``infer`` predicate + ``provider_maker`` handed to the Rust
    ``ChowderSession`` must capture LOCALS, not ``self``; capturing ``self`` forms an
    Engine→_session(Rust)→closure→Engine cycle that pyo3 hides from Python's GC, pinning
    the Engine (and its ~0.7 GB server) forever. Guards that regression with a stub ask
    (no real server needed — constructing the Engine already wires the closures)."""
    import gc
    import weakref

    engine = chowder.Engine()
    ref = weakref.ref(engine)
    # Drop the only strong ref (the handle) and confirm it collects — no Python<->Rust
    # cycle pins it.
    del engine
    gc.collect()
    assert ref() is None, (
        "Engine was not collected after being dropped — a Python<->Rust reference cycle "
        "is pinning it (its llama-server would leak until process exit)."
    )


def test_status(monkeypatch) -> None:
    with mock_backed_by(KeywordAsk()) as engine:
        st = engine.status()
        assert st["running"] is True
        assert st["engine"] == "datafusion"
        assert st["target_partitions"] >= 1

    # Deterministic both-directions guard: a session built with CHOWDER_TARGET_PARTITIONS=7 reports
    # 7
    # (the old code returned a hardcoded 1 regardless of the resolved parallelism).
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "7")
    with mock_backed_by(KeywordAsk()) as engine:
        assert engine.status()["target_partitions"] == 7


# Count model calls with a synthetic producer to verify WHERE+LIMIT stops near
# the needed matches instead of processing the whole corpus.
def _page_row(page_number: int, content: str, *, page_count: int) -> dict:
    """One full-PAGE_SCHEMA row for the synthetic producers — single home so
    a schema change is a one-site edit."""
    return {
        "source": "d.pdf",
        "page_number": page_number,
        "page_count": page_count,
        "content": content,
        "blocks": [],
        "has_table": False,
        "has_image": False,
        "has_ocr": False,
        "incomplete": False,
        "metadata": {
            "routing": "FAST",
            "error": None,
            "n_chars": len(content),
            "elapsed_s": 0.0,
            "cached": False,
        },
    }


def _synthetic_producer(n_pages: int, match_page: int):
    """An ``iter_document_batches`` stand-in: ``n_pages`` rows, only ``match_page`` (1-based)
    contains 'firm', chunked to the requested ``max_batch_rows``."""
    from chowder.arrow.schema import PAGE_SCHEMA

    def fake(
        pattern: str,
        *,
        columns=None,
        cache_dir=None,
        max_batch_rows: int = 64,
        limit=None,
        filters=None,
        budget=None,
        progress=None,
        _scan_progress=None,
        _onnx_runtime=None,
        _reader_config=None,
    ):  # type: ignore[no-untyped-def]
        buf = []
        for i in range(n_pages):
            # Distinct content per page (so the AI-result cache can't collapse rows —
            # we want the counter to measure rows actually run through the filter); only
            # the match page contains 'firm'.
            content = f"firm doc {i}" if (i + 1) == match_page else f"plain doc {i}"
            buf.append(_page_row(i + 1, content, page_count=n_pages))
            if len(buf) >= max_batch_rows:
                b = pa.RecordBatch.from_pylist(buf, schema=PAGE_SCHEMA)
                yield b if columns is None else b.select(columns)
                buf = []
        if buf:
            b = pa.RecordBatch.from_pylist(buf, schema=PAGE_SCHEMA)
            yield b if columns is None else b.select(columns)

    return fake


def test_infer_filter_limit_one_first_match_is_one_inference(monkeypatch) -> None:
    """``WHERE infer(..., BOOL).output LIMIT 1`` over a 500-page corpus whose match is page 1 runs
    the model exactly ONCE — the continuous ``AiFilterExec`` admission gate uses the remaining
    quota (1), so it evaluates row 1, matches, and stops (un-optimized: a whole batch)."""
    from chowder.arrow._producer import document as prod

    monkeypatch.setattr(prod, "iter_document_batches", _synthetic_producer(500, match_page=1))
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        out = engine.sql(
            "SELECT source, page_number FROM read_documents('x/*.pdf') "
            "WHERE infer(content, 'q', BOOL)['output'] LIMIT 1"
        ).to_arrow_table()
    assert out.num_rows == 1
    assert ask.rows_classified == 1, f"LIMIT 1 ran {ask.rows_classified} inferences — expected 1"


def test_infer_filter_deep_match_classifies_exactly_p(monkeypatch) -> None:
    """A deep match (page 200) classifies EXACTLY P — the position of the M-th match —
    with ZERO waste. ``AiFilterExec``'s feedback sizing never evaluates past the
    remaining quota, so ``LIMIT 1`` stops on the 200th page, not one inference further
    (the ramp it replaced wasted up to a bulk batch ⇒ ~255)."""
    from chowder.arrow._producer import document as prod

    monkeypatch.setattr(prod, "iter_document_batches", _synthetic_producer(500, match_page=200))
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        out = engine.sql(
            "SELECT source, page_number FROM read_documents('x/*.pdf') "
            "WHERE infer(content, 'q', BOOL)['output'] LIMIT 1"
        ).to_arrow_table()
    assert out.num_rows == 1
    classified = ask.rows_classified
    assert classified == 200, f"expected exactly 200 (zero waste), got {classified}"


def test_infer_reorder_runs_model_only_on_cheap_survivors(monkeypatch) -> None:
    """Cheap-first reorder: ``WHERE infer(..., BOOL).output AND page_number >= 50 LIMIT 1`` runs
    the model ONLY on rows that pass the cheap ``page_number >= 50`` filter — so with the match
    at page 100, ``infer`` runs on pages 50..100 (51), not on every page up to the
    match (100). ``AiFilterExec`` splits the predicate and prunes before the model."""
    from chowder.arrow._producer import document as prod

    monkeypatch.setattr(prod, "iter_document_batches", _synthetic_producer(300, match_page=100))
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        out = engine.sql(
            "SELECT page_number FROM read_documents('x/*.pdf') "
            "WHERE infer(content, 'q', BOOL)['output'] AND page_number >= 50 LIMIT 1"
        ).to_arrow_table()
    assert out.num_rows == 1
    assert out.column("page_number")[0].as_py() == 100
    # pages 50..100 inclusive = 51 classifications (pages 1..49 pruned cheaply, no model)
    assert ask.rows_classified == 51, f"expected 51 (cheap-pruned), got {ask.rows_classified}"


def test_conveyor_operator_preserves_zero_waste_moat(monkeypatch) -> None:
    """The conveyor — a continuous bounded feed, and since the sync sub-batch gather was deleted the
    optimized AI-filter path — preserves remaining-quota admission: the feed gate ``min(window, M -
    emitted)`` is the same
    zero-waste short-circuit. A deep ``WHERE infer(..., BOOL).output LIMIT 1`` classifies EXACTLY
    the match
    position (no waste), and cheap conjuncts still prune before the model. The ``explain()`` assert
    proves the operator fired at all (rather than a stock ``FilterExec`` + the bare UDF).
    Declined shapes retain stock FilterExec with the registered scalar UDF."""
    from chowder.arrow._producer import document as prod

    monkeypatch.setattr(prod, "iter_document_batches", _synthetic_producer(500, match_page=200))
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        result = engine.sql(
            "SELECT source, page_number FROM read_documents('x/*.pdf') "
            "WHERE infer(content, 'q', BOOL)['output'] LIMIT 1"
        )
        assert "AiFilterExec" in result.explain()
        out = result.to_arrow_table()
    assert out.num_rows == 1
    assert ask.rows_classified == 200, (
        f"conveyor LIMIT 1 ran {ask.rows_classified} inferences — expected 200 (zero waste)"
    )

    monkeypatch.setattr(prod, "iter_document_batches", _synthetic_producer(300, match_page=100))
    ask2 = KeywordAsk("firm")
    with mock_backed_by(ask2) as engine:
        out = engine.sql(
            "SELECT page_number FROM read_documents('x/*.pdf') "
            "WHERE infer(content, 'q', BOOL)['output'] AND page_number >= 50 LIMIT 1"
        ).to_arrow_table()
    assert out.num_rows == 1 and out.column("page_number")[0].as_py() == 100
    assert ask2.rows_classified == 51, (
        f"conveyor cheap-reorder ran {ask2.rows_classified} inferences — expected 51"
    )


def test_conveyor_keeps_window_saturated_across_batch_seams(monkeypatch) -> None:
    """The conveyor's DEFINING property vs the sync operator: it keeps ~``W`` inferences in flight
    CONTINUOUSLY — refilling the moment one resolves, and NOT draining to 0 at an input-batch seam
    (where the sync operator's per-sub-batch gather stalls).

    Events make both preconditions structural: the first window rendezvouses before completing,
    and each batch's final ``W - 1`` rows rendezvous and park until the next batch starts. The one
    remaining slot is therefore the only way forward. A drain-and-refill mutation cannot cross the
    gate, while machine speed cannot change the observation. Clearing the
    run-ahead override is required because a ceiling of one input batch legitimately forbids the
    conveyor from opening the next batch before the parked tail retires."""
    import threading

    window = 6
    n_per, n_batch = 12, 8
    monkeypatch.setenv("CHOWDER_AI_CONVEYOR_WINDOW", str(window))
    monkeypatch.delenv("CHOWDER_AI_FILTER_BUFFER", raising=False)
    initial_window_started = threading.Barrier(window, timeout=5)
    tail_windows_started = [threading.Barrier(window - 1, timeout=5) for _ in range(n_batch - 1)]
    next_batch_started = [threading.Event() for _ in range(n_batch - 1)]

    class ProbeAsk:
        """Records, at each inference START, which INPUT BATCHES have a row in flight (the batch
        index is parsed back out of the document, ``doc {b}_{i}``). A continuous feed still has the
        tail of batch ``b`` running when batch ``b+1``'s first row starts, so consecutive indices
        appear together; a drain-and-refill feed never shows two batches at once."""

        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._live: dict[int, int] = {}  # input batch index -> rows of it in flight
            self.peak = 0
            self.co_resident: set[int] = set()  # b, where b and b+1 were in flight together

        def batch(self, items: Iterable[tuple[str, str]]) -> list[BooleanResult]:
            items = list(items)
            batch_index, row_index = (int(part) for part in items[0][1].split()[1].split("_"))
            with self._lock:
                self._live[batch_index] = self._live.get(batch_index, 0) + 1
                self.peak = max(self.peak, sum(self._live.values()))
                live = set(self._live)
                self.co_resident.update(i for i in live if i + 1 in live)
            if batch_index == 0 and row_index < window:
                initial_window_started.wait()
            if batch_index > 0:
                # Record the overlap above before releasing the preceding batch's parked tail.
                next_batch_started[batch_index - 1].set()
            if row_index >= n_per - (window - 1) and batch_index < n_batch - 1:
                tail_windows_started[batch_index].wait()
                assert next_batch_started[batch_index].wait(timeout=5), (
                    f"batch {batch_index + 1} never started while batch {batch_index} was live"
                )
            with self._lock:
                self._live[batch_index] -= 1
                if not self._live[batch_index]:
                    # Absent, not zero: `i + 1 in live` above deliberately reads membership.
                    del self._live[batch_index]
            return [_result(True) for _ in items]

        @property
        def provenance(self) -> ModelProvenance:
            return _STUB_PROV

    # Use eight batches larger than the window to observe all seven seams directly;
    # a single missed overlap must remain visible rather than disappear in an average.
    batches = [
        pa.RecordBatch.from_pydict(
            {
                "content": [f"doc {b}_{i}" for i in range(n_per)],
                "page": [b * n_per + i for i in range(n_per)],
            }
        )
        for b in range(n_batch)
    ]
    rows = pa.Table.from_batches(batches)
    ask = ProbeAsk()
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", rows)
        out = engine.sql(
            "SELECT page FROM docs WHERE infer(content, 'q', BOOL)['output']"
        ).to_arrow_table()
    assert out.num_rows == n_per * n_batch

    # The barrier holds the first window together, so this observation has no scheduling tolerance.
    assert ask.peak == window
    # (2) The feed CROSSES every seam. Batch `b+1`'s first inference starts while batch `b` still
    #     has rows running — which can only happen if the feed refilled from the new input batch
    #     without waiting for the old one to drain. A wave feed (submit W, gather all W, submit the
    #     next W) never overlaps two input batches and reports 0 seams; see the mutation note in the
    #     docstring.
    seams = set(range(n_batch - 1))
    assert ask.co_resident == seams


def test_conveyor_runs_inferences_concurrently(monkeypatch) -> None:
    """The conveyor fills its exact configured inference window.

    The first ``window`` callbacks wait at a condition barrier until all have entered. This proves
    exact simultaneous occupancy without relying on handler start times or an approximate peak; a
    serial or under-filled scheduler cannot release the barrier and fails via its deadlock guard.
    """
    window = 4
    monkeypatch.setenv("CHOWDER_AI_CONVEYOR_WINDOW", str(window))
    n_rows = 8
    gate = WindowSaturationGate(window)

    class GatedAsk:
        def batch(self, items: Iterable[tuple[str, str]]) -> list[BooleanResult]:
            [_item] = list(items)
            gate.arrive()
            return [_result(True)]

        @property
        def provenance(self) -> ModelProvenance:
            return _STUB_PROV

    rows = pa.table({"content": [f"doc {i}" for i in range(n_rows)], "page": list(range(n_rows))})
    ask = GatedAsk()
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", rows)
        result = engine.sql("SELECT page FROM docs WHERE infer(content, 'q', BOOL)['output']")
        assert "AiFilterExec" in result.explain()
        out = result.to_arrow_table()

    assert out.num_rows == n_rows
    assert gate.arrivals == n_rows
    assert not gate.errors, "; ".join(gate.errors)


def test_conveyor_limit_returns_first_k_matches_under_scrambled_completion(monkeypatch) -> None:
    """Under a LIMIT the conveyor must return the SAME row-SET as the sync operator — the first
    ``k`` matches in document order — even though verdicts resolve OUT OF ORDER (completion order,
    not input order). An event-gated predicate parks row zero until row one completes, forcing one
    observable inversion; the set must still be exactly the first ``k`` matches. (Result ORDER is
    unspecified — no ORDER BY — so we compare sorted sets.)"""
    import threading

    monkeypatch.setenv("CHOWDER_AI_CONVEYOR_WINDOW", "8")
    row_one_completed = threading.Event()

    class ForcedOutOfOrderAsk:
        """Park row zero until row one completes, forcing an observable reorder."""

        def __init__(self) -> None:
            self.completed: list[int] = []
            self._lock = threading.Lock()

        def batch(self, items: Iterable[tuple[str, str]]) -> list[BooleanResult]:
            items = list(items)
            index = int(items[0][1].rsplit("doc", 1)[-1])
            if index == 0:
                assert row_one_completed.wait(timeout=5), "row one never ran concurrently"
            with self._lock:
                self.completed.append(index)
            if index == 1:
                row_one_completed.set()
            return [_result("yes" in (d or "")) for (_q, d) in items]

        @property
        def provenance(self) -> ModelProvenance:
            return _STUB_PROV

    # 8 docs, first 5 match → with window=8 the LIMIT-3 feed runs 3 matches CONCURRENTLY (maximal
    # out-of-order stress); the result must be the FIRST three matches, pages {0, 1, 2}.
    contents = [("yes " if i < 5 else "no ") + f"doc{i}" for i in range(8)]
    rows = pa.table({"content": contents, "page": list(range(8))})
    ask = ForcedOutOfOrderAsk()
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", rows)
        out = engine.sql(
            "SELECT page FROM docs WHERE infer(content, 'q', BOOL)['output'] LIMIT 3"
        ).to_arrow_table()
    assert ask.completed != sorted(ask.completed), (
        f"test precondition failed: completions stayed in input order {ask.completed}"
    )
    got = sorted(out.column("page").to_pylist())
    assert got == [0, 1, 2], f"LIMIT 3 returned {got}, expected the first 3 matches [0, 1, 2]"


def test_infer_reorder_applies_without_limit(monkeypatch) -> None:
    """Cheap-first reorder is NOT gated on ``LIMIT``: ``WHERE length(content) > 5 AND
    infer(..., BOOL).output`` with no limit still runs the model only on rows passing the cheap
    filter. Returns ALL matches (no early-exit), but the model never sees the short
    pages — ``AiFilterExec`` fires with ``fetch=unbounded``."""
    from chowder.arrow._producer import document as prod
    from chowder.arrow.schema import PAGE_SCHEMA

    def producer(
        pattern,
        *,
        columns=None,
        cache_dir=None,
        max_batch_rows=64,
        limit=None,
        filters=None,
        budget=None,
        progress=None,
        _scan_progress=None,
        _onnx_runtime=None,
        _reader_config=None,
    ):  # type: ignore[no-untyped-def]
        # even pages = "x" (len 1, pruned by length>5); odd pages long + DISTINCT (so the
        # AI cache can't collapse the count); 'firm' only at pages 5 & 15.
        for i in range(20):
            content = (
                "x"
                if i % 2 == 0
                else (f"mentions firm {i}" if i in (5, 15) else f"plain long line {i}")
            )
            row = _page_row(i, content, page_count=20)
            b = pa.RecordBatch.from_pylist([row], schema=PAGE_SCHEMA)
            yield b if columns is None else b.select(columns)

    monkeypatch.setattr(prod, "iter_document_batches", producer)
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        out = engine.sql(
            "SELECT page_number FROM read_documents('x/*.pdf') "
            "WHERE length(content) > 5 AND infer(content, 'q', BOOL)['output']"
        ).to_arrow_table()
    assert out.column("page_number").to_pylist() == [5, 15]
    assert ask.rows_classified == 10


def test_infer_full_scan_classifies_every_row(monkeypatch) -> None:
    """The full-scan add-a-column shape (no LIMIT) classifies EVERY page exactly once. The Rust
    transport is per-row (W concurrent in flight, not bulk-batched — the old Path-A batch
    granularity is gone), so we assert the count, not the batch shape."""
    from chowder.arrow._producer import document as prod

    monkeypatch.setattr(prod, "iter_document_batches", _synthetic_producer(500, match_page=1))
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        out = engine.sql(
            "SELECT source, page_number, infer(content, 'q', BOOL) AS is_firm "
            "FROM read_documents('x/*.pdf')"
        ).to_arrow_table()
    assert out.num_rows == 500
    assert ask.rows_classified == 500


def test_infer_projection_small_limit_fetches_only_m(monkeypatch) -> None:
    """``SELECT *, infer(..., BOOL) AS x … LIMIT M`` with no AI filter classifies exactly M
    rows (one per output row) — LIMIT bounds the input to min(M, N) rows, without requiring one
    inference batch. Here M=5 over
    a 500-page corpus runs the model 5 times, not 64."""
    from chowder.arrow._producer import document as prod

    monkeypatch.setattr(prod, "iter_document_batches", _synthetic_producer(500, match_page=1))
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        out = engine.sql(
            "SELECT source, page_number, infer(content, 'q', BOOL) AS is_firm "
            "FROM read_documents('x/*.pdf') LIMIT 5"
        ).to_arrow_table()
    assert out.num_rows == 5
    assert ask.rows_classified == 5, f"projection LIMIT 5 ran {ask.rows_classified} — expected 5"


_EMBED_NATIVE_DIM = 1024  # the mock returns a native-width raw vector; embed keeps the native width


class _RawEmbed:
    """Raw-vector embed stub for `mock_backed_by(embed=...)`: each text → a constant native-width
    (1024) vector; the Rust transport L2-normalizes it (no MRL slice — the output column is a
    ``fixed_size_list<float32, 1024>``, unit-norm). Counts rows embedded (a LIMIT-bounds-inference
    probe, peer of KeywordAsk.rows_classified); null text is never sent (the operator skips it)."""

    def __init__(self) -> None:
        self.rows_embedded = 0

    def __call__(self, text: str) -> list:
        self.rows_embedded += 1
        return [float(len(text) + 1)] * _EMBED_NATIVE_DIM


def test_embed_output_type_is_envelope_struct(docs_table: pa.Table) -> None:
    """``SELECT embed(content) AS v`` adds the uniform AI-function envelope struct column
    (``output`` = ``fixed_size_list<float32, N>`` at the model's embedding width, plus
    confidence/error/model/model_id) — proves the Rust ``return_field_from_args`` resolves the
    fixed-size envelope and round-trips the StructArray end to end through the FFI."""
    import numpy as np

    stub = _RawEmbed()
    with mock_backed_by(KeywordAsk(), embed=stub) as engine:
        _register(engine, "docs", docs_table)
        out = engine.sql("SELECT page, embed(content) AS v FROM docs").to_arrow_table()
    field = out.schema.field("v")
    assert pa.types.is_struct(field.type)
    assert [f.name for f in field.type] == [
        "output",
        "confidence",
        "error",
        "input_tokens",
        "input_ms",
        "output_tokens",
        "output_ms",
        "model",
        "model_id",
        "probabilities",
    ]
    assert pa.types.is_null(field.type.field("probabilities").type)
    output_type = field.type.field("output").type
    assert pa.types.is_fixed_size_list(output_type)
    assert output_type.list_size == _EMBED_NATIVE_DIM
    assert pa.types.is_float32(output_type.value_type)
    assert out.num_rows == docs_table.num_rows
    assert stub.rows_embedded == docs_table.num_rows
    env0 = out.column("v")[0].as_py()
    v0 = np.array(env0["output"], dtype=np.float32)
    assert len(v0) == _EMBED_NATIVE_DIM
    assert abs(float(np.linalg.norm(v0)) - 1.0) < 1e-5
    assert env0["confidence"] is None
    assert env0["error"] is None
    assert env0["model"] is not None
    assert len(env0["model_id"]) == 12
    int(env0["model_id"], 16)


def test_embed_projection_limit_bounds_inference(monkeypatch) -> None:
    """``SELECT embed(content) … LIMIT M`` runs the model on exactly M rows — embed is a
    non-boolean projection (never swept into AiFilterExec), so the LIMIT bounds inference
    (the parse bound is proven separately in
    ``test_embed_projection_limit_bounds_parse_real_decompose``, which counts real
    exploded pages)."""
    from chowder.arrow._producer import document as prod

    monkeypatch.setattr(prod, "iter_document_batches", _synthetic_producer(500, match_page=1))
    stub = _RawEmbed()
    with mock_backed_by(KeywordAsk(), embed=stub) as engine:
        out = engine.sql(
            "SELECT page_number, embed(content) AS v FROM read_documents('x/*.pdf') LIMIT 5"
        ).to_arrow_table()
    assert out.num_rows == 5
    assert stub.rows_embedded == 5, f"projection LIMIT 5 embedded {stub.rows_embedded} — expected 5"


def test_embed_composes_with_infer_and_read_documents(monkeypatch) -> None:
    """embed + infer + read_documents compose in one query (both AI projections under a
    LIMIT) — proves the two AI functions coexist and the LIMIT bounds both."""
    from chowder.arrow._producer import document as prod

    monkeypatch.setattr(prod, "iter_document_batches", _synthetic_producer(500, match_page=1))
    stub = _RawEmbed()
    ask = KeywordAsk("firm")
    with mock_backed_by(ask, embed=stub) as engine:
        out = engine.sql(
            "SELECT page_number, infer(content, 'q', BOOL) AS hit, embed(content) AS v "
            "FROM read_documents('x/*.pdf') LIMIT 3"
        ).to_arrow_table()
    assert out.num_rows == 3
    assert out.schema.names == ["page_number", "hit", "v"]
    v_type = out.schema.field("v").type
    assert pa.types.is_struct(v_type)
    assert pa.types.is_fixed_size_list(v_type.field("output").type)
    assert stub.rows_embedded == 3
    assert ask.rows_classified == 3


# ORDER BY/GROUP BY exercise the bare UDF transport without an AI operator rewrite.
def test_infer_in_order_by_runs_on_rust_transport() -> None:
    rows = pa.table({"content": ["a firm", "nope", "the firm corp", "zzz"], "page": [1, 2, 3, 4]})
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", rows)
        q = "SELECT content FROM docs ORDER BY infer(content, 'q', BOOL)['output'] DESC, page"
        plan = engine.sql(q).explain()
        assert "AiFilterExec" not in plan
        assert "AiProjectExec" not in plan
        out = engine.sql(q).to_arrow_table()
    contents = out.column("content").to_pylist()
    # True verdicts (contain 'firm') sort first under DESC; both firm rows precede both non-firm.
    assert contents[:2] == ["a firm", "the firm corp"]
    assert set(contents[2:]) == {"nope", "zzz"}
    # All 4 contents are distinct → no memo dedup → exactly 4 classifications. `> 0` would pass even
    # if an over-dedup regression silently under-counted (the sort/group output would be unchanged).
    assert ask.rows_classified == 4


def test_infer_in_group_by_runs_on_rust_transport() -> None:
    rows = pa.table({"content": ["a firm", "nope", "the firm corp", "zzz"], "page": [1, 2, 3, 4]})
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", rows)
        q = (
            "SELECT infer(content, 'q', BOOL)['output'] AS hit, count(*) AS n "
            "FROM docs GROUP BY infer(content, 'q', BOOL)['output']"
        )
        plan = engine.sql(q).explain()
        assert "AiFilterExec" not in plan
        assert "AiProjectExec" not in plan
        out = engine.sql(q).to_arrow_table()
    counts = {row["hit"]: row["n"] for row in out.to_pylist()}
    assert counts == {True: 2, False: 2}
    # GROUP BY and SELECT may race before memo insertion: the memo deduplicates
    # completed results but does not single-flight concurrent requests. Four distinct
    # rows therefore require between four and eight classifications.
    assert 4 <= ask.rows_classified <= 8


def test_conveyor_window_defaults_to_launch_plan_concurrency(monkeypatch) -> None:
    """P4: the in-flight window defaults to the resolved llama.cpp ``parallel`` value (one source
    of truth — the client feeds exactly the server's slot count), NOT a magic constant. It's visible
    in the plan; ``CHOWDER_AI_CONVEYOR_WINDOW`` still overrides it (tuning / tests)."""
    from chowder.llm.models import BOOLEAN_MODEL

    rows = pa.table({"content": ["a firm"], "page": [0]})
    monkeypatch.delenv("CHOWDER_AI_CONVEYOR_WINDOW", raising=False)
    with mock_backed_by(KeywordAsk()) as engine:
        _register(engine, "docs", rows)
        plan = engine.sql(
            "SELECT page FROM docs WHERE infer(content, 'q', BOOL)['output']"
        ).explain()
        assert f"window={BOOLEAN_MODEL.runtime.parallel}" in plan

    monkeypatch.setenv("CHOWDER_AI_CONVEYOR_WINDOW", "3")
    with mock_backed_by(KeywordAsk()) as engine:
        _register(engine, "docs", rows)
        plan = engine.sql(
            "SELECT page FROM docs WHERE infer(content, 'q', BOOL)['output']"
        ).explain()
        assert "window=3" in plan


def test_ai_projection_preserves_input_schema_metadata() -> None:
    """Regression: a ``SELECT infer(..., BOOL)`` over an input that carries SCHEMA-level metadata (a
    pandas DataFrame's ``pandas`` blob, a Parquet file's key/value metadata, ...) must not trip
    DataFusion's post-rule schema-invariant check. ``AiProjectExec`` builds a fresh output schema,
    so it must copy the input's schema metadata — else the rebuilt plan's schema differs from the
    original (metadata-only, invisible in the error's field Display) and planning fails with an
    internal "Schema mismatch". Covers the un-aliased whole-struct + the ``['output']`` shapes."""
    rows = pa.table(
        {"passage": ["Apple is a company.", "Dogs bark."], "question": ["q", "q"]}
    ).replace_schema_metadata({"pandas": "regression: a pandas-style schema blob"})
    with mock_backed_by(KeywordAsk("compan")) as engine:
        _register(engine, "docs", rows)
        # un-aliased whole-struct projection (the shape that surfaced the bug)
        whole = engine.sql("SELECT infer(passage, question, BOOL) FROM docs").to_arrow_table()
        assert _outputs(whole.column(0)) == [True, False]
        hit = engine.sql(
            "SELECT infer(passage, question, BOOL)['output'] AS hit FROM docs"
        ).to_arrow_table()
        assert hit.column("hit").to_pylist() == [True, False]


@pytest.mark.parametrize("frame", ["pandas", "polars"])
def test_ai_function_over_autocaptured_dataframe(frame: str) -> None:
    """The notebook shape end-to-end: a ``infer`` projection over an in-scope pandas / polars
    DataFrame, auto-captured via ``FROM df``. Both reach chowder through the Arrow PyCapsule
    interface
    — polars via ``__arrow_c_stream__`` (the generic path; its columns even arrive as
    ``string_view``, which the UDF coerces), pandas via the ``from_pandas`` fallback. Both carry
    schema-level metadata the projection operator must preserve. Locks the whole PyCapsule frame
    surface, not just a hand-built Arrow table."""
    lib = pytest.importorskip(frame)
    df = lib.DataFrame(  # noqa: F841 — referenced by name in the SQL (auto-captured)
        {"passage": ["Apple is a company.", "Dogs bark."], "question": ["q", "q"]}
    )
    with mock_backed_by(KeywordAsk("compan")) as engine:
        out = engine.sql(
            "SELECT infer(passage, question, BOOL)['output'] AS hit FROM df"
        ).to_arrow_table()
    assert out.column("hit").to_pylist() == [True, False]


# Use real explode/reduce with a fake page parser to test the complete LIMIT
# pushdown/budget/incomplete-cache chain without loading ML models.
_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
_PDF_10P = os.path.join(_DATA_DIR, "synthetic-text-10-pages.pdf")
_PDF_7P = os.path.join(_DATA_DIR, "synthetic-cropbox-7-pages.pdf")
_PDF_67P = os.path.join(_DATA_DIR, "synthetic-text-67-pages.pdf")


def _page_count(path: str) -> int:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        return len(pdf)
    finally:
        pdf.close()


@pytest.mark.parametrize(
    ("limit", "expected_rows", "expected_reason"),
    [(1, 1, "limit_reached"), (10, 10, "limit_reached"), (11, 10, "completed")],
)
def test_metadata_document_progress_counts_the_boundary_batch_before_limit_close(
    limit: int,
    expected_rows: int,
    expected_reason: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A LIMIT close cannot omit already-delivered pages from metadata-only progress."""
    import json

    with chowder.Engine(progress="json") as engine:
        table = engine.sql(
            f"SELECT page_number FROM read_documents('{_PDF_10P}') LIMIT {limit}"
        ).to_arrow_table()
        assert table.num_rows == expected_rows

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    final = [
        event
        for event in events
        if event.get("phase_id") == "source.documents" and event["event"] == "finished"
    ][-1]
    assert final["completed"] == final["total"] == 1
    assert final["metrics"]["pages"] == expected_rows
    assert final["termination_reason"] == expected_reason


def _mini_parse_pipeline(exploded: dict[str, int]):  # type: ignore[no-untyped-def]

    from chowder.pdf.stages import DecomposeStage, ReducerStage
    from chowder.pdf.types import BBoxPt, BBoxPx, ContentBlock, PageResult
    from chowder.pipeline import ErrorEnvelope, Pipeline, Stage

    class _FakeParse(Stage):
        def run(self, stream):  # type: ignore[no-untyped-def]
            for unit in stream:
                if isinstance(unit, ErrorEnvelope):
                    yield unit
                    del unit
                    continue
                exploded[unit.parent_id] = exploded.get(unit.parent_id, 0) + 1
                # Use distinct letter markers per page; boilerplate normalization can erase digits.
                # Encode the complete parent ID as decimal bytes to keep documents unique without
                # matching letter keywords, preventing memo dedup from hiding inference counts.
                n = unit.metadata.get("page_number", 1)
                marker = "abcdefghijklmnopqrstuvwxyz"[n % 26]
                doc_tag = "".join(f"{byte:03d}" for byte in unit.parent_id.encode())
                block = ContentBlock(
                    kind="text",
                    text=f"Fake {marker * 3} d{doc_tag} p{n} body sentence.",
                    bbox=BBoxPt((0.0, 1.0, 10.0, 11.0)),
                    bbox_px=BBoxPx((0.0, 0.0, 10.0, 10.0)),
                )
                result = PageResult(
                    content=[block], route="FAST", worker_id="fast-fake", render_dpi=144.0
                )
                yield unit.replace(payload=result)
                # Match native stages: retire the forwarded input before waiting
                # for the next source. Retaining its source credit across next()
                # would deliberately prevent replenishment at source window=1.
                del unit

    return Pipeline.linear([DecomposeStage(), _FakeParse(), ReducerStage()])


def test_limit_pushdown_bounds_parse_of_multipage_doc(tmp_path, monkeypatch) -> None:
    """``LIMIT 2`` over a 10-page doc explodes exactly 2 pages — the limit
    reaches the parse as a page budget instead of parsing all 10 and trimming
    after. The rows are marked ``incomplete`` (a prefix of the doc), and the
    truncated parse is NOT cached: a follow-up full scan re-parses all pages
    and emits them complete."""
    from chowder.arrow._producer import document as prod

    exploded: dict[str, int] = {}
    monkeypatch.setattr(prod, "get_pipeline", lambda **_kw: _mini_parse_pipeline(exploded))
    n_pages = _page_count(_PDF_10P)
    assert n_pages > 2  # the fixture must exceed the LIMIT for this to prove anything

    with mock_backed_by(KeywordAsk(), cache_dir=str(tmp_path / "cache")) as engine:
        out = engine.sql(
            f"SELECT page_number, incomplete FROM read_documents('{_PDF_10P}') LIMIT 2"
        ).to_arrow_table()
        assert out.num_rows == 2
        assert out.column("page_number").to_pylist() == [1, 2]
        assert out.column("incomplete").to_pylist() == [True, True]
        assert sum(exploded.values()) == 2, (
            f"LIMIT 2 exploded {sum(exploded.values())} pages — the budget didn't reach decompose"
        )

        # The truncated parse must not poison the cache: a full scan re-parses.
        full = engine.sql(
            f"SELECT page_number, incomplete, metadata['cached'] AS cached "
            f"FROM read_documents('{_PDF_10P}')"
        ).to_arrow_table()
        assert full.num_rows == n_pages
        assert all(i is False for i in full.column("incomplete").to_pylist())
        assert all(c is False for c in full.column("cached").to_pylist())
        assert sum(exploded.values()) == 2 + n_pages


def test_embed_projection_limit_bounds_parse_real_decompose(tmp_path, monkeypatch) -> None:
    """``SELECT embed(content) … LIMIT 2`` over a 10-page doc explodes exactly 2 pages —
    embed in the projection does NOT block limit pushdown, so ``fetch=2`` still reaches
    the scan → factory → RowBudget → DecomposeStage. Same proof as
    ``test_limit_pushdown_bounds_parse_of_multipage_doc`` (counts REAL exploded pages),
    but with the embed AI projection present."""
    from chowder.arrow._producer import document as prod

    exploded: dict[str, int] = {}
    monkeypatch.setattr(prod, "get_pipeline", lambda **_kw: _mini_parse_pipeline(exploded))
    n_pages = _page_count(_PDF_10P)
    assert n_pages > 2  # the fixture must exceed the LIMIT for this to prove anything

    stub = _RawEmbed()
    with mock_backed_by(
        KeywordAsk(),
        embed=stub,
        cache_dir=str(tmp_path / "cache"),
    ) as engine:
        out = engine.sql(
            f"SELECT page_number, embed(content) AS v FROM read_documents('{_PDF_10P}') LIMIT 2"
        ).to_arrow_table()
    assert out.num_rows == 2
    assert pa.types.is_struct(out.schema.field("v").type)
    assert stub.rows_embedded == 2
    assert sum(exploded.values()) == 2, (
        f"embed-projection LIMIT 2 exploded {sum(exploded.values())} pages — "
        "the budget didn't reach decompose (embed blocked the pushdown)"
    )


def test_limit_pushdown_spans_multiple_multipage_docs(tmp_path, monkeypatch) -> None:
    """Multi-doc × multi-page: a LIMIT spanning docs gives the first doc its
    full page count (complete + cached), the boundary doc only the remainder
    (truncated + incomplete + uncached), and never opens docs past the quota.
    The follow-up full scan serves the complete doc from cache and re-parses
    only the truncated/never-parsed ones."""
    import shutil

    from chowder.arrow._producer import document as prod

    docs = tmp_path / "docs"
    docs.mkdir()
    # Three DISTINCT files (the cache is content-addressed — a byte-identical
    # copy would replay another file's cache entry and void the assertions).
    shutil.copy(_PDF_10P, docs / "a.pdf")  # glob order: a (10p) parses first
    shutil.copy(_PDF_7P, docs / "b.pdf")  # boundary doc (7p)
    shutil.copy(_PDF_67P, docs / "c.pdf")  # past the quota — must never be opened
    n_a = _page_count(str(docs / "a.pdf"))
    n_b = _page_count(str(docs / "b.pdf"))
    n_c = _page_count(str(docs / "c.pdf"))
    limit = n_a + 2

    exploded: dict[str, int] = {}
    monkeypatch.setattr(prod, "get_pipeline", lambda **_kw: _mini_parse_pipeline(exploded))

    with mock_backed_by(KeywordAsk(), cache_dir=str(tmp_path / "cache")) as engine:
        out = engine.sql(
            f"SELECT source, incomplete FROM read_documents('{docs}/*.pdf') LIMIT {limit}"
        ).to_arrow_table()
        assert out.num_rows == limit
        rows = list(
            zip(
                [s.rsplit("/", 1)[-1] for s in out.column("source").to_pylist()],
                out.column("incomplete").to_pylist(),
                strict=True,
            )
        )
        assert rows.count(("a.pdf", False)) == n_a
        assert rows.count(("b.pdf", True)) == 2
        assert sorted(exploded.values()) == [2, n_a]
        assert sum(exploded.values()) == limit

        # Full scan: a.pdf replays from cache (no re-explode); b.pdf (truncated,
        # uncached) and c.pdf (never parsed) parse in full.
        full = engine.sql(
            f"SELECT source, incomplete, metadata['cached'] AS cached "
            f"FROM read_documents('{docs}/*.pdf')"
        ).to_arrow_table()
        assert full.num_rows == n_a + n_b + n_c
        assert all(i is False for i in full.column("incomplete").to_pylist())
        by_doc: dict[str, list[bool]] = {}
        for src, cached in zip(
            full.column("source").to_pylist(), full.column("cached").to_pylist(), strict=True
        ):
            by_doc.setdefault(src.rsplit("/", 1)[-1], []).append(cached)
        assert all(by_doc["a.pdf"]), "the complete first doc must be served from cache"
        assert not any(by_doc["b.pdf"]), "the truncated doc must have been re-parsed"
        assert not any(by_doc["c.pdf"])
        assert sum(exploded.values()) == limit + n_b + n_c


def test_where_boolean_limit_paces_parse_via_dynamic_budget(tmp_path, monkeypatch) -> None:
    """``WHERE infer(..., BOOL) LIMIT 1`` can't push the LIMIT to the scan (the filter blocks the
    pushdown), so the AI-filter rule wires a shared growable ``RowBudget`` the CONVEYOR grants to
    from observed selectivity — page-grain flow control (src/row_budget.rs).
    With the warmup shrunk below the corpus, a match in the first doc must BOUND the parse to the
    first doc(s): the 67-page bulk doc's pages must never explode. (Without the budget the producer
    would parse docs ahead under backpressure — the regression this guards against.)

    This is the DYNAMIC analog of ``test_limit_pushdown_spans_multiple_multipage_docs`` (which
    proves the STATIC, bare-LIMIT budget): same real ``DecomposeStage``, same exploded-page count,
    but the LIMIT now sits under a ``WHERE infer`` and is paced by the conveyor's grants."""
    import shutil

    from chowder.arrow._producer import document as prod

    # Shrink the budget warmup/floor so it can't cover the whole corpus up front (the default
    # 128-page warmup would eagerly grant all 84 pages). The warmup must stay ≥ the first doc's
    # explode chunk, to avoid waiting for DecomposeStage's bounded anti-starvation self-funding
    # valve.
    monkeypatch.setenv("CHOWDER_DYN_WARMUP_ROWS", "11")  # ≥ a.pdf (10p), ≪ corpus (84p)
    monkeypatch.setenv("CHOWDER_DYN_FLOOR_ROWS", "1")

    docs = tmp_path / "docs"
    docs.mkdir()
    # Three DISTINCT files (content-addressed cache — a byte copy would replay another's entry).
    shutil.copy(_PDF_10P, docs / "a.pdf")  # glob order: a parses first; the match is here
    shutil.copy(_PDF_7P, docs / "b.pdf")  # small boundary doc (the optimistic est may sweep it in)
    shutil.copy(_PDF_67P, docs / "c.pdf")  # the BULK — the budget must bound its pages OUT
    n_a = _page_count(str(docs / "a.pdf"))
    n_b = _page_count(str(docs / "b.pdf"))
    n_c = _page_count(str(docs / "c.pdf"))

    exploded: dict[str, int] = {}
    monkeypatch.setattr(prod, "get_pipeline", lambda **_kw: _mini_parse_pipeline(exploded))

    # KeywordAsk("body") matches every fake page → the LIMIT 1 is satisfied on a.pdf's first page.
    with mock_backed_by(KeywordAsk("body"), cache_dir=str(tmp_path / "cache")) as engine:
        out = engine.sql(
            f"SELECT page_number FROM read_documents('{docs}/*.pdf') "
            f"WHERE infer(content, 'q', BOOL)['output'] LIMIT 1"
        ).to_arrow_table()

    assert out.num_rows == 1
    # Bounded: a.pdf (the match doc) parses; the optimistic estimator may also sweep in the small
    #    boundary doc b.pdf — but the 67-page bulk c.pdf must never explode. That gap (≤ n_a+n_b vs
    #    the full n_a+n_b+n_c) IS the flow control: the parse paces to the LIMIT, never runs away.
    total = sum(exploded.values())
    assert n_a <= total <= n_a + n_b, (
        f"WHERE infer LIMIT 1 exploded {total} pages; the dynamic budget must bound the parse to "
        f"the first doc(s) and never explode the {n_c}-page bulk c.pdf (want {n_a}..{n_a + n_b})"
    )


def test_huge_doc_shards_instead_of_being_skipped(tmp_path, monkeypatch) -> None:
    """A document over CHOWDER_SHARD_PAGES (here forced to 4 against a 10-page
    doc) parses in shards instead of being silently skipped: the budget still
    bounds a LIMIT peek, a full scan yields EVERY page with global numbering,
    the manifest column proves doc-level completeness (count == page_count),
    and the multi-shard doc IS cached (shard spool merge) — later scans
    replay page-ordered cached rows without re-parsing."""
    from chowder.arrow._producer import document as prod
    from chowder.pdf.stages import decompose as decompose_mod

    monkeypatch.setattr(decompose_mod, "_shard_pages", lambda: 4)
    exploded: dict[str, int] = {}
    monkeypatch.setattr(prod, "get_pipeline", lambda **_kw: _mini_parse_pipeline(exploded))
    n_pages = _page_count(_PDF_10P)

    with mock_backed_by(KeywordAsk(), cache_dir=str(tmp_path / "cache")) as engine:
        # 1) The budget composes with shards: LIMIT 2 explodes exactly 2 pages
        #    (truncated → incomplete → never cached).
        peek = engine.sql(
            f"SELECT page_number, incomplete FROM read_documents('{_PDF_10P}') LIMIT 2"
        ).to_arrow_table()
        assert peek.num_rows == 2
        assert peek.column("incomplete").to_pylist() == [True, True]
        assert sum(exploded.values()) == 2

        # 2) Full scan: every page parses — nothing skipped — and the shard
        #    spool assembles one complete cache entry behind the scenes.
        out = engine.sql(
            f"SELECT page_number, page_count, incomplete, metadata['cached'] AS cached "
            f"FROM read_documents('{_PDF_10P}') ORDER BY page_number"
        ).to_arrow_table()
        assert out.num_rows == n_pages
        assert out.column("page_number").to_pylist() == list(range(1, n_pages + 1))
        assert all(t == n_pages for t in out.column("page_count").to_pylist())
        assert all(i is False for i in out.column("incomplete").to_pylist())
        assert sum(exploded.values()) == 2 + n_pages

        # 3) Doc-level completeness is the manifest check — expressible in SQL
        #    — and this scan replays the merged cache entry (no re-parse).
        status = engine.sql(
            f"SELECT count(*) = max(page_count) AS complete "
            f"FROM read_documents('{_PDF_10P}') GROUP BY source"
        ).to_arrow_table()
        assert status.column("complete").to_pylist() == [True]
        assert sum(exploded.values()) == 2 + n_pages, "cached multi-shard doc must not re-parse"

        again = engine.sql(
            f"SELECT page_number, page_count, metadata['cached'] AS cached "
            f"FROM read_documents('{_PDF_10P}')"
        ).to_arrow_table()
        assert again.column("page_number").to_pylist() == list(range(1, n_pages + 1))
        assert all(c is True for c in again.column("cached").to_pylist())
        assert all(t == n_pages for t in again.column("page_count").to_pylist())
        assert sum(exploded.values()) == 2 + n_pages


def test_sharded_doc_counts_once_in_progress(tmp_path, monkeypatch, capsys) -> None:
    """A multi-shard document is ONE document to the progress bar, with ALL its pages.

    The regression: ``DrivePipeline`` fires ``on_doc`` per shard ENVELOPE, so dropping the
    reporter's dedup made a single 10-page doc sharded at 4 report ``3/1`` documents (a bar at
    300%) and ``parsed_documents: 3``. ``pages`` must still sum across the shards — the dedup is
    on the document counter, not on the page accounting."""
    import json

    import chowder
    from chowder.arrow._producer import document as prod
    from chowder.pdf.stages import decompose as decompose_mod

    monkeypatch.setattr(decompose_mod, "_shard_pages", lambda: 4)
    exploded: dict[str, int] = {}
    monkeypatch.setattr(prod, "get_pipeline", lambda **_kw: _mini_parse_pipeline(exploded))
    n_pages = _page_count(_PDF_10P)

    with chowder.Engine(progress="json", cache_dir=str(tmp_path / "cache")) as engine:
        out = engine.sql(
            f"SELECT page_number, content FROM read_documents('{_PDF_10P}')"
        ).to_arrow_table()
    assert out.num_rows == n_pages
    assert n_pages > 4, "the fixture must exceed the forced shard size or nothing shards"

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    parse = [e for e in events if e["kind"] == "parse" and e["event"] == "finished"]
    assert parse, "the parse phase must report"
    assert parse[-1]["completed"] == 1, (
        f"one sharded document counted {parse[-1]['completed']} times (regression: one tick per "
        f"shard envelope, so the bar read {parse[-1]['completed']}/1)"
    )
    assert parse[-1]["total"] == 1
    assert parse[-1]["metrics"]["parsed_documents"] == 1
    assert parse[-1]["metrics"]["pages"] == n_pages, "pages must sum over EVERY shard"


def test_blocks_and_metadata_are_queryable_in_sql(tmp_path, monkeypatch) -> None:
    """The analytical-base-table columns work in chowder's own SQL: ``blocks``
    is a non-empty nested list<struct> (UNNEST serves the block grain — the
    future read_blocks as a projection), ``metadata`` is a typed struct
    (``metadata['routing']`` — no JSON functions needed). The second query is served from the
    CACHE, so this also proves the nested columns survive the cache round-trip and the
    ``_stamp`` struct rebuild."""
    from chowder.arrow._producer import document as prod

    exploded: dict[str, int] = {}
    monkeypatch.setattr(prod, "get_pipeline", lambda **_kw: _mini_parse_pipeline(exploded))
    n_pages = _page_count(_PDF_10P)

    with mock_backed_by(KeywordAsk(), cache_dir=str(tmp_path / "cache")) as engine:
        out = engine.sql(
            f"SELECT source, blocks, has_image, metadata['routing'] AS routing "
            f"FROM read_documents('{_PDF_10P}')"
        ).to_arrow_table()
        assert out.num_rows == n_pages
        block_lists = out.column("blocks").to_pylist()
        assert all(len(blocks) == 1 for blocks in block_lists)
        first = block_lists[0][0]
        assert first["kind"] == "text"
        assert first["content"].endswith("body sentence.")
        assert len(first["bbox"]) == 4
        assert first["has_ocr"] is False
        assert first["repeated_boilerplate"] is False
        assert out.column("routing").to_pylist() == ["FAST"] * n_pages
        assert out.column("has_image").to_pylist() == [False] * n_pages
        assert set(out.column("source").to_pylist()) == {str(_PDF_10P)}

        # Block grain via UNNEST — served from the cache this time (the first
        # query parsed + cached), proving nested columns replay intact.
        before = sum(exploded.values())
        kinds = engine.sql(
            f"SELECT unnest(blocks)['kind'] AS kind FROM read_documents('{_PDF_10P}')"
        ).to_arrow_table()
        assert sum(exploded.values()) == before, "second scan must come from the cache"
        assert kinds.num_rows == n_pages
        assert set(kinds.column("kind").to_pylist()) == {"text"}


def test_dynamic_budget_paces_parse_under_ai_filter(tmp_path, monkeypatch) -> None:
    """``WHERE infer(..., BOOL) LIMIT 1`` over a multi-doc corpus: the dynamic
    budget (granted by AiFilterExec from observed selectivity) paces the
    parse, so the 67-page tail document never fully parses once the quota is
    met — the corpus-tail waste the static pushdown cannot reach (DataFusion
    correctly refuses to push a LIMIT through a filter).
    See src/row_budget.rs."""
    import shutil

    from chowder.arrow._producer import document as prod

    monkeypatch.setenv("CHOWDER_DYN_WARMUP_ROWS", "4")
    monkeypatch.setenv("CHOWDER_DYN_FLOOR_ROWS", "2")
    docs = tmp_path / "docs"
    docs.mkdir()
    shutil.copy(_PDF_10P, docs / "a.pdf")
    shutil.copy(_PDF_7P, docs / "b.pdf")
    shutil.copy(_PDF_67P, docs / "c.pdf")  # the tail the budget should spare

    exploded: dict[str, int] = {}
    monkeypatch.setattr(prod, "get_pipeline", lambda **_kw: _mini_parse_pipeline(exploded))
    # _FakeParse text embeds alphabet[page_number % 26]; page 2 -> 'c' * 3.
    ask = KeywordAsk("ccc")
    with mock_backed_by(ask, cache_dir=str(tmp_path / "cache")) as engine:
        out = engine.sql(
            f"SELECT page_number FROM read_documents('{docs}/*.pdf') "
            "WHERE infer(content, 'q', BOOL)['output'] LIMIT 1"
        ).to_arrow_table()
    assert out.num_rows == 1
    assert out.column("page_number").to_pylist() == [2]
    total = sum(exploded.values())
    assert all(v < 67 for v in exploded.values()), "the 67-page tail doc must not fully parse"
    assert total < 40, f"dynamic budget should spare the corpus tail (exploded {total}/84)"


def test_dynamic_budget_zero_matches_full_scan_terminates(tmp_path, monkeypatch) -> None:
    """The liveness + correctness anchor: zero matches under a LIMIT must
    degrade to a FULL scan (every page parsed — the correct amount of work)
    and terminate — the anti-starvation valve guarantees the paced parse can
    never hang even though the grantor sees no matches."""
    import shutil

    from chowder.arrow._producer import document as prod

    monkeypatch.setenv("CHOWDER_DYN_WARMUP_ROWS", "4")
    monkeypatch.setenv("CHOWDER_DYN_FLOOR_ROWS", "2")
    docs = tmp_path / "docs"
    docs.mkdir()
    shutil.copy(_PDF_10P, docs / "a.pdf")
    shutil.copy(_PDF_7P, docs / "b.pdf")
    shutil.copy(_PDF_67P, docs / "c.pdf")
    n_total = sum(_page_count(str(docs / f)) for f in ("a.pdf", "b.pdf", "c.pdf"))

    exploded: dict[str, int] = {}
    monkeypatch.setattr(prod, "get_pipeline", lambda **_kw: _mini_parse_pipeline(exploded))
    ask = KeywordAsk("zzzzzz")
    with mock_backed_by(ask, cache_dir=str(tmp_path / "cache")) as engine:
        out = engine.sql(
            f"SELECT page_number FROM read_documents('{docs}/*.pdf') "
            "WHERE infer(content, 'q', BOOL)['output'] LIMIT 1"
        ).to_arrow_table()
    assert out.num_rows == 0  # differential anchor: pacing never loses rows
    assert sum(exploded.values()) == n_total, "zero matches must converge to the full scan"
    assert ask.rows_classified == n_total


def test_nested_ai_filters_over_one_scan_install_single_grantor(tmp_path, monkeypatch) -> None:
    """Two stacked ``infer`` filters (each with a LIMIT) over ONE read_documents scan plan as
    nested ``AiFilterExec``s above a single ``PyGenExec``. The OUTER rule must NOT install a SECOND
    parse budget over the inner one's — a double-install would overwrite the scan's handle, orphan
    the inner grantor, and break the pacing that spares undeparsed documents (guarded by
    ``count_unbudgeted_pygen_scans`` in ``ai_rules.rs``).

    This asserts that invariant DETERMINISTICALLY, in the physical plan: EXACTLY ONE
    ``AiFilterExec`` is the budget ``grantor`` (the inner filter that first budgeted the shared
    scan); the outer is a non-grantor. A regressed guard would surface a SECOND ``grantor``. This
    replaces an earlier runtime parse-count assertion that was a feedback-loop TIMING race (the
    budget's selectivity must outrun the mock-fast parse to spare docs — unschedulable on a 2-CPU CI
    runner, so it flaked for lack of cores, not a regression). The runtime pacing this protects is
    covered on CI by the real-model ``test_read_documents_limit_short_circuits_parse``; here we
    check the structural cause, which is deterministic and runner-independent."""
    import shutil

    from chowder.arrow._producer import document as prod

    docs = tmp_path / "docs"
    docs.mkdir()
    shutil.copy(_PDF_10P, docs / "a.pdf")  # glob order: a parses first; match at its page 2
    shutil.copy(_PDF_7P, docs / "b.pdf")
    shutil.copy(_PDF_67P, docs / "c.pdf")

    monkeypatch.setattr(prod, "get_pipeline", lambda **_kw: _mini_parse_pipeline({}))
    # _FakeParse embeds alphabet[page % 26]; page 2 -> 'c' * 3, so 'ccc' matches every doc's page 2.
    ask = KeywordAsk("ccc")
    q = (
        f"SELECT page_number FROM ("
        f"  SELECT page_number, content FROM read_documents('{docs}/*.pdf') "
        f"  WHERE infer(content, 'inner?', BOOL)['output'] LIMIT 1"
        f") WHERE infer(content, 'outer?', BOOL)['output'] LIMIT 1"
    )
    with mock_backed_by(ask, cache_dir=str(tmp_path / "cache")) as engine:
        result = engine.sql(q)
        plan = result.explain()
        assert _count_ai_ops(plan) == 2, plan
        assert plan.count("PyGenExec") == 1, plan
        # ...and EXACTLY ONE of them owns the parse budget. A second ``grantor`` would mean the
        # outer rule double-installed over the inner's handle — the regression this test catches.
        assert plan.count("grantor") == 1, plan
        out = result.to_arrow_table()
    assert out.column("page_number").to_pylist() == [2]


requires_hf_token = pytest.mark.skipif(
    not os.environ.get("HF_TOKEN"),
    reason="read_documents parses PDFs via models from a private HF repo; set HF_TOKEN to run.",
)

# Live Hub tests require CHOWDER_TEST_HF_NETWORK=1 independently of HF_TOKEN,
# which CI also supplies for unrelated model tests.
requires_hf_network = pytest.mark.skipif(
    not os.environ.get("CHOWDER_TEST_HF_NETWORK"),
    reason="live HuggingFace Hub network test; set CHOWDER_TEST_HF_NETWORK=1 to run.",
)


@requires_hf_token
def test_read_documents_limit_short_circuits_parse(tmp_path, monkeypatch) -> None:
    """``read_documents(... ) LIMIT 1`` bounds rows emitted by the real producer and leaves
    no observed Python child processes. This does not count every prefetched page or prove
    retirement of every native worker."""
    import multiprocessing as mp
    import time

    from chowder.arrow._producer import document as prod

    real = prod.iter_document_batches
    counter = {"pages": 0}

    def counting(pattern: str, **kw: object):  # type: ignore[no-untyped-def]
        for b in real(pattern, **kw):
            counter["pages"] += b.num_rows
            yield b

    monkeypatch.setattr(prod, "iter_document_batches", counting)

    glob = os.path.join(os.path.dirname(__file__), "..", "data", "*.pdf")
    # Empty cache_dir (tmp_path) ensures cold execution; counter.pages measures emitted producer
    # rows.
    with mock_backed_by(KeywordAsk(), cache_dir=str(tmp_path)) as engine:
        out = engine.sql(
            f"SELECT source, page_number FROM read_documents('{glob}') LIMIT 1"
        ).to_arrow_table()
        assert out.num_rows == 1
        parsed = counter["pages"]

    # The baseline fixture corpus had 551 pages across 14 PDFs; 200 is a generous
    # early-exit ceiling, deliberately below a full-corpus parse.
    assert 0 < parsed < 200, f"LIMIT 1 parsed {parsed} pages — expected an early-exit"
    deadline = time.monotonic() + 10.0
    while (children := mp.active_children()) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not children, f"abandoned parse left orphaned workers: {children}"


def test_sql_autocaptures_in_scope_arrow_table() -> None:
    with chowder.Engine() as engine:
        people = pa.table({"id": [1, 2, 3], "name": ["a", "b", "c"]})  # noqa: F841
        out = engine.sql("SELECT name FROM people WHERE id > 1 ORDER BY id").to_arrow_table()
        assert out.column("name").to_pylist() == ["b", "c"]


def test_sql_autocaptures_join_of_two_scope_tables() -> None:
    with chowder.Engine() as engine:
        people = pa.table({"id": [1, 2, 3], "name": ["a", "b", "c"]})  # noqa: F841
        orders = pa.table({"pid": [1, 1, 3], "amt": [10, 20, 5]})  # noqa: F841
        out = engine.sql(
            "SELECT p.name, sum(o.amt) AS total FROM people p "
            "JOIN orders o ON p.id = o.pid GROUP BY 1 ORDER BY 1"
        ).to_arrow_table()
        assert dict(
            zip(out.column("name").to_pylist(), out.column("total").to_pylist(), strict=True)
        ) == {"a": 30, "c": 5}


def test_sql_autocapture_self_join_rescans() -> None:
    with chowder.Engine() as engine:
        people = pa.table({"id": [1, 2, 3]})  # noqa: F841
        out = engine.sql(
            "SELECT count(*) AS n FROM people a JOIN people b ON a.id = b.id"
        ).to_arrow_table()
        assert out.column("n").to_pylist() == [3]


def test_sql_autocapture_drops_temp_after_close() -> None:
    with chowder.Engine() as engine:
        people = pa.table({"id": [1]})  # noqa: F841
        engine.sql("SELECT * FROM people").to_arrow_table()
        again = engine.sql("SELECT count(*) AS n FROM people").to_arrow_table()
        assert again.column("n").to_pylist() == [1]


def test_sql_autocapture_rolls_back_on_partial_registration_failure(monkeypatch) -> None:
    """If registering the Nth in-scope table raises, the names already registered this
    call must be rolled back — not left pinned in the session catalog as stale snapshots."""
    with chowder.Engine() as engine:
        good = pa.table({"x": [1]})  # noqa: F841 — referenced by name in the SQL
        bad = pa.table({"y": [2]})  # noqa: F841

        registered: list[str] = []
        orig_named = engine._register_named

        def _named(name: str, table: object) -> None:
            registered.append(name)
            if len(registered) == 2:  # fail registering the SECOND table
                raise RuntimeError("register boom")
            orig_named(name, table)  # type: ignore[arg-type]

        released: list[str] = []
        orig_release = engine._release_input
        monkeypatch.setattr(engine, "_register_named", _named)
        monkeypatch.setattr(
            engine, "_release_input", lambda n: (released.append(n), orig_release(n))[1]
        )

        with pytest.raises(RuntimeError, match="register boom"):
            engine.sql("SELECT * FROM good, bad").to_arrow_table()
        assert registered[0] in released


def test_sql_non_table_scope_var_is_not_captured() -> None:
    with chowder.Engine() as engine:
        not_a_table = 42  # noqa: F841 (referenced by name in the SQL below)
        # match= pins it to the table-resolution error, not ANY exception (a syntax error, a panic,
        # or a regression where the scope var WAS captured and then failed differently).
        with pytest.raises(Exception, match="not_a_table"):
            engine.sql("SELECT * FROM not_a_table").to_arrow_table()


def test_sql_autocaptures_pandas() -> None:
    pd = pytest.importorskip("pandas")
    with chowder.Engine() as engine:
        pdf = pd.DataFrame({"a": [1, 2, 3, 4]})  # noqa: F841
        out = engine.sql("SELECT avg(a) AS m FROM pdf").to_arrow_table()
        assert out.column("m").to_pylist() == [2.5]


def test_sql_autocaptures_polars() -> None:
    pl = pytest.importorskip("polars")
    with chowder.Engine() as engine:
        pf = pl.DataFrame({"k": [1, 2], "v": ["x", "y"]})  # noqa: F841
        out = engine.sql("SELECT v FROM pf WHERE k = 2").to_arrow_table()
        assert out.column("v").to_pylist() == ["y"]


def test_copying_capsule_is_lazily_re_exported_not_snapshotted() -> None:
    """A COPYING / lazy Arrow-PyCapsule frame (pandas, a DuckDB relation whose export
    allocates fresh buffers) is a LAZY, re-scannable replacement scan: re-exported per
    scan, NOT snapshotted once with ``pa.table(obj)`` (which would MATERIALIZE the copy).
    Proven with a wrapper that re-materializes fresh Arrow each export and counts them:
    a snapshot exports once at capture; the lazy provider re-exports on every run, each
    run correct. (A ZERO-COPY frame -- polars -- instead becomes a MemTable, since the
    snapshot is free; see the kNN cache tests.)"""

    class CopyingCapsule:
        """Re-materializes fresh Arrow from Python data each export (a copy), counts exports."""

        def __init__(self, data: dict) -> None:
            self._data = data
            self.exports = 0

        def __arrow_c_stream__(self, requested_schema: object = None) -> object:
            self.exports += 1
            return pa.table(self._data).__arrow_c_stream__(requested_schema)

    src = CopyingCapsule({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    with chowder.Engine() as engine:
        res = engine.sql("SELECT a, b FROM src WHERE a >= 2")
        first = res.to_arrow_table()
        after_first = src.exports
        second = res.to_arrow_table()
        after_second = src.exports

    assert first.column("a").to_pylist() == [2, 3]
    assert second.column("a").to_pylist() == [2, 3]
    assert after_second > after_first  # …but ONLY a lazy re-export bumps the count each scan


def test_sql_autocaptures_reader_lazily_short_circuiting_limit() -> None:
    """An in-scope RecordBatchReader is registered LAZILY: a LIMIT must short-circuit
    it (commitment #1/#8), not drain the whole reader up front. Regression — the old
    path read_all()'d the reader at bind time, parsing the entire corpus before LIMIT."""
    schema = pa.schema({"i": pa.int64()})
    pulled: list[int] = []

    def _batches():
        for i in range(100):
            pulled.append(i)  # observe how far the source was actually consumed
            yield pa.record_batch({"i": [i]}, schema=schema)

    with chowder.Engine() as engine:
        r = pa.RecordBatchReader.from_batches(schema, _batches())  # noqa: F841
        out = engine.sql("SELECT i FROM r LIMIT 3").to_arrow_table()
        assert out.column("i").to_pylist() == [0, 1, 2]
        assert len(pulled) < 100, f"LIMIT did not short-circuit the reader (pulled {len(pulled)})"


def test_sql_autocaptured_reader_is_one_shot_not_silently_empty() -> None:
    """A one-shot reader scanned twice (self-join) must raise a clear error, not
    silently return an empty second scan."""
    schema = pa.schema({"id": pa.int64()})
    with chowder.Engine() as engine:
        r = pa.RecordBatchReader.from_batches(  # noqa: F841
            schema, [pa.record_batch({"id": [1, 2, 3]}, schema=schema)]
        )
        with pytest.raises(Exception, match=r"one-shot.*pa\.RecordBatchReader\.read_all\(\)"):
            engine.sql("SELECT count(*) AS n FROM r a JOIN r b ON a.id = b.id").to_arrow_table()


@pytest.mark.parametrize("reader_child", [False, True], ids=["table", "reader"])
def test_sql_streams_unfiltered_union_dataset_with_exact_files(tmp_path, reader_child) -> None:
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    selected = tmp_path / "selected.parquet"
    pq.write_table(pa.table({"id": [1, 2]}), selected)
    pq.write_table(pa.table({"id": [99]}), tmp_path / "unselected.parquet")
    table = pa.table({"id": [3]})
    if reader_child:
        try:
            memory_child = ds.dataset(table.to_reader())
        except TypeError:
            pytest.skip("This PyArrow version does not accept a RecordBatchReader in dataset()")
    else:
        memory_child = ds.dataset(table)
    union_data = ds.dataset([ds.dataset([selected]), memory_child])  # noqa: F841 - captured by SQL

    with chowder.Engine() as engine:
        hidden = selected.rename(tmp_path / "hidden.parquet")
        try:
            result = engine.sql("SELECT id FROM union_data ORDER BY id")
        finally:
            hidden.rename(selected)
        for _ in range(2):
            assert result.to_arrow_table().to_pylist() == [{"id": 1}, {"id": 2}, {"id": 3}]


def test_sql_streams_scanner_with_caller_projection_and_filter(tmp_path) -> None:
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"id": [1, 2, 3], "label": ["a", "b", "c"]}), path)
    scanner = ds.dataset(path).scanner(  # noqa: F841 - captured by SQL
        columns={"label": ds.field("label"), "key": ds.field("id") + 10},
        filter=ds.field("id") > 1,
    )
    hidden = path.rename(tmp_path / "hidden.parquet")
    with chowder.Engine() as engine:
        result = engine.sql("SELECT key FROM scanner WHERE label != 'c'")
        hidden.rename(path)
        for _ in range(2):
            assert result.to_arrow_table().to_pylist() == [{"key": 12}]
        count = engine.sql("SELECT count(*) AS n FROM scanner")
        assert count.to_arrow_table().to_pylist() == [{"n": 2}]


@pytest.mark.parametrize("use_threads", [True, False])
def test_sql_streams_one_shot_scanner_lazily_and_rejects_reuse(use_threads) -> None:
    import pyarrow.dataset as ds

    schema = pa.schema({"id": pa.int64()})
    pulled = []

    batch_count = 10_000

    def batches():
        for i in range(batch_count):
            pulled.append(i)
            yield pa.record_batch([pa.array([i])], schema=schema)

    scanner = ds.Scanner.from_batches(  # noqa: F841 - captured by SQL
        batches(), schema=schema, use_threads=use_threads, batch_readahead=0
    )
    with chowder.Engine() as engine:
        result = engine.sql("SELECT id FROM scanner LIMIT 1")
        assert pulled == []
        assert result.to_arrow_table().to_pylist() == [{"id": 0}]
        if use_threads:
            assert 0 < len(pulled) < batch_count

        with pytest.raises(chowder.SQLExecutionError, match=r"one-shot PyArrow Scanner.*already"):
            result.to_arrow_table()


@pytest.mark.parametrize("delimiter", [",", "|"])
def test_parallel_buffer_backed_dataset(delimiter) -> None:
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        import sys
        import chowder
        import pyarrow as pa
        import pyarrow.csv as csv
        import pyarrow.dataset as ds

        fmt = ds.CsvFileFormat(parse_options=csv.ParseOptions(delimiter=sys.argv[1]))
        fragments = [
            fmt.make_fragment(pa.py_buffer(f"id\\n{i}\\n".encode())) for i in range(3)
        ]
        data = ds.FileSystemDataset(fragments, pa.schema({"id": pa.int64()}), fmt)
        with chowder.Engine() as engine:
            engine._register_dataset("buffers", data)
            query = engine.sql("SELECT sum(id) AS total FROM buffers")
            assert "PyGenExec: partitions=3" in query.explain()
            assert query.to_arrow_table().to_pylist() == [{"total": 3}]
        """
    )
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code, delimiter],
        env={**os.environ, "CHOWDER_TARGET_PARTITIONS": "3"},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("union", [False, True])
def test_fallback_scan_partitions(tmp_path, monkeypatch, union) -> None:
    import pyarrow.csv as csv
    import pyarrow.dataset as ds

    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "3")
    paths = []
    for i in range(7):
        path = tmp_path / f"{i}.csv"
        path.write_text(f"id|value\n{i}|{i * 2}\n")
        paths.append(path)
    fmt = ds.CsvFileFormat(parse_options=csv.ParseOptions(delimiter="|"))
    data = (
        ds.dataset([ds.dataset(path, format=fmt) for path in paths])
        if union
        else ds.dataset(paths, format=fmt)
    ).filter(ds.field("id") > 0)
    with chowder.Engine() as engine:
        engine._register_dataset("fallback", data)
        query = engine.sql("SELECT count(*) AS n, sum(value) AS s FROM fallback WHERE id < 6")
        assert "PyGenExec: partitions=3" in query.explain()
        for _ in range(2):
            assert query.to_arrow_table().to_pylist() == [{"n": 5, "s": 30}]
        assert engine.sql("SELECT count(*) FROM fallback").to_arrow_table()[0][0].as_py() == 6
        assert "PyGenExec: partitions" not in engine.sql("SELECT * FROM fallback").explain()
        for predicate in ("", " WHERE id > 1"):
            limited = engine.sql(f"SELECT id FROM fallback{predicate} LIMIT 1")
            assert "PyGenExec: partitions" not in limited.explain()
            assert limited.to_arrow_table().num_rows == 1
        paths[-1].unlink()
        with pytest.raises(chowder.SQLExecutionError, match=r"6\.csv"):
            query.to_arrow_table()


@pytest.mark.parametrize("format_name", ["custom-csv", "orc"])
def test_file_dataset_fallback_streams_and_short_circuits_limit(tmp_path, format_name) -> None:
    import pyarrow.csv as csv
    import pyarrow.dataset as ds
    import pyarrow.fs as fs

    path = tmp_path / "data"
    schema = pa.schema({"id": pa.int64(), "label": pa.string()})
    if format_name == "custom-csv":
        path.write_text("id|label\n" + "".join(f"{i}|label-{i}\n" for i in range(100)))
        file_format = ds.CsvFileFormat(parse_options=csv.ParseOptions(delimiter="|"))
    else:
        orc = pytest.importorskip("pyarrow.orc")
        orc.write_table(
            pa.table({"id": list(range(100)), "label": [f"label-{i}" for i in range(100)]}),
            path,
        )
        file_format = ds.OrcFileFormat()

    batches_pulled = []

    class ObservedScanner:
        def __init__(self, scanner):
            self.scanner = scanner

        def to_batches(self):
            for batch in self.scanner.to_batches():
                batches_pulled.append(batch.num_rows)
                yield batch

    class ObservedDataset(ds.FileSystemDataset):
        def to_table(self, **kwargs):
            pytest.fail("Registration materialized the file-backed dataset")

        def scanner(self, **kwargs):
            return ObservedScanner(super().scanner(batch_size=1, **kwargs))

    filesystem = fs.LocalFileSystem()
    fragment = file_format.make_fragment(str(path), filesystem=filesystem)
    dataset = ObservedDataset([fragment], schema, file_format, filesystem)
    with chowder.Engine() as engine:
        engine._register_dataset("fallback", dataset)
        query = engine.sql("SELECT label FROM fallback LIMIT 1")
        assert batches_pulled == []
        for _ in range(2):
            assert query.to_arrow_table().to_pylist() == [{"label": "label-0"}]
        assert 0 < sum(batches_pulled) < 100


def test_partitioned_file_dataset_fallback_prunes_before_read(tmp_path, monkeypatch) -> None:
    import pyarrow.csv as csv
    import pyarrow.dataset as ds
    from chowder.engine import _native_scan

    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "2")
    scans = []
    batches = _native_scan._pyarrow_batches

    def observe(scanner):
        scans.append(scanner)
        yield from batches(scanner)

    monkeypatch.setattr(_native_scan, "_pyarrow_batches", observe)
    paths = []
    for year in (2023, 2024):
        folder = tmp_path / f"year={year}"
        folder.mkdir()
        path = folder / "data.csv"
        path.write_text(f"id|label\n{year}|selected\n")
        paths.append(path)
    schema = pa.schema({"id": pa.int64(), "label": pa.string(), "year": pa.int32()})
    dataset = ds.dataset(
        paths,
        format=ds.CsvFileFormat(parse_options=csv.ParseOptions(delimiter="|")),
        partitioning="hive",
        schema=schema,
    )
    paths[0].unlink()

    with chowder.Engine() as engine:
        engine._register_dataset("fallback", dataset)
        query = engine.sql("SELECT sum(id) FROM fallback WHERE year = 2024")
        assert "PyGenExec: partitions=2" in query.explain()
        assert query.to_arrow_table()[0][0].as_py() == 2024
        assert len(scans) == 1
        result = engine.sql("SELECT id FROM fallback WHERE year = 2024").to_arrow_table()
        assert result.to_pylist() == [{"id": 2024}]
        with pytest.raises(chowder.SQLExecutionError, match="year=2023"):
            engine.sql("SELECT id FROM fallback WHERE year = 2023").to_arrow_table()


def test_sql_autocaptures_pyarrow_dataset(tmp_path) -> None:
    ds = pytest.importorskip("pyarrow.dataset")
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"x": [1, 2, 3], "z": [10, 20, 30]}), str(tmp_path / "a.parquet"))
    pq.write_table(pa.table({"x": [4, 5, 6], "z": [40, 50, 60]}), str(tmp_path / "b.parquet"))
    parts = ds.dataset(str(tmp_path))  # noqa: F841
    with chowder.Engine() as engine:
        out = engine.sql("SELECT x, z FROM parts WHERE x > 3 ORDER BY x").to_arrow_table()
        assert out.schema.names == ["x", "z"]
        assert out.column("x").to_pylist() == [4, 5, 6]
        assert out.column("z").to_pylist() == [40, 50, 60]


def test_pyarrow_dataset_native_pushdown_plan(tmp_path) -> None:
    """A file-backed Parquet dataset routes to DataFusion's NATIVE reader: the physical
    plan shows projection + predicate pushed into the Parquet scan, with row-group
    pruning from column statistics — not a materialize-then-filter."""
    ds = pytest.importorskip("pyarrow.dataset")
    import pyarrow.parquet as pq

    # A folder of its own: tmp_path also holds the test's result cache.
    folder = tmp_path / "data"
    folder.mkdir()
    pq.write_table(
        pa.table({"x": list(range(6)), "y": ["a"] * 6, "z": [i * 10 for i in range(6)]}),
        str(folder / "a.parquet"),
    )
    with chowder.Engine() as engine:
        engine._register_dataset("parts", ds.dataset(str(folder)))
        plan = engine._session.physical_plan_string("SELECT z FROM parts WHERE x > 4")
    assert "file_type=parquet" in plan
    assert "predicate=x@0 > 4" in plan
    assert "pruning_predicate" in plan
    assert "projection=[x, z]" in plan


def test_dataset_with_unknown_scan_options_uses_pyarrow_and_logs_once(monkeypatch, caplog) -> None:
    ds = pytest.importorskip("pyarrow.dataset")
    from chowder.engine._native_scan import (
        _dataset_has_scan_options,
        _warn_unknown_arrow_scan_options,
    )

    class Dataset:
        pass

    class DatasetWithUnexpectedOptions(Dataset):
        _scan_options = object()

    monkeypatch.setattr(ds, "Dataset", Dataset)
    _warn_unknown_arrow_scan_options.cache_clear()
    try:
        assert _dataset_has_scan_options(Dataset())
        assert _dataset_has_scan_options(DatasetWithUnexpectedOptions())
        assert caplog.text.count("Streaming these datasets through PyArrow") == 1
    finally:
        _warn_unknown_arrow_scan_options.cache_clear()


def test_filtered_parquet_dataset_preserves_pyarrow_filter(tmp_path) -> None:
    ds = pytest.importorskip("pyarrow.dataset")
    import pyarrow.parquet as pq

    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3]}), path)
    filtered = ds.dataset(path).filter(ds.field("x") > 1)
    with chowder.Engine() as engine:
        result = engine.sql("SELECT * FROM filtered ORDER BY x")
        expected = filtered.to_table()
        assert result.to_arrow_table().equals(expected)
        assert result.to_arrow_table().equals(expected)
        assert engine.sql("SELECT count(*) AS n FROM filtered").to_arrow_table().to_pylist() == [
            {"n": 2}
        ]


@pytest.mark.parametrize("union", [False, True], ids=["file-dataset", "union-dataset"])
def test_filtered_parquet_dataset_applies_sql_filter_after_schema_cast(tmp_path, union) -> None:
    ds = pytest.importorskip("pyarrow.dataset")
    import pyarrow.parquet as pq

    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"id": [1, 2, 3], "x": ["1", "2", "3"]}), path)
    schema = pa.schema([("id", pa.int64()), ("x", pa.int64())])
    dataset = ds.dataset(path, schema=schema)
    if union:
        dataset = ds.dataset([dataset], schema=schema)
    filtered = dataset.filter(ds.field("id") > 1)  # noqa: F841 - captured by SQL

    with chowder.Engine() as engine:
        result = engine.sql("SELECT id FROM filtered WHERE x = 2")
        assert result.to_arrow_table().to_pylist() == [{"id": 2}]
        assert engine.sql("SELECT id FROM filtered WHERE x = 1").to_arrow_table().num_rows == 0


def test_filtered_hive_parquet_dataset_streams_with_sql_pushdown(tmp_path) -> None:
    ds = pytest.importorskip("pyarrow.dataset")
    import pyarrow.parquet as pq

    for year in (2023, 2024):
        path = tmp_path / f"year={year}" / "data.parquet"
        path.parent.mkdir()
        pq.write_table(
            pa.table({"x": [1, 2, 3, 4], "label": ["a", "b", "c", "d"], "unused": ["bad"] * 4}),
            path,
        )
    # Reading the unused column would fail. A projected scan does not have to cast it.
    schema = pa.schema(
        [("x", pa.int64()), ("label", pa.string()), ("unused", pa.int64()), ("year", pa.int32())]
    )
    filtered = ds.dataset(tmp_path, schema=schema, partitioning="hive").filter(ds.field("x") > 1)  # noqa: F841 - captured by SQL
    (tmp_path / "year=2023" / "data.parquet").unlink()
    selected = tmp_path / "year=2024" / "data.parquet"
    parked = selected.with_suffix(".parked")
    selected.rename(parked)
    with chowder.Engine() as engine:
        result = engine.sql("SELECT label FROM filtered WHERE year = 2024 AND x < 4 ORDER BY label")
        # Binding the result succeeds with no files available. SQL's partition filter
        # must then reach the scanner to avoid opening the still-missing 2023 file.
        parked.rename(selected)
        assert result.to_arrow_table().column("label").to_pylist() == ["b", "c"]


def test_non_file_dataset_materializes(tmp_path) -> None:
    """An in-memory (non-file) dataset can't push down — it's materialized and queried
    correctly via the Arrow in-memory path."""
    ds = pytest.importorskip("pyarrow.dataset")
    mem = ds.dataset(pa.table({"q": [7, 8, 9]}))  # noqa: F841
    with chowder.Engine() as engine:
        out = engine.sql("SELECT q FROM mem WHERE q >= 8 ORDER BY q").to_arrow_table()
        assert out.column("q").to_pylist() == [8, 9]


def test_default_csv_dataset_reads_natively(tmp_path) -> None:
    """A plain comma+header CSV matches DataFusion's native reader defaults, so it takes
    the native path and parses correctly."""
    ds = pytest.importorskip("pyarrow.dataset")
    (tmp_path / "d.csv").write_text("id,name\n1,alice\n2,bob\n")
    data = ds.dataset(str(tmp_path / "d.csv"), format="csv")  # noqa: F841
    with chowder.Engine() as engine:
        out = engine.sql("SELECT name FROM data WHERE id = 2").to_arrow_table()
        assert out.column("name").to_pylist() == ["bob"]
        engine._register_dataset("data2", ds.dataset(str(tmp_path / "d.csv"), format="csv"))
        plan = engine._session.physical_plan_string("SELECT name FROM data2")
        assert "file_type=csv" in plan


def test_non_default_csv_dataset_is_not_silently_misparsed(tmp_path) -> None:
    """Regression: a non-default CSV (semicolon delimiter, headerless with explicit column
    names) must NOT take DataFusion's comma+header native reader — that would silently
    read each line as one column under a header row. It materializes via pyarrow (which
    honors the parse options), so the values are correct."""
    ds = pytest.importorskip("pyarrow.dataset")
    import pyarrow.csv as csv

    (tmp_path / "d.csv").write_text("1;alice\n2;bob\n")
    fmt = ds.CsvFileFormat(
        parse_options=csv.ParseOptions(delimiter=";"),
        default_fragment_scan_options=ds.CsvFragmentScanOptions(
            read_options=csv.ReadOptions(column_names=["id", "name"])
        ),
    )
    data = ds.dataset(str(tmp_path / "d.csv"), format=fmt)  # noqa: F841
    with chowder.Engine() as engine:
        out = engine.sql("SELECT name FROM data WHERE id = 2").to_arrow_table()
        assert out.schema.names == ["name"]
        assert out.column("name").to_pylist() == ["bob"]
        engine._register_dataset("data2", ds.dataset(str(tmp_path / "d.csv"), format=fmt))
        plan = engine._session.physical_plan_string("SELECT name FROM data2")
        assert "file_type=csv" not in plan


def test_feather_extension_arrow_files_read_natively_via_file_list(tmp_path) -> None:
    """A multi-file Arrow/Feather set whose extension isn't ".arrow" (".feather" is common)
    reads NATIVELY through the explicit multi-path reader (extension filtering off) — all
    rows, not the silently-empty ".arrow"-only directory scan it would have gotten before."""
    ds = pytest.importorskip("pyarrow.dataset")
    import pyarrow.feather as feather

    feather.write_feather(pa.table({"x": [1, 2]}), str(tmp_path / "a.feather"))
    feather.write_feather(pa.table({"x": [3, 4]}), str(tmp_path / "b.feather"))
    files = [str(tmp_path / "a.feather"), str(tmp_path / "b.feather")]
    data = ds.dataset(files, format="feather")  # noqa: F841
    with chowder.Engine() as engine:
        out = engine.sql("SELECT x FROM data ORDER BY x").to_arrow_table()
        assert out.column("x").to_pylist() == [1, 2, 3, 4]
        engine._register_dataset("data2", ds.dataset(files, format="feather"))
        plan = engine._session.physical_plan_string("SELECT x FROM data2")
        assert "file_type=arrow" in plan


def test_curated_parquet_subset_reads_natively_with_pushdown(tmp_path) -> None:
    """A curated SUBSET of a directory's Parquet files (ds.dataset([f0, f2]) — not the whole
    dir) registers via the explicit multi-path native reader: projection + predicate pushdown,
    reading EXACTLY the selected files, instead of materializing them into memory."""
    ds = pytest.importorskip("pyarrow.dataset")
    import pyarrow.parquet as pq

    for i in range(4):
        pq.write_table(pa.table({"x": [i * 10, i * 10 + 1]}), str(tmp_path / f"f{i}.parquet"))
    subset = [str(tmp_path / "f0.parquet"), str(tmp_path / "f2.parquet")]  # f0=[0,1], f2=[20,21]
    data = ds.dataset(subset)  # noqa: F841
    with chowder.Engine() as engine:
        out = engine.sql("SELECT x FROM data WHERE x >= 20 ORDER BY x").to_arrow_table()
        # Only the subset is read — f1/f3 (which would add 10/11 and 30/31) are NOT scanned.
        assert out.column("x").to_pylist() == [20, 21]
        engine._register_dataset("data2", ds.dataset(subset))
        plan = engine._session.physical_plan_string("SELECT x FROM data2 WHERE x >= 20")
        assert "file_type=parquet" in plan
        assert "predicate=x@0 >= 20" in plan


def test_unpartitioned_local_dataset_preserves_selected_filename(tmp_path) -> None:
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    selected = tmp_path / "file[1].parquet"
    pq.write_table(pa.table({"x": [1]}), selected)
    pq.write_table(pa.table({"x": [2]}), tmp_path / "file1.parquet")
    dataset = ds.dataset([str(selected)])  # noqa: F841 - captured by SQL

    with chowder.Engine() as engine:
        result = engine.sql("SELECT x FROM dataset")
        assert "file_type=parquet" in result.explain()
        assert result.to_arrow_table().column("x").to_pylist() == [1]


def test_hive_partitioned_dataset_prunes_before_file_access(tmp_path) -> None:
    ds = pytest.importorskip("pyarrow.dataset")
    import pyarrow.parquet as pq

    t = pa.table(
        {
            "region": ["US", "US", "CA", "CA"],
            "yr": [2023, 2024, 2023, 2024],
            "amt": [10, 20, 30, 40],
        }
    )
    pq.write_to_dataset(t, str(tmp_path), partition_cols=["region", "yr"])
    parts = ds.dataset(str(tmp_path), partitioning="hive")
    for path in tmp_path.glob("region=CA/**/*.parquet"):
        path.unlink()
    with chowder.Engine() as engine:
        out = engine.sql(
            "SELECT region, yr, amt FROM parts WHERE region = 'US' ORDER BY yr"
        ).to_arrow_table()
        assert out.column("region").to_pylist() == ["US", "US"]
        assert out.column("yr").to_pylist() == [2023, 2024]
        assert out.column("amt").to_pylist() == [10, 20]
        engine._register_dataset("parts2", parts)
        plan = engine._session.physical_plan_string("SELECT amt FROM parts2 WHERE region = 'US'")
        assert "file_type=parquet" in plan
        assert "region=US" in plan
        assert "region=CA" not in plan


@pytest.mark.parametrize("curated_subset", [True, False], ids=["subset", "new-sibling"])
def test_hive_partitioned_dataset_preserves_file_selection(tmp_path, curated_subset) -> None:
    ds = pytest.importorskip("pyarrow.dataset")
    import pyarrow.parquet as pq

    partition = tmp_path / "year=2024"
    partition.mkdir()
    selected = partition / "selected[0].parquet"
    sibling = partition / "sibling.parquet"
    pq.write_table(pa.table({"x": [1]}), selected)
    if curated_subset:
        pq.write_table(pa.table({"x": [2]}), sibling)
        dataset = ds.dataset([str(selected)], partitioning="hive", partition_base_dir=str(tmp_path))
    else:
        dataset = ds.dataset(str(tmp_path), partitioning="hive")
        pq.write_table(pa.table({"x": [2]}), sibling)

    with chowder.Engine() as engine:
        out = engine.sql("SELECT x, year FROM dataset WHERE year = 2024").to_arrow_table()
    assert out.equals(dataset.to_table())


def test_directory_partitioned_dataset_falls_back_to_lazy_projected_scan(tmp_path) -> None:
    ds = pytest.importorskip("pyarrow.dataset")
    import pyarrow.parquet as pq

    partition = tmp_path / "2024"
    partition.mkdir()
    selected = partition / "selected.parquet"
    pq.write_table(pa.table({"x": [1], "unused": ["invalid integer"]}), selected)
    schema = pa.schema([("x", pa.int64()), ("unused", pa.int64()), ("year", pa.int32())])
    parts = ds.dataset(  # noqa: F841 - captured by SQL
        [str(selected)],
        schema=schema,
        partitioning=ds.partitioning(pa.schema([("year", pa.int32())])),
        partition_base_dir=str(tmp_path),
    )
    pq.write_table(
        pa.table({"x": [2], "unused": ["invalid integer"]}), partition / "sibling.parquet"
    )
    parked = selected.with_suffix(".parked")
    selected.rename(parked)

    with chowder.Engine() as engine:
        result = engine.sql("SELECT x, year FROM parts WHERE year = 2024")
        # Planning cannot read the parked file. Execution must skip the sibling and
        # avoid decoding the unused column, whose on-disk type disagrees with the schema.
        parked.rename(selected)
        assert result.to_arrow_table().to_pylist() == [{"x": 1, "year": 2024}]
        assert result.to_arrow_table().to_pylist() == [{"x": 1, "year": 2024}]


def test_unpartitioned_s3_dataset_preserves_selected_keys(moto_s3, s3_responses) -> None:
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    s3, filesystem = moto_s3
    selected = ["data/hash#1.parquet", "data/query?2.parquet", "data/literal%2F3.parquet"]
    decoys = ["data/hash", "data/query", "data/literal/3.parquet"]
    for value, key in enumerate(selected + decoys, start=1):
        buffer = pa.BufferOutputStream()
        pq.write_table(pa.table({"x": [value]}), buffer)
        s3.put_object(Bucket="docs", Key=key, Body=buffer.getvalue().to_pybytes())
    dataset = ds.dataset(  # noqa: F841 - captured by SQL
        [f"docs/{key}" for key in selected], filesystem=filesystem
    )
    s3_responses.clear()

    with chowder.Engine() as engine:
        result = engine.sql("SELECT x FROM dataset ORDER BY x")
        assert "file_type=parquet" in result.explain()
        assert result.to_arrow_table().column("x").to_pylist() == [1, 2, 3]

    assert {request.path for request in s3_responses if request.method == "GET"} == {
        f"/docs/{key}" for key in selected
    }


def test_hive_partitioned_s3_dataset_preserves_selected_keys(moto_s3) -> None:
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    s3, filesystem = moto_s3
    root = "data/region=US%2FCA"
    for name, value in (("selected#0.parquet", 1), ("sibling.parquet", 2)):
        buffer = pa.BufferOutputStream()
        pq.write_table(pa.table({"x": [value]}), buffer)
        s3.put_object(Bucket="docs", Key=f"{root}/{name}", Body=buffer.getvalue().to_pybytes())
    parts = ds.dataset(
        [f"docs/{root}/selected#0.parquet"],
        filesystem=filesystem,
        partitioning="hive",
        partition_base_dir="docs/data",
    )
    with chowder.Engine() as engine:
        result = engine.sql("SELECT * FROM parts WHERE region = 'US/CA'")
        assert "file_type=parquet" in result.explain()
        assert result.to_arrow_table().equals(parts.to_table())


def test_hive_s3_dataset_refreshes_exact_keys_without_per_file_heads(
    moto_s3, s3_responses, monkeypatch
) -> None:
    from urllib.parse import parse_qs

    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    from moto.s3 import models

    # A same-second replacement may change the ETag while keeping size and timestamp.
    modified = models.utcnow().replace(microsecond=0)
    monkeypatch.setattr(models, "utcnow", lambda: modified)
    s3, filesystem = moto_s3
    first = "data/year=2024/selected-a.parquet"
    second = "data/year=2024/selected-b.parquet"
    excluded = "data/year=2023/selected-c.parquet"

    def put(key, value):
        buffer = pa.BufferOutputStream()
        pq.write_table(pa.table({"x": [value]}), buffer)
        body = buffer.getvalue().to_pybytes()
        s3.put_object(Bucket="docs", Key=key, Body=body)
        return len(body)

    size = put(first, 1)
    put(second, 2)
    put(excluded, 5)
    parts = ds.dataset(  # noqa: F841 - captured by SQL
        [f"docs/{key}" for key in (first, second, excluded)],
        filesystem=filesystem,
        partitioning="hive",
        partition_base_dir="docs/data",
    )

    with chowder.Engine() as engine:
        initial = len(s3_responses)
        relation = engine.sql("SELECT x FROM parts WHERE year = 2024 AND x >= 2 ORDER BY x")

        def check_read(expected, start=None):
            if start is None:
                start = len(s3_responses)
            assert relation.to_arrow_table().column("x").to_pylist() == expected
            requests = s3_responses[start:]
            assert not [request for request in requests if request.method == "HEAD"]
            listings = [request for request in requests if request.method == "LIST"]
            assert len(listings) == 1
            prefix = parse_qs(listings[0].query)["prefix"][0]
            assert prefix.rstrip("/") == "data/year=2024"
            assert all(
                request.path in {f"/docs/{first}", f"/docs/{second}"}
                for request in requests
                if request.method == "GET"
            )

        check_read([2], start=initial)
        check_read([2])
        assert put(first, 3) == size
        put("data/year=2024/unselected.parquet", 4)
        check_read([2, 3])
        s3.delete_object(Bucket="docs", Key=first)
        with pytest.raises((chowder.SQLPlanningError, chowder.SQLExecutionError), match=first):
            relation.to_arrow_table()


def test_pyarrow_dataset_join_in_memory_table(tmp_path) -> None:
    ds = pytest.importorskip("pyarrow.dataset")
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"x": [4, 5, 6], "z": [40, 50, 60]}), str(tmp_path / "a.parquet"))
    parts = ds.dataset(str(tmp_path))  # noqa: F841
    labels = pa.table({"x": [5, 6], "label": ["hi", "lo"]})  # noqa: F841
    with chowder.Engine() as engine:
        out = engine.sql(
            "SELECT d.z, l.label FROM parts d JOIN labels l ON d.x = l.x ORDER BY d.z"
        ).to_arrow_table()
        assert out.column("z").to_pylist() == [50, 60]
        assert out.column("label").to_pylist() == ["hi", "lo"]


def _write_csv(path: str) -> None:
    import pyarrow.csv as pcsv

    pcsv.write_csv(pa.table({"x": [1, 2, 3], "z": [10, 20, 30]}), path)


def _write_json(path: str) -> None:
    import json

    with open(path, "w") as f:
        for r in ({"x": 1, "z": 10}, {"x": 2, "z": 20}, {"x": 3, "z": 30}):
            f.write(json.dumps(r) + "\n")


def _write_arrow(path: str) -> None:
    import pyarrow.feather as pf

    pf.write_feather(pa.table({"x": [1, 2, 3], "z": [10, 20, 30]}), path)


@pytest.mark.parametrize(
    ("fmt", "ext", "writer", "plan_tag"),
    [
        ("csv", "a.csv", _write_csv, "file_type=csv"),
        ("json", "a.json", _write_json, "file_type=json"),
        ("arrow", "a.arrow", _write_arrow, "file_type=arrow"),
    ],
)
def test_non_parquet_file_datasets_route_native(tmp_path, fmt, ext, writer, plan_tag) -> None:
    """CSV / JSON / Arrow file datasets route to DataFusion's native reader (streaming +
    projection/predicate pushdown), not a materialize — the plan shows the native scan."""
    ds = pytest.importorskip("pyarrow.dataset")
    writer(str(tmp_path / ext))
    parts = ds.dataset(str(tmp_path), format=fmt)  # noqa: F841
    with chowder.Engine() as engine:
        out = engine.sql("SELECT z FROM parts WHERE x > 1 ORDER BY z").to_arrow_table()
        assert out.column("z").to_pylist() == [20, 30]
        engine._register_dataset("p2", ds.dataset(str(tmp_path), format=fmt))
        plan = engine._session.physical_plan_string("SELECT z FROM p2 WHERE x > 1")
        assert plan_tag in plan


@pytest.mark.parametrize(
    ("fmt", "writer", "native_fmt"),
    [("csv", _write_csv, "csv"), ("json", _write_json, "json"), ("feather", _write_arrow, "arrow")],
)
def test_hive_non_parquet_dataset_streams_exact_files_with_pruning(
    tmp_path, fmt, writer, native_fmt
) -> None:
    ds = pytest.importorskip("pyarrow.dataset")
    selected = tmp_path / "year=2024" / f"selected.{fmt}"
    excluded = tmp_path / "year=2023" / f"excluded.{fmt}"
    for path in (selected, excluded):
        path.parent.mkdir()
        writer(str(path))

    parts = ds.dataset(  # noqa: F841 - captured by SQL
        [str(selected), str(excluded)],
        format=fmt,
        partitioning="hive",
        partition_base_dir=str(tmp_path),
    )
    excluded.unlink()
    writer(str(selected.with_stem("unselected")))

    with chowder.Engine() as engine:
        result = engine.sql("SELECT z, year FROM parts WHERE year = 2024 AND x > 1 ORDER BY z")
        plan = result.explain()
        assert f"file_type={native_fmt}" in plan
        assert "year=2023" not in plan
        assert result.to_arrow_table().to_pylist() == [
            {"z": 20, "year": 2024},
            {"z": 30, "year": 2024},
        ]


from chowder.engine._native_scan import _remote_scheme  # noqa: E402


def test_remote_scheme_maps_pyarrow_backends_to_object_store_schemes() -> None:
    """pyarrow filesystem ``type_name`` → object-store URL scheme; local & unknown → None
    (local file datasets can still use native listing readers; unsupported filesystem
    sources may materialize through PyArrow)."""
    from types import SimpleNamespace

    def ds(type_name):
        return SimpleNamespace(filesystem=SimpleNamespace(type_name=type_name))

    assert _remote_scheme(ds("s3")) == "s3"
    assert _remote_scheme(ds("gcs")) == "gs"  # pyarrow says "gcs", object_store says "gs"
    assert _remote_scheme(ds("abfs")) == "az"
    assert _remote_scheme(ds("local")) is None
    assert _remote_scheme(ds("hdfs")) is None
    assert _remote_scheme(SimpleNamespace()) is None


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """Minimal static file server WITH HTTP Range support — what a parquet reader needs
    to fetch the footer + row groups (a plain ``http.server`` 200s the whole object and
    object_store rejects it). Stands in for S3/GCS/Azure/a CDN, all of which serve ranges.
    ``directory`` is injected by the test via a subclass attribute."""

    directory = ""

    def log_message(self, *a):
        pass

    def _file(self):
        return os.path.join(self.directory, self.path.lstrip("/"))

    def do_HEAD(self):
        p = self._file()
        if not os.path.isfile(p):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(os.path.getsize(p)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self):
        import re

        p = self._file()
        if not os.path.isfile(p):
            self.send_error(404)
            return
        with open(p, "rb") as fh:
            data = fh.read()
        n = len(data)
        m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
        if m:
            s = int(m.group(1))
            e = int(m.group(2)) if m.group(2) else n - 1
            chunk = data[s : e + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {s}-{e}/{n}")
            self.send_header("Content-Length", str(len(chunk)))
        else:
            chunk = data
            self.send_response(200)
            self.send_header("Content-Length", str(n))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(chunk)


def test_native_object_store_read_over_http_with_pushdown(tmp_path) -> None:
    """End-to-end remote read THROUGH DataFusion's native object store: a parquet file
    served over HTTP (range requests) is read with predicate + projection pushed into the
    scan — proving the object-store plumbing (register_object_store + a scheme://… reader
    path). HTTP is this credential-free remote fixture (the suite also uses a local S3 emulator);
    s3/gs/az take the
    identical path with creds from the env chain."""
    import socketserver
    import threading

    import pyarrow.parquet as pq

    d = str(tmp_path)
    pq.write_table(
        pa.table({"x": list(range(10)), "y": [i * 2 for i in range(10)]}),
        os.path.join(d, "data.parquet"),
    )

    handler = type("H", (_RangeHandler,), {"directory": d})

    class _Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    httpd = _Server(("127.0.0.1", 0), handler)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with chowder.Engine() as engine:
            sess = engine._session
            sess.register_object_store(base)
            file_schema = pa.schema([("x", pa.int64()), ("y", pa.int64())])
            sess.register_listing(
                "remote_t",
                [f"{base}/data.parquet"],
                "parquet",
                "",  # explicit file URL — no directory extension filter
                file_schema,
                pa.schema([]),
            )
            plan = sess.physical_plan_string("SELECT x, y FROM remote_t WHERE x > 6")
            assert "file_type=parquet" in plan
            assert "predicate=x@0 > 6" in plan
            out = engine.sql("SELECT x, y FROM remote_t WHERE x > 6").to_arrow_table()
            assert out.to_pydict() == {"x": [7, 8, 9], "y": [14, 16, 18]}
    finally:
        httpd.shutdown()


@pytest.mark.parametrize("preflight", [False, True])
def test_interrupt_stops_listing_schema_inference(tmp_path, preflight) -> None:
    """File registration must use the same interruptible planning boundary as SQL."""
    import threading

    entered, release = threading.Event(), threading.Event()
    errors = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            entered.set()
            release.wait(5)
            self.send_error(404)

        do_GET = do_HEAD

        def log_message(self, *args):
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        with chowder.Engine(cache_dir=str(tmp_path / "cache"), progress=False) as engine:
            uri = f"http://127.0.0.1:{server.server_port}/data.parquet"
            engine._session.register_object_store(uri)

            def register():
                try:
                    execution = engine._session.begin_query() if preflight else None
                    engine._session.register_listing(
                        "blocked",
                        [uri],
                        "parquet",
                        "",
                        pa.schema([]),
                        pa.schema([]),
                        execution=execution,
                    )
                except BaseException as error:
                    errors.append(error)

            worker = threading.Thread(target=register)
            worker.start()
            try:
                assert entered.wait(3)
                engine.interrupt()
                worker.join(1)
                assert not worker.is_alive(), "schema inference ignored Engine.interrupt()"
                assert len(errors) == 1 and isinstance(errors[0], chowder.QueryCancelledError)
                assert engine.sql("SELECT 1 AS x").to_arrow_table().to_pydict() == {"x": [1]}
            finally:
                release.set()
                worker.join(8)
                server.shutdown()
                serving.join(2)


def test_listing_preflight_keeps_execution_token_for_sql(tmp_path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("x\n1\n")
    with chowder.Engine(cache_dir=str(tmp_path / "cache"), progress=False) as engine:
        execution = engine._session.begin_query()
        engine._session.register_listing(
            "registered",
            [str(path)],
            "csv",
            "",
            pa.schema([]),
            pa.schema([]),
            execution=execution,
        )
        reader, *_ = engine._session.sql("SELECT * FROM registered", execution=execution)
        try:
            assert sum(batch.num_rows for batch in reader) == 1
        finally:
            reader.close()


def test_register_object_store_rejects_unknown_scheme() -> None:
    with (
        chowder.Engine() as engine,
        pytest.raises(Exception, match="unsupported scheme"),
    ):
        engine._session.register_object_store("ftp://host/path")


@pytest.mark.parametrize("format", ["csv", "json"])
def test_native_tabular_scan_validates_partial_response_and_recovers(
    tmp_path, monkeypatch, format
) -> None:
    """A valid first record is not a successful full-source response.

    Known-schema listing registration exercises the same registry used by captured
    datasets without allowing schema inference to reject the fault first.
    """
    import threading

    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "1")
    body = b"x\n1\n2\n" if format == "csv" else b'{"x":1}\n{"x":2}\n'
    first = b"x\n1\n" if format == "csv" else b'{"x":1}\n'
    path = tmp_path / f"data.{format}"
    path.write_bytes(body)
    requests = []

    class Handler(_RangeHandler):
        directory = str(tmp_path)
        broken = True

        def do_GET(self):
            requests.append(self.headers.get("Range"))
            if not self.broken:
                return super().do_GET()
            # A truncated but syntactically valid prefix, with an honest partial
            # Content-Range. The full-scan request did not ask for this prefix.
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 0-{len(first) - 1}/{len(body)}")
            self.send_header("Content-Length", str(len(first)))
            self.end_headers()
            self.wfile.write(first)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            uri = f"http://127.0.0.1:{server.server_port}/{path.name}"
            with chowder.Engine() as engine:
                engine._session.register_object_store(uri)
                engine._session.register_listing(
                    "remote_t", [uri], format, "", pa.schema([("x", pa.int64())]), pa.schema([])
                )
                with pytest.raises(
                    chowder.SQLExecutionError, match="unexpected partial source response"
                ):
                    engine.sql("SELECT x FROM remote_t").to_arrow_table()
                assert requests == [None]  # no forced Range and no malformed-response retry
                Handler.broken = False
                recovered = engine.sql("SELECT x FROM remote_t ORDER BY x").to_arrow_table()
                assert recovered.to_pydict() == {"x": [1, 2]}
        finally:
            server.shutdown()
            worker.join(timeout=2)


@pytest.mark.parametrize("format", ["text", "csv", "json"])
def test_native_source_scan_delivers_before_body_eof_and_close_recovers(
    tmp_path, monkeypatch, format
) -> None:
    """Exercise native SQL scans, not the retired Python line helper.

    Keep the HTTP tail unavailable: first output and consumer close must not
    require complete-file acquisition. The same engine then reads the full source.
    This proves streaming/lifecycle behavior, not a global RSS or record-size cap.
    """
    import socket
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import suppress

    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "1")
    record = b'{"x":1}\n' if format == "json" else b"1\n"
    header = b"x\n" if format == "csv" else b""
    prefix_rows = 131_072
    prefix = header + record * prefix_rows
    tail = record * 16
    path = tmp_path / f"data.{format}"
    path.write_bytes(prefix + tail)
    entered = threading.Event()
    release = threading.Event()
    requests = []

    class Handler(_RangeHandler):
        directory = str(tmp_path)
        held = True

        def setup(self):
            super().setup()
            # Exercise backpressure even on hosts with large default socket buffers.
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8192)

        def do_GET(self):
            if not self.held:
                return super().do_GET()
            requests.append(self.headers.get("Range"))
            self.send_response(200)
            self.send_header("Content-Length", str(len(prefix) + len(tail)))
            self.end_headers()
            # Arrival is independent of socket backpressure: a ready first batch
            # may stop the client reading before the entire prefix is written.
            entered.set()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(prefix)
                self.wfile.flush()
                release.wait(10)
                self.wfile.write(tail)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(
            target=lambda: server.serve_forever(poll_interval=0.01), daemon=True
        )
        worker.start()
        try:
            uri = f"http://127.0.0.1:{server.server_port}/{path.name}"
            with (
                chowder.Engine(progress=False) as engine,
                ThreadPoolExecutor(max_workers=1) as pool,
            ):
                if format == "text":
                    source = f"read_text('{uri}')"
                    columns = "content, line_number"
                else:
                    engine._session.register_object_store(uri)
                    engine._session.register_listing(
                        "remote_t", [uri], format, "", pa.schema([("x", pa.int64())]), pa.schema([])
                    )
                    source = "remote_t"
                    columns = "x"
                relation = engine.sql(f"SELECT {columns} FROM {source}")
                plan = relation.explain()
                assert f"file_type={format}" in plan and "PyGenExec" not in plan
                reader = iter(relation)
                try:
                    first = pool.submit(next, reader)
                    assert entered.wait(3), "native scan never reached the controlled HTTP body"
                    batch = first.result(timeout=3)
                    assert 0 < batch.num_rows <= prefix_rows
                    assert not release.is_set(), "first output required the withheld tail"
                    pool.submit(reader.close).result(timeout=3)
                finally:
                    release.set()
                    reader.close()
                assert requests == [None]
                Handler.held = False
                result = engine.sql(f"SELECT count(*) AS n FROM {source}").to_arrow_table()
                assert result.to_pylist() == [{"n": prefix_rows + 16}]
        finally:
            release.set()
            server.shutdown()
            worker.join(timeout=3)


def test_native_s3_read_through_moto_with_pushdown(moto_s3) -> None:
    """End-to-end ``s3://`` read THROUGH DataFusion's native object store: the AmazonS3
    builder resolving creds + endpoint from the env chain, ``s3://`` scheme routing, and
    ranged GETs over the S3 wire."""
    import io

    import pyarrow.dataset as pds
    import pyarrow.parquet as pq

    s3, s3fs = moto_s3
    buf = io.BytesIO()
    pq.write_table(pa.table({"x": list(range(10)), "y": [i * 2 for i in range(10)]}), buf)
    s3.put_object(Bucket="docs", Key="data/part.parquet", Body=buf.getvalue())

    def s3_dataset():
        return pds.dataset("docs/data/part.parquet", filesystem=s3fs, format="parquet")

    parts = s3_dataset()  # noqa: F841  (auto-captured by name from sql() below)
    with chowder.Engine() as engine:
        out = engine.sql("SELECT x, y FROM parts WHERE x > 6 ORDER BY x").to_arrow_table()
        assert out.to_pydict() == {"x": [7, 8, 9], "y": [14, 16, 18]}
        engine._register_dataset("p2", s3_dataset())
        plan = engine._session.physical_plan_string("SELECT y FROM p2 WHERE x > 6")
        assert "file_type=parquet" in plan
        assert "predicate=x@0 > 6" in plan


def test_filtered_s3_dataset_uses_its_pyarrow_filesystem(moto_s3, monkeypatch) -> None:
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    from chowder.engine import _backends

    s3, filesystem = moto_s3
    with pa.BufferOutputStream() as buffer:
        pq.write_table(pa.table({"x": [1, 2, 3]}), buffer)
        s3.put_object(Bucket="docs", Key="filtered.parquet", Body=buffer.getvalue().to_pybytes())

    def resolve_native_config(url: str) -> dict[str, str]:
        pytest.fail(f"Unexpected native credential lookup for {url}")

    monkeypatch.setattr(_backends, "_resolve_remote_config", resolve_native_config)
    dataset = ds.dataset(["docs/filtered.parquet"], filesystem=filesystem).filter(ds.field("x") > 1)

    with chowder.Engine() as engine:
        engine._register_dataset("filtered", dataset)
        result = engine.sql("SELECT x FROM filtered WHERE x < 3").to_arrow_table()
        assert result.to_pylist() == [{"x": 2}]


def test_read_json_native_s3_streams_with_pushdown(moto_s3) -> None:
    """`read_json('s3://…')` reads through DataFusion's NATIVE object store (range GETs), not the
    whole-file blob layer: the engine auto-registers the s3 store, infers typed columns, and pushes
    projection into the scan while WHERE remains a FilterExec above it. Proves the streaming remote
    path for read_json."""
    s3, _s3fs = moto_s3
    body = b'{"a": 1, "b": 20}\n{"a": 20, "b": 31}\n{"a": 5, "b": 5}\n'
    s3.put_object(Bucket="docs", Key="events/recs.jsonl", Body=body)

    with chowder.Engine() as engine:
        uri = "s3://docs/events/recs.jsonl"
        tbl = engine.sql(f"SELECT * FROM read_json('{uri}')").to_arrow_table()
        assert {f.name: str(f.type) for f in tbl.schema} == {"a": "int64", "b": "int64"}
        rows = engine.sql(f"SELECT a FROM read_json('{uri}') WHERE b > 25").to_arrow_table()
        assert rows.to_pylist() == [{"a": 20}]
        # The native json ``DataSourceExec`` (not a Python producer) with the PROJECTION pushed into
        # the scan. (JSON has no row-group stats, so the predicate is a FilterExec above the scan —
        # projection pushdown is the pushdown JSON supports; predicate pushdown is parquet-only.)
        plan = engine._session.physical_plan_string(
            f"SELECT a FROM read_json('{uri}') WHERE b > 25"
        )
        assert "file_type=json" in plan
        assert "projection=[a, b]" in plan


def test_read_json_native_s3_bare_path(moto_s3) -> None:
    """The bare-path `FROM 's3://…/*.jsonl'` form also auto-registers the store + routes to the
    native reader (the store registrar catches the remote json literal, not just read_json(...))."""
    s3, _s3fs = moto_s3
    s3.put_object(Bucket="docs", Key="logs/a.jsonl", Body=b'{"v": 1}\n{"v": 2}\n')
    with chowder.Engine() as engine:
        n = (
            engine.sql("SELECT count(*) AS n FROM 's3://docs/logs/a.jsonl'")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
    assert n == 2


def test_read_csv_native_s3_streams_with_pushdown(moto_s3) -> None:
    """`read_csv('s3://…')` reads through DataFusion's NATIVE object store (range GETs), not the
    whole-file blob layer: the engine auto-registers the s3 store, infers names from the header and
    types by sampling data records, and pushes the projection into the scan — the read_json path
    with a CsvFormat. The
    bare-path `FROM 's3://…/*.csv'` form routes here too."""
    s3, _s3fs = moto_s3
    s3.put_object(Bucket="docs", Key="events/recs.csv", Body=b"a,b\n1,20\n20,31\n5,5\n")

    with chowder.Engine() as engine:
        uri = "s3://docs/events/recs.csv"
        tbl = engine.sql(f"SELECT * FROM read_csv('{uri}')").to_arrow_table()
        assert {f.name: str(f.type) for f in tbl.schema} == {"a": "int64", "b": "int64"}
        rows = engine.sql(f"SELECT a FROM read_csv('{uri}') WHERE b > 25").to_arrow_table()
        assert rows.to_pylist() == [{"a": 20}]
        plan = engine._session.physical_plan_string(f"SELECT a FROM read_csv('{uri}') WHERE b > 25")
        assert "file_type=csv" in plan
        assert "projection=[a, b]" in plan
        n = (
            engine.sql("SELECT count(*) AS n FROM 's3://docs/events/recs.csv'")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
        assert n == 3


def test_read_parquet_native_s3_streams_with_pushdown(moto_s3) -> None:
    """`read_parquet('s3://…')` reads through DataFusion's NATIVE object store (range GETs), not the
    whole-file blob layer: the engine auto-registers the s3 store, reads the file's typed schema
    from the footer, and pushes the WHERE into the scan as a `predicate=` (row-group pruning — the
    parquet bonus json/csv can't do). The bare-path `FROM 's3://…/*.parquet'` routes here too."""
    import io

    import pyarrow.parquet as pq

    s3, _s3fs = moto_s3
    buf = io.BytesIO()
    pq.write_table(
        pa.table({"a": list(range(1000)), "b": [i % 7 for i in range(1000)]}),
        buf,
        row_group_size=100,
    )
    s3.put_object(Bucket="docs", Key="events/big.parquet", Body=buf.getvalue())

    with chowder.Engine() as engine:
        uri = "s3://docs/events/big.parquet"
        tbl = engine.sql(f"SELECT * FROM read_parquet('{uri}')").to_arrow_table()
        assert {f.name: str(f.type) for f in tbl.schema} == {"a": "int64", "b": "int64"}
        q = f"SELECT a FROM read_parquet('{uri}') WHERE a > 950"
        plan = engine._session.physical_plan_string(q)
        assert "file_type=parquet" in plan
        assert "predicate=" in plan
        rows = engine.sql(q).to_arrow_table().to_pylist()
        assert [r["a"] for r in rows] == list(range(951, 1000))
        n = (
            engine.sql("SELECT count(*) AS n FROM 's3://docs/events/big.parquet'")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
        assert n == 1000


def test_read_text_native_s3_streams(moto_s3) -> None:
    """``read_text('s3://…')`` streams through DataFusion's native object store, one row per line:
    a single file, a ``WHERE``, and a recursive bare-directory read all work over the S3 wire."""
    s3, _s3fs = moto_s3
    body = b"INFO start\r\nERROR boom\r\nINFO ok\r\n"
    s3.put_object(Bucket="docs", Key="logs/app.log", Body=body)
    s3.put_object(Bucket="docs", Key="logs/sub/more.txt", Body=b"nested\n")
    with chowder.Engine() as engine:
        rows = (
            engine.sql("SELECT line_number, content FROM read_text('s3://docs/logs/app.log')")
            .to_arrow_table()
            .to_pylist()
        )
        assert rows == [
            {"line_number": 1, "content": "INFO start"},
            {"line_number": 2, "content": "ERROR boom"},
            {"line_number": 3, "content": "INFO ok"},
        ]
        errs = engine.sql(
            "SELECT content FROM read_text('s3://docs/logs/app.log') WHERE content LIKE 'ERROR%'"
        ).to_arrow_table()
        assert errs.column("content").to_pylist() == ["ERROR boom"]
        cnt = engine.sql("SELECT count(*) AS n FROM read_text('s3://docs/logs/')").to_arrow_table()
        assert cnt.column("n")[0].as_py() == 4


def test_read_text_native_s3_rejects_object_changed_after_planning(moto_s3) -> None:
    """Every GET is conditional on the identity discovered while planning. Replacing an object
    before execution must fail loudly rather than combine the listed size/boundaries with new
    bytes; the same condition is injected into boundary-stream look-ahead range requests."""
    s3, _s3fs = moto_s3
    uri = "s3://docs/logs/mutable.log"
    s3.put_object(Bucket="docs", Key="logs/mutable.log", Body=b"old one\nold two\n")

    with chowder.Engine() as engine:
        result = engine.sql(f"SELECT content FROM read_text('{uri}')")
        s3.put_object(Bucket="docs", Key="logs/mutable.log", Body=b"new one\nnew two\n")
        with pytest.raises(chowder.SQLExecutionError, match=r"precondition|Precondition|412"):
            result.to_arrow_table()


def test_read_text_native_s3_concurrent_glob_is_complete(moto_s3, caplog) -> None:
    """A glob of many remote files is partitioned by the native scan without losing rows: every
    line is present exactly once with the correct per-file ``line_number``, and ``count(*)``
    agrees."""
    s3, _s3fs = moto_s3
    n_files, n_lines = 12, 20  # enough files to exercise multiple native file groups
    expected: dict[str, list[str]] = {}
    for f in range(n_files):
        lines = [f"file{f}-line{i}" for i in range(n_lines)]
        expected[f"f{f}.log"] = lines
        s3.put_object(Bucket="docs", Key=f"many/f{f}.log", Body=("\n".join(lines) + "\n").encode())

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="werkzeug"), chowder.Engine() as engine:
        rows = (
            engine.sql("SELECT source, line_number, content FROM read_text('s3://docs/many/')")
            .to_arrow_table()
            .to_pylist()
        )
        cnt = (
            engine.sql("SELECT count(*) AS n FROM read_text('s3://docs/many/')")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
    heads = [record.message for record in caplog.records if '"HEAD /docs/many/' in record.message]
    assert not heads, f"discovered object metadata was fetched again: {heads}"
    assert len(rows) == n_files * n_lines
    assert cnt == n_files * n_lines
    # Rebuild each file's lines in line_number order — must match exactly (no drop/dupe/misindex).
    got: dict[str, dict[int, str]] = {}
    for r in rows:
        got.setdefault(r["source"].rsplit("/", 1)[-1], {})[r["line_number"]] = r["content"]
    for name, lines in expected.items():
        assert [got[name][i] for i in range(1, n_lines + 1)] == lines


def test_resolve_remote_config_returns_profile_creds(monkeypatch) -> None:
    """A profile/SSO setup that botocore resolves (but object_store's env-only reader can't see) is
    returned as explicit object_store config keys — NOT written to os.environ."""
    from chowder.engine import _backends

    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    snapshot = dict(os.environ)
    monkeypatch.setattr(
        _backends,
        "_aws_creds_from_botocore",
        lambda: {
            "aws_access_key_id": "AKIAPROFILE",
            "aws_secret_access_key": "secret",
            "aws_session_token": "tok",
            "aws_region": "us-west-2",
        },
    )
    config = _backends._resolve_remote_config("s3://b/x.pdf")
    assert config == {
        "aws_access_key_id": "AKIAPROFILE",
        "aws_secret_access_key": "secret",
        "aws_session_token": "tok",
        "aws_region": "us-west-2",
    }
    assert dict(os.environ) == snapshot, "credentials must NOT leak into os.environ"


def test_resolve_remote_config_no_creds_disables_signing(monkeypatch) -> None:
    from chowder.engine import _backends

    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.setattr(_backends, "_aws_creds_from_botocore", lambda: None)
    assert _backends._resolve_remote_config("s3://b/x.pdf") == {
        "aws_skip_signature": "true",
        "chowder_s3_anonymous": "fallback",
    }


def test_resolve_remote_config_env_creds_skip_botocore(monkeypatch) -> None:
    """Env credentials are read by object_store natively → empty config, botocore skipped."""
    from chowder.engine import _backends

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAENV")

    def _boom() -> dict[str, str] | None:
        raise AssertionError("botocore must not be consulted when env creds are set")

    monkeypatch.setattr(_backends, "_aws_creds_from_botocore", _boom)
    assert _backends._resolve_remote_config("s3://b/x.pdf") == {}


def test_resolve_remote_config_without_botocore_and_no_env_raises(monkeypatch) -> None:
    """No env creds AND no botocore to read the profile/SSO/role → a clear 'install botocore' error,
    NOT a silent fall-back to object_store's IMDS-probe storm."""
    from chowder.engine import _backends

    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)

    def _raise() -> dict[str, str] | None:
        raise ModuleNotFoundError("No module named 'botocore'")

    monkeypatch.setattr(_backends, "_aws_creds_from_botocore", _raise)
    with pytest.raises(RuntimeError, match="botocore isn't installed"):
        _backends._resolve_remote_config("s3://b/x.pdf")


def test_resolve_remote_config_skips_non_s3(monkeypatch) -> None:
    """gs/http don't go through the AWS chain (object_store reads gcloud ADC / no creds) → empty."""
    from chowder.engine import _backends

    def _boom() -> dict[str, str] | None:
        raise AssertionError("botocore must not be consulted for a non-s3 scheme")

    monkeypatch.setattr(_backends, "_aws_creds_from_botocore", _boom)
    assert _backends._resolve_remote_config("gs://bucket/x.pdf") == {}
    assert _backends._resolve_remote_config("https://host/x.pdf") == {}


def test_resolve_remote_config_azure_enables_cli_when_available(monkeypatch) -> None:
    """az:// (and abfs/abfss) → enable object_store's Azure CLI credential when `az` is installed,
    so a local `az login` authenticates. (object_store's DEFAULT Azure chain is managed-identity/
    IMDS — it uses the CLI only when this flag is set.)"""
    from chowder.engine import _backends

    monkeypatch.delenv("AZURE_USE_AZURE_CLI", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/az" if name == "az" else None)
    for uri in ("az://c/x.pdf", "abfs://c@acct.dfs.core.windows.net/x.pdf", "abfss://c/x.pdf"):
        assert _backends._resolve_remote_config(uri) == {"azure_use_azure_cli": "true"}

    monkeypatch.setenv("AZURE_USE_AZURE_CLI", "false")
    assert _backends._resolve_remote_config("az://c/x.pdf") == {}


def test_resolve_remote_config_azure_no_cli_is_empty(monkeypatch) -> None:
    """No `az` CLI on the host (e.g. a managed-identity VM) → empty config → object_store's
    managed-identity path, not a broken CLI invocation."""
    from chowder.engine import _backends

    monkeypatch.setattr("shutil.which", lambda name: None)
    assert _backends._resolve_remote_config("az://c/x.pdf") == {}


def test_normalize_azure_uri_rewrites_duckdb_form() -> None:
    """DuckDB's fully-qualified `az://{account}.blob.core.windows.net/{container}/path` (and
    `azure://`) normalizes to object_store's native `abfss://{container}@{host}/path` — a
    self-contained URI, no AZURE_STORAGE_ACCOUNT_NAME. Glob metacharacters survive."""
    from chowder.engine._backends import _normalize_azure_uri

    glob, _ = _normalize_azure_uri(
        "az://exampleaccount.blob.core.windows.net/example-container/tests/data/*.pdf"
    )
    assert glob == "abfss://example-container@exampleaccount.blob.core.windows.net/tests/data/*.pdf"
    # azure:// scheme + a `?` glob metachar (would be mangled by urllib as a query) is preserved
    glob2, _ = _normalize_azure_uri("azure://acct.dfs.core.windows.net/c/2024?/x.pdf")
    assert glob2 == "abfss://c@acct.dfs.core.windows.net/2024?/x.pdf"


def test_normalize_azure_uri_source_maps_back_to_user_form() -> None:
    """The returned ``to_source`` maps a per-object URI (in the normalized abfss form object_store
    produces) BACK to the user's `az://account.../container/...` shape — so PAGE_SCHEMA.source
    reflects what was passed to read_documents, not chowder's internal rewrite."""
    from chowder.engine._backends import _normalize_azure_uri

    _, to_source = _normalize_azure_uri(
        "az://exampleaccount.blob.core.windows.net/example-container/tests/data/*.pdf"
    )
    assert (
        to_source(
            "abfss://example-container@exampleaccount.blob.core.windows.net/tests/data/report.pdf"
        )
        == "az://exampleaccount.blob.core.windows.net/example-container/tests/data/report.pdf"
    )


def test_normalize_azure_uri_passthrough() -> None:
    """Forms object_store already parses (or non-Azure) pass through untouched, with an identity
    source map: short container-only `az://`, native userinfo `abfss://…@…`, other schemes."""
    from chowder.engine._backends import _normalize_azure_uri

    for uri in (
        "az://example-container/tests/data/*.pdf",  # short form (account from env)
        "abfss://c@acct.blob.core.windows.net/x.pdf",  # already native userinfo form
        "az://c@acct.dfs.core.windows.net/x.pdf",  # az:// userinfo form
        "s3://bucket/x.pdf",
        "gs://bucket/x.pdf",
        "/local/path/*.pdf",
    ):
        glob, to_source = _normalize_azure_uri(uri)
        assert glob == uri
        assert to_source(uri) == uri


def test_remote_source_accepts_account_in_url_azure_schemes() -> None:
    """The Azure scheme aliases reach object_store's Azure builder, not the 'unsupported scheme'
    arm (regression: routing/_AZURE_SCHEMES recognized abfs/abfss but build_object_store mapped only
    az). The account-in-URL forms build with no env / no network (credentials are lazy)."""
    from chowder._native import RemoteSource

    for uri in (
        "abfs://c@acct.dfs.core.windows.net/x.pdf",
        "abfss://c@acct.blob.core.windows.net/x.pdf",
    ):
        RemoteSource(uri)


def _stub_doc_parse(monkeypatch, *, pages_per_doc: int = 2) -> None:
    """Stub the parse: each input document → a fake envelope of ``pages_per_doc`` pages, no ML
    models — so a remote-source test exercises the FETCH (object_store) + routing, not parse
    quality. Patches the shared ``_run_documents``, so it covers the blob path the remote source
    feeds (``iter_document_batches_from_blobs``) exactly as the flight tests stub the wire path.
    Callers must select content to exercise this parser seam; metadata-only SQL
    intentionally uses the real PDF page-count probe instead."""

    from chowder.arrow._producer import document as producer
    from chowder.pipeline import WorkUnit

    from tests.arrow import _factory as f

    def _fake(units, **_kw):  # type: ignore[no-untyped-def]
        for unit in units:
            env = f.envelope(*[f.fast_page() for _ in range(pages_per_doc)])
            yield WorkUnit(payload=env.replace(doc_id=unit.unit_id), parent_id=unit.unit_id)
            del unit  # release source ownership before the next admission

    monkeypatch.setattr(producer, "_run_documents", _fake)


def test_read_documents_from_s3(moto_s3, monkeypatch) -> None:
    """``read_documents('s3://…/*.pdf')`` lists + fetches the PDFs from object storage and parses
    them — the remote document source. Parse is stubbed (asserting the remote fetch + routing, not
    parse quality); the ``source`` column carries the full s3 URI."""
    _stub_doc_parse(monkeypatch, pages_per_doc=2)
    s3, _ = moto_s3
    s3.put_object(Bucket="docs", Key="a.pdf", Body=b"%PDF-1.4\na\n")
    s3.put_object(Bucket="docs", Key="b.pdf", Body=b"%PDF-1.4\nb\n")
    with chowder.Engine() as engine:
        out = engine.sql(
            "SELECT source, page_number, content FROM read_documents('s3://docs/*.pdf')"
        ).to_arrow_table()
    assert out.num_rows == 4
    assert set(out.column("source").to_pylist()) == {"s3://docs/a.pdf", "s3://docs/b.pdf"}


def test_read_documents_from_s3_creds_via_explicit_config(moto_s3, monkeypatch) -> None:
    """Credentials passed EXPLICITLY via the resolver (the profile/SSO path) reach object_store with
    NO AWS creds in the environment — the no-os.environ-mutation design: the store is configured
    per-build, not through process globals. (Endpoint/region still come from the moto env.)"""
    from chowder.engine import _backends

    _stub_doc_parse(monkeypatch, pages_per_doc=1)
    s3, _ = moto_s3
    s3.put_object(Bucket="docs", Key="a.pdf", Body=b"%PDF-1.4\na\n")
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.setattr(
        _backends,
        "_aws_creds_from_botocore",
        lambda: {"aws_access_key_id": "testing", "aws_secret_access_key": "testing"},
    )
    snapshot = dict(os.environ)
    with chowder.Engine() as engine:
        out = engine.sql(
            "SELECT source, content FROM read_documents('s3://docs/*.pdf')"
        ).to_arrow_table()
    assert out.column("source").to_pylist() == ["s3://docs/a.pdf"]
    assert dict(os.environ) == snapshot, "credentials must NOT leak into os.environ"


def test_read_documents_from_s3_recursive_glob(moto_s3, monkeypatch) -> None:
    """A prefix + recursive ``**`` glob narrows the ``list`` to the literal prefix (``2024/``, so
    ``2023/`` is never listed) and matches nested keys, excluding non-``.pdf`` objects — the glob
    semantics match the local ``glob`` (``*`` ≠ ``/``, ``**`` recursive)."""
    _stub_doc_parse(monkeypatch, pages_per_doc=1)
    s3, _ = moto_s3
    s3.put_object(Bucket="docs", Key="2024/q1/a.pdf", Body=b"%PDF-1.4\na\n")
    s3.put_object(Bucket="docs", Key="2024/q2/b.pdf", Body=b"%PDF-1.4\nb\n")
    s3.put_object(Bucket="docs", Key="2023/old.pdf", Body=b"%PDF-1.4\nc\n")  # outside the prefix
    s3.put_object(Bucket="docs", Key="2024/notes.txt", Body=b"hi")  # not a .pdf
    with chowder.Engine() as engine:
        out = engine.sql(
            "SELECT source, content FROM read_documents('s3://docs/2024/**/*.pdf')"
        ).to_arrow_table()
    assert set(out.column("source").to_pylist()) == {
        "s3://docs/2024/q1/a.pdf",
        "s3://docs/2024/q2/b.pdf",
    }


def test_read_images_from_s3(moto_s3) -> None:
    """``read_images('s3://…/*.png')`` lists + fetches image bytes from object storage and probes
    them — the remote FRAME source, riding the SAME object_store blob layer as the remote document
    source (``RemoteSource`` → ``_remote_blobs``), with NO parse stub (image reads are decode-free).
    The ``source`` column carries the full s3 URI; format/dimensions come from the fetched bytes."""
    from io import BytesIO

    from PIL import Image

    s3, _ = moto_s3
    for key, (w, h) in {"a.png": (4, 6), "b.png": (8, 3)}.items():
        buf = BytesIO()
        Image.new("RGB", (w, h), (10, 20, 30)).save(buf, "PNG")
        s3.put_object(Bucket="docs", Key=key, Body=buf.getvalue())
    with chowder.Engine() as engine:
        out = engine.sql(
            "SELECT source, format, width, height FROM read_images('s3://docs/*.png') "
            "ORDER BY width"
        ).to_arrow_table()
    assert out.num_rows == 2
    assert out.column("source").to_pylist() == ["s3://docs/a.png", "s3://docs/b.png"]
    assert out.column("format").to_pylist() == ["png", "png"]
    assert out.column("width").to_pylist() == [4, 8]
    assert out.column("height").to_pylist() == [6, 3]


def test_read_videos_from_s3(moto_s3, tmp_path) -> None:
    """``read_videos('s3://…/*.mp4')`` fetches video bytes from object storage and decodes frames —
    the remote frame source, riding shared object-store discovery with native incremental video
    decoding.
    JPEG frames appear in VIDEO_SCHEMA window/timestamp/transcript rows; ``source`` carries the full
    s3 URI."""
    from tests._media_fixtures import write_video

    path = tmp_path / "clip.mp4"
    write_video(path, seconds=3, src_fps=10, width=32, height=24)

    s3, _ = moto_s3
    s3.put_object(Bucket="docs", Key="clip.mp4", Body=path.read_bytes())
    with chowder.Engine() as engine:
        out = engine.sql(
            "SELECT source, format, window_number FROM read_videos('s3://docs/*.mp4', 1) "
            "ORDER BY window_number"
        ).to_arrow_table()
    assert out.num_rows >= 2
    assert set(out.column("source").to_pylist()) == {"s3://docs/clip.mp4"}
    assert set(out.column("format").to_pylist()) == {"jpeg"}
    assert out.column("window_number").to_pylist() == list(range(1, out.num_rows + 1))


# Exact page-count probes read only the page tree. They belong to count(*)
# rewrites, never eager statistics that would open every file for LIMIT planning.
def test_count_document_pages_probe(tmp_path) -> None:
    import shutil

    from chowder.arrow._producer.document import count_document_pages

    shutil.copy(_PDF_10P, tmp_path / "a.pdf")
    shutil.copy(_PDF_67P, tmp_path / "b.pdf")
    (tmp_path / "junk.pdf").write_bytes(b"not a pdf")
    expected = _page_count(_PDF_10P) + _page_count(_PDF_67P) + 1
    assert count_document_pages(f"{tmp_path}/*.pdf") == expected


def test_read_documents_count_star_uses_page_probe_not_parse(tmp_path, monkeypatch) -> None:
    """count(*) on read_documents is answered from the page_number-count probe by the targeted
    CountStarProbeRule — the full ONNX parse never runs. Proven by exploding the parse."""
    import shutil

    from chowder.arrow._producer import document as producer

    shutil.copy(_PDF_10P, tmp_path / "a.pdf")
    shutil.copy(_PDF_67P, tmp_path / "b.pdf")

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("count(*) ran the parse instead of the page-count probe")

    monkeypatch.setattr(producer, "iter_document_batches", _boom)
    with chowder.Engine() as engine:
        n = (
            engine.sql(f"SELECT count(*) AS n FROM read_documents('{tmp_path}/*.pdf')")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
    assert n == _page_count(_PDF_10P) + _page_count(_PDF_67P)


def test_read_documents_select_star_does_not_trigger_page_probe(tmp_path, monkeypatch) -> None:
    """The page probe (which opens every PDF) must NOT run while PLANNING a non-count query — the
    rule fires only on count(*). Checked via .explain() (plan, no exec) for SELECT * and LIMIT."""
    import shutil

    from chowder.arrow._producer import document as producer

    shutil.copy(_PDF_10P, tmp_path / "a.pdf")
    called: list[str] = []
    monkeypatch.setattr(producer, "count_document_pages", lambda g: called.append(g))
    with chowder.Engine() as engine:
        engine.sql(f"SELECT * FROM read_documents('{tmp_path}/*.pdf')").explain()
        engine.sql(f"SELECT * FROM read_documents('{tmp_path}/*.pdf') LIMIT 2").explain()
    assert called == [], "page probe ran while planning a non-count query (plan-time PDF opens)"


def test_read_documents_metadata_only_projection_skips_parse(tmp_path, monkeypatch) -> None:
    """A projection of only metadata columns (source/page_number/page_count) emits page-skeleton
    rows
    from the pdfium page-tree probe — the ONNX parse NEVER runs (mechanism #2 of
    lazy-to-query-granularity). Proven by exploding the parse seam."""
    import shutil

    from chowder.arrow._producer import document as producer

    shutil.copy(_PDF_10P, tmp_path / "a.pdf")
    shutil.copy(_PDF_7P, tmp_path / "b.pdf")
    n_a, n_b = _page_count(_PDF_10P), _page_count(_PDF_7P)

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("a metadata-only projection ran the parse")

    monkeypatch.setattr(producer, "_run_documents", _boom)
    with chowder.Engine() as engine:
        out = engine.sql(
            f"SELECT source, page_number, page_count FROM read_documents('{tmp_path}/*.pdf') "
            "ORDER BY source, page_number"
        ).to_arrow_table()
        distinct = (
            engine.sql(
                f"SELECT count(DISTINCT source) AS n FROM read_documents('{tmp_path}/*.pdf')"
            )
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
        limited = engine.sql(
            f"SELECT page_number FROM read_documents('{tmp_path}/*.pdf') LIMIT {n_a + 2}"
        ).to_arrow_table()
    assert out.num_rows == n_a + n_b > 0
    a_rows = [r for r in out.to_pylist() if r["source"].endswith("a.pdf")]
    assert [r["page_number"] for r in a_rows] == list(range(1, n_a + 1))
    assert all(r["page_count"] == n_a for r in a_rows)
    assert distinct == 2
    # LIMIT bounds the skeleton rows: all of a.pdf (glob-sorts first) + 2 pages of b.pdf.
    assert limited.column("page_number").to_pylist() == [*range(1, n_a + 1), 1, 2]


def test_read_documents_content_projection_still_parses(tmp_path, monkeypatch) -> None:
    """The complement classification is fail-safe: ANY non-metadata column (here ``content``)
    routes through the real parse path — the skeleton shortcut never serves content columns."""
    import shutil

    shutil.copy(_PDF_10P, tmp_path / "a.pdf")
    _stub_doc_parse(monkeypatch, pages_per_doc=3)
    # Isolate the on-disk content cache: a dev box that ever parsed _PDF_10P for real would
    # otherwise REPLAY 10 cached pages and never consult the stub (CI's cold cache hid this).
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    with chowder.Engine() as engine:
        out = engine.sql(
            f"SELECT source, page_number, content FROM read_documents('{tmp_path}/*.pdf')"
        ).to_arrow_table()
    assert out.num_rows == 3  # the stub's page count, not the probe's 10 — the parse path ran


def test_read_documents_from_s3_limit_short_circuits_fetch(moto_s3, monkeypatch) -> None:
    """``LIMIT 1`` over a large bucket GETs only a few documents — the lazy ``list``→``get`` stream
    short-circuits at the fetch instead of materializing the whole bucket. The bound is the parse
    queue depth (the cooperative LIMIT close stops the feeder ≈ one buffer ahead of the consumer),
    so we seed well past it and assert the fetch stayed bounded. (The exact page-grain budget is
    bypassed here because the parse stub replaces ``_run_documents`` — where ``DecomposeStage``
    claims it — so this proves the cooperative short-circuit; the budget path is covered elsewhere.)
    Counts logical get_pinned source-acquisition calls; actual network range/retry requests can
    differ."""
    from chowder.arrow._producer.shared import _BLOB_OUT_QUEUE_MAX

    _stub_doc_parse(monkeypatch, pages_per_doc=1)
    s3, _ = moto_s3
    n_objects = 30  # >> the queue bound, so a non-streaming read would GET all 30
    for i in range(n_objects):
        s3.put_object(Bucket="docs", Key=f"d{i:02d}.pdf", Body=f"%PDF-1.4\n{i}\n".encode())

    gets = _install_get_counter(monkeypatch)
    with chowder.Engine() as engine:
        out = engine.sql(
            "SELECT source, content FROM read_documents('s3://docs/*.pdf') LIMIT 1"
        ).to_arrow_table()
    assert out.num_rows == 1
    # The feeder can run at most ≈ one full out-queue (+ the in-flight doc) ahead before the LIMIT
    # close stops it — far short of all 30. A non-streaming read would fetch every object.
    assert len(gets) <= _BLOB_OUT_QUEUE_MAX + 2, (
        f"LIMIT 1 fetched {len(gets)} of {n_objects} objects — fetch did not short-circuit: {gets}"
    )


def _install_get_counter(monkeypatch) -> list[str]:
    """Patch the native ``RemoteSource`` with a wrapper that tallies each get_pinned source
    acquisition; return the
    (fresh) list of fetched URIs. Lets a test assert how many source acquisitions were requested."""
    import chowder._native as native

    real = native.RemoteSource
    gets: list[str] = []

    class _Counting:  # delegates to the real source, tallying get_pinned acquisition calls
        def __init__(self, glob: str, config: dict[str, str] | None = None) -> None:
            self._inner = real(glob, config)

        @classmethod
        def from_url(cls, url, config=None):  # type: ignore[no-untyped-def]
            wrapped = cls.__new__(cls)
            wrapped._inner = real.from_url(url, config)
            return wrapped

        def uri_from_url(self, url):  # type: ignore[no-untyped-def]
            return self._inner.uri_from_url(url)

        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter(self._inner)

        def get_pinned(self, listed):  # type: ignore[no-untyped-def]
            gets.append(listed[0])
            return self._inner.get_pinned(listed)

    monkeypatch.setattr(native, "RemoteSource", _Counting)
    return gets


def test_read_documents_from_s3_warm_uri_cache_skips_get(moto_s3, monkeypatch) -> None:
    """v2: a second run over an UNCHANGED ``s3://`` glob issues ZERO GETs. The ``(uri, etag)``
    from ``list`` maps to already-parsed content, so the bytes are never fetched — only the
    cheap ``list`` runs. (v1 GETs every doc to re-hash it.) The ``moto_s3`` fixture gives a cold,
    isolated cache that persists across the two runs below."""
    _stub_doc_parse(monkeypatch, pages_per_doc=1)
    s3, _ = moto_s3
    for i in range(3):
        s3.put_object(Bucket="docs", Key=f"d{i}.pdf", Body=f"%PDF-1.4\n{i}\n".encode())
    gets = _install_get_counter(monkeypatch)

    def run() -> int:
        with chowder.Engine() as engine:
            out = engine.sql(
                "SELECT source, content FROM read_documents('s3://docs/*.pdf') ORDER BY source"
            ).to_arrow_table()
        return out.num_rows

    assert run() == 3
    assert len(gets) == 3, f"cold run GETs each doc once: {gets}"
    gets.clear()
    assert run() == 3
    assert gets == [], f"warm run must fetch NOTHING (URI cache hit), but GET: {gets}"


def test_read_documents_from_s3_changed_object_refetches(moto_s3, monkeypatch) -> None:
    """v2 correctness: overwriting an object (new etag) invalidates its URI-cache entry, so the next
    run re-fetches THAT object (and only that one). (``moto_s3`` isolates a cold cache.)"""
    _stub_doc_parse(monkeypatch, pages_per_doc=1)
    s3, _ = moto_s3
    s3.put_object(Bucket="docs", Key="a.pdf", Body=b"%PDF-1.4\na1\n")
    s3.put_object(Bucket="docs", Key="b.pdf", Body=b"%PDF-1.4\nb1\n")
    gets = _install_get_counter(monkeypatch)

    def run() -> None:
        with chowder.Engine() as engine:
            engine.sql(
                "SELECT source, content FROM read_documents('s3://docs/*.pdf')"
            ).to_arrow_table()

    run()
    assert sorted(gets) == ["s3://docs/a.pdf", "s3://docs/b.pdf"]
    gets.clear()
    s3.put_object(
        Bucket="docs", Key="a.pdf", Body=b"%PDF-1.4\na-CHANGED\n"
    )  # new content → new etag
    run()
    assert gets == ["s3://docs/a.pdf"], (
        f"only the changed object re-fetches; b stays cached: {gets}"
    )


def test_read_documents_from_http_literal(monkeypatch, tmp_path) -> None:
    """A single remote PDF by URL (no wildcard) reads via HEAD+GET over plain HTTP — the literal
    fast-path needs no ``list`` backend (HTTP has none). ``source`` carries the full URL."""
    import socketserver
    import threading

    _stub_doc_parse(monkeypatch, pages_per_doc=2)
    d = str(tmp_path)
    with open(os.path.join(d, "report.pdf"), "wb") as fh:
        fh.write(b"%PDF-1.4\nhello world\n")

    handler = type("H", (_RangeHandler,), {"directory": d})

    class _Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    httpd = _Server(("127.0.0.1", 0), handler)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with chowder.Engine() as engine:
            out = engine.sql(
                f"SELECT source, page_number, content FROM read_documents('{base}/report.pdf')"
            ).to_arrow_table()
        assert out.num_rows == 2
        assert out.column("source").to_pylist() == [f"{base}/report.pdf"] * 2
    finally:
        httpd.shutdown()


def test_native_s3_curated_subset_reads_natively_not_materialized(moto_s3) -> None:
    """A curated SUBSET of S3 objects (``ds.dataset([key1, key2])`` — not a whole prefix)
    reads through DataFusion's NATIVE multi-path object-store reader, not pyarrow pulling
    every selected file over the wire into memory."""
    import io

    import pyarrow.dataset as pds
    import pyarrow.parquet as pq

    s3, s3fs = moto_s3
    for i in range(3):  # f0=[0,1] f1=[10,11] f2=[20,21]
        buf = io.BytesIO()
        pq.write_table(pa.table({"x": [i * 10, i * 10 + 1]}), buf)
        s3.put_object(Bucket="docs", Key=f"data/f{i}.parquet", Body=buf.getvalue())

    def subset():
        return pds.dataset(
            ["docs/data/f0.parquet", "docs/data/f2.parquet"], filesystem=s3fs, format="parquet"
        )

    sub = subset()  # noqa: F841  (auto-captured by name)
    with chowder.Engine() as engine:
        out = engine.sql("SELECT x FROM sub WHERE x >= 20 ORDER BY x").to_arrow_table()
        assert out.column("x").to_pylist() == [20, 21]
        engine._register_dataset("sub2", subset())
        plan = engine._session.physical_plan_string("SELECT x FROM sub2 WHERE x >= 20")
        assert "file_type=parquet" in plan


def _hf_info(
    size: int, *, lfs_sha: str | None = None, blob_id: str | None = None, entry_type: str = "file"
) -> dict:
    """A fake ``HfFileSystem`` info dict — size, the version source (LFS sha / git blob id), and the
    fsspec ``type`` (``file`` / ``directory``; real ``RepoFile`` listings carry it)."""
    lfs = type("BlobLfsInfo", (), {"sha256": lfs_sha})() if lfs_sha is not None else None
    return {"size": size, "lfs": lfs, "blob_id": blob_id, "type": entry_type}


def _install_fake_hf(monkeypatch, files: dict[str, tuple[bytes, dict]]) -> list[str]:
    """Patch ``huggingface_hub.HfFileSystem`` with an in-memory fake (protocol-stripped key →
    ``(bytes, info)``); returns the paths actually downloaded, so a test can assert deferred /
    short-circuited reads. ``glob`` uses fsspec's real ``glob_translate`` (``*`` is one segment,
    ``**`` recursive) so the fake matches production semantics, NOT looser ``fnmatch``."""
    import re

    import chowder._native
    import huggingface_hub
    from fsspec.utils import glob_translate

    from tests._hf_source_stubs import install_inline_hf_worker

    install_inline_hf_worker(monkeypatch)

    reads: list[str] = []

    class _FakeHfFS:
        def glob(self, g: str, detail: bool = False):  # type: ignore[no-untyped-def]
            rx = re.compile(glob_translate(g.removeprefix("hf://")))
            keys = sorted(k for k in files if rx.match(k))
            return {k: files[k][1] for k in keys} if detail else keys

        def read_bytes(self, path: str) -> bytes:
            pytest.fail("HF whole-source byte acquisition must be native")

        def url(self, path: str) -> str:
            return f"https://huggingface.co/{path}"

    class _NativeSource:
        # This fixture tests SQL routing/cache policy, not HTTP framing. Actual
        # native transport is exercised in test_media_source_versions.py.
        def __init__(self, url, config):
            assert url.startswith("https://huggingface.co/")

        @classmethod
        def from_url(cls, url, config):
            return cls(url, config)

        @staticmethod
        def uri_from_url(url):
            return url

        def get_pinned(self, listed):
            path = listed[0].removeprefix("https://huggingface.co/")
            reads.append(path)
            return files[path][0]

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", _FakeHfFS)
    monkeypatch.setattr(chowder._native, "RemoteSource", _NativeSource)
    return reads


def test_read_documents_from_hf(monkeypatch, tmp_path) -> None:
    """``read_documents('hf://datasets/<repo>/*.pdf')`` uses huggingface_hub for
    listing/auth/resolve URLs, then native
    RemoteSource for payload acquisition and parses them — the HF remote document source. Parse is
    stubbed
    (asserting the HF fetch + routing, not parse quality); ``source`` carries the full ``hf://``
    URI."""
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    _stub_doc_parse(monkeypatch, pages_per_doc=2)
    files = {
        "datasets/me/pdfs/a.pdf": (b"%PDF-1.4\na\n", _hf_info(10, blob_id="aaa")),
        "datasets/me/pdfs/b.pdf": (b"%PDF-1.4\nb\n", _hf_info(10, lfs_sha="bbb")),
    }
    _install_fake_hf(monkeypatch, files)
    with chowder.Engine() as engine:
        out = engine.sql(
            "SELECT source, page_number, content FROM read_documents('hf://datasets/me/pdfs/*.pdf')"
        ).to_arrow_table()
    assert out.num_rows == 4
    assert set(out.column("source").to_pylist()) == {
        "hf://datasets/me/pdfs/a.pdf",
        "hf://datasets/me/pdfs/b.pdf",
    }


def test_read_documents_from_hf_skips_oversize(monkeypatch, tmp_path) -> None:
    """A file whose LISTED size exceeds the per-file cap is skipped WITHOUT a download — the
    oversize guard reads the listing size, like the object-store path (no wasted GET)."""
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    _stub_doc_parse(monkeypatch, pages_per_doc=1)
    monkeypatch.setenv("CHOWDER_MAX_FILE_MB", "1")
    files = {
        "datasets/me/pdfs/small.pdf": (b"%PDF-1.4\n", _hf_info(1000, blob_id="s")),
        "datasets/me/pdfs/huge.pdf": (b"%PDF-1.4\n", _hf_info(5_000_000, blob_id="h")),
    }
    reads = _install_fake_hf(monkeypatch, files)
    with (
        chowder.Engine() as engine,
        pytest.warns(RuntimeWarning, match="raise CHOWDER_MAX_FILE_MB"),
    ):
        out = engine.sql(
            "SELECT source, content FROM read_documents('hf://datasets/me/pdfs/*.pdf')"
        ).to_arrow_table()
    assert out.column("source").to_pylist() == ["hf://datasets/me/pdfs/small.pdf"]
    assert "datasets/me/pdfs/huge.pdf" not in reads


def test_read_documents_from_hf_skips_directories(monkeypatch, tmp_path) -> None:
    """``glob`` returns directory entries too (fsspec ``withdirs``); a dir matching the pattern must
    be SKIPPED, not fetched — fetching a dir raises and aborts the whole feed. Mirrors the local
    source's ``is_file()`` filter (object stores have no real dirs, so they never hit this)."""
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    _stub_doc_parse(monkeypatch, pages_per_doc=1)
    files = {
        "datasets/me/pdfs/real.pdf": (b"%PDF-1.4\n", _hf_info(10, blob_id="r")),
        "datasets/me/pdfs/archive.pdf": (b"", _hf_info(0, entry_type="directory")),
    }
    reads = _install_fake_hf(monkeypatch, files)
    with chowder.Engine() as engine:
        out = engine.sql(
            "SELECT source, content FROM read_documents('hf://datasets/me/pdfs/*.pdf')"
        ).to_arrow_table()
    assert out.column("source").to_pylist() == ["hf://datasets/me/pdfs/real.pdf"]
    assert "datasets/me/pdfs/archive.pdf" not in reads


def test_read_documents_from_hf_star_does_not_cross_slash(monkeypatch, tmp_path) -> None:
    """``*`` matches within a path segment, not across ``/`` (fsspec glob, like the local glob): a
    ``*.pdf`` pattern excludes files in subdirectories, while ``**`` reaches them."""
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    _stub_doc_parse(monkeypatch, pages_per_doc=1)
    files = {
        "datasets/me/pdfs/top.pdf": (b"%PDF-1.4\n", _hf_info(10, blob_id="t")),
        "datasets/me/pdfs/sub/deep.pdf": (b"%PDF-1.4\n", _hf_info(10, blob_id="d")),
    }
    _install_fake_hf(monkeypatch, files)
    with chowder.Engine() as engine:
        flat = engine.sql(
            "SELECT source, content FROM read_documents('hf://datasets/me/pdfs/*.pdf')"
        ).to_arrow_table()
        rec = engine.sql(
            "SELECT source, content FROM read_documents('hf://datasets/me/pdfs/**/*.pdf')"
        ).to_arrow_table()
    assert flat.column("source").to_pylist() == ["hf://datasets/me/pdfs/top.pdf"]
    assert "hf://datasets/me/pdfs/sub/deep.pdf" in rec.column("source").to_pylist()


def test_read_documents_from_hf_limit_short_circuits_download(monkeypatch, tmp_path) -> None:
    """``LIMIT 1`` over a large HF repo downloads only a bounded prefix — the deferred-read stream
    short-circuits at the download (SDK discovery can paginate or resolve metadata; payload reads
    are lazy). Mirrors the
    object-store LIMIT short-circuit."""
    from chowder.arrow._producer.shared import _BLOB_OUT_QUEUE_MAX

    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    # Pin fetch concurrency to one for a structural GET bound: queue depth + one
    # parsing item + one fetch. Higher concurrency makes the count depend on close timing.
    _stub_doc_parse(monkeypatch, pages_per_doc=1)
    files = {
        f"datasets/me/pdfs/d{i:02d}.pdf": (b"%PDF-1.4\n", _hf_info(10, blob_id=str(i)))
        for i in range(30)
    }
    reads = _install_fake_hf(monkeypatch, files)
    with chowder.Engine(reader_config={"source_concurrency": 1}) as engine:
        out = engine.sql(
            "SELECT source, content FROM read_documents('hf://datasets/me/pdfs/*.pdf') LIMIT 1"
        ).to_arrow_table()
    assert out.num_rows == 1
    assert len(reads) <= _BLOB_OUT_QUEUE_MAX + 2, f"LIMIT 1 downloaded {len(reads)} of 30"


def test_read_documents_from_hf_warm_uri_cache_skips_download(monkeypatch, tmp_path) -> None:
    """A second run over an UNCHANGED hf:// glob downloads NOTHING — the ``(uri, version)`` from the
    listing maps to already-parsed content, so the bytes are never re-fetched (only the listing
    runs). The version token (``_hf_version``) is what makes this work — the peer of the s3 zero-GET
    test."""
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    _stub_doc_parse(monkeypatch, pages_per_doc=1)
    files = {
        f"datasets/me/pdfs/d{i}.pdf": (f"%PDF-1.4\n{i}\n".encode(), _hf_info(10, blob_id=f"v{i}"))
        for i in range(3)
    }
    reads = _install_fake_hf(monkeypatch, files)

    def run() -> int:
        with chowder.Engine() as engine:
            out = engine.sql(
                "SELECT source, content FROM read_documents('hf://datasets/me/pdfs/*.pdf')"
            ).to_arrow_table()
        return out.num_rows

    assert run() == 3
    assert sorted(reads) == sorted(files)
    reads.clear()
    assert run() == 3
    assert reads == [], f"warm run must download NOTHING (URI cache hit): {reads}"


def test_read_documents_from_hf_changed_version_redownloads(monkeypatch, tmp_path) -> None:
    """When a file's version (LFS sha / blob id) changes, the next run re-downloads THAT file — and
    only it. The URI-cache key is ``(uri, version)``, so a new version invalidates just that entry
    (peer of the s3 changed-object re-fetch test)."""
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "cache"))
    _stub_doc_parse(monkeypatch, pages_per_doc=1)
    files = {
        "datasets/me/pdfs/a.pdf": (b"%PDF-1.4\na1\n", _hf_info(10, blob_id="a1")),
        "datasets/me/pdfs/b.pdf": (b"%PDF-1.4\nb1\n", _hf_info(10, blob_id="b1")),
    }
    reads = _install_fake_hf(monkeypatch, files)

    def run() -> None:
        with chowder.Engine() as engine:
            engine.sql(
                "SELECT source, content FROM read_documents('hf://datasets/me/pdfs/*.pdf')"
            ).to_arrow_table()

    run()
    assert sorted(reads) == ["datasets/me/pdfs/a.pdf", "datasets/me/pdfs/b.pdf"]
    reads.clear()
    files["datasets/me/pdfs/a.pdf"] = (b"%PDF-1.4\na-CHANGED\n", _hf_info(10, blob_id="a2"))
    run()
    assert reads == ["datasets/me/pdfs/a.pdf"], f"only the changed file re-downloads: {reads}"


def test_hf_version_prefers_lfs_sha256_then_blob_id() -> None:
    """The URI-cache version token is the LFS content sha256 (content-addressed) when present, then
    the git blob id, then the Xet hash — an unchanged file (same token) skips the re-download.
    ``None`` if none are present (the content cache still dedups after the download)."""
    from chowder.engine._backends import _hf_version

    assert _hf_version(_hf_info(1, lfs_sha="SHA", blob_id="BLOB")) == "SHA"
    assert _hf_version(_hf_info(1, blob_id="BLOB")) == "BLOB"
    assert _hf_version({"xet_hash": "XET"}) == "XET"  # Xet-only repo, no lfs/blob_id
    assert _hf_version({"size": 1}) is None


@pytest.mark.skipif(
    not os.environ.get("HF_TOKEN"),
    reason="set HF_TOKEN (private dataset chowderai/test-pdfs) to hit the real HF Hub",
)
def test_read_documents_from_hf_real_dataset() -> None:
    """End-to-end against the real private dataset ``chowderai/test-pdfs``: ``read_documents``
    over ``hf://`` lists and acquires a real PDF through HF discovery and native byte access,
    then enumerates metadata-only page skeletons (not full content parsing). Asserts a NON-ZERO page
    count and the ``hf://`` source."""
    glob = "hf://datasets/chowderai/test-pdfs/doclaynet*.pdf"
    with chowder.Engine(progress=False) as engine:
        out = engine.sql(
            f"SELECT source, page_number FROM read_documents('{glob}')"
        ).to_arrow_table()
    assert out.num_rows >= 1
    assert all(
        s.startswith("hf://datasets/chowderai/test-pdfs/") for s in out.column("source").to_pylist()
    )


@requires_hf_network
@requires_hf_token
def test_read_documents_from_hf_real_whole_source_cache(monkeypatch, tmp_path) -> None:
    """Read actual private PDF content, then prove client cache replay needs no GET.

    Selecting content is deliberate: metadata-only page counts don't qualify the
    complete-source acquisition/parser path. Do not replace the parser with a stub.
    """
    gets = _install_get_counter(monkeypatch)
    sql = """
        SELECT source, page_number, content
        FROM read_documents('hf://datasets/chowderai/test-pdfs/doclaynet*.pdf')
        ORDER BY source, page_number
    """
    with chowder.Engine(cache_dir=str(tmp_path / "results"), progress=False) as engine:
        cold = engine.sql(sql).to_arrow_table()
        cold_gets = len(gets)
        assert cold.num_rows > 0 and cold_gets > 0
        assert any((value or "").strip() for value in cold.column("content").to_pylist())
        warm = engine.sql(sql).to_arrow_table()
        assert cold.equals(warm)
        assert len(gets) == cold_gets, "warm client result replay fetched the source again"


# Bare/split HF tabular URIs use native Parquet readers rather than blob parsing.
def test_is_hf_dataset_uri_tabular_vs_document() -> None:
    """``is_hf_dataset_uri``: a BARE repo/split (no extension) is tabular (the datasets parquet
    API); a trailing file whose extension a reader owns is NOT — it routes to that reader."""
    from chowder.engine._hf_datasets import is_hf_dataset_uri

    assert is_hf_dataset_uri("hf://datasets/org/name")
    assert is_hf_dataset_uri("hf://datasets/org/name/validation")
    assert not is_hf_dataset_uri("hf://datasets/org/name/*.parquet")
    assert not is_hf_dataset_uri("hf://datasets/org/name/data.parquet")
    assert not is_hf_dataset_uri("hf://datasets/org/name/*.pdf")
    assert not is_hf_dataset_uri("hf://datasets/org/name/sub/a.pdf")
    assert not is_hf_dataset_uri("hf://datasets/org/name/*.csv")
    assert not is_hf_dataset_uri("hf://datasets/org/name/a.jsonl")
    assert not is_hf_dataset_uri("s3://bucket/x.parquet")


@pytest.mark.parametrize("index", [{}, {"default": {}}])
def test_hf_dataset_empty_metadata_is_a_source_error(monkeypatch, index) -> None:
    from chowder.engine import _hf_datasets as hf

    monkeypatch.setattr(hf, "_hf_token", lambda: None)
    monkeypatch.setattr(hf, "_parquet_index", lambda _repo, _token: index)
    with pytest.raises(hf.HfDatasetError, match=r"no (subsets|splits)"):
        hf.resolve_hf_dataset("hf://datasets/org/name")


def test_parse_hf_dataset_uri_repo_and_trailing() -> None:
    """The URI grammar: ``<org>/<repo>`` is the repo; 0–2 trailing segments select subset/split (a
    single one is disambiguated later against the index). <2 segments or >2 trailing is an error."""
    from chowder.engine._hf_datasets import HfDatasetError, parse_hf_dataset_uri

    assert parse_hf_dataset_uri("hf://datasets/org/name") == ("org/name", [])
    assert parse_hf_dataset_uri("hf://datasets/org/name/train") == ("org/name", ["train"])
    assert parse_hf_dataset_uri("hf://datasets/org/name/mrpc/test") == (
        "org/name",
        ["mrpc", "test"],
    )
    with pytest.raises(HfDatasetError, match="needs at least"):
        parse_hf_dataset_uri("hf://datasets/lonely")
    with pytest.raises(HfDatasetError, match="too many segments"):
        parse_hf_dataset_uri("hf://datasets/org/name/sub/split/extra")


def test_resolve_subset_split_disambiguates_single_segment() -> None:
    """A single trailing segment resolves against the dataset's subset list: a subset name selects
    the subset (then its split — sole, or raise), a non-subset name is a split of the sole/default
    subset. Two segments are explicit ``<subset>/<split>``; none defaults both."""
    from chowder.engine._hf_datasets import (
        HfDatasetError,
        _resolve_subset_split,
        parse_hf_dataset_uri,
    )

    glue = {"cola": {"train": ["u"]}, "mrpc": {"train": ["u"], "validation": ["u"]}}
    single = {"default": {"train": ["u"], "validation": ["u"]}}

    # single segment = a SUBSET name → that subset; its sole split is implicit, multi-split raises.
    assert _resolve_subset_split(glue, ["cola"], "r") == (
        "cola",
        "train",
    )
    with pytest.raises(HfDatasetError, match=r"subset 'mrpc' has multiple splits") as exc:
        _resolve_subset_split(glue, ["mrpc"], "nyu-mll/glue")
    suggested_uri = str(exc.value).rsplit(" ", 1)[-1]
    assert suggested_uri == "hf://datasets/nyu-mll/glue/mrpc/train"
    repo, trailing = parse_hf_dataset_uri(suggested_uri)
    assert _resolve_subset_split(glue, trailing, repo) == ("mrpc", "train")
    # single segment = a SPLIT of the sole/default subset (the name isn't a subset).
    assert _resolve_subset_split(single, ["validation"], "r") == ("default", "validation")
    # two segments = explicit subset/split; zero = fully defaulted (but glue's multi-subset raises).
    assert _resolve_subset_split(glue, ["mrpc", "validation"], "r") == ("mrpc", "validation")
    with pytest.raises(HfDatasetError, match="multiple subsets"):
        _resolve_subset_split(glue, [], "r")  # bare repo, many subsets, no 'default' → raise


def test_pick_config_and_split_policy() -> None:
    """Config/split selection: an explicit choice wins (or errors if absent); a sole option is
    taken implicitly. A multi-**config** repo falls back to a config literally named ``default``
    (the author's explicit canonical choice), else raises. A multi-**split** repo ALWAYS raises —
    no ``train`` default — so a user is never silently shown one subset of a many-split dataset."""
    from chowder.engine._hf_datasets import HfDatasetError, _pick_config, _pick_split

    # subset (config): sole → implicit; explicit → honored; ambiguous → 'default' or raise.
    assert _pick_config({"only": {}}, None, "r") == "only"
    assert _pick_config({"a": {}, "b": {}}, "b", "r") == "b"
    assert _pick_config({"a": {}, "default": {}}, None, "r") == "default"
    with pytest.raises(HfDatasetError, match="multiple subsets"):
        _pick_config({"a": {}, "b": {}}, None, "r")
    with pytest.raises(HfDatasetError, match="subset 'z' not in"):
        _pick_config({"a": {}}, "z", "r")
    # split: sole → implicit; explicit → honored; MULTIPLE → always raise (even if 'train' exists).
    assert _pick_split({"validation": ["u"]}, None, "r", "default") == "validation"
    assert _pick_split({"train": ["u"], "test": ["u"]}, "test", "r", "default") == "test"
    with pytest.raises(HfDatasetError, match="multiple splits"):
        _pick_split({"train": ["u"], "test": ["u"]}, None, "r", "default")
    with pytest.raises(HfDatasetError, match="multiple splits"):
        _pick_split({"a": ["u"], "b": ["u"]}, None, "r", "default")


def test_retry_meta_retries_transient_400_fails_fast_on_404(monkeypatch) -> None:
    """The plan-time metadata retry treats 400 as TRANSIENT (HF's ``/api/**`` spurious-400 mode —
    their frontends intermittently fail an INTERNAL JWT check, independent of client auth) with a
    bounded budget, but fails FAST on deterministic auth/existence codes (401/403/404)."""
    import email.message
    import urllib.error

    from chowder.engine._hf_datasets import _META_ATTEMPTS, _retry_meta

    monkeypatch.setattr("time.sleep", lambda s: None)

    def http_err(code: int) -> urllib.error.HTTPError:
        return urllib.error.HTTPError("u", code, "m", email.message.Message(), None)

    calls = {"n": 0}

    def flaky() -> str:  # two spurious 400s, then success — the incident's shape
        calls["n"] += 1
        if calls["n"] < 3:
            raise http_err(400)
        return "ok"

    assert _retry_meta(flaky) == "ok"
    assert calls["n"] == 3

    calls["n"] = 0

    def gone() -> str:
        calls["n"] += 1
        raise http_err(404)

    with pytest.raises(urllib.error.HTTPError):
        _retry_meta(gone)
    assert calls["n"] == 1

    calls["n"] = 0

    def always() -> str:
        calls["n"] += 1
        raise http_err(400)

    with pytest.raises(urllib.error.HTTPError):
        _retry_meta(always)
    assert calls["n"] == _META_ATTEMPTS


def _hub_http_error(code: int, error: str):  # type: ignore[no-untyped-def]
    import email.message
    import io
    import json
    import urllib.error

    body = io.BytesIO(json.dumps({"error": error}).encode())
    return urllib.error.HTTPError("u", code, "m", email.message.Message(), body)


def test_parquet_api_not_supported_is_detected_without_retrying(monkeypatch) -> None:
    """The Hub's deterministic ``400 Not supported`` (a private dataset outside PRO/Enterprise)
    selects the repo-file resolver at once; any other 400 stays a transient, retried failure."""
    from chowder.engine import _hf_datasets as hf

    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    def refuse(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        raise _hub_http_error(400, "Not supported: dataset repository org/name is private.")

    monkeypatch.setattr(hf.urllib.request, "urlopen", refuse)
    with pytest.raises(hf._ParquetApiUnsupported, match="private"):
        hf._parquet_index("org/name", "tok")
    assert calls["n"] == 1

    calls["n"] = 0

    def flaky(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        raise _hub_http_error(400, "Internal JWT check failed")

    monkeypatch.setattr(hf.urllib.request, "urlopen", flaky)
    with pytest.raises(hf.HfDatasetError, match="parquet API failed"):
        hf._parquet_index("org/name", "tok")
    assert calls["n"] == hf._META_ATTEMPTS


def test_glob_regex_has_hf_glob_semantics() -> None:
    from chowder.engine._hf_datasets import _glob_regex

    one = _glob_regex("data/train-*.parquet")
    assert one.fullmatch("data/train-00000-of-00003.parquet")
    assert not one.fullmatch("data/sub/train-0.parquet")  # `*` stays within a segment
    deep = _glob_regex("**/*.parquet")
    assert deep.fullmatch("a.parquet") and deep.fullmatch("x/y/a.parquet")  # `**` is 0+ dirs
    assert _glob_regex("**").fullmatch("x/y/a.parquet")
    assert _glob_regex("[!a]*.parquet").fullmatch("b.parquet")
    assert not _glob_regex("[!a]*.parquet").fullmatch("a.parquet")
    assert _glob_regex("f[-._ 0-9]*").fullmatch("f-1.parquet")


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        # push_to_hub's sharded names: any split name, known splits first.
        (
            [
                "data/test-00000-of-00001.parquet",
                "data/extra-00000-of-00001.parquet",
                "data/train-00000-of-00002.parquet",
                "data/train-00001-of-00002.parquet",
            ],
            {
                "train": ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"],
                "test": ["data/test-00000-of-00001.parquet"],
                "extra": ["data/extra-00000-of-00001.parquet"],
            },
        ),
        # A split keyword as a directory wins over file names.
        (
            ["train/a.parquet", "dev/b.parquet", "notes_test.parquet"],
            {"train": ["train/a.parquet"], "validation": ["dev/b.parquet"]},
        ),
        # Then a keyword in a file name, bounded by separators or digits.
        (
            ["my_train.parquet", "valid-0.parquet", "x/testing.parquet"],
            {
                "train": ["my_train.parquet"],
                "validation": ["valid-0.parquet"],
                "test": ["x/testing.parquet"],
            },
        ),
        # No keyword (`restrain` is not `train`): everything is train.
        (["restrain.parquet", "b/c.parquet"], {"train": ["restrain.parquet", "b/c.parquet"]}),
    ],
)
def test_default_splits_follow_hf_file_name_rules(files, expected) -> None:
    from chowder.engine._hf_datasets import _default_splits

    assert _default_splits(files) == expected


@pytest.mark.parametrize(
    ("path", "pattern", "selected"),
    [
        (".hidden/a.parquet", "**", False),  # hidden directory, not requested
        (".hidden/a.parquet", ".hidden/*", True),  # named by the pattern
        (".hidden/a.parquet", ".*/*", True),
        ("data/.a.parquet", "data/*", False),  # hidden file
        ("data/.a.parquet", "data/.*", True),
        ("__data/a.parquet", "**", False),  # special directory, not requested
        ("__data/a.parquet", "__data/*.parquet", True),
        ("__data/a.parquet", "__*/*", True),
        ("data/__a.parquet", "data/*", True),  # a `__` FILE name is ordinary
    ],
)
def test_matching_honours_explicitly_requested_hidden_and_special_paths(
    path, pattern, selected
) -> None:
    from chowder.engine._hf_datasets import _matching

    assert _matching([path], [pattern]) == ([path] if selected else [])


def test_card_selecting_special_and_plain_directories_reads_both() -> None:
    from chowder.engine._hf_datasets import _card_splits, _matching

    files = ["data/a.parquet", "__data/b.parquet", ".cache/c.parquet"]
    (patterns,) = _card_splits(["data/*.parquet", "__data/*.parquet"]).values()
    assert _matching(files, patterns) == ["data/a.parquet", "__data/b.parquet"]


def test_card_splits_accepts_every_data_files_form() -> None:
    from chowder.engine._hf_datasets import _card_splits

    assert _card_splits("d/*.parquet") == {"train": ["d/*.parquet"]}
    assert _card_splits(["a.parquet", "b.parquet"]) == {"train": ["a.parquet", "b.parquet"]}
    assert _card_splits({"test": "t.parquet"}) == {"test": ["t.parquet"]}
    assert _card_splits(
        [{"split": "train", "path": "data/train-*"}, {"split": "test", "path": ["t1", "t2"]}]
    ) == {"train": ["data/train-*"], "test": ["t1", "t2"]}


def test_resolver_reads_a_private_repo_by_its_card_when_the_parquet_api_declines(
    monkeypatch,
) -> None:
    """A private org dataset (no parquet API) resolves from its README ``configs:`` and file list
    to commit-pinned ``resolve/<sha>/…`` URLs, with no redirector probes and the token kept."""
    import io
    import json

    from chowder.engine import _hf_datasets as hf

    info = {
        "sha": "abc123",
        "siblings": [
            {"rfilename": f}
            for f in (
                ".gitattributes",
                "README.md",
                "data/train-00000-of-00002.parquet",
                "data/train-00001-of-00002.parquet",
                "data/test-00000-of-00001.parquet",
                ".hidden/train-00000-of-00001.parquet",
            )
        ],
        "cardData": {
            "configs": [
                {
                    "config_name": "default",
                    "data_files": [
                        {"split": "train", "path": "data/train-*"},
                        {"split": "test", "path": "data/test-*"},
                    ],
                }
            ]
        },
    }

    def parquet_api(_repo, _token):  # type: ignore[no-untyped-def]
        raise hf._ParquetApiUnsupported("Not supported: private")

    def urlopen(req, timeout):  # type: ignore[no-untyped-def]
        assert req.full_url == "https://huggingface.co/api/datasets/org/name"
        assert req.get_header("Authorization") == "Bearer tok"
        return io.BytesIO(json.dumps(info).encode())

    monkeypatch.setattr(hf, "_parquet_index", parquet_api)
    monkeypatch.setattr(hf, "_hf_token", lambda: "tok")
    monkeypatch.setattr(hf.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(hf, "_pin_shard_urls", lambda *_: pytest.fail("pinned a resolve URL"))

    base = "https://huggingface.co/datasets/org/name/resolve/abc123/data"
    with pytest.raises(hf.HfDatasetError, match="multiple splits"):
        hf.resolve_hf_dataset("hf://datasets/org/name")
    urls, token = hf.resolve_hf_dataset("hf://datasets/org/name/train")
    assert urls == [f"{base}/train-00000-of-00002.parquet", f"{base}/train-00001-of-00002.parquet"]
    assert token == "tok" and hf.is_pinned(urls)

    # Without a card, the default rules give the same splits; hidden directories never count.
    info["cardData"] = {}
    assert hf.resolve_hf_dataset("hf://datasets/org/name/test")[0] == [
        f"{base}/test-00000-of-00001.parquet"
    ]

    info["siblings"] = [{"rfilename": "data/train.csv"}]
    with pytest.raises(hf.HfDatasetError, match="no parquet"):
        hf.resolve_hf_dataset("hf://datasets/org/name")


def test_sub_revision_requires_same_host_resolve_shape() -> None:
    """``_sub_revision`` swaps ONLY the revision segment of a same-host ``resolve/`` URL for the
    commit sha (``refs%2Fconvert%2Fparquet`` can't ride object_store's percent-DECODING URL→Path
    round-trip; a hex sha can) and returns ``None`` for any surprise shape — cross-host (a signed
    CDN target — expiring, must never be registered) or a path without ``resolve/<rev>``."""
    from chowder.engine._hf_datasets import _sub_revision

    hf = "huggingface.co"
    assert (
        _sub_revision(
            f"https://{hf}/datasets/o/r/resolve/refs%2Fconvert%2Fparquet/default/t/0000.parquet",
            "S",
        )
        == f"https://{hf}/datasets/o/r/resolve/S/default/t/0000.parquet"
    )
    cdn = "https://cdn.example.com/datasets/o/r/resolve/x/a.parquet"
    assert _sub_revision(cdn, "S") is None
    assert _sub_revision(f"https://{hf}/datasets/o/r/blob/x/a.parquet", "S") is None
    assert _sub_revision(f"https://{hf}/datasets/o/r/resolve", "S") is None


def test_pin_shard_urls_rewrites_to_sha_atomically(monkeypatch) -> None:
    """``_pin_shard_urls`` swaps every shard's ``/api/`` REDIRECTOR URL for its pinned
    ``resolve/<sha>/…`` target (so the data plane's every range GET rides the canonical file
    route, not HF's flakiest one), preserving shard ORDER — and degrades ATOMICALLY: one
    unresolved shard, one cross-host target, no sha, or nothing resolved each degrade the WHOLE
    table back to the redirector URLs, so a registered table is never torn across two dataset
    revisions (``is_pinned`` is then False → not session-cached, re-attempted next query)."""
    import chowder.engine._hf_datasets as hd

    api_base = "https://huggingface.co/api/datasets/o/r/parquet/default/train"
    api = [f"{api_base}/{i}.parquet" for i in range(3)]
    resolve = "https://huggingface.co/datasets/o/r/resolve/refs%2Fconvert%2Fparquet/default/train"
    targets = {u: f"{resolve}/{i:04d}.parquet" for i, u in enumerate(api)}
    monkeypatch.setattr(hd, "_redirect_target", lambda url, token: targets[url])
    monkeypatch.setattr(hd, "_repo_commit", lambda url, token: "abc123")
    pinned = hd._pin_shard_urls(list(api), None)
    assert pinned == [
        f"https://huggingface.co/datasets/o/r/resolve/abc123/default/train/{i:04d}.parquet"
        for i in range(3)
    ]
    assert hd.is_pinned(pinned) and not hd.is_pinned(api)
    # ONE unresolved shard ⇒ the whole table degrades (never a pinned/floating mix).
    one_miss = dict(targets, **{api[1]: None})
    monkeypatch.setattr(hd, "_redirect_target", lambda url, token: one_miss[url])
    assert hd._pin_shard_urls(list(api), None) == api
    # ONE cross-host target (an expiring signed CDN URL) ⇒ same atomic degrade.
    cdn = dict(targets, **{api[1]: "https://cdn.example.com/signed/0001.parquet"})
    monkeypatch.setattr(hd, "_redirect_target", lambda url, token: cdn[url])
    assert hd._pin_shard_urls(list(api), None) == api
    # No sha ⇒ pinning impossible (the %2F branch form can't be registered) → unchanged.
    monkeypatch.setattr(hd, "_redirect_target", lambda url, token: targets[url])
    monkeypatch.setattr(hd, "_repo_commit", lambda url, token: None)
    assert hd._pin_shard_urls(list(api), None) == api
    monkeypatch.setattr(hd, "_redirect_target", lambda url, token: None)
    assert hd._pin_shard_urls(list(api), None) == api


class _RecordingSession:
    """Captures the object-store + listing registrations ``_register_hf_tabular`` makes, so the
    wiring (bearer config, empty-schema-to-infer) is asserted without a network read."""

    def __init__(self) -> None:
        self.object_stores: list[tuple[str, dict]] = []
        self.listings: list[tuple] = []

    def register_object_store(self, authority: str, config: dict) -> None:
        self.object_stores.append((authority, config))

    def register_listing(
        self, name, urls, fmt, ext, file_schema, part_schema, *, execution=None
    ) -> None:  # type: ignore[no-untyped-def]
        self.listings.append((name, urls, fmt, ext, file_schema, part_schema))

    def close(self) -> int:
        """Match the native session lifecycle contract used by ``Engine.close()``."""
        return 0


def test_register_hf_tabular_wires_bearer_and_infers_schema(monkeypatch) -> None:
    """``_register_hf_tabular`` feeds the resolved token to ``register_object_store`` as the SAME
    ``config`` dict s3/gs/az creds ride (``bearer_token``), registers the parquet listing with an
    EMPTY file schema (→ DataFusion footer inference), skips a ``*.pdf`` glob, and is idempotent."""
    import chowder.engine._hf_datasets as hd

    monkeypatch.setattr(
        hd, "resolve_hf_dataset", lambda uri: (["https://huggingface.co/a.parquet"], "TOK")
    )
    with chowder.Engine() as engine:
        fake = _RecordingSession()
        engine._session = fake  # type: ignore[assignment]
        query = (
            "SELECT * FROM 'hf://datasets/org/name' t "
            "JOIN read_documents('hf://datasets/org/pdfs/*.pdf') d ON true"
        )
        engine._register_hf_tabular(query)
        engine._register_hf_tabular(query)

    assert fake.object_stores == [("https://huggingface.co", {"bearer_token": "TOK"})]
    assert len(fake.listings) == 1  # only the tabular URI; the *.pdf glob is left to read_documents
    name, urls, fmt, _ext, file_schema, _part = fake.listings[0]
    assert name == "hf://datasets/org/name"
    assert urls == ["https://huggingface.co/a.parquet"] and fmt == "parquet"
    assert file_schema.names == []


def test_register_hf_tabular_does_not_cache_degraded_resolve(monkeypatch) -> None:
    """A DEGRADED resolve (redirector ``/api/`` URLs — an HF flake at plan time) is NOT
    session-cached: the next query re-resolves (re-attempting the pinning) instead of freezing
    the flaky-route registration for the session. A pinned resolve stays cached (the test above)."""
    import chowder.engine._hf_datasets as hd

    degraded = ["https://huggingface.co/api/datasets/o/r/parquet/default/train/0.parquet"]
    monkeypatch.setattr(hd, "resolve_hf_dataset", lambda uri: (list(degraded), None))
    with chowder.Engine() as engine:
        fake = _RecordingSession()
        engine._session = fake  # type: ignore[assignment]
        engine._register_hf_tabular("SELECT * FROM 'hf://datasets/org/name'")
        engine._register_hf_tabular("SELECT * FROM 'hf://datasets/org/name'")
    assert len(fake.listings) == 2


def test_register_hf_tabular_anonymous_omits_bearer(monkeypatch) -> None:
    """An anonymous resolve (no token) passes an EMPTY object-store config — no bearer header — so a
    public dataset needs no credentials and the s3/gs/az config contract is unchanged."""
    import chowder.engine._hf_datasets as hd

    monkeypatch.setattr(
        hd, "resolve_hf_dataset", lambda uri: (["https://huggingface.co/a.parquet"], None)
    )
    with chowder.Engine() as engine:
        fake = _RecordingSession()
        engine._session = fake  # type: ignore[assignment]
        engine._register_hf_tabular("SELECT * FROM 'hf://datasets/org/name'")
    assert fake.object_stores == [("https://huggingface.co", {})]


@requires_hf_network
def test_hf_tabular_real_public() -> None:
    """End-to-end against public ``cornell-movie-review-data/rotten_tomatoes`` (3 splits): an
    explicit ``/train`` reads native parquet (footer-inferred schema) + GROUP BY, ``/validation``
    selects that split, and a BARE multi-split repo raises a helpful "specify a split" error rather
    than silently returning only ``train`` — the resolver→pushdown chain over real HF parquet."""
    from chowder.engine._hf_datasets import HfDatasetError

    repo = "hf://datasets/cornell-movie-review-data/rotten_tomatoes"
    with chowder.Engine(progress=False) as engine:
        head = engine.sql(f"SELECT text, label FROM '{repo}/train' LIMIT 3").to_arrow_table()
        assert head.schema.names == ["text", "label"]
        assert head.num_rows == 3
        grp = engine.sql(
            f"SELECT label, count(*) c FROM '{repo}/train' GROUP BY label ORDER BY label"
        ).to_arrow_table()
        assert grp.column("label").to_pylist() == [0, 1]
        assert all(c > 0 for c in grp.column("c").to_pylist())
        val = engine.sql(f"SELECT count(*) c FROM '{repo}/validation'").to_arrow_table()
        assert val.column("c")[0].as_py() == 1066
        # Bare multi-split repo → explicit error naming the splits, NOT a silent 'train'.
        with pytest.raises(HfDatasetError, match="multiple splits"):
            engine.sql(f"SELECT * FROM '{repo}' LIMIT 1").to_arrow_table()


class mock_no_hf_token:
    """Temporarily make the resolver see no HF token (``_hf_token`` → ``None``), to prove the
    private path is auth-gated. (Lower-case name to read as a context manager, like the test
    helpers above.)"""

    def __init__(self, hd_module) -> None:  # type: ignore[no-untyped-def]
        self._hd = hd_module
        self._orig = hd_module._hf_token

    def __enter__(self) -> None:
        self._hd._hf_token = lambda: None

    def __exit__(self, *exc) -> None:  # type: ignore[no-untyped-def]
        self._hd._hf_token = self._orig


@requires_hf_network  # live Hub network (opt-in) AND a token, since it reads a PRIVATE dataset
@requires_hf_token
def test_hf_tabular_real_private_bearer_auth() -> None:
    """End-to-end against the PRIVATE dataset ``chowderai/test-tabular``, through whichever resolver
    the Hub's plan for the organization selects (the parquet API, or the repo files when it
    declines): the bearer header lets object_store GET the private parquet shards (a public read
    would 401), and the SELECT/ORDER BY query reads those shards natively. Without a token the read
    must FAIL — proving auth is actually enforced, not silently anonymous."""
    repo = "hf://datasets/chowderai/test-tabular/train"
    with chowder.Engine(progress=False) as engine:
        out = engine.sql(f"SELECT id, score FROM '{repo}' ORDER BY id").to_arrow_table()
        assert out.column("id").to_pylist() == [1, 2, 3, 4, 5]
        agg = engine.sql(f"SELECT sum(score) s FROM '{repo}' WHERE id > 2").to_arrow_table()
        assert agg.column("s")[0].as_py() == 120

    # No token → the private resolve fails fast with a clear, actionable error.
    import chowder.engine._hf_datasets as hd

    with (
        mock_no_hf_token(hd),
        chowder.Engine(progress=False) as engine,
        pytest.raises(Exception, match=r"HF_TOKEN|auth|private"),
    ):
        engine.sql(f"SELECT * FROM '{repo}' LIMIT 1").to_arrow_table()


@requires_hf_network  # live Hub network (opt-in) AND a token, since it reads a PRIVATE dataset
@requires_hf_token
def test_hf_tabular_real_repo_file_resolve(monkeypatch) -> None:
    """End-to-end repo-file resolve against the PRIVATE ``chowderai/test-tabular`` (train
    ids 1-5, test ids 6-7, README ``configs:``). The parquet API is made to decline, as the Hub does
    for a private dataset outside PRO and Enterprise accounts, so this tests the fallback whatever
    the organization's plan: the real file list, card and bearer-authed ``resolve/<sha>`` reads,
    the URI forms, pushdown, and the failure without a token."""
    import chowder.engine._hf_datasets as hd

    def decline(repo: str, _token: str | None) -> dict[str, dict[str, list[str]]]:
        raise hd._ParquetApiUnsupported(f"Not supported: dataset repository {repo} is private.")

    monkeypatch.setattr(hd, "_parquet_index", decline)
    repo = "hf://datasets/chowderai/test-tabular"
    with chowder.Engine(progress=False) as engine:
        out = engine.sql(f"SELECT id, score FROM '{repo}/train' ORDER BY id").to_arrow_table()
        assert out.column("id").to_pylist() == [1, 2, 3, 4, 5]
        agg = engine.sql(f"SELECT sum(score) s FROM '{repo}/train' WHERE id > 2").to_arrow_table()
        assert agg.column("s")[0].as_py() == 120
        test = engine.sql(f"SELECT id FROM '{repo}/default/test' ORDER BY id").to_arrow_table()
        assert test.column("id").to_pylist() == [6, 7]
        with pytest.raises(Exception, match="multiple splits"):
            engine.sql(f"SELECT * FROM '{repo}' LIMIT 1").to_arrow_table()

    with (
        mock_no_hf_token(hd),
        chowder.Engine(progress=False) as engine,
        pytest.raises(Exception, match=r"HF_TOKEN|auth|private"),
    ):
        engine.sql(f"SELECT * FROM '{repo}/train' LIMIT 1").to_arrow_table()


# Maintainer note — the private dataset above was seeded ONCE with:
#   pq.write_table(pa.table({"id": [1, 2, 3, 4, 5], "score": [10, 20, 30, 40, 50]}),
#                  "data/train-00000-of-00001.parquet")
#   pq.write_table(pa.table({"id": [6, 7], "score": [60, 70]}), "data/test-00000-of-00001.parquet")
#   # README.md front matter: configs: [{config_name: default, data_files:
#   #   [{split: train, path: data/train-*}, {split: test, path: data/test-*}]}]
#   HfApi().create_repo("chowderai/test-tabular", repo_type="dataset", private=True)
#   HfApi().upload_folder(repo_id=..., repo_type="dataset", folder_path=<dir>)
# Maintainer note — the private bucket this test reads was seeded ONCE with:
#   from huggingface_hub import HfApi
#   HfApi().create_bucket("chowderai/test-files", private=True, exist_ok=True)
#   # then `hf sync <dir> hf://buckets/chowderai/test-files` with:
#   #   events.jsonl : {"a":1,"b":"x","meta":{"k":9}} / …a:2,k:4 / …a:3,k:7
#   #   people.json  : {"name":"alice","score":9.5} / {"name":"bob","score":8.0}
#   #   sub/more.jsonl: {"v":10} / {"v":20}      app.log / notes.txt (3 lines each)
@requires_hf_network  # live Hub network (opt-in) AND a token, since it reads a PRIVATE bucket
@requires_hf_token
def test_read_json_native_streaming() -> None:
    """``read_json`` native streaming over a real remote source, against the PRIVATE bucket
    ``chowderai/test-files`` (the hf peer of :func:`test_hf_tabular_real_private_bearer_auth`).
    ``HfFileSystem`` resolves each file to its ``https://…/resolve/…`` URL and the bearer token
    authorizes the private read (a public read would 401); DataFusion infers typed columns INCLUDING
    a nested struct, a ``WHERE`` predicate filters, and a recursive bare-directory read counts
    json/jsonl across subfolders (excluding the ``.log``/``.txt`` there). The always-run local + s3
    native-streaming coverage lives in ``test_read_json.py`` +
    ``test_read_json_native_s3_streams_with_pushdown``; this is the live HF leg. The bucket is
    seeded once (maintainer note above); a private read succeeding IS the auth proof."""
    b = "hf://buckets/chowderai/test-files"
    with chowder.Engine(progress=False) as engine:
        tbl = engine.sql(f"SELECT * FROM read_json('{b}/events.jsonl') ORDER BY a").to_arrow_table()
        assert {f.name: str(f.type) for f in tbl.schema} == {
            "a": "int64",
            "b": "string",
            "meta": "struct<k: int64>",
        }
        assert tbl.column("a").to_pylist() == [1, 2, 3]
        assert tbl.column("meta").to_pylist() == [{"k": 9}, {"k": 4}, {"k": 7}]

        pred = engine.sql(
            f"SELECT a FROM read_json('{b}/events.jsonl') WHERE a > 1"
        ).to_arrow_table()
        assert pred.num_rows == 2

        cnt = engine.sql(f"SELECT count(*) c FROM read_json('{b}/')").to_arrow_table()
        assert cnt.column("c")[0].as_py() == 7


@requires_hf_network
@requires_hf_token
def test_read_text_native_streaming() -> None:
    """``read_text`` over a real remote source, against the PRIVATE bucket
    ``chowderai/test-files`` — one row per line, bearer token authorizing the private read. A
    ``WHERE`` filter, the line ordering, and a recursive bare-directory read (``.txt``/``.log``
    only) are exercised. The native DataFusion text source reads the private object incrementally
    through its registered object store. The always-run local + s3 streaming coverage lives in
    ``test_read_text.py`` +
    ``test_read_text_native_s3_streams``; the live HF leg is here."""
    b = "hf://buckets/chowderai/test-files"
    with chowder.Engine(progress=False) as engine:
        errs = engine.sql(
            f"SELECT content FROM read_text('{b}/app.log') WHERE content LIKE 'ERROR%'"
        ).to_arrow_table()
        assert errs.column("content").to_pylist() == ["ERROR connection failed"]

        lines = engine.sql(
            f"SELECT line_number, content FROM read_text('{b}/notes.txt') ORDER BY line_number"
        ).to_arrow_table()
        assert lines.column("content").to_pylist() == ["line one", "line two", "line three"]

        cnt = engine.sql(f"SELECT count(*) c FROM read_text('{b}/')").to_arrow_table()
        assert cnt.column("c")[0].as_py() == 6


def test_cte_alias_filter_gets_ai_operator(docs_table: pa.Table) -> None:
    """``WITH s AS (SELECT …, infer(…, BOOL) AS hit …) … WHERE hit.output`` plans as
    Filter(column-ref) over Projection(infer) — the rule must inline the
    projection and fire, or the standard-SQL alias form silently loses the
    feedback-sized early-exit (and runs the model on every row)."""
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", docs_table)
        result = engine.sql(
            "WITH scored AS (SELECT content, page, infer(content, 'q?', BOOL) AS hit FROM docs) "
            "SELECT * FROM scored WHERE hit['output'] LIMIT 2"
        )
        plan = result.explain()
        assert _has_ai_op(plan) and "fetch=2" in plan
        out = result.to_arrow_table()
        assert out.num_rows == 2
        assert _outputs(out.column("hit")) == [True, True]
        # The early-exit economics survive the alias: 2 hits found after
        # classifying 3 docs under continuous remaining-quota admission, not
        # all 6; the projection carries the filter's evaluated envelope.
        assert ask.rows_classified == 3


def test_cte_alias_with_cheap_conjunct_still_splits(docs_table: pa.Table) -> None:
    """Inlining exposes the WHOLE predicate, so cheap-first splitting works
    through the alias too: the cheap conjunct prunes before the model runs."""
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", docs_table)
        result = engine.sql(
            "WITH scored AS (SELECT content, page, infer(content, 'q?', BOOL) AS hit FROM docs) "
            "SELECT * FROM scored WHERE hit['output'] AND page >= 2 LIMIT 2"
        )
        plan = result.explain()
        assert _has_ai_op(plan)
        # The alias is claimed early now; logical pushdown may already place
        # the cheap predicate in a stock filter BELOW inference. Either form
        # must prune first (the exact inference-count assertion below is decisive).
        assert "cheap=1" in plan or plan.index("AiFilterExec:") < plan.index("FilterExec: page@")
        out = result.to_arrow_table()
        assert sorted(out.column("page").to_pylist()) == [2, 4]
        # pages 0-1 were pruned by the cheap conjunct BEFORE inference: only
        # cheap-survivors get classified ('a consulting firm' never runs).
        assert ask.rows_classified == 3


def test_non_ai_alias_filter_stays_stock(docs_table: pa.Table) -> None:
    """A plain filter over a projection that HAPPENS to compute an AI column
    must stay a stock FilterExec — the predicate itself has no AI call."""
    with mock_backed_by(KeywordAsk("firm")) as engine:
        _register(engine, "docs", docs_table)
        result = engine.sql(
            "WITH scored AS (SELECT content, page, infer(content, 'q?', BOOL) AS hit FROM docs) "
            "SELECT * FROM scored WHERE page > 3"
        )
        assert not _has_ai_op(result.explain())
        assert result.to_arrow_table().num_rows == 2


def test_deep_cte_nesting_still_gets_ai_operator(docs_table: pa.Table) -> None:
    """Deep nests reach the rule normalized (DataFusion merges adjacent
    projections + stacked filters; subqueries flatten), and the peel loop
    handles whatever projection stack survives — alias-of-alias chains and
    an intermediate cheap WHERE must both fire, the latter with the cheap
    conjunct split out."""
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", docs_table)
        chain = engine.sql(
            "WITH a AS (SELECT content, page, infer(content, 'q?', BOOL) AS hit FROM docs), "
            "     b AS (SELECT content, page, hit AS flag FROM a), "
            "     c AS (SELECT content, page, flag AS f2 FROM b) "
            "SELECT * FROM c WHERE f2['output'] LIMIT 2"
        )
        assert _has_ai_op(chain.explain())
        assert chain.to_arrow_table().num_rows == 2

        mixed = engine.sql(
            "WITH a AS (SELECT content, page, infer(content, 'q?', BOOL) AS hit FROM docs), "
            "     b AS (SELECT * FROM a WHERE page >= 2) "
            "SELECT * FROM b WHERE hit['output'] LIMIT 2"
        )
        plan = mixed.explain()
        assert _has_ai_op(plan)
        assert "cheap=1" in plan or plan.index("AiFilterExec:") < plan.index("FilterExec: page@")
        assert mixed.to_arrow_table().num_rows == 2


def test_alias_filter_below_aggregate_composes_with_pushdown(docs_table: pa.Table) -> None:
    """Filtering on a GROUP BY key that is an AI alias: DataFusion pushes the
    filter below the aggregate itself (group-key pushdown), re-creating the
    Filter-over-Projection shape underneath — which the rule then optimizes.
    The aggregate result must match the unpushed semantics."""
    with mock_backed_by(KeywordAsk("firm")) as engine:
        _register(engine, "docs", docs_table)
        result = engine.sql(
            "WITH a AS (SELECT content, infer(content, 'q?', BOOL) AS hit FROM docs), "
            "     g AS (SELECT hit, count(*) AS n FROM a GROUP BY hit) "
            "SELECT * FROM g WHERE hit['output']"
        )
        assert _has_ai_op(result.explain())
        out = result.to_arrow_table()
        assert out.num_rows == 1
        assert out.column("n").to_pylist() == [3]


def test_alias_in_where_resolves_and_gets_ai_operator(docs_table: pa.Table) -> None:
    """The DuckDB-convenience headline: ``SELECT …, infer(…, BOOL) AS hit … WHERE
    hit.output`` — the alias substitutes into the predicate, the AI operator fires
    with the fused fetch, and the early-exit economics hold."""
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", docs_table)
        result = engine.sql(
            "SELECT content, page, infer(content, 'q?', BOOL) AS hit FROM docs "
            "WHERE hit['output'] LIMIT 2"
        )
        plan = result.explain()
        assert _has_ai_op(plan) and "fetch=2" in plan
        out = result.to_arrow_table()
        assert out.num_rows == 2 and _outputs(out.column("hit")) == [True, True]
        assert ask.rows_classified == 3


def test_alias_in_where_case_insensitive_like_datafusion(docs_table: pa.Table) -> None:
    with mock_backed_by(KeywordAsk("firm")) as engine:
        _register(engine, "docs", docs_table)
        out = engine.sql(
            "SELECT content, infer(content, 'q?', BOOL) AS Hit FROM docs "
            "WHERE hit['output'] LIMIT 2"
        ).to_arrow_table()
        assert out.num_rows == 2


def test_alias_shadowing_a_column_uses_the_column_in_where(docs_table: pa.Table) -> None:
    """An alias that shares a real column's name with a DIFFERENT expression never shadows the
    column: WHERE runs before the SELECT list, so standard SQL (and DuckDB, which has the same
    alias-in-WHERE convenience, and stock DataFusion) binds the bare name to the column. This is
    stock-valid SQL, so Chowder must plan it exactly as DataFusion does."""
    with mock_backed_by(KeywordAsk()) as engine:
        _register(engine, "docs", docs_table)
        out = engine.sql(
            "SELECT upper(content) AS content, page FROM docs WHERE content = 'x'"
        ).to_arrow_table()
        # The lowercase column matched; the SELECT upper-cased it. (The alias reading would
        # compare 'X' = 'x' and return nothing.)
        assert out.to_pydict() == {"content": ["X"], "page": [3]}


def test_identity_alias_resolves_as_the_column(docs_table: pa.Table) -> None:
    """``page AS page`` — both readings resolve identically."""
    with mock_backed_by(KeywordAsk()) as engine:
        _register(engine, "docs", docs_table)
        out = engine.sql("SELECT content, page AS page FROM docs WHERE page > 4").to_arrow_table()
        assert out.num_rows == 1


def test_self_referencing_alias_is_the_column_not_ambiguous(docs_table: pa.Table) -> None:
    """``SELECT expr AS x`` where ``expr`` references column ``x`` (re-aliasing a
    transformed column to its own name) is stock SQL that Postgres/DuckDB/ClickHouse
    all accept — a reference inside the aliasing item's OWN defining expression is the
    column, never a lateral self-reference."""
    with mock_backed_by(KeywordAsk()) as engine:
        _register(engine, "docs", docs_table)
        out = engine.sql("SELECT page + 1 AS page FROM docs").to_arrow_table()
        assert out.column("page").to_pylist() == [1, 2, 3, 4, 5, 6]
        # compound: a self-alias alongside a genuine WHERE-alias reference to a
        # DIFFERENT column's alias — both conveniences must still compose.
        out2 = engine.sql(
            "SELECT page + 1 AS page, content LIKE '%firm%' AS big FROM docs WHERE big"
        ).to_arrow_table()
        assert out2.column("page").to_pylist() == [1, 3, 5]


def test_qualified_reference_always_means_the_column(docs_table: pa.Table) -> None:
    """``d.content`` is the documented escape hatch: qualified references
    resolve as columns even when a differing alias shares the name."""
    with mock_backed_by(KeywordAsk()) as engine:
        _register(engine, "docs", docs_table)
        out = engine.sql(
            "SELECT upper(d.content) AS content, page FROM docs d WHERE d.content = 'nope'"
        ).to_arrow_table()
        assert out.num_rows == 1


def test_aggregate_alias_in_where_gets_the_real_reason(docs_table: pa.Table) -> None:
    """An aggregate alias can't go into WHERE (standard SQL). The binder plans the alias as its
    aggregate, so the user gets DataFusion's own reason and remedy, not a silent rewrite."""
    with mock_backed_by(KeywordAsk()) as engine:
        _register(engine, "docs", docs_table)
        with pytest.raises(Exception, match="Aggregate functions are not allowed in the WHERE"):
            engine.sql("SELECT count(*) AS n FROM docs WHERE n > 1").to_arrow_table()


def test_alias_substitution_skips_subquery_scopes(docs_table: pa.Table) -> None:
    """Identifiers inside a WHERE subquery belong to the inner scope and are
    never substituted; only the outer bare alias reference is."""
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", docs_table)
        out = engine.sql(
            "SELECT content, page, infer(content, 'q?', BOOL) AS hit FROM docs "
            "WHERE hit['output'] AND page IN (SELECT page FROM docs WHERE page > 3) LIMIT 5"
        ).to_arrow_table()
        assert out.num_rows == 1


def test_inline_call_dot_field_access(docs_table: pa.Table) -> None:
    """Pass A: dot field access directly on an AI-function call — ``infer(c,'q', BOOL).output``
    / ``embed(c).output`` — works (DataFusion alone only takes the bracket form)."""
    stub = _RawEmbed()
    with mock_backed_by(KeywordAsk("firm"), embed=stub) as e:
        _register(e, "docs", docs_table)
        out = e.sql(
            "SELECT infer(content, 'q?', BOOL).output AS hit, embed(content).output AS v FROM docs"
        ).to_arrow_table()
    assert out.column("hit").to_pylist() == [True, False, True, False, True, False]
    assert pa.types.is_fixed_size_list(out.schema.field("v").type)


def test_same_select_alias_dot(docs_table: pa.Table) -> None:
    """Pass B: a same-SELECT alias for an AI struct, then dot into its fields — the
    DuckDB convenience ``SELECT infer(c,'q', BOOL) AS hit, hit.output, hit.confidence``. The
    fields map correctly (output→bool, confidence→the score)."""
    with mock_backed_by(_UnknownAsk()) as e:  # _UnknownAsk → answer None, confidence 0.985
        _register(e, "docs", docs_table)
        out = e.sql(
            "SELECT infer(content, 'q?', BOOL) AS hit, hit.output AS o, "
            "hit.confidence AS c FROM docs"
        ).to_arrow_table()
    assert out.schema.names == ["hit", "o", "c"]
    assert pa.types.is_struct(out.schema.field("hit").type)
    assert out.column("o").to_pylist() == [None] * docs_table.num_rows
    assert out.column("c").to_pylist() == [pytest.approx(0.985)] * docs_table.num_rows


def test_same_select_alias_dot_embed(docs_table: pa.Table) -> None:
    stub = _RawEmbed()
    with mock_backed_by(KeywordAsk(), embed=stub) as e:
        _register(e, "docs", docs_table)
        out = e.sql(
            "SELECT embed(content) AS emb, emb.output AS v, emb.model AS m FROM docs"
        ).to_arrow_table()
    assert out.num_rows == docs_table.num_rows  # else the all() below is vacuous on 0 rows
    assert pa.types.is_fixed_size_list(out.schema.field("v").type)
    assert all(m is not None for m in out.column("m").to_pylist())


def test_dot_does_not_hijack_a_real_struct_column() -> None:
    """Safety: ``col.field`` on a REAL struct column stays stock compound-identifier
    resolution — Pass B is failure-driven, so it never rewrites a name the binder resolves."""
    rows = pa.table({"hit": [{"output": True}, {"output": False}]})  # noqa: F841 — in scope
    with mock_backed_by(KeywordAsk()) as e:
        out = e.sql("SELECT hit.output AS o FROM rows").to_arrow_table()
    assert out.column("o").to_pylist() == [True, False]


def test_lateral_alias_scope_excludes_group_by_having(docs_table: pa.Table) -> None:
    """The binder extension frame covers SELECT items and WHERE; ``GROUP BY`` / ``HAVING``
    are left to DataFusion's own alias resolution. An alias-only ``HAVING hit.output``
    (no shadowing column) must retain stock HAVING handling instead of applying the extension frame
    throughout the whole SELECT."""
    with mock_backed_by(KeywordAsk("firm")) as engine:
        _register(engine, "docs", docs_table)
        out = engine.sql(
            "SELECT infer(content, 'q?', BOOL) AS hit, count(*) AS n "
            "FROM docs GROUP BY content, hit HAVING hit.output"
        ).to_arrow_table()
    assert out.num_rows == 3


def test_unnest_with_infer_classifies_per_page_not_per_block() -> None:
    """``SELECT unnest(blocks), infer(content,…, BOOL)``: the planner computes
    select-list expressions in a projection BELOW the UnnestExec (per input
    row), so the model runs once per PAGE and the unnest replicates the
    verdict across that page's block rows. Pins DataFusion's unnest planning
    — an upgrade that moved evaluation above the unnest would surface here."""
    docs = pa.table(  # noqa: F841 — captured by name
        {
            "content": ["a firm", "nope", "the firm"],
            "blocks": [
                [{"kind": "text"}, {"kind": "table"}],
                [{"kind": "text"}, {"kind": "text"}, {"kind": "text"}],
                [{"kind": "text"}, {"kind": "table"}, {"kind": "text"}, {"kind": "text"}],
            ],
        }
    )
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        out = engine.sql(
            "SELECT unnest(blocks) AS block, infer(content, 'q?', BOOL) AS hit FROM docs"
        ).to_arrow_table()
        assert out.num_rows == 9
        assert _outputs(out.column("hit")) == [True] * 2 + [False] * 3 + [True] * 4
        assert ask.rows_classified == 3, "infer must run per page, not per exploded block"


def test_read_documents_accepts_pathlike() -> None:
    from pathlib import Path

    with (
        mock_backed_by(KeywordAsk()) as engine,
        pytest.warns(RuntimeWarning, match="matched no files"),
    ):
        result = engine.read_documents(Path("nonexistent") / "*.pdf")
        assert result.to_arrow_table().num_rows == 0


def test_engine_repr_shows_mode_and_state() -> None:
    with mock_backed_by(KeywordAsk()) as engine:
        assert repr(engine) == "<chowder.Engine local · running>"
    assert repr(engine) == "<chowder.Engine local · closed>"


def test_infer_accepts_a_question_column(docs_table: pa.Table) -> None:
    """Both UDF args are plain Utf8 — a per-row question column works
    everywhere a literal does, including under the AI operator in WHERE."""
    ask = KeywordAsk("firm")
    with mock_backed_by(ask) as engine:
        _register(engine, "docs", docs_table)
        result = engine.sql(
            "WITH withq AS (SELECT content, 'mentions firm?' AS q FROM docs) "
            "SELECT content FROM withq WHERE infer(content, q, BOOL)['output'] LIMIT 2"
        )
        assert _has_ai_op(result.explain())
        assert result.to_arrow_table().num_rows == 2


def test_infer_question_matrix_via_cross_join() -> None:
    """The question-matrix pattern: CROSS JOIN questions × documents, one
    infer(content, question, BOOL) per pair — per-row questions are first-class."""
    docs = pa.table({"content": ["alpha beta", "gamma delta"]})  # noqa: F841
    questions = pa.table({"question": ["alpha?", "gamma?"]})  # noqa: F841

    class PairAsk:
        def batch(self, items: Iterable[tuple[str, str]]) -> list[BooleanResult]:
            return [_result(q.rstrip("?") in (d or "")) for (q, d) in items]

        @property
        def provenance(self) -> ModelProvenance:
            return _STUB_PROV

    with mock_backed_by(PairAsk()) as engine:
        out = engine.sql(
            "SELECT content, question, infer(content, question, BOOL) AS ans "
            "FROM docs CROSS JOIN questions ORDER BY content, question"
        ).to_arrow_table()
        assert out.num_rows == 4
        assert _outputs(out.column("ans")) == [True, False, False, True]


def test_select_from_bare_path_plans_like_read_documents() -> None:
    """``SELECT * FROM '<glob>'`` resolves a bare path/glob table reference to the SAME
    streaming ``read_documents`` provider — via DataFusion's catalog ``SchemaProvider`` hook,
    not a SQL rewrite — so it produces an IDENTICAL physical plan (the ``PyGenExec`` scan),
    with no parsing at plan time. Both quote styles parse to the same table reference, so both
    route through the resolver."""
    glob = "/tmp/chowder-schemaprovider-test/*.pdf"  # need not exist: plan-only, no glob walk
    with mock_backed_by(KeywordAsk()) as engine:
        fn_plan = engine.sql(f"SELECT * FROM read_documents('{glob}')").explain()
        single_quoted = engine.sql(f"SELECT * FROM '{glob}'").explain()
        double_quoted = engine.sql(f'SELECT * FROM "{glob}"').explain()
    assert "PyGenExec" in fn_plan
    assert single_quoted == fn_plan
    assert double_quoted == fn_plan


def test_select_from_bare_unknown_name_still_errors() -> None:
    """A non-path bare name is NOT hijacked by the path resolver (the heuristic only fires for
    path/glob-shaped names) — it still errors as a missing table."""
    with (
        chowder.Engine() as engine,
        pytest.raises(Exception, match="not_a_real_table"),
    ):
        engine.sql("SELECT * FROM not_a_real_table")


def test_select_from_bare_extensionless_path_errors_with_guidance(tmp_path) -> None:
    """A bare path/glob with NO extension is ambiguous (the folder may hold documents, images,
    videos, or audio, each a different schema) — the engine refuses to silently guess ``documents``
    and instead errors with guidance toward the explicit source functions. A bare path WITH an
    extension (or an explicit function) still resolves."""
    (tmp_path / "a.mp4").write_bytes(b"x")  # a media file, so the doc default would be misleading
    with chowder.Engine() as engine, pytest.raises(Exception, match="can't infer a source kind"):
        engine.sql(f"SELECT * FROM '{tmp_path}'").to_arrow_table()


def test_bare_path_defers_to_registered_table() -> None:
    """Registered tables win: an in-scope frame registered under a name resolves from the
    inner schema, never the glob resolver (precedence preserved)."""
    orders = pa.table({"id": [1, 2]})  # noqa: F841 — auto-captured by name from this frame
    with mock_backed_by(KeywordAsk()) as engine:
        out = engine.sql("SELECT * FROM orders ORDER BY id").to_arrow_table()
        assert out.column("id").to_pylist() == [1, 2]


class _InvertedLatencyAsk:
    """Every row matches, but EARLIER rows resolve SLOWER (sleep ∝ reverse index) — so verdict
    completion can differ from input order within a conveyor window; the delays do not
    impose an exact scheduling order. The reorder-buffer guard."""

    def __init__(self, n: int) -> None:
        self.n = n

    def batch(self, items: Iterable[tuple[str, str]]) -> list[BooleanResult]:
        import time

        out = []
        for _q, d in items:
            i = int((d or "0").rsplit(" ", 1)[-1])
            time.sleep((self.n - i) * 0.01)  # doc 0 slowest, doc n-1 fastest
            out.append(_result(True))
        return out

    @property
    def provenance(self) -> ModelProvenance:
        return _STUB_PROV


def test_ai_filter_emits_matches_in_input_order_under_concurrency() -> None:
    """H3 regression: AiFilterExec declares `maintains_input_order=true`, and EnforceSorting
    trusts the PRE-rewrite FilterExec's identical claim BEFORE AiFilterRule swaps the conveyor in
    — eliding a sort the plan then never re-applies. So the conveyor must genuinely emit matches
    in INPUT order even though verdicts resolve in COMPLETION order (W concurrent, varying
    latency). Inverted per-row latency makes completion order ≈ reverse input order within each
    window; pre-fix (completion-order emission) this failed — silently misordered rows."""
    n = 24
    table = pa.table(
        {
            "content": [f"doc {i}" for i in range(n)],
            "page": list(range(n)),
        }
    )
    with mock_backed_by(ask=_InvertedLatencyAsk(n)) as engine:
        _register(engine, "ordered_docs", table)
        query = "SELECT page FROM ordered_docs WHERE infer(content, 'q?', BOOL)['output']"
        plan = engine._session.physical_plan_string(query)
        assert "AiFilterExec" in plan, f"conveyor did not plan:\n{plan}"
        pages = engine.sql(query).to_arrow_table().column("page").to_pylist()
    assert pages == list(range(n)), f"matches emitted out of input order: {pages}"


class _SlowHeadMixedAsk:
    """Row zero is delayed (a slow miss), encouraging late completion; the rest resolve instantly
    with a fixed hit/miss script —
    the shape that separates completion-order from input-order spend accounting."""

    def __init__(self, verdicts: dict[int, bool], slow_row: int = 0, delay: float = 0.6) -> None:
        self.verdicts = verdicts
        self.slow_row = slow_row
        self.delay = delay
        self.rows_classified = 0

    def batch(self, items: Iterable[tuple[str, str]]) -> list[BooleanResult]:
        import time

        out = []
        for _q, d in items:
            i = int((d or "0").rsplit(" ", 1)[-1])
            self.rows_classified += 1
            if i == self.slow_row:
                time.sleep(self.delay)
            out.append(_result(self.verdicts.get(i, True)))
        return out

    @property
    def provenance(self) -> ModelProvenance:
        return _STUB_PROV


def test_ai_filter_known_matches_stop_the_feed_before_they_emit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The zero-waste guard for the reorder buffer's `matched_known` term. LIMIT-1 economics tests
    run the conveyor serially, so deleting the term
    passes them while re-introducing over-spend at fetch>1). fetch=2, W=4, head row 0 = a SLOW
    miss; rows 1 and 3 are fast hits, row 2 a fast miss. With the term, the 2nd known hit zeroes
    the feed cap while row 0 is still in flight — exactly rows 0..3 are ever classified. Without
    it, `emitted` stays 0 behind the head gap and the feed keeps refilling past the quota."""
    monkeypatch.setenv("CHOWDER_AI_CONVEYOR_WINDOW", "4")
    n = 12
    table = pa.table({"content": [f"doc {i}" for i in range(n)], "page": list(range(n))})
    ask = _SlowHeadMixedAsk({0: False, 1: True, 2: False, 3: True})
    with mock_backed_by(ask=ask) as engine:
        _register(engine, "spend_docs", table)
        out = (
            engine.sql(
                "SELECT page FROM spend_docs WHERE infer(content, 'q?', BOOL)['output'] LIMIT 2"
            )
            .to_arrow_table()
            .column("page")
            .to_pylist()
        )
    assert out == [1, 3], "the first two matches IN INPUT ORDER"
    assert ask.rows_classified == 4, (
        f"exactly rows 0..3 classified (the 2nd RESOLVED hit must stop the feed while the head "
        f"straggler is still in flight); got {ask.rows_classified}"
    )


class _GatedHeadAsk:
    """Row 0 BLOCKS on an event; every other row resolves instantly as a hit — the head-of-line
    straggler that exposes unbounded reorder-buffer growth."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.rows_classified = 0

    def batch(self, items: Iterable[tuple[str, str]]) -> list[BooleanResult]:
        out = []
        for _q, d in items:
            i = int((d or "0").rsplit(" ", 1)[-1])
            self.rows_classified += 1
            if i == 0:
                self.release.wait(20.0)
            out.append(_result(True))
        return out

    @property
    def provenance(self) -> ModelProvenance:
        return _STUB_PROV


def test_ai_filter_reorder_buffer_is_bounded_behind_a_straggler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reorder-buffer backpressure: with no limit and a
    blocked head row, fast siblings park behind the gap — pre-cap, `resolved` grew with the input
    (each parked hit pinning its survivor batch: the never-materialize-the-corpus invariant).
    The feed must stop at `next_emit + CHOWDER_AI_FILTER_BUFFER`; releasing the head drains
    everything in input order."""
    monkeypatch.setenv("CHOWDER_AI_CONVEYOR_WINDOW", "4")
    monkeypatch.setenv("CHOWDER_AI_FILTER_BUFFER", "6")
    n = 40
    table = pa.table({"content": [f"doc {i}" for i in range(n)], "page": list(range(n))})
    ask = _GatedHeadAsk()
    with mock_backed_by(ask=ask) as engine:
        _register(engine, "straggler_docs", table)
        result: dict[str, object] = {}

        def _consume() -> None:
            result["pages"] = (
                engine.sql(
                    "SELECT page FROM straggler_docs WHERE infer(content, 'q?', BOOL)['output']"
                )
                .to_arrow_table()
                .column("page")
                .to_pylist()
            )

        t = threading.Thread(target=_consume, daemon=True)
        t.start()
        # Wait for the feed to quiesce while the head is blocked. Two-phase, to exclude the known
        # zero-start false positive; stable samples remain
        # a timing heuristic rather than proof of quiescence (a single equal-pair check broke at
        # classified=0
        # during engine startup, passing vacuously on any build — caught by the un-capped probe):
        # first wait for classification to BEGIN, then require the count stable for 5 beats.
        import time

        deadline = time.monotonic() + 15.0
        while ask.rows_classified == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ask.rows_classified > 0, "classification never started"
        stable, last = 0, -1
        while stable < 5 and time.monotonic() < deadline:
            cur = ask.rows_classified
            stable = stable + 1 if cur == last else 0
            last = cur
            time.sleep(0.1)
        assert stable >= 5, "feed never quiesced while the head was blocked"
        assert ask.rows_classified <= 6, (
            f"feed ran {ask.rows_classified} rows ahead of a blocked head — the reorder buffer "
            f"must stop at the CHOWDER_AI_FILTER_BUFFER ceiling (6)"
        )
        ask.release.set()
        t.join(20.0)
        assert not t.is_alive(), "query wedged after releasing the head straggler"
    assert result["pages"] == list(range(n)), "all rows, in input order, after release"
