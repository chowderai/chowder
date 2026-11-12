"""Whole-source ownership on the existing single document DAG, without model downloads."""

from __future__ import annotations

import contextlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

import pytest
from chowder import _native
from chowder._cancel import (
    QueryCancelledError,
    QueryCancelToken,
    bind_cancel_token,
    reset_cancel_token,
)
from chowder.pdf.stages.reduce import ReducerStage
from chowder.pdf.types import PageResult
from chowder.pipeline import (
    ConcurrentMapStage,
    ErrorEnvelope,
    Pipeline,
    RowBudget,
    Stage,
    WorkUnit,
)


def _source(i, *, total=1):
    return WorkUnit(payload=PageResult(), parent_id=f"doc-{i}", total_in_parent=total)


def _payloads(run):
    """Do not retain internal ownership carriers, matching DrivePipeline's Arrow boundary."""
    while True:
        try:
            payload = next(run).payload
        except StopIteration:
            return
        yield payload


class _Admitted(Stage):
    """Records each source carrier entering the DAG: only an admitted source gets this far. The
    feed reads its listing one descriptor ahead of a free slot, so the listing cannot show this."""

    def __init__(self):
        self.entered = []

    def run(self, stream):
        for item in stream:
            self.entered.append(item.parent_id if item.parent_id != "pdf" else item.payload)
            yield item


def _run(feed, stages):
    token = QueryCancelToken()
    scope = bind_cancel_token(token)
    try:
        return _native.run_pipeline(Pipeline.linear(stages), feed), token
    finally:
        reset_cancel_token(scope)


def _assert_retired(feed):
    deadline = time.monotonic() + 1
    while feed.active_sources and time.monotonic() < deadline:
        threading.Event().wait(0.001)
    assert feed.active_sources == 0, "a retired pipeline retained source ownership"


def test_source_feed_close_retires_retained_listing_without_releasing_live_carriers():
    closed = []

    def sources():
        try:
            yield _source(0)
            pytest.fail("closed listing was polled again")
        finally:
            closed.append(True)

    listing = sources()
    feed = _native.DocumentSourceFeed(listing, 1)
    carrier = next(feed)
    feed.close()
    feed.close()
    assert closed == [True], "explicit close relied on a later graveyard flush"
    assert feed.active_sources == 1, "closing admission released a live source's ownership"
    assert list(feed) == []
    del carrier
    _assert_retired(feed)


def test_source_feed_does_not_retry_a_failed_listing_close():
    class Listing:
        closes = 0

        def __iter__(self):
            return self

        def __next__(self):
            return _source(0)

        def close(self):
            self.closes += 1
            raise RuntimeError("listing close failed")

    listing = Listing()
    feed = _native.DocumentSourceFeed(listing, 1)
    with pytest.raises(RuntimeError, match="listing close failed"):
        feed.close()
    feed.close()
    assert list(feed) == []
    assert listing.closes == 1


def test_pipeline_close_retires_buffered_sources_and_a_retained_listing():
    closed = threading.Event()

    def sources():
        try:
            for i in range(100):
                yield _source(i)
        finally:
            closed.set()

    listing = sources()
    feed = _native.DocumentSourceFeed(listing, 2)
    run, token = _run(feed, [ReducerStage()])
    try:
        assert next(run).payload.page_count == 1
        run.close()
        assert closed.wait(2), "closing the run did not close its retained source listing"
        _assert_retired(feed)
        # The feeder may report cooperative cancellation before it retires. Preserve that
        # terminal signal rather than hiding errors on close; neither outcome may yield a row.
        with pytest.raises((StopIteration, QueryCancelledError)):
            next(run)
    finally:
        token.cancel()
        run.close()
        feed.close()


def test_result_ownership_keeps_source_slot_until_the_carrier_retires():
    original = [_source(i) for i in range(3)]
    admitted = _Admitted()
    feed = _native.DocumentSourceFeed(iter(original), 1)
    run, token = _run(feed, [admitted, ReducerStage()])
    pool = ThreadPoolExecutor(max_workers=1)
    first = None
    try:
        first = next(run)
        assert first.payload.doc_id == "doc-0"
        second = pool.submit(lambda: next(run).payload)
        with pytest.raises(FutureTimeout):
            second.result(timeout=0.05)
        assert admitted.entered == ["doc-0"], "retained result ownership released its source slot"
        assert all("_chowder_source_work" not in unit.metadata for unit in original)
        first = None
        assert second.result(timeout=3).doc_id == "doc-1"
        assert [env.doc_id for env in _payloads(run)] == ["doc-2"]
        _assert_retired(feed)
    finally:
        first = None
        token.cancel()
        pool.shutdown(wait=True)
        run.close()


@pytest.mark.parametrize("width", [1, 2, 4])
def test_missing_page_finalizes_at_source_retirement_not_global_eof(width):
    # Each source declares two pages but supplies only the first. The old reducer's global EOF
    # backfill cannot release a W-bound feeder; the source-retirement fence must do it instead.
    feed = _native.DocumentSourceFeed((_source(i, total=2) for i in range(9)), width)
    run, token = _run(feed, [ReducerStage()])
    pool = ThreadPoolExecutor(max_workers=1)
    result = pool.submit(lambda: list(_payloads(run)))
    try:
        envelopes = result.result(timeout=3)
        assert {env.doc_id for env in envelopes} == {f"doc-{i}" for i in range(9)}
        assert all(env.page_count == 2 and env.incomplete for env in envelopes)
        assert all(env.pages[1].route == "FAILED" for env in envelopes)
        _assert_retired(feed)
    finally:
        token.cancel()
        pool.shutdown(wait=True)
        run.close()


def test_fast_source_replenishes_while_another_source_is_still_processing():
    release = threading.Event()
    entered = threading.Event()
    third_admitted = threading.Event()

    class Map(ConcurrentMapStage):
        _concurrency = 4
        _ordered = False

        def _process_one(self, item):
            if item.parent_id == "doc-2":
                third_admitted.set()
            if item.parent_id == "doc-0":
                entered.set()
                assert release.wait(3)
            return item

    feed = _native.DocumentSourceFeed((_source(i) for i in range(5)), 2)
    run, token = _run(feed, [Map(), ReducerStage()])
    pool = ThreadPoolExecutor(max_workers=1)
    first = pool.submit(lambda: next(run).payload)
    try:
        assert entered.wait(3)
        assert first.result(timeout=1).doc_id == "doc-1"
        assert third_admitted.wait(1), "a finished source waited for its slow sibling"
        release.set()
        assert {env.doc_id for env in _payloads(run)} == {"doc-0", "doc-2", "doc-3", "doc-4"}
        _assert_retired(feed)
    finally:
        release.set()
        token.cancel()
        pool.shutdown(wait=True)
        run.close()


def test_a_source_with_no_reducer_output_does_not_leak_admission():
    # A zero-page decompose consumes its input without emitting any page. There is no reducer
    # state to finalize, so an unobserved processing token can return its credit directly.
    class Drop(Stage):
        def run(self, stream):
            for unit in stream:
                if unit.parent_id == "doc-0":
                    del unit
                    continue
                yield unit
                del unit

    feed = _native.DocumentSourceFeed((_source(i) for i in range(3)), 1)
    run, token = _run(feed, [Drop(), ReducerStage()])
    pool = ThreadPoolExecutor(max_workers=1)
    result = pool.submit(lambda: list(_payloads(run)))
    try:
        assert [env.doc_id for env in result.result(timeout=3)] == ["doc-1", "doc-2"]
        _assert_retired(feed)
    finally:
        token.cancel()
        pool.shutdown(wait=True)
        run.close()


class _FailingTable(ConcurrentMapStage):
    """TableStage's shape: a nested stage whose model call fails and becomes an envelope."""

    def _process_one(self, item):
        try:
            raise RuntimeError("tatr: run: CUBLAS failure 3: the resource allocation failed")
        except RuntimeError as exc:
            return ErrorEnvelope(item=item, exception=exc, stage_name="TableStage")


class _Assembly(ConcurrentMapStage):
    """AssemblyStage's shape: it runs the nested table stage and keeps its output in a local."""

    _concurrency = 2

    def __init__(self):
        self._table = _FailingTable()
        self.failed_tables = 0

    def _process_one(self, item):
        crop = WorkUnit(payload=None, parent_id="assembly")
        outputs = list(self._table.run([crop]))
        first = outputs[0]
        if isinstance(first, ErrorEnvelope):
            self.failed_tables += 1
        return item


def test_a_failed_nested_table_does_not_keep_its_page_holding_the_source_credit():
    # A failed table's traceback linked its frame to the assembly call holding the envelope,
    # a cycle through the native envelope that nothing frees: each failure kept its page carrier,
    # and so its source credit, alive. With one credit the second document was never admitted.
    assembly = _Assembly()
    feed = _native.DocumentSourceFeed((_source(i) for i in range(4)), 1)
    run, token = _run(feed, [assembly, ReducerStage()])
    pool = ThreadPoolExecutor(max_workers=1)
    result = pool.submit(lambda: [env.doc_id for env in _payloads(run)])
    try:
        assert result.result(timeout=5) == ["doc-0", "doc-1", "doc-2", "doc-3"]
        assert assembly.failed_tables == 4
        _assert_retired(feed)
    finally:
        token.cancel()
        pool.shutdown(wait=False)
        run.close()
        feed.close()


@pytest.fixture
def model_free_document_stages(monkeypatch):
    from chowder.pdf import _pdfium
    from chowder.pdf.stages import DecomposeStage, EmptyPageStage
    from chowder.pdf.stages import decompose as decompose_mod

    # Keep the actual native decompose, page carrier, empty-page and reducer implementations;
    # replace only the PDF parser calls. These tests need no PDFium/model artifact download.
    monkeypatch.setattr(_pdfium, "page_count", lambda data: None if data == b"bad" else int(data))
    monkeypatch.setattr(decompose_mod, "_shard_pages", lambda: 2)
    monkeypatch.setattr(decompose_mod, "EXPLODE_CHUNK_PAGES", 2)
    monkeypatch.setattr(
        decompose_mod, "_extract_chunk_locked", lambda data, start, end: [b"page"] * (end - start)
    )
    return [DecomposeStage(), EmptyPageStage(), ReducerStage()]


def test_native_zero_corrupt_and_multishard_sources_share_one_window(model_free_document_stages):
    original = [WorkUnit(payload=data, parent_id="pdf") for data in (b"0", b"bad", b"5", b"1")]
    admitted = _Admitted()
    feed = _native.DocumentSourceFeed(iter(original), 1)
    run, token = _run(feed, [admitted, *model_free_document_stages])
    pool = ThreadPoolExecutor(max_workers=1)
    failure = pool.submit(lambda: isinstance(next(run), ErrorEnvelope))
    try:
        assert failure.result(timeout=3), "the zero-page source did not release its credit"
        first = pool.submit(lambda: next(run).payload).result(timeout=3)
        assert first.source_unit_id == original[2].unit_id
        assert first.page_offset == 0 and first.page_count == 2
        assert admitted.entered == [b"0", b"bad", b"5"], (
            "the first shard prematurely released the whole source"
        )
        rest = list(_payloads(run))
        assert [env.page_count for env in rest] == [2, 1, 1]
        assert [env.page_offset for env in rest] == [2, 4, 0]
        assert not any(env.incomplete for env in [first, *rest])
        _assert_retired(feed)
    finally:
        token.cancel()
        pool.shutdown(wait=True)
        run.close()


def test_truncated_source_retires_after_its_selected_shards(model_free_document_stages):
    units = [
        WorkUnit(payload=b"5", parent_id="capped", metadata={"row_budget": RowBudget(3)}),
        WorkUnit(payload=b"1", parent_id="complete"),
    ]
    feed = _native.DocumentSourceFeed(units, 1)
    run, token = _run(feed, model_free_document_stages)
    pool = ThreadPoolExecutor(max_workers=1)
    result = pool.submit(lambda: list(_payloads(run)))
    try:
        envelopes = result.result(timeout=3)
        assert [env.page_count for env in envelopes] == [2, 1, 1]
        assert [env.incomplete for env in envelopes] == [True, True, False]
        _assert_retired(feed)
    finally:
        token.cancel()
        pool.shutdown(wait=True)
        run.close()


@pytest.mark.parametrize("width", [1, 2, 4])
def test_existing_source_workers_can_prepare_admitted_units_without_a_second_window(width):
    from chowder.arrow._producer.shared import _parallel_source_stream

    admitted = []
    retired = []

    def sources():
        for i in range(12):
            admitted.append(i)
            yield _source(i)

    def prepare(unit):
        try:
            # The payload read/hash step can run here. Its ownership must follow the returned
            # carrier into the same document DAG, not end when this preparation worker finishes.
            yield unit
        finally:
            retired.append(unit.parent_id)

    feed = _native.DocumentSourceFeed(sources(), width)
    prepared = _parallel_source_stream(feed, prepare, window=width)
    run, token = _run(prepared, [ReducerStage()])
    pool = ThreadPoolExecutor(max_workers=1)
    result = pool.submit(lambda: list(_payloads(run)))
    try:
        assert len(result.result(timeout=3)) == 12
        assert admitted == list(range(12))
        assert len(retired) == 12
        _assert_retired(feed)
    finally:
        token.cancel()
        pool.shutdown(wait=True)
        run.close()
        prepared.close()


def test_blob_reader_integrates_one_source_window_and_client_cache(
    model_free_document_stages, monkeypatch, tmp_path
):
    import pyarrow as pa
    from chowder.arrow._producer import document
    from chowder.arrow._producer.shared import BlobSource
    from chowder.reader_config import ReaderConfig

    monkeypatch.setattr(
        document, "get_pipeline", lambda **kwargs: Pipeline.linear(model_free_document_stages)
    )
    reads = []

    def read(i):
        reads.append(i)
        return str(i + 1).encode()

    blobs = [
        BlobSource(name=f"doc-{i}.pdf", version=f"version-{i}", read=lambda i=i: read(i))
        for i in range(3)
    ]
    cold = pa.Table.from_batches(
        list(
            document.iter_document_batches_from_blobs(
                blobs, cache_dir=tmp_path, _reader_config=ReaderConfig(source_concurrency=1)
            )
        )
    )
    assert cold.num_rows == 6
    assert reads == [0, 1, 2]

    # Concurrency changes admission, never output identity. Warm versioned sources should replay
    # from the same client cache without another GET or parsing their PDF bytes again.
    warm = pa.Table.from_batches(
        list(
            document.iter_document_batches_from_blobs(
                blobs, cache_dir=tmp_path, _reader_config=ReaderConfig(source_concurrency=4)
            )
        )
    )
    assert reads == [0, 1, 2]
    ordering = [("source", "ascending"), ("page_number", "ascending")]
    expected = cold.sort_by(ordering).to_pylist()
    for row in expected:
        assert row["metadata"]["cached"] is False
        row["metadata"]["cached"] = True
    assert warm.sort_by(ordering).to_pylist() == expected


@pytest.mark.parametrize("width", [1, 2, 4])
def test_local_document_admission_bounds_hashing_through_native_processing(
    model_free_document_stages, monkeypatch, tmp_path, width
):
    from chowder.arrow._producer import document
    from chowder.reader_config import ReaderConfig

    paths = []
    for i in range(9):
        path = tmp_path / f"{i:02}.pdf"
        path.write_bytes(
            b"0" * i + b"1"
        )  # distinct digests, one page each in the model-free parser
        paths.append(path)
    entered = threading.Event()
    release = threading.Event()
    excess = threading.Event()
    calls = 0
    lock = threading.Lock()
    hashed = []
    original_hash = document._cache.sha256_of_file

    def hash_file(path):
        hashed.append(path)
        if len(hashed) > width:
            excess.set()
        return original_hash(path)

    class Held(ConcurrentMapStage):
        _concurrency = 8
        _ordered = False

        def _process_one(self, item):
            nonlocal calls
            with lock:
                calls += 1
                if calls == width:
                    entered.set()
            assert release.wait(5)
            return item

    decompose, empty, reducer = model_free_document_stages
    monkeypatch.setattr(document._cache, "sha256_of_file", hash_file)
    monkeypatch.setattr(
        document,
        "get_pipeline",
        lambda **kwargs: Pipeline.linear([decompose, Held(), empty, reducer]),
    )
    reader = document.iter_document_batches(
        str(tmp_path / "*.pdf"),
        cache_dir=tmp_path / "cache",
        _reader_config=ReaderConfig(source_concurrency=width),
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(list, reader)
        try:
            assert entered.wait(2)
            assert not excess.wait(0.05), "the cache pass read beyond live source capacity"
            assert hashed == paths[:width]
        finally:
            release.set()
        batches = result.result(timeout=4)
    assert sum(batch.num_rows for batch in batches) == len(paths)


def test_local_first_output_does_not_wait_for_a_later_source_hash(
    model_free_document_stages, monkeypatch, tmp_path
):
    from chowder.arrow._producer import document
    from chowder.reader_config import ReaderConfig

    for i in range(5):
        (tmp_path / f"{i:02}.pdf").write_bytes(b"0" * i + b"1")
    blocked = threading.Event()
    release = threading.Event()
    original_hash = document._cache.sha256_of_file

    def hash_file(path):
        if path.name == "02.pdf":
            blocked.set()
            assert release.wait(5)
        return original_hash(path)

    monkeypatch.setattr(document._cache, "sha256_of_file", hash_file)
    monkeypatch.setattr(
        document, "get_pipeline", lambda **kwargs: Pipeline.linear(model_free_document_stages)
    )
    reader = document.iter_document_batches(
        str(tmp_path / "*.pdf"),
        cache_dir=tmp_path / "cache",
        _reader_config=ReaderConfig(source_concurrency=1),
    )
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        first = pool.submit(next, reader).result(timeout=2)
        assert first.column("source").to_pylist() == [str(tmp_path / "00.pdf")]
        assert blocked.wait(2)
        release.set()
        assert first.num_rows + sum(batch.num_rows for batch in reader) == 5
    finally:
        release.set()
        pool.shutdown(wait=True)
        reader.close()


def test_local_warm_sources_bypass_models_and_occupied_parse_admission(
    model_free_document_stages, monkeypatch, tmp_path
):
    from chowder.arrow._producer import document
    from chowder.reader_config import ReaderConfig

    for i in range(3):
        (tmp_path / f"{i:02}.pdf").write_bytes(b"0" * i + b"1")
    monkeypatch.setattr(
        document, "get_pipeline", lambda **kwargs: Pipeline.linear(model_free_document_stages)
    )
    query = str(tmp_path / "*.pdf")
    cold = list(document.iter_document_batches(query, cache_dir=tmp_path / "cache"))
    assert sum(batch.num_rows for batch in cold) == 3
    monkeypatch.setattr(
        document, "get_pipeline", lambda **kwargs: pytest.fail("warm replay built models")
    )
    admission = _native.PipelineAdmission(1)
    monkeypatch.setattr(document, "_parse_sem", admission)
    held = admission.acquire()
    budget = RowBudget(0, growable=True)
    reader = document.iter_document_batches(
        query,
        cache_dir=tmp_path / "cache",
        budget=budget,
        _reader_config=ReaderConfig(source_concurrency=1),
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(list, reader)
        try:
            warm = result.result(timeout=2)
            assert budget.remaining == 0
            assert sum(batch.num_rows for batch in warm) == 3
            assert all(
                row["cached"] for batch in warm for row in batch.column("metadata").to_pylist()
            )
        finally:
            held.close()
            reader.close()


def test_local_cold_sources_keep_growable_page_budget_pacing(
    model_free_document_stages, monkeypatch, tmp_path
):
    from chowder.arrow._producer import document
    from chowder.reader_config import ReaderConfig

    (tmp_path / "00.pdf").write_bytes(b"1")
    (tmp_path / "01.pdf").write_bytes(b"01")
    monkeypatch.setattr(
        document, "get_pipeline", lambda **kwargs: Pipeline.linear(model_free_document_stages)
    )
    budget = RowBudget(1, growable=True)
    reader = document.iter_document_batches(
        str(tmp_path / "*.pdf"),
        cache_dir=tmp_path / "cache",
        budget=budget,
        _reader_config=ReaderConfig(source_concurrency=1),
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert pool.submit(next, reader).result(timeout=2).num_rows == 1
            assert budget.remaining == 0
            second = pool.submit(next, reader)
            with pytest.raises(FutureTimeout):
                second.result(timeout=0.1)
            budget.grant(1)
            assert second.result(timeout=2).num_rows == 1
            assert list(reader) == []
        finally:
            budget.grant(1)  # unblock the held test future before closing if an assertion failed
    reader.close()


def test_local_mixed_cache_limit_uses_one_budget_and_does_not_cache_a_partial_source(
    model_free_document_stages, monkeypatch, tmp_path
):
    from chowder.arrow._producer import document
    from chowder.reader_config import ReaderConfig

    warm = tmp_path / "00.pdf"
    warm.write_bytes(b"1")
    cold = tmp_path / "01.pdf"
    cold.write_bytes(b"4")
    monkeypatch.setattr(
        document, "get_pipeline", lambda **kwargs: Pipeline.linear(model_free_document_stages)
    )
    cache_dir = tmp_path / "cache"
    list(document.iter_document_batches(str(warm), cache_dir=cache_dir))
    batches = list(
        document.iter_document_batches(
            str(tmp_path / "*.pdf"),
            cache_dir=cache_dir,
            limit=3,
            _reader_config=ReaderConfig(source_concurrency=2),
        )
    )
    assert sum(batch.num_rows for batch in batches) == 3
    rows = [row for batch in batches for row in batch.to_pylist()]
    assert sum(row["metadata"]["cached"] for row in rows) == 1
    assert (
        document._cache.open_reader(document._cache.sha256_of_file(cold), cache_dir=cache_dir)
        is None
    )
    assert (
        sum(
            batch.num_rows
            for batch in document.iter_document_batches(
                str(tmp_path / "*.pdf"), cache_dir=cache_dir
            )
        )
        == 5
    )


def test_blob_document_window_replenishes_before_a_slow_get_finishes(
    model_free_document_stages, monkeypatch, tmp_path
):
    from chowder.arrow._producer import document
    from chowder.arrow._producer.shared import BlobSource
    from chowder.reader_config import ReaderConfig

    monkeypatch.setattr(
        document, "get_pipeline", lambda **kwargs: Pipeline.linear(model_free_document_stages)
    )
    held = threading.Event()
    release = threading.Event()
    replacement = threading.Event()

    def read(i):
        if i == 0:
            held.set()
            assert release.wait(5), "test did not release the slow source"
        elif i == 2:
            replacement.set()
        return b"1"

    blobs = [BlobSource(name=f"doc-{i}.pdf", read=lambda i=i: read(i)) for i in range(3)]
    reader = document.iter_document_batches_from_blobs(
        blobs, cache_dir=tmp_path, _reader_config=ReaderConfig(source_concurrency=2)
    )
    pool = ThreadPoolExecutor(max_workers=1)
    first = pool.submit(next, reader)
    try:
        assert held.wait(2)
        batch = first.result(timeout=2)
        assert batch.column("source").to_pylist() == ["doc-1.pdf"]
        assert replacement.wait(2), "completion waited for the slow sibling GET"
        release.set()
        remaining = [name for batch in reader for name in batch.column("source").to_pylist()]
        assert sorted(remaining) == ["doc-0.pdf", "doc-2.pdf"]
    finally:
        release.set()
        pool.shutdown(wait=True)
        reader.close()


@pytest.mark.parametrize("transport", ["local", "blob"])
def test_cancelled_document_worker_keeps_process_admission_until_retirement(
    model_free_document_stages, monkeypatch, tmp_path, transport
):
    from chowder.arrow._producer import document
    from chowder.arrow._producer.shared import BlobSource
    from chowder.reader_config import ReaderConfig

    entered = threading.Event()
    release = threading.Event()
    retired = threading.Event()
    calls = 0
    lock = threading.Lock()

    class HeldMap(ConcurrentMapStage):
        _concurrency = 2
        _ordered = False

        def _process_one(self, item):
            nonlocal calls
            with lock:
                calls += 1
                rank = calls
            if rank == 2:
                entered.set()
                try:
                    assert release.wait(10), "test did not release the running native worker"
                finally:
                    retired.set()
            else:
                assert entered.wait(3)
            return item

    decompose, empty, reducer = model_free_document_stages
    monkeypatch.setattr(
        document,
        "get_pipeline",
        lambda **kwargs: Pipeline.linear([decompose, HeldMap(), empty, reducer]),
    )
    sem = _native.PipelineAdmission(1)
    monkeypatch.setattr(document, "_parse_sem", sem)
    (tmp_path / "first.pdf").write_bytes(b"1")
    (tmp_path / "held.pdf").write_bytes(b"01")

    def open_reader():
        if transport == "blob":
            return document.iter_document_batches_from_blobs(
                [BlobSource.eager("first.pdf", b"1"), BlobSource.eager("held.pdf", b"01")],
                cache_dir=tmp_path / "cache",
                _reader_config=ReaderConfig(source_concurrency=2),
            )
        return document.iter_document_batches(str(tmp_path / "*.pdf"), cache_dir=tmp_path / "cache")

    reader = open_reader()
    pool = ThreadPoolExecutor(max_workers=1)
    acquired = None
    try:
        assert pool.submit(next, reader).result(timeout=3).num_rows == 1
        pool.submit(reader.close).result(timeout=2)
        assert not retired.is_set()
        acquired = sem.acquire(blocking=False)
        assert not acquired, "closing the query released admission while its worker was running"
    finally:
        release.set()
        assert retired.wait(3)
        if acquired:
            acquired.close()
        pool.shutdown(wait=True)
        reader.close()
    deadline = time.monotonic() + 2
    while sem.available != 1 and time.monotonic() < deadline:
        threading.Event().wait(0.005)
    assert sem.available == 1, "retired workers retained process admission"
    assert sum(batch.num_rows for batch in open_reader()) == 2


# A carrier kept alive past its work (a reference cycle through its frame or metadata) used to keep
# its source's slot for the life of the process. Each test below leaks every carrier deliberately
# and proves the slot still returns, through each way a source can end.

_LEAKED: list[object] = []


@pytest.fixture
def leaked():
    _LEAKED.clear()
    yield _LEAKED
    _LEAKED.clear()


class _Leak(Stage):
    """Keeps every carrier it passes alive, as a reference cycle would."""

    def run(self, stream):
        for item in stream:
            _LEAKED.append(item)
            yield item


def _drain_with_leaks(feed, stages, *, timeout=5):
    run, token = _run(feed, stages)
    pool = ThreadPoolExecutor(max_workers=1)
    result = pool.submit(lambda: list(_consumed(run)))
    try:
        return result.result(timeout=timeout)
    except FutureTimeout:
        raise TimeoutError(f"the run stalled for {timeout}s with every carrier leaked") from None
    finally:
        token.cancel()
        # Let the worker leave `next(run)` before closing the run it is still iterating.
        with contextlib.suppress(BaseException):
            result.result(timeout=5)
        pool.shutdown(wait=False)
        if result.done():
            run.close()


def _consumed(run):
    """Consume each output before asking for the next, as DrivePipeline does once it has queued
    an output's batches, and yield only its type."""
    while True:
        try:
            item = next(run)
        except StopIteration:
            return
        kind = type(item).__name__
        del item
        yield kind


@pytest.mark.parametrize(
    ("payloads", "outputs"),
    [
        pytest.param([b"1", b"1", b"1"], ["WorkUnit"] * 3, id="single-shard"),
        pytest.param([b"5", b"1"], ["WorkUnit"] * 4, id="multi-shard"),
        pytest.param([b"0", b"1"], ["WorkUnit"], id="zero-page"),
        pytest.param([b"bad", b"1"], ["ErrorEnvelope", "WorkUnit"], id="unopened"),
    ],
)
def test_a_leaked_carrier_returns_its_slot_when_the_source_output_is_consumed(
    model_free_document_stages, leaked, payloads, outputs
):
    decompose, empty, reducer = model_free_document_stages
    feed = _native.DocumentSourceFeed(
        [WorkUnit(payload=data, parent_id="pdf") for data in payloads], 1
    )
    assert _drain_with_leaks(feed, [_Leak(), decompose, empty, reducer]) == outputs
    assert leaked, "the test must keep carriers alive"
    _assert_retired(feed)
    feed.close()


def test_a_leaked_carrier_of_a_limit_truncated_source_returns_its_slot(
    model_free_document_stages, leaked
):
    decompose, empty, reducer = model_free_document_stages
    units = [
        WorkUnit(payload=b"5", parent_id="capped", metadata={"row_budget": RowBudget(3)}),
        WorkUnit(payload=b"1", parent_id="complete"),
    ]
    feed = _native.DocumentSourceFeed(units, 1)
    assert _drain_with_leaks(feed, [_Leak(), decompose, empty, reducer]) == ["WorkUnit"] * 3
    assert leaked
    _assert_retired(feed)
    feed.close()


def test_a_leaked_carrier_of_a_spent_budget_source_returns_its_slot(
    model_free_document_stages, leaked
):
    decompose, empty, reducer = model_free_document_stages
    spent = RowBudget(1)
    spent.take(1)
    units = [
        WorkUnit(payload=b"1", parent_id="spent", metadata={"row_budget": spent}),
        WorkUnit(payload=b"1", parent_id="complete"),
    ]
    feed = _native.DocumentSourceFeed(units, 1)
    assert _drain_with_leaks(feed, [_Leak(), decompose, empty, reducer]) == ["WorkUnit"]
    assert leaked
    _assert_retired(feed)
    feed.close()


def test_a_leaked_carrier_with_a_missing_page_returns_its_slot_at_end_of_stream(leaked):
    # A leaked carrier is indistinguishable from a page still in flight, so its source cannot
    # retire early; end of stream finalizes it, and consuming that output returns the slot. The
    # feed reads its next descriptor before taking a slot, so with the only slot held the stream
    # still ends.
    sources = [_source(0), _source(1), _source(2, total=2)]
    feed = _native.DocumentSourceFeed(iter(sources), 1)
    assert _drain_with_leaks(feed, [_Leak(), ReducerStage()]) == ["WorkUnit"] * 3
    assert leaked
    _assert_retired(feed)
    feed.close()


class _LeakingFeed:
    """A document feed that keeps every admitted source carrier alive."""

    def __init__(self, feed):
        self._feed = feed

    @staticmethod
    def wrap(original):
        return lambda sources, width: _LeakingFeed(original(sources, width))

    def __iter__(self):
        return self

    def __next__(self):
        unit = next(self._feed)
        _LEAKED.append(unit)
        return unit

    def close(self):
        self._feed.close()


def _leak_prepared_sources(monkeypatch, document):
    """Keep every source the blob reader admits alive, whatever path it then takes."""
    original_stream = document._parallel_source_stream

    def leaking_stream(sources, prepare, **kwargs):
        def leaking_prepare(unit):
            _LEAKED.append(unit)
            yield from prepare(unit)

        return original_stream(sources, leaking_prepare, **kwargs)

    monkeypatch.setattr(document, "_parallel_source_stream", leaking_stream)


def _read_or_fail(read, *, timeout=10):
    """Run ``read`` on a daemon thread under its own cancel token. A stall fails the test with a
    TimeoutError instead of hanging it: cancelling the token unblocks the waiting admission."""
    token = QueryCancelToken()
    outcome = {}

    def work():
        scope = bind_cancel_token(token)
        try:
            outcome["value"] = read()
        except BaseException as error:
            outcome["error"] = error
        finally:
            reset_cancel_token(scope)

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        token.cancel()
        worker.join(5)
        raise TimeoutError(f"the reader stalled for {timeout}s with every carrier leaked")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def test_a_leaked_carrier_does_not_stall_the_blob_reader_parse_or_cache_paths(
    model_free_document_stages, monkeypatch, tmp_path, leaked
):
    import pyarrow as pa
    from chowder.arrow._producer import document
    from chowder.arrow._producer.shared import BlobSource
    from chowder.reader_config import ReaderConfig

    decompose, empty, reducer = model_free_document_stages
    monkeypatch.setattr(
        document,
        "get_pipeline",
        lambda **kwargs: Pipeline.linear([_Leak(), decompose, empty, reducer]),
    )
    _leak_prepared_sources(monkeypatch, document)
    payloads = [b"5", b"bad", b"0", b"1"]
    blobs = [
        BlobSource(name=f"doc-{i}.pdf", version=f"version-{i}", read=lambda data=data: data)
        for i, data in enumerate(payloads)
    ]

    def read_all():
        return _read_or_fail(
            lambda: pa.Table.from_batches(
                list(
                    document.iter_document_batches_from_blobs(
                        blobs, cache_dir=tmp_path, _reader_config=ReaderConfig(source_concurrency=1)
                    )
                )
            )
        )

    cold = read_all()  # parse path, an unopened document and a zero-page source
    assert cold.num_rows == 5 + 1 + 1
    warm = read_all()  # cache hits and the uncached failure, again with every carrier leaked
    assert warm.num_rows == cold.num_rows
    assert leaked


def test_a_leaked_carrier_does_not_stall_the_local_parse_or_cache_paths(
    model_free_document_stages, monkeypatch, tmp_path, leaked
):
    from chowder.arrow._producer import document
    from chowder.reader_config import ReaderConfig

    decompose, empty, reducer = model_free_document_stages
    monkeypatch.setattr(
        document,
        "get_pipeline",
        lambda **kwargs: Pipeline.linear([_Leak(), decompose, empty, reducer]),
    )

    monkeypatch.setattr(
        document, "DocumentSourceFeed", _LeakingFeed.wrap(document.DocumentSourceFeed)
    )
    for i in range(4):
        (tmp_path / f"{i:02}.pdf").write_bytes(b"0" * i + b"1")

    def read_all():
        return _read_or_fail(
            lambda: sum(
                batch.num_rows
                for batch in document.iter_document_batches(
                    str(tmp_path / "*.pdf"),
                    cache_dir=tmp_path / "cache",
                    _reader_config=ReaderConfig(source_concurrency=1),
                )
            )
        )

    assert read_all() == 4  # parse path
    assert read_all() == 4  # cache hits
    assert leaked


def test_a_leaked_carrier_of_a_skipped_local_source_returns_its_slot(
    model_free_document_stages, monkeypatch, tmp_path, leaked
):
    # The cache pass hashed the file, then it grew past the size cap before the parse read it:
    # ParseUnitFeed skips it, so the producer itself must return its slot.
    from chowder.arrow._producer import document
    from chowder.reader_config import ReaderConfig

    decompose, empty, reducer = model_free_document_stages
    monkeypatch.setattr(
        document, "get_pipeline", lambda **kwargs: Pipeline.linear([decompose, empty, reducer])
    )
    monkeypatch.setattr(document, "_max_file_bytes", lambda: 8)
    original_hash = document._cache.sha256_of_file
    growing = tmp_path / "00.pdf"

    def hash_then_grow(path):
        digest = original_hash(path)
        if path == growing:
            path.write_bytes(b"1" * 9)
        return digest

    monkeypatch.setattr(document._cache, "sha256_of_file", hash_then_grow)
    monkeypatch.setattr(
        document, "DocumentSourceFeed", _LeakingFeed.wrap(document.DocumentSourceFeed)
    )
    growing.write_bytes(b"1")
    (tmp_path / "01.pdf").write_bytes(b"01")

    rows = _read_or_fail(
        lambda: sum(
            batch.num_rows
            for batch in document.iter_document_batches(
                str(tmp_path / "*.pdf"),
                cache_dir=tmp_path / "cache",
                _reader_config=ReaderConfig(source_concurrency=1),
            )
        )
    )
    assert rows == 1
    assert leaked


def test_a_leaked_carrier_of_a_demanded_source_that_never_arrives_returns_its_slot(
    model_free_document_stages, monkeypatch, tmp_path, leaked
):
    import pyarrow as pa
    from chowder.arrow._producer import document
    from chowder.arrow._producer.shared import BlobSource, DemandedSource
    from chowder.reader_config import ReaderConfig

    monkeypatch.setattr(
        document, "get_pipeline", lambda **kwargs: Pipeline.linear(model_free_document_stages)
    )
    _leak_prepared_sources(monkeypatch, document)
    blobs = [
        DemandedSource(lambda: None),  # the sender's stream ended before this grant
        BlobSource(name="doc.pdf", version=None, read=lambda: b"1"),
    ]
    table = _read_or_fail(
        lambda: pa.Table.from_batches(
            list(
                document.iter_document_batches_from_blobs(
                    blobs, cache_dir=tmp_path, _reader_config=ReaderConfig(source_concurrency=1)
                )
            )
        )
    )
    assert table.num_rows == 1
    assert leaked
