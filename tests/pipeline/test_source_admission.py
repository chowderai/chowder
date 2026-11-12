"""Pipeline liveness prerequisites for source-owned document admission."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from types import SimpleNamespace

import pytest
from chowder import _native
from chowder.pipeline import Pipeline, Stage, WorkUnit


class ModelFreeTriage(Stage):
    """Exercise the production native batcher without downloading a CNN."""

    __native_stage__ = "triage"
    _threshold = 0.5
    _model_version = "source-admission-test"

    def __init__(self, batch_size=32):
        self._config = SimpleNamespace(batch_size=batch_size)
        self.batches = []

    def run(self, stream):
        return _native.run_native_stage(self, stream)

    def _classify_or_render(self, page, metadata):
        return page, None

    def _preprocess(self, thumbnail):
        return thumbnail

    def _infer_batch(self, thumbnails):
        self.batches.append(list(thumbnails))
        return [0.75] * len(thumbnails)


def test_triage_flushes_partial_batch_while_source_admission_waits():
    """W=1 must not require a second document to finish the first document's CNN work."""
    delivered = threading.Event()
    stage = ModelFreeTriage()

    def sources():
        yield WorkUnit(payload=0, parent_id="source-0")
        assert delivered.wait(3), "partial CNN batch blocked source-slot replenishment"
        yield WorkUnit(payload=1, parent_id="source-1")

    run = _native.run_pipeline(Pipeline.linear([stage]), sources())
    try:
        first = next(run)
        assert first.payload == 0
        assert first.metadata["triage"].routing_prob == 0.75
        delivered.set()
        assert [unit.payload for unit in run] == [1]
        assert stage.batches == [[0], [1]]
    finally:
        delivered.set()
        run.close()


def test_triage_keeps_full_batches_when_input_is_ready():
    fed = threading.Event()

    class Triage(ModelFreeTriage):
        def _preprocess(self, thumbnail):
            if thumbnail == 0:
                assert fed.wait(3)
            return thumbnail

    stage = Triage(batch_size=32)

    def sources():
        for i in range(64):
            yield WorkUnit(payload=i, parent_id=f"source-{i}")
        fed.set()

    run = _native.run_pipeline(Pipeline.linear([stage]), sources())
    try:
        assert [unit.payload for unit in run] == list(range(64))
        assert stage.batches == [list(range(32)), list(range(32, 64))]
    finally:
        fed.set()
        run.close()


@pytest.mark.parametrize("ordered", [False, True])
def test_concurrent_map_releases_a_completed_item_before_more_input(ordered):
    from chowder.pipeline import ConcurrentMapStage

    delivered = threading.Event()

    class Map(ConcurrentMapStage):
        def __init__(self):
            self._concurrency = 4
            self._ordered = ordered

        def _process_one(self, item):
            return item

    def sources():
        yield WorkUnit(payload=0, parent_id="source-0")
        assert delivered.wait(3), "finished map work waited for more source input"
        yield WorkUnit(payload=1, parent_id="source-1")

    run = _native.run_pipeline(Pipeline.linear([Map()]), sources())
    try:
        assert next(run).payload == 0
        delivered.set()
        assert [unit.payload for unit in run] == [1]
    finally:
        delivered.set()
        run.close()


@pytest.mark.parametrize("ordered", [False, True])
def test_concurrent_map_idle_poll_keeps_spare_capacity_available(ordered):
    from chowder.pipeline import ConcurrentMapStage

    entered = threading.Event()
    admit_second = threading.Event()
    processed_second = threading.Event()
    release_first = threading.Event()

    class Map(ConcurrentMapStage):
        _concurrency = 4

        def __init__(self):
            self._ordered = ordered

        def _process_one(self, item):
            if item == 0:
                entered.set()
                assert release_first.wait(3)
            else:
                processed_second.set()
            return item

    def sources():
        yield 0
        assert admit_second.wait(3)
        yield 1

    run = _native.run_pipeline(Pipeline.linear([Map()]), sources())
    pool = ThreadPoolExecutor(max_workers=1)
    first = pool.submit(next, run)
    try:
        assert entered.wait(3)
        # Leave input quiet across several pending-work polls while item 0 is blocked.
        with pytest.raises(FutureTimeout):
            first.result(timeout=0.05)
        admit_second.set()
        assert processed_second.wait(1), "idle processing blocked unused map capacity"
        if ordered:
            with pytest.raises(FutureTimeout):
                first.result(timeout=0.05)
            release_first.set()
            assert first.result(timeout=3) == 0
            assert list(run) == [1]
        else:
            assert first.result(timeout=3) == 1
            release_first.set()
            assert list(run) == [0]
    finally:
        admit_second.set()
        release_first.set()
        pool.shutdown(wait=True)
        run.close()


def test_concurrent_map_failure_is_not_hidden_by_quiet_input():
    from chowder._cancel import is_cancelled
    from chowder.pipeline import ConcurrentMapStage

    retired = threading.Event()
    cleanup = threading.Event()

    class Map(ConcurrentMapStage):
        _concurrency = 4

        def _process_one(self, item):
            raise ValueError("source processing failed")

    def sources():
        try:
            yield 0
            while not is_cancelled() and not cleanup.is_set():
                cleanup.wait(0.001)
        finally:
            retired.set()

    run = _native.run_pipeline(Pipeline.linear([Map()]), sources())
    pool = ThreadPoolExecutor(max_workers=1)
    result = pool.submit(next, run)
    try:
        with pytest.raises(ValueError, match="source processing failed"):
            result.result(timeout=1)
        assert retired.wait(1)
    finally:
        cleanup.set()
        pool.shutdown(wait=True)
        run.close()


def test_quiet_input_does_not_finalize_an_incomplete_document():
    """Partial CNN flush must not call the reducer's end-of-stream/backfill hook."""
    from chowder.pdf.stages.reduce import ReducerStage
    from chowder.pdf.types import PageResult

    release = threading.Event()
    fed = threading.Event()

    def sources():
        yield WorkUnit(payload=PageResult(), parent_id="doc", sequence=0, total_in_parent=2)
        fed.set()
        assert release.wait(3)
        yield WorkUnit(payload=PageResult(), parent_id="doc", sequence=1, total_in_parent=2)

    run = _native.run_pipeline(Pipeline.linear([ReducerStage()]), sources())
    pool = ThreadPoolExecutor(max_workers=1)
    first = pool.submit(next, run)
    try:
        assert fed.wait(3)
        with pytest.raises(FutureTimeout):
            first.result(timeout=0.1)
        release.set()
        result = first.result(timeout=3).payload
        assert result.page_count == 2
        assert not result.incomplete
        assert list(run) == []
    finally:
        release.set()
        pool.shutdown(wait=True)
        run.close()


def test_cancel_does_not_flush_pending_cnn_work_and_next_run_recovers():
    from chowder._cancel import is_cancelled

    entered = threading.Event()
    retired = threading.Event()

    class Triage(ModelFreeTriage):
        def _preprocess(self, thumbnail):
            if thumbnail == 0:
                entered.set()
                while not is_cancelled():
                    retired.wait(0.001)
                retired.set()
            return thumbnail

    stage = Triage()
    pipeline = Pipeline.linear([stage])
    run = _native.run_pipeline(pipeline, [WorkUnit(payload=0, parent_id="cancelled")])
    try:
        assert entered.wait(3)
    finally:
        run.close()
    assert retired.wait(3), "cancelled preprocessing did not retire"
    assert stage.batches == [], "cancel ran a partial/EOF inference batch"

    recovered = _native.run_pipeline(pipeline, [WorkUnit(payload=1, parent_id="recovered")])
    try:
        assert [unit.payload for unit in recovered] == [1]
        assert stage.batches == [[1]], "a later run inherited the cancelled batch"
    finally:
        recovered.close()


def test_pipeline_close_cancels_a_feeder_waiting_for_source_capacity():
    from chowder._cancel import is_cancelled
    from chowder.pipeline import IdentityStage

    waiting = threading.Event()
    retired = threading.Event()
    cleanup = threading.Event()

    def sources():
        yield 0
        waiting.set()
        try:
            while not is_cancelled() and not cleanup.is_set():
                cleanup.wait(0.001)
        finally:
            retired.set()

    run = _native.run_pipeline(Pipeline.linear([IdentityStage()]), sources())
    try:
        assert next(run) == 0
        assert waiting.wait(3)
        run.close()
        assert retired.wait(0.5), "the feeder cannot observe its pipeline's cancellation"
    finally:
        cleanup.set()
        run.close()
        assert retired.wait(3)
