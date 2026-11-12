"""Native process permits follow existing pipeline workers, not Python wrapper lifetime."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from chowder import _native
from chowder._cancel import QueryCancelledError, bind_cancel_token, is_cancelled, reset_cancel_token
from chowder.pipeline import ConcurrentMapStage, IdentityStage, Pipeline, WorkUnit


def test_admission_returns_one_credit_after_repeated_close():
    admission = _native.PipelineAdmission(1)
    permit = admission.acquire()
    assert admission.available == 0
    assert admission.acquire(blocking=False) is None
    permit.close()
    permit.close()
    assert admission.available == 1
    with pytest.raises(ValueError, match="closed"):
        _native.run_pipeline(Pipeline.linear([IdentityStage()]), [1], admission=permit)


def test_waiting_for_process_admission_is_cancelable_without_consuming_a_credit():
    admission = _native.PipelineAdmission(1)
    permit = admission.acquire()
    stop = threading.Event()
    entered = threading.Event()

    def wait():
        scope = bind_cancel_token(stop)
        try:
            entered.set()
            return admission.acquire()
        finally:
            reset_cancel_token(scope)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(wait)
        try:
            assert entered.wait(2)
            stop.set()
            with pytest.raises(QueryCancelledError):
                future.result(timeout=1)
            assert admission.available == 0
        finally:
            stop.set()
            permit.close()
    assert admission.available == 1


def test_failed_pipeline_construction_does_not_retain_admission():
    admission = _native.PipelineAdmission(1)
    permit = admission.acquire()
    try:
        with pytest.raises(AttributeError):
            _native.run_pipeline(object(), [], admission=permit)
    finally:
        permit.close()
    assert admission.available == 1


def test_concurrent_map_child_retains_admission_after_source_and_drain_close():
    entered = threading.Event()
    release = threading.Event()
    source_retired = threading.Event()

    class Held(ConcurrentMapStage):
        _concurrency = 2

        def _process_one(self, item):
            entered.set()
            assert release.wait(5)
            return item

    def sources():
        try:
            yield WorkUnit(payload=1, parent_id="source")
            while not is_cancelled():
                threading.Event().wait(0.001)
        finally:
            source_retired.set()

    admission = _native.PipelineAdmission(1)
    permit = admission.acquire()
    run = _native.run_pipeline(Pipeline.linear([Held()]), sources(), admission=permit)
    try:
        assert entered.wait(2)
        run.close()
        permit.close()
        assert source_retired.wait(1)
        # No input EOS/flush barrier keeps the parent alive: the native stage can exit on cancel
        # while its independent map call is held. Capacity must stay unavailable throughout.
        deadline = time.monotonic() + 0.2
        while time.monotonic() < deadline:
            assert admission.available == 0
            threading.Event().wait(0.005)
    finally:
        release.set()
        run.close()
        permit.close()
    deadline = time.monotonic() + 2
    while admission.available == 0 and time.monotonic() < deadline:
        threading.Event().wait(0.005)
    assert admission.available == 1
