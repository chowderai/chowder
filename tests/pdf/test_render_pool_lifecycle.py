"""Render ownership tests; mocks plus a model-free process-exit regression."""

import io
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from chowder.pdf import _render_pool as module


def _process():
    return Mock(stdin=io.BytesIO(), stdout=io.BytesIO(), pid=123)


def test_partial_startup_releases_workers(monkeypatch):
    proc = _process()
    monkeypatch.setattr(module.subprocess, "Popen", Mock(side_effect=[proc, OSError("spawn")]))
    with pytest.raises(OSError, match="spawn"):
        module.RenderPool(2)
    assert proc.stdin.closed and proc.stdout.closed
    proc.wait.assert_called_once_with(timeout=1)


@pytest.mark.parametrize("fail", [False, True])
def test_close_or_worker_failure_wakes_waiter(monkeypatch, fail):
    proc = _process()
    monkeypatch.setattr(module.subprocess, "Popen", Mock(return_value=proc))
    pool = module.RenderPool(1)
    entered, release, waiting = threading.Event(), threading.Event(), threading.Event()

    def recv(_):
        entered.set()
        assert release.wait(5)
        if fail:
            raise EOFError("worker exited")
        return (True, (1, 1)), bytearray(b"rgb")

    original_wait = pool._cv.wait

    def wait(*args, **kwargs):
        waiting.set()
        return original_wait(*args, **kwargs)

    monkeypatch.setattr(module, "_recv", recv)
    monkeypatch.setattr(pool._cv, "wait", wait)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(pool.render, b"pdf", 1.0)
        assert entered.wait(5)
        second = executor.submit(pool.render, b"pdf", 1.0)
        try:
            assert waiting.wait(5)
            if not fail:
                pool.close()
            release.set()
            with pytest.raises(RuntimeError, match="closed"):
                second.result(timeout=5)
            if fail:
                with pytest.raises(RuntimeError, match="exited"):
                    first.result(timeout=5)
            else:
                assert first.result(timeout=5) == (1, 1, bytearray(b"rgb"))
        finally:
            release.set()
            pool.close()
    assert proc.stdin.closed and proc.stdout.closed
    proc.wait.assert_called_once_with(timeout=1)
    assert not pool._idle


def test_zero_workers_rejected():
    with pytest.raises(ValueError, match="at least one"):
        module.RenderPool(0)


@pytest.mark.parametrize("failure", [MemoryError, pickle.UnpicklingError, KeyboardInterrupt])
@pytest.mark.parametrize("boundary", ["_send", "_recv"])
def test_unexpected_exchange_failure_retires_borrowed_worker(monkeypatch, failure, boundary):
    proc = _process()
    monkeypatch.setattr(module.subprocess, "Popen", Mock(return_value=proc))
    pool = module.RenderPool(1)
    monkeypatch.setattr(module, boundary, Mock(side_effect=failure("exchange failure")))
    try:
        with pytest.raises(failure, match="exchange failure"):
            pool.render(b"pdf", 1.0)
        assert pool._closed, "failed exchange left admission open without an available worker"
        with pytest.raises(RuntimeError, match="closed"):
            pool._borrow()
        assert proc.stdin.closed and proc.stdout.closed
        proc.wait.assert_called_once_with(timeout=1)
    finally:
        pool.close()


def test_global_shutdown_retires_pool_and_closes_admission(monkeypatch):
    pool = Mock()
    monkeypatch.setattr(module, "_pool", pool)
    monkeypatch.setattr(module, "_disabled", False)
    module.shutdown_render_pool()
    module.shutdown_render_pool()
    assert module._get_pool() is None
    pool.close.assert_called_once_with()


@pytest.mark.parametrize("interrupted", [False, True])
def test_existing_exit_hook_retires_callers_before_render_pool(monkeypatch, interrupted):
    import sys
    from types import SimpleNamespace

    import chowder

    events = []

    def release():
        events.append("callers retired")
        if interrupted:
            raise KeyboardInterrupt

    monkeypatch.setitem(
        sys.modules, "chowder._native", SimpleNamespace(release_model_caches=release)
    )
    monkeypatch.setattr(module, "shutdown_render_pool", lambda: events.append("pool closed"))
    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            chowder._shutdown_native_runtime()
    else:
        chowder._shutdown_native_runtime()
    assert events == ["callers retired", "pool closed"]


def test_process_exit_reaps_global_pool_without_resource_warnings():
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-Walways::ResourceWarning",
            "-c",
            "from chowder.pdf._render_pool import _get_pool; assert _get_pool() is not None",
        ],
        env={**os.environ, "CHOWDER_RENDER_WORKERS": "1", "CHOWDER_ACCEL": "cpu"},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "ResourceWarning" not in result.stderr
