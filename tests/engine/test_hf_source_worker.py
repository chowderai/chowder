"""Owned HF discovery: real subprocess dispatch, cancellation and exit retirement."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time

import pytest
from chowder._cancel import QueryCancelledError, bind_cancel_token, reset_cancel_token
from chowder.engine._backends import _resolved_hf_files
from chowder.runtime._isolated_worker import WorkerRemoteError

from tests._hf_repository_stubs import configure_worker

_PROVIDER = """
import os, signal, time
from pathlib import Path
from types import SimpleNamespace
import huggingface_hub as hub

def block(where):
    if os.environ.get("HF_BLOCK") != where:
        return
    if os.environ.get("IGNORE_TERM") == "1":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(os.environ["HF_WORKER_PID"]).write_text(str(os.getpid()))
    while True:
        time.sleep(0.01)

LISTING = {
    "datasets/org/repo/b.wav": {"type": "file", "size": 200, "blob_id": "git"},
    "datasets/org/repo/a.wav": {"type": "file", "size": 10,
        "lfs": SimpleNamespace(sha256="content"), "xet_hash": "transport"},
    "datasets/org/repo/.hidden.wav": {"type": "file", "size": 1},
    "datasets/org/repo/note.txt": {"type": "file", "size": 1},
    "datasets/org/repo/dir": {"type": "directory", "size": 0},
}

class FS:
    def __init__(self):
        assert os.environ["HF_TOKEN"] == "fake-source-token"
        # Like HfFileSystem: pages fill the directory cache as they arrive.
        self.dircache = {}
    def invalidate_cache(self, path=None):
        assert path is None
        self.dircache.clear()
    def info(self, path):
        return {"name": path.removeprefix("hf://"), "type": "directory"}
    def find(self, path, detail):
        return self.glob(path, detail)
    def glob(self, path, detail):
        block("listing")
        failures = os.environ.get("HF_TRANSIENT")
        if failures:
            attempts = Path(os.environ["HF_ATTEMPTS"])
            attempt = int(attempts.read_text()) + 1 if attempts.exists() else 1
            attempts.write_text(str(attempt))
            if self.dircache:
                # A warm cache answers without the API, as HfFileSystem does.
                return dict(self.dircache)
            if attempt <= int(failures):
                import httpx
                if os.environ.get("HF_PARTIAL") == "1":
                    # A later page fails after the first page was cached.
                    self.dircache["datasets/org/repo/a.wav"] = LISTING["datasets/org/repo/a.wav"]
                raise httpx.ConnectTimeout("[Errno 60] Operation timed out")
        if os.environ.get("HF_DENIED") == "1":
            raise PermissionError("401 source access denied")
        return dict(LISTING)
    def url(self, path):
        block("url")
        if path.endswith("b.wav") and os.environ.get("EXPECT_SKIP") == "1":
            raise AssertionError("oversize URL should not be resolved")
        return "https://huggingface.co/" + path
    def read_bytes(self, path):
        raise AssertionError("discovery must never acquire file bytes")

hub.HfFileSystem = FS
if os.environ.get("HF_TRANSIENT"):
    import chowder.runtime.artifact_source._hf_bucket as bucket
    bucket._HF_HTTP_RETRY_DELAYS_S = (0.0, 0.0)
"""


@pytest.mark.parametrize("optimized", [False, True])
def test_missing_discovery_url_fails_for_every_consumer(optimized):
    script = textwrap.dedent("""
        from chowder.engine import _backends as b
        item = dict(path='datasets/org/repo/a.txt', url=None, size=1,
                    etag=None, cache_version=None)
        b._resolved_hf_files = lambda *args, **kwargs: ([item], True)
        glob = 'hf://datasets/org/repo/*.txt'
        for consume in (
            lambda: list(b._hf_blobs(glob, frozenset({'.txt'}))),
            lambda: b._resolve_hf_source(glob, frozenset({'.txt'})),
            lambda: b._resolve_native_text_source(glob),
        ):
            try:
                consume()
            except RuntimeError as exc:
                if 'no URL' not in str(exc):
                    raise
            else:
                raise AssertionError('missing URL must not silently discard a source')
    """)
    result = subprocess.run(
        [sys.executable, *(["-O"] if optimized else []), "-c", script],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr


def _configure(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "fake-source-token")
    configure_worker(tmp_path, monkeypatch, _PROVIDER)


def test_discovery_worker_preserves_metadata_and_oversize_policy(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch)
    monkeypatch.setenv("EXPECT_SKIP", "1")
    files, stable = _resolved_hf_files("hf://datasets/org/repo", frozenset({"wav"}), max_bytes=100)
    assert stable
    assert files == [
        {
            "path": "datasets/org/repo/a.wav",
            "size": 10,
            "url": "https://huggingface.co/datasets/org/repo/a.wav",
            "etag": '"transport"',
            "cache_version": "content",
        },
        {
            "path": "datasets/org/repo/b.wav",
            "size": 200,
            "url": None,
            "etag": '"git"',
            "cache_version": "git",
        },
    ]


def test_discovery_worker_reports_provider_failure_without_retry(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch)
    attempts = tmp_path / "attempts"
    monkeypatch.setenv("HF_TRANSIENT", "0")
    monkeypatch.setenv("HF_ATTEMPTS", str(attempts))
    monkeypatch.setenv("HF_DENIED", "1")
    with pytest.raises(WorkerRemoteError, match="401 source access denied"):
        _resolved_hf_files("hf://datasets/org/repo/*.wav", frozenset({"wav"}))
    assert int(attempts.read_text()) == 1


@pytest.mark.parametrize("partial", [False, True], ids=["first-page", "later-page"])
@pytest.mark.parametrize("failures", [1, 2])
def test_discovery_retries_a_transient_listing_failure(tmp_path, monkeypatch, failures, partial):
    _configure(tmp_path, monkeypatch)
    attempts = tmp_path / "attempts"
    if partial:
        # Without invalidation the retry would return only the cached a.wav as a success.
        monkeypatch.setenv("HF_PARTIAL", "1")
    monkeypatch.setenv("HF_TRANSIENT", str(failures))
    monkeypatch.setenv("HF_ATTEMPTS", str(attempts))
    files, stable = _resolved_hf_files("hf://datasets/org/repo", frozenset({"wav"}))
    assert stable and len(files) == 2
    assert int(attempts.read_text()) == failures + 1


def test_discovery_reports_a_persistent_listing_failure(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch)
    attempts = tmp_path / "attempts"
    monkeypatch.setenv("HF_TRANSIENT", "99")
    monkeypatch.setenv("HF_ATTEMPTS", str(attempts))
    with pytest.raises(WorkerRemoteError, match="ConnectTimeout"):
        _resolved_hf_files("hf://datasets/org/repo", frozenset({"wav"}))
    assert int(attempts.read_text()) == 3


def test_discovery_cancellation_reaps_before_return_and_allows_reuse(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch)
    pid_file = tmp_path / "provider.pid"
    monkeypatch.setenv("HF_WORKER_PID", str(pid_file))
    monkeypatch.setenv("HF_BLOCK", "listing")
    stop = threading.Event()
    cancelled_at = []

    def cancel():
        deadline = time.monotonic() + 10
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        cancelled_at.append(time.monotonic())
        stop.set()

    canceller = threading.Thread(target=cancel)
    canceller.start()
    binding = bind_cancel_token(stop)
    try:
        with pytest.raises(QueryCancelledError):
            _resolved_hf_files("hf://datasets/org/repo/*.wav", frozenset({"wav"}))
        assert time.monotonic() - cancelled_at[0] < 5
    finally:
        reset_cancel_token(binding)
        canceller.join()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
    monkeypatch.delenv("HF_BLOCK")
    files, stable = _resolved_hf_files("hf://datasets/org/repo", frozenset({"wav"}))
    assert stable and len(files) == 2


@pytest.mark.parametrize("boundary", ["listing", "url"])
@pytest.mark.parametrize("ignore_term", [False, True])
def test_cancelled_count_reaps_stuck_hf_process_at_exit(
    tmp_path, monkeypatch, boundary, ignore_term
):
    _configure(tmp_path, monkeypatch)
    pid_file = tmp_path / "provider.pid"
    monkeypatch.setenv("HF_WORKER_PID", str(pid_file))
    monkeypatch.setenv("HF_BLOCK", boundary)
    monkeypatch.setenv("IGNORE_TERM", str(int(ignore_term)))
    script = textwrap.dedent("""
        import os, threading, time
        from pathlib import Path
        from chowder._cancel import QueryCancelToken, QueryCancelledError
        from chowder._cancel import bind_cancel_token, reset_cancel_token
        from chowder.arrow._producer.media._audio import _remote_count_probe
        from chowder.engine._backends import _hf_blobs
        token = QueryCancelToken()
        def cancel():
            deadline = time.monotonic() + 10
            while not Path(os.environ['HF_WORKER_PID']).exists():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            token.cancel()
        canceller = threading.Thread(target=cancel)
        canceller.start()
        binding = bind_cancel_token(token)
        try:
            probe = _remote_count_probe('image',
                lambda: _hf_blobs('hf://datasets/org/repo/*.wav', frozenset({'wav'})), 5)
            try:
                probe()
            except QueryCancelledError:
                print('cancelled', flush=True)
            else:
                raise AssertionError('cancellation must not become a count or scan sentinel')
        finally:
            reset_cancel_token(binding)
            canceller.join()
        # No application release: Chowder's exit owner must cancel/reap the provider.
    """)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "cancelled"
    assert "Exception ignored" not in result.stderr
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


@pytest.mark.parametrize("failing_page", [1, 2])
def test_listing_retry_never_repeats_the_sdk_page_retries(monkeypatch, failing_page):
    """Real ``paginate``: later pages use ``http_backoff``; page 1 does too under hub 2.x, but not
    under hub 1.x, where Chowder's own retry covers it.

    The mock speaks the hub's own HTTP client (``httpx`` under hub 1.x, ``httpx2`` under 2.x), so
    the SDK's backoff and Chowder's retry both see the errors a real client raises."""
    import importlib

    import huggingface_hub
    from chowder.engine import _hf_source_worker as worker
    from huggingface_hub.utils._http import default_client_factory
    from huggingface_hub.utils._pagination import paginate

    probe = default_client_factory()
    httpx = importlib.import_module(type(probe).__module__.partition(".")[0])
    probe.close()

    monkeypatch.setattr(time, "sleep", lambda _: None)
    requests = {1: 0, 2: 0}

    def handler(request: httpx.Request) -> httpx.Response:
        page = 2 if request.url.params.get("cursor") else 1
        requests[page] += 1
        # Page 1 recovers after two failures; page 2 never does.
        if page == failing_page and (page == 2 or requests[page] <= 2):
            raise httpx.ConnectTimeout("timed out", request=request)
        if page == 1:
            link = '<https://hf.test/api/tree?cursor=2>; rel="next"'
            return httpx.Response(200, json=[{"path": "a.wav"}], headers={"Link": link})
        return httpx.Response(200, json=[{"path": "b.wav"}])

    huggingface_hub.set_client_factory(lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    try:

        class FS:
            invalidated = 0

            def invalidate_cache(self, path=None):
                self.invalidated += 1

            def glob(self, path, detail):
                return {
                    f"buckets/o/b/{entry['path']}": {"type": "file", "size": 1}
                    for entry in paginate("https://hf.test/api/tree", params={}, headers={})
                }

        fs = FS()
        if failing_page == 1:
            listed = worker._list_files(fs, "hf://buckets/o/b/*.wav", frozenset({"wav"}))
            assert [path for path, _ in listed] == ["buckets/o/b/a.wav", "buckets/o/b/b.wav"]
            # Hub 1.x: Chowder retried page 1 (two restarts). Hub 2.x: the SDK did, so Chowder
            # never restarted the listing.
            sdk_retries_first_page = httpx.__name__ == "httpx2"
            assert requests == {1: 3, 2: 1}
            assert fs.invalidated == (0 if sdk_retries_first_page else 2)
        else:
            with pytest.raises(httpx.ConnectTimeout):
                worker._list_files(fs, "hf://buckets/o/b/*.wav", frozenset({"wav"}))
            # One listing: the SDK's own six page-2 attempts, never restarted.
            assert requests == {1: 1, 2: 6} and fs.invalidated == 0
    finally:
        huggingface_hub.set_client_factory(huggingface_hub.utils._http.default_client_factory)
