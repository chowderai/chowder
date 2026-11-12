"""Real owned-process contracts of the shared isolated-worker runner.

Generic protocol tests drive ``run_isolated_worker`` with an inline child. The remaining tests reach
the runner through a surviving production worker: the Hugging Face Bucket Xet worker, behind the
release catalog's verified acquisition, so they also pin the artifact error contract every managed
download presents. Fake providers are injected into child interpreters with ``sitecustomize``;
nothing here touches the network.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from chowder._cancel import QueryCancelledError, bind_cancel_token, reset_cancel_token
from chowder.runtime import release_catalog as catalog_module
from chowder.runtime.artifact_progress import ArtifactProgress
from chowder.runtime.artifact_source._hf_bucket import (
    HfBucketArtifactSource,
    run_isolated_hf_bucket_download,
)
from chowder.runtime.model_artifact import ArtifactResolutionError

from tests._hf_repository_stubs import configure_worker
from tests._progress_stubs import recording_reporter

_PAYLOAD = b"verified model"
_BUCKET = "owner/models"
_TOKEN = "request-only-test-secret"


def _catalog(*names: str) -> catalog_module.ReleaseCatalog:
    digest = hashlib.sha256(_PAYLOAD).hexdigest()
    targets = {}
    for name in names:
        release_file = catalog_module.ReleaseFile(
            f"artifacts/models/{name}/sha256/{digest}/{name}.bin",
            f"{name}.bin",
            "model",
            digest,
            len(_PAYLOAD),
            False,
        )
        variant = catalog_module.ReleaseVariant("default", {}, {}, (release_file,))
        target_id = f"model.{name}"
        targets[target_id] = catalog_module.ReleaseTarget(target_id, "model", None, (variant,))
    return catalog_module.ReleaseCatalog(2, "0.0.1", targets)


class _BucketMetadata:
    """Parent-side bucket listing; the payload transfer always runs in the owned Xet worker."""

    def get_bucket_paths_info(self, bucket_id, paths, **_kwargs):
        assert bucket_id == _BUCKET
        return [SimpleNamespace(path=path, size=len(_PAYLOAD)) for path in paths]


@pytest.fixture
def release_bucket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve release targets from a Bucket whose batches use the isolated Xet worker."""
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    catalog = _catalog("model", "sibling")
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)

    def source(*, hf_token: str | bool | None = None) -> HfBucketArtifactSource:
        # No small-file source: every batch takes the native-transfer worker path.
        return HfBucketArtifactSource(
            f"hf://buckets/{_BUCKET}", _BUCKET, "", hf_token, _BucketMetadata()
        )

    monkeypatch.setattr(catalog_module, "configured_artifact_source", source)


def _resolve(name: str = "model", *, progress=None, token=None) -> Path:
    return catalog_module.resolve_release_file(f"model.{name}", progress=progress, hf_token=token)


def _assert_installed(path: Path, name: str = "model") -> None:
    assert path.name == f"{name}.bin"
    assert path.read_bytes() == _PAYLOAD


def _assert_dead(pid: int) -> None:
    if os.name != "nt":
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def _wait_for(path: Path, timeout: float = 15) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"worker did not reach {path.name}"
        time.sleep(0.01)


def test_worker_protocol_reads_partial_records_without_replaying_events() -> None:
    from chowder.runtime._isolated_worker import run_isolated_worker

    events = []
    command = [
        sys.executable,
        "-c",
        "import pickle,sys,time; "
        "pickle.load(sys.stdin.buffer); "
        "out=open(sys.argv[1], 'wb'); "
        "event=pickle.dumps(('event', 'started')); "
        "out.write(len(event).to_bytes(8, 'big')+event); out.flush(); "
        "data=pickle.dumps(('ok', 'x'*100000)); "
        "payload=len(data).to_bytes(8, 'big')+data; "
        "out.write(payload[:1000]); out.flush(); time.sleep(.2); "
        "out.write(payload[1000:]); out.flush()",
    ]
    assert (
        run_isolated_worker(
            "unused", None, None, label="fixture", on_event=events.append, command=command
        )
        == "x" * 100000
    )
    assert events == ["started"]


def test_cancellation_wins_even_when_worker_already_published_success() -> None:
    from chowder.runtime._isolated_worker import run_isolated_worker

    cancel = threading.Event()
    pids = []

    def on_event(pid):
        pids.append(pid)
        cancel.set()

    command = [
        sys.executable,
        "-c",
        "import os,pickle,sys; "
        "pickle.load(sys.stdin.buffer); "
        "records=[pickle.dumps(('event',os.getpid())),pickle.dumps(('ok','result'))]; "
        "out=open(sys.argv[1], 'wb'); "
        "out.write(b''.join(len(r).to_bytes(8, 'big')+r for r in records)); out.flush()",
    ]
    with pytest.raises(QueryCancelledError):
        run_isolated_worker(
            "unused", None, cancel.is_set, label="fixture", on_event=on_event, command=command
        )
    assert len(pids) == 1
    _assert_dead(pids[0])


def test_large_request_to_a_child_that_never_reads_can_be_cancelled(tmp_path: Path) -> None:
    from chowder.runtime._isolated_worker import run_isolated_worker

    marker = tmp_path / "pid"
    command = [
        sys.executable,
        "-c",
        "import os,signal,sys,time; "
        "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
        "open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(60)",
        str(marker),
    ]
    started = time.monotonic()
    with pytest.raises(QueryCancelledError):
        run_isolated_worker(
            "unused", b"x" * 4_000_000, marker.exists, label="fixture", command=command
        )
    assert time.monotonic() - started < 5
    _assert_dead(int(marker.read_text()))


@pytest.mark.usefixtures("release_bucket")
def test_worker_serializes_provider_failures_and_does_not_complete_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_worker(
        tmp_path,
        monkeypatch,
        """
import huggingface_hub as hub

class KeywordOnlyError(Exception):
    def __init__(self, message, *, code):
        super().__init__(message)
class FakeApi:
    def download_bucket_files(self, bucket_id, files, **kwargs):
        raise KeywordOnlyError("provider failed", code=7)
hub.HfApi = FakeApi
""",
    )
    reporter, events = recording_reporter()
    with pytest.raises(ArtifactResolutionError) as raised:
        _resolve(progress=ArtifactProgress(reporter, "infer"))
    reporter.close()
    assert "KeywordOnlyError: provider failed" in str(raised.value)
    download = next(e for e in events if e.kind == "download" and e.event == "finished")
    assert download.status == "failed"
    assert download.completed == 0


@pytest.mark.usefixtures("release_bucket")
@pytest.mark.parametrize("ignore_sigterm", [False, True])
def test_cancel_reaps_worker_without_callbacks_and_leaves_sibling_and_retry_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ignore_sigterm: bool
) -> None:
    monkeypatch.setenv("WORKER_CACHE", str(tmp_path))
    monkeypatch.setenv("WORKER_IGNORE_TERM", str(int(ignore_sigterm)))
    configure_worker(
        tmp_path,
        monkeypatch,
        """
import os, signal, time
from pathlib import Path
import huggingface_hub as hub
from filelock import FileLock

class FakeApi:
    def download_bucket_files(self, bucket_id, files, **kwargs):
        root = Path(os.environ["WORKER_CACHE"])
        if os.environ["WORKER_IGNORE_TERM"] == "1":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for metadata, destination in files:
            filename = Path(metadata.path).name
            # The provider's own cache lock must die with its killed process.
            with FileLock(root / (filename + ".lock")):
                (root / (filename + ".pid")).write_text(str(os.getpid()))
                if not (root / "retry").exists():
                    # No progress bar or Python callback is needed to cancel this operation.
                    with (root / (filename + ".incomplete")).open("ab", buffering=0) as partial:
                        while not (root / ("release-" + filename)).exists():
                            partial.write(b"x" * 1024)
                            time.sleep(.01)
                Path(destination).write_bytes(b"verified model")
hub.HfApi = FakeApi
""",
    )
    cancel = threading.Event()
    reporter, events = recording_reporter()

    def first() -> Path:
        binding = bind_cancel_token(cancel)
        try:
            return _resolve(progress=ArtifactProgress(reporter, "infer"))
        finally:
            reset_cancel_token(binding)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first_future = pool.submit(first)
        sibling = pool.submit(_resolve, "sibling")
        try:
            _wait_for(tmp_path / "model.bin.pid")
            _wait_for(tmp_path / "sibling.bin.pid")
            started = time.monotonic()
            cancel.set()
            with pytest.raises(QueryCancelledError):
                first_future.result(timeout=8)
            assert time.monotonic() - started < 5
            _assert_dead(int((tmp_path / "model.bin.pid").read_text()))
            with pytest.raises(ArtifactResolutionError, match="not in the verified local cache"):
                catalog_module.resolve_release_file("model.model", local_files_only=True)
            assert not any(e.kind == "verification" for e in events)
            partial = tmp_path / "model.bin.incomplete"
            size = partial.stat().st_size
            time.sleep(0.1)
            assert partial.stat().st_size == size
            assert not sibling.done()
        finally:
            cancel.set()
            (tmp_path / "release-model.bin").touch()
            (tmp_path / "release-sibling.bin").touch()
        _assert_installed(sibling.result(timeout=10), "sibling")
    reporter.close()
    # A fresh query can acquire the same provider lock and finish the abandoned install.
    (tmp_path / "retry").touch()
    _assert_installed(_resolve())


@pytest.mark.usefixtures("release_bucket")
def test_cancelled_query_never_starts_a_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("cancelled query started an artifact worker")

    monkeypatch.setattr("chowder.runtime._isolated_worker.subprocess.Popen", forbidden)
    cancel = threading.Event()
    cancel.set()
    binding = bind_cancel_token(cancel)
    try:
        with pytest.raises(QueryCancelledError):
            _resolve()
    finally:
        reset_cancel_token(binding)


@pytest.mark.usefixtures("release_bucket")
@pytest.mark.parametrize("kind", ["exit", "interrupt", "system-exit", "sigint"])
def test_child_failures_preserve_error_and_interrupt_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    from chowder.pdf.stages._lazy_runtime import LazyRuntime

    if kind == "sigint" and os.name == "nt":
        pytest.skip("POSIX signal exit status")
    monkeypatch.setenv("WORKER_FAILURE", kind)
    monkeypatch.setenv("WORKER_PID", str(tmp_path / "pid"))
    configure_worker(
        tmp_path,
        monkeypatch,
        """
import os, signal
from pathlib import Path
import huggingface_hub as hub

class FakeApi:
    def download_bucket_files(self, bucket_id, files, **kwargs):
        Path(os.environ["WORKER_PID"]).write_text(str(os.getpid()))
        kind = os.environ["WORKER_FAILURE"]
        if kind == "exit":
            os._exit(17)
        if kind == "interrupt":
            raise KeyboardInterrupt
        if kind == "system-exit":
            raise SystemExit(23)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGINT)
hub.HfApi = FakeApi
""",
    )
    runtime = LazyRuntime("fixture")
    if kind == "exit":
        with pytest.raises(ArtifactResolutionError, match="exit code 17"):
            _resolve()
    else:
        expected = SystemExit if kind == "system-exit" else KeyboardInterrupt
        with pytest.raises(expected) as raised:
            runtime.get(_resolve)
        if kind == "system-exit":
            assert raised.value.code == 23
        assert not runtime.failed
        assert runtime.get(lambda: "later query succeeds") == "later query succeeds"
    _assert_dead(int((tmp_path / "pid").read_text()))


@pytest.mark.usefixtures("release_bucket")
@pytest.mark.parametrize("through_release_catalog", [False, True])
def test_worker_separates_native_stdout_and_keeps_explicit_token_in_a_pipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, through_release_catalog: bool
) -> None:
    configure_worker(
        tmp_path,
        monkeypatch,
        """
import atexit, os, stat, sys
from pathlib import Path
import huggingface_hub as hub

# These writes happen before worker_main (including before request decoding).
os.write(1, b'native startup diagnostic\\n')
print("Python startup diagnostic")
atexit.register(lambda: os.write(1, b'native shutdown diagnostic\\n'))
assert not stat.S_ISREG(os.fstat(0).st_mode)
if os.name != "nt":
    assert stat.S_ISFIFO(os.fstat(0).st_mode)
assert not any("request-only-test-secret" in arg for arg in sys.argv)
assert "request-only-test-secret" not in os.environ.values()

class FakeApi:
    def download_bucket_files(self, bucket_id, files, **kwargs):
        assert kwargs["token"] == "request-only-test-secret"
        os.write(1, b'native transfer diagnostic\\n')
        print("Python transfer diagnostic")
        for _metadata, destination in files:
            Path(destination).write_bytes(b"verified model")
hub.HfApi = FakeApi
""",
    )
    if through_release_catalog:
        _assert_installed(_resolve(token=_TOKEN))
    else:
        destination = tmp_path / "model.bin"
        run_isolated_hf_bucket_download(
            _BUCKET, [(SimpleNamespace(path="model.bin"), destination)], _TOKEN, None
        )
        assert destination.read_bytes() == _PAYLOAD


@pytest.mark.usefixtures("release_bucket")
@pytest.mark.parametrize("payload", [b"\x80\xff", b"S'\xff'\n.", b"N."])
def test_complete_malformed_record_is_a_typed_worker_failure(
    monkeypatch: pytest.MonkeyPatch, payload: bytes
) -> None:
    from chowder.runtime import _isolated_worker as worker

    real_popen = worker.subprocess.Popen

    def corrupt_child(arguments, **kwargs):
        return real_popen(
            [
                sys.executable,
                "-c",
                "import pickle,sys; pickle.load(sys.stdin.buffer); "
                f"data=bytes.fromhex('{payload.hex()}'); "
                "open(sys.argv[1], 'wb').write(len(data).to_bytes(8, 'big')+data)",
                arguments[-1],
            ],
            **kwargs,
        )

    monkeypatch.setattr(worker.subprocess, "Popen", corrupt_child)
    with pytest.raises(
        ArtifactResolutionError, match=r"worker returned a(n undecodable| malformed)"
    ):
        _resolve()


@pytest.mark.usefixtures("release_bucket")
def test_worker_launch_failure_uses_artifact_error_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("interpreter unavailable")

    monkeypatch.setattr("chowder.runtime._isolated_worker.subprocess.Popen", unavailable)
    with pytest.raises(ArtifactResolutionError, match="worker could not start"):
        _resolve()


@pytest.mark.usefixtures("release_bucket")
def test_completed_worker_exits_without_running_provider_interpreter_finalizers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORKER_CACHE", str(tmp_path))
    configure_worker(
        tmp_path,
        monkeypatch,
        """
import atexit, os
from pathlib import Path
import huggingface_hub as hub

root = Path(os.environ["WORKER_CACHE"])
def unsafe_finalizer():
    (root / "finalizer-ran").touch()
    os._exit(19)
atexit.register(unsafe_finalizer)
class FakeApi:
    def download_bucket_files(self, bucket_id, files, **kwargs):
        (root / "pid").write_text(str(os.getpid()))
        for _metadata, destination in files:
            Path(destination).write_bytes(b"verified model")
hub.HfApi = FakeApi
""",
    )
    _assert_installed(_resolve())
    assert not (tmp_path / "finalizer-ran").exists()
    _assert_dead(int((tmp_path / "pid").read_text()))
