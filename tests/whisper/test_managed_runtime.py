"""Resolution gates for the managed whisper.cpp runtime.

Hermetic: every test either short-circuits before artifact-source access or monkeypatches the
resolve. Mirrors ``tests/llm/test_managed_binary.py``, because the two resolution chains are
deliberately the same shape.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from chowder.whisper import managed_runtime


def test_native_configuration_is_idempotent_but_rejects_conflicts():
    # Isolate the process-wide selection without loading any library/model.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from chowder._native import configure_whisper_runtime
configure_whisper_runtime('/explicit/runtime', '/explicit/backend')
configure_whisper_runtime('/explicit/runtime', '/explicit/backend')
for args in [('/other/runtime', '/explicit/backend'),
             ('/explicit/runtime', '/other/backend')]:
    try:
        configure_whisper_runtime(*args)
    except RuntimeError as error:
        assert 'already fixed' in str(error)
    else:
        raise AssertionError('conflicting selection silently accepted')
configure_whisper_runtime('/explicit/runtime', '/explicit/backend')
""",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture(autouse=True)
def _reset_singleflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fresh process-level acquisition state and an enabled resolver for each test.

    The suite-wide ``CHOWDER_MANAGED_WHISPER_RUNTIME=0`` (tests/conftest.py) would otherwise
    short-circuit every one of these before the gate under test.
    """

    monkeypatch.setattr(managed_runtime, "_runtime_attempted", False)
    monkeypatch.setattr(managed_runtime, "_runtime_resolved", None)
    monkeypatch.setattr(managed_runtime, "_cuda_attempted", False)
    monkeypatch.setattr(managed_runtime, "_cuda_resolved", None)
    monkeypatch.delenv(managed_runtime.DISABLE_ENV_VAR, raising=False)
    monkeypatch.delenv(managed_runtime.RUNTIME_DIR_ENV_VAR, raising=False)
    monkeypatch.delenv(managed_runtime.CUDA_BACKEND_ENV_VAR, raising=False)
    monkeypatch.delenv(managed_runtime.GPU_ENV_VAR, raising=False)


def _resolution_spy(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record artifact-source access instead of raising on it.

    A stub that raises proves nothing here: ``managed_whisper_cuda_backend`` catches ``Exception``
    to degrade to CPU, so it would swallow the failure and still return ``None`` — the assertion
    would pass with the gate REMOVED. Recording the call and asserting the list is empty is immune
    to that, which a mutation check (deleting the gate) confirms.
    """

    calls: list[str] = []

    def _record(target: str, **_kwargs: object) -> Path:
        calls.append(target)
        return Path("/nonexistent/libggml-cuda.so")

    monkeypatch.setattr(managed_runtime, "resolve_release_file", _record)
    return calls


def test_cuda_backend_needs_a_device_not_a_provider_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CPU-only host never probes the bucket: the device count is asked first."""

    import chowder.accel as accel

    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 0)
    calls = _resolution_spy(monkeypatch)
    assert managed_runtime.managed_whisper_cuda_backend() is None
    assert calls == []


def test_cuda_backend_honours_the_gpu_opt_out_before_downloading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``CHOWDER_WHISPER_GPU`` is a live opt-out, not an ignored pre-release alias.

    It was the latter until Chowder began resolving the whisper.cpp runtime itself. The promotion
    is deliberate and mirrors ``CHOWDER_LLAMA_GPU``: same spelling, same opt-out semantics, checked
    before the device probe so the bucket is never touched. `src/config.rs` records it.
    """

    import chowder.accel as accel

    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 4)
    monkeypatch.setenv(managed_runtime.GPU_ENV_VAR, "0")
    calls = _resolution_spy(monkeypatch)
    assert managed_runtime.managed_whisper_cuda_backend() is None
    assert calls == [], "the opt-out must stop resolution, not merely discard its result"


def test_cuda_backend_override_outranks_the_managed_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An explicit backend wins without a device probe, mirroring the runtime-dir override."""

    override = tmp_path / "libggml-cuda.so"
    override.write_bytes(b"\0")
    monkeypatch.setenv(managed_runtime.CUDA_BACKEND_ENV_VAR, str(override))
    calls = _resolution_spy(monkeypatch)
    assert managed_runtime.managed_whisper_cuda_backend() == override
    assert calls == []


def test_managed_runtime_opt_out_short_circuits_before_the_artifact_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hermeticity opt-out the test suite relies on must stop resolution, not just fail it."""

    monkeypatch.setenv(managed_runtime.DISABLE_ENV_VAR, "0")
    calls = _resolution_spy(monkeypatch)
    assert managed_runtime.managed_whisper_runtime() is None
    assert managed_runtime.managed_whisper_cuda_backend() is None
    assert calls == []


@pytest.mark.parametrize("backend", [False, True], ids=["runtime", "cuda-artifact"])
def test_cancelled_acquisition_is_retryable_and_success_is_shared(monkeypatch, tmp_path, backend):
    from chowder._cancel import QueryCancelledError

    monkeypatch.setattr(managed_runtime, "_platform_key", lambda: "test-platform")
    monkeypatch.setattr(managed_runtime, "_cuda_backend_wanted", lambda: True)
    calls = []
    cancelled = QueryCancelledError("cancelled fixture acquisition")

    def resolve(*args, **kwargs):
        calls.append((args, kwargs))
        if len(calls) == 1:
            raise cancelled
        return tmp_path if backend else SimpleNamespace(root=tmp_path)

    monkeypatch.setattr(
        managed_runtime, "resolve_release_file" if backend else "resolve_release_target", resolve
    )
    acquire = (
        managed_runtime.managed_whisper_cuda_backend
        if backend
        else managed_runtime.managed_whisper_runtime
    )
    with pytest.raises(QueryCancelledError) as raised:
        acquire()
    assert raised.value is cancelled
    assert acquire() == tmp_path
    assert acquire() == tmp_path
    assert len(calls) == 2
