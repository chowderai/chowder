"""Resolve and verify the managed whisper.cpp runtime through the release catalog.

Use explicit-or-catalog-pinned selection, including verified offline installs.
Resolved paths configure the native loader before identity resolution; launch
planning fingerprints the runtime without mutating the process environment.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from chowder._cancel import QueryCancelledError
from chowder._config import env_opt_out
from chowder.runtime.artifact_progress import current_artifact_progress
from chowder.runtime.release_catalog import (
    current_host_selectors,
    release_catalog,
    resolve_release_file,
    resolve_release_target,
)

#: The bundle: libwhisper, libggml, libggml-base, and every CPU backend variant.
RUNTIME_TARGET = "runtime.whisper-cpp"
#: Its own lazy target, exactly as ``runtime.llama-cuda-backend`` is — only a host with a visible
#: device pays for it, and the base bundle serves on CPU when it is absent.
CUDA_BACKEND_TARGET = "runtime.whisper-cuda-backend"

#: Names a DIRECTORY (the bundle is several libraries), unlike llama's which names one binary.
RUNTIME_DIR_ENV_VAR = "CHOWDER_WHISPER_RUNTIME_DIR"
#: Names a FILE, mirroring ``CHOWDER_LLAMA_CUDA_BACKEND``.
CUDA_BACKEND_ENV_VAR = "CHOWDER_WHISPER_CUDA_BACKEND"
#: Opt-out for hermetic tests and users who never want network resolution here.
DISABLE_ENV_VAR = "CHOWDER_MANAGED_WHISPER_RUNTIME"
#: Backend-specific GPU opt-out, mirroring ``CHOWDER_LLAMA_GPU``.
GPU_ENV_VAR = "CHOWDER_WHISPER_GPU"

_log = logging.getLogger(__name__)

_runtime_resolved: Path | None = None
_runtime_attempted = False
_runtime_lock = threading.Lock()
_cuda_resolved: Path | None = None
_cuda_attempted = False
_cuda_lock = threading.Lock()


def _platform_key() -> str | None:
    try:
        return release_catalog().select(RUNTIME_TARGET, current_host_selectors()).id
    except Exception:
        return None


def managed_whisper_runtime() -> Path | None:
    """The bundle directory for this host, acquiring it on first call; ``None`` when unavailable.

    ``None`` leaves the native loader unavailable; it never searches for system or developer
    builds. Single-flight per process, and a failure is not retried until the next process: the
    native library selection is process-frozen. Explicit prefetch can retry acquisition;
    query cancellation does not become a cached acquisition failure.
    """

    global _runtime_resolved, _runtime_attempted
    override = os.environ.get(RUNTIME_DIR_ENV_VAR)
    if override:
        return Path(override)
    if not env_opt_out(DISABLE_ENV_VAR):
        return None
    with _runtime_lock:
        if _runtime_attempted:
            return _runtime_resolved
        _runtime_attempted = True
        key = _platform_key()
        if key is None:
            return None
        try:
            resolved = resolve_release_target(
                RUNTIME_TARGET,
                variant_id=key,
                progress=current_artifact_progress(),
            )
            _runtime_resolved = resolved.root
        except QueryCancelledError:
            # Cancellation belongs to this execution, not the process-wide result.
            _runtime_attempted = False
            raise
        except Exception as exc:
            _log.info(
                "chowder: managed whisper.cpp runtime unavailable (%s: %s); set %s to a directory "
                "containing the intended libwhisper bundle, or restore access to the pinned "
                "artifact.",
                type(exc).__name__,
                exc,
                RUNTIME_DIR_ENV_VAR,
            )
            _runtime_resolved = None
        return _runtime_resolved


def _cuda_backend_wanted() -> bool:
    """Machine AND policy must agree, and the device probe comes first so a CPU-only host never
    touches the artifact source at all."""
    if not env_opt_out(GPU_ENV_VAR):
        return False
    from chowder.accel import _cuda_device_count

    try:
        return _cuda_device_count() > 0
    except Exception:  # pragma: no cover - a probe failure is simply "no usable device"
        return False


def managed_whisper_cuda_backend() -> Path | None:
    """The accelerator backend file for this host; ``None`` leaves transcription on CPU."""

    global _cuda_resolved, _cuda_attempted
    override = os.environ.get(CUDA_BACKEND_ENV_VAR)
    if override:
        return Path(override)
    if not env_opt_out(DISABLE_ENV_VAR) or not _cuda_backend_wanted():
        return None
    with _cuda_lock:
        if _cuda_attempted:
            return _cuda_resolved
        _cuda_attempted = True
        key = _platform_key()
        if key is None:
            return None
        try:
            _cuda_resolved = resolve_release_file(
                CUDA_BACKEND_TARGET,
                variant_id=key,
                # The variant ships whisper.cpp's license too, so the backend must be selected by
                # role; without this the target is "not a single file" and resolution fails.
                role="backend",
                progress=current_artifact_progress(report_verification=False),
            )
        except QueryCancelledError:
            _cuda_attempted = False
            raise
        except Exception as exc:
            _log.info(
                "chowder: managed whisper.cpp CUDA backend unavailable (%s: %s); transcription "
                "will run on CPU. Set %s to point at a self-built libggml-cuda.so.",
                type(exc).__name__,
                exc,
                CUDA_BACKEND_ENV_VAR,
            )
            _cuda_resolved = None
        return _cuda_resolved


def prefetch_whisper_runtime() -> Path:
    """Acquire the runtime NOW, raising on failure — the deployment-time verb.

    For CI images and Docker build steps that want the download at a chosen moment rather than the
    first query. Unlike :func:`managed_whisper_runtime`, failure here is an error: a prefetch that
    cannot fetch should fail the step that requested it, including the opt-out, because downloading
    an artifact the resolver would then refuse to use is not a success.
    """
    global _runtime_resolved, _runtime_attempted
    if not env_opt_out(DISABLE_ENV_VAR):
        raise RuntimeError(
            f"{DISABLE_ENV_VAR} disables the managed whisper.cpp runtime; unset it to prefetch"
        )
    key = _platform_key()
    if key is None:
        raise RuntimeError("no managed whisper.cpp runtime artifact for this platform")
    with _runtime_lock:
        if _runtime_resolved is not None:
            return _runtime_resolved
        resolved = resolve_release_target(
            RUNTIME_TARGET,
            variant_id=key,
            progress=current_artifact_progress(),
        )
        _runtime_resolved = resolved.root
        _runtime_attempted = True
        return _runtime_resolved
