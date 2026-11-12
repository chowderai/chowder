"""Choose the ONNX Runtime library native sessions load: the wheel's or the managed CUDA runtime.

On a Linux x86-64 host with a visible CUDA device, native sessions load a release-managed copy of
the pinned ``onnxruntime-gpu`` runtime whose CUDA execution provider keeps built cuDNN convolution
plans by shape instead of rebuilding them on every shape change
(``vendor/onnxruntime/PROVENANCE.txt``). Its core library and provider bridge are the
wheel's own bytes; only the CUDA provider differs, and a cached plan is the plan a rebuild makes,
so results are unchanged.

The library is process-frozen at the first native ONNX Runtime use, so the choice is made once,
immediately before :func:`chowder.runtime.onnx_identity.runtime_identity` loads it. The managed
runtime is used only when every condition holds: the caller did not choose ``ORT_DYLIB_PATH``,
``CHOWDER_MANAGED_ONNX_CUDA_RUNTIME`` is not off, ``CHOWDER_ACCEL`` is not ``cpu``, the packaged
release catalog has a variant for this host, a CUDA device is visible, and the installed wheel's
core library is byte-identical to the one the managed runtime ships. Otherwise the wheel's library
loads exactly as before. Falling back changes speed only, never results, transport security or
whether queries run, so it is logged rather than warned.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from chowder._config import env_opt_out
from chowder.runtime.artifact_identity import _hash_file
from chowder.runtime.artifact_progress import current_artifact_progress
from chowder.runtime.model_artifact import ArtifactResolutionError
from chowder.runtime.release_catalog import (
    current_host_selectors,
    release_catalog,
    resolve_release_target,
)

#: The release target: the wheel's core runtime and provider bridge plus the patched CUDA provider.
TARGET = "runtime.onnxruntime-cuda"
#: Opt-out for hermetic tests and hosts that must load the wheel's own CUDA provider.
DISABLE_ENV_VAR = "CHOWDER_MANAGED_ONNX_CUDA_RUNTIME"
#: The variant file ORT_DYLIB_PATH names; its digest is the wheel compatibility check.
_RUNTIME_ROLE = "runtime"
#: The file that differs from the wheel.
_PROVIDER_ROLE = "backend"

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OnnxRuntimeLibrarySelection:
    """Which library native ONNX Runtime should load, and why.

    ``library`` is ``None`` when the selection leaves ``ORT_DYLIB_PATH`` in charge.
    ``managed`` identifies the release-managed runtime when it was selected; ``reason`` says why it
    was not.
    """

    library: str | None
    managed: dict[str, Any] | None
    reason: str | None


def _unselected(reason: str) -> OnnxRuntimeLibrarySelection:
    return OnnxRuntimeLibrarySelection(library=None, managed=None, reason=reason)


def select_onnx_runtime_library() -> OnnxRuntimeLibrarySelection:
    """Resolve the managed CUDA runtime when this host should load it; never raises on fallback.

    Downloads on a cold cache (query cancellation propagates and is not remembered); a verified
    install is reused offline. Callers memoize the result with the process-frozen library choice.
    """

    from chowder._ort import discovered_wheel_library
    from chowder.accel import ACCEL_ENV_VAR, _cuda_device_count

    wheel_library = discovered_wheel_library()
    if wheel_library is None:
        return _unselected("ORT_DYLIB_PATH was chosen by the caller")
    if not env_opt_out(DISABLE_ENV_VAR):
        return _unselected(f"{DISABLE_ENV_VAR} is off")
    if os.environ.get(ACCEL_ENV_VAR, "auto").strip().lower() == "cpu":
        return _unselected(f"{ACCEL_ENV_VAR}=cpu")
    catalog = release_catalog()
    if TARGET not in catalog.targets:
        return _unselected("this release has no managed ONNX Runtime CUDA runtime")
    try:
        variant = catalog.select(TARGET, current_host_selectors())
    except RuntimeError:
        return _unselected("no managed ONNX Runtime CUDA runtime for this platform")
    if _cuda_device_count() == 0:
        return _unselected("no visible CUDA device")
    runtime_files = [item for item in variant.files if item.role == _RUNTIME_ROLE]
    provider_files = [item for item in variant.files if item.role == _PROVIDER_ROLE]
    if len(runtime_files) != 1 or len(provider_files) != 1:
        return _unselected(f"release target {TARGET!r} lacks one runtime and one provider file")
    try:
        wheel_sha256 = _hash_file(wheel_library)
    except OSError as exc:
        return _unselected(f"cannot read the installed ONNX Runtime library: {exc}")
    if wheel_sha256 != runtime_files[0].sha256:
        reason = (
            "the installed onnxruntime library differs from the build the managed CUDA runtime "
            "was produced from"
        )
        _log.info("managed ONNX Runtime CUDA runtime not used: %s (%s)", reason, wheel_library)
        return _unselected(reason)

    try:
        resolved = resolve_release_target(
            TARGET, variant_id=variant.id, progress=current_artifact_progress()
        )
    except ArtifactResolutionError as exc:
        _log.info(
            "managed ONNX Runtime CUDA runtime unavailable (%s); native sessions load %s",
            exc,
            wheel_library,
        )
        return _unselected(f"managed runtime unavailable: {exc}")
    managed = {
        "target": TARGET,
        "variant": resolved.variant.id,
        "catalog_version": resolved.catalog_version,
        "provider_sha256": provider_files[0].sha256,
    }
    library = str(resolved.file(_RUNTIME_ROLE))
    _log.info("native ONNX Runtime sessions use the managed CUDA runtime %s", library)
    return OnnxRuntimeLibrarySelection(library=library, managed=managed, reason=None)


__all__ = [
    "DISABLE_ENV_VAR",
    "TARGET",
    "OnnxRuntimeLibrarySelection",
    "select_onnx_runtime_library",
]
