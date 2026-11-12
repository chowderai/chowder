"""Domain-neutral identity for the ONNX Runtime library used by native sessions.

The separately importable Python ``onnxruntime`` wheel is not authoritative: Chowder's Rust
sessions load the library selected by ``ORT_DYLIB_PATH``, or the managed CUDA runtime chosen by
:mod:`chowder.runtime.onnx_cuda_runtime` immediately before the first load.  Keeping this adapter in
``runtime`` lets both domain-neutral accelerator policy and the PDF planner consume the same native
fact without inverting the ``accel -> pdf`` dependency boundary.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from chowder.runtime.artifact_identity import _hash_file

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OnnxRuntimeIdentity:
    version: str
    build_info: str | None
    available_providers: tuple[str, ...]
    library_path: str | None
    library_sha256: str | None
    #: The release-managed CUDA runtime when native sessions load it (its CUDA provider differs
    #: from the wheel's while ``library_sha256`` does not), else ``None``.
    managed_cuda_runtime: dict[str, Any] | None = None

    def fingerprint_material(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "build_info": self.build_info,
            "available_providers": list(self.available_providers),
            "library_path": self.library_path,
            "library_sha256": self.library_sha256,
            "managed_cuda_runtime": self.managed_cuda_runtime,
        }

    def status(self) -> dict[str, Any]:
        return self.fingerprint_material()


def _sha256(path: Path) -> str | None:
    # Same streaming digest as artifact identity; only the error contract differs — the library
    # fingerprint is best-effort (None), while an artifact hash must propagate the failure.
    try:
        return _hash_file(str(path))
    except OSError:
        return None


@lru_cache(maxsize=1)
def runtime_identity() -> OnnxRuntimeIdentity:
    """Describe the exact process-frozen ONNX Runtime library used by Rust.

    The first call chooses that library: the managed CUDA runtime is selected, and acquired if
    needed, before the native identity query loads ONNX Runtime.
    """

    from chowder._native import onnx_runtime_identity
    from chowder.runtime.onnx_cuda_runtime import select_onnx_runtime_library

    selection = select_onnx_runtime_library()
    if selection.library is not None:
        from chowder._native import configure_onnx_runtime_library

        configure_onnx_runtime_library(selection.library)
    native = json.loads(onnx_runtime_identity())
    # The loader's own answer when the native side reports it: a library ONNX Runtime had already
    # loaded before the selection above wins over the selection, and must be what is reported.
    library = native.get("library_path") or selection.library or os.environ.get("ORT_DYLIB_PATH")
    library_path = str(Path(library).resolve()) if library else None
    managed = selection.managed
    if managed is not None and (
        library_path is None or library_path != str(Path(str(selection.library)).resolve())
    ):
        _log.info(
            "managed ONNX Runtime CUDA runtime was selected after ONNX Runtime loaded %s",
            library_path,
        )
        managed = None
    return OnnxRuntimeIdentity(
        version=str(native["version"]),
        build_info=str(native["build_info"]) if native.get("build_info") else None,
        available_providers=tuple(str(value) for value in native["available_providers"]),
        library_path=library_path,
        library_sha256=_sha256(Path(library_path)) if library_path else None,
        managed_cuda_runtime=managed,
    )


__all__ = ["OnnxRuntimeIdentity", "runtime_identity"]
