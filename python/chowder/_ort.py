"""Locate the shared ONNX Runtime library for Rust's dynamic ``ort`` bindings.

Prefer an explicit ``ORT_DYLIB_PATH``; otherwise locate the library in the core
``onnxruntime`` wheel without importing it. Sharing one library avoids duplicate
runtime pools and kernel-version differences. Chowder import performs this discovery
and sets ``ORT_DYLIB_PATH`` when a library is found, without importing ``onnxruntime``.
Only loading and initializing the native runtime are deferred.

The original triage CNN benchmark (1×3×224×224 input, 10-core host) measured
1.96 ms/inference with the wheel runtime versus 4.85 ms with ort's prebuilt
static runtime (~2.5× slower). The latter stayed flat across intra-op thread
counts 1–10, near the wheel's single-threaded 5.45 ms. Sharing the wheel runtime
also removed ~70 MB from the extension. These are historical measurements,
not performance guarantees for other runtime versions or hosts.
"""

from __future__ import annotations

import importlib.util
import os
import warnings
from pathlib import Path

_DYLIB_PATTERNS = ("libonnxruntime.*dylib", "libonnxruntime.so*", "onnxruntime.dll")

#: C-ABI version required by Rust ort; keep aligned with the onnxruntime floor in pyproject.toml.
_MIN_RUNTIME = (1, 22)

#: The wheel library this module exported as ``ORT_DYLIB_PATH``; ``None`` until discovery sets it.
_discovered: str | None = None


def _warn_if_unsupported(path: str) -> None:
    """Say something useful BEFORE the runtime is loaded, if it's too old for the Rust binding.

    Without this the first symptom is a PyO3 ``PanicException`` from inside the OCR stage, several
    layers below anything the user controls. The version comes from the package metadata rather
    than by importing ``onnxruntime`` — this must stay import-free. Both distribution names are
    probed (via the one probe, :func:`_recorded_ort_distributions`), and the OLDEST recorded
    version governs: the CPU and GPU distributions share one package directory (last install
    wins), so in a contaminated dual-recorded environment metadata cannot say which distribution
    owns the dylib just resolved — if ANY recorded version is below the floor, the too-old
    runtime may be the one that loads.
    """
    parsed: list[tuple[tuple[int, ...], str, str]] = []
    for name, raw in _recorded_ort_distributions():
        try:
            parsed.append((tuple(int(p) for p in raw.split(".")[:2]), name, raw))
        except ValueError:
            continue
    if not parsed:
        return
    parts, name, raw = min(parsed)
    if parts < _MIN_RUNTIME:
        major, minor = _MIN_RUNTIME
        warnings.warn(
            f"{name} {raw} at {path} is older than the {major}.{minor} required by chowder's "
            "native model seams (parse, OCR, embed) — they will FAIL, not degrade. Upgrade with "
            f"`pip install -U '{name}>={major}.{minor}'`.",
            RuntimeWarning,
            stacklevel=2,
        )


def _recorded_ort_distributions() -> list[tuple[str, str]]:
    """``(name, version)`` for every ONNX Runtime distribution package METADATA says is installed.

    The ONE probe (import-free) every diagnosis in this module derives from, so the
    distribution-name list exists exactly once.
    """
    from importlib.metadata import PackageNotFoundError, version

    recorded = []
    for distribution in ("onnxruntime", "onnxruntime-gpu"):
        try:
            recorded.append((distribution, version(distribution)))
        except PackageNotFoundError:
            continue
    return recorded


def _diagnose_missing_runtime() -> None:
    """Name the one repairable cause of a missing runtime: the recorded-but-absent install.

    Chowder's dependency shape keeps exactly one ONNX Runtime distribution per platform, so this
    state means the environment was contaminated from outside — a manual install of the other
    distribution deleted the shared ``onnxruntime/`` package directory on its way out, while
    metadata stayed recorded and later syncs consider the requirement satisfied. From here that is
    distinguishable from "never installed": metadata exists, the package does not. Say the repair
    now, at the seam that noticed, instead of letting the native model seams fail several layers
    down with a generic missing-runtime error.
    """
    recorded = [name for name, _ in _recorded_ort_distributions()]
    if recorded:
        distributions = " and ".join(recorded)
        repair = recorded[-1]
        warnings.warn(
            f"{distributions} recorded as installed but the onnxruntime package directory is "
            "missing — the CPU and GPU distributions share one directory, and "
            "installing/uninstalling the one chowder does not depend on deleted it. Repair by "
            f"force-reinstalling chowder's runtime: `uv sync --reinstall-package {repair}` / "
            f"`pip install --force-reinstall {repair}`. Later syncs will NOT self-repair.",
            RuntimeWarning,
            stacklevel=2,
        )


def _warn_if_contaminated() -> None:
    """Both distributions recorded at once is external contamination — say so before it bites.

    Chowder depends on exactly one ONNX Runtime distribution per platform; the second one arrives
    only from a manual install, and whichever was written LAST owns the shared package directory
    — the classic silent CPU-overwrote-GPU failure. Warn while both are visible rather than after
    an uninstall turns this into the missing-runtime state above.
    """
    recorded = _recorded_ort_distributions()
    if len(recorded) > 1:
        warnings.warn(
            "both onnxruntime and onnxruntime-gpu are installed. They overwrite the same "
            "package directory (last install wins), so the active runtime is accidental. Remove "
            "both, then reinstall chowder so its platform's single runtime owns the environment: "
            "`pip uninstall onnxruntime onnxruntime-gpu && pip install --force-reinstall chowder`.",
            RuntimeWarning,
            stacklevel=2,
        )


def use_wheel_onnxruntime() -> str | None:
    """Set ``ORT_DYLIB_PATH`` to the ``onnxruntime`` wheel's runtime; return the path (or ``None``).

    Idempotent, and never overrides a path the caller already set. ``None`` means the wheel wasn't
    found — the native seams then fail loudly on first use rather than silently running something
    else, which is the right failure for a missing core dependency. The one ``None`` cause with a
    known repair — the recorded-but-absent state the shared CPU/GPU package directory makes
    possible — is diagnosed with the repair command before returning.
    """
    global _discovered
    existing = os.environ.get("ORT_DYLIB_PATH")
    if existing:
        return existing
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or spec.origin is None:
        _diagnose_missing_runtime()
        return None
    capi = Path(spec.origin).parent / "capi"
    for pattern in _DYLIB_PATTERNS:
        # Select the first lexical match deterministically; this is not version ordering.
        for hit in sorted(capi.glob(pattern)):
            os.environ["ORT_DYLIB_PATH"] = str(hit)
            _discovered = str(hit)
            _warn_if_unsupported(str(hit))
            _warn_if_contaminated()
            return str(hit)
    _diagnose_missing_runtime()
    return None


def discovered_wheel_library() -> str | None:
    """The wheel library discovery exported, or ``None`` when the caller chose the runtime.

    ``ORT_DYLIB_PATH`` set before import, or changed after it, is the caller's choice and stays
    authoritative; only a library this module selected may be replaced by Chowder's managed
    runtime (:mod:`chowder.runtime.onnx_cuda_runtime`).
    """
    if _discovered is not None and os.environ.get("ORT_DYLIB_PATH") == _discovered:
        return _discovered
    return None
