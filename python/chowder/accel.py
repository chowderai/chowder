"""Hardware-accelerator detection for chowder's native ONNX model seams.

The engine runs several ONNX models (heron layout, TATR, triage, RapidOCR det/rec), each
owning its ``ort::Session`` in Rust. This module owns the accelerator POLICY for the models that can
use one — in practice **heron**, the parse vision model: ``_resolve_native_accel`` auto-detects an
available accelerator (Apple CoreML / NVIDIA CUDA), honors ``CHOWDER_ACCEL``, and maps the choice to
an accelerator choice consumed by the shared ONNX planner. Native inference receives the resolved
provider/session plan, not a second accelerator directive. Acceleration is NOT universally a
win (measured on Apple Silicon): heron is ~2.8× faster with effective CoreML partitioning, so it
opts in (``coreml_ok``/``cuda_ok`` both true). A post-PR ONNX Runtime 1.26 recheck found **TATR**
still errors on CoreML init; **triage**/**det**/**rec** are 1.91×/2.05×/2.70× slower, with Core ML
placing the profiled OCR plan on its CPU device even under ``CPUAndGPU``. They therefore remain
CPU-only in the ONNX provider policy. Apple-Silicon OCR separately uses RapidOCR's official MNN
graphs through the native Rust+C++ MNN bridge; see ``src/pdf/models/mnn_ocr.rs``. Under CUDA every
parse ONNX model opts in: **triage** and **TATR** with byte-identical output, **det**/**rec** with
single-character flips that the OpenDataLoader gate measured as negligible. The per-model sets live
in ``chowder.pdf.onnx_runtime``. This is the accelerator authority for the parse models that
benefit, not a universal one.

llama.cpp models (``infer``) already auto-use Metal/CUDA via ``-ngl``; this module is the
ONNX-side equivalent. Stays domain-neutral (no ``chowder.pdf`` import) — it's pure ``onnxruntime``.

Env override: ``CHOWDER_ACCEL`` = ``auto`` (default) / ``cpu`` (force CPU — pin the bench/CI here
for
a bit-exact score gate) / ``coreml`` / ``cuda``. Automatic policy leaves thread counts to
onnxruntime's pool (measured better than forcing a count); explicit session settings live in
``OnnxRuntimeConfig``. DataFusion query parallelism is a separate Rust-side knob
(``CHOWDER_TARGET_PARTITIONS``).
"""

from __future__ import annotations

import enum
import os
import threading
import warnings
from pathlib import Path

#: Read the accelerator override at call time so late environment changes take effect.
ACCEL_ENV_VAR = "CHOWDER_ACCEL"

_COREML_PROVIDER = "CoreMLExecutionProvider"
_CUDA_PROVIDER = "CUDAExecutionProvider"

#: Process-wide preload state, guarded by _cuda_preload_lock. Concurrent engines must wait
#: for dlopen to finish before creating sessions; preloading is attempted only once.
_cuda_preloaded = False
_cuda_preload_lock = threading.Lock()


class Accelerator(enum.Enum):
    """The accelerator chowder should use for ONNX inference (CPU is implied as the fallback)."""

    NONE = "none"
    COREML = "coreml"
    CUDA = "cuda"


def _coreml_cache_dir(variant: str) -> Path:
    """Compiled CoreML cache for one session configuration.

    CoreML's own model key does not include every execution-provider option. Keeping dynamic Heron
    artifacts apart from the retired static-shape configuration prevents an old cache from
    silently restoring the 25/949-node partial-offload regression.
    """
    from chowder._cache._paths import coreml_cache_root

    return coreml_cache_root() / variant


def _preload_cuda_libs() -> None:
    """Make onnxruntime's CUDA / cuDNN shared libraries loadable BEFORE the first session is built.

    ``onnxruntime-gpu``'s ``CUDAExecutionProvider`` ``dlopen``s ``libcudnn.so.9`` (plus cuBLAS and
    cudart) at session init, but the pip ``nvidia-*-cu12`` wheels drop those under
    ``site-packages/nvidia/*/lib`` — **not** on the loader path. So a bare install *lists* the
    provider yet fails to *load* it, and the symptom is the worst kind: ``get_available_providers``
    reports CUDA, ``detect_accelerator()`` returns ``CUDA``, and the session then falls back to CPU
    with only a stderr log — ``libcudnn.so.9: cannot open shared object file``. It does not raise.
    Preloading resolves those libraries into the process first, so registration and the run succeed.

    This is onnxruntime's own ``preload_dlls`` (added in 1.21, and the floor here is 1.22), NOT a
    hand-rolled ``ctypes`` walk of ``site-packages/nvidia``: it already knows the per-wheel layout
    and the PyTorch-compatibility rules, so reimplementing it would fork that knowledge and rot.

    Because the loader is process-global, one call also fixes the RUST seams — ``ort`` with
    ``load-dynamic`` ``dlopen``s the very same libraries for the native model sessions. Idempotent
    and best-effort BY CONSTRUCTION, not just by intent: ``preload_dlls`` catches every per-library
    load failure internally, prints a diagnostic, and returns ``None`` — it does not raise for a
    missing or unloadable library, so failure CANNOT be detected here. Truthfulness is enforced one
    layer down instead: the native CUDA registration is strict (``error_on_failure``), so a preload
    that quietly did nothing becomes a recorded ``fallback_reason`` with ``effective: "cpu"``,
    never a CPU session labeled ``cuda``.

    Single-flight under ``_cuda_preload_lock``: concurrent Engines resolving CUDA plans must not
    build sessions while the first caller is still mid-``dlopen``, so waiters block until the one
    attempt (successful or not) completes, and the attempt is never retried.

    Called from ``resolve_onnx_runtime`` when the FINAL provider list includes CUDA — the one point
    both the automatic path (via :func:`_resolve_native_accel`) and the explicit
    ``OnnxRuntimeConfig(providers=...)`` path converge on before a native session is built. Gating
    on that resolved list rather than on provider availability keeps two properties: a box that
    resolved to CPU loads no CUDA libraries, and pure status queries (which call
    :func:`_resolve_native_accel` for the decision alone) pay nothing.
    """
    global _cuda_preloaded
    with _cuda_preload_lock:
        if _cuda_preloaded:
            return
        try:
            import onnxruntime as ort
        except ImportError as exc:
            _cuda_preloaded = True
            # Native runtime discovery can succeed even when the Python package is unavailable.
            warnings.warn(
                f"cannot import onnxruntime for the CUDA library preload ({exc}); ONNX inference "
                "may fall back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        # Required by the supported runtime floor. An absent API is not a
        # completed preload attempt and must not make later calls silently pass.
        preload = ort.preload_dlls
        _cuda_preloaded = True
        try:
            preload(cuda=True, cudnn=True)
        except RuntimeError as exc:
            # Upstream swallows library-load failures; native registration reports them.
            # Warn if the helper’s contract changes rather than failing plan resolution.
            warnings.warn(
                f"CUDA library preload raised ({exc}); ONNX inference may fall back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )


def _available_providers() -> tuple[str, ...]:
    # Query the same runtime identity that native sessions execute.
    from chowder.runtime.onnx_identity import runtime_identity

    return runtime_identity().available_providers


def _cuda_runtime_lib_dirs() -> list[str]:
    """Directories holding the CUDA runtime shared libs the ``chowder[cuda]`` wheels ship —
    sorted, and only those that exist.

    Import-free (``find_spec``, never ``import nvidia``), matching ``chowder/_ort.py``'s
    resolution convention, and ``[]`` on any box without the wheels.
    """
    import importlib.util

    spec = importlib.util.find_spec("nvidia")
    roots = (spec.submodule_search_locations or ()) if spec is not None else ()
    # `nvidia` is a namespace package, so sort across all roots for deterministic precedence.
    return sorted(str(lib) for root in roots for lib in Path(root).glob("*/lib") if lib.is_dir())


#: Cache the device count: CUDA contexts pin driver state for the process lifetime.
_cuda_devices: int | None = None


def _cuda_device_count() -> int:
    """How many CUDA devices this process can actually use. ``0`` is the load-bearing answer.

    This exists because the provider list answers the wrong question — and on Linux x86-64, where
    ``onnxruntime-gpu`` is chowder's ONE ONNX Runtime distribution, it answers it wrong on every
    CPU-only box: ``get_available_providers()`` listing ``CUDAExecutionProvider`` is a fact about
    the INSTALLED WHEEL, not the machine. Asking the CUDA runtime directly is the only check that
    describes the hardware.

    ``cudaGetDeviceCount`` via ctypes on the runtime library the ``chowder[cuda]`` wheels ship
    (falling back to a system copy). It respects ``CUDA_VISIBLE_DEVICES`` (masked ⇒
    ``cudaErrorNoDevice``) and creates no context. Any failure — no library, no driver, error
    status — is 0: if libcudart itself cannot be loaded and queried here, the CUDA provider could
    not have loaded it either.
    """
    global _cuda_devices
    if _cuda_devices is not None:
        return _cuda_devices
    import ctypes

    candidates = [
        str(lib) for d in _cuda_runtime_lib_dirs() for lib in sorted(Path(d).glob("libcudart.so.*"))
    ]
    candidates += ["libcudart.so.13", "libcudart.so.12"]  # system installs, newest first
    count = 0
    for candidate in candidates:
        try:
            cudart = ctypes.CDLL(candidate)
        except OSError:
            continue
        n = ctypes.c_int(0)
        if cudart.cudaGetDeviceCount(ctypes.byref(n)) == 0:
            count = max(n.value, 0)
            break
        # An incompatible system runtime does not invalidate a later bundled candidate.
    _cuda_devices = count
    return count


def detect_accelerator() -> Accelerator:
    """The accelerator to use for ONNX inference, honoring ``CHOWDER_ACCEL``.

    ``auto`` prefers CUDA (discrete GPU), then CoreML (Apple Silicon), else CPU. Automatic CUDA
    needs BOTH facts: the wheel (provider present) AND the machine (a visible device) — the
    provider alone is a statement about what was pip-installed, and with ``onnxruntime-gpu`` as
    the sole Linux x86-64 distribution every CPU-only box lists it. CoreML needs no device check;
    the platform tag IS the hardware statement.

    Explicit ``CHOWDER_ACCEL=cuda`` deliberately skips the device gate: the user is overriding
    automatic policy, so chowder attempts CUDA strictly and the failure surfaces as a recorded
    ``fallback_reason`` with ``effective: "cpu"`` — a truthful answer, where silently resolving
    the override to NONE would hide why nothing was tried."""
    mode = os.environ.get(ACCEL_ENV_VAR, "auto").strip().lower()
    if mode == "cpu":
        return Accelerator.NONE
    available = _available_providers()
    if mode == "cuda":
        return Accelerator.CUDA if _CUDA_PROVIDER in available else Accelerator.NONE
    if mode == "coreml":
        return Accelerator.COREML if _COREML_PROVIDER in available else Accelerator.NONE
    if _CUDA_PROVIDER in available and _cuda_device_count() > 0:
        return Accelerator.CUDA
    if _COREML_PROVIDER in available:
        return Accelerator.COREML
    return Accelerator.NONE


def _resolve_native_accel(coreml_ok: bool, cuda_ok: bool) -> str:
    """Resolve the ``coreml``/``cuda``/``cpu`` directive the native model session takes.

    ``coreml_ok`` / ``cuda_ok`` declare whether THIS model benefits from an accelerator (Heron sets
    both true; TATR/triage/OCR retain their measured CPU policy for CoreML, while CUDA
    eligibility follows the model policy). Explicit provider selection lives
    only in :class:`chowder.OnnxRuntimeConfig`; this function is automatic policy, not a second
    override surface. Diagnostics also call it to select policy;
    :func:`_preload_cuda_libs` fires later, where the final provider list is known. The one
    process-wide effect it can reach is the first native ONNX Runtime load, which selects (and on a
    cold cache acquires) the library; see :mod:`chowder.runtime.onnx_cuda_runtime`.
    """
    accel = detect_accelerator()
    if accel is Accelerator.CUDA and cuda_ok:
        return "cuda"
    if accel is Accelerator.COREML and coreml_ok:
        return "coreml"
    return "cpu"
