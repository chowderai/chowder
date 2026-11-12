"""Hardware-aware worker windows for the document parse pipeline.

The ONNX launch plan owns model-session concurrency. This companion profile sizes the page work
around those sessions: assembly, the pdfium probe, and out-of-process rendering. One coordinated
profile matters because independently deriving every stage from ``os.cpu_count()`` multiplies the
same CPU and memory budget.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from chowder.pdf.onnx_contracts import OnnxWorkload
from chowder.runtime.hardware import HardwareProfile

_GIB = 1 << 30
_MIB = 1 << 20
_MAX_PAGE_WINDOW = 8

# Measured fixed and incremental resident sets. Apple Silicon shares model and image memory in one
# address space: on the 16 GiB M2 Pro, one in-flight page peaked at 1.87 GiB and windows 1 -> 5
# added 16-40 MiB/page on text and scanned slices; 256 MiB/page keeps a wide safety margin. The
# Linux/CUDA measured 7.1 GiB total at eight workers after capping glibc arenas, with roughly
# 0.2 GiB of incremental RSS per page. Retain the conservative 6 GiB fixed reserve, but charge
# 256 MiB per page so a 16 GiB host is not needlessly limited to two workers.
_DARWIN_FIXED_BYTES = 2 * _GIB
_DARWIN_PAGE_BYTES = 256 * _MIB
_OTHER_FIXED_BYTES = 6 * _GIB
_OTHER_PAGE_BYTES = 256 * _MIB
_CUDA_FIXED_BYTES = 2 * _GIB
_CUDA_PAGE_BYTES = 512 * _MIB
# Long-lived assembly workers retain ONNX Runtime's per-thread CUDA context for every session they
# have run. On one H100 with the 144 OCR/TATR-bearing OpenDataLoader documents repeated to 2,880
# pages (every worker runs every OCR and TATR session), the parse measured 10,968 MiB with one
# one-shot page worker and 13,520 MiB with eight (about 365 MiB per page). With long-lived workers
# it measured 11,302 / 12,888 / 15,996 / 19,570 / 22,952 MiB at 1 / 2 / 4 / 6 / 8 workers (about
# 1,664 MiB each). A long-lived worker therefore retains about 1.27 GiB beyond its page.
# Persistent workers are budgeted against the measured resident set, not the 2 GiB in-flight
# reserve above, and with margin on both.
#
# _CUDA_MODEL_SESSIONS_RESIDENT_BYTES is the one place that accounts for the device memory of the
# process's model sessions (layout, OCR, TATR, triage and any session pools or pinned shape
# variants). It is charged once per process, since the admitted parses share their sessions. A
# change that keeps more sessions or shapes resident must raise it, or the long-lived worker
# budget will over-commit the device.
#
# Padding triage batches to the plan's batch size on CUDA keeps the triage session's arena at that
# batch's size. A full parse on one H100 measured 14,355 MiB against 13,969 MiB with exact batches
# at one long-lived worker (+386 MiB) and 22,635 against 22,415 at eight, with the same per-worker
# slope, so the resident set rises from 10.5 to 11 GiB (with margin) and the worker state is
# unchanged.
_CUDA_MODEL_SESSIONS_RESIDENT_BYTES = 11 * _GIB
_CUDA_WORKER_STATE_BYTES = 3 * _GIB // 2

_HEAVY_WORKLOADS = (
    OnnxWorkload.DOCUMENT_LAYOUT,
    OnnxWorkload.DOCUMENT_OCR,
    OnnxWorkload.DOCUMENT_TABLE_STRUCTURE,
)
_CPU = "CPUExecutionProvider"
_CUDA = "CUDAExecutionProvider"


@dataclass(frozen=True, slots=True)
class PdfParseSchedulingPlan:
    """Exact worker counts and the resource bounds that selected them."""

    assembly_concurrency: int
    probe_concurrency: int
    render_workers: int
    cpu_window: int
    host_memory_window: int
    accelerator_memory_window: int | None
    assembly_persistent_workers: int | None
    """Long-lived assembly workers that may retain per-thread CUDA state, process-wide: every
    concurrently admitted parse draws on this one budget, and the remaining assembly calls run on
    one-shot threads. ``None`` places no cap (no CUDA, or unknown device memory)."""
    fixed_memory_reserve_bytes: int
    memory_per_in_flight_page_bytes: int
    cpu_heavy_workloads: tuple[str, ...]

    def status(self) -> dict[str, Any]:
        return {
            "source": "hardware_profile",
            "assembly_concurrency": self.assembly_concurrency,
            "probe_concurrency": self.probe_concurrency,
            "render_workers": self.render_workers,
            "cpu_window": self.cpu_window,
            "host_memory_window": self.host_memory_window,
            "accelerator_memory_window": self.accelerator_memory_window,
            "assembly_persistent_workers": self.assembly_persistent_workers,
            "fixed_memory_reserve_bytes": self.fixed_memory_reserve_bytes,
            "memory_per_in_flight_page_bytes": self.memory_per_in_flight_page_bytes,
            "cpu_heavy_workloads": list(self.cpu_heavy_workloads),
        }


def _bounded_memory_window(
    *,
    total: int | None,
    available: int | None,
    fixed: int,
    per_page: int,
) -> int:
    """Return a one-to-eight page window from stable capacity and current headroom."""

    budgets: list[int] = []
    if total is not None and total > 0:
        # A parser is not entitled to the whole host. Even when otherwise idle, retain 40% for the
        # OS, Arrow output, and sibling operators before charging the fixed model set.
        budgets.append(max(0, total * 3 // 5 - fixed))
    if available is not None and available > 0:
        budgets.append(max(0, available - fixed))
    if not budgets:
        return _MAX_PAGE_WINDOW
    return max(1, min(_MAX_PAGE_WINDOW, min(budgets) // per_page))


def _persistent_cuda_workers(
    *, total: int | None, available: int | None, window: int, admitted: int
) -> int:
    """How many assembly workers, across all ``admitted`` concurrent parses of ``window`` pages
    each, may stay alive with their per-thread CUDA state.

    The device budget is the same as the in-flight window's (60% of capacity, and current headroom).
    It is charged once for the measured resident set (model sessions are shared by the process's
    parses) and for every admitted parse's ``window`` pages; each long-lived worker then costs its
    retained per-thread state. The result is one process-wide count, because each parse sizing its
    own share against the whole budget multiplies it by the admission limit. What does not fit runs
    on one-shot threads, as every worker did before reuse, so a small device keeps its page window
    and loses only the reuse.

    This charge sizes only the long-lived workers. The page window itself is still sized per parse
    (``_bounded_memory_window``), so on a small device the admitted parses' pages alone can exceed
    the budget.
    """

    budgets: list[int] = []
    if total is not None and total > 0:
        budgets.append(total * 3 // 5)
    if available is not None and available > 0:
        budgets.append(available)
    workers = window * admitted
    if not budgets:
        return workers
    spare = min(budgets) - _CUDA_MODEL_SESSIONS_RESIDENT_BYTES - workers * _CUDA_PAGE_BYTES
    return max(0, min(workers, spare // _CUDA_WORKER_STATE_BYTES))


def resolve_pdf_parse_scheduling(
    hardware: HardwareProfile,
    providers: Mapping[OnnxWorkload, tuple[str, ...]],
    *,
    admitted_parses: int,
) -> PdfParseSchedulingPlan:
    """Resolve coordinated stage windows from hardware and exact workload provider plans.

    ``admitted_parses`` is the process's parse admission limit: how many parses may run at once
    and share the device."""

    logical_cores = max(1, hardware.cpu_count or hardware.cpu_performance_core_count or 4)
    model_cores = max(
        1,
        min(
            logical_cores,
            hardware.cpu_performance_core_count or hardware.cpu_count or logical_cores,
        ),
    )
    cpu_heavy = tuple(
        workload.value
        for workload in _HEAVY_WORKLOADS
        if providers.get(workload, (_CPU,))[:1] == (_CPU,)
    )

    if len(cpu_heavy) == len(_HEAVY_WORKLOADS):
        # Every heavy model shares the CPU with page orchestration. Leave at least half of the
        # performance/physical cores to ONNX Runtime's pools and cap orchestration at four.
        assembly_cpu = max(1, min(4, model_cores // 2))
        probe_cpu = assembly_cpu
        render_cpu = max(1, min(4, model_cores // 4))
    elif cpu_heavy:
        # CoreML Heron on Apple Silicon still leaves OCR/TATR on CPU. Five page workers plus two
        # render processes was the measured knee on the 6P+4E M2 Pro; reserve one P-core for those
        # model pools while letting probe/render use the logical-core latency budget.
        assembly_cpu = max(1, min(_MAX_PAGE_WINDOW, model_cores - 1))
        probe_cpu = max(1, min(_MAX_PAGE_WINDOW, logical_cores // 2))
        render_cpu = max(1, min(4, logical_cores // 4))
    else:
        # CUDA carries all three heavy workloads. Page glue can use the measured half-logical-core
        # window without taking model-pool cores away from inference.
        assembly_cpu = max(1, min(_MAX_PAGE_WINDOW, logical_cores // 2))
        probe_cpu = assembly_cpu
        render_cpu = max(1, min(4, logical_cores // 4))

    is_apple_silicon = hardware.platform == "darwin" and hardware.machine in {"arm64", "aarch64"}
    fixed_memory = _DARWIN_FIXED_BYTES if is_apple_silicon else _OTHER_FIXED_BYTES
    memory_per_page = _DARWIN_PAGE_BYTES if is_apple_silicon else _OTHER_PAGE_BYTES
    host_memory_window = _bounded_memory_window(
        total=hardware.ram_bytes,
        available=hardware.available_ram_bytes,
        fixed=fixed_memory,
        per_page=memory_per_page,
    )

    uses_cuda = any(plan[:1] == (_CUDA,) for plan in providers.values())
    accelerator_memory_window: int | None = None
    if uses_cuda and (
        hardware.accelerator_memory_bytes is not None
        or hardware.accelerator_available_memory_bytes is not None
    ):
        accelerator_memory_window = _bounded_memory_window(
            total=hardware.accelerator_memory_bytes,
            available=hardware.accelerator_available_memory_bytes,
            fixed=_CUDA_FIXED_BYTES,
            per_page=_CUDA_PAGE_BYTES,
        )

    assembly_limits = [assembly_cpu, host_memory_window]
    if accelerator_memory_window is not None:
        assembly_limits.append(accelerator_memory_window)
    assembly = max(1, min(assembly_limits))
    persistent_workers: int | None = None
    if accelerator_memory_window is not None:
        persistent_workers = _persistent_cuda_workers(
            total=hardware.accelerator_memory_bytes,
            available=hardware.accelerator_available_memory_bytes,
            window=assembly,
            admitted=max(1, admitted_parses),
        )
    probe = max(1, min(probe_cpu, host_memory_window))
    render = max(1, min(render_cpu, host_memory_window))
    return PdfParseSchedulingPlan(
        assembly_concurrency=assembly,
        probe_concurrency=probe,
        render_workers=render,
        cpu_window=assembly_cpu,
        host_memory_window=host_memory_window,
        accelerator_memory_window=accelerator_memory_window,
        assembly_persistent_workers=persistent_workers,
        fixed_memory_reserve_bytes=fixed_memory,
        memory_per_in_flight_page_bytes=memory_per_page,
        cpu_heavy_workloads=cpu_heavy,
    )


__all__ = ["PdfParseSchedulingPlan", "resolve_pdf_parse_scheduling"]
