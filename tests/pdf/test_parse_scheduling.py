"""Hardware, provider, and memory bounds for PDF stage concurrency."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from chowder.pdf.onnx_contracts import OnnxWorkload
from chowder.pdf.scheduling import resolve_pdf_parse_scheduling
from chowder.runtime.hardware import HardwareProfile

_GIB = 1 << 30
_CPU = ("CPUExecutionProvider",)
_COREML = ("CoreMLExecutionProvider", "CPUExecutionProvider")
_CUDA = ("CUDAExecutionProvider", "CPUExecutionProvider")


def _hardware(**overrides: object) -> HardwareProfile:
    values: dict[str, object] = {
        "platform": "darwin",
        "os_release": "test",
        "machine": "arm64",
        "hardware_model": "Mac14,12",
        "processor": "Apple M2 Pro",
        "ram_bytes": 16 * _GIB,
        "available_ram_bytes": 8 * _GIB,
        "accelerator": "metal",
        "accelerator_devices": ("Apple M2 Pro",),
        "cpu_count": 10,
        "cpu_performance_core_count": 6,
        "host_signature": "test-host",
    }
    values.update(overrides)
    return HardwareProfile(**values)  # type: ignore[arg-type]


def _providers(*, layout: tuple[str, ...] = _COREML) -> dict[OnnxWorkload, tuple[str, ...]]:
    return {
        OnnxWorkload.DOCUMENT_TRIAGE: _CPU,
        OnnxWorkload.DOCUMENT_LAYOUT: layout,
        OnnxWorkload.DOCUMENT_OCR: _CPU,
        OnnxWorkload.DOCUMENT_TABLE_STRUCTURE: _CPU,
    }


def test_m2_pro_coreml_profile_keeps_the_measured_worker_knee() -> None:
    plan = resolve_pdf_parse_scheduling(_hardware(), _providers(), admitted_parses=4)

    assert (plan.assembly_concurrency, plan.probe_concurrency, plan.render_workers) == (5, 5, 2)
    assert plan.host_memory_window == 8
    assert plan.cpu_heavy_workloads == ("document_ocr", "document_table_structure")


def test_available_memory_caps_every_page_worker_class() -> None:
    plan = resolve_pdf_parse_scheduling(
        _hardware(available_ram_bytes=int(2.5 * _GIB)),
        _providers(),
        admitted_parses=4,
    )

    assert plan.host_memory_window == 2
    assert (plan.assembly_concurrency, plan.probe_concurrency, plan.render_workers) == (2, 2, 2)


def test_cpu_only_profile_leaves_physical_cores_to_model_pools() -> None:
    providers = _providers(layout=_CPU)
    hardware = _hardware(
        platform="linux",
        machine="x86_64",
        hardware_model="server",
        processor="server cpu",
        ram_bytes=64 * _GIB,
        available_ram_bytes=48 * _GIB,
        accelerator="cpu",
        accelerator_devices=(),
        cpu_count=16,
        cpu_performance_core_count=8,
    )

    plan = resolve_pdf_parse_scheduling(hardware, providers, admitted_parses=4)

    assert (plan.assembly_concurrency, plan.probe_concurrency, plan.render_workers) == (4, 4, 2)
    assert len(plan.cpu_heavy_workloads) == 3


def test_cuda_memory_is_an_independent_assembly_cap() -> None:
    providers = {workload: _CUDA for workload in OnnxWorkload}
    hardware = _hardware(
        platform="linux",
        machine="x86_64",
        hardware_model="cuda-host",
        processor="server cpu",
        ram_bytes=64 * _GIB,
        available_ram_bytes=48 * _GIB,
        accelerator="cuda",
        accelerator_devices=("small gpu",),
        accelerator_memory_bytes=4 * _GIB,
        accelerator_available_memory_bytes=3 * _GIB,
        cpu_count=16,
        cpu_performance_core_count=8,
    )

    plan = resolve_pdf_parse_scheduling(hardware, providers, admitted_parses=4)

    assert plan.cpu_window == 8
    assert plan.accelerator_memory_window == 1
    assert plan.assembly_concurrency == 1
    assert plan.probe_concurrency == 8
    assert plan.render_workers == 4


def test_16_gib_cuda_host_uses_measured_post_arena_cap_window() -> None:
    providers = {workload: _CUDA for workload in OnnxWorkload}
    hardware = _hardware(
        platform="linux",
        machine="x86_64",
        hardware_model="cuda-host",
        processor="server cpu",
        ram_bytes=16 * _GIB,
        available_ram_bytes=12 * _GIB,
        accelerator="cuda",
        accelerator_devices=("cuda gpu",),
        accelerator_memory_bytes=24 * _GIB,
        accelerator_available_memory_bytes=20 * _GIB,
        cpu_count=16,
        cpu_performance_core_count=8,
    )

    plan = resolve_pdf_parse_scheduling(hardware, providers, admitted_parses=4)

    assert plan.host_memory_window == 8
    assert (plan.assembly_concurrency, plan.probe_concurrency, plan.render_workers) == (8, 8, 4)
    assert plan.memory_per_in_flight_page_bytes == 256 * (1 << 20)


@pytest.mark.parametrize(
    ("device_gib", "admitted", "persistent"),
    [
        (16, 1, 0),
        (24, 1, 0),
        (32, 1, 2),
        (48, 1, 8),
        (80, 1, 8),
        (32, 4, 0),
        (48, 4, 1),
        (80, 4, 14),
    ],
)
def test_cuda_memory_bounds_long_lived_assembly_workers(
    device_gib: int, admitted: int, persistent: int
) -> None:
    """Retained per-thread CUDA state is budgeted per long-lived worker, not per page, and once
    across every admitted parse.

    Every size keeps the eight-page window; only the reuse is bounded. When retained-worker budget
    is insufficient, workers
    run one call each on one-shot threads, as they did before reuse."""
    providers = {workload: _CUDA for workload in OnnxWorkload}
    hardware = _hardware(
        platform="linux",
        machine="x86_64",
        hardware_model="cuda-host",
        processor="server cpu",
        ram_bytes=128 * _GIB,
        available_ram_bytes=120 * _GIB,
        accelerator="cuda",
        accelerator_devices=("cuda gpu",),
        accelerator_memory_bytes=device_gib * _GIB,
        accelerator_available_memory_bytes=(device_gib - 1) * _GIB,
        cpu_count=16,
        cpu_performance_core_count=8,
    )

    plan = resolve_pdf_parse_scheduling(hardware, providers, admitted_parses=admitted)

    assert plan.assembly_concurrency == 8
    assert plan.assembly_persistent_workers == persistent
    assert plan.status()["assembly_persistent_workers"] == persistent


def test_admitted_parses_never_retain_more_than_the_device_budget() -> None:
    """The process-wide count, charged with every admitted parse's pages, fits the device budget.

    Sizing each parse against the whole budget would give four parses eight retained workers each
    on a 48 GiB device: about 75 GiB predicted against a 28.8 GiB budget."""
    from chowder.pdf import scheduling

    providers = {workload: _CUDA for workload in OnnxWorkload}
    for device_gib in (16, 24, 32, 40, 48, 64, 80, 96, 141):
        for admitted in (1, 2, 4, 8):
            hardware = _hardware(
                platform="linux",
                machine="x86_64",
                hardware_model="cuda-host",
                processor="server cpu",
                ram_bytes=512 * _GIB,
                available_ram_bytes=500 * _GIB,
                accelerator="cuda",
                accelerator_devices=("cuda gpu",),
                accelerator_memory_bytes=device_gib * _GIB,
                accelerator_available_memory_bytes=device_gib * _GIB,
                cpu_count=16,
                cpu_performance_core_count=8,
            )
            plan = resolve_pdf_parse_scheduling(hardware, providers, admitted_parses=admitted)
            retained = plan.assembly_persistent_workers
            assert retained is not None
            assert retained <= admitted * plan.assembly_concurrency
            if retained:
                predicted = (
                    scheduling._CUDA_MODEL_SESSIONS_RESIDENT_BYTES
                    + admitted * plan.assembly_concurrency * scheduling._CUDA_PAGE_BYTES
                    + retained * scheduling._CUDA_WORKER_STATE_BYTES
                )
                assert predicted <= device_gib * _GIB * 3 // 5, (device_gib, admitted)


def test_cpu_plans_place_no_cap_on_long_lived_workers() -> None:
    providers = {workload: ("CPUExecutionProvider",) for workload in OnnxWorkload}
    hardware = _hardware(
        platform="linux",
        machine="x86_64",
        hardware_model="cpu-host",
        processor="server cpu",
        ram_bytes=64 * _GIB,
        available_ram_bytes=48 * _GIB,
        cpu_count=16,
        cpu_performance_core_count=8,
    )

    plan = resolve_pdf_parse_scheduling(hardware, providers, admitted_parses=4)
    assert plan.assembly_persistent_workers is None


def test_coreml_cache_variant_uses_the_exact_launch_fingerprint() -> None:
    from chowder.pdf.stages.layout import _coreml_cache_variant

    first = _coreml_cache_variant(SimpleNamespace(fingerprint="a" * 64))
    second = _coreml_cache_variant(SimpleNamespace(fingerprint="b" * 64))

    assert first == f"heron-dynamic-all-v2-{'a' * 64}"
    assert second != first


def test_hardware_profile_default_configures_render_pool_but_env_still_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder.pdf import _render_pool

    monkeypatch.setattr(_render_pool, "_pool", None)
    monkeypatch.setattr(_render_pool, "_planned_default_workers", None)
    monkeypatch.delenv("CHOWDER_RENDER_WORKERS", raising=False)
    _render_pool.configure_default_workers(3)
    assert _render_pool.workers_configured() == 3

    monkeypatch.setenv("CHOWDER_RENDER_WORKERS", "1")
    assert _render_pool.workers_configured() == 1


def test_assembly_stages_share_one_process_wide_worker_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every assembly stage (one per pipeline graph) draws on the same slots, sized by the
    smallest plan."""
    from chowder.pdf.stages.assembly import AssemblyConfig, AssemblyStage
    from chowder.pipeline import concurrent_map

    monkeypatch.setattr(concurrent_map, "_shared_slots", {})
    stub: Any = SimpleNamespace()

    def stage(persistent: int | None) -> AssemblyStage:
        return AssemblyStage(
            AssemblyConfig(concurrency=8, persistent_workers=persistent),
            ocr_stage=stub,
            table_stage=stub,
        )

    first, second = stage(6), stage(4)
    assert first._persistent_slots is not None
    assert first._persistent_slots is second._persistent_slots
    assert first._persistent_slots.capacity == 4
    assert stage(None)._persistent_slots is None
