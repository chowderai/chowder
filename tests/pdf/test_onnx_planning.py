"""Exact ONNX launch-plan, laziness, and runtime-identity invariants."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import chowder
import pytest
from chowder.onnx import planning
from chowder.pdf.onnx_contracts import OnnxOperation, OnnxWorkload
from chowder.runtime.hardware import HardwareProfile


def _hardware() -> HardwareProfile:
    return HardwareProfile(
        platform="linux",
        os_release="test",
        machine="x86_64",
        hardware_model="test-machine",
        processor="test-cpu",
        ram_bytes=16 << 30,
        available_ram_bytes=12 << 30,
        accelerator="cpu",
        accelerator_devices=(),
        cpu_count=8,
        cpu_performance_core_count=8,
        host_signature="test-host",
    )


@pytest.fixture
def exact_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    import chowder.accel as accel
    import chowder.runtime.hardware as hardware

    planning._planning_hardware.cache_clear()
    monkeypatch.setattr(hardware, "detect_hardware", _hardware)
    monkeypatch.setattr(accel, "_resolve_native_accel", lambda **_kwargs: "cpu")
    monkeypatch.setattr(
        planning,
        "_runtime_identity",
        lambda: planning.OnnxRuntimeIdentity(
            version="1.22.test",
            build_info="test-build",
            available_providers=("CPUExecutionProvider",),
            library_path="/test/libonnxruntime.so",
            library_sha256="a" * 64,
        ),
    )
    yield
    planning._planning_hardware.cache_clear()


@pytest.mark.parametrize("workload", list(OnnxWorkload))
def test_direct_workload_uses_exact_pipeline_plan(exact_environment, workload) -> None:
    config = chowder.OnnxRuntimeConfig(intra_op_num_threads=2)
    expected = (
        planning.OnnxRuntimeState(config).resolve(OnnxOperation.READ_DOCUMENTS).workload(workload)
    )
    actual = planning.resolve_workload_runtime(config, workload)
    assert actual == expected
    assert planning.resolve_workload_runtime(actual, workload) is actual
    assert json.loads(actual.native_json)["plan"]["fingerprint"] == actual.fingerprint
    other = next(candidate for candidate in OnnxWorkload if candidate is not workload)
    with pytest.raises(ValueError, match="cannot configure"):
        planning.resolve_workload_runtime(actual, other)


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_direct_triage_tuning_has_exact_identity(exact_environment, monkeypatch, batch_size):
    from chowder.pdf.stages import triage

    class Threshold:
        def read_text(self):
            return '{"tau": 0.5}'

    monkeypatch.setattr(triage, "ensure_model", lambda _artifact: Threshold())
    stage = triage.TriageStage(triage.TriageConfig(batch_size=batch_size))
    plan = stage._onnx_runtime
    assert isinstance(plan, planning.OnnxLaunchPlan)
    assert stage._config.batch_size == plan.scheduling.batch_size == batch_size
    payload = json.loads(plan.native_json)
    assert payload["plan"]["batch_size"] == batch_size
    assert payload["plan"]["fingerprint"] == plan.fingerprint
    assert plan.metadata.requested["scheduling"] == {"batch_size": batch_size}
    default = planning.resolve_workload_runtime(None, OnnxWorkload.DOCUMENT_TRIAGE)
    assert default.fingerprint != plan.fingerprint
    again = planning.resolve_workload_runtime(
        None, OnnxWorkload.DOCUMENT_TRIAGE, batch_size=batch_size
    )
    assert again.fingerprint == plan.fingerprint


def test_direct_conditional_stage_tuning_uses_exact_plan(exact_environment):
    from chowder.pdf.stages.layout import LayoutConfig, LayoutStage
    from chowder.pdf.stages.table import TableConfig, TableStage

    for stage in (LayoutStage(LayoutConfig(concurrency=2)), TableStage(TableConfig(concurrency=3))):
        assert stage._concurrency == stage._onnx_runtime.scheduling.stage_window
        assert (
            json.loads(stage._onnx_runtime.native_json)["plan"]["stage_window"]
            == stage._concurrency
        )


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_direct_stage_rejects_invalid_scheduling_before_resolution(monkeypatch, value):
    monkeypatch.setattr(planning, "_planning_hardware", lambda: pytest.fail("resolved hardware"))
    with pytest.raises(ValueError, match="positive integer"):
        planning.resolve_workload_runtime(None, OnnxWorkload.DOCUMENT_TRIAGE, batch_size=value)


def test_resolved_status_requires_current_native_contract(exact_environment, monkeypatch):
    import chowder._native as native

    state = planning.OnnxRuntimeState()
    state.resolve(OnnxOperation.READ_DOCUMENTS)
    monkeypatch.delattr(native, "onnx_runtime_status")
    with pytest.raises(ImportError, match="onnx_runtime_status"):
        state.status()


def test_native_heron_status_rejects_legacy_and_wrong_workload(exact_environment):
    from chowder._native import heron_acceleration_status

    with pytest.raises(ValueError, match="invalid ONNX Runtime configuration"):
        heron_acceleration_status("coreml")
    plan = planning.resolve_workload_runtime(None, OnnxWorkload.DOCUMENT_TRIAGE)
    with pytest.raises(ValueError, match="cannot configure"):
        heron_acceleration_status(plan.native_json)
    layout = planning.resolve_workload_runtime(None, OnnxWorkload.DOCUMENT_LAYOUT)
    # Diagnostics are process-wide and keyed by session settings, not the plan's
    # fingerprint. Earlier tests may legitimately have loaded this CPU session.
    # Check the cold contract in a fresh interpreter instead of relying on order.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from chowder._native import heron_acceleration_status; "
            "assert heron_acceleration_status(sys.argv[1]) is None",
            layout.native_json,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_native_heron_requires_the_canonical_layout_plan(exact_environment):
    from chowder._native import heron_detect

    arguments = dict(
        model_path="/not-loaded/model.onnx",
        coreml_cache_dir=None,
        rgb=b"",
        w=0,
        h=0,
        score_threshold=0.5,
        id2label={},
    )
    with pytest.raises(TypeError, match="onnx_config"):
        heron_detect(**arguments)
    triage = planning.resolve_workload_runtime(None, OnnxWorkload.DOCUMENT_TRIAGE)
    with pytest.raises(RuntimeError, match="cannot configure"):
        heron_detect(**arguments, onnx_config=triage.native_json)


def test_state_construction_and_template_status_are_runtime_cold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        planning,
        "_runtime_identity",
        lambda: pytest.fail("Engine construction/template status inspected ONNX Runtime"),
    )
    state = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig())

    status = state.status()

    operation = status["operations"]["read_documents"]
    assert operation["state"] == "template"
    assert set(operation["workloads"]) == {workload.value for workload in OnnxWorkload}


def test_status_does_not_wait_for_or_publish_an_incomplete_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig())
    entered = threading.Event()
    release = threading.Event()
    status_done = threading.Event()
    status_result: dict[str, Any] = {}

    def slow_resolve(_operation: OnnxOperation) -> Any:
        entered.set()
        assert release.wait(5)
        raise RuntimeError("probe finished")

    def resolve_in_background() -> None:
        with pytest.raises(RuntimeError, match="probe finished"):
            state.resolve(OnnxOperation.READ_DOCUMENTS)

    monkeypatch.setattr(state, "_resolve", slow_resolve)
    resolver = threading.Thread(
        target=resolve_in_background,
        daemon=True,
    )
    resolver.start()
    assert entered.wait(2)

    def observe() -> None:
        status_result.update(state.status())
        status_done.set()

    observer = threading.Thread(target=observe, daemon=True)
    observer.start()
    nonblocking = status_done.wait(1)
    release.set()
    resolver.join(5)
    observer.join(5)

    assert nonblocking, "status blocked behind long-running plan resolution"
    assert status_result["operations"]["read_documents"]["state"] == "template"


def test_acceleration_status_peeks_at_an_unresolved_engine_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder.pdf.acceleration import acceleration_status

    monkeypatch.setenv("CHOWDER_ACCEL", "cpu")
    state = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig())
    monkeypatch.setattr(
        state,
        "_resolve",
        lambda _operation: pytest.fail("status advanced the Engine-owned ONNX template"),
    )

    status = acceleration_status(state)

    assert status["available_providers"] is None
    assert status["heron"] == {"requested": "cpu", "effective": "not_loaded"}
    assert state.status()["operations"]["read_documents"]["state"] == "template"


def test_acceleration_status_uses_the_engine_exact_plan(
    exact_environment: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chowder._native as native
    from chowder.pdf.acceleration import acceleration_status

    state = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig())
    plan = state.resolve(OnnxOperation.READ_DOCUMENTS)
    expected = plan.workload(OnnxWorkload.DOCUMENT_LAYOUT).native_json
    ocr_fingerprint = plan.workload(OnnxWorkload.DOCUMENT_OCR).fingerprint
    observed: list[str] = []
    observed_ocr: list[str] = []
    monkeypatch.setattr(
        native,
        "heron_acceleration_status",
        lambda key: observed.append(key) or None,
    )
    monkeypatch.setattr(
        native,
        "mnn_ocr_status",
        lambda fingerprint: (
            observed_ocr.append(fingerprint) or {"requested": "mnn", "effective": "mnn"}
        ),
    )

    status = acceleration_status(state)

    assert observed == [expected]
    assert observed_ocr == [ocr_fingerprint]
    assert status["ocr"] == {"requested": "mnn", "effective": "mnn"}
    assert (
        status["onnx_runtime"]["fingerprint"]
        == plan.workload(OnnxWorkload.DOCUMENT_LAYOUT).backend_config.fingerprint
    )


def test_effective_onnx_fallback_is_promoted_to_operation_status(
    exact_environment: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chowder._native as native

    state = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig())
    plan = state.resolve(OnnxOperation.READ_DOCUMENTS)
    workload = plan.workload(OnnxWorkload.DOCUMENT_LAYOUT)
    unrelated = plan.status(
        {"another-engine": {"fallback_reason": "accelerator_allocation_failed"}}
    )
    assert unrelated["source"] == "conservative"
    assert unrelated["fallback_reason"] is None
    monkeypatch.setattr(
        native,
        "onnx_runtime_status",
        lambda: json.dumps(
            [
                {
                    "fingerprint": workload.fingerprint,
                    "fallback_reason": "accelerator_allocation_failed",
                }
            ]
        ),
    )

    status = state.status()["operations"]["read_documents"]

    assert status["source"] == "fallback"
    assert status["fallback_reason"] == "accelerator_allocation_failed"
    assert status["workloads"][OnnxWorkload.DOCUMENT_LAYOUT.value]["source"] == "fallback"


def test_exact_function_plan_covers_every_managed_workload_and_artifact(
    exact_environment: None,
) -> None:
    state = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig())

    plan = state.resolve(OnnxOperation.READ_DOCUMENTS)

    assert {workload.workload for workload in plan.workloads} == set(OnnxWorkload)
    assert all(workload.artifact_identity for workload in plan.workloads)
    assert all(
        len(artifact["sha256"]) == 64
        for workload in plan.workloads
        for artifact in workload.artifact_identity
    )
    triage = plan.workload(OnnxWorkload.DOCUMENT_TRIAGE)
    assert triage.scheduling.batch_size == 32
    assert triage.scheduling.session_concurrency == 1
    assert plan.parse_scheduling.status()["source"] == "hardware_profile"
    assert plan.status({})["parse_scheduling"] == plan.parse_scheduling.status()
    native = json.loads(triage.native_json)
    assert native["plan"]["fingerprint"] == triage.fingerprint
    assert native["plan"]["workload"] == "document_triage"


def test_onnx_hardware_detection_is_cached_across_direct_plan_resolutions(
    exact_environment: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chowder.runtime.hardware as hardware

    calls = 0

    def detect() -> HardwareProfile:
        nonlocal calls
        calls += 1
        return _hardware()

    planning._planning_hardware.cache_clear()
    monkeypatch.setattr(hardware, "detect_hardware", detect)
    config = chowder.OnnxRuntimeConfig(providers=("CPUExecutionProvider",))

    planning.OnnxRuntimeState(config).resolve(OnnxOperation.READ_DOCUMENTS)
    planning.OnnxRuntimeState(config).resolve(OnnxOperation.READ_DOCUMENTS)

    assert calls == 1


def test_every_native_pdf_onnx_entrypoint_has_a_registered_workload() -> None:
    models = Path(__file__).resolve().parents[2] / "src" / "pdf" / "models"
    parsed = {
        path.stem
        for path in models.glob("*.rs")
        if "OnnxSessionConfig::parse" in path.read_text().split("#[cfg(test)]", 1)[0]
    }
    registered = {
        "triage": OnnxWorkload.DOCUMENT_TRIAGE,
        "heron": OnnxWorkload.DOCUMENT_LAYOUT,
        "tatr": OnnxWorkload.DOCUMENT_TABLE_STRUCTURE,
        "ocr_page": OnnxWorkload.DOCUMENT_OCR,
    }

    assert parsed == set(registered), (
        "a production ONNX entrypoint was added without registering its plan workload: "
        f"entrypoints={sorted(parsed)}, registered={sorted(registered)}"
    )


def test_exact_fingerprint_changes_with_canonical_backend_constraint(
    exact_environment: None,
) -> None:
    one = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig(intra_op_num_threads=1)).resolve(
        OnnxOperation.READ_DOCUMENTS
    )
    two = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig(intra_op_num_threads=2)).resolve(
        OnnxOperation.READ_DOCUMENTS
    )

    assert one.fingerprint != two.fingerprint


def test_function_plan_identity_includes_process_admission_limit(
    exact_environment: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHOWDER_MAX_CONCURRENT_PARSES", "2")
    two = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig()).resolve(
        OnnxOperation.READ_DOCUMENTS
    )
    monkeypatch.setenv("CHOWDER_MAX_CONCURRENT_PARSES", "4")
    four = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig()).resolve(
        OnnxOperation.READ_DOCUMENTS
    )

    assert two.process_admission_limit == 2
    assert four.process_admission_limit == 4
    assert two.fingerprint != four.fingerprint


def test_failed_artifact_graph_is_replaced_for_a_later_query(
    exact_environment: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder.arrow._producer import document
    from chowder.pipeline import Pipeline, Stage

    class FakeStage(Stage[Any, Any]):
        def __init__(self, *, failed: bool) -> None:
            self.has_latched_artifact_failure = failed

        def run(self, stream: Any) -> Any:
            return stream

    plan = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig()).resolve(
        OnnxOperation.READ_DOCUMENTS
    )
    failed = Pipeline.linear([FakeStage(failed=True)])
    recovered = Pipeline.linear([FakeStage(failed=False)])
    monkeypatch.setattr(document, "_default_pipeline", (plan.fingerprint, failed))
    monkeypatch.setattr(document, "build_pdf_pipeline", lambda **_kwargs: recovered)

    assert document.get_pipeline() is recovered
    assert document.get_pipeline() is recovered


def test_pipeline_build_never_holds_the_global_cache_lock(
    exact_environment: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder.arrow._producer import document
    from chowder.pipeline import Pipeline, Stage

    class FakeStage(Stage[Any, Any]):
        def run(self, stream: Any) -> Any:
            return stream

    pipeline = Pipeline.linear([FakeStage()])

    def build(**_kwargs: Any) -> Pipeline:
        acquired = document._pipeline_lock.acquire(blocking=False)
        assert acquired, "cold artifact/pipeline work ran under the module-global cache lock"
        document._pipeline_lock.release()
        return pipeline

    monkeypatch.setattr(document, "_default_pipeline", None)
    monkeypatch.setattr(document, "build_pdf_pipeline", build)

    assert document.get_pipeline() is pipeline


def test_layout_non_scheduling_config_preserves_exact_plan(exact_environment: None) -> None:
    from dataclasses import replace

    from chowder.pdf.stages.layout import LayoutConfig, LayoutStage

    plan = (
        planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig())
        .resolve(OnnxOperation.READ_DOCUMENTS)
        .workload(OnnxWorkload.DOCUMENT_LAYOUT)
    )
    # A two-page window exposes accidental replacement by the old config default (one),
    # without probing or loading a GPU provider.
    plan = replace(plan, scheduling=replace(plan.scheduling, stage_window=2))
    for config in (None, LayoutConfig(), LayoutConfig(score_threshold=0.75)):
        stage = LayoutStage(config, onnx_runtime=plan)
        assert stage._onnx_runtime is plan
        assert stage._concurrency == 2
        assert stage._onnx_runtime.fingerprint == plan.fingerprint


def test_explicit_stage_scheduling_cannot_be_silently_overridden(
    exact_environment: None,
) -> None:
    from chowder.pdf.stages.layout import LayoutConfig, LayoutStage
    from chowder.pdf.stages.table import TableConfig, TableStage
    from chowder.pdf.stages.triage import TriageConfig, TriageStage

    plan = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig()).resolve(
        OnnxOperation.READ_DOCUMENTS
    )

    with pytest.raises(ValueError, match=r"batch_size conflicts"):
        TriageStage(
            TriageConfig(batch_size=1),
            onnx_runtime=plan.workload(OnnxWorkload.DOCUMENT_TRIAGE),
        )
    with pytest.raises(ValueError, match=r"stage_window conflicts"):
        LayoutStage(
            LayoutConfig(concurrency=2),
            onnx_runtime=plan.workload(OnnxWorkload.DOCUMENT_LAYOUT),
        )
    with pytest.raises(ValueError, match=r"stage_window conflicts"):
        TableStage(
            TableConfig(concurrency=2),
            onnx_runtime=plan.workload(OnnxWorkload.DOCUMENT_TABLE_STRUCTURE),
        )


def test_conditional_stage_construction_fetches_no_artifacts(
    exact_environment: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chowder.pdf.stages.ocr as ocr_module
    from chowder.pdf import model_download
    from chowder.pdf.stages import LayoutStage, OCRStage, TableStage

    plan = planning.OnnxRuntimeState(chowder.OnnxRuntimeConfig()).resolve(
        OnnxOperation.READ_DOCUMENTS
    )
    monkeypatch.setattr(
        model_download,
        "ensure_tatr_weights",
        lambda: pytest.fail("conditional TATR artifact fetched at construction"),
    )
    monkeypatch.setattr(
        ocr_module,
        "ensure_model",
        lambda _artifact: pytest.fail("conditional OCR artifact fetched at construction"),
    )

    LayoutStage(onnx_runtime=plan.workload(OnnxWorkload.DOCUMENT_LAYOUT))
    TableStage(onnx_runtime=plan.workload(OnnxWorkload.DOCUMENT_TABLE_STRUCTURE))
    OCRStage(onnx_runtime=plan.workload(OnnxWorkload.DOCUMENT_OCR))


def test_runtime_identity_comes_from_native_loaded_library(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import chowder._native as native

    library = tmp_path / "custom-onnxruntime.so"
    library.write_bytes(b"custom runtime identity")
    monkeypatch.setenv("ORT_DYLIB_PATH", str(library))
    monkeypatch.setattr(
        native,
        "onnx_runtime_identity",
        lambda: json.dumps(
            {
                "version": "1.99.custom",
                "build_info": "custom CUDA build",
                "available_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            }
        ),
        raising=False,
    )
    planning._runtime_identity.cache_clear()
    try:
        identity = planning._runtime_identity()
    finally:
        planning._runtime_identity.cache_clear()

    assert identity.version == "1.99.custom"
    assert identity.build_info == "custom CUDA build"
    assert identity.available_providers == (
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    )
    assert identity.library_path == str(library)
    assert identity.library_sha256 is not None


def test_layout_scheduling_widens_only_when_cuda_is_resolved() -> None:
    """The conservative profile guards CPU pools; the measured CUDA profile runs two heron
    sessions with two pages in flight (a 27s serial floor otherwise). Templates and CPU plans
    keep the conservative window."""
    from chowder.pdf.onnx_contracts import READ_DOCUMENTS_CONTRACTS

    layout = next(c for c in READ_DOCUMENTS_CONTRACTS if c.workload is OnnxWorkload.DOCUMENT_LAYOUT)
    assert planning._scheduling(layout).stage_window == 1
    assert planning._scheduling(layout, ("CPUExecutionProvider",)).stage_window == 1
    assert (
        planning._scheduling(
            layout, ("CoreMLExecutionProvider", "CPUExecutionProvider")
        ).stage_window
        == 1
    )
    cuda = planning._scheduling(layout, ("CUDAExecutionProvider", "CPUExecutionProvider"))
    assert (cuda.session_concurrency, cuda.stage_window) == (2, 2)
    triage = next(c for c in READ_DOCUMENTS_CONTRACTS if c.workload is OnnxWorkload.DOCUMENT_TRIAGE)
    assert (
        planning._scheduling(triage, ("CUDAExecutionProvider", "CPUExecutionProvider")).stage_window
        == 1
    )


def test_ocr_session_slots_widen_only_when_cuda_is_resolved() -> None:
    """The CUDA profile gives unpinned detector shapes and recognizer buckets four identical
    shared sessions. CPU and CoreML plans keep one shared session."""
    from chowder.pdf.onnx_contracts import READ_DOCUMENTS_CONTRACTS

    ocr = next(c for c in READ_DOCUMENTS_CONTRACTS if c.workload is OnnxWorkload.DOCUMENT_OCR)
    assert planning._scheduling(ocr).session_concurrency == 1
    assert planning._scheduling(ocr, ("CPUExecutionProvider",)).session_concurrency == 1
    assert (
        planning._scheduling(
            ocr, ("CoreMLExecutionProvider", "CPUExecutionProvider")
        ).session_concurrency
        == 1
    )
    cuda = planning._scheduling(ocr, ("CUDAExecutionProvider", "CPUExecutionProvider"))
    assert (cuda.session_concurrency, cuda.stage_window) == (4, 1)
