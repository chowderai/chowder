"""Lazy, exact launch planning for Chowder's ONNX Runtime workloads."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, replace
from typing import Any

from chowder._config import env_int, positive_int
from chowder.model_runtime import OnnxRuntimeConfig
from chowder.pdf.onnx_contracts import (
    ONNX_OPERATION_WORKLOADS,
    ONNX_WORKLOAD_CONTRACTS,
    OnnxOperation,
    OnnxWorkload,
    OnnxWorkloadContract,
)
from chowder.pdf.onnx_runtime import ResolvedOnnxRuntime, resolve_onnx_runtime
from chowder.pdf.scheduling import PdfParseSchedulingPlan
from chowder.runtime.hardware import planning_hardware as _planning_hardware
from chowder.runtime.onnx_identity import OnnxRuntimeIdentity
from chowder.runtime.onnx_identity import (
    runtime_identity as _runtime_identity,
)
from chowder.runtime.plan import PlanMetadata, canonical_fingerprint

ONNX_PLANNER_VERSION = 2
DEFAULT_READ_DOCUMENTS_ADMISSION = 4
_PARSE_ADMISSION_ENV = "CHOWDER_MAX_CONCURRENT_PARSES"


def read_documents_admission_limit() -> int:
    """Return the single process-parse capacity used by plans and the execution gate."""

    return env_int(_PARSE_ADMISSION_ENV, DEFAULT_READ_DOCUMENTS_ADMISSION)


@dataclass(frozen=True, slots=True)
class OnnxSchedulingPlan:
    session_concurrency: int
    stage_window: int
    batch_size: int | None

    def status(self) -> dict[str, int | None]:
        return {
            "session_concurrency": self.session_concurrency,
            "stage_window": self.stage_window,
            "batch_size": self.batch_size,
        }


@dataclass(frozen=True, slots=True)
class OnnxWorkloadTemplate:
    operation: OnnxOperation
    workload: OnnxWorkload
    requested: dict[str, Any]
    scheduling: OnnxSchedulingPlan
    conditional: bool

    def status(self) -> dict[str, Any]:
        return {
            "operation": self.operation.value,
            "workload": self.workload.value,
            "state": "template",
            "requested": dict(self.requested),
            "resolved": None,
            "effective": None,
            "scheduling": self.scheduling.status(),
            "conditional": self.conditional,
        }


@dataclass(frozen=True, slots=True)
class OnnxLaunchPlan:
    operation: OnnxOperation
    workload: OnnxWorkload
    artifact_identity: tuple[dict[str, str], ...]
    backend_config: ResolvedOnnxRuntime
    scheduling: OnnxSchedulingPlan
    metadata: PlanMetadata
    conditional: bool

    @property
    def fingerprint(self) -> str:
        return self.metadata.fingerprint

    @property
    def providers(self) -> tuple[str, ...]:
        return self.backend_config.providers

    @property
    def native_json(self) -> str:
        """Canonical session configuration plus native observability/gating metadata."""

        payload = json.loads(self.backend_config.native_json)
        payload["plan"] = {
            "operation": self.operation.value,
            "workload": self.workload.value,
            "fingerprint": self.fingerprint,
            **self.scheduling.status(),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def status(self, effective: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "operation": self.operation.value,
            "workload": self.workload.value,
            "state": "effective" if effective is not None else "planned",
            "requested": dict(self.metadata.requested),
            "resolved": self.backend_config.status()["resolved"],
            "effective": effective,
            "scheduling": self.scheduling.status(),
            "artifacts": [dict(value) for value in self.artifact_identity],
            "conditional": self.conditional,
            **{
                key: value
                for key, value in self.metadata.status(effective).items()
                if key not in {"requested"}
            },
        }


@dataclass(frozen=True, slots=True)
class OnnxFunctionPlan:
    operation: OnnxOperation
    workloads: tuple[OnnxLaunchPlan, ...]
    process_admission_limit: int
    parse_scheduling: PdfParseSchedulingPlan
    metadata: PlanMetadata
    runtime: OnnxRuntimeIdentity

    @property
    def fingerprint(self) -> str:
        return self.metadata.fingerprint

    def workload(self, workload: OnnxWorkload) -> OnnxLaunchPlan:
        for plan in self.workloads:
            if plan.workload is workload:
                return plan
        raise ValueError(
            f"ONNX operation {self.operation.value!r} has no workload {workload.value!r}"
        )

    def status(self, effective: dict[str, dict[str, Any]]) -> dict[str, Any]:
        effective_count = sum(plan.fingerprint in effective for plan in self.workloads)
        fallback_reasons = {
            str(record["fallback_reason"])
            for plan in self.workloads
            if (record := effective.get(plan.fingerprint)) is not None
            if record.get("fallback_reason")
        }
        effective_metadata = (
            {
                "fallback_reason": (
                    next(iter(fallback_reasons))
                    if len(fallback_reasons) == 1
                    else "multiple_workload_fallbacks"
                )
            }
            if fallback_reasons
            else None
        )
        state = (
            "planned"
            if effective_count == 0
            else "effective"
            if effective_count == len(self.workloads)
            else "partially_effective"
        )
        return {
            "operation": self.operation.value,
            "state": state,
            "process_admission_limit": self.process_admission_limit,
            "parse_scheduling": self.parse_scheduling.status(),
            "runtime": self.runtime.status(),
            "workloads": {
                plan.workload.value: plan.status(effective.get(plan.fingerprint))
                for plan in self.workloads
            },
            **self.metadata.status(effective_metadata),
        }


def _scheduling(
    contract: OnnxWorkloadContract, providers: tuple[str, ...] = ()
) -> OnnxSchedulingPlan:
    """The contract's conservative profile, or its measured CUDA profile when the resolved
    ``providers`` lead with CUDA. Templates (no resolution yet) always show the conservative one."""
    profile = contract.scheduling
    if contract.cuda_scheduling is not None and providers[:1] == ("CUDAExecutionProvider",):
        profile = contract.cuda_scheduling
    return OnnxSchedulingPlan(
        session_concurrency=profile.session_concurrency,
        stage_window=profile.stage_window,
        batch_size=profile.batch_size,
    )


class OnnxRuntimeState:
    """One Engine/server's ONNX request plus lazily resolved exact TVF plans."""

    def __init__(
        self,
        config: OnnxRuntimeConfig | None = None,
        *,
        load_progress: Any = None,
    ) -> None:
        self.config = config or OnnxRuntimeConfig()
        self.load_progress = load_progress
        self._condition = threading.Condition()
        self._plans: dict[OnnxOperation, OnnxFunctionPlan] = {}
        self._resolving: set[OnnxOperation] = set()
        self._templates = {
            operation: tuple(
                OnnxWorkloadTemplate(
                    operation=operation,
                    workload=contract.workload,
                    requested=self.config.requested(),
                    scheduling=_scheduling(contract),
                    conditional=contract.conditional,
                )
                for contract in contracts
            )
            for operation, contracts in ONNX_OPERATION_WORKLOADS.items()
        }

    def resolve(self, operation: OnnxOperation | str) -> OnnxFunctionPlan:
        operation = OnnxOperation(operation)
        with self._condition:
            while operation in self._resolving:
                self._condition.wait()
            cached = self._plans.get(operation)
            if cached is not None:
                return cached
            self._resolving.add(operation)
        try:
            plan = self._resolve(operation)
        except BaseException:
            with self._condition:
                self._resolving.remove(operation)
                self._condition.notify_all()
            raise
        with self._condition:
            self._plans[operation] = plan
            self._resolving.remove(operation)
            self._condition.notify_all()
            return plan

    def resolved(self, operation: OnnxOperation | str) -> OnnxFunctionPlan | None:
        """Return an already-complete plan without initiating or waiting for resolution."""

        operation = OnnxOperation(operation)
        with self._condition:
            return self._plans.get(operation)

    def _resolve(self, operation: OnnxOperation) -> OnnxFunctionPlan:
        # Keep provider detection lazy so Engine construction has no runtime or artifact
        # side effects.
        hardware = _planning_hardware()
        runtime = _runtime_identity()
        contracts = ONNX_OPERATION_WORKLOADS[operation]
        process_admission_limit = read_documents_admission_limit()
        workload_plans: list[OnnxLaunchPlan] = []
        for contract in contracts:
            backend = resolve_onnx_runtime(self.config, model=contract.model)
            scheduling = _scheduling(contract, backend.providers)
            artifacts = tuple(artifact.status() for artifact in contract.artifacts)
            material = {
                "hardware": hardware.identity,
                "runtime": runtime.fingerprint_material(),
                "operation": operation.value,
                "workload": contract.workload.value,
                "workload_contract_version": contract.contract_version,
                "artifacts": artifacts,
                "requested": self.config.requested(),
                "backend": json.loads(backend.native_json),
                "scheduling": scheduling.status(),
            }
            fingerprint = canonical_fingerprint(
                "chowder.onnx.workload", ONNX_PLANNER_VERSION, material
            )
            explicit = bool(self.config.requested())
            metadata = PlanMetadata(
                source="explicit" if explicit else "conservative",
                requested=self.config.requested(),
                fingerprint=fingerprint,
                explanation={
                    "selection_reason": (
                        "explicit_constraints_over_conservative_profile"
                        if explicit
                        else "measured_conservative_profile"
                    ),
                    "provider_source": (
                        "explicit" if backend.explicit_providers else "model_policy"
                    ),
                    "hardware": hardware.status(),
                    "planner_version": ONNX_PLANNER_VERSION,
                },
            )
            workload_plans.append(
                OnnxLaunchPlan(
                    operation=operation,
                    workload=contract.workload,
                    artifact_identity=artifacts,
                    backend_config=backend,
                    scheduling=scheduling,
                    metadata=metadata,
                    conditional=contract.conditional,
                )
            )
        from chowder.pdf.scheduling import resolve_pdf_parse_scheduling

        parse_scheduling = resolve_pdf_parse_scheduling(
            hardware,
            {plan.workload: plan.providers for plan in workload_plans},
            admitted_parses=process_admission_limit,
        )
        combined = canonical_fingerprint(
            "chowder.onnx.function",
            ONNX_PLANNER_VERSION,
            {
                "operation": operation.value,
                "workloads": [plan.fingerprint for plan in workload_plans],
                "process_admission_limit": process_admission_limit,
                "parse_scheduling": parse_scheduling.status(),
            },
        )
        return OnnxFunctionPlan(
            operation=operation,
            workloads=tuple(workload_plans),
            process_admission_limit=process_admission_limit,
            parse_scheduling=parse_scheduling,
            metadata=PlanMetadata(
                source="explicit" if self.config.requested() else "conservative",
                requested=self.config.requested(),
                fingerprint=combined,
                explanation={
                    "selection_reason": "coordinated_read_documents_bundle",
                    "planner_version": ONNX_PLANNER_VERSION,
                },
            ),
            runtime=runtime,
        )

    def status(self) -> dict[str, Any]:
        with self._condition:
            plans = dict(self._plans)
        operations: dict[str, Any] = {}
        for operation, templates in self._templates.items():
            plan = plans.get(operation)
            if plan is None:
                operations[operation.value] = {
                    "operation": operation.value,
                    "state": "template",
                    "requested": self.config.requested(),
                    "workloads": {
                        template.workload.value: template.status() for template in templates
                    },
                }
                continue
            from chowder._native import onnx_runtime_status

            records = json.loads(onnx_runtime_status())
            effective = {
                str(record["fingerprint"]): record
                for record in records
                if isinstance(record, dict) and record.get("fingerprint")
            }
            operations[operation.value] = plan.status(effective)
        return {
            "active": True,
            "backend": "onnx_runtime",
            "requested": self.config.requested(),
            "operations": operations,
        }


def normalize_onnx_runtime_state(
    value: OnnxRuntimeState | OnnxRuntimeConfig | None,
    *,
    load_progress: Any = None,
) -> OnnxRuntimeState:
    if isinstance(value, OnnxRuntimeState):
        return value
    return OnnxRuntimeState(
        value,
        load_progress=load_progress,
    )


def resolve_workload_runtime(
    value: OnnxLaunchPlan | OnnxRuntimeConfig | None,
    workload: OnnxWorkload,
    *,
    batch_size: int | None = None,
    stage_window: int | None = None,
) -> OnnxLaunchPlan:
    """Normalize the public/direct-stage seam without duplicating provider policy.

    Production pipelines pass an exact launch plan. Direct stage construction resolves the same
    operation plan and selects its workload, including scheduling and runtime identity.
    """

    overrides = {
        key: count
        for key, count in {"batch_size": batch_size, "stage_window": stage_window}.items()
        if count is not None
    }
    for key, count in overrides.items():
        positive_int(key, count)
    if isinstance(value, OnnxLaunchPlan):
        if value.workload is not workload:
            raise ValueError(
                f"ONNX plan workload {value.workload.value!r} cannot configure {workload.value!r}"
            )
        for key, count in overrides.items():
            if getattr(value.scheduling, key) != count:
                raise ValueError(f"explicit {key} conflicts with the ONNX LaunchPlan")
        return value
    contract = ONNX_WORKLOAD_CONTRACTS[workload]
    plan = OnnxRuntimeState(value).resolve(contract.operation).workload(workload)
    scheduling = replace(plan.scheduling, **overrides)
    if scheduling == plan.scheduling:
        return plan
    return replace(
        plan,
        scheduling=scheduling,
        metadata=replace(
            plan.metadata,
            source="explicit",
            requested={**plan.metadata.requested, "scheduling": overrides},
            fingerprint=canonical_fingerprint(
                "chowder.onnx.direct-workload",
                ONNX_PLANNER_VERSION,
                {"base": plan.fingerprint, "scheduling": scheduling.status()},
            ),
            explanation={**plan.metadata.explanation, "scheduling_override": overrides},
        ),
    )


__all__ = [
    "DEFAULT_READ_DOCUMENTS_ADMISSION",
    "ONNX_PLANNER_VERSION",
    "OnnxFunctionPlan",
    "OnnxLaunchPlan",
    "OnnxRuntimeIdentity",
    "OnnxRuntimeState",
    "OnnxSchedulingPlan",
    "OnnxWorkloadTemplate",
    "normalize_onnx_runtime_state",
    "read_documents_admission_limit",
    "resolve_workload_runtime",
]
