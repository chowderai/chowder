"""Lazy local runtime resolution and launch-plan observability."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields, replace
from threading import Lock
from typing import Any

from chowder._config import env_opt_out
from chowder.llm.workloads import WorkloadId
from chowder.model_runtime import LlamaCppConfig, LocalRuntimeConfig
from chowder.runtime.hardware import HardwareProfile, detect_hardware


@dataclass(frozen=True, slots=True)
class LaunchPlan:
    operation: str
    workload: WorkloadId
    backend_config: LlamaCppConfig
    concurrency: int
    source: str
    explanation: dict[str, Any]
    fingerprint: str
    requested: dict[str, Any]

    def status(self, *, resident: bool) -> dict[str, Any]:
        return {
            "route": self.operation,
            "workload": self.workload.value,
            "state": "resident" if resident else "planned",
            "requested": self.requested,
            "resolved": self.backend_config.requested(),
            "effective": self.backend_config.requested() if resident else None,
            "concurrency": self.concurrency if resident else None,
            "planned_concurrency": self.concurrency,
            "source": self.source,
            "fingerprint": self.fingerprint,
            "explanation": dict(self.explanation),
        }


def _overlay(base: LlamaCppConfig, override: LlamaCppConfig) -> LlamaCppConfig:
    updates = override.requested()
    return replace(base, **updates) if updates else base


_OMITTABLE_LLAMA_FIELDS = frozenset(
    {"cache_ram", "image_max_tokens", "kv_unified", "threads", "threads_batch"}
)
"""llama.cpp fields Chowder leaves unresolved, inheriting the pinned build's own defaults.

``kv_unified`` is here because no single layout is right for every workload, and which one wins
inverts with row length. Upstream's default moved to split (per-sequence) KV in
ggml-org/llama.cpp#14363. Measured on one machine (RTX A6000, Qwen3-0.6B) with EVERY server knob
held fixed at ``parallel=8, ctx_size=65536, ubatch_size=2048`` -- so corpus and layout were the
only variables:

===============================  ==========  ==========  ==================
corpus                           unified     split       split vs unified
===============================  ==========  ==========  ==================
BoolQ, ~161 tokens/row           103.6 rows/s  79.5 rows/s  -23%
convo transcripts, ~3,375        3.39 rows/s   6.32 rows/s  +86%
===============================  ==========  ==========  ==================

Capacity is NOT the mechanism. Both corpora fit both layouts here (split gets 8192 tokens/slot),
and separately, doubling ``ctx_size`` 16384 -> 32768 at ``parallel=16`` -- which doubles split's
per-slot context 1024 -> 2048 -- moved split by 0.1 rows/s (78.8 -> 78.7). Split's BoolQ rate is
flat near 79 rows/s across ``parallel`` 8-16 and ``ctx_size`` 16K-64K.

The likely mechanism is micro-batch fusion: unified lets llama.cpp pack many short sequences into
one ubatch and one masked attention op, while split attends per sequence, so short rows become
many small kernels. Once a single row overfills ``ubatch_size`` there is nothing left to fuse and
unified's mask, spanning the whole shared pool, is waste. The tell is that in BOTH corpora the
LOSING layout ran at HIGHER GPU utilization -- split 71% vs 59% on BoolQ, unified 99% vs 75% on
convo -- i.e. kernel residency without arithmetic intensity, in both directions. Consistent with
fusion, unified at ``ubatch_size=512`` falls to 83.6, close to split's 79.

A matched ``ubatch_size`` sweep (BoolQ, ``parallel=8``, ``ctx_size=65536``, both layouts) settles
what the advantage is NOT:

======  =========  =======  =====  ==========  ==========
ubatch  unified    split    ratio  uni util %  spl util %
======  =========  =======  =====  ==========  ==========
512      94.7       69.5    1.36x     55          69
1024    103.9       79.1    1.31x     57          69
2048    104.0       78.4    1.33x     59          69
4096    103.0       78.3    1.32x     56          70
8192    101.7       78.4    1.30x     56          71
======  =========  =======  =====  ==========  ==========

BOTH layouts knee at ``ubatch_size=1024`` and are flat past it, and the ratio is constant at
~1.33x across a 16x range (5% spread). So unified's short-row advantage is a CONSTANT FACTOR, not
a tile-size effect -- an earlier reading that the margin widened with ubatch (1.20x -> 1.40x) was
an artifact of comparing unified at ``parallel=16, ctx_size=16384`` against split at
``parallel=8, ctx_size=65536``, and does not survive matching.

What the advantage tracks is the NUMBER OF SEQUENCES, not the tile. Split appears to run one
attention op per sequence where unified runs one masked op over the batch, which is a fixed
multiplier no tile size can change. Consistent with that: unified gains from more slots
(103.5 rows/s at ``parallel=8`` -> 109.8 at 16) while split does not (79.5 -> 78.8), and split
sits at a flat 69-71% GPU utilization at EVERY ubatch while unified runs at 55-59% and delivers
more -- kernel residency without arithmetic intensity, unchanged by tile size.

Practical: under the split default ``ubatch_size=1024`` is enough for short rows and 512 leaves
~12% on the table; past the knee, larger tiles buy nothing in either layout. The long-row
(~3,375 token) ubatch curve was NOT resolvable -- between-cell range 14% against up to 18%
within-cell spread -- so no knee is claimed there.

Pinning either value would be Chowder asserting a corpus shape it cannot know. Users who do know
set it explicitly through ``LocalRuntimeConfig``.
"""


def _validate_resolved(workload: WorkloadId, config: LlamaCppConfig) -> None:
    # These fields deliberately inherit llama.cpp's pinned-build defaults when unset. Every other
    # field affects scheduler authority or an explicit paired launch flag and must be resolved
    # before constructing the native session.
    missing = [
        field.name
        for field in fields(config)
        if field.name not in _OMITTABLE_LLAMA_FIELDS and getattr(config, field.name) is None
    ]
    if missing:
        raise ValueError(
            f"local runtime function {workload.operation!r} workload {workload.value!r} "
            "did not resolve llama.cpp fields: " + ", ".join(missing)
        )
    assert config.batch_size is not None
    assert config.ubatch_size is not None
    # Do not validate total ctx_size against a per-request requirement alone. Any
    # future lower-bound check must account for parallel slots (T*P), including the
    # split versus unified KV layout; see llama.cpp discussion 4130.
    if config.batch_size < config.ubatch_size:
        raise ValueError(
            f"local runtime function {workload.operation!r} workload {workload.value!r} "
            "requires batch_size >= ubatch_size, "
            f"got {config.batch_size} < {config.ubatch_size}"
        )


class LocalRuntimeState:
    """One Engine's immutable request plus lazily populated effective launch plans."""

    def __init__(self, config: LocalRuntimeConfig) -> None:
        self.config = config
        self.hardware = detect_hardware()
        # Freeze the process-level deployment decision alongside this Engine's hardware snapshot.
        # Physical hardware identity remains backend-neutral; the plan identity below carries this
        # llama-specific opt-out explicitly so a GPU-enabled and CPU-only plan never alias.
        self._llama_gpu_enabled = env_opt_out("CHOWDER_LLAMA_GPU")
        # Workload templates exist before a concrete GGUF is resolved and supply the planner's
        # initial concurrency. Resolved plans are model-specific, so two models sharing
        # one SQL function must never inherit each other's plan.
        self._workload_plans: dict[WorkloadId, LaunchPlan] = {}
        self._plans: dict[tuple[WorkloadId, str], LaunchPlan] = {}
        self._lock = Lock()

    def _workload_plan(
        self, workload: WorkloadId, conservative_profile: LlamaCppConfig
    ) -> LaunchPlan:
        with self._lock:
            cached = self._workload_plans.get(workload)
            if cached is not None:
                return cached
            backend = _overlay(conservative_profile, self.config.llama_cpp)
            if not self._llama_gpu_enabled:
                backend = replace(backend, gpu_layers=0)
            _validate_resolved(workload, backend)
            requested = self.config.llama_cpp.requested()
            source = "explicit" if requested else "profiled"
            fingerprint_material = {
                "hardware": self.hardware.identity,
                "operation": workload.operation,
                "workload": workload.value,
                "config": backend.requested(),
                "llama_gpu_enabled": self._llama_gpu_enabled,
            }
            fingerprint = hashlib.sha256(
                json.dumps(fingerprint_material, sort_keys=True).encode()
            ).hexdigest()
            assert backend.parallel is not None
            plan = LaunchPlan(
                operation=workload.operation,
                workload=workload,
                backend_config=backend,
                concurrency=backend.parallel,
                source=source,
                explanation={
                    "profile": "measured_conservative_baseline",
                    "accelerator": self.hardware.accelerator,
                    "llama_gpu_enabled": self._llama_gpu_enabled,
                    "explicit_fields": sorted(requested),
                    "selection_reason": (
                        "explicit_constraints_over_conservative_profile"
                        if requested
                        else "measured_conservative_profile"
                    ),
                },
                fingerprint=fingerprint,
                requested=requested,
            )
            self._workload_plans[workload] = plan
            return plan

    def plan(self, workload: WorkloadId, conservative_profile: LlamaCppConfig) -> LaunchPlan:
        """Return the workload template, or its sole resolved model plan when unambiguous.

        Engine construction asks before any model exists and receives the conservative workload
        plan. Single-model status after one resolution receives that exact plan. Once multiple
        models share a workload, returning one model's plan would be a lie, so the
        workload template remains the only unambiguous aggregate answer.
        """
        with self._lock:
            resolved = [plan for (planned, _), plan in self._plans.items() if planned == workload]
        if len(resolved) == 1:
            return resolved[0]
        return self._workload_plan(workload, conservative_profile)

    def apply(
        self,
        model: Any,
        workload: WorkloadId,
        conservative_profile: LlamaCppConfig,
    ) -> Any:
        """Return a model spec carrying the exact config from this workload's launch plan."""
        from chowder.llm.model_spec import model_provenance

        # Always begin with the immutable workload template. A previously resolved model
        # is never valid for another model.
        provisional = self._workload_plan(workload, conservative_profile)
        backend = provisional.backend_config
        requested = dict(provisional.requested)
        # The process-level opt-out is authoritative over every configuration layer. Keep the
        # resolved plan, status, fingerprint, and native launch arguments in agreement.
        if not self._llama_gpu_enabled:
            backend = replace(backend, gpu_layers=0)
        _validate_resolved(workload, backend)
        # The main GGUF plus ``runtime_identity`` is the logical resident identity. Do not use the
        # modality-specific combined provenance here: text-first and later vision-upgraded forms
        # must select the same plan regardless of load order.
        provenance = model_provenance(model.gguf_path)
        # Resolve the binary once (explicit override or catalog-pinned runtime), fingerprint it and
        # pass it to Rust. Mutating environment between layers would race native getenv calls.
        from chowder.llm.managed_binary import managed_cuda_backend, resolve_llama_server_binary

        binary = resolve_llama_server_binary()
        # The CUDA backend resolves on the same seam and for the same reason. It is a separate
        # lazy target, so a CPU-only host resolves `None` here without touching the artifact
        # source at all, and the base build serves on CPU exactly as before.
        cuda_backend = managed_cuda_backend() if self._llama_gpu_enabled else None
        cuda_library_dirs: tuple[str, ...] = ()
        if cuda_backend is not None:
            from chowder.accel import _cuda_runtime_lib_dirs

            cuda_library_dirs = tuple(_cuda_runtime_lib_dirs())
        try:
            binary_info = binary.stat() if binary is not None else None
            binary_stat = (
                {
                    "path": str(binary.resolve()),
                    "size": binary_info.st_size,
                    "mtime_ns": binary_info.st_mtime_ns,
                }
                if binary is not None and binary_info is not None
                else None
            )
        except OSError:
            binary_stat = {"path": str(binary)} if binary is not None else None
        if binary is not None and binary_stat is not None:
            try:
                from chowder._native import llama_server_build

                binary_stat["build"] = llama_server_build(str(binary))
            except (OSError, RuntimeError):
                # Launch validation remains authoritative and will report the complete diagnostic.
                # The path/stat identity still prevents an unrelated binary from sharing a cache.
                binary_stat["build"] = None
        try:
            cuda_backend_info = cuda_backend.stat() if cuda_backend is not None else None
            cuda_backend_stat = (
                {
                    "path": str(cuda_backend.resolve()),
                    "size": cuda_backend_info.st_size,
                    "mtime_ns": cuda_backend_info.st_mtime_ns,
                }
                if cuda_backend is not None and cuda_backend_info is not None
                else None
            )
        except OSError:
            cuda_backend_stat = {"path": str(cuda_backend)} if cuda_backend is not None else None
        fingerprint_material = {
            "hardware": self.hardware.identity,
            "model_hash": provenance.model_hash,
            "model": provenance.model,
            "runtime_identity": getattr(model, "runtime_identity", None),
            "llama_server": binary_stat,
            "minimum_build": getattr(model.contract, "min_llama_build", None),
            "operation": workload.operation,
            "workload": workload.value,
            "config": backend.requested(),
            # A backend deployment decision is not physical hardware identity, but it is part of
            # exact plan identity. Without this bit, GPU and CPU plans could alias on one host.
            "llama_gpu_enabled": self._llama_gpu_enabled,
            # `llama_gpu_enabled` records the INTENT to offload; this records whether the machine
            # could actually honour it. Without this bit, evidence measured with the CUDA backend
            # present would be replayed on a host that resolves no backend and serves on CPU —
            # the same silent-reuse bug the flag above exists to prevent.
            "cuda_backend": cuda_backend_stat,
        }
        fingerprint = hashlib.sha256(
            json.dumps(fingerprint_material, sort_keys=True).encode()
        ).hexdigest()

        source = "explicit" if requested else provisional.source
        explanation = dict(provisional.explanation)
        explanation.update(
            explicit_fields=sorted(requested),
            selection_reason=(
                "explicit_constraints_over_conservative_profile"
                if requested
                else explanation["selection_reason"]
            ),
        )
        explanation.update(
            model=provenance.model,
            model_hash=provenance.model_hash,
            runtime_identity=getattr(model, "runtime_identity", None),
            llama_server=binary_stat,
            hardware=self.hardware.status(),
        )
        assert backend.parallel is not None
        plan = LaunchPlan(
            operation=workload.operation,
            workload=workload,
            backend_config=backend,
            concurrency=backend.parallel,
            source=source,
            explanation=explanation,
            fingerprint=fingerprint,
            requested=requested,
        )
        with self._lock:
            self._plans[(workload, fingerprint)] = plan
        return replace(
            model,
            runtime=plan.backend_config,
            runtime_source=plan.source,
            runtime_fingerprint=plan.fingerprint,
            llama_gpu_enabled=self._llama_gpu_enabled,
            # The fingerprinted binary rides the spec to the Rust spawn (ResolvedModelSpec);
            # Native launch rejects None; it never discovers a substitute binary.
            server_binary=str(binary) if binary is not None else None,
            # Rides the spec for the same reason the binary does; None is the ordinary CPU case.
            cuda_backend=str(cuda_backend) if cuda_backend is not None else None,
            cuda_library_dirs=cuda_library_dirs,
        )

    def status(self, resident_statuses: dict[WorkloadId, list[dict[str, Any]]]) -> dict[str, Any]:
        with self._lock:
            plans = dict(self._plans)
            workload_plans = dict(self._workload_plans)
        function_status: dict[str, dict[str, Any]] = {}
        workloads = sorted(
            set(workload_plans).union(workload for workload, _ in plans),
            key=lambda workload: workload.value,
        )
        for workload in workloads:
            residents = resident_statuses.get(workload, [])
            workload_instances = [
                plan for (planned, _), plan in plans.items() if planned == workload
            ]
            resident_fingerprints = {
                resident.get("fingerprint") for resident in residents if resident.get("fingerprint")
            }
            matching_instances = [
                plan for plan in workload_instances if plan.fingerprint in resident_fingerprints
            ]
            primary = (
                matching_instances[0]
                if len(matching_instances) == 1
                else workload_instances[0]
                if len(workload_instances) == 1
                else workload_plans[workload]
            )
            status = primary.status(resident=len(residents) == 1)
            if len(residents) == 1:
                effective = residents[0]
                status.update(
                    effective=effective["effective"],
                    concurrency=effective["concurrency"],
                    source=effective["source"],
                    fingerprint=effective["fingerprint"] or primary.fingerprint,
                    residents=residents,
                )
            elif len(residents) > 1:
                # Workload-level effective settings are ambiguous when several
                # residents coexist. Preserve every model-specific record instead of selecting the
                # manager's arbitrary first dictionary entry.
                status.update(
                    state="multiple_residents",
                    effective=None,
                    concurrency=None,
                    source="multiple",
                    fingerprint=None,
                    residents=residents,
                )
            if workload_instances:
                instance_statuses: list[dict[str, Any]] = []
                for plan in workload_instances:
                    instance_effective: dict[str, Any] | None = None
                    for resident in residents:
                        if resident.get("fingerprint") == plan.fingerprint:
                            instance_effective = resident
                            break
                    instance = plan.status(resident=instance_effective is not None)
                    if instance_effective is not None:
                        instance.update(
                            effective=instance_effective["effective"],
                            concurrency=instance_effective["concurrency"],
                            source=instance_effective["source"],
                            fingerprint=instance_effective["fingerprint"] or plan.fingerprint,
                        )
                    instance_statuses.append(instance)
                status["instances"] = instance_statuses
            operation_status = function_status.setdefault(
                workload.operation,
                {
                    "route": workload.operation,
                    "state": "planned",
                    "requested": {},
                    "effective": None,
                    "concurrency": None,
                    "source": None,
                    "targets": {},
                },
            )
            operation_status["targets"][workload.value] = status

        for operation_status in function_status.values():
            targets = list(operation_status["targets"].values())
            residents = [resident for target in targets for resident in target.get("residents", ())]
            planned = {target["planned_concurrency"] for target in targets}
            operation_status["planned_concurrency"] = (
                next(iter(planned)) if len(planned) == 1 else None
            )
            if len(residents) == 1:
                resident = residents[0]
                operation_status.update(
                    state="resident",
                    effective=resident["effective"],
                    concurrency=resident["concurrency"],
                    source=resident["source"],
                )
            elif len(residents) > 1:
                operation_status.update(state="multiple_residents", source="multiple")
        return {
            "active": True,
            "hardware": self.hardware.status(),
            "requested": self.config.requested(),
            # Function/target launch plans: effective resident state, distinct from "requested".
            "functions": function_status,
        }

    def workload_for_fingerprint(self, fingerprint: str | None) -> WorkloadId | None:
        if not fingerprint:
            return None
        with self._lock:
            return next(
                (
                    workload
                    for (workload, planned_fingerprint) in self._plans
                    if planned_fingerprint == fingerprint
                ),
                None,
            )


__all__ = [
    "HardwareProfile",
    "LaunchPlan",
    "LocalRuntimeState",
    "detect_hardware",
]
