"""Lazy, exact launch planning for Chowder's whisper.cpp media transcription."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chowder._flight_contract import FLIGHT_WIRE_VERSION, STALE_WHISPER_REVISION, refusal_code
from chowder.model_runtime import LocalTranscriptionConfig
from chowder.reader_config import normalize_reader_config
from chowder.runtime.artifact_identity import ArtifactIdentity, identify_local_artifact
from chowder.runtime.artifact_progress import announcing_artifact_downloads
from chowder.runtime.artifact_reference import ArtifactReference
from chowder.runtime.hardware import planning_hardware as _planning_hardware
from chowder.runtime.model_artifact import ArtifactResolutionError
from chowder.runtime.plan import PlanMetadata, canonical_fingerprint
from chowder.whisper.artifacts import (
    WHISPER_DEFAULT_MODEL_SPEC,
    resolve_default_whisper_resource,
    resolve_whisper_resource,
)

if TYPE_CHECKING:
    from chowder._progress import ProgressRouter, ProgressSink
    from chowder.reader_config import ReaderConfig

WHISPER_PLANNER_VERSION = 1
WHISPER_DECODER_CONTRACT_VERSION = 1
WHISPER_OUTPUT_EQUIVALENCE_VERSION = 1
# Local-only postprocessing, not the provider-neutral Flight decoder contract.
# Changes invalidate both exact outputs and the exceptional offline lookup hint.
WHISPER_LOCAL_SEGMENT_POLICY = "incremental-native-causal-normalization-eof-v2"
WHISPER_AUDIO_FEATURE_ERROR = (
    "media transcription needs chowder built with the `audio` feature (whisper.cpp); "
    "this build has it disabled. Rebuild without --no-default-features."
)
_LOCAL_WHISPER_PLAN_REQUIRED = (
    "local whisper.cpp execution requires a frozen launch plan; "
    "resolve one through LocalRuntimeConfig"
)


class WhisperOperation(StrEnum):
    READ_AUDIO = "read_audio"
    READ_VIDEOS = "read_videos"


WHISPER_WORKLOAD = "media_transcription"


@dataclass(frozen=True, slots=True)
class WhisperRuntimeIdentity:
    whisper_cpp_version: str
    system_info: str
    gpu_backend: str
    binary_fingerprint: str = "unresolved"

    def fingerprint_material(self) -> dict[str, str]:
        return {
            "whisper_cpp_version": self.whisper_cpp_version,
            "system_info": self.system_info,
            "gpu_backend": self.gpu_backend,
            "binary_fingerprint": self.binary_fingerprint,
        }

    def status(self) -> dict[str, str]:
        return self.fingerprint_material()


@lru_cache(maxsize=1)
def _runtime_identity() -> WhisperRuntimeIdentity:
    try:
        from chowder._native import whisper_runtime_identity
    except (ImportError, AttributeError) as exc:
        raise ModuleNotFoundError(WHISPER_AUDIO_FEATURE_ERROR) from exc

    # Seed the managed paths BEFORE the first identity query: that query resolves the library, and
    # the resolution is once-per-process. Only the explicit or catalog-pinned directory is
    # eligible; missing acquisition must not silently select a different system/developer build.
    from chowder._native import configure_whisper_runtime
    from chowder.whisper.managed_runtime import (
        managed_whisper_cuda_backend,
        managed_whisper_runtime,
    )

    runtime = managed_whisper_runtime()
    if runtime is not None and not Path(runtime).is_dir():
        raise ValueError(
            f"Whisper runtime directory does not exist or is not a directory: {runtime}. "
            "Set CHOWDER_WHISPER_RUNTIME_DIR to a valid runtime bundle directory, "
            "or remove the override to use managed installation."
        )
    backend = managed_whisper_cuda_backend()
    configure_whisper_runtime(str(runtime) if runtime else None, str(backend) if backend else None)

    value = json.loads(whisper_runtime_identity())
    # The upstream version string alone cannot distinguish stock whisper.cpp
    # from our approved continuation/normalization build. Hash the resolved
    # bundle once, streaming each file, before attributing reusable outputs.
    files = (
        sorted(p for p in Path(runtime).iterdir() if ".so" in p.name or ".dylib" in p.name)
        if runtime is not None
        else []
    )
    if backend is not None:
        files.append(Path(backend))
    material = {}
    for path in files:
        with path.open("rb") as source:
            material[path.name] = hashlib.file_digest(source, "sha256").hexdigest()
    binary_fingerprint = (
        canonical_fingerprint("chowder.whisper.runtime-binaries", 1, material)
        if material
        else "unresolved"
    )
    return WhisperRuntimeIdentity(
        whisper_cpp_version=str(value["whisper_cpp_version"]),
        system_info=str(value["system_info"]),
        gpu_backend=str(value["gpu_backend"]),
        binary_fingerprint=binary_fingerprint,
    )


@dataclass(frozen=True, slots=True)
class WhisperContextConfig:
    use_gpu: bool
    flash_attn: bool
    gpu_device: int

    def status(self) -> dict[str, bool | int]:
        return {
            "use_gpu": self.use_gpu,
            "flash_attn": self.flash_attn,
            "gpu_device": self.gpu_device,
        }


@dataclass(frozen=True, slots=True)
class WhisperResidentPlan:
    model_spec: str
    artifact: ArtifactIdentity
    reference: ArtifactReference = field(compare=False, repr=False)
    runtime: WhisperRuntimeIdentity
    hardware_identity: str
    context: WhisperContextConfig
    fingerprint: str

    def status(self) -> dict[str, Any]:
        return {
            "model_spec": self.model_spec,
            "artifact": self.artifact.status(),
            "runtime": self.runtime.status(),
            "hardware_identity": self.hardware_identity,
            "context": self.context.status(),
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True, slots=True)
class WhisperExecutionPlan:
    threads: int
    decoder_contract_version: int
    output_equivalence_id: str

    def status(self) -> dict[str, int | str]:
        return {
            "threads": self.threads,
            "decoder_contract_version": self.decoder_contract_version,
            "output_equivalence_id": self.output_equivalence_id,
        }


@dataclass(frozen=True, slots=True)
class WhisperSchedulingPlan:
    state_concurrency: int
    media_window: int

    def status(self) -> dict[str, int]:
        return {
            "state_concurrency": self.state_concurrency,
            "media_window": self.media_window,
        }


@dataclass(frozen=True, slots=True)
class WhisperLaunchPlan:
    operation: WhisperOperation
    resident: WhisperResidentPlan
    execution: WhisperExecutionPlan
    scheduling: WhisperSchedulingPlan
    metadata: PlanMetadata

    @property
    def fingerprint(self) -> str:
        return self.metadata.fingerprint

    @property
    def model_path(self) -> str:
        return str(self.resident.artifact.path)

    @property
    def artifact_reference(self) -> ArtifactReference:
        return self.resident.reference

    @property
    def model_hash(self) -> str:
        return self.resident.artifact.sha256

    @property
    def native_json(self) -> str:
        return json.dumps(
            {
                "resident_fingerprint": self.resident.fingerprint,
                "plan_fingerprint": self.fingerprint,
                "model_hash": self.model_hash,
                **self.resident.context.status(),
                "threads": self.execution.threads,
                **self.scheduling.status(),
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    def status(self, effective: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "operation": self.operation.value,
            "workload": WHISPER_WORKLOAD,
            "state": "effective" if effective is not None else "planned",
            "resident": self.resident.status(),
            "execution": self.execution.status(),
            "scheduling": self.scheduling.status(),
            "effective": effective,
            **self.metadata.status(),
        }


def _require_local_plan(plan: object) -> WhisperLaunchPlan:
    """Narrow an execution plan to the exact local Whisper plan contract."""

    if not isinstance(plan, WhisperLaunchPlan):
        raise TypeError(_LOCAL_WHISPER_PLAN_REQUIRED)
    return plan


def _require_local_native_plan(plan: object) -> str:
    """Return a local plan's native payload without masking property failures."""

    return _require_local_plan(plan).native_json


class WhisperRuntimeState:
    """One Engine/server's normalized request plus lazy, operation-specific exact plans."""

    def __init__(
        self,
        config: LocalTranscriptionConfig | None = None,
        *,
        load_progress: ProgressRouter | ProgressSink | None = None,
        reader_config: ReaderConfig | None = None,
    ) -> None:
        self.config = config or LocalTranscriptionConfig()
        self._reader_config = normalize_reader_config(reader_config)
        self._load_progress = load_progress
        self._condition = threading.Condition()
        self._plans: dict[WhisperOperation, WhisperLaunchPlan] = {}
        self._resolving: set[WhisperOperation] = set()

    @property
    def media_window(self) -> int:
        """Projection-safe scheduling template; requires no artifact or hardware resolution."""

        return self._reader_config.source_concurrency

    @property
    def model_configured(self) -> bool:
        """Whether the caller supplied an artifact that should be validated before decoding.

        On a cold source without a transcript locator, the managed default stays lazy until
        nonempty PCM proves transcription is necessary. An explicit override keeps the fail-loud,
        decode-free validation behavior.
        """

        return self.config.model is not None

    def cache_request_identity(self) -> str:
        """Stable semantic request key for the exceptional offline transcript locator.

        Scheduling is excluded: it cannot change transcript bytes. The exact output identity stored
        behind this key remains the cache authority; this value is only a lookup hint.
        """

        config = self.config
        return canonical_fingerprint(
            "chowder.whisper.cache-request",
            WHISPER_OUTPUT_EQUIVALENCE_VERSION,
            {
                "model_spec": config.model or WHISPER_DEFAULT_MODEL_SPEC,
                "whisper_cpp": config.whisper_cpp.requested(),
                "segment_policy": WHISPER_LOCAL_SEGMENT_POLICY,
            },
        )

    def resolve(self, operation: WhisperOperation | str) -> WhisperLaunchPlan:
        operation = WhisperOperation(operation)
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

    def resolved(self, operation: WhisperOperation | str) -> WhisperLaunchPlan | None:
        operation = WhisperOperation(operation)
        with self._condition:
            return self._plans.get(operation)

    def effective_media_window(self, operation: WhisperOperation | str) -> int:
        """Return only successfully exercised native capacity; unresolved/planned stays serial."""

        plan = self.resolved(operation)
        if plan is None:
            return 1
        record = self._effective_record(plan)
        if (
            record is not None
            and isinstance(record.get("media_window"), int)
            and not isinstance(record["media_window"], bool)
            and record["media_window"] > 0
        ):
            return int(record["media_window"])
        return 1

    def output_identity(self, plan: Any) -> str | None:
        """The single selected context determines the output identity."""
        local_plan = _require_local_plan(plan)
        return local_plan.execution.output_equivalence_id

    def cache_output_identity(self, plan: Any) -> str | None:
        """Cache reads use the same exact selected output identity as publication."""
        return self.output_identity(plan)

    def cache_candidate_identities(self, plan: Any) -> tuple[str, ...]:
        """Only the selected context's identity can authorize a cache replay."""
        local_plan = _require_local_plan(plan)
        return (local_plan.execution.output_equivalence_id,)

    @staticmethod
    def _effective_record(plan: WhisperLaunchPlan) -> dict[str, Any] | None:
        try:
            from chowder._native import whisper_runtime_status

            records = json.loads(whisper_runtime_status())
        except (ImportError, AttributeError, ValueError, TypeError):
            return None
        return next(
            (
                record
                for record in records
                if isinstance(record, dict) and record.get("plan_fingerprint") == plan.fingerprint
            ),
            None,
        )

    def _resolve(self, operation: WhisperOperation) -> WhisperLaunchPlan:
        configured_model_spec = self.config.model
        model_spec = configured_model_spec or WHISPER_DEFAULT_MODEL_SPEC
        with announcing_artifact_downloads(self._load_progress, route=operation.value):
            try:
                resource = (
                    resolve_default_whisper_resource()
                    if configured_model_spec is None
                    else resolve_whisper_resource(model_spec)
                )
            except ArtifactResolutionError as error:
                if configured_model_spec is not None:
                    raise
                raise ArtifactResolutionError(
                    f"{error}; alternatively, set LocalRuntimeConfig(transcription="
                    "LocalTranscriptionConfig(model=...)) to a local Whisper model file"
                ) from error
            artifact = identify_local_artifact(resource.path)
        hardware = _planning_hardware()
        runtime = _runtime_identity()
        requested_backend = self.config.whisper_cpp
        requested = self.config.requested()
        requested["reader_config"] = self._reader_config.requested()
        # Record whether accelerator selection was explicit; initialization never
        # substitutes a different context if the selected one fails.
        gpu_constraints_explicit = (
            requested_backend.use_gpu is not None
            or requested_backend.flash_attn is True
            or requested_backend.gpu_device is not None
        )

        automatic_gpu = runtime.gpu_backend != "cpu" and hardware.accelerator == runtime.gpu_backend
        use_gpu = requested_backend.use_gpu
        use_gpu = automatic_gpu if use_gpu is None else use_gpu
        if use_gpu and runtime.gpu_backend == "cpu":
            raise ValueError(
                "Whisper use_gpu=True requires a whisper.cpp runtime whose accelerator backend "
                "registered; this process resolved CPU backends only. On a GPU host the usual "
                "causes are CHOWDER_WHISPER_GPU=0 or CHOWDER_MANAGED_WHISPER_RUNTIME=0, either of "
                "which stops the accelerator artifact resolving — check whisper_runtime_identity()"
            )
        if requested_backend.gpu_device is not None and use_gpu is False:
            raise ValueError("Whisper gpu_device conflicts with use_gpu=False")
        # Apple Silicon Metal follows the pinned upstream default, supported by upstream
        # M1 Pro/M2 Ultra and local M2 Pro measurements.
        # Other backends keep their conservative defaults; explicit overrides win below.
        apple_silicon_metal = (
            use_gpu
            and hardware.platform == "darwin"
            and hardware.machine in {"arm64", "aarch64"}
            and hardware.accelerator == "metal"
            and runtime.gpu_backend == "metal"
        )
        flash_attn = requested_backend.flash_attn
        if flash_attn is None:
            flash_attn = apple_silicon_metal
            flash_attn_source = (
                "apple_silicon_metal_default" if apple_silicon_metal else "conservative"
            )
        else:
            flash_attn_source = "explicit"
        if flash_attn and not use_gpu:
            raise ValueError("Whisper flash_attn=True requires use_gpu=True")
        context = WhisperContextConfig(
            use_gpu=use_gpu,
            flash_attn=flash_attn,
            gpu_device=requested_backend.gpu_device or 0,
        )
        threads = requested_backend.threads or max(
            1, hardware.cpu_performance_core_count or hardware.cpu_count or 1
        )
        # Source/decode lookahead is separate from native execution admission.
        # Several bounded source windows may be prepared, but the resident still
        # owns only one executing whisper.cpp state (no custom GPU batching).
        media_window = self.media_window
        scheduling = WhisperSchedulingPlan(
            state_concurrency=1,
            media_window=media_window,
        )
        resident_fingerprint = canonical_fingerprint(
            "chowder.whisper.resident",
            WHISPER_PLANNER_VERSION,
            {
                "artifact": artifact.fingerprint_material(),
                "runtime": runtime.fingerprint_material(),
                "hardware_identity": hardware.identity,
                "context": context.status(),
            },
        )
        output_equivalence_id = canonical_fingerprint(
            "chowder.whisper.output",
            WHISPER_OUTPUT_EQUIVALENCE_VERSION,
            {
                "resident": resident_fingerprint,
                "threads": threads,
                "decoder_contract_version": WHISPER_DECODER_CONTRACT_VERSION,
                "segment_policy": WHISPER_LOCAL_SEGMENT_POLICY,
            },
        )
        execution = WhisperExecutionPlan(
            threads=threads,
            decoder_contract_version=WHISPER_DECODER_CONTRACT_VERSION,
            output_equivalence_id=output_equivalence_id,
        )
        fingerprint = canonical_fingerprint(
            "chowder.whisper.plan",
            WHISPER_PLANNER_VERSION,
            {
                "operation": operation.value,
                "workload": WHISPER_WORKLOAD,
                "resident": resident_fingerprint,
                "execution": execution.status(),
                "scheduling": scheduling.status(),
            },
        )
        explicit = bool(self.config.whisper_cpp.requested())
        return WhisperLaunchPlan(
            operation=operation,
            resident=WhisperResidentPlan(
                model_spec=model_spec,
                artifact=artifact,
                reference=resource.reference,
                runtime=runtime,
                hardware_identity=hardware.identity,
                context=context,
                fingerprint=resident_fingerprint,
            ),
            execution=execution,
            scheduling=scheduling,
            metadata=PlanMetadata(
                source="explicit" if explicit else "conservative",
                requested=requested,
                fingerprint=fingerprint,
                explanation={
                    "selection_reason": (
                        "explicit_constraints_over_conservative_profile"
                        if explicit
                        else "platform_conservative_profile"
                    ),
                    "hardware": hardware.status(),
                    "planner_version": WHISPER_PLANNER_VERSION,
                    "use_gpu_source": (
                        "explicit" if requested_backend.use_gpu is not None else "automatic"
                    ),
                    "flash_attn_source": flash_attn_source,
                    "gpu_constraints_source": (
                        "explicit" if gpu_constraints_explicit else "automatic"
                    ),
                },
            ),
        )

    def status(self) -> dict[str, Any]:
        from chowder.whisper.proxy import WHISPER_CPP_BACKEND

        with self._condition:
            plans = dict(self._plans)
        template = self.config
        effective: dict[str, dict[str, Any]] = {}
        try:
            from chowder._native import whisper_runtime_status

            records = json.loads(whisper_runtime_status())
            effective = {
                str(record["plan_fingerprint"]): record
                for record in records
                if isinstance(record, dict) and record.get("plan_fingerprint")
            }
        except (ImportError, AttributeError):
            pass
        operations: dict[str, Any] = {}
        for operation in WhisperOperation:
            plan = plans.get(operation)
            operations[operation.value] = (
                plan.status(effective.get(plan.fingerprint))
                if plan is not None
                else {
                    "operation": operation.value,
                    "workload": WHISPER_WORKLOAD,
                    "state": "template",
                    "requested": template.requested(),
                    "resolved": None,
                    "effective": None,
                    "scheduling": {
                        "state_concurrency": 1,
                        "media_window": self.media_window,
                    },
                    "conditional": True,
                }
            )
        return {
            "active": True,
            "backend": WHISPER_CPP_BACKEND,
            "requested": template.requested(),
            "reader_config": self._reader_config.requested(),
            "operations": operations,
        }


@dataclass(frozen=True, slots=True)
class RemoteWhisperExecutionPlan:
    output_equivalence_id: str | None
    threads: None = None


@dataclass(frozen=True, slots=True)
class RemoteWhisperLaunchPlan:
    operation: WhisperOperation
    model: str
    model_hash: str
    remote_revision: str
    execution: RemoteWhisperExecutionPlan
    scheduling: WhisperSchedulingPlan
    candidate_output_equivalence_ids: tuple[str, ...]

    @property
    def model_path(self) -> str:
        """Display-only server model name; no server path crosses the wire."""

        return self.model

    @property
    def native_json(self) -> None:
        return None


class RemoteWhisperRuntimeState:
    """Lazy client view of a server-owned transcription revision.

    No ``LocalRuntimeConfig`` or hardware/runtime setting is accepted here. The server advertises
    a bounded client transport window; server state admission remains private.
    """

    def __init__(self, endpoint: str, token: str | None) -> None:
        self.endpoint = endpoint
        self.token = token
        self._condition = threading.Condition()
        self._capability: dict[str, Any] | None = None
        self._resolving = False
        self._media_effective: tuple[str, str, str] | None = None

    @property
    def media_window(self) -> int:
        with self._condition:
            capability = self._capability
        return int(capability["max_inflight_transcriptions"]) if capability is not None else 1

    @property
    def model_configured(self) -> bool:
        """The server capability is the remote model binding."""

        return True

    def cache_request_identity(self) -> str:
        """Stable locator hint for this service endpoint; capability candidates remain authority."""

        return canonical_fingerprint(
            "chowder.remote-whisper.cache-request",
            WHISPER_OUTPUT_EQUIVALENCE_VERSION,
            {"endpoint": self.endpoint},
        )

    def resolve(self, operation: WhisperOperation | str) -> RemoteWhisperLaunchPlan:
        operation = WhisperOperation(operation)
        with self._condition:
            while self._resolving:
                self._condition.wait()
            capability = self._capability
        capability = capability if capability is not None else self._refresh_capability()
        return self._plan(operation, capability)

    def resolve_fresh(self, operation: WhisperOperation | str) -> RemoteWhisperLaunchPlan:
        """Fetch one fresh capability for a new media scan, then pin it for that scan."""

        operation = WhisperOperation(operation)
        return self._plan(operation, self._refresh_capability())

    def _refresh_capability(self) -> dict[str, Any]:
        with self._condition:
            while self._resolving:
                self._condition.wait()
            self._resolving = True
        try:
            from chowder._native import remote_whisper_capability

            decoded = json.loads(remote_whisper_capability(self.endpoint, self.token))
            if not isinstance(decoded, dict):
                raise RuntimeError("remote transcription capability is not a JSON object")
            resolved: dict[str, Any] = decoded
            if type(resolved.get("v")) is not int or resolved["v"] != FLIGHT_WIRE_VERSION:
                raise RuntimeError(
                    "remote transcription capability uses an incompatible Flight wire "
                    f"version {resolved.get('v')!r}; this client requires {FLIGHT_WIRE_VERSION}"
                )
            if (
                type(resolved.get("decoder_contract_version")) is not int
                or resolved["decoder_contract_version"] != WHISPER_DECODER_CONTRACT_VERSION
            ):
                raise RuntimeError(
                    "remote transcription capability uses an incompatible decoder contract "
                    f"version {resolved.get('decoder_contract_version')!r}; this client requires "
                    f"{WHISPER_DECODER_CONTRACT_VERSION}"
                )
            provenance = (
                resolved.get("revision"),
                resolved.get("model"),
                resolved.get("model_hash"),
            )
            if not all(isinstance(value, str) and value for value in provenance):
                raise RuntimeError(
                    "remote transcription capability lacks exact model/revision provenance"
                )
            candidates = resolved.get("output_equivalence_ids")
            if not (
                isinstance(candidates, list)
                and candidates
                and all(isinstance(value, str) and value for value in candidates)
            ):
                raise RuntimeError(
                    "remote transcription capability lacks exact candidate output identities"
                )
            effective_output = resolved.get("output_equivalence_id")
            if effective_output is not None and (
                not isinstance(effective_output, str) or effective_output not in candidates
            ):
                raise RuntimeError(
                    "remote transcription capability has invalid effective output provenance"
                )
            transport_window = resolved.get("max_inflight_transcriptions")
            if (
                not isinstance(transport_window, int)
                or isinstance(transport_window, bool)
                or transport_window <= 0
            ):
                raise RuntimeError(
                    "remote transcription capability lacks a positive transport window"
                )
        except BaseException:
            with self._condition:
                self._resolving = False
                self._condition.notify_all()
            raise
        with self._condition:
            self._capability = resolved
            self._resolving = False
            self._condition.notify_all()
        return resolved

    @staticmethod
    def _plan(operation: WhisperOperation, capability: dict[str, Any]) -> RemoteWhisperLaunchPlan:
        assert capability is not None
        revision = str(capability["revision"])
        return RemoteWhisperLaunchPlan(
            operation=operation,
            model=str(capability["model"]),
            model_hash=str(capability["model_hash"]),
            remote_revision=revision,
            execution=RemoteWhisperExecutionPlan(
                output_equivalence_id=(
                    str(capability["output_equivalence_id"])
                    if capability.get("output_equivalence_id") is not None
                    else None
                )
            ),
            scheduling=WhisperSchedulingPlan(
                state_concurrency=1,
                media_window=int(capability["max_inflight_transcriptions"]),
            ),
            candidate_output_equivalence_ids=tuple(capability["output_equivalence_ids"]),
        )

    def effective_media_window(self, _operation: WhisperOperation | str) -> int:
        """Remote deployment capacity remains server-owned and is never inferred by the client."""

        return self.media_window

    def refresh_after_stale(
        self, plan: Any, error: BaseException
    ) -> RemoteWhisperLaunchPlan | None:
        """Refresh and retry once only for the protocol's explicit pre-inference stale refusal."""

        if not isinstance(plan, RemoteWhisperLaunchPlan):
            raise TypeError("remote Whisper runtime received a local launch plan")
        if refusal_code(error) != STALE_WHISPER_REVISION:
            return None
        return self.resolve_fresh(plan.operation)

    def cache_output_identity(self, plan: Any) -> str | None:
        return self.output_identity(plan)

    def cache_candidate_identities(self, plan: Any) -> tuple[str, ...]:
        if not isinstance(plan, RemoteWhisperLaunchPlan):
            raise TypeError("remote Whisper runtime received a local launch plan")
        return plan.candidate_output_equivalence_ids

    def output_identity(self, plan: Any) -> str | None:
        """Return the server-advertised output identity, never deployment settings."""

        if not isinstance(plan, RemoteWhisperLaunchPlan):
            raise TypeError("remote Whisper runtime received a local launch plan")
        return plan.execution.output_equivalence_id

    def record_media_effective(
        self, plan: RemoteWhisperLaunchPlan, output: str, media_output: str
    ) -> None:
        """Record a validated receipt, not merely a negotiated capability."""
        if output not in plan.candidate_output_equivalence_ids:
            raise ValueError("unexpected media output identity")
        with self._condition:
            if (
                self._capability is not None
                and self._capability["revision"] == plan.remote_revision
            ):
                self._media_effective = plan.remote_revision, output, media_output

    def status(self) -> dict[str, Any]:
        with self._condition:
            capability = None if self._capability is None else dict(self._capability)
            media_effective = self._media_effective
        effective_output: str | None = None
        if (
            capability is not None
            and media_effective is not None
            and media_effective[0] == capability["revision"]
        ):
            effective_output = media_effective[1]
        # Backend labels are diagnostic, not a reason to assume a local implementation
        # before negotiation or when a server provides no label.
        advertised_backend = capability.get("backend") if capability is not None else None
        backend = (
            f"remote_{advertised_backend}"
            if isinstance(advertised_backend, str) and advertised_backend
            else "remote"
        )
        return {
            "active": True,
            "backend": backend,
            "state": (
                "effective"
                if effective_output is not None
                else "negotiated"
                if capability is not None
                else "template"
            ),
            "capability": capability,
            "effective": (
                {"output_equivalence_id": effective_output}
                if effective_output is not None
                else None
            ),
        }


__all__ = [
    "WHISPER_AUDIO_FEATURE_ERROR",
    "WHISPER_DECODER_CONTRACT_VERSION",
    "WHISPER_PLANNER_VERSION",
    "RemoteWhisperLaunchPlan",
    "RemoteWhisperRuntimeState",
    "WhisperLaunchPlan",
    "WhisperOperation",
    "WhisperRuntimeState",
]
