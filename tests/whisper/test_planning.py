from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import chowder
import pytest
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder.runtime.artifact_reference import LocalArtifactReference, ResolvedArtifact
from chowder.whisper import planning


@dataclass(frozen=True)
class _Hardware:
    platform: str = "darwin"
    machine: str = "arm64"
    accelerator: str = "metal"
    cpu_performance_core_count: int | None = 6
    cpu_count: int | None = 10
    identity: str = "test-hardware"
    ram_bytes: int | None = 16 << 30
    available_ram_bytes: int | None = 12 << 30

    def status(self) -> dict[str, Any]:
        return {
            "accelerator": self.accelerator,
            "cpu_performance_core_count": self.cpu_performance_core_count,
            "cpu_count": self.cpu_count,
            "identity": self.identity,
            "ram_bytes": self.ram_bytes,
            "available_ram_bytes": self.available_ram_bytes,
        }


def _runtime(gpu_backend: str = "metal") -> planning.WhisperRuntimeIdentity:
    return planning.WhisperRuntimeIdentity(
        whisper_cpp_version="test-whisper",
        system_info="test-build",
        gpu_backend=gpu_backend,
    )


def _patch_machine(
    monkeypatch: pytest.MonkeyPatch,
    *,
    accelerator: str = "metal",
    backend: str = "metal",
    identity: str = "test-hardware",
) -> None:
    monkeypatch.setattr(
        planning,
        "_planning_hardware",
        lambda: _Hardware(accelerator=accelerator, identity=identity),
    )
    monkeypatch.setattr(planning, "_runtime_identity", lambda: _runtime(backend))


def _model(path: Path, content: bytes = b"stable whisper model") -> Path:
    path.write_bytes(content)
    return path


def test_runtime_binary_change_invalidates_identity_without_version_change(tmp_path, monkeypatch):
    from chowder import _native
    from chowder.whisper import managed_runtime

    library = tmp_path / "libwhisper.1.dylib"
    library.write_bytes(b"continuation implementation one")
    monkeypatch.setattr(managed_runtime, "managed_whisper_runtime", lambda: tmp_path)
    monkeypatch.setattr(managed_runtime, "managed_whisper_cuda_backend", lambda: None)
    monkeypatch.setattr(_native, "configure_whisper_runtime", lambda *_: None)
    monkeypatch.setattr(
        _native,
        "whisper_runtime_identity",
        lambda: json.dumps(
            {
                "whisper_cpp_version": "1.8.3",
                "system_info": "same compiler",
                "gpu_backend": "cpu",
            }
        ),
    )
    planning._runtime_identity.cache_clear()
    try:
        first = planning._runtime_identity()
        library.write_bytes(b"different continuation implementation")
        # Native loading and its identity are frozen within a process. A fresh
        # process (represented by clearing the cache) must not reuse old outputs.
        assert planning._runtime_identity() == first
        planning._runtime_identity.cache_clear()
        second = planning._runtime_identity()
        assert first.whisper_cpp_version == second.whisper_cpp_version
        assert first.binary_fingerprint != second.binary_fingerprint
    finally:
        planning._runtime_identity.cache_clear()


@pytest.mark.parametrize("exists_as_file", [False, True])
def test_invalid_runtime_directory_fails_before_native_configuration(
    tmp_path, monkeypatch, exists_as_file
):
    from chowder import _native
    from chowder.whisper import managed_runtime

    invalid = tmp_path / "not-a-runtime-directory"
    if exists_as_file:
        invalid.write_text("not a directory")
    monkeypatch.setattr(managed_runtime, "managed_whisper_runtime", lambda: invalid)
    monkeypatch.setattr(
        _native, "configure_whisper_runtime", lambda *_: pytest.fail("invalid path reached native")
    )
    planning._runtime_identity.cache_clear()
    try:
        with pytest.raises(ValueError, match="CHOWDER_WHISPER_RUNTIME_DIR"):
            planning._runtime_identity()
    finally:
        planning._runtime_identity.cache_clear()


@pytest.mark.parametrize("stage", ["acquisition", "configuration"])
def test_runtime_setup_errors_are_not_treated_as_old_native_builds(monkeypatch, stage):
    from chowder import _native
    from chowder.whisper import managed_runtime

    error = AttributeError("runtime setup failed")

    def fail(*_):
        raise error

    monkeypatch.setattr(managed_runtime, "managed_whisper_runtime", lambda: None)
    monkeypatch.setattr(managed_runtime, "managed_whisper_cuda_backend", lambda: None)
    monkeypatch.setattr(_native, "configure_whisper_runtime", lambda *_: None)
    monkeypatch.setattr(
        managed_runtime if stage == "acquisition" else _native,
        "managed_whisper_runtime" if stage == "acquisition" else "configure_whisper_runtime",
        fail,
    )
    monkeypatch.setattr(
        _native, "whisper_runtime_identity", lambda: pytest.fail("queried after setup failure")
    )
    planning._runtime_identity.cache_clear()
    try:
        with pytest.raises(AttributeError) as raised:
            planning._runtime_identity()
        assert raised.value is error
    finally:
        planning._runtime_identity.cache_clear()


def test_engine_status_stays_a_template_without_resolving_whisper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        planning,
        "_planning_hardware",
        lambda: pytest.fail("status resolved Whisper hardware"),
    )
    monkeypatch.setattr(
        planning,
        "_runtime_identity",
        lambda: pytest.fail("status initialized whisper.cpp"),
    )

    with chowder.Engine(progress=False) as engine:
        status = engine.status()["local_runtime"]["transcription"]

    assert status["operations"]["read_audio"]["state"] == "template"
    assert status["operations"]["read_videos"]["state"] == "template"


def test_invalid_audio_configuration_is_lazy_for_unrelated_engine_queries() -> None:
    runtime = chowder.LocalRuntimeConfig(
        transcription=chowder.LocalTranscriptionConfig(
            whisper_cpp=chowder.WhisperCppConfig(flash_attn=True)
        )
    )

    with chowder.Engine(local_runtime=runtime, progress=False) as engine:
        assert engine.sql("SELECT 1 AS value").to_arrow_table().column("value").to_pylist() == [1]
        assert (
            engine.status()["local_runtime"]["transcription"]["operations"]["read_audio"]["state"]
            == "template"
        )


@pytest.mark.parametrize("concurrency", [1, 4, 8])
def test_typed_configuration_drives_the_launch_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, concurrency: int
) -> None:
    _patch_machine(monkeypatch)
    typed_model = _model(tmp_path / "typed.bin", b"typed")
    state = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(
            model=str(typed_model),
            whisper_cpp=chowder.WhisperCppConfig(use_gpu=True, threads=5),
        ),
        reader_config=chowder.ReaderConfig(source_concurrency=concurrency),
    )

    plan = state.resolve("read_audio")

    assert plan.model_path == str(typed_model)
    assert plan.resident.context.use_gpu is True
    assert plan.execution.threads == 5
    assert plan.scheduling.media_window == concurrency
    assert plan.scheduling.state_concurrency == 1


def test_local_segment_policy_invalidates_outputs_and_offline_lookup_not_residency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch)
    config = chowder.LocalTranscriptionConfig(model=str(_model(tmp_path / "model.bin")))
    before = planning.WhisperRuntimeState(config)
    old_locator = before.cache_request_identity()
    old = before.resolve("read_audio")
    monkeypatch.setattr(planning, "WHISPER_LOCAL_SEGMENT_POLICY", "future-policy")
    after = planning.WhisperRuntimeState(config)
    new = after.resolve("read_audio")
    assert old.resident.fingerprint == new.resident.fingerprint
    assert old_locator != after.cache_request_identity()
    assert old.execution.output_equivalence_id != new.execution.output_equivalence_id
    assert old.fingerprint != new.fingerprint
    assert planning.WHISPER_DECODER_CONTRACT_VERSION == 1


def test_whisper_reference_survives_symlinks_without_entering_native_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_machine(monkeypatch)
    blob = _model(tmp_path / "opaque-storage")
    source = tmp_path / "ggml-tiny.en.bin"
    source.symlink_to(blob)
    state = planning.WhisperRuntimeState(chowder.LocalTranscriptionConfig(model=str(source)))
    audio = state.resolve("read_audio")
    video = state.resolve("read_videos")
    assert audio.model_path == str(blob.resolve())
    assert audio.artifact_reference.canonical_name() == source.name
    assert video.artifact_reference == audio.artifact_reference
    assert video.resident.fingerprint == audio.resident.fingerprint
    renamed = replace(
        audio,
        resident=replace(
            audio.resident, reference=LocalArtifactReference.from_path(tmp_path / "alias.bin")
        ),
    )
    assert renamed.native_json == audio.native_json
    assert renamed.fingerprint == audio.fingerprint
    assert renamed.resident.status() == audio.resident.status()


def test_omitted_model_lazily_resolves_the_managed_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch)
    managed = _model(tmp_path / "ggml-tiny.en.bin", b"managed")
    calls: list[str] = []

    def resolve_default() -> ResolvedArtifact:
        calls.append("default")
        return ResolvedArtifact.local(managed)

    monkeypatch.setattr(planning, "resolve_default_whisper_resource", resolve_default)
    monkeypatch.setattr(
        planning,
        "resolve_whisper_resource",
        lambda _spec: pytest.fail("an omitted model must use the managed resolver"),
    )
    state = planning.WhisperRuntimeState()

    assert state.model_configured is False
    plan = state.resolve("read_audio")

    assert calls == ["default"]
    assert plan.model_path == str(managed)
    assert plan.resident.model_spec == planning.WHISPER_DEFAULT_MODEL_SPEC


def test_inaccessible_managed_default_names_the_user_model_escape_hatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        planning,
        "resolve_default_whisper_resource",
        lambda: (_ for _ in ()).throw(
            planning.ArtifactResolutionError("cannot access pinned Whisper artifact")
        ),
    )

    with pytest.raises(
        planning.ArtifactResolutionError,
        match=r"LocalRuntimeConfig.*LocalTranscriptionConfig\(model=\.\.\.\)",
    ):
        planning.WhisperRuntimeState().resolve("read_audio")


def test_pre_release_environment_aliases_are_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch)
    env_model = _model(tmp_path / "ignored.bin")
    typed_model = _model(tmp_path / "typed.bin")
    monkeypatch.setenv("CHOWDER_WHISPER_MODEL", str(env_model))
    # Leave CHOWDER_WHISPER_GPU unset so the live CUDA opt-out is not exercised here.
    # Its acquisition behavior is covered in tests/whisper/test_managed_runtime.py.
    monkeypatch.setenv("CHOWDER_WHISPER_THREADS", "2")
    monkeypatch.setenv("CHOWDER_TRANSCRIBE_CONCURRENCY", "3")

    plan = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(
            model=str(typed_model),
            whisper_cpp=chowder.WhisperCppConfig(use_gpu=True, threads=5),
        ),
        reader_config=chowder.ReaderConfig(source_concurrency=4),
    ).resolve("read_audio")

    assert plan.model_path == str(typed_model)
    assert plan.resident.context.use_gpu is True
    assert plan.execution.threads == 5
    assert plan.scheduling.media_window == 4


def test_operations_share_resident_and_output_identity_but_not_complete_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch)
    state = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(_model(tmp_path / "model.bin")))
    )

    audio = state.resolve("read_audio")
    video = state.resolve("read_videos")

    assert audio.resident.fingerprint == video.resident.fingerprint
    assert audio.execution.output_equivalence_id == video.execution.output_equivalence_id
    assert audio.fingerprint != video.fingerprint


def test_identical_model_bytes_at_different_paths_share_resident_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch)
    one = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(_model(tmp_path / "one.bin")))
    ).resolve("read_audio")
    two = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(_model(tmp_path / "two.bin")))
    ).resolve("read_audio")

    assert one.resident.fingerprint == two.resident.fingerprint
    assert one.model_hash == two.model_hash


def test_model_mutation_changes_resident_and_output_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch)
    model = _model(tmp_path / "model.bin", b"first")
    first = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(model))
    ).resolve("read_audio")
    model.write_bytes(b"second")
    second = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(model))
    ).resolve("read_audio")

    assert first.model_hash != second.model_hash
    assert first.resident.fingerprint != second.resident.fingerprint
    assert first.execution.output_equivalence_id != second.execution.output_equivalence_id


def test_hardware_changes_resident_and_output_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model(tmp_path / "model.bin")
    _patch_machine(monkeypatch, identity="apple-m2-pro")
    first = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(model))
    ).resolve("read_audio")
    _patch_machine(monkeypatch, identity="apple-m4-max")
    second = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(model))
    ).resolve("read_audio")

    assert first.resident.hardware_identity == "apple-m2-pro"
    assert second.resident.hardware_identity == "apple-m4-max"
    assert first.resident.fingerprint != second.resident.fingerprint
    assert first.execution.output_equivalence_id != second.execution.output_equivalence_id


def test_explicit_gpu_requires_a_registered_accelerator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch, accelerator="cuda", backend="cpu")
    state = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(
            model=str(_model(tmp_path / "model.bin")),
            whisper_cpp=chowder.WhisperCppConfig(use_gpu=True),
        )
    )

    # Assert the missing-accelerator fact independently of diagnostic wording.
    with pytest.raises(ValueError, match="accelerator backend"):
        state.resolve("read_audio")


def test_native_plan_carries_exact_identity_without_backend_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch)
    automatic = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(_model(tmp_path / "automatic.bin")))
    ).resolve("read_audio")
    explicit = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(
            model=str(_model(tmp_path / "explicit.bin")),
            whisper_cpp=chowder.WhisperCppConfig(use_gpu=True),
        )
    ).resolve("read_audio")

    automatic_native = json.loads(automatic.native_json)
    explicit_native = json.loads(explicit.native_json)
    assert automatic_native["model_hash"] == automatic.model_hash
    assert automatic_native["use_gpu"] is True
    assert explicit_native["use_gpu"] is True
    assert "fallback_contexts" not in automatic_native
    assert "fallback_contexts" not in explicit_native
    assert "fallback_candidates" not in automatic.status()


def test_effective_whisper_status_preserves_selected_plan_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chowder._native as native

    _patch_machine(monkeypatch)
    state = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(_model(tmp_path / "model.bin")))
    )
    plan = state.resolve("read_audio")
    monkeypatch.setattr(
        native,
        "whisper_runtime_status",
        lambda: json.dumps(
            [
                {
                    "plan_fingerprint": plan.fingerprint,
                    "resident_fingerprint": plan.resident.fingerprint,
                }
            ]
        ),
    )

    status = state.status()["operations"]["read_audio"]

    assert status["source"] == plan.metadata.source
    assert status["fallback_reason"] is None


@pytest.mark.parametrize(
    "backend",
    [
        chowder.WhisperCppConfig(flash_attn=True),
        chowder.WhisperCppConfig(gpu_device=2),
        chowder.WhisperCppConfig(gpu_device=0),
    ],
    ids=["flash-on", "device-two", "device-zero"],
)
def test_any_explicit_gpu_constraint_disables_automatic_cpu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: chowder.WhisperCppConfig
) -> None:
    _patch_machine(monkeypatch)
    plan = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(
            model=str(_model(tmp_path / "model.bin")), whisper_cpp=backend
        )
    ).resolve("read_audio")

    assert plan.resident.context.use_gpu is True
    assert plan.metadata.explanation["gpu_constraints_source"] == "explicit"
    assert "fallback_contexts" not in json.loads(plan.native_json)


def test_equivalent_selected_contexts_share_plan_and_output_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch)
    model = _model(tmp_path / "model.bin")
    automatic = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(model))
    ).resolve("read_audio")
    explicit = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(
            model=str(model), whisper_cpp=chowder.WhisperCppConfig(flash_attn=True)
        )
    ).resolve("read_audio")

    assert automatic.resident.fingerprint == explicit.resident.fingerprint
    assert automatic.execution.output_equivalence_id == explicit.execution.output_equivalence_id
    assert automatic.fingerprint == explicit.fingerprint

    state = planning.WhisperRuntimeState()
    assert state.cache_candidate_identities(explicit) == (explicit.execution.output_equivalence_id,)
    assert state.cache_candidate_identities(automatic) == (
        automatic.execution.output_equivalence_id,
    )


def test_native_residency_probe_validates_plan_without_loading_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch)
    plan = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(_model(tmp_path / "model.bin")))
    ).resolve("read_audio")
    from chowder._native import transcribe, whisper_model_resident

    assert whisper_model_resident(plan.native_json) is False
    with pytest.raises(TypeError, match="launch_plan"):
        whisper_model_resident()  # type: ignore[call-arg]
    with pytest.raises(RuntimeError, match="launch plan"):
        whisper_model_resident("{}")
    with pytest.raises(RuntimeError, match="requires a frozen launch plan"):
        transcribe(b"", plan.model_path, "en")


def test_native_cold_load_rejects_model_bytes_changed_after_planning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch)
    model = _model(tmp_path / "model.bin", b"planned")
    plan = planning.WhisperRuntimeState(chowder.LocalTranscriptionConfig(model=str(model))).resolve(
        "read_audio"
    )
    model.write_bytes(b"changed after planning")
    from chowder._native import preload_whisper_model

    with pytest.raises(RuntimeError, match="planned model content changed"):
        preload_whisper_model(plan.model_path, plan.native_json)


def test_hf_blob_filename_is_verified_against_content(tmp_path: Path) -> None:
    from chowder.runtime.artifact_identity import identify_local_artifact

    blob = tmp_path / "blobs" / ("a" * 64)
    blob.parent.mkdir()
    blob.write_bytes(b"not the named digest")

    with pytest.raises(ValueError, match="does not match its SHA-256 filename"):
        identify_local_artifact(blob)


def test_whisper_unexpandable_user_path_has_a_local_file_error() -> None:
    from chowder.whisper.artifacts import resolve_whisper_model

    with pytest.raises(FileNotFoundError, match="cannot expand user path"):
        resolve_whisper_model("~chowder-user-that-does-not-exist/model.bin")


def test_runtime_identity_has_a_clear_no_audio_feature_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder import _native

    planning._runtime_identity.cache_clear()
    monkeypatch.delattr(_native, "whisper_runtime_identity")
    try:
        with pytest.raises(ModuleNotFoundError, match="built with the `audio` feature"):
            planning._runtime_identity()
    finally:
        planning._runtime_identity.cache_clear()


def _remote_capability(**overrides: Any) -> dict[str, Any]:
    capability = {
        "v": FLIGHT_WIRE_VERSION,
        "decoder_contract_version": 1,
        "revision": "deployment-revision",
        "model": "ggml-tiny.en.bin",
        "model_hash": "sha256:model",
        "output_equivalence_id": "output-equivalence",
        "output_equivalence_ids": ["output-equivalence", "fallback-equivalence"],
        "max_inflight_transcriptions": 3,
    }
    capability.update(overrides)
    return capability


@pytest.mark.parametrize("backend", [None, "", "custom-transcriber"])
def test_remote_status_does_not_invent_a_backend(monkeypatch, backend):
    from chowder import _native

    state = planning.RemoteWhisperRuntimeState("grpc://unused", None)
    assert state.status()["backend"] == "remote"
    capability = _remote_capability()
    if backend is not None:
        capability["backend"] = backend
    monkeypatch.setattr(_native, "remote_whisper_capability", lambda *_: json.dumps(capability))
    state.resolve("read_audio")
    assert state.status()["backend"] == (f"remote_{backend}" if backend else "remote")


def test_flight_wire_version_matches_the_native_client() -> None:
    from chowder._flight_contract import FLIGHT_WIRE_VERSION
    from chowder._native import flight_wire_version

    assert flight_wire_version() == FLIGHT_WIRE_VERSION


def test_remote_transcription_accepts_only_the_exact_protocol_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder import _native

    monkeypatch.setattr(
        _native,
        "remote_whisper_capability",
        lambda _endpoint, _token: json.dumps(_remote_capability()),
    )

    plan = planning.RemoteWhisperRuntimeState("grpc://example", None).resolve("read_audio")

    assert plan.remote_revision == "deployment-revision"
    assert plan.execution.output_equivalence_id == "output-equivalence"
    assert plan.scheduling.media_window == 3


def test_new_remote_scan_refreshes_an_engine_lifetime_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder import _native

    revisions = iter(("revision-a", "revision-b"))
    monkeypatch.setattr(
        _native,
        "remote_whisper_capability",
        lambda _endpoint, _token: json.dumps(_remote_capability(revision=next(revisions))),
    )
    state = planning.RemoteWhisperRuntimeState("grpc://example", None)

    first = state.resolve("read_audio")
    cached = state.resolve("read_audio")
    fresh = state.resolve_fresh("read_audio")

    assert first.remote_revision == cached.remote_revision == "revision-a"
    assert fresh.remote_revision == "revision-b"


def test_only_explicit_stale_revision_marker_triggers_remote_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder import _native

    revisions = iter(("revision-a", "revision-b"))
    monkeypatch.setattr(
        _native,
        "remote_whisper_capability",
        lambda _endpoint, _token: json.dumps(_remote_capability(revision=next(revisions))),
    )
    state = planning.RemoteWhisperRuntimeState("grpc://example", None)
    first = state.resolve("read_audio")

    assert state.refresh_after_stale(first, RuntimeError("ordinary failure")) is None
    # A local error that merely mentions the code is not the server's refusal.
    lookalike = RuntimeError("CHOWDER_STALE_WHISPER_REVISION: changed")
    assert state.refresh_after_stale(first, lookalike) is None
    other = _native.SQLExecutionError("account suspended")
    other.status, other.code = "PERMISSION_DENIED", "ACCOUNT_SUSPENDED"
    assert state.refresh_after_stale(first, other) is None
    stale = _native.SQLExecutionError("transcription policy changed; reconnect")
    stale.status, stale.code = "UNKNOWN", "CHOWDER_STALE_WHISPER_REVISION"
    replacement = state.refresh_after_stale(first, stale)

    assert replacement is not None
    assert replacement.remote_revision == "revision-b"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"v": 5}, "Flight wire version"),
        ({"decoder_contract_version": 0}, "decoder contract version"),
        ({"v": True}, "Flight wire version"),
    ],
)
def test_remote_transcription_rejects_mixed_protocol_contracts(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any], message: str
) -> None:
    from chowder import _native

    monkeypatch.setattr(
        _native,
        "remote_whisper_capability",
        lambda _endpoint, _token: json.dumps(_remote_capability(**overrides)),
    )

    with pytest.raises(RuntimeError, match=message):
        planning.RemoteWhisperRuntimeState("grpc://example", None).resolve("read_audio")


def test_media_window_requires_exact_effective_native_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch)
    state = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(_model(tmp_path / "model.bin"))),
        reader_config=chowder.ReaderConfig(source_concurrency=3),
    )
    plan = state.resolve("read_audio")
    from chowder import _native

    monkeypatch.setattr(_native, "whisper_runtime_status", lambda: "[]")
    assert state.effective_media_window("read_audio") == 1

    monkeypatch.setattr(
        _native,
        "whisper_runtime_status",
        lambda: json.dumps([{"plan_fingerprint": plan.fingerprint, "media_window": 3}]),
    )
    assert state.effective_media_window("read_audio") == 3


@pytest.mark.parametrize("reader", [1, 4, 8])
def test_reader_source_request_does_not_change_whisper_output(tmp_path, monkeypatch, reader):
    from chowder import _native
    from chowder.reader_config import ReaderConfig

    _patch_machine(monkeypatch)
    config = chowder.LocalTranscriptionConfig(model=str(_model(tmp_path / "model.bin")))
    baseline = planning.WhisperRuntimeState(config).resolve("read_audio")
    state = planning.WhisperRuntimeState(
        config, reader_config=ReaderConfig(source_concurrency=reader)
    )
    assert state.config is config
    assert state.media_window == reader
    plan = state.resolve("read_audio")
    assert plan.scheduling.media_window == reader
    assert plan.scheduling.state_concurrency == 1
    assert plan.resident.fingerprint == baseline.resident.fingerprint
    assert plan.execution.output_equivalence_id == baseline.execution.output_equivalence_id
    assert (
        state.cache_request_identity()
        == planning.WhisperRuntimeState(config).cache_request_identity()
    )
    assert state.status()["reader_config"] == {"source_concurrency": reader}

    # Resolving a larger source plan is not proof of native capacity. Existing
    # prove-before-widen admission remains authoritative, including fallback.
    monkeypatch.setattr(_native, "whisper_runtime_status", lambda: "[]")
    assert state.effective_media_window("read_audio") == 1
    monkeypatch.setattr(
        _native,
        "whisper_runtime_status",
        lambda: json.dumps([{"plan_fingerprint": plan.fingerprint, "media_window": reader}]),
    )
    assert state.effective_media_window("read_audio") == reader


def test_selected_context_has_one_cache_identity_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_machine(monkeypatch)
    state = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(model=str(_model(tmp_path / "model.bin")))
    )
    plan = state.resolve("read_audio")
    from chowder import _native

    monkeypatch.setattr(_native, "whisper_runtime_status", lambda: "[]")
    identity = plan.execution.output_equivalence_id
    assert state.output_identity(plan) == identity
    assert state.cache_output_identity(plan) == identity
    assert state.cache_candidate_identities(plan) == (identity,)


def test_native_whisper_context_construction_stays_inside_the_registry() -> None:
    """Every whisper context must be built by the resident registry, so eviction and the admission
    gate cannot be bypassed. The constructor is ``WhisperContext::open`` — the safe wrapper over a
    runtime-loaded whisper.cpp in ``src/whisper_ffi.rs`` — since Chowder resolves the library at
    runtime rather than linking it."""
    source = (Path(__file__).parents[2] / "src" / "whisper.rs").read_text()
    constructors = tuple(re.finditer(r"WhisperContext::open", source))

    assert len(constructors) == 1
    for constructor in constructors:
        owner = re.findall(r"\nfn (\w+)\(", source[: constructor.start()])[-1]
        assert owner == "load_context"


@pytest.mark.parametrize(
    "platform,machine,accelerator,backend,use_gpu,flash_attn,expected,expected_source",
    [
        ("darwin", "arm64", "metal", "metal", None, None, True, "apple_silicon_metal_default"),
        ("darwin", "aarch64", "metal", "metal", None, None, True, "apple_silicon_metal_default"),
        ("darwin", "arm64", "metal", "metal", True, None, True, "apple_silicon_metal_default"),
        ("darwin", "arm64", "metal", "metal", None, False, False, "explicit"),
        ("darwin", "arm64", "metal", "metal", False, None, False, "conservative"),
        ("darwin", "arm64", "metal", "cpu", None, None, False, "conservative"),
        ("darwin", "x86_64", "cpu", "metal", True, None, False, "conservative"),
        ("darwin", "x86_64", "cpu", "cpu", None, None, False, "conservative"),
        ("linux", "aarch64", "cuda", "cuda", None, None, False, "conservative"),
        ("linux", "x86_64", "cuda", "cuda", None, None, False, "conservative"),
        ("linux", "x86_64", "cuda", "cuda", True, True, True, "explicit"),
    ],
)
def test_flash_attention_default_is_scoped_to_apple_silicon_metal(
    tmp_path,
    monkeypatch,
    platform,
    machine,
    accelerator,
    backend,
    use_gpu,
    flash_attn,
    expected,
    expected_source,
):
    monkeypatch.setattr(
        planning,
        "_planning_hardware",
        lambda: _Hardware(platform=platform, machine=machine, accelerator=accelerator),
    )
    monkeypatch.setattr(planning, "_runtime_identity", lambda: _runtime(backend))
    plan = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(
            model=str(_model(tmp_path / "model.bin")),
            whisper_cpp=chowder.WhisperCppConfig(use_gpu=use_gpu, flash_attn=flash_attn),
        )
    ).resolve("read_audio")
    assert plan.resident.context.flash_attn is expected
    assert json.loads(plan.native_json)["flash_attn"] is expected
    assert plan.metadata.explanation["flash_attn_source"] == expected_source
    assert "fallback_contexts" not in json.loads(plan.native_json)


@pytest.mark.parametrize("performance,logical", [(4, 8), (6, 10), (8, 12), (12, 16), (16, 24)])
def test_apple_defaults_follow_topology_not_a_specific_mac(
    tmp_path, monkeypatch, performance, logical
):
    monkeypatch.setattr(
        planning,
        "_planning_hardware",
        lambda: _Hardware(cpu_performance_core_count=performance, cpu_count=logical),
    )
    monkeypatch.setattr(planning, "_runtime_identity", _runtime)
    config = chowder.LocalTranscriptionConfig(model=str(_model(tmp_path / "model.bin")))
    state = planning.WhisperRuntimeState(config)
    for operation in ("read_audio", "read_videos"):
        plan = state.resolve(operation)
        assert plan.resident.context.flash_attn is True
        assert plan.execution.threads == performance
        assert plan.scheduling.media_window == 4
        assert plan.scheduling.state_concurrency == 1
    override = planning.WhisperRuntimeState(
        replace(config, whisper_cpp=chowder.WhisperCppConfig(threads=3))
    ).resolve("read_audio")
    assert override.execution.threads == 3


def test_flash_attention_opt_out_changes_resident_and_transcript_identity(tmp_path, monkeypatch):
    _patch_machine(monkeypatch)
    config = chowder.LocalTranscriptionConfig(model=str(_model(tmp_path / "model.bin")))
    automatic = planning.WhisperRuntimeState(config).resolve("read_audio")
    previous = planning.WhisperRuntimeState(
        replace(config, whisper_cpp=chowder.WhisperCppConfig(flash_attn=False))
    ).resolve("read_audio")
    assert automatic.resident.fingerprint != previous.resident.fingerprint
    assert automatic.execution.output_equivalence_id != previous.execution.output_equivalence_id
    assert "fallback_contexts" not in json.loads(automatic.native_json)
    assert "fallback_contexts" not in json.loads(previous.native_json)


@pytest.mark.parametrize(
    "accelerator,backend,flash",
    [("cpu", "cpu", None), ("cuda", "cuda", None), ("metal", "metal", False)],
)
def test_unchanged_contexts_preserve_streaming_main_transcript_cache_identity(
    tmp_path, monkeypatch, accelerator, backend, flash
):
    """Unchanged attention defaults must preserve context/output identity."""
    _patch_machine(monkeypatch, accelerator=accelerator, backend=backend)
    plan = planning.WhisperRuntimeState(
        chowder.LocalTranscriptionConfig(
            model=str(_model(tmp_path / "model.bin")),
            whisper_cpp=chowder.WhisperCppConfig(flash_attn=flash),
        )
    ).resolve("read_audio")
    previous_resident = planning.canonical_fingerprint(
        "chowder.whisper.resident",
        1,
        {
            "artifact": plan.resident.artifact.fingerprint_material(),
            "runtime": plan.resident.runtime.fingerprint_material(),
            "hardware_identity": "test-hardware",
            "context": {"use_gpu": backend != "cpu", "flash_attn": False, "gpu_device": 0},
        },
    )
    previous_output = planning.canonical_fingerprint(
        "chowder.whisper.output",
        1,
        {
            "resident": previous_resident,
            "threads": 6,
            "decoder_contract_version": 1,
            "segment_policy": "incremental-native-causal-normalization-eof-v2",
        },
    )
    assert plan.resident.fingerprint == previous_resident
    assert plan.execution.output_equivalence_id == previous_output
