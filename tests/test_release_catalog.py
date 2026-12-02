"""Packaged-catalog trust, semantic paths, and verified local installation."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from importlib.resources import files as resource_files
from pathlib import Path
from types import SimpleNamespace

import pytest
from chowder.runtime import release_catalog as catalog_module
from chowder.runtime.artifact_source import CancelCheck
from chowder.runtime.model_artifact import ArtifactResolutionError, ArtifactVerification

from tests._progress_stubs import recording_reporter

# These consumers select one payload by default, excluding accompanying legal files.
# Extra non-legal payloads must remain ambiguous rather than silently choosing the first file.
_IMPLICIT_SINGLE_FILE_TARGETS = {
    "model.transcription.whisper-tiny-en",
    "model.infer.main",
    "model.infer.projector",
    "model.boolean.main",
    "model.embed.main",
    "model.embed.projector",
    "document.triage.graph",
    "document.triage.threshold",
    "document.layout.graph",
    "document.layout.config",
    "document.ocr.detector",
    "document.ocr.detector-mnn",
    "document.ocr.recognizer",
    "document.ocr.recognizer-mnn",
    "document.ocr.dictionary",
}

# These production consumers deliberately support multi-file variants: they either select one
# payload by role or install the complete bundle by its declared install names. Together with the
# implicit targets above, this must exhaust the catalog so every new target is classified against
# its consumer's file-selection behavior.
_EXPLICIT_MULTI_FILE_TARGETS = {
    # The whisper.cpp runtime bundle is installed whole by its declared install names
    # (``managed_whisper_runtime`` takes the install root); its accelerator ships a license
    # sidecar and so must be selected by role, exactly as the llama pair is.
    "runtime.whisper-cpp",
    "runtime.whisper-cuda-backend",
    "runtime.llama-server",
    "runtime.llama-cuda-backend",
    "tokenizer.default",
    "document.table.tatr",
    "runtime.mnn",
    # The managed ONNX Runtime CUDA runtime is selected by role (runtime library, CUDA provider).
    "runtime.onnxruntime-cuda",
}


def _payload_catalog(*, path: str, payload: bytes) -> catalog_module.ReleaseCatalog:
    digest = hashlib.sha256(payload).hexdigest()
    path = path.replace("{sha256}", digest)
    return catalog_module.parse_release_catalog(
        json.dumps(
            {
                "format_version": 2,
                "chowder_version": "0.0.1",
                "targets": {
                    "model.test": {
                        "kind": "model",
                        "variants": [
                            {
                                "id": "default",
                                "selectors": {},
                                "metadata": {"format": "fixture"},
                                "files": [
                                    {
                                        "path": path,
                                        "install_name": "model.bin",
                                        "role": "model",
                                        "sha256": digest,
                                        "size": len(payload),
                                        "executable": False,
                                    }
                                ],
                            }
                        ],
                    }
                },
            }
        )
    )


class _MemorySource:
    """An artifact source serving one fixed payload for every path, recording each download."""

    location = "memory://release"

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.downloaded: list[str] = []

    def download(
        self,
        path: str,
        destination: Path,
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        assert cancel_check is None or not cancel_check()
        self.downloaded.append(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.payload)
        if advance is not None:
            advance(len(self.payload))

    def download_many(
        self,
        files: Sequence[tuple[str, Path]],
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        for path, destination in files:
            self.download(path, destination, advance=advance, cancel_check=cancel_check)


def test_packaged_catalog_is_complete_semantic_and_version_matched() -> None:
    packaged = (
        resource_files("chowder.runtime").joinpath(catalog_module.CATALOG_RESOURCE).read_bytes()
    )
    checkout = (
        Path(__file__).resolve().parents[1]
        / "python"
        / "chowder"
        / "runtime"
        / catalog_module.CATALOG_RESOURCE
    ).read_bytes()
    catalog = catalog_module.release_catalog()
    release_files = [
        item
        for target in catalog.targets.values()
        for variant in target.variants
        for item in variant.files
    ]

    assert packaged == checkout == catalog_module.release_catalog_bytes()
    assert catalog.format_version == 5
    assert catalog.chowder_version == "0.1.0.post1"
    assert len(catalog.targets) == 23
    # Includes model legal sidecars and TATR's complete graph/tensor/metadata group.
    assert len(release_files) == 123
    assert len({item.path for item in release_files}) == 119
    assert all(item.path.startswith("artifacts/") for item in release_files)
    assert all(
        f"/sha256/{item.sha256}/" in item.path
        for target in catalog.targets.values()
        if target.kind not in {"model", "config"}
        for variant in target.variants
        for item in variant.files
    )
    assert not any(item.path.startswith("releases/") for item in release_files)
    assert {variant.id for variant in catalog.target("runtime.llama-server").variants} == {
        "linux-x86_64",
        "macos-arm64",
    }
    # The CUDA backend is deliberately a separate target with only the platform that has one, so
    # a macOS or CPU-only resolution can never select it as part of the base runtime.
    assert {variant.id for variant in catalog.target("runtime.llama-cuda-backend").variants} == {
        "linux-x86_64"
    }
    assert catalog.target("runtime.llama-cuda-backend").compatibility_group == (
        catalog.target("runtime.llama-server").compatibility_group
    )
    # Each runtime install group references the license it needs, while all three reuse one remote
    # physical object rather than storing identical license bytes per platform/backend.
    cuda_variant = catalog.variant("runtime.llama-cuda-backend", "linux-x86_64")
    assert {item.role for item in cuda_variant.files} == {"backend", "license"}
    license_paths = {
        item.path
        for target in catalog.targets.values()
        for variant in target.variants
        for item in variant.files
        if item.install_name == "LICENSE.llama.cpp"
    }
    assert len(license_paths) == 1
    # Role selection must stay unambiguous: the consumer resolves this target by role precisely
    # because the license makes it a multi-file variant.
    assert len([item for item in cuda_variant.files if item.role == "backend"]) == 1
    assert {item.role for item in catalog.variant("tokenizer.default").files} == {
        "tokenizer",
        "license",
    }
    assert {item.role for item in catalog.variant("document.table.tatr").files} == {
        "graph",
        "external-data",
        "metadata",
        "license",
        "notice",
        "provenance",
    }
    mnn = catalog.variant("runtime.mnn", "macos-arm64")
    assert mnn.metadata["mnn_version"] == "3.6.1"
    assert {item.role for item in mnn.files} == {"runtime", "license"}


def test_catalog_targets_match_consumer_file_selection_contract() -> None:
    catalog = catalog_module.release_catalog()

    assert _IMPLICIT_SINGLE_FILE_TARGETS.isdisjoint(_EXPLICIT_MULTI_FILE_TARGETS)
    assert set(catalog.targets) == (_IMPLICIT_SINGLE_FILE_TARGETS | _EXPLICIT_MULTI_FILE_TARGETS)

    for target_id in _IMPLICIT_SINGLE_FILE_TARGETS:
        target = catalog.target(target_id)
        assert all(
            variant.selected_file().role not in {"license", "notice"} for variant in target.variants
        ), target_id
        assert all({"license", "notice"} <= {f.role for f in v.files} for v in target.variants)

    for target_id in _EXPLICIT_MULTI_FILE_TARGETS:
        target = catalog.target(target_id)
        assert any(len(variant.files) > 1 for variant in target.variants), target_id


def test_llama_runtime_ships_without_the_amx_cpu_variant() -> None:
    """llama.cpp build 10454's AMX matmul corrupts results for hybrid (Qwen3.5-family) models when
    two or more sequences share a ubatch: on an AMX Xeon, the real-model tests failed 8 and 9 of
    14 with ``libggml-cpu-sapphirerapids.so`` loaded and passed 14 of 14 without it (#393). With
    the variant absent, ggml loads the next-best CPU variant on AMX hosts. Restore it only with a
    llama.cpp build that contains the upstream fix, and record that in #393."""
    variant = catalog_module.release_catalog().variant("runtime.llama-server", "linux-x86_64")
    installed = {item.install_name for item in variant.files}
    assert "libggml-cpu-sapphirerapids.so" not in installed
    assert "sapphirerapids" in variant.metadata["excluded_cpu_variants"]
    # The fallback AMX hosts load instead: the AVX-512 variants stay shipped.
    assert {"libggml-cpu-cooperlake.so", "libggml-cpu-icelake.so"} <= installed


def test_catalog_derives_the_boolean_classifier_from_its_pinned_checkpoint() -> None:
    """Bitsy downloads from its GGUF commit and retains the original conversion provenance."""
    variant = catalog_module.release_catalog().variant("model.boolean.main")
    assert variant.metadata["quantization"] == "Q4_K_M"
    assert variant.metadata["license"] == "Apache-2.0"
    provenance = variant.metadata["provenance"]
    assert provenance["repo_id"].endswith("/Bitsy-3.3B")
    assert re.fullmatch(r"[0-9a-f]{40}", provenance["revision"])
    assert provenance["filename"] == "model.safetensors"
    assert provenance["converter"] == "tools/convert_boolean_classifier.py"
    file = variant.selected_file()
    assert file.install_name == "Bitsy-3.3B-Q4_K_M.gguf"
    assert isinstance(file.source, catalog_module.HfModelFileSource)
    assert file.source.repo_id == "chowderai/Bitsy-3.3B"
    assert file.source.revision == "f68bb6d7687c8ba637d5c5f6118f0662071c5756"
    assert file.source.filename == file.install_name
    assert file.source.revision != provenance["revision"]


def test_catalog_preserves_triage_hugging_face_provenance() -> None:
    catalog = catalog_module.release_catalog()
    for target_id, filename in (
        ("document.triage.graph", "triage_fp32.onnx"),
        ("document.triage.threshold", "threshold.json"),
    ):
        provenance = catalog.variant(target_id).metadata["provenance"]
        assert (provenance["provider"], provenance["repo_type"], provenance["filename"]) == (
            "huggingface",
            "model",
            filename,
        )
        assert provenance["repo_id"].endswith("/chowder-doc-page-triage")
        assert re.fullmatch(r"[0-9a-f]{40}", provenance["revision"])
        assert catalog.variant(target_id).metadata["license"] == "Apache-2.0"
        file = catalog.variant(target_id).selected_file()
        assert isinstance(file.source, catalog_module.HfModelFileSource)
        assert file.source.repo_id == "chowderai/Glancelot"
        assert file.source.revision == "2bfd26632c70bc7cb47fe8df95c7af3da8d4c558"
        assert file.source.filename == (
            "config.json" if target_id == "document.triage.threshold" else filename
        )
        assert file.install_name == file.source.filename


def test_catalog_pins_mnn_runtime_and_graph_provenance() -> None:
    catalog = catalog_module.release_catalog()
    runtime = catalog.variant("runtime.mnn", "macos-arm64")

    assert runtime.metadata["mnn_commit"] == "d407447ed56c4121a11ccbd266dc184ca1ead0c2"
    assert runtime.metadata["provenance"] == {
        "provider": "pypi",
        "distribution": "mnn",
        "version": "3.6.1",
        "wheel": "mnn-3.6.1-cp313-cp313-macosx_11_0_arm64.whl",
        "wheel_sha256": "2352bccc0a994f267c20389784b201e9a52a1b748e6e57001f01ab401820fd8f",
    }
    for target_id in ("document.ocr.detector-mnn", "document.ocr.recognizer-mnn"):
        provenance = catalog.variant(target_id).metadata["provenance"]
        assert provenance["repo_id"] == "RapidAI/RapidOCR"
        assert provenance["revision"] == "e4e3d906dfc197d38671d8139117d2bb5fb01cfc"
        assert provenance["release"] == "v3.8.0"


@pytest.mark.parametrize(
    "path",
    [
        "/artifacts/models/test/sha256/{sha256}/model.bin",
        "artifacts/models/../test/sha256/{sha256}/model.bin",
        "releases/0.0.1/models/test/model.bin",
        "artifacts/objects/test/sha256/{sha256}/model.bin",
        "artifacts/models/test/model.bin",
        "artifacts/models/test/sha256/" + "a" * 64 + "/model.bin",
        "artifacts/models/test/sha256/{sha256}/remote-name.bin",
    ],
)
def test_catalog_rejects_nonsemantic_or_noncanonical_paths(path: str) -> None:
    with pytest.raises(ValueError):
        _payload_catalog(path=path, payload=b"fixture")


def test_consumer_targets_must_share_one_compatibility_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        catalog_module.validate_release_compatibility("model.infer.main", "model.infer.projector")
        == "qwen3.5-2b-runtime-v1"
    )

    class IncompatibleCatalog:
        def target(self, target_id: str) -> object:
            group = "main-v1" if target_id == "model.main" else "projector-v2"
            return type("Target", (), {"compatibility_group": group})()

    monkeypatch.setattr(catalog_module, "release_catalog", IncompatibleCatalog)
    with pytest.raises(ArtifactResolutionError, match="do not share one compatibility group"):
        catalog_module.validate_release_compatibility("model.main", "model.projector")


def test_release_resolver_downloads_semantic_path_then_uses_verified_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"catalog-owned model"
    catalog = _payload_catalog(
        path="artifacts/models/test/sha256/{sha256}/model.bin", payload=payload
    )
    remote_path = catalog.variant("model.test").files[0].path
    source = _MemorySource(payload)
    verified_paths: list[Path] = []
    real_verify = catalog_module.verify_artifact_file

    def counted_verify(
        path: str | Path,
        verification: ArtifactVerification,
        *,
        family: str,
        advance: Callable[[int], None] | None = None,
    ) -> Path:
        verified_paths.append(Path(path))
        return real_verify(path, verification, family=family, advance=advance)

    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)
    monkeypatch.setattr(catalog_module, "configured_artifact_source", lambda **_kwargs: source)
    monkeypatch.setattr(catalog_module, "verify_artifact_file", counted_verify)

    installed = catalog_module.resolve_release_file("model.test")
    assert installed.read_bytes() == payload
    assert source.downloaded == [remote_path]
    assert (installed.parent / ".chowder-install.json").is_file()
    assert len(verified_paths) == 1
    assert verified_paths[0] != installed, "cold install must not rehash the verified moved inode"

    source.downloaded.clear()
    assert catalog_module.resolve_release_file("model.test") == installed
    assert source.downloaded == []

    installed.write_bytes(b"corrupt")
    assert catalog_module.resolve_release_file("model.test").read_bytes() == payload
    assert source.downloaded == [remote_path]


def test_repeated_release_verification_reuses_hashes_across_progress_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chowder.runtime import artifact_identity
    from chowder.runtime.artifact_progress import ArtifactProgress

    payload = b"cached fixture"
    catalog = _payload_catalog(
        path="artifacts/models/test/sha256/{sha256}/model.bin", payload=payload
    )
    target = catalog.target("model.test")
    variant = catalog.variant("model.test")
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)
    root = catalog_module._install_root(catalog, target, variant)
    root.mkdir(parents=True)
    path = root / "model.bin"
    path.write_bytes(payload)
    (root / ".chowder-install.json").write_text(
        catalog_module._receipt_payload(catalog, target, variant), encoding="utf-8"
    )
    clock = time.time_ns() + 10 * artifact_identity._RACY_WINDOW_NS
    monkeypatch.setattr(artifact_identity, "time", SimpleNamespace(time_ns=lambda: clock))
    real_hash = artifact_identity._hash_file
    reads: list[str] = []

    def counted_hash(path, advance=None):
        reads.append(path)
        return real_hash(path, advance)

    monkeypatch.setattr(artifact_identity, "_hash_file", counted_hash)
    for run in range(3):
        reporter, events = recording_reporter()
        assert (
            catalog_module.resolve_release_file(
                "model.test",
                local_files_only=True,
                progress=ArtifactProgress(reporter, "read_documents"),
            )
            == path
        )
        reporter.close()
        verifications = [event for event in events if event.kind == "verify"]
        if run == 0:
            assert verifications[-1].completed == len(payload)
        else:
            assert not verifications
    assert reads == [str(path)]

    # Same-size corruption must still invalidate the memo and fail verification offline.
    path.write_bytes(b"x" * len(payload))
    reporter, events = recording_reporter()
    with pytest.raises(ArtifactResolutionError):
        catalog_module.resolve_release_file(
            "model.test",
            local_files_only=True,
            progress=ArtifactProgress(reporter, "read_documents"),
        )
    reporter.close()
    assert len(reads) == 2
    assert any(
        event.kind == "verify" and event.event == "finished" and event.status == "failed"
        for event in events
    )


def test_release_resolver_normalizes_source_configuration_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _payload_catalog(
        path="artifacts/models/test/sha256/{sha256}/model.bin",
        payload=b"fixture",
    )
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)
    monkeypatch.setattr(
        catalog_module,
        "configured_artifact_source",
        lambda **_kwargs: (_ for _ in ()).throw(ValueError("invalid private source")),
    )

    with pytest.raises(
        ArtifactResolutionError,
        match=r"configured artifact source.*ValueError: invalid private source",
    ):
        catalog_module.resolve_release_file("model.test")


def test_release_resolver_rechecks_cache_after_cross_process_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"peer-installed fixture"
    catalog = _payload_catalog(
        path="artifacts/models/test/sha256/{sha256}/model.bin",
        payload=payload,
    )
    target = catalog.target("model.test")
    variant = catalog.variant("model.test")
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)

    @contextmanager
    def peer_install(_path: Path, **_kwargs: object):
        root = catalog_module._install_root(catalog, target, variant)
        root.mkdir(parents=True)
        (root / "model.bin").write_bytes(payload)
        (root / ".chowder-install.json").write_text(
            catalog_module._receipt_payload(catalog, target, variant),
            encoding="utf-8",
        )
        yield

    monkeypatch.setattr(catalog_module, "interprocess_lock", peer_install)
    monkeypatch.setattr(
        catalog_module,
        "configured_artifact_source",
        lambda **_kwargs: pytest.fail("peer install must be reused before source construction"),
    )

    assert catalog_module.resolve_release_file("model.test").read_bytes() == payload


def test_release_resolver_cancels_while_waiting_for_same_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chowder._cancel import QueryCancelledError
    from chowder._keyed_lock import KeyedLocks

    payload = b"single-flight fixture"
    catalog = _payload_catalog(
        path="artifacts/models/test/sha256/{sha256}/model.bin",
        payload=payload,
    )
    first_download_started = threading.Event()
    release_first_download = threading.Event()
    waiter_checkpointed = threading.Event()
    cancelled = threading.Event()

    class BlockingSource:
        location = "memory://blocking-release"

        def download_many(
            self,
            files: Sequence[tuple[str, Path]],
            *,
            advance: Callable[[int], None] | None = None,
            cancel_check: CancelCheck | None = None,
        ) -> None:
            first_download_started.set()
            assert release_first_download.wait(timeout=2)
            assert cancel_check is None or not cancel_check()
            for _remote_path, destination in files:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
                if advance is not None:
                    advance(len(payload))

    real_locks = KeyedLocks[tuple[str, str, str]]()

    class ObservedLocks:
        @contextmanager
        def hold(
            self,
            key: tuple[str, str, str],
            *,
            checkpoint: Callable[[], object] | None = None,
        ):
            observed_checkpoint = checkpoint
            if threading.current_thread().name == "cancelled-resolver":
                assert checkpoint is not None

                def observed_checkpoint() -> None:
                    waiter_checkpointed.set()
                    checkpoint()

            with real_locks.hold(key, checkpoint=observed_checkpoint):
                yield

    def capture_cancel_check() -> CancelCheck:
        if threading.current_thread().name == "cancelled-resolver":
            return cancelled.is_set
        return lambda: False

    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)
    monkeypatch.setattr(
        catalog_module,
        "configured_artifact_source",
        lambda **_kwargs: BlockingSource(),
    )
    monkeypatch.setattr(catalog_module, "capture_cancel_check", capture_cancel_check)
    monkeypatch.setattr(catalog_module, "_locks", ObservedLocks())

    first_errors: list[BaseException] = []
    waiter_errors: list[BaseException] = []

    def resolve(errors: list[BaseException]) -> None:
        try:
            catalog_module.resolve_release_file("model.test")
        except BaseException as error:
            errors.append(error)

    first = threading.Thread(target=resolve, args=(first_errors,), name="first-resolver")
    waiter = threading.Thread(target=resolve, args=(waiter_errors,), name="cancelled-resolver")
    first.start()
    try:
        assert first_download_started.wait(timeout=1)
        waiter.start()
        assert waiter_checkpointed.wait(timeout=1)
        cancelled.set()
        waiter.join(timeout=1)
        assert not waiter.is_alive(), "same-target lock wait ignored cancellation"
    finally:
        cancelled.set()
        release_first_download.set()
        first.join(timeout=2)
        if waiter.ident is not None:
            waiter.join(timeout=2)

    assert not first.is_alive()
    assert first_errors == []
    assert len(waiter_errors) == 1
    assert isinstance(waiter_errors[0], QueryCancelledError)


def test_local_only_resolution_never_constructs_a_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _payload_catalog(
        path="artifacts/models/test/sha256/{sha256}/model.bin",
        payload=b"fixture",
    )
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)
    monkeypatch.setattr(
        catalog_module,
        "configured_artifact_source",
        lambda: pytest.fail("local-only miss must not construct the source"),
    )

    with pytest.raises(ArtifactResolutionError, match="not in the verified local cache"):
        catalog_module.resolve_release_file("model.test", local_files_only=True)


def test_cache_maintenance_waits_for_active_resolution() -> None:
    gate = catalog_module._CacheGate()
    resolution_started = threading.Event()
    release_resolution = threading.Event()
    maintenance_started = threading.Event()

    def resolve() -> None:
        with gate.resolution():
            resolution_started.set()
            release_resolution.wait()

    def clear() -> None:
        with gate.maintenance():
            maintenance_started.set()

    resolver = threading.Thread(target=resolve)
    resolver.start()
    assert resolution_started.wait(timeout=1)
    clearer = threading.Thread(target=clear)
    clearer.start()
    assert not maintenance_started.wait(timeout=0.05)
    release_resolution.set()
    resolver.join(timeout=1)
    clearer.join(timeout=1)

    assert maintenance_started.is_set()
    assert not resolver.is_alive()
    assert not clearer.is_alive()


def test_resolution_waiting_for_maintenance_is_cancellable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder._cancel import QueryCancelledError

    gate = catalog_module._CacheGate()
    maintenance_started = threading.Event()
    release_maintenance = threading.Event()
    cancel_check_captured = threading.Event()
    cancelled = threading.Event()
    errors: list[BaseException] = []

    def capture_cancel_check() -> CancelCheck:
        cancel_check_captured.set()
        return cancelled.is_set

    def maintain() -> None:
        with gate.maintenance():
            maintenance_started.set()
            release_maintenance.wait()

    def resolve() -> None:
        try:
            with gate.resolution():
                raise AssertionError("cancelled resolution entered the cache gate")
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(catalog_module, "capture_cancel_check", capture_cancel_check)
    clearer = threading.Thread(target=maintain)
    resolver = threading.Thread(target=resolve)
    clearer.start()
    try:
        assert maintenance_started.wait(timeout=1)
        resolver.start()
        assert cancel_check_captured.wait(timeout=1)
        cancelled.set()
        resolver.join(timeout=1)
        assert not resolver.is_alive(), "cache maintenance wait ignored cancellation"
    finally:
        cancelled.set()
        release_maintenance.set()
        clearer.join(timeout=1)
        if resolver.ident is not None:
            resolver.join(timeout=1)

    assert not clearer.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], QueryCancelledError)


def test_payload_identities_are_unchanged_by_model_group_layout() -> None:
    raw = json.loads(catalog_module.release_catalog_bytes())
    identities = []
    for name, target in sorted(raw["targets"].items()):
        for variant in target["variants"]:
            for item in variant["files"]:
                if item["role"] in {"license", "notice", "provenance"}:
                    continue
                item = dict(item)
                if name == "document.table.tatr":
                    item.pop("path")
                identities.append((name, variant["id"], item))
    assert len(identities) == 80
    # Only TATR's payload group moves; all payload bytes and other paths remain pinned.
    assert (
        hashlib.sha256(
            json.dumps(identities, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        == "735d180a67fec7128546d7730282c2e6e9a9661bcffe27678244492fca8eb2e1"
    )


def _notice_catalog(payload: bytes) -> catalog_module.ReleaseCatalog:
    from dataclasses import replace

    catalog = _payload_catalog(
        path="artifacts/models/test/sha256/{sha256}/model.bin", payload=payload
    )
    target = catalog.target("model.test")
    root = target.variants[0].files[0].path.rsplit("/", 1)[0]
    legal = tuple(
        replace(item, path=f"{root}/{item.install_name}")
        for item in catalog_module.release_catalog().variant("model.boolean.main").files
        if isinstance(item.source, catalog_module.PackagedFileSource)
    )
    return replace(
        catalog,
        format_version=5,
        targets={
            "model.test": replace(
                target,
                variants=(replace(target.variants[0], files=(*target.variants[0].files, *legal)),),
            )
        },
    )


def test_model_install_includes_notices_and_warm_cache_is_network_free(tmp_path, monkeypatch):
    payload = b"a tiny stand-in for model weights"
    catalog = _notice_catalog(payload)
    source = _MemorySource(payload)
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)
    monkeypatch.setattr(catalog_module, "configured_artifact_source", lambda **kw: source)
    path = catalog_module.resolve_release_file("model.test")
    assert path.read_bytes() == payload
    assert len(source.downloaded) == 1  # Legal files are supplied by the package.
    for item in catalog.variant("model.test").files[1:]:
        assert isinstance(item.source, catalog_module.PackagedFileSource)
        assert (path.parent / item.install_name).read_bytes() == resource_files(
            "chowder.runtime"
        ).joinpath(item.source.resource).read_bytes()
    receipt = path.parent / ".chowder-install.json"
    before = (path.stat().st_ino, path.stat().st_mtime_ns, receipt.stat().st_mtime_ns)
    monkeypatch.setattr(
        catalog_module,
        "configured_artifact_source",
        lambda **kw: pytest.fail("warm cache uses no transport"),
    )
    assert catalog_module.resolve_release_file("model.test", local_files_only=True) == path
    assert (path.stat().st_ino, path.stat().st_mtime_ns, receipt.stat().st_mtime_ns) == before


@pytest.mark.parametrize("state", ["old-receipt", "missing-notice", "corrupt-notice"])
def test_notice_repair_reuses_verified_weights_offline(tmp_path, monkeypatch, state):
    from dataclasses import replace

    payload = b"keep these verified weights"
    catalog = _notice_catalog(payload)
    variant = catalog.variant("model.test")
    target = catalog.target("model.test")
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)
    monkeypatch.setattr(
        catalog_module,
        "configured_artifact_source",
        lambda **kw: pytest.fail("notice repair must not download weights"),
    )
    root = catalog_module._install_root(catalog, target, variant)
    root.mkdir(parents=True)
    weight = root / "model.bin"
    weight.write_bytes(payload)
    old_variant = replace(variant, files=(variant.files[0],))
    (root / ".chowder-install.json").write_text(
        catalog_module._receipt_payload(
            catalog, target, old_variant if state == "old-receipt" else variant
        )
    )
    if state != "old-receipt":
        for item in variant.files[1:]:
            assert isinstance(item.source, catalog_module.PackagedFileSource)
            (root / item.install_name).write_bytes(
                resource_files("chowder.runtime").joinpath(item.source.resource).read_bytes()
            )
        if state == "missing-notice":
            (root / "NOTICE.txt").unlink()
        else:
            (root / "NOTICE.txt").write_bytes(b"corrupt")
    before = (weight.stat().st_ino, weight.stat().st_mtime_ns)
    assert catalog_module.resolve_release_file("model.test", local_files_only=True) == weight
    assert (weight.stat().st_ino, weight.stat().st_mtime_ns) == before
    assert catalog_module._verified_install(root, catalog, target, variant, None) is not None


def test_corrupt_packaged_notice_never_commits_a_complete_install(tmp_path, monkeypatch):
    payload = b"verified existing weights"
    catalog = _notice_catalog(payload)
    target = catalog.target("model.test")
    variant = catalog.variant("model.test")
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)
    root = catalog_module._install_root(catalog, target, variant)
    root.mkdir(parents=True)
    (root / "model.bin").write_bytes(payload)
    monkeypatch.setattr(
        catalog_module,
        "resource_files",
        lambda name: SimpleNamespace(
            joinpath=lambda name: SimpleNamespace(read_bytes=lambda: b"tampered notice")
        ),
    )
    with pytest.raises(ArtifactResolutionError, match="packaged notice hash/size mismatch"):
        catalog_module.resolve_release_file("model.test", local_files_only=True)
    assert not (root / ".chowder-install.json").exists()
    assert (root / "model.bin").read_bytes() == payload


@pytest.mark.parametrize("defect", ["traversal", "executable", "model-role", "old-format"])
def test_packaged_legal_sources_fail_closed(defect):
    raw = json.loads(catalog_module.release_catalog_bytes())
    legal = raw["targets"]["model.boolean.main"]["variants"][0]["files"][1]
    if defect == "traversal":
        legal["source"]["resource"] = "model-notices/../../secret.txt"
    elif defect == "executable":
        legal["executable"] = True
    elif defect == "model-role":
        legal["role"] = "model"
    else:
        raw["format_version"] = 3
    with pytest.raises(ValueError):
        catalog_module.parse_release_catalog(json.dumps(raw))


def _model_group_document():
    contents = {
        "model.bin": b"primary graph",
        "tensors.bin": b"external tensors",
        "LICENSE.txt": b"model license",
    }
    anchor = "a6fcedefbe3e30d8a0d83d77b84a22876f9230c8b23dcb189b0c446d839272bc"
    root = f"artifacts/models/test/sha256/{anchor}"
    files = [
        {
            "path": f"{root}/{name}",
            "install_name": name,
            "role": role,
            "sha256": hashlib.sha256(contents[name]).hexdigest(),
            "size": len(contents[name]),
            "executable": False,
            "source": {"type": "bucket"},
        }
        for name, role in [
            ("model.bin", "graph"),
            ("tensors.bin", "external-data"),
            ("LICENSE.txt", "license"),
        ]
    ]
    document = {
        "format_version": 5,
        "chowder_version": "0.0.1",
        "targets": {
            "model.test": {
                "kind": "model",
                "variants": [{"id": "default", "selectors": {}, "metadata": {}, "files": files}],
            }
        },
    }
    return document, contents


@pytest.mark.parametrize("legal_first", [False, True])
def test_model_group_uses_payload_identity_and_individual_member_hashes(legal_first):
    document, _ = _model_group_document()
    files = document["targets"]["model.test"]["variants"][0]["files"]
    if legal_first:
        files.reverse()
    catalog = catalog_module.parse_release_catalog(json.dumps(document))
    group = catalog.variant("model.test")
    assert len({Path(f.path).parent for f in group.files}) == 1
    assert len({f.sha256 for f in group.files}) == 3
    assert Path(group.files[0].path).parent.name == (
        "a6fcedefbe3e30d8a0d83d77b84a22876f9230c8b23dcb189b0c446d839272bc"
    )


@pytest.mark.parametrize(
    "defect",
    [
        "primary-hash",
        "outside-group",
        "namespace",
        "no-primary",
        "ambiguous-primary",
        "executable-notice",
        "oversized-notice",
    ],
)
def test_model_group_rejects_unsafe_or_ambiguous_members(defect):
    document, _ = _model_group_document()
    variant = document["targets"]["model.test"]["variants"][0]
    files = variant["files"]
    if defect == "primary-hash":
        files[0]["sha256"] = "ab" * 32
    elif defect == "outside-group":
        parts = files[1]["path"].split("/")
        parts[-2] = "ab" * 32
        files[1]["path"] = "/".join(parts)
    elif defect == "namespace":
        for item in files:
            item["path"] = item["path"].replace("/models/", "/runtimes/")
    elif defect == "no-primary":
        variant["files"] = files[-1:]
    elif defect == "ambiguous-primary":
        files[1]["role"] = "model"
    elif defect == "executable-notice":
        files[-1]["executable"] = True
    else:
        files[-1]["size"] = 128 * 1024 + 1
    with pytest.raises(ValueError):
        catalog_module.parse_release_catalog(json.dumps(document))


def test_legacy_catalogs_keep_per_file_path_hash_validation():
    document, _ = _model_group_document()
    document["format_version"] = 4
    with pytest.raises(ValueError, match="declared SHA-256"):
        catalog_module.parse_release_catalog(json.dumps(document))
    for item in document["targets"]["model.test"]["variants"][0]["files"]:
        item["path"] = f"artifacts/models/test/sha256/{item['sha256']}/{item['install_name']}"
    assert catalog_module.parse_release_catalog(json.dumps(document)).format_version == 4


@pytest.mark.parametrize("corrupt", ["model.bin", "tensors.bin", "LICENSE.txt"])
def test_model_group_checks_every_download_against_its_own_hash(tmp_path, monkeypatch, corrupt):
    document, contents = _model_group_document()
    catalog = catalog_module.parse_release_catalog(json.dumps(document))
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))

    def download_many(files, **kwargs):
        for _, destination in files:
            name = destination.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"corrupt bytes" if name == corrupt else contents[name])

    monkeypatch.setattr(
        catalog_module,
        "configured_artifact_source",
        lambda **kwargs: SimpleNamespace(location="memory://group", download_many=download_many),
    )
    with pytest.raises(ArtifactResolutionError):
        catalog_module.resolve_release_target("model.test")
    assert not list((tmp_path / "models").rglob(".chowder-install.json"))


def test_tatr_graph_and_required_companions_share_one_model_directory():
    group = catalog_module.release_catalog().variant("document.table.tatr")
    assert {item.role for item in group.files} == {
        "graph",
        "external-data",
        "metadata",
        "license",
        "notice",
        "provenance",
    }
    assert len({Path(item.path).parent for item in group.files}) == 1


def test_correcting_model_legal_text_does_not_change_payload_group_identity():
    document, _ = _model_group_document()
    before = catalog_module.parse_release_catalog(json.dumps(document)).variant("model.test")
    notice = document["targets"]["model.test"]["variants"][0]["files"][-1]
    notice["sha256"] = hashlib.sha256(b"corrected license attribution").hexdigest()
    notice["size"] = len(b"corrected license attribution")
    after = catalog_module.parse_release_catalog(json.dumps(document)).variant("model.test")
    assert [item.path for item in before.files] == [item.path for item in after.files]
    assert before.files[-1].sha256 != after.files[-1].sha256


@pytest.mark.parametrize("field,value", [("install_name", "renamed.bin"), ("size", 999)])
def test_payload_names_and_sizes_are_bound_to_model_group_identity(field, value):
    document, _ = _model_group_document()
    tensor = document["targets"]["model.test"]["variants"][0]["files"][1]
    tensor[field] = value
    if field == "install_name":
        tensor["path"] = tensor["path"].rsplit("/", 1)[0] + "/" + value
    with pytest.raises(ValueError, match="payload group SHA-256"):
        catalog_module.parse_release_catalog(json.dumps(document))


def test_all_managed_models_package_their_license_and_notice_for_offline_repair():
    for target in catalog_module.release_catalog().targets.values():
        if target.kind not in {"model", "config"}:
            continue
        for variant in target.variants:
            for role in ["license", "notice"]:
                item = variant.selected_file(role)
                assert isinstance(item.source, catalog_module.PackagedFileSource)


def test_tatr_cached_payloads_survive_layout_change_and_missing_notice_offline(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    base = catalog_module.release_catalog()
    target = base.target("document.table.tatr")
    variant = target.variants[0]
    data = {}
    files = []
    for item in variant.files:
        if isinstance(item.source, catalog_module.PackagedFileSource):
            data[item.install_name] = (
                resource_files("chowder.runtime").joinpath(item.source.resource).read_bytes()
            )
        else:
            data[item.install_name] = ("cached TATR fixture: " + item.install_name).encode()
            item = replace(
                item,
                sha256=hashlib.sha256(data[item.install_name]).hexdigest(),
                size=len(data[item.install_name]),
            )
        files.append(item)
    group_digest = catalog_module._model_group_digest(
        [f for f in files if f.role not in {"license", "notice", "provenance"}]
    )
    files = [
        replace(f, path=f"artifacts/models/tatr/sha256/{group_digest}/{f.install_name}")
        for f in files
    ]
    variant = replace(variant, files=tuple(files))
    catalog = replace(base, targets={target.id: replace(target, variants=(variant,))})
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(catalog_module, "release_catalog", lambda: catalog)
    root = catalog_module._install_root(catalog, target, variant)
    root.mkdir(parents=True)
    for name, content in data.items():
        if name != "NOTICE.txt":
            (root / name).write_bytes(content)
    old_files = tuple(
        replace(
            f,
            path=f"artifacts/models/tatr/sha256/{f.sha256}/{f.install_name}",
            source=catalog_module.BucketFileSource(),
        )
        for f in files
        if f.install_name != "NOTICE.txt"
    )
    old_variant = replace(variant, files=old_files)
    (root / ".chowder-install.json").write_text(
        catalog_module._receipt_payload(replace(catalog, format_version=4), target, old_variant)
    )
    before = {
        f.install_name: (root / f.install_name).stat().st_ino
        for f in files
        if f.role not in {"license", "notice", "provenance"}
    }
    monkeypatch.setattr(
        catalog_module,
        "configured_artifact_source",
        lambda **kwargs: pytest.fail("TATR cache repair tried to access the network"),
    )
    installed = catalog_module.resolve_release_target(target.id, local_files_only=True)
    assert installed.files["NOTICE.txt"].read_bytes() == data["NOTICE.txt"]
    assert all((root / name).stat().st_ino == inode for name, inode in before.items())
