"""Python-facing contract for the Rust-native local model manager.

The residency state machine itself is unit-tested in ``src/model_manager/``. These tests pin the
small language boundary: lazy Python spec resolution, transferable native leases, introspection,
idle reaping, close semantics, provenance, and the public error type.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from chowder._progress import ProgressRouter
from chowder.engine._engine import _announced_pin, _infer_pin_factory
from chowder.llm.host import LocalModelManager, ModelMemoryError
from chowder.llm.model_spec import LlamaModelContract, LlmModel, ModelProvenanceResolver

from tests._progress_stubs import model_loads, recording_reporter


def _model_spec(gguf_path: Path, *, contract: LlamaModelContract | None = None) -> LlmModel:
    return LlmModel(
        name="test",
        gguf_path=gguf_path,
        llama_gpu_enabled=False,
        contract=contract or LlamaModelContract(jinja=True, min_llama_build=None),
    )


@pytest.fixture
def external_server(monkeypatch: pytest.MonkeyPatch) -> None:
    # Native manager test seam: attach to an already-running URL, so no binary/process is needed.
    monkeypatch.setenv("CHOWDER_TEST_LLAMA_SERVER_URL", "http://127.0.0.1:9")


def _spec(tmp_path: Path, *, vision: bool = False) -> LlmModel:
    gguf = tmp_path / "model.gguf"
    gguf.touch()
    mmproj = tmp_path / "mmproj.gguf" if vision else None
    if mmproj is not None:
        mmproj.touch()
    return _model_spec(gguf, contract=LlamaModelContract(mmproj=mmproj))


def test_native_pin_is_lazy_reused_and_releases_once(external_server: None, tmp_path: Path) -> None:
    manager = LocalModelManager(idle_seconds=0)
    calls = 0

    def resolve() -> LlmModel:
        nonlocal calls
        calls += 1
        return _spec(tmp_path)

    url, first, concurrency = manager.pin("infer", resolve)
    assert concurrency == 8
    assert url == "http://127.0.0.1:9"
    assert manager._total_in_use() == 1
    assert manager.resident_models() == ["infer"]
    assert manager._stderr_tail("infer") == []
    assert manager._stderr_tail("missing") == []
    first.release()
    first.release()
    assert manager._total_in_use() == 0

    _url, second, concurrency = manager.pin("infer", resolve)
    assert concurrency == 8
    assert calls == 1, "a warm resident must not re-run Python model resolution"
    del second
    gc.collect()
    assert manager._total_in_use() == 0
    manager.close()


@pytest.mark.parametrize(
    "missing",
    [
        "runtime_source",
        "runtime_fingerprint",
        "llama_gpu_enabled",
        "server_binary",
        "cuda_backend",
        "cuda_library_dirs",
    ],
)
def test_native_manager_requires_current_spec_fields(
    external_server: None,
    tmp_path: Path,
    missing: str,
) -> None:
    from dataclasses import fields
    from types import SimpleNamespace

    spec = _spec(tmp_path)
    incomplete = SimpleNamespace(
        **{field.name: getattr(spec, field.name) for field in fields(spec) if field.name != missing}
    )
    manager = LocalModelManager(idle_seconds=0)
    try:
        with pytest.raises(AttributeError, match=missing):
            manager.pin("incomplete", lambda: incomplete)
        assert manager.resident_models() == []
        _, lease, _ = manager.pin("complete", lambda: spec)
        lease.release()
    finally:
        manager.close()


def test_direct_model_freezes_gpu_policy_at_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHOWDER_LLAMA_GPU", "0")
    cpu = LlmModel(name="cpu", gguf_path=tmp_path / "unused.gguf")
    monkeypatch.setenv("CHOWDER_LLAMA_GPU", "1")
    gpu = LlmModel(name="gpu", gguf_path=tmp_path / "unused.gguf")
    assert cpu.llama_gpu_enabled is False
    assert gpu.llama_gpu_enabled is True


def test_native_idle_reap_and_close(external_server: None, tmp_path: Path) -> None:
    manager = LocalModelManager(idle_seconds=0.01)
    _url, lease, _concurrency = manager.pin("infer", lambda: _spec(tmp_path))
    time.sleep(0.02)
    manager._reap_idle()
    assert manager.resident_models() == ["infer"], "a live lease must prevent eviction"
    lease.release()
    time.sleep(0.02)
    manager._reap_idle()
    assert manager.resident_models() == []
    manager.close()
    with pytest.raises(RuntimeError, match="closed"):
        manager.pin("infer", lambda: _spec(tmp_path))


def test_vision_upgrade_timeout_is_native_and_configurable(
    external_server: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHOWDER_VISION_UPGRADE_TIMEOUT_S", "0")
    manager = LocalModelManager(idle_seconds=0)
    _url, text_lease, _concurrency = manager.pin("infer", lambda: _spec(tmp_path))
    finished = threading.Event()
    outcome: list[BaseException] = []

    def upgrade() -> None:
        try:
            _url, lease, _concurrency = manager.pin(
                "infer", lambda: _spec(tmp_path, vision=True), vision=True
            )
        except BaseException as error:
            outcome.append(error)
        else:
            lease.release()
            outcome.append(AssertionError("zero-timeout vision upgrade unexpectedly succeeded"))
        finally:
            finished.set()

    worker = threading.Thread(target=upgrade, name="zero-timeout-vision-upgrade")
    worker.start()
    try:
        assert finished.wait(timeout=5), "zero-timeout vision upgrade blocked instead of failing"
    finally:
        # If the timeout configuration regresses, releasing the lease unblocks the worker so the
        # failed test still tears down cleanly instead of leaking a thread for the rest of the run.
        text_lease.release()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert len(outcome) == 1
    assert isinstance(outcome[0], RuntimeError)
    assert "waiting to upgrade" in str(outcome[0])
    manager.close()


def test_model_provenance_rejects_incomplete_spec(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from chowder.llm.model_spec import model_spec_provenance

    incomplete = SimpleNamespace(gguf_path=tmp_path / "model.gguf")
    with pytest.raises(TypeError, match="LlmModel specification"):
        model_spec_provenance(incomplete)


def test_model_provenance_resolver_resolves_once(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    calls = 0

    def resolve() -> LlmModel:
        nonlocal calls
        calls += 1
        return spec

    resolver = ModelProvenanceResolver(resolve)
    provenance = resolver.provenance
    assert provenance.model == "model"
    assert resolver.provenance is provenance
    assert calls == 1


def test_model_provenance_resolver_includes_multimodal_projector(tmp_path: Path) -> None:
    spec = _spec(tmp_path, vision=True)
    spec.gguf_path.write_bytes(b"model")
    assert spec.contract.mmproj is not None
    spec.contract.mmproj.write_bytes(b"projector-a")
    hash_a = ModelProvenanceResolver(lambda: spec).provenance.model_hash

    spec.contract.mmproj.write_bytes(b"projector-b")
    hash_b = ModelProvenanceResolver(lambda: spec).provenance.model_hash

    assert hash_a is not None
    assert hash_b is not None
    assert hash_b != hash_a
    assert (
        ModelProvenanceResolver(lambda: _model_spec(spec.gguf_path)).provenance.model_hash != hash_b
    )


def test_image_token_budget_is_part_of_multimodal_identity(tmp_path: Path) -> None:
    """The budget changes how images are downscaled, so cached image answers must not cross it;
    text identity (the main GGUF alone) is unaffected."""
    import dataclasses

    from chowder.llm.model_spec import _model_spec_provenances

    spec = _spec(tmp_path, vision=True)
    spec.gguf_path.write_bytes(b"model")
    assert spec.contract.mmproj is not None
    spec.contract.mmproj.write_bytes(b"projector")

    def with_budget(tokens):
        return dataclasses.replace(
            spec, contract=dataclasses.replace(spec.contract, image_max_tokens=tokens)
        )

    unset_main, unset = _model_spec_provenances(with_budget(None))
    main_2048, budget_2048 = _model_spec_provenances(with_budget(2048))
    _, budget_4096 = _model_spec_provenances(with_budget(4096))
    assert len({unset.model_hash, budget_2048.model_hash, budget_4096.model_hash}) == 3
    assert unset_main == main_2048


def _managed_vision_spec(tmp_path: Path, *, image_max_tokens: int = 1024) -> LlmModel:
    """A vision spec carrying the managed infer pair's geometry, over real artifact bytes."""
    spec = _spec(tmp_path, vision=True)
    spec.gguf_path.write_bytes(b"model")
    assert spec.contract.mmproj is not None
    spec.contract.mmproj.write_bytes(b"projector")
    contract = dataclasses.replace(
        spec.contract,
        image_max_tokens=image_max_tokens,
        image_token_side=32,
        image_min_pixels=65_536,
    )
    return dataclasses.replace(spec, contract=contract)


def test_image_preparation_version_is_part_of_multimodal_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cache-identity gate (src/ai/image_prep.rs): with the model and budget held
    constant, a change to how images are prepared changes the image identity, while the text
    identity (the main GGUF alone) and a spec without a geometry are unaffected."""
    from chowder.llm import model_spec

    prepared = _managed_vision_spec(tmp_path)
    unprepared = dataclasses.replace(
        prepared,
        contract=dataclasses.replace(
            prepared.contract, image_token_side=None, image_min_pixels=None
        ),
    )
    text = _model_spec(prepared.gguf_path)

    main, current = model_spec._model_spec_provenances(prepared)
    unprepared_hash = model_spec.model_spec_provenance(unprepared).model_hash
    text_hash = model_spec.model_spec_provenance(text).model_hash
    assert current.model_hash != unprepared_hash, "preparation joins the identity"

    monkeypatch.setattr(model_spec, "IMAGE_PREPARATION", "image-prep-test-bump")
    bumped_main, bumped = model_spec._model_spec_provenances(prepared)
    assert bumped.model_hash != current.model_hash
    assert bumped_main == main
    assert model_spec.model_spec_provenance(unprepared).model_hash == unprepared_hash
    assert model_spec.model_spec_provenance(text).model_hash == text_hash
    assert text_hash == hashlib.sha256(b"model").hexdigest(), "text identity is the main GGUF"


def test_every_image_geometry_value_is_part_of_multimodal_identity(tmp_path: Path) -> None:
    """The geometry decides the prepared pixels, so each of its values changes the image identity
    with the artifacts and budget held constant."""
    from chowder.llm import model_spec

    base = _managed_vision_spec(tmp_path)

    def with_contract(**changes: Any) -> Any:
        return dataclasses.replace(base, contract=dataclasses.replace(base.contract, **changes))

    hashes = {
        model_spec.model_spec_provenance(spec).model_hash
        for spec in (
            base,
            with_contract(image_token_side=28),
            with_contract(image_min_pixels=3136),
            with_contract(image_token_side=28, image_min_pixels=3136),
        )
    }
    assert len(hashes) == 4, "token side and minimum pixels each change the identity"


def test_image_preparation_version_comes_from_the_native_policy() -> None:
    from chowder import _native
    from chowder.llm import model_spec

    assert model_spec.IMAGE_PREPARATION == _native._IMAGE_PREPARATION == "image-prep-v1"


def test_image_geometry_follows_the_effective_budget(tmp_path: Path) -> None:
    from chowder.llm.model_spec import image_geometry

    spec = _managed_vision_spec(tmp_path)
    assert image_geometry(spec) == (32, 65_536, 1024 * 32 * 32)
    explicit = dataclasses.replace(
        spec, runtime=dataclasses.replace(spec.runtime, image_max_tokens=2048)
    )
    assert image_geometry(explicit) == (32, 65_536, 2048 * 32 * 32)
    text = dataclasses.replace(spec, contract=dataclasses.replace(spec.contract, mmproj=None))
    assert image_geometry(text) is None
    no_budget = dataclasses.replace(
        spec, contract=dataclasses.replace(spec.contract, image_max_tokens=None)
    )
    assert image_geometry(no_budget) is None


def test_the_infer_pin_returns_the_geometry_for_vision_calls(tmp_path: Path) -> None:
    """A vision pin hands its resident spec's geometry to the Rust transport as a seventh
    element; a text pin keeps the six-element shape; a warm vision pin reuses the cold load's."""
    vision_spec = _managed_vision_spec(tmp_path)
    text_spec = _model_spec(vision_spec.gguf_path)

    class Host:
        def __init__(self) -> None:
            self.resident: set[bool] = set()

        def resident_satisfies(self, key: str, *, vision: bool = False) -> bool:
            return vision in self.resident or (not vision and True in self.resident)

        def pin(self, key: str, factory: object, *, vision: bool = False) -> tuple[object, ...]:
            if not self.resident_satisfies(key, vision=vision):
                factory()  # type: ignore[operator]
                self.resident.add(vision)
            return "http://127.0.0.1:9", object(), 4

    resolutions: list[bool] = []

    def infer_model(*, vision: bool = False) -> LlmModel:
        resolutions.append(vision)
        return vision_spec if vision else text_spec

    pin = _infer_pin_factory(Host(), infer_model, ModelProvenanceResolver(lambda: infer_model()))
    assert len(pin()) == 6
    *_, geometry = pin(vision=True)
    assert geometry == (32, 65_536, 1024 * 32 * 32)
    *_, warm_geometry = pin(vision=True)
    assert warm_geometry == geometry
    assert resolutions == [False, True], "the warm vision pin resolved no new spec"


def test_unreadable_projector_disables_content_identity(tmp_path: Path) -> None:
    from chowder.llm.model_spec import model_spec_provenance

    spec = _spec(tmp_path, vision=True)
    spec.gguf_path.write_bytes(b"model")
    assert spec.contract.mmproj is not None
    spec.contract.mmproj.unlink()
    # A missing projector can retain the same filename across replacements; falling back to the
    # main GGUF stem would let two different projectors share a persistent-cache identity.
    assert model_spec_provenance(spec).model_hash is None


def test_model_provenance_is_the_content_sha256(tmp_path: Path) -> None:
    """The content hash is the validity authority and resolution is stable across calls. The
    underlying memo (reuse, racy-window bypass) is pinned at its own layer in
    ``tests/test_artifact_identity.py``, not re-asserted through this seam."""
    import hashlib

    from chowder.llm.model_spec import model_provenance

    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"weights")

    expected = hashlib.sha256(b"weights").hexdigest()
    assert model_provenance(gguf).model_hash == expected
    assert model_provenance(gguf).model_hash == expected


def test_model_provenance_rejects_hf_blob_whose_bytes_contradict_its_name(
    tmp_path: Path,
) -> None:
    import hashlib

    from chowder.llm.model_spec import model_provenance
    from chowder.runtime.artifact_identity import _hash_unchanged

    blobs = tmp_path / "blobs"
    blobs.mkdir()
    claimed = hashlib.sha256(b"the bytes the hub recorded").hexdigest()
    truncated = blobs / claimed
    truncated.write_bytes(b"the bytes the hub rec")  # interrupted download, pristine name
    _hash_unchanged.cache_clear()

    # A readable blob whose content contradicts its sha256 filename is affirmative evidence of
    # corruption — stamping the claimed hash would content-address caches to bytes that don't
    # exist on disk, so this must raise rather than degrade to model_hash=None.
    with pytest.raises(ValueError, match="does not match its SHA-256 filename"):
        model_provenance(truncated)


def test_model_provenance_intact_hf_blob_keeps_its_historical_identity(tmp_path: Path) -> None:
    import hashlib

    from chowder.llm.model_spec import model_provenance
    from chowder.runtime.artifact_identity import _hash_unchanged

    content = b"intact download"
    digest = hashlib.sha256(content).hexdigest()
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    (blobs / digest).write_bytes(content)
    _hash_unchanged.cache_clear()

    # The computed hash equals the blob's LFS filename for intact files, so consolidating onto
    # the computed value changes no cache or fingerprint identities.
    assert model_provenance(blobs / digest).model_hash == digest


def test_model_provenance_missing_file_yields_no_hash(tmp_path: Path) -> None:
    from chowder.llm.model_spec import model_provenance

    provenance = model_provenance(tmp_path / "absent.gguf")
    assert provenance.model == "absent"
    assert provenance.model_hash is None


def test_native_manager_rejects_too_old_llama_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = tmp_path / "llama-server"
    fake.write_text("#!/bin/sh\necho 'version: 9200 (old)'\n")
    fake.chmod(0o755)
    monkeypatch.delenv("CHOWDER_TEST_LLAMA_SERVER_URL", raising=False)
    spec = _spec(tmp_path)
    spec = replace(
        spec, server_binary=fake, contract=replace(spec.contract, min_llama_build=10_360)
    )
    manager = LocalModelManager(idle_seconds=0)
    try:
        with pytest.raises(
            RuntimeError,
            match=r"requires llama-server build 10360.*found build 9200",
        ):
            manager.pin("qwen3-vl-embed", lambda: spec)
    finally:
        manager.close()


def test_model_memory_error_is_public_runtime_error() -> None:
    assert issubclass(ModelMemoryError, RuntimeError)


def test_resolver_exception_keeps_its_python_type(external_server: None) -> None:
    manager = LocalModelManager(idle_seconds=0)

    def fail() -> LlmModel:
        raise ValueError("bad model configuration")

    with pytest.raises(ValueError, match="bad model configuration"):
        manager.pin("infer", fail)
    manager.close()


# Use the real native manager’s external-server seam to test agreement between
# load narration and resident_satisfies; a fake host would only agree with itself.


def test_only_a_real_load_is_announced_and_it_names_the_weights(
    external_server: None, tmp_path: Path
) -> None:
    reporter, events = recording_reporter()
    progress = reporter
    manager = LocalModelManager(idle_seconds=0)
    resolutions = 0

    def resolve() -> LlmModel:
        nonlocal resolutions
        resolutions += 1
        return _spec(tmp_path)

    provenance_resolver = ModelProvenanceResolver(resolve)

    _url, lease, _concurrency, _provenance = _announced_pin(
        manager, progress, "infer:bool", provenance_resolver
    )
    # The weights, by filename — plus the public function they serve. The native
    # residency key remains private and may still distinguish specialist/general residents.
    assert model_loads(events) == [("Load model.gguf", "infer")]
    done = [e for e in events if e.kind == "model_load" and e.event == "updated"]
    assert [e.metrics["models_loaded"] for e in done] == [1]
    assert resolutions == 1, "one cold pin must resolve one complete model spec"

    _url, second, _concurrency, _provenance = _announced_pin(
        manager, progress, "infer:bool", provenance_resolver
    )
    assert len(model_loads(events)) == 1, "a warm pin announced a load it never performed"
    assert resolutions == 1, "a warm pin must not resolve model configuration"

    lease.release()
    second.release()
    manager.close()


def test_cold_spec_resolution_exposes_the_live_reporter_to_runtime_downloads(
    external_server: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder.llm import managed_binary

    reporter, _events = recording_reporter()
    progress = reporter
    manager = LocalModelManager(idle_seconds=0)
    active = False

    @contextmanager
    def capture(progress: object) -> Iterator[None]:
        nonlocal active
        assert progress is reporter
        active = True
        try:
            yield
        finally:
            active = False

    def resolve() -> LlmModel:
        assert active, "managed runtime resolution must see the query's live progress reporter"
        return _spec(tmp_path)

    monkeypatch.setattr(managed_binary, "managed_binary_progress", capture)
    _url, lease, _concurrency, _provenance = _announced_pin(
        manager,
        progress,
        "infer:bool",
        ModelProvenanceResolver(resolve),
    )

    assert active is False
    lease.release()
    manager.close()


def test_warm_pin_rejects_missing_provenance_without_resolving_or_leaking(
    external_server: None,
    tmp_path: Path,
) -> None:
    """A newly resolved spec cannot establish an already-resident model's identity."""
    manager = LocalModelManager(idle_seconds=0)
    _url, injected, _concurrency = manager.pin("infer:bool", lambda: _spec(tmp_path))
    injected.release()
    resolutions = 0

    def resolve() -> LlmModel:
        nonlocal resolutions
        resolutions += 1
        return _spec(tmp_path)

    try:
        with pytest.raises(RuntimeError, match="resident model has no established provenance"):
            _announced_pin(manager, None, "infer:bool", ModelProvenanceResolver(resolve))
        assert resolutions == 0
        assert manager._total_in_use() == 0
    finally:
        manager.close()


def test_idle_reload_resolves_one_fresh_spec_for_the_new_cold_lifecycle(
    external_server: None, tmp_path: Path
) -> None:
    manager = LocalModelManager(idle_seconds=0.01)
    resolutions = 0

    def resolve() -> LlmModel:
        nonlocal resolutions
        resolutions += 1
        return _spec(tmp_path)

    resolver = ModelProvenanceResolver(resolve)
    _url, first, _concurrency, _provenance = _announced_pin(manager, None, "infer:bool", resolver)
    first.release()
    time.sleep(0.02)
    manager._reap_idle()
    assert manager.resident_models() == []

    _url, second, _concurrency, _provenance = _announced_pin(manager, None, "infer:bool", resolver)

    assert resolutions == 2
    second.release()
    manager.close()


def test_concurrent_cold_pins_share_one_spec_resolution(
    external_server: None, tmp_path: Path
) -> None:
    manager = LocalModelManager(idle_seconds=0)
    resolutions = 0
    barrier = threading.Barrier(4)
    leases: list[object] = []

    def resolve() -> LlmModel:
        nonlocal resolutions
        resolutions += 1
        return _spec(tmp_path)

    resolver = ModelProvenanceResolver(resolve)

    def pin() -> None:
        barrier.wait(timeout=5)
        _url, lease, _concurrency, _provenance = _announced_pin(
            manager, None, "infer:bool", resolver
        )
        leases.append(lease)

    workers = [threading.Thread(target=pin) for _ in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=5)

    assert all(not worker.is_alive() for worker in workers)
    assert len(leases) == 4
    assert resolutions == 1
    for lease in leases:
        lease.release()  # type: ignore[attr-defined]
    manager.close()


def test_independent_hosts_do_not_share_a_cold_load_lock(tmp_path: Path) -> None:
    barrier = threading.Barrier(2)
    failures: list[BaseException] = []

    class Host:
        def resident_satisfies(self, key: str, *, vision: bool = False) -> bool:
            return False

        def pin(self, key: str, factory: object, *, vision: bool = False) -> tuple[object, ...]:
            barrier.wait(timeout=5)
            spec = factory()  # type: ignore[operator]
            return "http://127.0.0.1:9", object(), spec.runtime.parallel

    def load(host: Host) -> None:
        try:
            _announced_pin(
                host,
                None,
                "infer:bool",
                ModelProvenanceResolver(lambda: _spec(tmp_path)),
            )
        except BaseException as error:
            failures.append(error)

    workers = [threading.Thread(target=load, args=(Host(),)) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=5)

    assert all(not worker.is_alive() for worker in workers)
    assert failures == []


def test_vision_first_then_text_reuses_main_provenance_without_resolving_text(
    external_server: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chowder.llm import model_spec

    manager = LocalModelManager(idle_seconds=0)
    resolutions: list[bool] = []
    identified: list[Path] = []
    original_provenance = model_spec.model_provenance

    def counted_provenance(path: str | Path) -> object:
        identified.append(Path(path))
        return original_provenance(path)

    monkeypatch.setattr(model_spec, "model_provenance", counted_provenance)

    def infer_model(*, vision: bool = False) -> LlmModel:
        resolutions.append(vision)
        return _spec(tmp_path, vision=vision)

    pin = _infer_pin_factory(
        manager,
        infer_model,
        ModelProvenanceResolver(lambda: infer_model()),
    )

    _url, vision_lease, _model, vision_hash, _key, _concurrency, _geometry = pin(vision=True)
    _url, text_lease, _model, text_hash, _key, _concurrency = pin()

    assert resolutions == [True]
    assert vision_hash is not None
    assert text_hash is not None
    assert vision_hash != text_hash
    assert [path.name for path in identified] == ["model.gguf", "mmproj.gguf"]
    vision_lease.release()
    text_lease.release()
    manager.close()


def test_failed_vision_upgrade_keeps_the_resident_text_provenance(tmp_path: Path) -> None:
    text_path = tmp_path / "model-a.gguf"
    vision_path = tmp_path / "model-b.gguf"
    projector = tmp_path / "mmproj.gguf"
    text_path.write_bytes(b"model-a")
    vision_path.write_bytes(b"model-b")
    projector.write_bytes(b"projector")
    text_spec = _model_spec(text_path)
    vision_spec = _model_spec(vision_path, contract=LlamaModelContract(mmproj=projector))

    class Host:
        resident = False

        def resident_satisfies(self, key: str, *, vision: bool = False) -> bool:
            return self.resident and not vision

        def pin(self, key: str, factory: object, *, vision: bool = False) -> tuple[object, ...]:
            if vision:
                # The native manager leaves the old text resident in place when its active lease
                # prevents an upgrade from reaching the replacement boundary before the timeout.
                raise RuntimeError("timed out waiting for vision upgrade")
            if not self.resident:
                factory()  # type: ignore[operator]
                self.resident = True
            return "http://127.0.0.1:9", object(), 8

    def infer_model(*, vision: bool = False) -> LlmModel:
        return vision_spec if vision else text_spec

    pin = _infer_pin_factory(
        Host(),
        infer_model,
        ModelProvenanceResolver(lambda: infer_model()),
    )
    _url, _lease, _model, resident_hash, _key, _concurrency = pin()

    with pytest.raises(RuntimeError, match="timed out waiting for vision upgrade"):
        pin(vision=True)

    _url, _lease, _model, warm_text_hash, _key, _concurrency = pin()
    assert warm_text_hash == resident_hash


def test_a_vision_upgrade_is_announced_though_the_name_is_resident(
    external_server: None, tmp_path: Path
) -> None:
    """The case a ``resident_models()`` membership test would narrate backwards: the name is
    resident, yet the mmproj upgrade respawns the server — a real load, and the one the user is
    most likely to be sitting through."""
    reporter, events = recording_reporter()
    progress = reporter
    manager = LocalModelManager(idle_seconds=0)
    provenance_resolver = ModelProvenanceResolver(lambda: _spec(tmp_path))

    _url, text_lease, _concurrency, _provenance = _announced_pin(
        manager, progress, "infer", provenance_resolver
    )
    assert len(model_loads(events)) == 1
    text_lease.release()  # the upgrade drains the text lease first

    vision_resolver = ModelProvenanceResolver(lambda: _spec(tmp_path, vision=True))
    _url, vision_lease, _concurrency, _provenance = _announced_pin(
        manager,
        progress,
        "infer",
        vision_resolver,
        vision=True,
    )
    assert len(model_loads(events)) == 2, "the vision upgrade is a real load and must announce"
    assert manager.resident_satisfies("infer", vision=True), "upgraded in place"
    assert manager.resident_models() == ["infer"], "upgraded in place, not a 2nd copy"

    vision_lease.release()
    manager.close()


def test_failed_spec_resolution_closes_the_fallback_load_line_and_still_raises(
    external_server: None, tmp_path: Path
) -> None:
    reporter, events = recording_reporter()
    manager = LocalModelManager(idle_seconds=0)

    def fail() -> LlmModel:
        raise ValueError("bad model configuration")

    with pytest.raises(ValueError, match="bad model configuration"):
        _announced_pin(
            manager,
            reporter,
            "embed",
            ModelProvenanceResolver(fail),
        )

    assert model_loads(events) == [("Load embed", "embed")]
    done = [e for e in events if e.kind == "model_load" and e.event == "updated"]
    assert [e.metrics["model_load_failures"] for e in done] == [1]
    manager.close()


def test_native_pin_failure_closes_the_resolved_load_line_and_still_raises(tmp_path: Path) -> None:
    reporter, events = recording_reporter()

    class Host:
        def resident_satisfies(self, key: str, *, vision: bool = False) -> bool:
            return False

        def pin(self, key: str, factory: object, *, vision: bool = False) -> tuple[object, ...]:
            factory()  # type: ignore[operator]
            raise RuntimeError("llama-server failed to load")

    with pytest.raises(RuntimeError, match="llama-server failed to load"):
        _announced_pin(
            Host(),
            reporter,
            "embed",
            ModelProvenanceResolver(lambda: _spec(tmp_path)),
        )

    assert model_loads(events) == [("Load model.gguf", "embed")]
    done = [e for e in events if e.kind == "model_load" and e.event == "updated"]
    assert [e.metrics["model_load_failures"] for e in done] == [1]


def test_no_live_reporter_means_no_reporting_work(external_server: None, tmp_path: Path) -> None:
    # Between drains (and with progress off) the holder carries no reporter — the pin path must
    # neither report nor break. Reading the reporter at LOAD time, not at Engine construction, is
    # what lets one manager serve a query with progress on and the next with it off.
    holder = ProgressRouter()  # no execution-bound reporter — the between-drains state
    manager = LocalModelManager(idle_seconds=0)
    provenance_resolver = ModelProvenanceResolver(lambda: _spec(tmp_path))

    _url, lease, _concurrency, _provenance = _announced_pin(
        manager, holder, "embed", provenance_resolver
    )
    assert manager.resident_models() == ["embed"]
    lease.release()
    manager.close()


def test_infer_pin_factory_versions_image_provenance_with_projector(tmp_path) -> None:
    """Image inference includes every artifact that can change its output."""
    import hashlib

    from chowder.engine._engine import _infer_pin_factory
    from chowder.llm.model_spec import (
        LlamaModelContract,
        LlmModel,
        ModelProvenanceResolver,
        model_spec_provenance,
    )

    g = tmp_path / "m.gguf"
    g.write_bytes(b"infer-model-bytes")
    projector = tmp_path / "mmproj.gguf"
    projector.write_bytes(b"projector-bytes")

    class _Lease:
        def release(self) -> None:
            pass

    class _Host:
        def pin(self, name: str, fn: object, vision: bool = False) -> tuple:
            return (f"http://127.0.0.1:1/{name}", _Lease(), 4)

        def resident_satisfies(self, name: str, vision: bool = False) -> bool:
            return False  # always cold: this test is about provenance, not narration

    def infer_model(vision: bool = False) -> LlmModel:
        return LlmModel(
            name="infer:test",
            gguf_path=g,
            contract=LlamaModelContract(mmproj=projector if vision else None),
        )

    pin = _infer_pin_factory(_Host(), infer_model, ModelProvenanceResolver(lambda: infer_model()))
    _, _, model, h_text, _, _ = pin()
    _, _, _, h_vision, _, _, geometry = pin(vision=True)
    assert model == "m"
    assert h_text == hashlib.sha256(b"infer-model-bytes").hexdigest()
    assert h_vision == model_spec_provenance(infer_model(vision=True)).model_hash
    assert h_vision != h_text
    assert geometry is None, "a contract without a geometry sends original image bytes"
