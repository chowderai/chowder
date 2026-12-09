"""Managed llama.cpp models resolve only through the release catalog; test seams replace them."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from chowder.llm.models import artifacts
from chowder.runtime import release_catalog
from chowder.runtime.artifact_reference import ResolvedArtifact
from chowder.runtime.model_artifact import ArtifactResolutionError

from tests._gguf import write_minimal_gguf

_SEAMS = (
    "CHOWDER_TEST_INFER_MAIN_FILE",
    "CHOWDER_TEST_INFER_MMPROJ_FILE",
    "CHOWDER_TEST_EMBED_MAIN_FILE",
    "CHOWDER_TEST_EMBED_MMPROJ_FILE",
    "CHOWDER_TEST_BOOLEAN_MODEL_FILE",
)
_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _no_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _SEAMS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def catalog_installs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Install fixture artifacts under their catalog names and record the requested targets."""
    requested: list[str] = []

    def install(target_id: str, *, variant_id: str = "default", **_kwargs: object):
        requested.append(target_id)
        catalog = release_catalog.release_catalog()
        target, variant = catalog.target(target_id), catalog.variant(target_id, variant_id)
        root = tmp_path / target_id
        root.mkdir(exist_ok=True)
        files = {}
        for item in variant.files:
            path = root / item.install_name
            if target_id == artifacts.EMBED_MAIN and item.role == "model":
                write_minimal_gguf(path, embedding_length=variant.metadata["embedding_length"])
            else:
                path.write_bytes(f"{target_id}:{item.install_name}".encode())
            files[item.install_name] = path
        return release_catalog.ResolvedReleaseTarget(
            target, variant, root, files, catalog.chowder_version
        )

    monkeypatch.setattr(release_catalog, "_resolve_release_target", install)
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda **_kwargs: pytest.fail("managed models never reach a Hub repository"),
    )
    return requested


def _seam_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *names: str) -> dict[str, Path]:
    files = {}
    for name in names:
        path = tmp_path / f"{name.lower()}.gguf"
        path.write_bytes(name.encode())
        monkeypatch.setenv(name, str(path))
        files[name] = path
    return files


@pytest.mark.parametrize(
    ("target", "install_name"),
    [
        (artifacts.INFER_MAIN, "Qwen3.5-2B-Q4_K_M.gguf"),
        (artifacts.INFER_PROJECTOR, "mmproj-F16.gguf"),
        (artifacts.BOOLEAN_MAIN, "Bitsy-3.3B-Q4_K_M.gguf"),
        (artifacts.EMBED_MAIN, "Qwen3-VL-Embedding-2B-Q4_K_M.gguf"),
        (artifacts.EMBED_PROJECTOR, "mmproj-Qwen3-VL-Embedding-2B-F16.gguf"),
    ],
)
def test_every_managed_model_is_a_single_file_catalog_target(
    target: str, install_name: str
) -> None:
    item = release_catalog.release_catalog().variant(target).selected_file()
    assert artifacts.managed_install_name(target) == item.install_name == install_name
    assert artifacts.managed_sha256(target) == item.sha256


def test_managed_models_resolve_from_their_catalog_targets(catalog_installs: list[str]) -> None:
    from chowder.llm.models.boolean import boolean_model
    from chowder.llm.models.embed import embed_model
    from chowder.llm.models.infer import infer_model

    for spec, targets in (
        (infer_model(vision=True), [artifacts.INFER_MAIN, artifacts.INFER_PROJECTOR]),
        (embed_model(vision=True), [artifacts.EMBED_MAIN, artifacts.EMBED_PROJECTOR]),
        (boolean_model(), [artifacts.BOOLEAN_MAIN]),
    ):
        assert [reference.target_id for reference in spec.artifact_references] == targets
    assert catalog_installs == [
        artifacts.INFER_MAIN,
        artifacts.INFER_PROJECTOR,
        artifacts.EMBED_MAIN,
        artifacts.EMBED_PROJECTOR,
        artifacts.BOOLEAN_MAIN,
    ]


def test_a_mismatched_main_and_projector_pair_fails_before_any_fetch(
    catalog_installs: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def incompatible(*targets: str) -> str:
        raise ArtifactResolutionError(f"{targets} are not one compatibility group")

    monkeypatch.setattr(artifacts, "validate_release_compatibility", incompatible)
    with pytest.raises(ArtifactResolutionError, match="compatibility group"):
        artifacts.managed_resource(artifacts.INFER_MAIN)
    assert catalog_installs == []


def test_projector_identities_are_catalog_hashes_without_fetching_the_projector(
    catalog_installs: list[str],
) -> None:
    from chowder.llm.models.embed import embed_model
    from chowder.llm.models.infer import infer_model

    infer_hash = artifacts.managed_sha256(artifacts.INFER_PROJECTOR)
    embed_hash = artifacts.managed_sha256(artifacts.EMBED_PROJECTOR)
    assert infer_model().runtime_identity == f"infer-projector:sha256:{infer_hash}"
    assert embed_model().runtime_identity == f"qwen3-vl-projector:sha256:{embed_hash}"
    assert catalog_installs == [artifacts.INFER_MAIN, artifacts.EMBED_MAIN]
    assert infer_model(vision=True).runtime_identity == f"infer-projector:sha256:{infer_hash}"
    assert embed_model(vision=True).runtime_identity == f"qwen3-vl-projector:sha256:{embed_hash}"


def test_test_seams_replace_the_managed_models_with_local_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, catalog_installs: list[str]
) -> None:
    from chowder.llm.model_spec import model_provenance
    from chowder.llm.models.boolean import boolean_model
    from chowder.llm.models.embed import embed_model
    from chowder.llm.models.infer import infer_model

    files = _seam_files(tmp_path, monkeypatch, *_SEAMS)
    infer = infer_model(vision=True)
    embed = embed_model(vision=True)
    assert infer.gguf_path == files["CHOWDER_TEST_INFER_MAIN_FILE"]
    assert infer.contract.mmproj == files["CHOWDER_TEST_INFER_MMPROJ_FILE"]
    assert embed.gguf_path == files["CHOWDER_TEST_EMBED_MAIN_FILE"]
    assert embed.contract.mmproj == files["CHOWDER_TEST_EMBED_MMPROJ_FILE"]
    assert boolean_model().gguf_path == files["CHOWDER_TEST_BOOLEAN_MODEL_FILE"]
    assert catalog_installs == []
    # A seam projector is identified by its own bytes.
    infer_hash = model_provenance(files["CHOWDER_TEST_INFER_MMPROJ_FILE"]).model_hash
    assert infer.runtime_identity == f"infer-projector:sha256:{infer_hash}"
    embed_hash = model_provenance(files["CHOWDER_TEST_EMBED_MMPROJ_FILE"]).model_hash
    assert embed.runtime_identity == f"qwen3-vl-projector:sha256:{embed_hash}"


def test_a_seam_main_without_its_projector_is_text_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, catalog_installs: list[str]
) -> None:
    from chowder.llm.models.embed import embed_model
    from chowder.llm.models.infer import infer_model

    _seam_files(tmp_path, monkeypatch, "CHOWDER_TEST_INFER_MAIN_FILE")
    assert infer_model().runtime_identity == "infer-projector:unconfigured"
    with pytest.raises(ValueError, match="CHOWDER_TEST_INFER_MMPROJ_FILE together"):
        infer_model(vision=True)

    _seam_files(tmp_path, monkeypatch, "CHOWDER_TEST_EMBED_MMPROJ_FILE")
    with pytest.raises(ValueError, match="CHOWDER_TEST_EMBED_MAIN_FILE"):
        embed_model()
    assert catalog_installs == []


@pytest.mark.parametrize("route", ["infer", "embed"])
def test_only_the_managed_pair_declares_image_geometry(
    route: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, catalog_installs: list[str]
) -> None:
    """llama.cpp replaces a model's built-in image maximum with any value given, so the managed
    budget and processor geometry reach only Chowder's own pair, never a seam's files."""
    import chowder.llm.model_spec as model_spec
    from chowder.llm.models.embed import embed_model
    from chowder.llm.models.infer import infer_model

    build = infer_model if route == "infer" else embed_model
    minimum = 65_536 if route == "infer" else 8_192
    vision = build(vision=True)
    assert vision.contract.image_max_tokens == 1024
    assert model_spec.image_geometry(vision) == (32, minimum, 1024 * 32 * 32)
    assert model_spec.image_geometry(build()) is None
    before = model_spec.model_spec_provenance(vision).model_hash
    monkeypatch.setattr(model_spec, "IMAGE_PREPARATION", "image-prep-test-bump")
    assert model_spec.model_spec_provenance(vision).model_hash != before

    prefix = "CHOWDER_TEST_INFER" if route == "infer" else "CHOWDER_TEST_EMBED"
    _seam_files(tmp_path, monkeypatch, f"{prefix}_MAIN_FILE", f"{prefix}_MMPROJ_FILE")
    seamed = build(vision=True)
    assert seamed.contract.image_max_tokens is None
    assert model_spec.image_geometry(seamed) is None


def test_the_managed_embed_text_identity_is_its_main_gguf_alone(
    catalog_installs: list[str],
) -> None:
    import chowder.llm.model_spec as model_spec
    from chowder.llm.models.embed import embed_model

    vision = embed_model(vision=True)
    text = embed_model()
    assert model_spec.model_spec_provenance(text).model_hash == (
        model_spec.model_provenance(text.gguf_path).model_hash
    )
    before = model_spec.model_spec_provenance(vision).model_hash
    for contract in (
        replace(vision.contract, image_token_side=28),
        replace(vision.contract, image_min_pixels=65_536),
        replace(vision.contract, image_max_tokens=2048),
    ):
        changed = replace(vision, contract=contract)
        assert model_spec.model_spec_provenance(changed).model_hash not in (None, before)


def test_explicit_image_budget_overrides_the_models_own() -> None:
    from chowder.llm.model_spec import LlamaModelContract, LlmModel, effective_image_max_tokens

    model = LlmModel(
        name="m",
        gguf_path=Path("/m.gguf"),
        contract=LlamaModelContract(mmproj=Path("/p.gguf"), image_max_tokens=2048),
    )
    assert effective_image_max_tokens(model) == 2048
    explicit = replace(model, runtime=replace(model.runtime, image_max_tokens=512))
    assert effective_image_max_tokens(explicit) == 512
    undeclared = replace(model, contract=replace(model.contract, image_max_tokens=None))
    assert effective_image_max_tokens(undeclared) is None


def test_boolean_import_placeholder_does_not_require_a_live_working_directory(
    tmp_path: Path,
) -> None:
    working_directory = tmp_path / "deleted-cwd"
    working_directory.mkdir()
    environment = os.environ.copy()
    environment["CHOWDER_MODEL_CACHE_DIR"] = str(tmp_path / "empty-model-cache")
    environment.pop("CHOWDER_TEST_BOOLEAN_MODEL_FILE", None)
    script = f"""
import os
from pathlib import Path

working_directory = Path({str(working_directory)!r})
os.chdir(working_directory)
working_directory.rmdir()
from chowder import Engine
engine = Engine()
engine.close()
"""

    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        env=environment,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_the_boolean_import_placeholder_names_the_catalog_install(tmp_path: Path) -> None:
    environment = os.environ.copy()
    environment["CHOWDER_MODEL_CACHE_DIR"] = str(tmp_path / "empty-model-cache")
    environment.pop("CHOWDER_TEST_BOOLEAN_MODEL_FILE", None)
    script = "from chowder.llm.models.boolean import BOOLEAN_MODEL; print(BOOLEAN_MODEL.gguf_path)"
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, env=environment, text=True, check=True
    )
    assert completed.stdout.strip() == artifacts.managed_install_name(artifacts.BOOLEAN_MAIN)


def test_ci_runs_real_inference_on_the_managed_models() -> None:
    """CI uses the catalog models users get: no smaller substitute pair, no path seam, no Hub
    download of a model."""
    for path in (".github/workflows/ci.yml", "scripts/run_full_ci_macos.sh"):
        text = (_ROOT / path).read_text()
        assert "Qwen3.5-0.8B" not in text and "resolve_infer_ci_artifacts" not in text
        assert not [name for name in _SEAMS if name in text]
    assert 'CHOWDER_TEST_INFER_MODEL: "1"' in (_ROOT / ".github/workflows/ci.yml").read_text()


def test_checked_in_qwen_checksums_match_the_catalog() -> None:
    manifest = json.loads((_ROOT / "tools/model-provenance/qwen3.5-gguf/manifest.json").read_text())
    runtime = [entry for entry in manifest["artifacts"] if entry["path"].startswith("runtime/")]
    by_name = {Path(entry["path"]).name: entry for entry in runtime}
    for target in (artifacts.INFER_MAIN, artifacts.INFER_PROJECTOR):
        entry = by_name[artifacts.managed_install_name(target)]
        assert entry["sha256"] == artifacts.managed_sha256(target)


def test_seam_resource_is_local_and_blank_means_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "m.gguf"
    model.write_bytes(b"m")
    monkeypatch.setenv("CHOWDER_TEST_INFER_MAIN_FILE", "  ")
    assert artifacts.seam_resource("CHOWDER_TEST_INFER_MAIN_FILE") is None
    monkeypatch.setenv("CHOWDER_TEST_INFER_MAIN_FILE", str(model))
    resolved = artifacts.seam_resource("CHOWDER_TEST_INFER_MAIN_FILE")
    assert isinstance(resolved, ResolvedArtifact) and resolved.path == model


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("packaged release catalog is for Chowder 9.9.9"),
        FileNotFoundError("release-manifest.json 9.9.9"),
        PermissionError("release-manifest.json 9.9.9"),
    ],
)
def test_an_unreadable_catalog_fails_resolution_not_the_boolean_placeholder(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    from chowder.llm.models import boolean

    def broken() -> object:
        raise failure

    def uncached(*_args: object, **_kwargs: object) -> object:
        # The real lookup normalizes catalog failures to ArtifactResolutionError.
        raise ArtifactResolutionError("not in the receipt-committed local cache")

    monkeypatch.setattr(artifacts, "release_catalog", broken)
    monkeypatch.setattr(artifacts, "peek_cached_release_resource", uncached)
    with pytest.raises(ArtifactResolutionError, match=r"9\.9\.9"):
        artifacts.managed_install_name(artifacts.BOOLEAN_MAIN)
    assert boolean._resolve_boolean_gguf(allow_download=False) == Path(artifacts.BOOLEAN_MAIN)
