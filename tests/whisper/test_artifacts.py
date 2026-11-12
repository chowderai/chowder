"""The managed Whisper default resolves only through the release catalog; a caller's model is a
local file."""

from __future__ import annotations

import json
import os
import urllib.error
from pathlib import Path

import pytest
from chowder.runtime.artifact_reference import ResolvedArtifact
from chowder.runtime.model_artifact import verify_artifact_file
from chowder.runtime.release_catalog import release_catalog
from chowder.whisper.artifacts import (
    WHISPER_DEFAULT_MODEL_SPEC,
    WHISPER_DEFAULT_TARGET,
    resolve_default_whisper_model,
    resolve_whisper_model,
)


def _catalog_file():
    item = release_catalog().variant(WHISPER_DEFAULT_TARGET).selected_file()
    return item


def test_exact_whisper_default_resolves_from_release_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "ggml-tiny.en.bin"
    model.write_bytes(b"release")
    captured: dict[str, object] = {}

    def resolve(target_id: str, **kwargs: object) -> ResolvedArtifact:
        captured["target_id"] = target_id
        captured.update(kwargs)
        return ResolvedArtifact.local(model)

    monkeypatch.setattr("chowder.whisper.artifacts.resolve_release_resource", resolve)
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda **_kwargs: pytest.fail("managed default must not reach its origin repository"),
    )

    assert resolve_default_whisper_model() == model
    assert captured["target_id"] == "model.transcription.whisper-tiny-en"
    assert captured["hf_token"] is None


def test_default_whisper_forwards_explicit_token_to_release_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "ggml-tiny.en.bin"
    model.write_bytes(b"release")
    captured: dict[str, object] = {}

    def resolve(target_id: str, **kwargs: object) -> ResolvedArtifact:
        captured["target_id"] = target_id
        captured.update(kwargs)
        return ResolvedArtifact.local(model)

    monkeypatch.setattr("chowder.whisper.artifacts.resolve_release_resource", resolve)

    assert resolve_default_whisper_model(token="explicit-token") == model
    assert captured["hf_token"] == "explicit-token"


def test_the_default_spec_is_its_catalog_target() -> None:
    assert (
        WHISPER_DEFAULT_MODEL_SPEC
        == WHISPER_DEFAULT_TARGET
        == "model.transcription.whisper-tiny-en"
    )
    assert _catalog_file().install_name == "ggml-tiny.en.bin"


def test_a_configured_model_is_a_local_file_and_never_a_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda **_kw: pytest.fail("no Hub download")
    )
    model = tmp_path / "ggml-base.bin"
    model.write_bytes(b"local")
    assert resolve_whisper_model(str(model)) == model.resolve()
    for spelling in ("org/repo/ggml-base.bin", "org/repo", "ggml-base.bin"):
        with pytest.raises(ValueError, match="must be a local ggml file path"):
            resolve_whisper_model(spelling)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_whisper_model(str(tmp_path / "missing.bin"))


def test_checked_in_provenance_matches_the_catalog() -> None:
    root = Path(__file__).parents[2] / "tools" / "model-provenance" / "whisper-tiny-en"
    metadata = json.loads((root / "metadata.json").read_text())
    item = _catalog_file()

    assert (metadata["filename"], metadata["sha256"], metadata["size_bytes"]) == (
        item.install_name,
        item.sha256,
        item.size,
    )
    assert metadata["language"] == "en"
    assert (root / "SHA256SUMS").read_text().strip() == f"{item.sha256}  {item.install_name}"


def test_expected_audio_gate_turns_fixture_fetch_skip_into_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.engine import test_read_audio

    monkeypatch.setenv("CHOWDER_TEST_EXPECT_AUDIO", "1")
    monkeypatch.setattr(test_read_audio, "_DATA_DIR", tmp_path)

    def offline(*_args: object, **_kwargs: object) -> None:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(test_read_audio.urllib.request, "urlretrieve", offline)

    with pytest.raises(RuntimeError, match="requires the JFK speech fixture"):
        test_read_audio._jfk_wav()


def test_expected_audio_gate_cannot_skip_green() -> None:
    """Release CI must fail, rather than skip, when its Whisper capability is missing."""

    if os.environ.get("CHOWDER_TEST_EXPECT_AUDIO") != "1":
        pytest.skip("set CHOWDER_TEST_EXPECT_AUDIO=1 in release CI")

    configured = os.environ.get("CHOWDER_TEST_WHISPER_MODEL")
    assert configured, "CHOWDER_TEST_EXPECT_AUDIO=1 requires CHOWDER_TEST_WHISPER_MODEL"
    model = Path(configured)
    assert model.is_file(), f"configured Whisper test artifact does not exist: {model}"

    from chowder import _native

    assert hasattr(_native, "transcribe"), "the built native extension has no Whisper capability"
    verify_artifact_file(model, _catalog_file().verification, family="managed Whisper")
