"""Immutable model origins share release verification, cache, and mirror contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from chowder._cancel import QueryCancelledError
from chowder.runtime import release_catalog as release
from chowder.runtime.artifact_source import artifact_source
from chowder.runtime.model_artifact import ArtifactResolutionError

_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_MODEL_ROOT = f"hf://chowderai/Bitsy-3.3B@{_COMMIT}"
_PAYLOAD = b"test model weights"


def _document() -> dict:
    digest = hashlib.sha256(_PAYLOAD).hexdigest()
    return {
        "format_version": 3,
        "chowder_version": "0.0.1",
        "targets": {
            "model.test": {
                "kind": "model",
                "variants": [
                    {
                        "id": "default",
                        "selectors": {},
                        "metadata": {},
                        "files": [
                            {
                                "path": f"artifacts/models/test/sha256/{digest}/model.gguf",
                                "install_name": "model.gguf",
                                "role": "model",
                                "sha256": digest,
                                "size": len(_PAYLOAD),
                                "executable": False,
                                "source": {
                                    "type": "hf_model",
                                    "repo_id": "chowderai/Bitsy-3.3B",
                                    "revision": _COMMIT,
                                    "filename": "gguf/Bitsy.gguf",
                                },
                            }
                        ],
                    }
                ],
            },
        },
    }


def _file(document: dict) -> dict:
    return document["targets"]["model.test"]["variants"][0]["files"][0]


def _catalog() -> release.ReleaseCatalog:
    return release.parse_release_catalog(json.dumps(_document()))


@pytest.mark.parametrize(
    "source",
    [
        None,
        {},
        {"type": "unknown"},
        {"type": "bucket", "repo_id": "ignored"},
        {"type": "hf_model"},
    ],
)
def test_v3_requires_a_known_complete_source(source: object) -> None:
    document = _document()
    _file(document)["source"] = source
    with pytest.raises(ValueError):
        release.parse_release_catalog(json.dumps(document))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("revision", "main"),
        ("revision", "0123456"),
        ("repo_id", "https://example.com/model"),
        ("repo_id", "buckets/model"),
        ("repo_id", "model"),
        ("repo_id", "owner/model@main"),
        ("filename", "../weights.gguf"),
        ("filename", "/weights.gguf"),
        ("filename", "weights.gguf?token=secret"),
        ("filename", "a%2fb.gguf"),
    ],
)
def test_model_source_rejects_mutable_or_unsafe_coordinates(field: str, value: str) -> None:
    document = _document()
    _file(document)["source"][field] = value
    with pytest.raises(ValueError):
        release.parse_release_catalog(json.dumps(document))


def test_v2_cannot_hide_a_model_source() -> None:
    document = _document()
    document["format_version"] = 2
    with pytest.raises(ValueError, match="v2 cannot declare"):
        release.parse_release_catalog(json.dumps(document))
    del _file(document)["source"]
    catalog = release.parse_release_catalog(json.dumps(document))
    assert isinstance(catalog.variant("model.test").files[0].source, release.BucketFileSource)


def test_one_origin_cannot_declare_conflicting_bytes() -> None:
    document = _document()
    other = json.loads(json.dumps(_file(document)))
    other["install_name"] = "other.gguf"
    other["path"] = other["path"].replace("model.gguf", "other.gguf")
    other["size"] += 1
    document["targets"]["model.test"]["variants"][0]["files"].append(other)
    with pytest.raises(ValueError, match="source has conflicting"):
        release.parse_release_catalog(json.dumps(document))


class _Source:
    def __init__(self, location: str, payload: bytes = _PAYLOAD) -> None:
        self.location = location
        self.payload = payload
        self.downloads: list[str] = []
        self.cancel = False

    def download_many(self, files: list[tuple[str, Path]], **kwargs: object) -> None:
        if self.cancel:
            raise QueryCancelledError("cancelled")
        for path, destination in files:
            self.downloads.append(path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(self.payload)
            if kwargs.get("advance"):
                kwargs["advance"](len(self.payload))


@pytest.mark.parametrize("mirror", [False, True])
def test_model_resolution_verifies_caches_and_respects_complete_mirrors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mirror: bool,
) -> None:
    catalog = _catalog()
    bucket = _Source("memory://mirror")
    model = _Source(_MODEL_ROOT)
    origins: list[str] = []

    def factory(location: str, **kwargs: object) -> _Source:
        assert not mirror, "explicit mirrors must not contact upstream"
        assert kwargs["hf_token"] == "test-token"
        origins.append(location)
        return model

    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("CHOWDER_ARTIFACT_SOURCE", raising=False)
    if mirror:
        monkeypatch.setenv("CHOWDER_ARTIFACT_SOURCE", bucket.location)
    monkeypatch.setattr(release, "release_catalog", lambda: catalog)
    monkeypatch.setattr(release, "configured_artifact_source", lambda **_: bucket)
    monkeypatch.setattr(release, "artifact_source", factory)
    installed = release.resolve_release_file("model.test", hf_token="test-token")
    assert installed.read_bytes() == _PAYLOAD
    assert bucket.downloads == ([catalog.variant("model.test").files[0].path] if mirror else [])
    assert model.downloads == ([] if mirror else ["gguf/Bitsy.gguf"])
    assert origins == ([] if mirror else [_MODEL_ROOT])

    monkeypatch.setattr(
        release, "configured_artifact_source", lambda **_: pytest.fail("cache must be offline")
    )
    assert release.resolve_release_file("model.test") == installed


@pytest.mark.parametrize("failure", ["hash", "size", "cancel", "missing"])
def test_model_failure_never_commits_an_install_and_can_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    catalog = _catalog()
    bucket = _Source("memory://bucket")
    model = _Source(_MODEL_ROOT)
    if failure == "hash":
        model.payload = b"x" * len(_PAYLOAD)
    if failure == "size":
        model.payload = b"truncated"
    model.cancel = failure == "cancel"

    def factory(*_args: object, **_kwargs: object) -> _Source:
        if failure == "missing":
            raise FileNotFoundError("missing model")
        return model

    monkeypatch.delenv("CHOWDER_ARTIFACT_SOURCE", raising=False)
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(release, "release_catalog", lambda: catalog)
    monkeypatch.setattr(release, "configured_artifact_source", lambda **_: bucket)
    monkeypatch.setattr(release, "artifact_source", factory)
    with pytest.raises(QueryCancelledError if failure == "cancel" else ArtifactResolutionError):
        release.resolve_release_file("model.test")
    assert not list(tmp_path.rglob(".chowder-install.json"))
    assert not list(tmp_path.rglob("model.gguf"))
    assert not bucket.downloads, "model errors must not silently fall back to the bucket"
    model.payload, model.cancel = _PAYLOAD, False
    monkeypatch.setattr(release, "artifact_source", lambda *_a, **_kw: model)
    assert release.resolve_release_file("model.test").read_bytes() == _PAYLOAD


def test_mixed_bundle_routes_each_file_and_keeps_aggregate_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_file = _catalog().variant("model.test").files[0]
    from dataclasses import replace

    bucket_file = replace(model_file, source=release.BucketFileSource(), install_name="license.txt")
    bucket, model = _Source("memory://bucket"), _Source(_MODEL_ROOT)
    monkeypatch.setattr(release, "artifact_source", lambda *_a, **_kw: model)
    updates: list[int] = []
    release.download_release_files(
        [(model_file, tmp_path / "model"), (bucket_file, tmp_path / "license")],
        source=bucket,
        advance=updates.append,
    )
    assert model.downloads == ["gguf/Bitsy.gguf"]
    assert bucket.downloads == [bucket_file.path]
    assert sum(updates) == 2 * len(_PAYLOAD)


def test_model_transport_uses_pinned_hub_path_and_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real provider adapter with the Hub filesystem boundary replaced."""
    import fsspec

    class Filesystem:
        def get_file(self, path: str, destination: str, *, callback: object) -> None:
            assert path == f"chowderai/Bitsy-3.3B@{_COMMIT}/gguf/Bitsy.gguf"
            callback.set_size(len(_PAYLOAD))
            Path(destination).write_bytes(_PAYLOAD)
            callback.relative_update(len(_PAYLOAD))

    monkeypatch.setattr(
        fsspec.core,
        "url_to_fs",
        lambda location, **kwargs: (Filesystem(), location.removeprefix("hf://")),
    )
    source = artifact_source(_MODEL_ROOT, hf_token=False)
    updates: list[int] = []
    source.download_many([("gguf/Bitsy.gguf", tmp_path / "model")], advance=updates.append)
    assert (tmp_path / "model").read_bytes() == _PAYLOAD
    assert sum(updates) == len(_PAYLOAD)


def test_one_semantic_path_cannot_hide_multiple_sources() -> None:
    document = _document()
    other = json.loads(json.dumps(_file(document)))
    other["source"] = {"type": "bucket"}
    # Another variant can reuse a semantic file, but must agree on its declared origin.
    variant = document["targets"]["model.test"]["variants"][0]
    document["targets"]["model.test"]["variants"].append(dict(variant, id="other", files=[other]))
    with pytest.raises(ValueError, match="path has conflicting sources"):
        release.parse_release_catalog(json.dumps(document))


def test_missing_mirror_file_does_not_reach_upstream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHOWDER_ARTIFACT_SOURCE", str(tmp_path / "empty-mirror"))
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "cache" / "models"))
    monkeypatch.setattr(release, "release_catalog", _catalog)
    real_factory = release.artifact_source

    def local_only(location: str, **kwargs: object) -> object:
        assert not location.startswith("hf://"), "missing mirrors cannot contact the Hub"
        return real_factory(location, **kwargs)

    monkeypatch.setattr(release, "artifact_source", local_only)
    with pytest.raises(ArtifactResolutionError, match=r"model\.test"):
        release.resolve_release_file("model.test")


def test_bitsy_repo_cold_download_and_offline_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in live gate: download the 2.55 GB Bitsy GGUF from its catalog-pinned model repo."""
    import os

    if os.environ.get("CHOWDER_TEST_BITSY_REPO_DOWNLOAD") != "1":
        pytest.skip("set CHOWDER_TEST_BITSY_REPO_DOWNLOAD=1 for a fresh 2.55 GB repo download")

    from chowder.llm.gguf_meta import read_classifier_contract
    from chowder.runtime.artifact_source._hf_bucket import HfBucketArtifactSource

    item = release.release_catalog().variant("model.boolean.main").files[0]
    assert isinstance(item.source, release.HfModelFileSource)
    expected_root = f"hf://{item.source.repo_id}@{item.source.revision}"
    origins: list[str] = []
    real_factory = release.artifact_source

    def record_origin(location: str, **kwargs: object) -> object:
        origins.append(location)
        return real_factory(location, **kwargs)

    def reject_bucket(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Bitsy must download from the model repo, never the bucket")

    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("CHOWDER_ARTIFACT_SOURCE", raising=False)
    monkeypatch.setattr(release, "artifact_source", record_origin)
    monkeypatch.setattr(HfBucketArtifactSource, "download_many", reject_bucket)
    installed = release.resolve_release_file("model.boolean.main")
    assert installed.stat().st_size == item.size
    assert origins == [release.DEFAULT_ARTIFACT_SOURCE, expected_root]
    assert (installed.parent / ".chowder-install.json").is_file()
    with installed.open("rb") as stream:
        assert read_classifier_contract(stream) is not None

    monkeypatch.setattr(
        release, "artifact_source", lambda *_a, **_kw: pytest.fail("warm cache must be offline")
    )
    assert release.resolve_release_file("model.boolean.main") == installed


def test_glancelot_repo_cold_download_native_inference_and_offline_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in live gate: native triage consumes the pinned Glancelot graph and runtime config."""
    import math
    import os

    if os.environ.get("CHOWDER_TEST_GLANCELOT_REPO_DOWNLOAD") != "1":
        pytest.skip(
            "set CHOWDER_TEST_GLANCELOT_REPO_DOWNLOAD=1 for a fresh Glancelot repo download"
        )

    from chowder import OnnxRuntimeConfig
    from chowder.pdf.stages.triage import TriageStage
    from chowder.runtime.artifact_source import FsspecArtifactSource
    from chowder.runtime.artifact_source._hf_bucket import HfBucketArtifactSource
    from PIL import Image, ImageDraw

    files = [
        release.release_catalog().variant(target).files[0]
        for target in ("document.triage.graph", "document.triage.threshold")
    ]
    assert all(isinstance(item.source, release.HfModelFileSource) for item in files)
    expected_root = files[0].download_coordinates(release.DEFAULT_ARTIFACT_SOURCE)[0]
    requested: list[tuple[str, str]] = []
    real_download = FsspecArtifactSource.download

    def record_download(self: object, path: str, destination: Path, **kwargs: object) -> None:
        requested.append((self.location, path))
        real_download(self, path, destination, **kwargs)

    def reject_bucket(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Glancelot must download from its model repo, never the bucket")

    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("CHOWDER_ARTIFACT_SOURCE", raising=False)
    monkeypatch.setattr(FsspecArtifactSource, "download", record_download)
    monkeypatch.setattr(HfBucketArtifactSource, "download_many", reject_bucket)
    runtime = OnnxRuntimeConfig(providers=("CPUExecutionProvider",))
    stage = TriageStage(onnx_runtime=runtime)
    assert requested == [
        (expected_root, "triage_fp32.onnx"),
        (expected_root, "config.json"),
    ]
    assert stage._threshold == 0.20900137722492218
    config_path = release.resolve_release_file("document.triage.threshold")
    config = json.loads(config_path.read_text())
    assert config_path.name == "config.json"
    assert config["tau"] == stage._threshold
    assert config["routing_head_index"] == 8
    assert config["onnx_file"] == Path(stage._model_path).name

    thumbnail = Image.new("RGB", (224, 224), "white")
    draw = ImageDraw.Draw(thumbnail)
    for row in range(12):
        draw.text((12, 10 + row * 15), "Sample PDF page text", fill="black")
    scores = stage._infer_batch([thumbnail.tobytes(), thumbnail.tobytes()])
    assert len(scores) == 2
    assert all(math.isfinite(score) and 0 <= score <= 1 for score in scores)
    assert requested == [(expected_root, "triage_fp32.onnx"), (expected_root, "config.json")]

    monkeypatch.setattr(
        release, "artifact_source", lambda *_a, **_kw: pytest.fail("warm cache must be offline")
    )
    warm_stage = TriageStage(onnx_runtime=runtime)
    assert warm_stage._model_path == stage._model_path
    assert warm_stage._threshold == stage._threshold
    assert warm_stage._infer_batch([thumbnail.tobytes()]) == pytest.approx([scores[0]], abs=1e-6)
