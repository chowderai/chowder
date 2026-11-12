"""Unit tests for ``chowder.pdf.model_download``.

No real network hits: the release catalog's resolver is mocked. Every PDF model is a release-catalog
target; nothing reaches a Hugging Face repository.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from chowder.pdf import model_download
from chowder.pdf.model_download import (
    LAYOUT_GRAPH,
    OCR_DETECTOR_MNN,
    OCR_RECOGNIZER_MNN,
    TRIAGE_GRAPH,
    ModelArtifactError,
    ModelArtifactMismatch,
    catalog_sha256,
    ensure_model,
)
from chowder.pdf.stages._lazy_runtime import LazyRuntime
from chowder.runtime.model_artifact import ArtifactMismatch, ArtifactResolutionError
from chowder.runtime.release_catalog import release_catalog


@pytest.fixture(autouse=True)
def _no_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("hf_hub_download", "snapshot_download"):
        monkeypatch.setattr(
            f"huggingface_hub.{name}",
            lambda **_kwargs: pytest.fail("PDF models never reach a Hub repository"),
        )


@pytest.mark.parametrize(
    "target", [LAYOUT_GRAPH, OCR_DETECTOR_MNN, OCR_RECOGNIZER_MNN, TRIAGE_GRAPH]
)
def test_pdf_models_resolve_from_their_release_target(
    target: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model.onnx"
    model.write_bytes(b"release")
    captured: dict[str, object] = {}

    def resolve(target_id: str, **kwargs: object) -> Path:
        captured["target_id"] = target_id
        captured.update(kwargs)
        return model

    monkeypatch.setattr(model_download, "resolve_release_file", resolve)
    assert ensure_model(target) == model
    assert captured["target_id"] == target


def test_a_mismatched_layout_or_ocr_group_fails_before_any_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def incompatible(*targets: str) -> str:
        raise ArtifactResolutionError(f"{targets} are not one compatibility group")

    monkeypatch.setattr(model_download, "validate_release_compatibility", incompatible)
    monkeypatch.setattr(
        model_download, "resolve_release_file", lambda *_a, **_k: pytest.fail("fetched")
    )
    with pytest.raises(ModelArtifactError, match="compatibility group"):
        ensure_model(LAYOUT_GRAPH)


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (ArtifactMismatch("bytes differ"), ModelArtifactMismatch),
        (ArtifactResolutionError("source unavailable"), ModelArtifactError),
    ],
)
def test_resolution_failures_are_typed_systemic_errors(
    failure: ArtifactResolutionError, expected: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object, **_kwargs: object) -> Path:
        raise failure

    monkeypatch.setattr(model_download, "resolve_release_file", fail)
    with pytest.raises(expected) as raised:
        ensure_model(TRIAGE_GRAPH)
    assert type(raised.value) is expected
    with pytest.raises(expected):
        model_download.ensure_tatr_weights()


def test_tatr_resolves_one_install_group_and_returns_its_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = tmp_path / "tatr_structure_v1_1_all.onnx"
    graph.write_bytes(b"release graph")
    resolved: dict[str, object] = {}

    def resolve(target_id: str, **kwargs: object) -> Path:
        resolved["target_id"] = target_id
        resolved.update(kwargs)
        return graph

    monkeypatch.setattr(model_download, "resolve_release_file", resolve)
    assert model_download.ensure_tatr_weights() == graph
    assert (resolved["target_id"], resolved["role"]) == ("document.table.tatr", "graph")


def test_catalog_hashes_select_one_file_by_role() -> None:
    files = release_catalog().variant("document.table.tatr").files
    by_role = {item.role: item.sha256 for item in files}
    for role in ("graph", "external-data", "metadata"):
        assert catalog_sha256("document.table.tatr", role) == by_role[role]
    with pytest.raises(ValueError, match="no single file"):
        catalog_sha256("document.table.tatr")
    triage = release_catalog().variant(TRIAGE_GRAPH).selected_file()
    assert catalog_sha256(TRIAGE_GRAPH) == triage.sha256


def test_lazy_runtime_latches_a_systemic_artifact_failure() -> None:
    runtime = LazyRuntime[str]("test graph")
    calls = 0

    def fail() -> str:
        nonlocal calls
        calls += 1
        raise OSError("network unavailable")

    for _ in range(2):
        with pytest.raises(ModelArtifactError, match="network unavailable"):
            runtime.get(fail)

    assert calls == 1


def test_lazy_runtime_latch_does_not_pin_its_callers_frames() -> None:
    import gc
    import weakref

    class Carrier:
        pass

    runtime = LazyRuntime[str]("test graph")

    def fail() -> str:
        raise OSError("network unavailable")

    def page() -> weakref.ref[Carrier]:
        carrier = Carrier()
        with pytest.raises(ModelArtifactError):
            runtime.get(fail)
        return weakref.ref(carrier)

    first, second = page(), page()
    gc.collect()
    assert first() is None and second() is None
