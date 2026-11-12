"""Artifact names follow declared origin and work scope across the real progress lifecycle."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest
from chowder._progress import announce_download, announce_load, announce_verification
from chowder._progress._renderers import LineRenderer
from chowder.runtime import release_catalog as release
from chowder.runtime.artifact_progress import ArtifactProgress
from chowder.runtime.artifact_reference import (
    ExternalArtifactReference,
    LocalArtifactReference,
    ReleaseArtifactReference,
    artifact_group,
)

from tests._progress_stubs import recording_reporter


def test_plain_string_artifact_actions_share_one_formatter() -> None:
    reporter, events = recording_reporter()
    with announce_download(reporter, "runtime", total=1) as advance:
        assert advance is not None
        advance(1)
    with announce_verification(reporter, "runtime", total=1) as advance:
        advance(1)
    with announce_load(reporter, "runtime"):
        pass

    starts = [event.label for event in events if event.event == "started" and event.kind != "query"]
    assert starts == ["Download runtime", "Verify runtime", "Load runtime"]


@pytest.mark.parametrize(
    "reference, name, scope",
    [
        (
            ReleaseArtifactReference("1", "document.layout.graph", install_name="model.onnx"),
            "document.layout.graph/model.onnx",
            "file",
        ),
        (
            ReleaseArtifactReference("1", "runtime.llama-server", "linux-x86_64"),
            "runtime.llama-server[linux-x86_64]",
            "group",
        ),
        (
            ReleaseArtifactReference("1", "model.test", install_name="weights/model.onnx"),
            "model.test/weights/model.onnx",
            "file",
        ),
    ],
)
def test_resource_name_survives_download_verification_and_load(
    tmp_path,
    reference,
    name,
    scope,
) -> None:
    path = tmp_path / "opaque-cache-key"
    path.write_bytes(b"payload")
    reporter, events = recording_reporter()
    progress = ArtifactProgress(reporter, "infer")
    with progress.downloading(reference, 7) as advance:
        advance(7)
    with progress.verifying(reference, path) as advance:
        advance(7)
    with announce_load(reporter, reference, route="infer"):
        pass
    reporter.close()
    phases = [event for event in events if event.event == "started" and event.kind != "query"]
    assert [event.label for event in phases] == [
        f"Download {name}",
        f"Verify {name}",
        f"Load {name}",
    ]
    assert {event.metrics["artifact_key"] for event in phases} == {reference.progress_key()}
    assert {event.metrics["artifact_name"] for event in phases} == {name}
    assert {event.metrics["artifact_scope"] for event in phases} == {scope}


def test_private_coordinates_disambiguate_without_leaking_paths_or_revisions(tmp_path) -> None:
    first = LocalArtifactReference.from_path(tmp_path / "a" / "model.bin")
    second = LocalArtifactReference.from_path(tmp_path / "b" / "model.bin")
    assert first.canonical_name() == second.canonical_name() == "model.bin"
    assert first.progress_key() != second.progress_key()
    assert str(tmp_path) not in json.dumps(first.metrics())
    pinned = ReleaseArtifactReference("1", "model.test", install_name="model.bin")
    revised = replace(pinned, version="2")
    assert pinned.canonical_name() == revised.canonical_name()
    assert pinned.progress_key() != revised.progress_key()


def test_signed_url_and_terminal_controls_never_reach_artifact_metadata() -> None:
    url = "https://user:secret@example.com/files/model.bin?token=secret#fragment"
    reference = ExternalArtifactReference.from_source(url, "dir/model\x1b.bin")
    reporter, events = recording_reporter()
    with ArtifactProgress(reporter, "infer\nroute").downloading(
        reference, 1, source=url
    ) as advance:
        advance(1)
    reporter.close()
    phase = next(event for event in events if event.kind == "download")
    serialized = json.dumps(dict(phase.metrics)) + phase.label
    assert "secret" not in serialized and "user" not in serialized and "token=" not in serialized
    assert "\x1b" not in serialized and "\n" not in phase.label
    assert phase.metrics["artifact_source"] == "https://example.com/files/model.bin"


@pytest.mark.parametrize(
    "source",
    [
        "/srv/customers/private-project/artifacts",
        "file:///srv/customers/private-project/artifacts",
        "file://localhost/srv/customers/private-project/artifacts",
        "./private-project/artifacts",
        "../private-project/artifacts",
        "~/private-project/artifacts",
        "private-project/artifacts",
        r"C:\mirrors\private-project\artifacts",
        "C:/mirrors/private-project/artifacts",
    ],
)
def test_local_mirror_progress_hides_directories_without_changing_resource_identity(source) -> None:
    reference = ReleaseArtifactReference("1", "model.test", install_name="model.gguf")
    reporter, events = recording_reporter()
    with ArtifactProgress(reporter, "infer").downloading(reference, 1, source=source) as advance:
        advance(1)
    reporter.close()

    downloads = [event for event in events if event.kind == "download"]
    assert downloads
    for event in downloads:
        assert event.label == "Download model.test/model.gguf"
        assert event.metrics["artifact_key"] == reference.progress_key()
        assert event.metrics["artifact_source"] == "local mirror"
        assert "private-project" not in LineRenderer._json(event)
        assert "private-project" not in LineRenderer._plain(event)


def test_ipv6_source_retains_remote_transport_label() -> None:
    reference = ReleaseArtifactReference("1", "model.test", install_name="model.gguf")
    reporter, events = recording_reporter()
    with ArtifactProgress(reporter, "infer").downloading(
        reference, 1, source="https://[::1]/artifacts"
    ) as advance:
        advance(1)
    reporter.close()

    download = next(event for event in events if event.kind == "download")
    assert download.metrics["artifact_source"] == "https://[::1]/artifacts"


def test_bundle_transfer_and_member_verification_keep_scope_and_mirror_independence(
    tmp_path,
    monkeypatch,
) -> None:
    payloads = {"model.onnx": b"graph", "LICENSE": b"license"}
    files = [
        release.ReleaseFile(
            f"objects/{name}",
            name,
            "graph" if name.endswith("onnx") else "license",
            hashlib.sha256(payload).hexdigest(),
            len(payload),
            False,
        )
        for name, payload in payloads.items()
    ]
    variant = release.ReleaseVariant("default", {}, {}, tuple(files))
    target = release.ReleaseTarget("document.test", "model", None, (variant,))
    catalog = release.ReleaseCatalog(2, "1", {target.id: target})
    monkeypatch.setattr(release, "release_catalog", lambda: catalog)
    source_calls = []

    class Source:
        def __init__(self, location):
            self.location = location

        def download_many(self, pairs, *, advance, cancel_check):
            source_calls.append(self.location)
            for _, path in pairs:
                payload = payloads[path.name]
                path.write_bytes(payload)
                if advance is not None:
                    advance(len(payload))

    observations = []
    for index, location in enumerate(("memory://one", "memory://two")):
        monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / str(index) / "models"))
        source = Source(location)
        monkeypatch.setattr(
            release, "configured_artifact_source", lambda selected=source, **kwargs: selected
        )
        reporter, events = recording_reporter()
        progress = ArtifactProgress(reporter, "read_documents")
        resource = release.resolve_release_resource(target.id, role="graph", progress=progress)
        assert resource.reference.canonical_name() == "document.test/model.onnx"
        assert (
            release.resolve_release_file(target.id, role="graph", progress=progress)
            == resource.path
        )
        with monkeypatch.context() as receipt_only:
            receipt_only.setattr(
                release,
                "verify_artifact_file",
                lambda *args, **kwargs: pytest.fail("a receipt-only peek must not hash artifacts"),
            )
            receipt_only.setattr(
                release,
                "configured_artifact_source",
                lambda **kwargs: pytest.fail("a receipt-only peek must not construct a source"),
            )
            assert release.peek_cached_release_resource(target.id, role="graph") == resource
        reporter.close()
        starts = [event for event in events if event.event == "started" and event.kind != "query"]
        assert [event.label for event in starts] == [
            "Download document.test",
            "Verify document.test/model.onnx",
            "Verify document.test/LICENSE",
        ]
        assert starts[0].total == sum(map(len, payloads.values()))
        assert starts[0].metrics["artifact_scope"] == "group"
        assert starts[1].metrics["artifact_scope"] == "file"
        assert starts[0].metrics["artifact_source"] == location
        observations.append([event.metrics["artifact_key"] for event in starts])
    assert source_calls == ["memory://one", "memory://two"]
    assert observations[0] == observations[1]


def test_managed_factories_retain_actual_main_and_projector_without_changing_spec_identity(
    tmp_path,
    monkeypatch,
) -> None:
    from chowder.llm.models import artifacts, infer
    from chowder.runtime.artifact_reference import ReleaseArtifactReference, ResolvedArtifact
    from chowder.runtime.release_catalog import release_catalog

    # Exercise factory reference propagation separately from provider mechanics.
    selected = []

    def resolve(target_id, **_kwargs):
        selected.append(target_id)
        path = tmp_path / artifacts.managed_install_name(target_id)
        path.touch()
        return ResolvedArtifact(
            path, ReleaseArtifactReference(release_catalog().chowder_version, target_id, "default")
        )

    monkeypatch.setattr(artifacts, "managed_resource", resolve)
    for variable in ("CHOWDER_TEST_INFER_MAIN_FILE", "CHOWDER_TEST_INFER_MMPROJ_FILE"):
        monkeypatch.delenv(variable, raising=False)
    text = infer.infer_model()
    assert selected == [artifacts.INFER_MAIN]
    selected.clear()
    vision = infer.infer_model(vision=True)
    refs = vision.artifact_references
    assert len(refs) == 2
    assert refs[0] == text.artifact_references[0]
    assert refs[1] == ReleaseArtifactReference(
        release_catalog().chowder_version, artifacts.INFER_PROJECTOR, "default"
    )
    assert artifact_group(refs).canonical_name() == " + ".join(ref.canonical_name() for ref in refs)
    assert vision == replace(vision, artifact_references=())
    assert vision.runtime_identity == text.runtime_identity
