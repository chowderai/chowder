"""Packaging gates must reject corrupt, non-relocatable, or mismatched bundles."""

import json
from pathlib import Path

import pytest
from chowder.whisper import media_runtime as runtime


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    target = tmp_path / "bundle"
    target.mkdir()
    library = target / runtime.library_name(runtime.host_variant())
    library.write_bytes(b"unit-test-not-executable")
    manifest = dict(
        schema_version=1,
        abi=runtime.ABI,
        variant=runtime.host_variant(),
        upstream_revision=runtime.REVISION,
        patch_sha256=runtime.PATCH_SHA256,
        release_catalog_sha256=runtime.CATALOG_SHA256,
        files={library.name: dict(size=library.stat().st_size, sha256=runtime.digest(library))},
    )
    (target / "manifest.json").write_text(json.dumps(manifest))
    return target


def test_verified_environment_is_process_scoped(bundle: Path, monkeypatch):
    monkeypatch.setenv("CHOWDER_WHISPER_RUNTIME_DIR", "parent-runtime")
    monkeypatch.setenv("CHOWDER_TEST_CHILD_ENV", "preserved")
    env = runtime.environment(bundle)
    assert env["CHOWDER_TEST_CHILD_ENV"] == "preserved"
    assert env["CHOWDER_WHISPER_RUNTIME_DIR"] == str(bundle.resolve())
    import os

    assert os.environ["CHOWDER_WHISPER_RUNTIME_DIR"] == "parent-runtime"


def test_build_inputs_are_pinned_independently_of_release_inventory(tmp_path):
    import shutil

    root = Path(__file__).resolve().parents[2]
    original = runtime.input_catalog(root)
    copied = tmp_path / "vendor/whisper-cpp/ggml-inputs.json"
    copied.parent.mkdir(parents=True)
    shutil.copyfile(original, copied)
    # No release-manifest.json is needed to identify the exact GGML build inputs.
    assert runtime.input_catalog(tmp_path) == copied
    copied.write_text(copied.read_text() + " ")
    with pytest.raises(ValueError, match="GGML input catalog"):
        runtime.input_catalog(tmp_path)


def test_managed_catalog_requires_continuation_and_preserves_pinned_ggml():
    from chowder.runtime.release_catalog import release_catalog

    root = Path(__file__).resolve().parents[2]
    inputs = json.loads(runtime.input_catalog(root).read_text())
    variants = inputs["targets"]["runtime.whisper-cpp"]["variants"]
    for original in variants:
        managed = release_catalog().variant("runtime.whisper-cpp", original["id"])
        assert managed.metadata["media_window_abi"] == runtime.ABI
        assert managed.metadata["upstream_revision"] == runtime.REVISION
        assert managed.metadata["patch_sha256"] == runtime.PATCH_SHA256
        assert managed.metadata["input_catalog_sha256"] == runtime.CATALOG_SHA256
        dependencies = {item.install_name: item for item in managed.files}
        for item in original["files"]:
            assert dependencies[item["install_name"]].sha256 == item["sha256"]
            assert dependencies[item["install_name"]].size == item["size"]


@pytest.mark.parametrize("mutation", ["corrupt", "missing", "extra", "symlink", "manifest-link"])
def test_inventory_rejects_unsafe_or_changed_files(bundle: Path, mutation: str):
    library = bundle / runtime.library_name(runtime.host_variant())
    if mutation == "corrupt":
        library.write_bytes(b"corrupt")
    elif mutation == "missing":
        library.unlink()
    elif mutation == "extra":
        (bundle / "injected.so").write_bytes(b"extra")
    else:
        path = library if mutation == "symlink" else bundle / "manifest.json"
        moved = bundle.parent / path.name
        path.rename(moved)
        path.symlink_to(moved)
    with pytest.raises(ValueError):
        runtime.verify(bundle)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("abi", 2),
        ("schema_version", 2),
        ("upstream_revision", "other"),
        ("patch_sha256", "other"),
        ("release_catalog_sha256", "other"),
        ("variant", "unsupported"),
    ],
)
def test_manifest_pins_are_required(bundle: Path, field: str, value):
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        runtime.verify(bundle)


def test_wrong_host_rejected(bundle: Path, monkeypatch):
    monkeypatch.setattr(runtime, "host_variant", lambda: "not-the-bundle-host")
    with pytest.raises(ValueError, match="another platform"):
        runtime.verify(bundle)


def test_managed_dependencies_are_content_verified(tmp_path: Path):
    lib = tmp_path / "libggml-test.so"
    lib.write_bytes(b"verified input")
    entry = dict(install_name=lib.name, size=lib.stat().st_size, sha256=runtime.digest(lib))
    catalog = tmp_path / "catalog.json"
    catalog.write_text(
        json.dumps(
            dict(
                targets={
                    "runtime.whisper-cpp": dict(
                        variants=[
                            dict(
                                id="test", metadata=dict(whisper_cpp_version="1.8.3"), files=[entry]
                            )
                        ]
                    )
                }
            )
        )
    )
    assert runtime.load_inputs(catalog, tmp_path, "test") == [entry]
    lib.write_bytes(b"untrusted data")
    with pytest.raises(ValueError):
        runtime.load_inputs(catalog, tmp_path, "test")


def test_build_rejects_modified_patch_before_build(tmp_path: Path):
    scripts = tmp_path / "vendor/whisper-cpp/patches"
    scripts.mkdir(parents=True)
    (scripts / "media-window-v1.patch").write_bytes(b"changed patch")
    with pytest.raises(ValueError, match="reviewed pin"):
        runtime.build(tmp_path, tmp_path / "output", tmp_path)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("variant", ["macos-arm64", "linux-x86_64"])
def test_link_audit_rejects_build_paths(tmp_path, monkeypatch, variant):
    (tmp_path / "libtest.so").write_bytes(b"test")
    output = (
        "libtest:\n\t/private/tmp/build/libggml.dylib (compatibility version 0.0.0)\n"
        if variant == "macos-arm64"
        else " 0x (RUNPATH) Library runpath: [/tmp/build]\n"
    )
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *a, **kw: output)
    with pytest.raises(ValueError, match="non-relocatable"):
        runtime.audit_links(tmp_path, variant)


def test_bundle_can_be_relocated(bundle, tmp_path):
    import shutil

    relocated = tmp_path / "elsewhere"
    shutil.copytree(bundle, relocated)
    assert runtime.verify(relocated) == runtime.verify(bundle)
    assert runtime.environment(relocated)["CHOWDER_WHISPER_RUNTIME_DIR"] == str(relocated)
