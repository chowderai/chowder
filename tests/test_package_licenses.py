from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts.check_package_licenses import check_artifact


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "source"
    (root / "vendor/component").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        '[project]\nlicense-files = ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.txt", '
        '"vendor/component/NOTICE.txt"]\n'
    )
    (root / "LICENSE").write_text("Company copyright and license\n")
    (root / "NOTICE").write_text("Chowder attribution\n")
    (root / "THIRD_PARTY_NOTICES.txt").write_text(
        "Upstream license\nMPL source availability: sources/component.crate\n"
    )
    (root / "vendor/component/NOTICE.txt").write_text("Upstream attribution\n")
    return root


def artifact(source: Path, kind: str, defect: str = "") -> Path:
    files = {
        p: (source / p).read_bytes()
        for p in ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.txt", "vendor/component/NOTICE.txt"]
    }
    metadata = "Metadata-Version: 2.4\nName: chowder\nVersion: 0.0.1\n" + "".join(
        f"License-File: {p}\n" for p in files if defect != "metadata" or p != "NOTICE"
    )
    if defect == "missing-third-party":
        del files["THIRD_PARTY_NOTICES.txt"]
    elif defect == "source-notice":
        files["THIRD_PARTY_NOTICES.txt"] = b"Upstream license\n"
    elif defect == "missing":
        del files["NOTICE"]
    elif defect == "changed":
        files["vendor/component/NOTICE.txt"] = b"Removed upstream attribution\n"
    if kind == "wheel":
        path = source.parent / "chowder-0.0.1-cp312-abi3-macosx_11_0_arm64.whl"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("chowder-0.0.1.dist-info/METADATA", metadata)
            for name, data in files.items():
                archive.writestr("chowder-0.0.1.dist-info/licenses/" + name, data)
    else:
        path = source.parent / "chowder-0.0.1.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for name, data in {**files, "PKG-INFO": metadata.encode()}.items():
                info = tarfile.TarInfo("chowder-0.0.1/" + name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
def test_declared_licenses_ship_unchanged(source: Path, kind: str):
    assert check_artifact(artifact(source, kind), source) == []


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("missing", "missing license/notice"),
        ("missing-third-party", "missing license/notice"),
        ("source-notice", "bytes differ"),
        ("changed", "bytes differ"),
        ("metadata", "License-File"),
    ],
)
def test_missing_or_altered_notices_fail(source: Path, kind: str, defect: str, message: str):
    assert any(message in e for e in check_artifact(artifact(source, kind, defect), source))


@pytest.mark.parametrize(
    "changed",
    [
        "Cargo.toml",
        "Cargo.lock",
        "about.toml",
        "THIRD_PARTY_NOTICES.txt",
        "vendor/rust-licenses/native-reviewed.json",
        "vendor/rust-licenses/source-notices.txt",
        "pyproject.toml",
    ],
)
def test_offline_source_check_rejects_stale_notices(tmp_path: Path, changed: str):
    import hashlib
    import json

    from scripts.check_package_licenses import check_source_notices

    names = [
        "Cargo.toml",
        "Cargo.lock",
        "about.toml",
        "vendor/rust-licenses/reviewed.json",
        "vendor/rust-licenses/native-reviewed.json",
        "vendor/rust-licenses/source-notices.txt",
        "pyproject.toml",
        "scripts/generate_rust_licenses.py",
    ]
    for name in [*names, "THIRD_PARTY_NOTICES.txt"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"reviewed contents\n")
    sha = hashlib.sha256(b"reviewed contents\n").hexdigest()
    manifest = {
        "schema_version": 2,
        "source_inputs": dict.fromkeys(names, sha),
        "bundle_sha256": sha,
    }
    (tmp_path / "vendor/rust-licenses/manifest.json").write_text(json.dumps(manifest))
    assert check_source_notices(tmp_path) == []
    (tmp_path / changed).write_bytes(b"changed without regenerating notices\n")
    assert any(changed in error for error in check_source_notices(tmp_path))


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
@pytest.mark.parametrize("defect", ["", "missing", "changed"])
def test_covered_source_archive_is_verified(source: Path, kind: str, defect: str):
    import json

    path = source / "python/chowder/sources/component.crate"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"exact registry source archive")
    manifest = source / "vendor/rust-licenses/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "source_bundles": [
                    {
                        "path": "python/chowder/sources/component.crate",
                        "wheel_path": "chowder/sources/component.crate",
                    }
                ]
            }
        )
    )
    package = artifact(source, kind)
    if defect != "missing":
        content = path.read_bytes() if not defect else b"modified archive"
        if kind == "wheel":
            with zipfile.ZipFile(package, "a") as archive:
                archive.writestr("chowder/sources/component.crate", content)
        else:
            # Recreate gzip tar because compressed archives cannot be appended.
            with tarfile.open(package, "r:gz") as archive:
                files = {m.name: archive.extractfile(m).read() for m in archive.getmembers()}
            files["chowder-0.0.1/python/chowder/sources/component.crate"] = content
            with tarfile.open(package, "w:gz") as archive:
                for name, data in files.items():
                    member = tarfile.TarInfo(name)
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
    errors = check_artifact(package, source)
    assert (errors == []) if not defect else any("covered source archive" in e for e in errors)


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
@pytest.mark.parametrize("defect", ["", "missing", "changed"])
def test_model_notice_runtime_resources_are_verified(source: Path, kind: str, defect: str):
    import hashlib
    import json

    relative = "python/chowder/runtime/model-notices/example/NOTICE.txt"
    content = b"Model author attribution\n"
    notice = source / relative
    notice.parent.mkdir(parents=True)
    notice.write_bytes(content)
    project = source / "pyproject.toml"
    project.write_text(project.read_text().replace('"LICENSE",', f'"{relative}", "LICENSE",'))
    (source / "python/chowder/runtime/release-manifest.json").write_text(
        json.dumps(
            {
                "targets": {
                    "model.test": {
                        "variants": [
                            {
                                "files": [
                                    {
                                        "source": {
                                            "type": "package",
                                            "resource": "model-notices/example/NOTICE.txt",
                                        },
                                        "size": len(content),
                                        "sha256": hashlib.sha256(content).hexdigest(),
                                    }
                                ]
                            }
                        ]
                    }
                }
            }
        )
    )
    package = artifact(source, kind)
    # Retain the metadata license copy even when the runtime resource is missing or corrupt.
    if kind == "wheel":
        with zipfile.ZipFile(package, "a") as archive:
            archive.writestr("chowder-0.0.1.dist-info/licenses/" + relative, content)
            metadata = archive.read("chowder-0.0.1.dist-info/METADATA")
            files = {n: archive.read(n) for n in archive.namelist() if not n.endswith("/METADATA")}
        files["chowder-0.0.1.dist-info/METADATA"] = (
            metadata + f"License-File: {relative}\n".encode()
        )
        if defect != "missing":
            files[relative.removeprefix("python/")] = b"corrupt" if defect else content
        with zipfile.ZipFile(package, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
    else:
        with tarfile.open(package, "r:gz") as archive:
            files = {m.name: archive.extractfile(m).read() for m in archive.getmembers()}
        files["chowder-0.0.1/PKG-INFO"] += f"License-File: {relative}\n".encode()
        if defect != "missing":
            files["chowder-0.0.1/" + relative] = b"corrupt" if defect else content
        with tarfile.open(package, "w:gz") as archive:
            for name, data in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    errors = check_artifact(package, source)
    assert (errors == []) if not defect else any("packaged model notice" in e for e in errors)
