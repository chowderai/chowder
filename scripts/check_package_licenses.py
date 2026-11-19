#!/usr/bin/env python3
"""Require the declared license/notice files and their exact bytes in wheels and sdists."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def check_source_notices(source_root: Path = ROOT) -> list[str]:
    """Offline builds verify the committed bundle without installing cargo-about."""
    manifest_path = source_root / "vendor/rust-licenses/manifest.json"
    if not manifest_path.is_file():
        return ["missing Rust notice manifest"]
    manifest = json.loads(manifest_path.read_text())
    required = {
        "Cargo.toml",
        "Cargo.lock",
        "about.toml",
        "vendor/rust-licenses/reviewed.json",
        "vendor/rust-licenses/native-reviewed.json",
        "vendor/rust-licenses/source-notices.txt",
        "pyproject.toml",
        "scripts/generate_rust_licenses.py",
    }
    if (
        manifest.get("schema_version") != 2
        or not required <= manifest.get("source_inputs", {}).keys()
    ):
        return ["unsupported or incomplete Rust notice manifest"]
    expected = {**manifest["source_inputs"], "THIRD_PARTY_NOTICES.txt": manifest["bundle_sha256"]}
    errors = []
    for item in manifest.get("source_bundles", []):
        if manifest["source_inputs"].get(item["path"]) != item["sha256"]:
            errors.append(f"unhashed covered source archive: {item['path']}")
    for name, digest in expected.items():
        path = source_root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            errors.append(f"stale Rust notice input/output: {name}; regenerate notices")
    for item in packaged_notices(source_root):
        path = source_root / "python/chowder/runtime" / item["source"]["resource"]
        if (
            not path.is_file()
            or path.stat().st_size != item["size"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]
        ):
            errors.append(f"packaged model notice hash/size mismatch: {path.name}")
    return errors


def check_artifact(artifact: Path, source_root: Path = ROOT) -> list[str]:
    project = tomllib.loads((source_root / "pyproject.toml").read_text())["project"]
    expected = project["license-files"]
    errors = (
        check_source_notices(source_root)
        if "vendor/rust-licenses/manifest.json" in expected
        else []
    )
    wheel = artifact.name.endswith(".whl")
    payload_paths = source_bundle_paths(source_root, wheel)
    for item in packaged_notices(source_root):
        relative = "python/chowder/runtime/" + item["source"]["resource"]
        payload_paths[relative.removeprefix("python/") if wheel else relative] = relative
        if relative not in expected:
            errors.append(f"packaged model notice missing from license-files: {relative}")
    if artifact.name.endswith(".whl"):
        with zipfile.ZipFile(artifact) as archive:
            names = archive.namelist()
            metadata = [n for n in names if n.endswith(".dist-info/METADATA")]
            if len(metadata) != 1:
                return ["expected one wheel METADATA"]
            prefix = metadata[0].removesuffix("METADATA") + "licenses/"
            payloads = {
                name: archive.read(prefix + name) for name in expected if prefix + name in names
            }
            meta = BytesParser().parsebytes(archive.read(metadata[0]))
            source_payloads = {n: archive.read(n) for n in payload_paths if n in names}
    elif artifact.name.endswith(".tar.gz"):
        with tarfile.open(artifact, "r:gz") as archive:
            members = {member.name: member for member in archive.getmembers() if member.isfile()}
            metadata = [n for n in members if n.count("/") == 1 and n.endswith("/PKG-INFO")]
            if len(metadata) != 1:
                return ["expected one source archive PKG-INFO"]
            prefix = metadata[0].removesuffix("PKG-INFO")
            payloads = {}
            for name in expected:
                if prefix + name in members:
                    stream = archive.extractfile(members[prefix + name])
                    assert stream is not None
                    payloads[name] = stream.read()
            stream = archive.extractfile(members[metadata[0]])
            assert stream is not None
            meta = BytesParser().parsebytes(stream.read())
            source_payloads = {}
            for name in payload_paths:
                if prefix + name in members:
                    stream = archive.extractfile(members[prefix + name])
                    assert stream is not None
                    source_payloads[name] = stream.read()
    else:
        return ["expected .whl or .tar.gz"]
    declared = meta.get_all("License-File") or []
    for name, source in payload_paths.items():
        label = (
            "packaged model notice"
            if source.startswith("python/chowder/runtime/")
            else "covered source archive"
        )
        if name not in source_payloads:
            errors.append(f"missing {label}: {name}")
        elif source_payloads[name] != (source_root / source).read_bytes():
            errors.append(f"{label} bytes differ: {name}")
    for name in expected:
        if name not in declared:
            errors.append(f"metadata omits License-File: {name}")
        if name not in payloads:
            errors.append(f"missing license/notice file: {name}")
        elif payloads[name] != (source_root / name).read_bytes():
            errors.append(f"license/notice bytes differ: {name}")
    return errors


def packaged_notices(source_root: Path) -> list[dict]:
    path = source_root / "python/chowder/runtime/release-manifest.json"
    if not path.is_file():
        return []
    items = {}
    for target in json.loads(path.read_text())["targets"].values():
        for variant in target["variants"]:
            for item in variant["files"]:
                origin = item.get("source", {})
                if origin.get("type") != "package":
                    continue
                resource = PurePosixPath(origin["resource"])
                if (
                    resource.is_absolute()
                    or ".." in resource.parts
                    or not resource.parts
                    or resource.parts[0] != "model-notices"
                ):
                    raise ValueError("unsafe packaged model notice path")
                items[resource.as_posix()] = item
    return list(items.values())


def source_bundle_paths(source_root: Path, wheel: bool) -> dict[str, str]:
    path = source_root / "vendor/rust-licenses/manifest.json"
    if not path.is_file():
        return {}
    return {
        item["wheel_path"] if wheel else item["path"]: item["path"]
        for item in json.loads(path.read_text()).get("source_bundles", [])
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path, nargs="*")
    parser.add_argument(
        "--check-source", action="store_true", help="Check notice freshness offline"
    )
    args = parser.parse_args()
    if not args.artifacts and not args.check_source:
        parser.error("supply package artifacts or --check-source")
    errors = check_source_notices() if args.check_source else []
    errors.extend(f"{p.name}: {e}" for p in args.artifacts for e in check_artifact(p))
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    if args.check_source:
        print("Committed Rust and model notices verified offline")
    if args.artifacts:
        print(f"Exact license/notice payloads verified in {len(args.artifacts)} artifacts")


if __name__ == "__main__":
    main()
