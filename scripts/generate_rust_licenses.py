#!/usr/bin/env python3
"""Generate Rust license notices with pinned cargo-about and reviewed upstream notices.

Install cargo-about 0.9.3, then run this script after dependency or policy changes.
Use --offline when Cargo's source cache is populated. Package builds only verify
committed input/output hashes; they do not need cargo-about or license downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.9.3"
FEATURES = "pyo3-extension-module"
INPUTS = (
    "Cargo.toml",
    "Cargo.lock",
    "about.toml",
    "vendor/rust-licenses/reviewed.json",
    "vendor/rust-licenses/native-reviewed.json",
    "vendor/rust-licenses/source-notices.txt",
    "pyproject.toml",
    "scripts/generate_rust_licenses.py",
    "vendor/datafusion-datasource-parquet/LICENSE.txt",
    "vendor/datafusion-datasource-parquet/NOTICE.txt",
    "vendor/datafusion-datasource-parquet/Cargo.toml",
    "vendor/datafusion-sql/LICENSE.txt",
    "vendor/datafusion-sql/NOTICE.txt",
    "vendor/datafusion-sql/Cargo.toml",
)
OUTPUT = "THIRD_PARTY_NOTICES.txt"
MANIFEST = "vendor/rust-licenses/manifest.json"


def rust_build_evidence(package: dict, helpers: list[str], licenses: list[dict]) -> dict:
    """Evidence for a reusable Rust build review, independent of package version."""
    directory = Path(package["manifest_path"]).parent
    manifest = tomllib.loads((directory / "Cargo.toml").read_text())
    files = {
        path.relative_to(directory).as_posix(): digest(path.read_bytes())
        for pattern in helpers
        for path in directory.glob(pattern)
        if path.is_file()
    }
    build_package_keys = {"build", "links", "edition", "rust-version", "metadata"}
    return {
        "source": package.get("source"),
        "repository": package.get("repository"),
        "declared_license": package.get("license"),
        "selected_licenses": [dict(item) for item in licenses],
        "build_configuration": {
            "package": {
                k: v for k, v in manifest.get("package", {}).items() if k in build_package_keys
            },
            "features": manifest.get("features", {}),
            "build-dependencies": manifest.get("build-dependencies", {}),
            "target": {
                name: {"build-dependencies": target["build-dependencies"]}
                for name, target in manifest.get("target", {}).items()
                if "build-dependencies" in target
            },
        },
        "helper_files": files,
    }


def check_native_reviews(
    packages: dict, reviews: list[dict], license_records: list[dict] = ()
) -> None:
    """Require explicit review of linkage, build scripts and sys bindings."""
    signatures = [json.dumps(p, sort_keys=True) for p in reviews]
    if len(set(signatures)) != len(reviews):
        raise ValueError("Duplicate native dependency review")
    used = set()
    licenses = {(p["name"], p["version"]): p["selected_licenses"] for p in license_records}
    for identity, package in packages.items():
        directory = Path(package["manifest_path"]).parent
        scripts = {
            Path(t["src_path"]).relative_to(directory).as_posix(): digest(
                Path(t["src_path"]).read_bytes()
            )
            for t in package.get("targets", [])
            if "custom-build" in t["kind"]
        }
        if not (package.get("links") or scripts or identity[0].endswith("-sys")):
            continue
        candidates = [(i, p) for i, p in enumerate(reviews) if p["name"] == identity[0]]
        differences = set()
        for index, review in candidates:
            if not review.get("review", "").strip():
                continue
            classification = review.get("classification")
            if classification not in {"bundled", "external", "rust-build"}:
                continue
            expected = {"links": package.get("links"), "build_scripts": scripts}
            if classification == "rust-build":
                if identity not in licenses:
                    differences.add("license evidence missing")
                    continue
                expected["evidence"] = rust_build_evidence(
                    package, review["helper_inputs"], licenses[identity]
                )
            else:
                expected["version"] = identity[1]
            changed = {key for key, value in expected.items() if review.get(key) != value}
            if "evidence" in changed:
                changed.remove("evidence")
                changed.update(
                    f"Rust build {key}"
                    for key, value in expected["evidence"].items()
                    if review.get("evidence", {}).get(key) != value
                )
            if changed:
                differences.update(changed)
                continue
            used.add(index)
            break
        else:
            detail = ", ".join(sorted(differences)) or "new dependency"
            raise ValueError(f"{identity}: native dependency requires review ({detail})")
    stale = [p["name"] for i, p in enumerate(reviews) if i not in used]
    if stale:
        raise ValueError(f"Stale native dependency reviews: {stale}")


def check_source_bundles(records: list[dict], reviewed: dict) -> list[dict]:
    """Ship exact registry source, not just a generic repository landing page."""
    bundles = reviewed.get("source_bundles", [])
    required = {
        (p["name"], p["version"])
        for p in records
        if any(x["id"] == "MPL-2.0" for x in p["selected_licenses"])
    }
    if {(p["name"], p["version"]) for p in bundles} != required:
        raise ValueError("MPL source bundle inventory needs review")
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text())["package"]
    for item in bundles:
        content = (ROOT / item["path"]).read_bytes()
        checksum = next(
            p["checksum"]
            for p in lock
            if (p["name"], p["version"]) == (item["name"], item["version"])
        )
        if digest(content) != item["sha256"] or item["sha256"] != checksum:
            raise ValueError(f"{item['name']}: source archive differs from Cargo.lock")
        with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as archive:
            names = {m.name for m in archive.getmembers() if m.isfile()}
            if not set(item["required_members"]) <= names:
                raise ValueError(f"{item['name']}: incomplete source archive")
    return bundles


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def render(
    data: dict, reviewed: dict, upstream: Path, source_notices: bytes
) -> tuple[bytes, list[dict]]:
    """Format cargo-about's decisions; never infer license coverage from filenames."""
    if not source_notices.strip():
        raise ValueError("Source availability notice is empty")
    if not source_notices.endswith(b"\n"):
        raise ValueError("Source availability notice must end with a newline")
    packages = {
        (item["package"]["name"], item["package"]["version"]): item["package"]
        for item in data["crates"]
    }
    for item in reviewed["clarified_crates"]:
        identity = (item["name"], item["version"])
        if identity not in packages or packages[identity]["license"] != item["declared_license"]:
            raise ValueError(
                f"{item['name']}: review clarification after dependency/license changes"
            )

    # cargo-about resolves licenses; attribution NOTICE files need separate preservation.
    # New root notices require review rather than guessing their terms or silently dropping them.
    preserved = {(x["name"], x["version"], x["path"]) for x in reviewed["supplements"]}
    for identity, package in packages.items():
        directory = Path(package["manifest_path"]).parent
        for path in directory.glob("*"):
            if (
                path.is_file()
                and path.name.upper().startswith(("NOTICE", "COPYRIGHT"))
                and (*identity, path.name) not in preserved
            ):
                raise ValueError(f"{identity[0]} {path.name}: unreviewed upstream attribution")

    texts: dict[str, bytes] = {}
    labels: dict[str, set[str]] = {}
    selected: dict[tuple[str, str], set[tuple[str, str]]] = {p: set() for p in packages}
    for license in data["licenses"]:
        if license["source_path"] is None:
            names = ", ".join(use["crate"]["name"] for use in license["used_by"])
            raise ValueError(f"Unreviewed canonical fallback for {license['id']}: {names}")
        content = license["text"].encode()
        key = digest(content)
        texts[key] = content
        for use in license["used_by"]:
            identity = (use["crate"]["name"], use["crate"]["version"])
            selected[identity].add((license["id"], key))
            labels.setdefault(key, set()).add(f"{identity[0]} {identity[1]}: {license['id']}")

    for item in reviewed["supplements"]:
        identity = (item["name"], item["version"])
        if identity not in packages:
            raise ValueError(
                f"{item['name']}: review supplemental notices after dependency changes"
            )
        path = item["path"]
        source = (
            upstream / path.removeprefix("@UPSTREAM@/")
            if path.startswith("@UPSTREAM@/")
            else Path(packages[identity]["manifest_path"]).parent / path
        )
        content = source.read_bytes()
        if digest(content) != item["sha256"]:
            raise ValueError(f"{item['name']} {path}: supplemental notice hash mismatch")
        key = digest(content)
        texts[key] = content
        labels.setdefault(key, set()).add(f"{identity[0]} {identity[1]}: upstream {path}")

    records = []
    for identity, package in sorted(packages.items()):
        if not selected[identity]:
            raise ValueError(f"{identity}: cargo-about supplied no selected license text")
        records.append(
            {
                "name": identity[0],
                "version": identity[1],
                "declared_license": package["license"],
                "repository": package.get("repository"),
                "selected_licenses": [
                    {"id": id, "sha256": key} for id, key in sorted(selected[identity])
                ],
            }
        )
    chunks = [
        b"Chowder: third-party licenses and notices\n\n"
        b"Generated with cargo-about 0.9.3 for the Linux x86-64/macOS arm64 normal/build "
        b"dependency "
        b"union. Accepted OR branches are selected by about.toml; AND obligations remain. "
        b"Reviewed upstream NOTICE/copyright and bundled C-library notices follow the selected "
        b"license texts. Not every dependency is linked into every wheel. Native reader sources "
        b"and separately acquired runtimes carry additional component-specific notices.\n\n"
    ]
    for record in records:
        ids = ", ".join(sorted({x["id"] for x in record["selected_licenses"]}))
        chunks.append(f"{record['name']} {record['version']}: {ids}\n".encode())
    chunks.append(b"\n")
    for key in sorted(texts):
        chunks.append(
            (f"{'=' * 72}\nSHA-256 {key}\n" + "\n".join(sorted(labels[key])) + "\n\n").encode()
        )
        chunks.extend([texts[key], b"\n\n"])
    chunks.extend([b"=" * 72 + b"\n", source_notices])
    return b"".join(chunks), records


def generate(tool: str, offline: bool = False) -> tuple[bytes, bytes]:
    version = subprocess.check_output([tool, "--version"], text=True).strip()
    if version != f"cargo-about {VERSION}":
        raise ValueError(f"Expected cargo-about {VERSION}, got {version!r}")
    reviewed = json.loads((ROOT / "vendor/rust-licenses/reviewed.json").read_text())
    with tempfile.TemporaryDirectory(prefix="chowder-about-") as tmp:
        upstream = Path(tmp) / "upstream"
        for item in reviewed["upstream_files"]:
            content = item["text"].encode()
            if digest(content) != item["sha256"]:
                raise ValueError(f"Pinned upstream text hash mismatch: {item['path']}")
            path = upstream / item["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        config = Path(tmp) / "about.toml"
        config.write_text(
            (ROOT / "about.toml").read_text().replace("@UPSTREAM@", upstream.as_posix())
        )
        command = [
            tool,
            "generate",
            "--locked",
            "--fail",
            "--features",
            FEATURES,
            "--config",
            str(config),
            "--format",
            "json",
        ]
        if offline:
            command.append("--offline")
        data = json.loads(subprocess.check_output(command, cwd=ROOT))
        native = json.loads((ROOT / "vendor/rust-licenses/native-reviewed.json").read_text())
        bundle, packages = render(
            data,
            reviewed,
            upstream,
            (ROOT / "vendor/rust-licenses/source-notices.txt").read_bytes(),
        )
        check_native_reviews(
            {(x["package"]["name"], x["package"]["version"]): x["package"] for x in data["crates"]},
            native["packages"],
            packages,
        )
        source_bundles = check_source_bundles(packages, reviewed)
    manifest = {
        "schema_version": 2,
        "generator": f"cargo-about {VERSION}",
        "features": FEATURES,
        "targets": ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu"],
        "source_inputs": {
            p: digest((ROOT / p).read_bytes())
            for p in (*INPUTS, *(x["path"] for x in source_bundles))
        },
        "source_bundles": source_bundles,
        "bundle_sha256": digest(bundle),
        "packages": packages,
    }
    return bundle, (json.dumps(manifest, indent=2) + "\n").encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cargo-about", default="cargo-about", help="Path to cargo-about 0.9.3")
    args = parser.parse_args()
    try:
        bundle, manifest = generate(args.cargo_about, args.offline)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    for path, content in [(OUTPUT, bundle), (MANIFEST, manifest)]:
        target = ROOT / path
        if args.check:
            if not target.is_file() or target.read_bytes() != content:
                parser.exit(1, f"{path} is stale; regenerate Rust license notices\n")
        else:
            target.write_bytes(content)
    print(f"cargo-about {VERSION}: {len(json.loads(manifest)['packages'])} dependencies")


if __name__ == "__main__":
    main()
