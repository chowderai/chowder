from __future__ import annotations

import copy
import hashlib
import subprocess
from pathlib import Path

import pytest

from scripts.generate_rust_licenses import OUTPUT, render

SOURCE_NOTICE = b"Reviewed source availability instructions\n"


def dependency() -> dict:
    package = {
        "name": "example",
        "version": "1.0",
        "license": "MIT AND Apache-2.0",
        "manifest_path": "/nonexistent/example/Cargo.toml",
    }
    return {
        "crates": [{"package": package}],
        "licenses": [
            {
                "id": id,
                "text": text,
                "source_path": "/cache/example/" + id,
                "used_by": [{"crate": package}],
            }
            for id, text in [
                ("MIT", "Original MIT copyright\r\n"),
                ("Apache-2.0", "Apache terms\n"),
            ]
        ],
    }


def reviews() -> dict:
    return {"clarified_crates": [], "supplements": []}


def test_preserves_all_resolved_and_texts_deterministically(tmp_path: Path):
    data = dependency()
    bundle, packages = render(data, reviews(), tmp_path, SOURCE_NOTICE)
    assert b"Original MIT copyright\r\n" in bundle and b"Apache terms\n" in bundle
    assert {x["id"] for x in packages[0]["selected_licenses"]} == {"MIT", "Apache-2.0"}
    assert b"/cache" not in bundle
    data["licenses"].reverse()
    assert render(data, reviews(), tmp_path, SOURCE_NOTICE) == (bundle, packages)


def test_preserves_source_availability_notice_verbatim(tmp_path: Path):
    notice = (
        b"MPL-2.0 covered source availability\r\n"
        b"Source: chowder/_third_party_sources/option-ext-0.2.0.crate\r\n"
        b"Extract with: tar -xzf option-ext-0.2.0.crate\n"
    )
    bundle, _ = render(dependency(), reviews(), tmp_path, notice)
    assert bundle.endswith(notice)
    assert bundle.count(notice) == 1
    assert b"Original MIT copyright\r\n" in bundle
    assert b"Apache terms\n" in bundle


@pytest.mark.parametrize("notice", [b"", b" \r\n"])
def test_rejects_empty_source_availability_notice(tmp_path: Path, notice: bytes):
    with pytest.raises(ValueError, match="Source availability notice is empty"):
        render(dependency(), reviews(), tmp_path, notice)


@pytest.mark.parametrize("notice", [b"Source availability", b"Source availability\r"])
def test_rejects_source_notice_without_final_newline(tmp_path: Path, notice: bytes):
    with pytest.raises(ValueError, match="must end with a newline"):
        render(dependency(), reviews(), tmp_path, notice)


def test_rejects_generic_fallback_for_missing_required_license(tmp_path: Path):
    data = dependency()
    data["licenses"][1]["source_path"] = None
    with pytest.raises(ValueError, match=r"Unreviewed canonical fallback for Apache-2\.0"):
        render(data, reviews(), tmp_path, SOURCE_NOTICE)


def test_notice_hash_and_clarified_version_are_enforced(tmp_path: Path):
    raw = b"Upstream NOTICE\r\nCopyright Example Authors\n"
    (tmp_path / "NOTICE").write_bytes(raw)
    data = dependency()
    data["crates"][0]["package"]["manifest_path"] = str(tmp_path / "Cargo.toml")
    reviewed = reviews()
    reviewed["clarified_crates"] = [
        {"name": "example", "version": "1.0", "declared_license": "MIT AND Apache-2.0"}
    ]
    reviewed["supplements"] = [
        {
            "name": "example",
            "version": "1.0",
            "path": "NOTICE",
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    ]
    assert raw in render(data, reviewed, tmp_path, SOURCE_NOTICE)[0]
    upgraded = copy.deepcopy(data)
    upgraded["crates"][0]["package"]["version"] = "2.0"
    with pytest.raises(ValueError, match="review clarification"):
        render(upgraded, reviewed, tmp_path, SOURCE_NOTICE)
    (tmp_path / "NOTICE").write_bytes(b"Removed attribution")
    with pytest.raises(ValueError, match="supplemental notice hash mismatch"):
        render(data, reviewed, tmp_path, SOURCE_NOTICE)


def test_new_upstream_attribution_requires_review(tmp_path: Path):
    data = dependency()
    data["crates"][0]["package"]["manifest_path"] = str(tmp_path / "Cargo.toml")
    (tmp_path / "NOTICE.txt").write_text("New upstream attribution")
    with pytest.raises(ValueError, match="unreviewed upstream attribution"):
        render(data, reviews(), tmp_path, SOURCE_NOTICE)


@pytest.mark.parametrize("signal", ["links", "build", "sys"])
def test_native_dependencies_cannot_bypass_review(tmp_path: Path, signal: str):
    from scripts.generate_rust_licenses import check_native_reviews, digest

    package = dependency()["crates"][0]["package"]
    package.update(manifest_path=str(tmp_path / "Cargo.toml"), links=None, targets=[])
    scripts = {}
    if signal == "links":
        package["links"] = "example"
    elif signal == "sys":
        package["name"] = "example-sys"
    else:
        script = tmp_path / "build.rs"
        script.write_text("fn main() { /* bundled C, even without links */ }")
        package["targets"] = [{"kind": ["custom-build"], "src_path": str(script)}]
        scripts = {"build.rs": digest(script.read_bytes())}
    packages = {(package["name"], package["version"]): package}
    with pytest.raises(ValueError, match="requires review"):
        check_native_reviews(packages, [])
    review = dict(
        name=package["name"],
        version=package["version"],
        links=package["links"],
        build_scripts=scripts,
        classification="bundled",
        review="Selected crate license covers C.",
    )
    check_native_reviews(packages, [review])
    if signal == "build":
        script.write_text("fn main() { /* new native library */ }")
        with pytest.raises(ValueError, match="requires review"):
            check_native_reviews(packages, [review])
    package["version"] = "2.0"
    with pytest.raises(ValueError, match="requires review"):
        check_native_reviews({(package["name"], "2.0"): package}, [review])


def test_mpl_source_inventory_is_required_and_checksum_pinned(tmp_path: Path, monkeypatch):
    import io
    import tarfile

    import scripts.generate_rust_licenses as generator

    monkeypatch.setattr(generator, "ROOT", tmp_path)
    records = [{"name": "mpl-example", "version": "1", "selected_licenses": [{"id": "MPL-2.0"}]}]
    with pytest.raises(ValueError, match="inventory needs review"):
        generator.check_source_bundles(records, {})
    path = tmp_path / "source.crate"
    with tarfile.open(path, "w:gz") as archive:
        for name in ["src/lib.rs", "LICENSE"]:
            content = b"original source or license"
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    sha = generator.digest(path.read_bytes())
    (tmp_path / "Cargo.lock").write_text(
        f'[[package]]\nname="mpl-example"\nversion="1"\nchecksum="{sha}"\n'
    )
    item = dict(
        name="mpl-example",
        version="1",
        path="source.crate",
        sha256=sha,
        required_members=["src/lib.rs", "LICENSE"],
    )
    reviewed = {"source_bundles": [item]}
    assert generator.check_source_bundles(records, reviewed) == [item]
    item["required_members"].append("missing.rs")
    with pytest.raises(ValueError, match="incomplete source"):
        generator.check_source_bundles(records, reviewed)
    item["required_members"].pop()
    path.write_bytes(b"different source")
    with pytest.raises(ValueError, match=r"differs from Cargo\.lock"):
        generator.check_source_bundles(records, reviewed)


def rust_build_case(tmp_path: Path):
    from scripts.generate_rust_licenses import digest, rust_build_evidence

    (tmp_path / "Cargo.toml").write_text(
        '[package]\nname="example"\nversion="1.0"\nedition="2021"\n'
        '[features]\ndefault=[]\n[build-dependencies]\nhelper="1"\n'
    )
    (tmp_path / "build.rs").write_text("mod helper; fn main() { helper::run(); }")
    (tmp_path / "helper.rs").write_text("pub fn run() {}")
    (tmp_path / "build").mkdir()
    package = dict(
        name="example",
        version="1.0",
        manifest_path=str(tmp_path / "Cargo.toml"),
        source="registry+https://example.test/index",
        repository="https://example.test/repo",
        license="MIT",
        links=None,
        targets=[{"kind": ["custom-build"], "src_path": str(tmp_path / "build.rs")}],
    )
    licenses = [{"id": "MIT", "sha256": digest(b"upstream MIT text")}]
    helpers = ["*.rs", "build/**/*"]
    review = dict(
        name="example",
        reviewed_at_version="1.0",
        classification="rust-build",
        review="Rust compiler probes only.",
        links=None,
        helper_inputs=helpers,
        build_scripts={"build.rs": digest((tmp_path / "build.rs").read_bytes())},
        evidence=rust_build_evidence(package, helpers, licenses),
    )
    return package, review, licenses


def check_rust_case(package, reviews, licenses):
    from scripts.generate_rust_licenses import check_native_reviews

    check_native_reviews(
        {(package["name"], package["version"]): package},
        reviews,
        [{"name": package["name"], "version": package["version"], "selected_licenses": licenses}],
    )


def test_unchanged_rust_build_review_survives_version_bump(tmp_path: Path):
    package, review, licenses = rust_build_case(tmp_path)
    check_rust_case(package, [review], licenses)
    package["version"] = "2.0"
    manifest = tmp_path / "Cargo.toml"
    manifest.write_text(manifest.read_text().replace('version="1.0"', 'version="2.0"'))
    (tmp_path / "src").mkdir()
    (tmp_path / "src/lib.rs").write_text("// Ordinary Rust library implementation changed")
    check_rust_case(package, [review], licenses)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("helper", "helper_files"),
        ("new_helper", "helper_files"),
        ("script", "build_scripts"),
        ("features", "build_configuration"),
        ("build_dependency", "build_configuration"),
        ("source", "source"),
        ("license_text", "selected_licenses"),
        ("license_declaration", "declared_license"),
        ("links", "links"),
    ],
)
def test_reused_review_rejects_changed_evidence(tmp_path: Path, change: str, message: str):
    package, review, licenses = rust_build_case(tmp_path)
    manifest = tmp_path / "Cargo.toml"
    if change == "helper":
        (tmp_path / "helper.rs").write_text("pub fn run() { /* new native build */ }")
    elif change == "new_helper":
        (tmp_path / "build/new.rs").write_text("// New build helper requires review")
    elif change == "script":
        (tmp_path / "build.rs").write_text("fn main() { /* changed */ }")
    elif change == "features":
        manifest.write_text(
            manifest.read_text().replace("default=[]", 'default=["native"]\nnative=[]')
        )
    elif change == "build_dependency":
        manifest.write_text(manifest.read_text().replace('helper="1"', 'helper="2"'))
    elif change == "source":
        package["source"] = "registry+https://different.test/index"
    elif change == "license_text":
        licenses[0]["sha256"] = "new license text hash"
    elif change == "license_declaration":
        package["license"] = "MPL-2.0"
    elif change == "links":
        package["links"] = "new-native-library"
    with pytest.raises(ValueError, match=message):
        check_rust_case(package, [review], licenses)


def test_reusable_review_can_cover_multiple_versions(tmp_path: Path):
    from scripts.generate_rust_licenses import check_native_reviews

    package, review, licenses = rust_build_case(tmp_path)
    second = {**package, "version": "2.0"}
    check_native_reviews(
        {("example", "1.0"): package, ("example", "2.0"): second},
        [review],
        [
            {"name": "example", "version": p["version"], "selected_licenses": licenses}
            for p in [package, second]
        ],
    )


@pytest.mark.parametrize("autocrlf", ["true", "input"])
@pytest.mark.parametrize("notice_path", [OUTPUT, "vendor/rust-licenses/source-notices.txt"])
def test_notice_payload_preserves_git_bytes(tmp_path: Path, autocrlf: str, notice_path: str):
    from scripts.generate_rust_licenses import ROOT

    payload = (
        b"Upstream license\r\nOriginal attribution\r\n\n"
        if notice_path == OUTPUT
        else b"Reviewed source availability instructions\n"
    )
    path = tmp_path / notice_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    (tmp_path / ".gitattributes").write_bytes((ROOT / ".gitattributes").read_bytes())
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True)
    git = ["git", "-c", f"core.autocrlf={autocrlf}"]
    subprocess.run(
        [*git, "add", ".gitattributes", notice_path], cwd=tmp_path, check=True, capture_output=True
    )
    assert subprocess.check_output([*git, "show", f":{notice_path}"], cwd=tmp_path) == payload
    path.unlink()
    subprocess.run([*git, "checkout-index", "-f", "--", notice_path], cwd=tmp_path, check=True)
    assert path.read_bytes() == payload
