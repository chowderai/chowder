"""Verified, relocatable local media runtime bundles; no artifact publication.

Builds the approved continuation ABI from pinned source against verified managed
GGML inputs. Bundles contain copies, never links into developer caches.
"""

from __future__ import annotations

import ctypes
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any

REVISION = "2eeeba56e9edd762b4b38467bab96c2517163158"
PATCH_SHA256 = "7b7d54adcd8b63ad3f18ee65f20c66139cb792557982d032e8c1642279982721"
UPSTREAM = "https://github.com/ggml-org/whisper.cpp.git"
ABI = 1
CATALOG_SHA256 = "c2a0a7570a071068b2debfde380b0156e79e2f66adf9728346b0f09767c5f574"
# GGML-only projection of that source catalog; unrelated release targets may evolve.
INPUTS_SHA256 = "a26c26384bb8e1d521b9978f58c9d32553157f64f50ef74e19ae9aded1e84007"


def input_catalog(root: Path) -> Path:
    path = root / "vendor/whisper-cpp/ggml-inputs.json"
    if digest(path) != INPUTS_SHA256:
        raise ValueError("GGML input catalog differs from the reviewed pin")
    return path


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def host_variant() -> str:
    key = (platform.system(), platform.machine())
    variants = {("Darwin", "arm64"): "macos-arm64", ("Linux", "x86_64"): "linux-x86_64"}
    if key not in variants:
        raise ValueError(f"unsupported media runtime host: {key}")
    return variants[key]


def library_name(variant: str) -> str:
    return "libwhisper.1.dylib" if variant == "macos-arm64" else "libwhisper.so.1"


def load_inputs(manifest: Path, runtime: Path, variant: str) -> list[dict[str, Any]]:
    catalog = json.loads(manifest.read_text())
    candidates = catalog["targets"]["runtime.whisper-cpp"]["variants"]
    selected = next(v for v in candidates if v["id"] == variant)
    if selected["metadata"]["whisper_cpp_version"] != "1.8.3":
        raise ValueError("unexpected managed GGML version")
    files = [f for f in selected["files"] if not f["install_name"].startswith("libwhisper")]
    for item in files:
        name = item["install_name"]
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("unsafe managed runtime filename")
        path = runtime / name
        if not path.is_file() or path.stat().st_size != item["size"]:
            raise ValueError(f"missing or wrong-sized managed runtime input: {name}")
        if digest(path) != item["sha256"]:
            raise ValueError(f"managed runtime input digest mismatch: {name}")
    return files


def verify(bundle: Path, *, check_host: bool = True) -> dict[str, Any]:
    """Verify every regular file before loading any executable code."""
    if bundle.is_symlink() or (bundle / "manifest.json").is_symlink():
        raise ValueError("bundle and manifest must not be symlinks")
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (
        manifest.get("schema_version") != 1
        or manifest.get("abi") != ABI
        or manifest.get("upstream_revision") != REVISION
        or manifest.get("patch_sha256") != PATCH_SHA256
        or manifest.get("release_catalog_sha256") != CATALOG_SHA256
        or manifest.get("variant") not in {"macos-arm64", "linux-x86_64"}
    ):
        raise ValueError("unsupported or unpinned media bundle")
    if check_host and manifest["variant"] != host_variant():
        raise ValueError("media bundle is for another platform")
    files = manifest.get("files")
    if not isinstance(files, dict) or library_name(manifest["variant"]) not in files:
        raise ValueError("missing bundle file inventory")
    if {p.name for p in bundle.iterdir()} != {*files, "manifest.json"}:
        raise ValueError("bundle inventory differs from manifest")
    for name, entry in files.items():
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("unsafe bundle filename")
        path = bundle / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"bundle file must be regular: {name}")
        if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
            raise ValueError(f"bundle integrity mismatch: {name}")
    return dict(manifest)


def probe(bundle: Path) -> int:
    manifest = verify(bundle)
    audit_links(bundle, manifest["variant"])
    # Called only in a disposable process: loaded dylibs cannot safely be replaced.
    library = ctypes.CDLL(str(bundle.resolve() / library_name(manifest["variant"])))
    getter = library.whisper_chowder_window_abi_version
    getter.restype = ctypes.c_int
    getter.argtypes = []
    if getter() != ABI:
        raise ValueError("checkpoint ABI mismatch")
    for name in (
        "whisper_chowder_checkpoint_save",
        "whisper_chowder_checkpoint_restore",
        "whisper_chowder_checkpoint_free",
        "whisper_chowder_next_seek_from_state",
    ):
        getattr(library, name)
    return ABI


def audit_links(bundle: Path, variant: str) -> None:
    """Reject dependencies on build/cache paths before claiming relocatability."""
    for path in sorted(bundle.glob("lib*")):
        if variant == "macos-arm64":
            output = subprocess.check_output(["otool", "-L", str(path)], text=True)
            for line in output.splitlines()[1:]:
                name = line.strip().split(" ", 1)[0]
                if name.startswith(("@rpath/", "@loader_path/")):
                    if not (bundle / name.split("/", 1)[1]).is_file():
                        raise ValueError(f"missing relative library: {name}")
                elif not name.startswith(("/usr/lib/", "/System/Library/")):
                    raise ValueError(f"non-relocatable dependency: {name}")
            lines = subprocess.check_output(["otool", "-l", str(path)], text=True).splitlines()
            for index, line in enumerate(lines):
                if (
                    "cmd LC_RPATH" in line
                    and lines[index + 2].strip() != "path @loader_path (offset 12)"
                ):
                    raise ValueError(f"non-relocatable RPATH in {path.name}")
        else:
            output = subprocess.check_output(["readelf", "-d", str(path)], text=True)
            for line in output.splitlines():
                if "(RPATH)" in line or "(RUNPATH)" in line:
                    paths = line.split("[", 1)[1].split("]", 1)[0].split(":")
                    if any(p not in {"$ORIGIN", "$ORIGIN/"} for p in paths):
                        raise ValueError(f"non-relocatable RPATH in {path.name}")
                if "(NEEDED)" in line and "/" in line.split("[", 1)[1].split("]", 1)[0]:
                    raise ValueError(f"absolute dependency in {path.name}")


def build(root: Path, output: Path, runtime: Path, source: Path | None = None) -> dict[str, Any]:
    variant = host_variant()
    patch = root / "vendor/whisper-cpp/patches/media-window-v1.patch"
    if digest(patch) != PATCH_SHA256:
        raise ValueError("checkpoint patch differs from the reviewed pin")
    manifest_path = input_catalog(root)
    files = load_inputs(manifest_path, runtime, variant)
    if output.exists() or output.is_symlink():
        raise ValueError("output must be new; never overwrite a loaded runtime")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chowder-media-build-") as temp:
        scratch = Path(temp)
        if source is None:
            source = scratch / "upstream"
            subprocess.run(["git", "init", "-q", str(source)], check=True)
            subprocess.run(
                ["git", "-C", str(source), "fetch", "--depth=1", UPSTREAM, REVISION],
                check=True,
            )
        # Export committed pinned files, ignoring any working-tree edits in --source.
        archive = subprocess.check_output(
            [
                "git",
                "-C",
                str(source),
                "archive",
                REVISION,
                "src",
                "include",
                "ggml/include",
                "LICENSE",
            ]
        )
        checkout = scratch / "source"
        checkout.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(checkout, filter="data")
        subprocess.run(["git", "apply", "--check", str(patch.resolve())], cwd=checkout, check=True)
        subprocess.run(["git", "apply", str(patch.resolve())], cwd=checkout, check=True)
        # Stage on the destination filesystem; publish only a verified complete bundle.
        with tempfile.TemporaryDirectory(prefix=".media-stage-", dir=output.parent) as staging:
            bundle = Path(staging) / "bundle"
            bundle.mkdir()
            for entry in files:
                shutil.copyfile(runtime / entry["install_name"], bundle / entry["install_name"])
            mac = variant == "macos-arm64"
            name = library_name(variant)
            links = [
                str(bundle / ("libggml.0.dylib" if mac else "libggml.so.0")),
                str(bundle / ("libggml-base.0.dylib" if mac else "libggml-base.so.0")),
            ]
            flags = (
                ["-dynamiclib", f"-Wl,-install_name,@rpath/{name}", "-Wl,-rpath,@loader_path"]
                if mac
                else ["-shared", "-fPIC", f"-Wl,-soname,{name}", "-Wl,-rpath,$ORIGIN"]
            )
            command = [
                "c++",
                "-std=c++17",
                "-O3",
                "-DNDEBUG",
                '-DWHISPER_VERSION="1.8.3"',
                "-DWHISPER_SHARED",
                "-DWHISPER_BUILD",
                "-pthread",
                *flags,
                "-I",
                str(checkout / "include"),
                "-I",
                str(checkout / "ggml/include"),
                str(checkout / "src/whisper.cpp"),
                *links,
                "-o",
                str(bundle / name),
            ]
            subprocess.run(command, check=True)
            receipt = dict(
                schema_version=1,
                abi=ABI,
                variant=variant,
                upstream_revision=REVISION,
                patch_sha256=PATCH_SHA256,
                release_catalog_sha256=CATALOG_SHA256,
                compiler=subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
                inputs={f["install_name"]: f["sha256"] for f in files},
                files={
                    p.name: dict(size=p.stat().st_size, sha256=digest(p))
                    for p in sorted(bundle.iterdir())
                },
                scope="approved Local continuation; CPU/Metal base bundle; CUDA backend separate",
            )
            (bundle / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
            verify(bundle)
            audit_links(bundle, variant)
            if output.exists():
                raise ValueError("output appeared during build")
            bundle.rename(output)
    return receipt


def environment(bundle: Path) -> dict[str, str]:
    verify(bundle)
    env = dict(os.environ)
    env["CHOWDER_WHISPER_RUNTIME_DIR"] = str(bundle.resolve())
    return env
