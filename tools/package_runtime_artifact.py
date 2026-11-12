#!/usr/bin/env python3
"""Stage, relocate, and validate a native runtime artifact locally.

Supports llama.cpp, whisper.cpp and the patched ONNX Runtime CUDA provider. Copies
the required library closure, rewrites load paths where needed, includes licenses,
and writes a release-catalog fragment. Staging a new build does not require catalog
preapproval. This tool performs no remote writes.

Usage::

    uv run python tools/package_runtime_artifact.py --build-dir /path/to/llama.cpp/build/bin \
        --platform linux-x86_64 --stage /tmp/chowder-stage

    uv run python tools/package_runtime_artifact.py --target runtime.whisper-cpp \
        --build-dir /path/to/whisper.cpp/build/bin \
        --platform linux-x86_64 --stage /tmp/chowder-stage

    uv run python tools/package_runtime_artifact.py --target runtime.onnxruntime-cuda \
        --build-dir dist-ort/onnxruntime-cuda \
        --platform linux-x86_64 --stage /tmp/chowder-stage

Artifacts stay flat for ggml backend discovery. Every shipped binary is relocated,
including versioned shared libraries. The fragment records hashes, roles, selectors
and build identities; it can bootstrap a reviewed catalog update for a new runtime.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from chowder._cache._files import atomic_write
from chowder.runtime.release_catalog import (
    ReleaseVariant,
    current_host_selectors,
    release_catalog,
)

#: The CUDA backend ships in the separate CUDA support bundle, never in the base artifact.
_EXCLUDED = ("libggml-cuda",)
_SYSTEM_MACHO_PREFIXES = ("/System/Library/", "/usr/lib/")


def _run_output(args: list[str]) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def _linux_needed(path: Path) -> list[str]:
    return _run_output(["patchelf", "--print-needed", str(path)]).split()


def _macos_needed(path: Path) -> list[str]:
    """Mach-O dependency install names, excluding a dylib's own identity entry."""
    lines = _run_output(["otool", "-L", str(path)]).splitlines()[1:]
    entries = [
        line.strip().split(" (compatibility version", 1)[0] for line in lines if line.strip()
    ]
    # Only dylibs have an LC_ID_DYLIB identity entry. Executables and the ggml
    # .so plugins (MH_BUNDLE) start with a real dependency; skipping it would omit
    # that dependency from relocation and the unshipped-dependency check.
    return entries[1:] if path.suffix == ".dylib" else entries


def _macos_rpaths(path: Path) -> list[str]:
    lines = _run_output(["otool", "-l", str(path)]).splitlines()
    rpaths: list[str] = []
    in_rpath = False
    for line in lines:
        stripped = line.strip()
        if stripped == "cmd LC_RPATH":
            in_rpath = True
        elif in_rpath and stripped.startswith("path "):
            rpaths.append(stripped.removeprefix("path ").split(" (offset ", 1)[0])
            in_rpath = False
        elif stripped.startswith("cmd "):
            in_rpath = False
    return rpaths


def _macos_dylib_install_name(path: Path) -> str:
    """The basename other Mach-O objects use to load this dylib.

    CMake's unversioned build-tree symlink resolves to the fully versioned file, while the
    dependency recorded by its consumers is the compatibility-major install name (for example,
    ``libwhisper.1.dylib``). Artifacts must install under the latter because the artifact installer
    creates files, not CMake's symlink chain.
    """

    identities = [line.strip() for line in _run_output(["otool", "-D", str(path)]).splitlines()[1:]]
    if len(identities) != 1:
        raise RuntimeError(f"cannot determine Mach-O dylib install name for {path}: {identities}")
    return Path(identities[0]).name


def _is_system_macos_dependency(name: str) -> bool:
    return name.startswith(_SYSTEM_MACHO_PREFIXES)


def _macos_dependency_source(name: str, owner: Path, build_dir: Path) -> tuple[str, Path] | None:
    """Resolve a non-system Mach-O install name to the build-tree file copied into the bundle."""
    if _is_system_macos_dependency(name):
        return None
    destination_name = Path(name).name
    candidates: list[Path] = []
    if name.startswith("@loader_path/"):
        candidates.append(owner.parent / name.removeprefix("@loader_path/"))
    elif name.startswith("@executable_path/"):
        candidates.append(build_dir / name.removeprefix("@executable_path/"))
    candidates.append(build_dir / destination_name)
    for candidate in candidates:
        if candidate.exists():
            return destination_name, candidate.resolve()
    raise RuntimeError(
        f"cannot make {owner.name} relocatable: dependency {name!r} is neither a macOS system "
        f"library nor present in {build_dir}"
    )


def _runtime_backends(build_dir: Path, platform_key: str) -> list[Path]:
    backends = list(build_dir.glob("libggml-cpu-*.so"))
    if platform_key == "macos-arm64":
        for name in ("libggml-metal.so", "libggml-blas.so"):
            candidate = build_dir / name
            if candidate.is_file():
                backends.append(candidate)
        if not (build_dir / "libggml-metal.so").is_file():
            raise RuntimeError("macos-arm64 artifact requires build/bin/libggml-metal.so")
    if not backends:
        raise RuntimeError(f"{platform_key} artifact has no dynamic CPU backend in {build_dir}")
    return sorted(backends)


def _collect_binary_closure(build_dir: Path, platform_key: str) -> dict[str, Path]:
    server = build_dir / "llama-server"
    if not server.is_file():
        raise FileNotFoundError(f"llama-server not found: {server}")

    ship: dict[str, Path] = {"llama-server": server.resolve()}
    frontier = [server.resolve()]
    for backend in _runtime_backends(build_dir, platform_key):
        if backend.name not in ship:
            ship[backend.name] = backend.resolve()
            frontier.append(backend.resolve())

    while frontier:
        owner = frontier.pop()
        if platform_key == "linux-x86_64":
            dependencies = [(name, build_dir / name) for name in _linux_needed(owner)]
        else:
            dependencies = []
            for name in _macos_needed(owner):
                resolved = _macos_dependency_source(name, owner, build_dir)
                if resolved is not None:
                    dependencies.append(resolved)
        for name, candidate in dependencies:
            if name in ship or any(name.startswith(prefix) for prefix in _EXCLUDED):
                continue
            if candidate.exists():
                ship[name] = candidate.resolve()
                frontier.append(candidate.resolve())
            elif platform_key == "linux-x86_64":
                # System ELF dependencies deliberately remain owned by the target OS.
                continue
            else:  # pragma: no cover - macOS resolution raises a richer error above
                raise RuntimeError(f"missing dependency {name} for {owner}")
    return ship


def _relocate_linux(out_dir: Path, names: list[str]) -> None:
    for name in names:
        subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", str(out_dir / name)], check=True)


def _relocate_macos(out_dir: Path, names: list[str]) -> None:
    shipped = set(names)
    for name in names:
        target = out_dir / name
        for dependency in _macos_needed(target):
            if _is_system_macos_dependency(dependency):
                continue
            dependency_name = Path(dependency).name
            if dependency_name not in shipped:
                raise RuntimeError(
                    f"relocated {name} still depends on unshipped library {dependency!r}"
                )
            replacement = f"@loader_path/{dependency_name}"
            if dependency != replacement:
                subprocess.run(
                    ["install_name_tool", "-change", dependency, replacement, str(target)],
                    check=True,
                )
        if target.suffix == ".dylib":
            subprocess.run(["install_name_tool", "-id", f"@rpath/{name}", str(target)], check=True)
        rpaths = _macos_rpaths(target)
        for rpath in rpaths:
            if rpath != "@loader_path":
                subprocess.run(
                    ["install_name_tool", "-delete_rpath", rpath, str(target)], check=True
                )
        if "@loader_path" not in rpaths:
            subprocess.run(
                ["install_name_tool", "-add_rpath", "@loader_path", str(target)], check=True
            )

    # `install_name_tool` invalidates signatures, so sign only after all rewrites.
    for name in sorted(names, key=lambda item: item == "llama-server"):
        subprocess.run(["codesign", "--force", "--sign", "-", str(out_dir / name)], check=True)

    for name in names:
        target = out_dir / name
        architectures = _run_output(["lipo", "-archs", str(target)]).split()
        if architectures != ["arm64"]:
            raise RuntimeError(f"{name} is not a thin arm64 Mach-O: {architectures}")
        bad_dependencies = [
            dependency
            for dependency in _macos_needed(target)
            if not _is_system_macos_dependency(dependency)
            and not dependency.startswith("@loader_path/")
        ]
        if bad_dependencies:
            raise RuntimeError(f"{name} has non-relocatable dependencies: {bad_dependencies}")
        bad_rpaths = [rpath for rpath in _macos_rpaths(target) if rpath != "@loader_path"]
        if bad_rpaths:
            raise RuntimeError(f"{name} has non-relocatable rpaths: {bad_rpaths}")
        subprocess.run(["codesign", "--verify", "--strict", str(target)], check=True)


def _cmake_values(build_dir: Path) -> dict[str, str]:
    cache = build_dir.parent / "CMakeCache.txt"
    facts: dict[str, str] = {}
    if not cache.is_file():
        return facts
    for line in cache.read_text().splitlines():
        if not line or line.startswith(("#", "//")):
            continue
        name, separator, value = line.partition("=")
        if separator:
            facts[name.split(":", 1)[0]] = value
    return facts


def _source_license(build_dir: Path) -> Path:
    source_root = _cmake_values(build_dir).get("CMAKE_HOME_DIRECTORY")
    license_path = Path(source_root) / "LICENSE" if source_root else None
    if license_path is None or not license_path.is_file():
        raise RuntimeError(
            "cannot locate llama.cpp LICENSE from CMAKE_HOME_DIRECTORY; package only from a "
            "complete CMake build tree"
        )
    return license_path


def _server_provenance(binary: Path) -> dict[str, object]:
    """Read the build number with Chowder's launch parser and capture the upstream commit."""
    from chowder._native import llama_server_build

    build = llama_server_build(str(binary))
    if build is None:
        raise SystemExit(
            "llama-server reports no usable build number (a shallow clone stamps the build-1 "
            "placeholder); rebuild from a full clone before packaging"
        )
    out = subprocess.run([str(binary), "--version"], check=False, capture_output=True, text=True)
    combined = out.stdout + out.stderr
    commit = re.search(r"commit ([0-9a-f]+)", combined)
    return {"llama_build": build, "llama_commit": commit.group(1) if commit else None}


def _cmake_provenance(build_dir: Path) -> dict[str, str]:
    wanted = {
        "BUILD_SHARED_LIBS",
        "CMAKE_BUILD_TYPE",
        # For a CUDA payload this IS the hardware support claim — which GPUs get native SASS and
        # which fall back to JIT'd PTX. Like every other value here it is captured at stage time
        # to retain the exact build recipe. Kernel SASS/PTX coverage can also be
        # inspected from the binary with cuobjdump.
        "CMAKE_CUDA_ARCHITECTURES",
        "CMAKE_CUDA_COMPILER",
        "CMAKE_CXX_COMPILER",
        "CMAKE_OSX_ARCHITECTURES",
        "CMAKE_OSX_DEPLOYMENT_TARGET",
        "GGML_BACKEND_DL",
        "GGML_BLAS",
        "GGML_CPU_ALL_VARIANTS",
        "GGML_CUDA",
        "GGML_METAL",
        "GGML_METAL_EMBED_LIBRARY",
        "GGML_NATIVE",
        "GGML_OPENMP",
        "LLAMA_OPENSSL",
    }
    return {key: value for key, value in _cmake_values(build_dir).items() if key in wanted}


#: Package llama.cpp, whisper.cpp, their separate CUDA backends, or ONNX Runtime CUDA.
SERVER_TARGET = "runtime.llama-server"
CUDA_TARGET = "runtime.llama-cuda-backend"
WHISPER_TARGET = "runtime.whisper-cpp"
WHISPER_CUDA_TARGET = "runtime.whisper-cuda-backend"
ORT_CUDA_TARGET = "runtime.onnxruntime-cuda"

#: Runtime families share immutable layout, publication and RUNPATH handling;
#: build identifiers and licenses differ.
_FAMILY: dict[str, dict[str, str]] = {
    SERVER_TARGET: {"dir": "llama-server", "license": "LICENSE.llama.cpp"},
    CUDA_TARGET: {"dir": "llama-server", "license": "LICENSE.llama.cpp"},
    WHISPER_TARGET: {"dir": "whisper-cpp", "license": "LICENSE.whisper.cpp"},
    WHISPER_CUDA_TARGET: {"dir": "whisper-cpp", "license": "LICENSE.whisper.cpp"},
    ORT_CUDA_TARGET: {"dir": "onnxruntime", "license": "LICENSE.onnxruntime"},
}
_CUDA_TARGETS = frozenset({CUDA_TARGET, WHISPER_CUDA_TARGET, ORT_CUDA_TARGET})


def _expected_selectors(platform_key: str, target_id: str) -> dict[str, str]:
    """Selectors for a platform, from the catalog when it declares one.

    A platform the catalog has never carried is not an error here: staging is what PRODUCES the
    catalog entry, so requiring it first would be circular and no new platform could ever be
    bootstrapped. The key itself is then the authority — which keeps the host check, the part that
    actually prevents packaging a macOS artifact on Linux.
    """

    try:
        return dict(release_catalog().variant(target_id, platform_key).selectors)
    except KeyError:
        os_name, _, arch = platform_key.partition("-")
        if not os_name or not arch:
            raise RuntimeError(
                f"cannot derive selectors from platform key {platform_key!r}"
            ) from None
        return {"os": os_name, "arch": arch}


def _validate_host(platform_key: str, target_id: str = SERVER_TARGET) -> None:
    actual = current_host_selectors()
    expected = _expected_selectors(platform_key, target_id)
    if any(actual.get(name) != value for name, value in expected.items()):
        raise RuntimeError(
            f"cannot package {target_id} {platform_key} on "
            f"{actual.get('os')}/{actual.get('arch')}; expected "
            + "/".join(expected.get(name, "unspecified") for name in ("os", "arch"))
        )


def stage(build_dir: Path, platform_key: str, stage_root: Path) -> tuple[Path, dict[str, Any]]:
    """Copy the required closure flat, relocate it, and return its catalog staging entry."""
    _validate_host(platform_key)
    out_dir = stage_root / platform_key
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    ship = _collect_binary_closure(build_dir, platform_key)
    for name, source in sorted(ship.items()):
        shutil.copy2(source, out_dir / name)
    binary_names = sorted(ship)
    if platform_key == "linux-x86_64":
        _relocate_linux(out_dir, binary_names)
    else:
        _relocate_macos(out_dir, binary_names)
    (out_dir / "llama-server").chmod(0o755)

    license_name = "LICENSE.llama.cpp"
    shutil.copy2(_source_license(build_dir), out_dir / license_name)
    files = [*binary_names, license_name]

    from chowder.runtime.artifact_identity import _hash_file

    entry: dict[str, Any] = _server_provenance(out_dir / "llama-server")
    entry["cmake"] = _cmake_provenance(build_dir)
    entry["files"] = {
        name: {"sha256": _hash_file(str(out_dir / name)), "size": (out_dir / name).stat().st_size}
        for name in sorted(files)
    }
    return out_dir, entry


def _cuda_toolkit_version(build_dir: Path) -> str:
    """The nvcc version the backend was compiled with, from CMake's own record."""

    detected = build_dir.parent / "CMakeFiles"
    for candidate in sorted(detected.glob("*/CMakeCUDACompiler.cmake")):
        for line in candidate.read_text(encoding="utf-8").splitlines():
            if "CMAKE_CUDA_COMPILER_VERSION" in line:
                return line.split('"')[1]
    raise RuntimeError(f"no CUDA compiler version recorded under {detected}")


def stage_cuda(build_dir: Path, platform_key: str, stage_root: Path) -> tuple[Path, dict[str, Any]]:
    """Stage the separable CUDA backend: one file, plus the license its directory must carry.

    Unlike the server there is no dependency closure to ship. ``libggml-cuda.so`` needs
    ``libggml-base.so.0``, which the server has already loaded by the time it dlopens this file,
    and the CUDA runtime libraries, which are deliberately never rehosted. Verified by loading a
    copy whose RUNPATH could not resolve. The RUNPATH is still scrubbed: a build-tree path is a
    leak, not a dependency.
    """

    _validate_host(platform_key, CUDA_TARGET)
    out_dir = stage_root / f"{CUDA_TARGET}-{platform_key}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    name = "libggml-cuda.so"
    source = build_dir / name
    if not source.is_file():
        raise RuntimeError(f"{source} is missing; build it with -DGGML_CUDA=ON --target ggml-cuda")
    # Provenance comes from a server binary in the SAME tree, read with the same parser launch
    # validation uses. This relies on the same-tree build precondition; the server’s reported
    # version does not cryptographically prove the backend’s origin. Catalog hashes
    # separately establish artifact byte identity. The
    # server here is only read, never shipped.
    if not (build_dir / "llama-server").is_file():
        raise RuntimeError(
            f"{build_dir / 'llama-server'} is missing; the CUDA backend's build number is read "
            "from a server built in the same tree, so build the llama-server target too"
        )
    shutil.copy2(source, out_dir / name)
    _relocate_linux(out_dir, [name])

    license_name = "LICENSE.llama.cpp"
    shutil.copy2(_source_license(build_dir), out_dir / license_name)

    from chowder.runtime.artifact_identity import _hash_file

    entry: dict[str, Any] = _server_provenance(build_dir / "llama-server")
    entry["cmake"] = _cmake_provenance(build_dir)
    entry["cuda_toolkit"] = _cuda_toolkit_version(build_dir)
    entry["files"] = {
        item: {
            "sha256": _hash_file(str(out_dir / item)),
            "size": (out_dir / item).stat().st_size,
        }
        for item in sorted((name, license_name))
    }
    return out_dir, entry


def _soname(path: Path) -> str:
    """The name `DT_NEEDED` will ask for. Artifacts install under this, not under the versioned
    filename, because the installer places files by name and creates no symlinks."""

    match = re.search(r"SONAME.*\[([^\]]+)\]", _run_output(["readelf", "-d", str(path)]))
    return match.group(1) if match else path.name


def _whisper_provenance(build_dir: Path) -> dict[str, Any]:
    """Identify the build from its own CMake cache. Unlike llama there is no server binary whose
    embedded build number can be parsed, so the configured project version is the authority."""

    values = _cmake_values(build_dir)
    version = values.get("CMAKE_PROJECT_VERSION")
    if not version:
        raise RuntimeError(
            "cannot read CMAKE_PROJECT_VERSION; package only from a complete whisper.cpp "
            "CMake build tree (pass the tree's bin/ directory as --build-dir)"
        )
    return {"whisper_cpp_version": version, "ggml_version": values.get("GGML_VERSION", "")}


def _stage_whisper_common(
    build_dir: Path, platform_key: str, stage_root: Path, target_id: str
) -> tuple[Path, dict[str, Any], list[str]]:
    """Shared setup: validate the host, make a clean staging dir, and copy the license."""

    _validate_host(platform_key, target_id)
    out_dir = stage_root / f"{target_id}-{platform_key}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    license_name = _FAMILY[target_id]["license"]
    shutil.copy2(_source_license(build_dir), out_dir / license_name)
    return out_dir, _whisper_provenance(build_dir), [license_name]


def stage_whisper(
    build_dir: Path, platform_key: str, stage_root: Path
) -> tuple[Path, dict[str, Any]]:
    """Stage the whisper.cpp runtime bundle: the linked libraries plus every CPU backend.

    ``build_dir`` is the build tree's ``bin/`` directory, matching the llama convention. ggml
    installs the two kinds of library to different places — the ones the loader links to
    ``src``/``ggml/src``, the runtime-loadable backends to ``bin`` — and both must ship, flat, in
    one directory. Core libraries land under their ELF SONAME or Mach-O install name because the
    artifact installer creates no build-tree symlinks.
    """

    out_dir, entry, names = _stage_whisper_common(
        build_dir, platform_key, stage_root, WHISPER_TARGET
    )
    root = build_dir.parent
    library_suffix = ".dylib" if platform_key == "macos-arm64" else ".so"
    linked = [
        root / "src" / f"libwhisper{library_suffix}",
        root / "ggml" / "src" / f"libggml{library_suffix}",
        root / "ggml" / "src" / f"libggml-base{library_suffix}",
    ]
    for link in linked:
        if not link.is_file() and not link.is_symlink():
            raise RuntimeError(f"{link} is missing; build with -DBUILD_SHARED_LIBS=ON")
        real = link.resolve()
        name = _macos_dylib_install_name(real) if platform_key == "macos-arm64" else _soname(real)
        shutil.copy2(real, out_dir / name)
        names.append(name)
    for backend in _runtime_backends(build_dir, platform_key):
        shutil.copy2(backend, out_dir / backend.name)
        names.append(backend.name)
    # Relocate versioned SONAME files too; they do not necessarily end in `.so`.
    binary_names = [name for name in names if not name.startswith("LICENSE")]
    if platform_key == "macos-arm64":
        _relocate_macos(out_dir, binary_names)
    else:
        _relocate_linux(out_dir, binary_names)
    entry["cmake"] = _cmake_provenance(build_dir)
    entry["files"] = _staged_files(out_dir, names)
    return out_dir, entry


def stage_media_bundle(
    bundle: Path, platform_key: str, stage_root: Path
) -> tuple[Path, dict[str, Any]]:
    """Package the approved, already-relocated continuation closure without rebuilding GGML."""
    from chowder.whisper import media_runtime

    _validate_host(platform_key, WHISPER_TARGET)
    manifest = media_runtime.verify(bundle)
    if manifest["variant"] != platform_key:
        raise ValueError("media bundle platform does not match requested artifact")
    media_runtime.audit_links(bundle, platform_key)
    root = Path(__file__).resolve().parents[1]
    media_runtime.load_inputs(media_runtime.input_catalog(root), bundle, platform_key)
    out_dir = stage_root / f"{WHISPER_TARGET}-{platform_key}"
    out_dir.mkdir(parents=True, exist_ok=False)
    for name in manifest["files"]:
        shutil.copyfile(bundle / name, out_dir / name)
    entry = {
        "whisper_cpp_version": "1.8.3",
        "media_window_abi": manifest["abi"],
        "upstream_revision": manifest["upstream_revision"],
        "patch_sha256": manifest["patch_sha256"],
        "input_catalog_sha256": manifest["release_catalog_sha256"],
        "compiler": manifest["compiler"],
        "files": _staged_files(out_dir, sorted(manifest["files"])),
    }
    return out_dir, entry


def stage_whisper_cuda(
    build_dir: Path, platform_key: str, stage_root: Path
) -> tuple[Path, dict[str, Any]]:
    """Stage whisper's separable CUDA backend — one file, plus the license its directory carries.

    It needs ``libggml-base.so.0``, which the bundle has already loaded by the time this file is
    dlopened, and the CUDA runtime libraries, which are deliberately never rehosted.
    """

    out_dir, entry, names = _stage_whisper_common(
        build_dir, platform_key, stage_root, WHISPER_CUDA_TARGET
    )
    name = "libggml-cuda.so"
    source = build_dir / name
    if not source.is_file():
        raise RuntimeError(f"{source} is missing; build it with -DGGML_CUDA=ON")
    shutil.copy2(source, out_dir / name)
    names.append(name)
    _relocate_linux(out_dir, [name])
    entry["cmake"] = _cmake_provenance(build_dir)
    entry["cuda_toolkit"] = _cuda_toolkit_version(build_dir)
    entry["files"] = _staged_files(out_dir, names)
    return out_dir, entry


#: The runtime directory tools/build_onnxruntime_cuda_runtime.sh writes, by catalog role.
_ORT_FILES = {
    "libonnxruntime.so.1.26.0": "runtime",
    "libonnxruntime_providers_shared.so": "library",
    "libonnxruntime_providers_cuda.so": "backend",
    "LICENSE.onnxruntime": "license",
    "ThirdPartyNotices.onnxruntime.txt": "license",
}


def stage_onnxruntime_cuda(
    build_dir: Path, platform_key: str, stage_root: Path
) -> tuple[Path, dict[str, Any]]:
    """Stage the ONNX Runtime CUDA runtime: the wheel's core runtime and provider bridge, the
    plan-cache CUDA provider, and ONNX Runtime's license and notices.

    ``build_dir`` is the build script's output directory. Its ``build-info.json`` is the
    provenance: the pinned ONNX Runtime commit, the patch and wheel digests, the CUDA toolkit and
    the CMake options. Nothing is relocated: like the stock provider, the build carries no RUNPATH
    and finds the CUDA libraries Chowder preloads from the ``[cuda]`` wheels.
    """

    _validate_host(platform_key, ORT_CUDA_TARGET)
    info = json.loads((build_dir / "build-info.json").read_text(encoding="utf-8"))
    out_dir = stage_root / f"{ORT_CUDA_TARGET}-{platform_key}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for name in _ORT_FILES:
        source = build_dir / name
        if not source.is_file():
            raise RuntimeError(f"{source} is missing; run tools/build_onnxruntime_cuda_runtime.sh")
        shutil.copy2(source, out_dir / name)
    if "RUNPATH" in _run_output(
        ["readelf", "-d", str(out_dir / "libonnxruntime_providers_cuda.so")]
    ):
        raise RuntimeError("the CUDA provider carries a RUNPATH; the stock provider has none")
    entry: dict[str, Any] = {
        key: info[key]
        for key in (
            "onnxruntime_version",
            "onnxruntime_commit",
            "patch",
            "patch_sha256",
            "wheel",
            "wheel_sha256",
            "cuda_toolkit",
            "cudnn_headers",
            "compiler",
            "cmake",
        )
    }
    entry["files"] = _staged_files(out_dir, sorted(_ORT_FILES))
    return out_dir, entry


def _staged_files(out_dir: Path, names: list[str]) -> dict[str, dict[str, Any]]:
    from chowder.runtime.artifact_identity import _hash_file

    return {
        name: {"sha256": _hash_file(str(out_dir / name)), "size": (out_dir / name).stat().st_size}
        for name in sorted(names)
    }


def _artifact_root(target_id: str, platform_key: str, entry: dict[str, Any]) -> str:
    """The reusable semantic directory one staged variant publishes into."""

    family = _FAMILY[target_id]["dir"]
    # What identifies a build differs by family — llama.cpp is versioned by build number, whisper
    # by release — but the SHAPE does not: the identifier is the ABI boundary, because an
    # accelerator backend is loaded through ggml's un-negotiated registration interface and is
    # only valid against the runtime built beside it.
    if target_id in (SERVER_TARGET, CUDA_TARGET):
        version = f"build-{entry['llama_build']}"
    elif target_id == ORT_CUDA_TARGET:
        # The patch is part of the ABI-relevant identity: one ONNX Runtime release may carry
        # several provider builds over time, each a sibling under its own patch name.
        version = f"{entry['onnxruntime_version']}-{Path(entry['patch']).stem}"
    else:
        version = str(entry["whisper_cpp_version"])
    leaf = platform_key
    if target_id in _CUDA_TARGETS:
        # The CUDA major qualifies the leaf, so a CUDA 13 backend is a sibling leaf rather than a
        # second build root.
        major = str(entry["cuda_toolkit"]).split(".")[0]
        leaf = f"cuda{major}-{platform_key}"
    return f"artifacts/runtimes/{family}/{version}/{leaf}"


def _artifact_path(
    target_id: str,
    platform_key: str,
    entry: dict[str, Any],
    name: str,
    sha256: str,
) -> str:
    """Return one immutable object path, sharing identical license bytes across install groups."""

    family = _FAMILY[target_id]
    root = (
        f"artifacts/runtimes/{family['dir']}/licenses"
        if name == family["license"] or _ORT_FILES.get(name) == "license"
        else _artifact_root(target_id, platform_key, entry)
    )
    return f"{root}/sha256/{sha256}/{name}"


def _write_json(path: Path, manifest: dict[str, Any]) -> None:
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    atomic_write(path, lambda staging: staging.write_text(payload, encoding="utf-8"))


def _catalog_variant(
    platform_key: str, entry: dict[str, Any], target_id: str = SERVER_TARGET
) -> ReleaseVariant:
    """Require the staged closure to equal the installed package's immutable catalog entry."""

    variant = release_catalog().variant(target_id, platform_key)
    # Select the identifier by target so two missing values cannot compare equal.
    identifier = {
        SERVER_TARGET: "llama_build",
        CUDA_TARGET: "llama_build",
        ORT_CUDA_TARGET: "patch_sha256",
    }.get(target_id, "whisper_cpp_version")
    expected_build = variant.metadata.get(identifier)
    if expected_build is None or entry.get(identifier) != expected_build:
        raise RuntimeError(
            f"staged {identifier} {entry.get(identifier)!r} does not match catalog "
            f"{identifier} {expected_build!r} for {target_id} {platform_key}"
        )
    expected_files = {
        item.install_name: {"sha256": item.sha256, "size": item.size} for item in variant.files
    }
    if entry.get("files") != expected_files:
        raise RuntimeError(
            f"staged {target_id} {platform_key} closure does not match the packaged release catalog"
        )
    return variant


def _fragment(
    platform_key: str, entry: dict[str, Any], target_id: str = SERVER_TARGET
) -> dict[str, Any]:
    """Write a paste-ready catalog variant from the closure that was actually staged."""

    catalog = release_catalog()
    selectors = _expected_selectors(platform_key, target_id)
    files = entry["files"]
    if not isinstance(files, dict):
        raise ValueError(f"staged {target_id} entry has no files mapping")
    metadata: dict[str, Any] = {"cmake": entry.get("cmake", {})}
    if target_id in (SERVER_TARGET, CUDA_TARGET):
        metadata["llama_build"] = entry["llama_build"]
        metadata["llama_commit"] = entry.get("llama_commit")
    elif target_id == ORT_CUDA_TARGET:
        for key in (
            "onnxruntime_version",
            "onnxruntime_commit",
            "patch",
            "patch_sha256",
            "wheel",
            "wheel_sha256",
            "cudnn_headers",
            "compiler",
        ):
            metadata[key] = entry[key]
    else:
        metadata["whisper_cpp_version"] = entry["whisper_cpp_version"]
        if entry.get("ggml_version"):
            metadata["ggml_version"] = entry["ggml_version"]
        for key in (
            "media_window_abi",
            "upstream_revision",
            "patch_sha256",
            "input_catalog_sha256",
            "compiler",
        ):
            if key in entry:
                metadata[key] = entry[key]
    if target_id in _CUDA_TARGETS:
        metadata["cuda_toolkit"] = entry["cuda_toolkit"]
    return {
        "chowder_version": catalog.chowder_version,
        "target": target_id,
        "variant": {
            "id": platform_key,
            "selectors": selectors,
            "metadata": metadata,
            "files": [
                {
                    "path": _artifact_path(target_id, platform_key, entry, name, item["sha256"]),
                    "install_name": name,
                    "role": _fragment_file_role(name, target_id),
                    "sha256": item["sha256"],
                    "size": item["size"],
                    "executable": name == "llama-server",
                    "source": {"type": "bucket"},
                }
                for name, item in sorted(files.items())
            ],
        },
    }


def _fragment_file_role(name: str, target_id: str = SERVER_TARGET) -> str:
    if target_id == ORT_CUDA_TARGET:
        return _ORT_FILES[name]
    if name == "llama-server":
        return "executable"
    if name == _FAMILY[target_id]["license"]:
        return "license"
    # A ggml backend is dlopened by path; a core library is resolved by the loader through
    # DT_NEEDED. The distinction matters because consumers select the accelerator by role.
    if name.startswith(("libggml-cpu", "libggml-cuda", "libggml-metal", "libggml-blas")):
        return "backend"
    if target_id in (WHISPER_TARGET, WHISPER_CUDA_TARGET):
        return "library"
    return "backend"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--build-dir", type=Path)
    inputs.add_argument("--media-bundle", type=Path, help="verified Local continuation bundle")
    parser.add_argument(
        "--target",
        default=SERVER_TARGET,
        choices=tuple(_FAMILY),
        help="which runtime artifact to package from this build tree",
    )
    catalog_targets = release_catalog().targets
    known_platforms = tuple(
        sorted(
            {"linux-x86_64"}
            | {
                variant.id
                for target_id in _FAMILY
                if target_id in catalog_targets
                for variant in catalog_targets[target_id].variants
            }
        )
    )
    parser.add_argument("--platform", required=True, choices=known_platforms)
    parser.add_argument("--stage", required=True, type=Path)
    args = parser.parse_args()

    stage_root = args.stage.expanduser().resolve()
    stagers = {
        CUDA_TARGET: stage_cuda,
        WHISPER_TARGET: stage_whisper,
        WHISPER_CUDA_TARGET: stage_whisper_cuda,
        ORT_CUDA_TARGET: stage_onnxruntime_cuda,
    }
    if args.media_bundle is not None:
        if args.target != WHISPER_TARGET:
            parser.error("--media-bundle requires --target runtime.whisper-cpp")
        out_dir, entry = stage_media_bundle(args.media_bundle.resolve(), args.platform, stage_root)
    elif args.target in stagers:
        build_dir = args.build_dir.expanduser().resolve()
        out_dir, entry = stagers[args.target](build_dir, args.platform, stage_root)
    else:
        build_dir = args.build_dir.expanduser().resolve()
        out_dir, entry = stage(build_dir, args.platform, stage_root)
    fragment_path = stage_root / f"{args.target}-{args.platform}.release-fragment.json"
    _write_json(fragment_path, _fragment(args.platform, entry, args.target))

    total = sum(file["size"] for file in entry["files"].values())
    if args.target in (SERVER_TARGET, CUDA_TARGET):
        identity = f"build {entry['llama_build']}"
    elif args.target == ORT_CUDA_TARGET:
        identity = f"onnxruntime {entry['onnxruntime_version']} + {entry['patch']}"
    else:
        identity = f"whisper.cpp {entry['whisper_cpp_version']}"
    print(f"staged {len(entry['files'])} files ({total / 1e6:.1f} MB) {identity} -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
