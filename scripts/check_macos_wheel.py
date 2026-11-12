#!/usr/bin/env python3
"""Check bundled native linkage, the macOS floor, and optional model runtimes."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def _run(*command: str) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def _rpaths(load_commands: str) -> list[str]:
    lines = load_commands.splitlines()
    result: list[str] = []
    for index, line in enumerate(lines):
        if line.strip() != "cmd LC_RPATH":
            continue
        for candidate in lines[index + 1 : index + 6]:
            fields = candidate.strip().split()
            if fields[:1] == ["path"] and len(fields) >= 2:
                result.append(fields[1])
                break
    return result


def _minimum_versions(load_commands: str) -> list[tuple[int, ...]]:
    """Read both current and legacy Mach-O deployment commands, including fat slices."""
    versions = []
    version_key = None
    for line in load_commands.splitlines():
        fields = line.strip().split()
        if fields[:1] == ["cmd"]:
            version_key = {"LC_BUILD_VERSION": "minos", "LC_VERSION_MIN_MACOSX": "version"}.get(
                fields[1]
            )
        elif version_key is not None and fields[:1] == [version_key]:
            versions.append(tuple(int(part) for part in fields[1].split(".")))
    return versions


def _version(value: str) -> tuple[int, int, int]:
    parts = tuple(int(part) for part in value.split("."))
    if not 1 <= len(parts) <= 3 or any(part < 0 for part in parts):
        raise ValueError(f"invalid macOS version: {value}")
    return (*parts, *(0 for _ in range(3 - len(parts))))


def _dependencies(load_commands: str) -> list[str]:
    dependencies = []
    dependency = False
    for line in load_commands.splitlines():
        fields = line.strip().split()
        if fields[:1] == ["cmd"]:
            dependency = fields[1] in {
                "LC_LOAD_DYLIB",
                "LC_LOAD_WEAK_DYLIB",
                "LC_REEXPORT_DYLIB",
                "LC_LAZY_LOAD_DYLIB",
                "LC_LOAD_UPWARD_DYLIB",
            }
        elif dependency and fields[:1] == ["name"]:
            dependencies.append(line.strip()[5:].split(" (offset ", 1)[0])
    return dependencies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--deployment-target", default="11.0")
    args = parser.parse_args()
    floor = _version(args.deployment_target)
    wheel = args.wheel.resolve()
    if not wheel.is_file():
        raise SystemExit(f"wheel does not exist: {wheel}")
    tags = re.findall(r"macosx_(\d+)_(\d+)_", wheel.name)
    if not tags or any(_version(".".join(tag)) > floor for tag in tags):
        raise SystemExit(f"wheel tag does not support macOS {args.deployment_target}: {wheel.name}")
    floor = min(floor, *(_version(".".join(tag)) for tag in tags))

    with tempfile.TemporaryDirectory(prefix="chowder-wheel-check.") as temporary:
        root = Path(temporary)
        with zipfile.ZipFile(wheel) as archive:
            extensions = [
                name
                for name in archive.namelist()
                if name.startswith("chowder/_native") and name.endswith(".so")
            ]
            if len(extensions) != 1:
                raise SystemExit(
                    f"expected exactly one chowder._native extension, found {len(extensions)}"
                )
            # The FFmpeg closure is now part of the wheel. Extract it alongside
            # the extension so this checks relocation rather than a bare .so.
            native_files = [name for name in archive.namelist() if name.endswith((".dylib", ".so"))]
            for name in native_files:
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    raise SystemExit(f"invalid wheel member: {name}")
                archive.extract(name, root)
        extension = root / extensions[0]

        dependencies = _run("otool", "-L", str(extension))
        if "libMNN.dylib" in dependencies:
            raise SystemExit("chowder._native must not load libMNN.dylib at import time")

        undefined = _run("nm", "-u", str(extension))
        if re.search(r"__ZNK?3MNN", undefined):
            raise SystemExit("chowder._native contains eagerly resolved MNN C++ symbols")

        for name in native_files:
            native = root / name
            load_commands = _run("otool", "-l", str(native))
            versions = _minimum_versions(load_commands)
            if not versions or any(_version(".".join(map(str, v))) > floor for v in versions):
                raise SystemExit(f"{name} requires a newer or unknown macOS version: {versions}")
            absolute_rpaths = [path for path in _rpaths(load_commands) if path.startswith("/")]
            if absolute_rpaths:
                raise SystemExit(
                    f"{name} contains absolute build-environment RPATHs: {absolute_rpaths}"
                )
            # LC_ID_DYLIB is the library's identity, not a dependency to load.
            # Maturin may use a synthetic absolute ID while all imports are relative.
            for dependency in _dependencies(load_commands):
                if dependency.startswith("/") and not dependency.startswith(
                    ("/usr/lib/", "/System/Library/")
                ):
                    raise SystemExit(f"{name} has an external native dependency: {dependency}")

        # Import the extracted extension directly, before the wheel's runtime dependencies are
        # installed. Optional model runtimes must remain lazy: importing Chowder
        # must not require MNN when that backend has not been selected.
        import_code = """
import importlib.util
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("_native", path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot create extension spec for {path}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
"""
        subprocess.run(
            [sys.executable, "-I", "-c", import_code, str(extension)],
            check=True,
            env={
                key: value
                for key, value in os.environ.items()
                if not key.startswith("DYLD_") and key != "PYTHONPATH"
            },
        )

    print(f"macOS wheel native linkage is portable: {wheel.name}")


if __name__ == "__main__":
    main()
