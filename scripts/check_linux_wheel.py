#!/usr/bin/env python3
"""Qualify a repaired Linux wheel against its pinned reader-runtime prefix.

Run on Linux with binutils installed. This checks ELF provenance and relocation,
not compatibility with an older host; that still requires testing on that host.
The wheel and prefix are trusted build artifacts, not arbitrary uploaded files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def _run(*command: str) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def _build_id(path: Path) -> str:
    ids: list[str] = re.findall(r"Build ID: ([0-9a-f]+)", _run("readelf", "-n", str(path)))
    if len(ids) != 1:
        raise ValueError(f"expected one ELF build ID: {path}")
    return ids[0]


def _pinned_build_ids(prefix: Path) -> dict[str, str]:
    record = json.loads((prefix / "share/chowder-native-reader/build.json").read_text())
    if record["system"] != "Linux":
        raise ValueError("reader runtime must be built for Linux")
    identities = {}
    for name, expected in record["libraries"].items():
        if Path(name).name != name:
            raise ValueError(f"invalid runtime library name: {name}")
        path = prefix / "lib" / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"reader runtime checksum mismatch: {name}")
        # The upstream JPEG build also installs its separate libjpeg API.
        # Chowder links TurboJPEG only; its implementation is self-contained.
        # Do not require shipping an unused, unloaded companion library.
        if name.startswith("libjpeg.so."):
            continue
        identities[_build_id(path)] = name
    if not identities:
        raise ValueError("empty reader runtime library inventory")
    return identities


def _check_dynamic(path: Path, root: Path) -> None:
    dynamic = _run("readelf", "-d", str(path))
    for tag, value in re.findall(r"\((NEEDED|RPATH|RUNPATH)\).*?\[(.*?)\]", dynamic):
        if tag == "NEEDED":
            if "/" in value:
                raise ValueError(f"absolute or relative dependency path in {path.name}: {value}")
        else:
            for entry in value.split(":"):
                relative = re.fullmatch(r"(?:\$ORIGIN|\$\{ORIGIN\})(/.*)?", entry)
                if relative is None or not (
                    path.parent / (relative.group(1) or "/").removeprefix("/")
                ).resolve().is_relative_to(root):
                    raise ValueError(f"non-relocatable loader path in {path.name}: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--runtime-prefix", type=Path, required=True)
    args = parser.parse_args()
    pinned = _pinned_build_ids(args.runtime_prefix.resolve())
    wheel = args.wheel.resolve()
    with tempfile.TemporaryDirectory(prefix="chowder-linux-wheel-check-") as temporary:
        root = Path(temporary).resolve()
        with zipfile.ZipFile(wheel) as archive:
            native_files = [name for name in archive.namelist() if ".so" in Path(name).suffixes]
            extensions = [name for name in native_files if name.startswith("chowder/_native")]
            if len(extensions) != 1:
                raise ValueError("expected exactly one chowder._native extension")
            for name in native_files:
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError(f"invalid wheel member: {name}")
                archive.extract(name, root)

        found = {}
        for name in native_files:
            path = root / name
            _check_dynamic(path, root)
            found[_build_id(path)] = name
        missing = [name for identity, name in pinned.items() if identity not in found]
        if missing:
            raise ValueError(f"wheel omitted or substituted pinned runtime libraries: {missing}")
        # A runtime with NVDEC headers sizes decoder lanes by NVDEC engines;
        # without the probe compiled in, NVIDIA hosts keep one decoder a video.
        nvcodec = args.runtime_prefix / "include/ffnvcodec/dynlink_loader.h"
        if nvcodec.is_file() and b"cuvidGetDecoderCaps" not in (root / extensions[0]).read_bytes():
            raise ValueError("chowder._native lacks the NVDEC engine probe")

        # Build IDs survive patchelf's SONAME/RPATH repair. Verify the source
        # libraries' full hashes above, then require those exact build identities
        # in the repaired closure. This is a provenance guard, not a signature.
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("LD_", "DYLD_")) and key != "PYTHONPATH"
        }
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                """
import importlib.util
import pathlib
import sys

spec = importlib.util.spec_from_file_location('_native', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
mapped = {
    line.split(maxsplit=5)[-1].strip()
    for line in pathlib.Path('/proc/self/maps').read_text().splitlines()
}
missing = set(sys.argv[2:]) - mapped
if missing:
    raise RuntimeError(f'pinned libraries not loaded from the wheel: {sorted(missing)}')
""",
                str(root / extensions[0]),
                *(str(root / found[identity]) for identity in pinned),
            ],
            check=True,
            env=env,
        )
    print(f"Linux wheel preserves pinned runtime builds and imports in isolation: {wheel.name}")


if __name__ == "__main__":
    main()
