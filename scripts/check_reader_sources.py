#!/usr/bin/env python3
"""Verify wheel delivery of the pinned native reader sources, recipe and notices.

This complements platform-specific loader checks; source presence alone does
not prove which libraries were linked or legal suitability for an application.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import cast

from build_reader_runtime import NVCODEC_NOTICE_HEADERS, SOURCES

PREFIX = "chowder/reader-sources/"
REQUIRED = (
    "build.json",
    "build_reader_runtime.py",
    "ffmpeg-config.h",
    "ffmpeg-config.mak",
    "ffmpeg/COPYING.LGPLv2.1",
    "dav1d/COPYING",
    "jpeg/LICENSE.md",
    "jpeg/README.ijg",
    "notices/README.txt",
    "notices/bzip2.txt",
    *(f"nvcodec/include/ffnvcodec/{name}" for name in NVCODEC_NOTICE_HEADERS),
)


def check(wheel: Path) -> dict[str, str]:
    with zipfile.ZipFile(wheel) as archive:
        members = [name for name in archive.namelist() if name.startswith(PREFIX)]
        if len(members) != len(set(members)):
            raise ValueError("duplicate reader source payload member")
        for name in REQUIRED:
            if PREFIX + name not in members or archive.getinfo(PREFIX + name).file_size == 0:
                raise ValueError(f"missing reader source/notice: {name}")
        record = json.loads(archive.read(PREFIX + "build.json"))
        if record["sources"] != {name: list(spec) for name, spec in SOURCES.items()}:
            raise ValueError("reader source manifest does not match pinned build recipe")
        hashes = {}
        for name, (_, expected, _) in SOURCES.items():
            candidates = [
                member
                for member in members
                if member.startswith(PREFIX + name + "/")
                and member.endswith((".tar.gz", ".tar.xz", ".tar.bz2"))
            ]
            if len(candidates) != 1:
                raise ValueError(f"expected exactly one corresponding source archive for {name}")
            with cast(zipfile.ZipExtFile, archive.open(candidates[0])) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"reader source checksum mismatch: {name}")
            hashes[name] = actual
        recipe = Path(__file__).with_name("build_reader_runtime.py").read_bytes()
        if archive.read(PREFIX + "build_reader_runtime.py") != recipe:
            raise ValueError("wheel contains a different reader build recipe")
        return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    print(json.dumps({"reader_sources": check(args.wheel)}, sort_keys=True))


if __name__ == "__main__":
    main()
