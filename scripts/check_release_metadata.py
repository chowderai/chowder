#!/usr/bin/env python3
"""Check that the release wheels form one consistent, publishable set (no upload).

Pass every wheel of the release. Each must be a cp312-abi3 wheel for a supported platform tag, and
all must carry identical core metadata (name, version, Python floor, licence, dependencies and
extras), so the PyPI page and `pip install chowder[...]` behave the same on every platform. Run
`twine check` separately for README rendering.

    python scripts/check_release_metadata.py dist/*.whl
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from email.message import Message
from email.parser import Parser
from pathlib import Path

# The platforms a release ships, by wheel tag. Linux follows the manylinux_2_28 policy
# (wheel-manylinux.yml); macOS follows build_reader_runtime.py's default deployment target.
REQUIRED_PLATFORMS = {"manylinux_2_28_x86_64", "macosx_11_0_arm64"}
REQUIRED_EXTRAS = {"cuda"}
# Fields that must agree across platforms. Environment markers keep Linux and macOS dependency
# lists identical in metadata even where they resolve differently.
SHARED_FIELDS = ("Name", "Version", "Requires-Python", "License-Expression", "Summary")


def _metadata(wheel: Path) -> Message:
    with zipfile.ZipFile(wheel) as archive:
        names = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            raise SystemExit(f"{wheel.name}: expected one METADATA, found {names}")
        return Parser().parsestr(archive.read(names[0]).decode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels", nargs="+", type=Path)
    wheels = parser.parse_args().wheels
    errors: list[str] = []
    platforms: set[str] = set()
    reference: tuple[Path, Message] | None = None
    for wheel in wheels:
        parts = wheel.name.removesuffix(".whl").split("-")
        if len(parts) != 5 or parts[2:4] != ["cp312", "abi3"]:
            errors.append(f"{wheel.name}: expected a cp312-abi3 wheel")
            continue
        platforms.update(parts[4].split("."))
        meta = _metadata(wheel)
        if meta["Name"] != "chowder":
            errors.append(f"{wheel.name}: Name is {meta['Name']!r}")
        if meta["Requires-Python"] != ">=3.12":
            errors.append(f"{wheel.name}: Requires-Python is {meta['Requires-Python']!r}")
        if meta["License-Expression"] != "Apache-2.0":
            errors.append(f"{wheel.name}: License-Expression is {meta['License-Expression']!r}")
        extras = set(meta.get_all("Provides-Extra") or [])
        if missing := REQUIRED_EXTRAS - extras:
            errors.append(f"{wheel.name}: missing extras {sorted(missing)}")
        if not (meta.get_payload() or "").strip():
            errors.append(f"{wheel.name}: empty long description (README)")
        if reference is None:
            reference = (wheel, meta)
            continue
        first, first_meta = reference
        for field in SHARED_FIELDS:
            if meta[field] != first_meta[field]:
                errors.append(
                    f"{field} differs: {first.name}={first_meta[field]!r}, "
                    f"{wheel.name}={meta[field]!r}"
                )
        # Requires-Dist carries each extra's requirements as `extra == "..."` markers, so comparing
        # both lists makes `pip install chowder[...]` resolve the same on every platform.
        for field in ("Provides-Extra", "Requires-Dist"):
            if sorted(meta.get_all(field) or []) != sorted(first_meta.get_all(field) or []):
                errors.append(f"{field} differs between {first.name} and {wheel.name}")
    if missing_platforms := REQUIRED_PLATFORMS - platforms:
        errors.append(f"no wheel for {sorted(missing_platforms)}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)
    assert reference is not None
    meta = reference[1]
    print(
        f"{meta['Name']} {meta['Version']} ({meta['License-Expression']}, Python "
        f"{meta['Requires-Python']}): {len(wheels)} wheels, platforms {sorted(platforms)}"
    )


if __name__ == "__main__":
    main()
