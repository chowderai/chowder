"""The release-set metadata gate: every platform's wheel must advertise the same package."""

import subprocess
import sys
import zipfile
from pathlib import Path

CHECKER = Path(__file__).resolve().parents[1] / "scripts/check_release_metadata.py"
PLATFORMS = ("manylinux_2_28_x86_64", "macosx_11_0_arm64")
BASE_EXTRAS = ("cuda",)


def _metadata(extras: tuple[str, ...], requires: tuple[str, ...]) -> str:
    lines = [
        "Metadata-Version: 2.4",
        "Name: chowder",
        "Version: 0.0.1",
        "Summary: test",
        "Requires-Python: >=3.12",
        "License-Expression: Apache-2.0",
        *(f"Requires-Dist: {requirement}" for requirement in requires),
        *(f"Provides-Extra: {extra}" for extra in extras),
    ]
    return "\n".join(lines) + "\n\n# README\n"


def _check(tmp_path: Path, **macos: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
    linux = {
        "extras": BASE_EXTRAS,
        "requires": ("numpy>=1.26", "boto3>=1.35", "polars>=1.0", "pandas>=2.0"),
    }
    wheels = []
    for platform, fields in zip(PLATFORMS, (linux, {**linux, **macos}), strict=True):
        wheel = tmp_path / f"chowder-0.0.1-cp312-abi3-{platform}.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("chowder-0.0.1.dist-info/METADATA", _metadata(**fields))
        wheels.append(str(wheel))
    return subprocess.run(
        [sys.executable, str(CHECKER), *wheels], capture_output=True, text=True, check=False
    )


def test_identical_release_set_passes(tmp_path):
    result = _check(tmp_path)
    assert result.returncode == 0, result.stderr


def test_an_extra_only_one_platform_advertises_fails(tmp_path):
    result = _check(tmp_path, extras=(*BASE_EXTRAS, "dev"))
    assert result.returncode == 1
    assert "Provides-Extra differs" in result.stderr


def test_a_base_requirement_differing_by_platform_fails(tmp_path):
    result = _check(tmp_path, requires=("numpy>=1.26", "boto3>=1.40", "polars>=1.0", "pandas>=2.0"))
    assert result.returncode == 1
    assert "Requires-Dist differs" in result.stderr


def test_a_missing_required_extra_fails(tmp_path):
    result = _check(tmp_path, extras=())
    assert result.returncode == 1
    assert "missing extras ['cuda']" in result.stderr
