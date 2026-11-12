"""Portable tests for the release wheel's bundled-library and platform gates."""

import runpy
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

CHECKER = Path(__file__).resolve().parents[1] / "scripts/check_macos_wheel.py"


def test_deployment_command_versions():
    check = runpy.run_path(str(CHECKER))
    assert check["_minimum_versions"]("""
Load command 0
 cmd LC_BUILD_VERSION
 platform 1
 minos 11.0
 sdk 15.0
 ntools 1
 tool LD
 version 1167.5
Load command 1
 cmd LC_ID_DYLIB
 current version 14.0
Load command 2
 cmd LC_VERSION_MIN_MACOSX
 version 10.13.6
 sdk 14.0
""") == [(11, 0), (10, 13, 6)]
    assert check["_version"]("11") == check["_version"]("11.0.0")
    assert check["_version"]("11.0.1") > check["_version"]("11.0")
    assert check["_dependencies"]("""
cmd LC_ID_DYLIB
name /DLC/package/libavcodec.dylib (offset 24)
cmd LC_LOAD_DYLIB
name @loader_path/libavutil.dylib (offset 24)
cmd LC_LOAD_WEAK_DYLIB
name /usr/lib/libSystem.B.dylib (offset 24)
""") == ["@loader_path/libavutil.dylib", "/usr/lib/libSystem.B.dylib"]


@pytest.mark.parametrize("failure", [None, "floor", "rpath", "external", "mnn", "tag"])
def test_bundled_wheel_gate(tmp_path, monkeypatch, failure):
    check = runpy.run_path(str(CHECKER))
    main = check["main"]
    extension = "chowder/_native.abi3.so"
    library = "chowder.dylibs/libavcodec.dylib"
    tag = "14_0" if failure == "tag" else "11_0"
    wheel = tmp_path / f"chowder-0.0.1-cp312-abi3-macosx_{tag}_arm64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(extension, b"extension")
        archive.writestr(library, b"library")
    monkeypatch.setattr(sys, "argv", [str(CHECKER), str(wheel)])
    monkeypatch.setenv("DYLD_LIBRARY_PATH", "/must/not/help/import")
    calls = []

    def run(*command):
        path = Path(command[-1])
        if command[:2] == ("nm", "-u"):
            return "__ZN3MNN6TensorE" if failure == "mnn" else "_PyObject_Call"
        if command[:2] == ("otool", "-L"):
            dependency = (
                "/opt/build/libavcodec.dylib"
                if failure == "external"
                else "/usr/lib/libc++.1.dylib"
            )
            return f"{path}:\n\t{dependency} (compatibility version 1.0.0)"
        assert command[:2] == ("otool", "-l")
        # The extension itself is compatible; only a transitive library is too new.
        floor = "14.0" if failure == "floor" and path.name.endswith(".dylib") else "11.0"
        rpath = "/opt/build" if failure == "rpath" else "@loader_path/../chowder.dylibs"
        dependency = (
            "/opt/build/libavcodec.dylib" if failure == "external" else "/usr/lib/libc++.1.dylib"
        )
        return (
            f"cmd LC_BUILD_VERSION\nminos {floor}\ncmd LC_RPATH\npath {rpath} (offset 12)\n"
            f"cmd LC_LOAD_DYLIB\nname {dependency} (offset 24)"
        )

    def import_extension(command, **kwargs):
        assert kwargs["check"]
        assert not any(key.startswith("DYLD_") for key in kwargs["env"])
        extracted = Path(command[-1])
        assert (extracted.parent.parent / library).read_bytes() == b"library"
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setitem(main.__globals__, "_run", run)
    monkeypatch.setattr(subprocess, "run", import_extension)
    if failure:
        with pytest.raises(SystemExit):
            main()
        assert not calls
    else:
        main()
        assert len(calls) == 1
