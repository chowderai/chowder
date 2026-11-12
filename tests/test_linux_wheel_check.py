"""Pinned ELF provenance and loader isolation without a Linux build on test hosts."""

import hashlib
import json
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

CHECKER = Path(__file__).resolve().parents[1] / "scripts/check_linux_wheel.py"


@pytest.mark.parametrize(
    "failure",
    [None, "substituted", "omitted", "checksum", "rpath", "escape", "needed", "build_id"],
)
def test_pinned_linux_wheel(tmp_path, monkeypatch, failure):
    check = runpy.run_path(str(CHECKER))
    main = check["main"]
    prefix = tmp_path / "prefix"
    (prefix / "lib").mkdir(parents=True)
    notices = prefix / "share/chowder-native-reader"
    notices.mkdir(parents=True)
    library = "libdav1d.so.7.0.0"
    payload = b"pinned build"
    (prefix / "lib" / library).write_bytes(payload)
    (prefix / "lib/libjpeg.so.62.4.0").write_bytes(payload)
    (notices / "build.json").write_text(
        json.dumps(
            {
                "system": "Linux",
                "libraries": {
                    name: hashlib.sha256(payload).hexdigest()
                    for name in (library, "libjpeg.so.62.4.0")
                },
            }
        )
    )
    if failure == "checksum":
        (prefix / "lib" / library).write_bytes(b"changed")
    wheel = tmp_path / "chowder-0.0.1-cp312-abi3-manylinux_2_39_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("chowder/_native.abi3.so", b"extension")
        if failure != "omitted":
            archive.writestr("chowder.libs/libdav1d-hashed.so.7", payload)
    monkeypatch.setattr(sys, "argv", [str(CHECKER), str(wheel), "--runtime-prefix", str(prefix)])
    monkeypatch.setenv("LD_LIBRARY_PATH", "/must/not/help/import")
    monkeypatch.setenv("LD_PRELOAD", "/must/not/help/import")
    monkeypatch.setenv("PYTHONPATH", "/must/not/help/import")
    calls = []

    def run(*command):
        path = Path(command[-1])
        if command[:2] == ("readelf", "-n"):
            if failure == "build_id":
                return "no build ID"
            is_pinned = path.parent == prefix / "lib"
            identity = "aaaa" if is_pinned or failure != "substituted" else "bbbb"
            if "_native" in path.name:
                identity = "cccc"
            return f"Build ID: {identity}"
        assert command[:2] == ("readelf", "-d")
        rpath = {"rpath": "/tmp/build", "escape": "$ORIGIN/../../outside"}.get(
            failure, "$ORIGIN/../chowder.libs"
        )
        needed = "/tmp/build/libdav1d.so.7" if failure == "needed" else "libc.so.6"
        return f"(RUNPATH) Library runpath: [{rpath}]\n(NEEDED) Shared library: [{needed}]"

    def import_extension(command, **kwargs):
        assert kwargs["check"]
        assert not any(key.startswith(("LD_", "DYLD_")) for key in kwargs["env"])
        assert "PYTHONPATH" not in kwargs["env"]
        assert "-I" in command
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setitem(main.__globals__, "_run", run)
    monkeypatch.setattr(subprocess, "run", import_extension)
    if failure:
        with pytest.raises(ValueError):
            main()
        assert not calls
    else:
        main()
        assert len(calls) == 1
