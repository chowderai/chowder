"""Source integrity, build-only environment and common reader-runtime packaging."""

import hashlib
import json
import runpy
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from urllib.parse import urlsplit

import pytest

BUILDER = Path(__file__).resolve().parents[1] / "scripts/build_reader_runtime.py"


def test_archive_checksum_gate(tmp_path):
    builder = runpy.run_path(str(BUILDER))
    archive = tmp_path / "source.tar"
    archive.write_bytes(b"source archive")
    expected = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert builder["verified_archive"](archive, expected) == archive.resolve()
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        builder["verified_archive"](archive, expected)


def test_successful_download_with_wrong_body_never_reaches_build(tmp_path, monkeypatch):
    builder = runpy.run_path(str(BUILDER))
    main = builder["main"]
    payload = b"pinned archive"
    sources = {
        name: (directory, hashlib.sha256(payload).hexdigest(), url)
        for name, (directory, _, url) in builder["SOURCES"].items()
    }
    monkeypatch.setitem(main.__globals__, "SOURCES", sources)
    monkeypatch.setattr(sys, "argv", [str(BUILDER), "--work-parent", str(tmp_path), "--download"])
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        assert command[0] == "curl", "unverified downloads must not reach build tools"
        destination = Path(command[command.index("--output") + 1])
        destination.write_bytes(
            b"<html>not a source archive</html>" if command[-1] == sources["dav1d"][2] else payload
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match=r"source checksum mismatch.*dav1d"):
        main()
    assert commands
    assert not list(tmp_path.glob("chowder-reader-runtime-*"))


@pytest.mark.parametrize("system", ["Darwin", "Linux"])
@pytest.mark.parametrize("download", [False, True])
def test_runtime_build_contract(tmp_path, monkeypatch, system, download):
    builder = runpy.run_path(str(BUILDER))
    main = builder["main"]
    sources = {}
    archives = {}
    for name, (directory, _, url) in builder["SOURCES"].items():
        source = tmp_path / "fixtures" / directory
        source.mkdir(parents=True)
        for license_file in ["COPYING", "LICENSE.md", "README.ijg"]:
            (source / license_file).write_text(f"{name} license")
        if name == "nvcodec":
            headers = source / "include/ffnvcodec"
            headers.mkdir(parents=True)
            for header in builder["NVCODEC_NOTICE_HEADERS"]:
                (headers / header).write_text(f"{header} notice")
        archive = tmp_path / f"{name}.tar"
        with tarfile.open(archive, "w") as bundle:
            bundle.add(source, arcname=directory)
        sources[name] = (directory, hashlib.sha256(archive.read_bytes()).hexdigest(), url)
        archives[name] = archive
    monkeypatch.setitem(main.__globals__, "SOURCES", sources)
    monkeypatch.setattr(builder["platform"], "system", lambda: system)
    env_file = tmp_path / "build.env"
    env_file.write_text("EXISTING=value\n")
    args = [str(BUILDER), "--work-parent", str(tmp_path), "--env-file", str(env_file)]
    if download:
        args.append("--download")
    else:
        for name, archive in archives.items():
            args.extend([f"--{name}", str(archive)])
    monkeypatch.setattr(sys, "argv", args)
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[0] == "curl":
            name = next(name for name, spec in sources.items() if spec[2] == command[-1])
            shutil.copyfile(archives[name], command[command.index("--output") + 1])
        if command == ["make", "install"]:
            build = kwargs["cwd"]
            (build / "ffbuild").mkdir()
            (build / "config.h").write_text("configuration")
            (build / "ffbuild/config.mak").write_text("make configuration")
            lib = build.parent / "prefix/lib"
            lib.mkdir(parents=True)
            suffix = "dylib" if system == "Darwin" else "so.1"
            (lib / f"libfixture.{suffix}").write_bytes(b"library")
        return subprocess.CompletedProcess(command, 0, stdout="test tool version\n")

    monkeypatch.setattr(subprocess, "run", run)
    main()
    work = next(tmp_path.glob("chowder-reader-runtime-*"))
    prefix = work / "prefix"
    env = dict(line.split("=", 1) for line in env_file.read_text().splitlines())
    assert env["EXISTING"] == "value"
    assert env["FFMPEG_DIR"] == str(prefix)
    assert env["PKG_CONFIG_LIBDIR"] == env["PKG_CONFIG_PATH"] == str(prefix / "lib/pkgconfig")
    assert env["TURBOJPEG_DYNAMIC"] == "1"
    loader_key = "DYLD_LIBRARY_PATH" if system == "Darwin" else "LD_LIBRARY_PATH"
    assert env[loader_key] == str(prefix / "lib")
    assert sum(command[0] == "curl" for command in commands) == (len(sources) if download else 0)
    configure = next(command for command in commands if command[0].endswith("/configure"))
    assert "--enable-videotoolbox" not in configure
    assert ("--enable-nvdec" in configure) == (system == "Linux")
    assert ("--enable-ffnvcodec" in configure) == (system == "Linux")
    assert "--enable-audiotoolbox" not in configure
    for invariant in [
        "--disable-autodetect",
        "--disable-gpl",
        "--disable-network",
        "--disable-protocols",
    ]:
        assert invariant in configure
    notices = prefix / "share/chowder-native-reader"
    assert not any(command[0] == "patch" for command in commands)
    record = json.loads((notices / "build.json").read_text())
    assert record["system"] == system
    assert list(record["libraries"].values()) == [hashlib.sha256(b"library").hexdigest()]
    for name in sources:
        archived = [
            path
            for path in (notices / name).iterdir()
            if path.is_file() and path.name not in {"COPYING", "LICENSE.md", "README.ijg"}
        ]
        assert len(archived) == 1
        assert archived[0].name == Path(urlsplit(sources[name][2]).path).name
        assert archived[0].read_bytes() == archives[name].read_bytes()
    for header in builder["NVCODEC_NOTICE_HEADERS"]:
        assert (notices / "nvcodec/include/ffnvcodec" / header).read_text() == f"{header} notice"
