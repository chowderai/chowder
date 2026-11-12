"""Wheel source delivery checks reject missing, stale or substituted payloads."""

import hashlib
import json
import runpy
import zipfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.parametrize(
    "failure",
    [None, "missing-notice", "missing-archive", "duplicate-archive", "checksum", "recipe", "pins"],
)
def test_reader_source_wheel_delivery(monkeypatch, tmp_path, failure):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    checker = runpy.run_path(str(SCRIPTS / "check_reader_sources.py"))
    check = checker["check"]
    sources = {
        name: (name, hashlib.sha256(name.encode()).hexdigest(), "https://example.org/" + name)
        for name in ("ffmpeg", "dav1d", "jpeg", "nvcodec")
    }
    monkeypatch.setitem(check.__globals__, "SOURCES", sources)
    payloads = {name: b"notice" for name in checker["REQUIRED"]}
    payloads["build.json"] = json.dumps({"sources": sources}).encode()
    payloads["build_reader_runtime.py"] = (SCRIPTS / "build_reader_runtime.py").read_bytes()
    for name in sources:
        payloads[f"{name}/source.tar.gz"] = name.encode()
    if failure == "missing-notice":
        del payloads["jpeg/README.ijg"]
    elif failure == "missing-archive":
        del payloads["ffmpeg/source.tar.gz"]
    elif failure == "duplicate-archive":
        payloads["ffmpeg/old-source.tar.gz"] = b"ffmpeg"
    elif failure == "checksum":
        payloads["ffmpeg/source.tar.gz"] = b"substituted"
    elif failure == "recipe":
        payloads["build_reader_runtime.py"] = b"old recipe"
    elif failure == "pins":
        payloads["build.json"] = b'{"sources": {}}'
    wheel = tmp_path / "candidate.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in payloads.items():
            archive.writestr(checker["PREFIX"] + name, data)
    if failure:
        with pytest.raises(ValueError):
            check(wheel)
    else:
        assert check(wheel) == {name: spec[1] for name, spec in sources.items()}


def test_nvcodec_notices_preserve_each_upstream_header(tmp_path):
    builder = runpy.run_path(str(SCRIPTS / "build_reader_runtime.py"))
    source = tmp_path / "source"
    headers = source / "include/ffnvcodec"
    headers.mkdir(parents=True)
    for name in builder["NVCODEC_NOTICE_HEADERS"]:
        (headers / name).write_bytes(f"/* copyright and permission: {name} */\n".encode())
    target = tmp_path / "payload"
    builder["copy_nvcodec_notices"](source, target)
    for name in builder["NVCODEC_NOTICE_HEADERS"]:
        assert (target / "include/ffnvcodec" / name).read_bytes() == (headers / name).read_bytes()


@pytest.mark.parametrize(
    "missing",
    [
        "dynlink_cuda.h",
        "dynlink_cuviddec.h",
        "dynlink_loader.h",
        "dynlink_nvcuvid.h",
        "nvEncodeAPI.h",
    ],
)
def test_wheel_rejects_missing_nvcodec_notice(monkeypatch, tmp_path, missing):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    checker = runpy.run_path(str(SCRIPTS / "check_reader_sources.py"))
    wheel = tmp_path / "missing.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in checker["REQUIRED"]:
            if name != f"nvcodec/include/ffnvcodec/{missing}":
                archive.writestr(checker["PREFIX"] + name, b"notice")
    with pytest.raises(ValueError, match="missing reader source/notice: nvcodec"):
        checker["check"](wheel)
