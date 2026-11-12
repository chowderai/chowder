"""Exercise native discovery with a synthetic library, never a model or GPU."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("backend_location", ["missing", "sibling", "bundle", "environment"])
def test_only_complete_selected_bundle_is_loaded(tmp_path, backend_location):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("native loader fixture requires a C compiler")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    mac = sys.platform == "darwin"
    library = bundle / ("libwhisper.1.dylib" if mac else "libwhisper.so.1")
    subprocess.run(
        [
            compiler,
            "-dynamiclib" if mac else "-shared",
            "-fPIC",
            str(Path(__file__).parent / "fixtures" / "runtime_loader_stub.c"),
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    if backend_location != "missing":
        directory = bundle if backend_location == "bundle" else tmp_path / "bin"
        directory.mkdir(exist_ok=True)
        (directory / "libggml-cpu.so").write_bytes(b"stub backend candidate")
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
import sys
from chowder._native import configure_whisper_runtime, whisper_runtime_identity
configure_whisper_runtime(sys.argv[1], None)
if sys.argv[2] == 'environment':
    os.environ['CHOWDER_WHISPER_CUDA_BACKEND'] = sys.argv[3]
print(whisper_runtime_identity())
""",
            str(bundle),
            backend_location,
            str(tmp_path / "bin" / "libggml-cpu.so"),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    identity = json.loads(process.stdout)
    if backend_location == "bundle":
        assert identity["whisper_cpp_version"] == "1.8.3"
        assert identity["registered_backends"] == 1
        assert identity["system_info"] == "loader-test-stub"
    else:
        assert identity["whisper_cpp_version"] == ""
        assert identity["registered_backends"] is None
