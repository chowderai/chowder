"""Exercise the production C++ loader with a fake ABI, without models or GPUs."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform != "darwin", reason="MNN bridge ships on macOS")
def test_mnn_binding_rejects_a_different_runtime_path(tmp_path: Path) -> None:
    compiler = shutil.which("clang++")
    if compiler is None:
        pytest.skip("clang++ is required to compile the isolated C++ bridge fixture")
    root = Path(__file__).resolve().parents[2]
    bridge = root / "src/pdf/models/mnn_bridge.cpp"
    symbols = dict(
        re.findall(r'CHOWDER_MNN_SYMBOL\(\s*(\w+),\s*"([^"]+)"\s*\)', bridge.read_text())
    )
    assert {"get_version", "create_from_file"} <= symbols.keys()
    declarations = ["#include <cstdlib>"]
    for field, symbol in symbols.items():
        if field == "get_version":
            signature, body = "const char* get_version()", 'return "3.6.1";'
        elif field == "create_from_file":
            signature, body = "void* create_from_file(const char*)", "return nullptr;"
        else:
            signature, body = f"void {field}()", "std::abort();"
        declarations.extend(
            (f'extern "C" {signature} __asm__("_{symbol}");', f"{signature} {{ {body} }}")
        )
    fake_source = tmp_path / "fake.cpp"
    fake_source.write_text("\n".join(declarations))
    fake = tmp_path / "fake-mnn.dylib"
    compiled_bridge = tmp_path / "bridge.dylib"
    for source, output, extra in (
        (fake_source, fake, []),
        (bridge, compiled_bridge, ["-I", str(root / "vendor/mnn-3.6.1/include")]),
    ):
        subprocess.run(
            [compiler, "-std=c++17", "-dynamiclib", str(source), "-o", str(output), *extra],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )

    # Production deliberately retains RTLD_GLOBAL symbols for process lifetime.
    # Keep the fake symbol table out of pytest's process and any later real-model tests.
    probe = """
import ctypes
import sys
from pathlib import Path

library = ctypes.CDLL(sys.argv[1])
fake = Path(sys.argv[2])
create = library.chowder_mnn_session_create
create.argtypes = [
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_char_p, ctypes.c_size_t,
]
create.restype = ctypes.c_void_p

def failure(path):
    error = ctypes.create_string_buffer(1024)
    assert create(str(path).encode(), b"fixture-model", 0, 1, error, len(error)) is None
    return error.value.decode()

# Loading succeeds, but the fake interpreter deliberately refuses model creation.
assert "cannot load MNN model" in failure(fake)
assert "cannot load MNN model" in failure(fake)
# This absent path must not silently select the already-loaded library.
assert "already bound" in failure(fake.with_name("different-mnn.dylib"))
"""
    subprocess.run(
        [sys.executable, "-I", "-c", probe, str(compiled_bridge), str(fake)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
