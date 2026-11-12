from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from chowder import _native

#: Distinct from 0 (assertions ran) and 1 (the script failed), so the parent can tell "this host
#: has no whisper.cpp at all" apart from a real regression in native logging.
_NO_RUNTIME_EXIT = 97

_INVALID_MODEL_SCRIPT = (
    f"_NO_RUNTIME_EXIT = {_NO_RUNTIME_EXIT}\n"
    + """
import hashlib
import json
import sys
from chowder._native import (
    configure_whisper_runtime,
    transcribe,
    whisper_runtime_identity,
)
from chowder.whisper.managed_runtime import managed_whisper_runtime

# Seed the managed rung the way chowder.whisper.planning does: this script calls the native entry
# point directly, so nothing else would. `managed_whisper_runtime` honours the suite-wide opt-out
# and returns None when no explicit or catalog-pinned runtime is available.
runtime_dir = managed_whisper_runtime()
if runtime_dir is not None:
    configure_whisper_runtime(str(runtime_dir), None)

# Resolution is once per process and never throws: an unresolved runtime reports an empty version.
if not json.loads(whisper_runtime_identity())["whisper_cpp_version"]:
    raise SystemExit(_NO_RUNTIME_EXIT)

with open(sys.argv[1], "rb") as stream:
    model_hash = hashlib.sha256(stream.read()).hexdigest()
plan = json.dumps({
    "resident_fingerprint": "native-logging-invalid-model",
    "plan_fingerprint": "native-logging-invalid-model-plan",
    "model_hash": model_hash,
    "use_gpu": False,
    "flash_attn": False,
    "gpu_device": 0,
    "threads": 1,
    "state_concurrency": 1,
    "media_window": 1,
})

try:
    transcribe(b"\\0\\0\\0\\0", sys.argv[1], "en", launch_plan=plan)
except RuntimeError:
    pass
else:
    raise SystemExit("invalid Whisper model unexpectedly loaded")
"""
)


def _invalid_model_run(model: Path, *, verbose: bool) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CHOWDER_WHISPER_LOGS"] = "1" if verbose else "0"
    return subprocess.run(
        [sys.executable, "-c", _INVALID_MODEL_SCRIPT, str(model)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


@pytest.mark.skipif(not hasattr(_native, "transcribe"), reason="built without audio support")
def test_native_logging_suppresses_info_but_preserves_errors(tmp_path: Path) -> None:
    model = tmp_path / "invalid-whisper.bin"
    model.write_bytes(b"not a whisper model")

    quiet = _invalid_model_run(model, verbose=False)
    if quiet.returncode == _NO_RUNTIME_EXIT:
        pytest.skip("no whisper.cpp runtime resolved; set CHOWDER_WHISPER_RUNTIME_DIR to run this")
    assert quiet.returncode == 0, quiet.stderr
    assert "bad magic" in quiet.stderr
    assert "loading model from" not in quiet.stderr

    verbose = _invalid_model_run(model, verbose=True)
    assert verbose.returncode == 0, verbose.stderr
    assert "bad magic" in verbose.stderr
    assert "loading model from" in verbose.stderr
