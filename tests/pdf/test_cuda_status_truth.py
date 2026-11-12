"""A failed CUDA registration must surface as ``effective: cpu`` with a reason — never as cuda.

Under ``fail_silently``, a CUDA registration failure (unloadable cuDNN, masked device) still
committed a CPU-backed session, the probe then succeeded on CPU, and heron recorded
``effective: "cuda"`` for work that ran on the CPU — the silent-fallback lie the status surface
exists to eliminate. The fix registers CUDA with ``error_on_failure`` so the failure becomes a
recorded ``fallback_reason`` and an honest CPU verdict.

Subprocess-isolated: ``CUDA_VISIBLE_DEVICES`` must be set before any CUDA library loads, and the
device count is cached process-wide. The subprocess also gets its own ``CHOWDER_CACHE_DIR``: a
warm default result cache would serve the pages without ever loading heron, and the status
would then read ``not_loaded`` for reasons unrelated to CUDA registration.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = """
import json
import chowder

t = chowder.sql(
    "SELECT content FROM read_documents('tests/data/synthetic-text-10-pages.pdf') LIMIT 2"
).to_arrow_table()
status = chowder.default_engine().status()["acceleration"]["heron"]
print(json.dumps({"pages": t.num_rows, **status}))
"""


def _cuda_wheel_available() -> bool:
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except ImportError:
        return False


@pytest.mark.skipif(
    not _cuda_wheel_available(),
    reason="needs the CUDA-capable onnxruntime wheel (the [cuda] extra)",
)
@pytest.mark.skipif(
    not os.environ.get("HF_TOKEN"),
    reason="needs HF_TOKEN for the private triage model used by the real PDF parse",
)
def test_masked_device_records_cpu_fallback_not_cuda(tmp_path: Path) -> None:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        CHOWDER_ACCEL="cuda",
        CHOWDER_CACHE_DIR=str(tmp_path / "results"),
    )
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, f"parse failed under masked device:\n{result.stderr[-2000:]}"
    status = json.loads(result.stdout.strip().splitlines()[-1])

    assert status["pages"] == 2, "the parse itself must still succeed on CPU"
    assert status["requested"] == "cuda"
    assert status["effective"] == "cpu", (
        "a failed CUDA registration must not be reported as effective cuda"
    )
    assert status["fallback_reason"], "the CUDA failure must be recorded, not discarded"
    assert "cuda" in status["fallback_reason"].lower()
