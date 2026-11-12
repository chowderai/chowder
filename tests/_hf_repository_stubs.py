"""Inject fake providers into real worker processes; worker contract tests never run in-process."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def configure_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    """Inject a fake provider in child interpreters, never an in-process production fallback."""
    compile(code, "sitecustomize.py", "exec")
    directory = tmp_path / "worker-site"
    directory.mkdir()
    (directory / "sitecustomize.py").write_text(code, encoding="utf-8")
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(directory), os.environ.get("PYTHONPATH", "")])
    )
