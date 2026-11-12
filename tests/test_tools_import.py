"""Every maintained script in ``tools/`` must import.

These hand-run CLI entry points otherwise have no importer to catch package refactors. This smoke
test proves their imports resolve; behavior is covered by each tool's underlying library tests.

Scripts with a PEP 723 header (``# /// script``) are exempt: they declare their own dependencies and
are meant to be run via ``uv run tools/<name>.py``, which installs them into a throwaway env. Those
deps are absent here, so importing them in this venv proves nothing.
"""

from __future__ import annotations

import contextlib
import importlib.util
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"

# `tools/` and `tests/` are excluded from the sdist. In a source checkout the tools directory is
# always present, so this guard still catches broken developer CLIs.
pytestmark = pytest.mark.skipif(
    not TOOLS.is_dir(), reason="tools/ is not shipped in the sdist; nothing to import-check"
)


def _importable_tools() -> list[Path]:
    if not TOOLS.is_dir():
        return []
    return [
        p
        for p in sorted(TOOLS.rglob("*.py"))
        if p.name != "__init__.py" and "# /// script" not in p.read_text(encoding="utf-8")[:400]
    ]


def test_there_are_tools_to_check() -> None:
    """Guard the guard: an empty glob would make the parametrized test vacuous."""
    names = {path.name for path in _importable_tools()}
    assert {
        "check_bench_scores.py",
        "media_runtime.py",
        "package_runtime_artifact.py",
        "sql_fuzz.py",
    } <= names


@pytest.mark.parametrize("path", _importable_tools(), ids=lambda p: p.stem)
def test_tool_imports(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Match `python tools/script.py`: sibling tool modules are on the import path.
    # Loading a spec alone does not install the script-directory sys.path entry.
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location(f"_tool_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # A tool that parses args at import time and exits is still importable.
    with contextlib.suppress(SystemExit):
        spec.loader.exec_module(module)
