"""Enforce the PDF import boundary for domain-neutral Python packages.

Scan static, relative and literal dynamic imports under _cancel, pipeline, llm, accel
and ai_envelope. Only accel also gets a transitive dependency walk. Docstring
mentions are allowed; imports into the PDF implementation are not.
The import boundaries are enforced below.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = REPO_ROOT / "python" / "chowder"
FORBIDDEN_PREFIX = "chowder.pdf"

DOMAIN_NEUTRAL_ROOTS: list[tuple[str, Path]] = [
    ("chowder._cancel", PACKAGE_ROOT / "_cancel"),
    ("chowder.pipeline", PACKAGE_ROOT / "pipeline"),
    ("chowder.llm", PACKAGE_ROOT / "llm"),
    ("chowder.accel", PACKAGE_ROOT / "accel.py"),
    ("chowder.ai_envelope", PACKAGE_ROOT / "ai_envelope.py"),
]


def _file_package(path: Path) -> list[str]:
    """The dotted-package parts of ``path``'s own package (``chowder`` rooted), used to resolve
    relative imports: ``python/chowder/pipeline/stages/foo.py`` → ``["chowder", "pipeline",
    "stages"]``."""
    rel = path.resolve().relative_to(PACKAGE_ROOT.parent)
    parts = list(rel.parts[:-1])
    if rel.name == "__init__.py":
        pass  # an __init__ IS its package; parts already point at it
    return parts


def _imports_from(module: ast.Module, path: Path) -> list[str]:
    """Return every imported module name, normalized to ABSOLUTE dotted form — including
    relative imports (``from ..pdf import x`` at level=2 stores module="pdf" with the leading
    dots only in ``node.level``; resolving against the file's package closes the relative-import
    bypass. The static guard still recognizes
    only specific import forms, not arbitrary computed dynamic imports."""
    package = _file_package(path)
    names: list[str] = []
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module is not None:
                    names.append(node.module)
            else:
                # level=1 → the file's own package; level=2 → its parent; …
                base = package[: len(package) - (node.level - 1)]
                resolved = [*base, *(node.module.split(".") if node.module else [])]
                names.append(".".join(resolved))
    return names


def _dynamic_imports_from(module: ast.Module) -> list[str]:
    """String literals passed as the first argument to a dynamic-import call
    (``importlib.import_module(...)`` / ``import_module(...)`` / ``__import__(...)``) — the
    forms the static walk can't see. Prose that merely mentions the boundary doesn't trip."""
    names: list[str] = []
    for node in ast.walk(module):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        fn = node.func
        called = (
            fn.id
            if isinstance(fn, ast.Name)
            else fn.attr
            if isinstance(fn, ast.Attribute)
            else None
        )
        if called not in ("import_module", "__import__"):
            continue
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            names.append(arg.value)
    return names


@pytest.mark.parametrize(("layer_name", "root"), DOMAIN_NEUTRAL_ROOTS)
def test_domain_neutral_layer_does_not_import_pdf(layer_name: str, root: Path) -> None:
    files = [root] if root.is_file() else sorted(root.rglob("*.py"))
    assert files, f"no Python files under {root} — package layout broken?"

    violations: list[tuple[Path, str]] = []
    for path in files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for name in _imports_from(tree, path):
            if name == FORBIDDEN_PREFIX or name.startswith(f"{FORBIDDEN_PREFIX}."):
                violations.append((path, name))
        for name in _dynamic_imports_from(tree):
            if name == FORBIDDEN_PREFIX or name.startswith(f"{FORBIDDEN_PREFIX}."):
                violations.append((path, f'dynamic import "{name}"'))

    assert not violations, (
        f"{layer_name} MUST NOT import from chowder.pdf "
        "(layer-discipline rule from AGENTS.md). Violations:\n"
        + "\n".join(f"  {p}: imports {n}" for p, n in violations)
    )


def _internal_module_paths(name: str) -> tuple[Path, ...]:
    """Resolve a module plus package initializers Python executes while importing it."""

    if not name.startswith("chowder."):
        return ()
    relative = name.split(".")[1:]
    paths: list[Path] = []
    # Exclude chowder/__init__.py: it is the public facade already executing before any chowder
    # submodule. Every nested package initializer is a real dependency of importing the leaf.
    for depth in range(1, len(relative)):
        package = PACKAGE_ROOT.joinpath(*relative[:depth], "__init__.py")
        if package.is_file():
            paths.append(package)
    module = PACKAGE_ROOT.joinpath(*relative).with_suffix(".py")
    if module.is_file():
        paths.append(module)
    else:
        package = PACKAGE_ROOT.joinpath(*relative, "__init__.py")
        if package.is_file():
            paths.append(package)
    return tuple(dict.fromkeys(paths))


def test_internal_dependency_resolution_includes_package_initializers() -> None:
    paths = _internal_module_paths("chowder.runtime.onnx_identity")

    assert PACKAGE_ROOT / "runtime" / "__init__.py" in paths
    assert PACKAGE_ROOT / "runtime" / "onnx_identity.py" in paths


def test_accel_transitive_dependencies_remain_pdf_neutral() -> None:
    """The boundary is transitive: a neutral shim may not hide an accel -> planner -> PDF leak."""

    pending = [PACKAGE_ROOT / "accel.py"]
    visited: set[Path] = set()
    violations: list[tuple[Path, str]] = []
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for name in [*_imports_from(tree, path), *_dynamic_imports_from(tree)]:
            if name == FORBIDDEN_PREFIX or name.startswith(f"{FORBIDDEN_PREFIX}."):
                violations.append((path, name))
                continue
            pending.extend(_internal_module_paths(name))

    assert not violations, "chowder.accel has a transitive PDF dependency:\n" + "\n".join(
        f"  {path}: imports {name}" for path, name in violations
    )
