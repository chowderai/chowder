"""Guards for the ``requires-python`` FLOOR (3.12) — the two ways it silently rots.

Development happens on 3.13, so nothing about the dev loop notices when code drifts past what the
floor supports. Two structural rules close that gap:

1. **The four floor declarations stay in sync.** ``requires-python``, ``[tool.ruff]
   target-version`` and ``[tool.mypy] python_version`` are the STATIC half of the enforcement — the
   reason a 3.13-only stdlib symbol fails our lint/type gate instead of a 3.12 user's import. The
   fourth is Cargo.toml's ``pyo3`` ``abi3-pyXY`` feature, which is the floor the SHIPPED WHEEL is
   built against: raise ``requires-python`` without it and every release silently keeps claiming
   support for a version we no longer test; raise it without ``requires-python`` and the wheel stops
   loading on the floor we advertise. Four hand-maintained copies of one number is exactly the kind
   of thing that drifts.

2. **No ``threading.Thread`` subclass shadows a Thread attribute.** This is not hypothetical: it is
   the bug this floor move surfaced. ``_RowMonitor`` set ``self._stop = Event()``, shadowing
   ``Thread._stop()`` — a private method that 3.12's ``join()`` calls (through
   ``_wait_for_tstate_lock``) but 3.13's does not, since 3.13 reimplemented ``join()`` on
   ``_thread.ThreadHandle``. So it was invisible on the dev interpreter and a deterministic
   ``TypeError: 'Event' object is not callable`` on the floor. Subclassing Thread means sharing one
   attribute namespace with CPython's thread machinery, and that namespace CHANGES between versions.

   NB the owned-name set is read from the RUNNING interpreter, so this test is at full strength on
   the floor row of ci.yml's matrix (where ``Thread._stop`` still exists) and weaker on 3.13. That
   is the honest behavior: the floor row is what the guard is for.
"""

from __future__ import annotations

import ast
import re
import sys
import threading
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = REPO_ROOT / "python" / "chowder"
PYPROJECT = REPO_ROOT / "pyproject.toml"
CARGO_TOML = REPO_ROOT / "Cargo.toml"


def _pyproject() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def test_floor_declarations_agree() -> None:
    """``requires-python``, ruff's ``target-version``, mypy's ``python_version`` and Cargo.toml's
    ``abi3-pyXY`` all name one version. If this fails, do NOT just satisfy it — decide what the
    floor IS, then set all four."""
    cfg = _pyproject()
    requires = cfg["project"]["requires-python"]
    assert requires.startswith(">="), (
        f"requires-python is {requires!r}; this guard assumes a `>=X.Y` spelling"
    )
    floor = requires.removeprefix(">=").strip()
    major, minor = floor.split(".")

    ruff_target = cfg["tool"]["ruff"]["target-version"]
    mypy_version = cfg["tool"]["mypy"]["python_version"]

    assert ruff_target == f"py{major}{minor}", (
        f"[tool.ruff] target-version={ruff_target!r} does not track "
        f"requires-python={requires!r} (expected 'py{major}{minor}'). Ruff's target-version is "
        "what rejects a past-the-floor construct at the lint gate."
    )
    assert mypy_version == floor, (
        f"[tool.mypy] python_version={mypy_version!r} does not track requires-python={requires!r} "
        f"(expected {floor!r}). mypy's python_version is what makes typeshed hide stdlib symbols "
        "that do not exist on the floor."
    )

    # Match the wheel floor as text to keep the editable feature and diagnostic obvious.
    cargo = CARGO_TOML.read_text(encoding="utf-8")
    abi3 = re.search(r"abi3-py(\d)(\d+)", cargo)
    assert abi3, (
        "Cargo.toml declares no `abi3-pyXY` pyo3 feature. If abi3 was dropped deliberately, drop "
        "this assertion too and say why a release now ships a wheel per Python version."
    )
    abi3_floor = f"{abi3.group(1)}.{abi3.group(2)}"
    assert abi3_floor == floor, (
        f"Cargo.toml builds against abi3-py{abi3.group(1)}{abi3.group(2)} (= Python {abi3_floor}) "
        f"but requires-python={requires!r} declares a {floor!r} floor. These must move together: "
        "a higher abi3 target means the wheel will not load on the floor we advertise; a lower one "
        "means releases keep claiming support for a version CI no longer runs."
    )


def test_floor_is_declared_in_classifiers() -> None:
    """Every supported minor version from the floor up to the dev interpreter has a classifier —
    the metadata users and installers actually read."""
    cfg = _pyproject()
    floor_minor = int(cfg["project"]["requires-python"].removeprefix(">=").strip().split(".")[1])
    classifiers = set(cfg["project"]["classifiers"])
    missing = [
        f"Programming Language :: Python :: 3.{m}"
        for m in range(floor_minor, sys.version_info[1] + 1)
        if f"Programming Language :: Python :: 3.{m}" not in classifiers
    ]
    assert not missing, f"missing classifiers for supported versions: {missing}"


def _thread_subclasses(tree: ast.Module) -> list[ast.ClassDef]:
    """Class defs whose bases mention ``Thread`` — ``threading.Thread`` or a bare ``Thread``."""
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            name = (
                base.attr
                if isinstance(base, ast.Attribute)
                else base.id
                if isinstance(base, ast.Name)
                else None
            )
            if name == "Thread":
                out.append(node)
                break
    return out


def test_no_thread_subclass_shadows_thread_internals() -> None:
    """A ``Thread`` subclass must not assign an attribute CPython's Thread machinery owns. See the
    module docstring for the 3.12-vs-3.13 ``_stop`` case this was written for. The fix is normally
    to HOLD a thread instead of subclassing one (as ``_RowMonitor`` now does), which removes the
    shared namespace entirely rather than dodging one name."""
    owned = {n for n in dir(threading.Thread) if n.startswith("_")}
    violations: list[str] = []

    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for cls in _thread_subclasses(tree):
            for node in ast.walk(cls):
                if not isinstance(node, ast.Assign):
                    continue
                for target in node.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                        and target.attr in owned
                    ):
                        rel = path.relative_to(REPO_ROOT)
                        violations.append(
                            f"  {rel}:{target.lineno}: {cls.name}.{target.attr} shadows "
                            f"threading.Thread.{target.attr}"
                        )

    assert not violations, (
        "Thread subclass shadows a name CPython's thread machinery owns — this breaks on some "
        "Python versions and not others (see tests/test_python_floor.py's docstring):\n"
        + "\n".join(violations)
    )
