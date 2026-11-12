"""Native WorkUnit carrier shared by streaming stages and reducers.

Units are immutable in flight. The mutable ``metadata`` dict is write-once per stage:
changing it after yielding races the next stage. Each unit gets fresh metadata and
identity. Use ``.replace(...)`` rather than ``dataclasses.replace`` on this native type.
It supports field equality, hashing, pickle and ``WorkUnit[T]`` subscripting.
"""

from __future__ import annotations

# Explicit re-export (``as``): ``mypy --strict`` implies ``no_implicit_reexport``.
from chowder._native import WorkUnit as WorkUnit
