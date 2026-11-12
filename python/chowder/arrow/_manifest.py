"""Conservative source-manifest predicate evaluation.

A manifest fact is cheap metadata whose value is constant for every row emitted by one source.
The source may be rejected only when one supported pushed conjunct proves that every row fails.
DataFusion retains the original filter (manifest pushdown is always ``Inexact``), so returning
``True`` unnecessarily costs work while returning ``False`` incorrectly loses rows.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

_Domain = Literal["integer", "number"]
_SUPPORTED_OPS = frozenset({"=", "<", "<=", ">", ">="})


@dataclass(frozen=True, slots=True)
class ManifestCapability:
    """The cheap, source-constant numeric fields one reader can acquire."""

    integer_fields: frozenset[str] = frozenset()
    number_fields: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        overlap = self.integer_fields & self.number_fields
        if overlap:
            raise ValueError(f"manifest fields have multiple domains: {sorted(overlap)}")

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(sorted(self.integer_fields | self.number_fields))

    def domain(self, column: str) -> _Domain | None:
        if column in self.integer_fields:
            return "integer"
        if column in self.number_fields:
            return "number"
        return None

    def supports(self, column: str, op: str) -> bool:
        """Whether this capability can use the predicate to reject a source."""
        return self.domain(column) is not None and op in _SUPPORTED_OPS


def _numeric(value: Any, domain: _Domain) -> int | float | None:
    """Return a safely comparable value in ``domain``; unsupported coercions fail open."""
    if isinstance(value, bool):
        return None
    if domain == "integer":
        if isinstance(value, int):
            return value
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            return int(value)
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return None


def source_may_match(
    capability: ManifestCapability,
    facts: Mapping[str, int | float | None],
    filters: list[tuple[str, str, Any]] | None,
) -> bool:
    """Whether ``source`` might satisfy every supported manifest conjunct.

    A missing fact means the probe could not establish an authoritative value and therefore fails
    open. A present ``None`` is an authoritative SQL NULL: comparison yields UNKNOWN, which a
    ``WHERE`` rejects, so the whole source can be skipped. Unsupported columns, operators, and
    coercions also fail open and remain the retained DataFusion filter's responsibility.
    """
    if not filters:
        return True
    for column, op, literal in filters:
        domain = capability.domain(column)
        if not capability.supports(column, op) or domain is None or column not in facts:
            continue
        fact = facts[column]
        if fact is None:
            return False  # SQL NULL <cmp> literal = UNKNOWN; WHERE keeps no row
        left = _numeric(fact, domain)
        right = _numeric(literal, domain)
        if left is None or right is None:
            continue
        passed = {
            "=": left == right,
            "<": left < right,
            "<=": left <= right,
            ">": left > right,
            ">=": left >= right,
        }[op]
        if not passed:
            return False
    return True
