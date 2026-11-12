"""Exhaustive name-resolution matrix, derived from vendor/datafusion-sql/PROVENANCE.txt.

Every combination of local column state x enclosing-scope state x same-named SELECT alias x
reference form x clause x scope (impossible combinations pruned) is planned on Chowder with the
switch on and off (`chowder.sql.name_resolution_extensions`). Each case names its decision-table
row and the column it must bind (the *target*), and is checked three ways:

1. **Binding:** the reference equals the target written explicitly in stock-valid form (bracket
   paths, qualified columns, the alias expression inlined): a WHERE case filters
   `CAST(ref AS VARCHAR) = CAST(target AS VARCHAR)` and must keep every row; a SELECT-item case
   returns `ref` and `target` side by side, which must be equal. A row the table says is an error
   must be an error.
2. **Stock rows** (R1, R2, R4, R6, and R3/R5 references that stock resolves itself): Chowder's
   outcome equals stock's (the switch off) exactly — the same rows or the same error.
3. **Switch off:** every case that needs a Chowder fallback (R3 dotted, R5, `expr.field`) is
   stock's error.

Struct leaves identify the binding: local a 1, local b 2, outer o 99, outer o1 98, outer o2 97,
SELECT alias 7.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import chowder
import pytest

KEYS = ["v", "a", "b", "c", "d", "e"]


def nested(leaf: int) -> str:
    expr = str(leaf)
    for key in reversed(KEYS):
        expr = f"named_struct('{key}', {expr})"
    return expr


TABLES = {
    "a": 1,
    "b": 2,
    "o": 99,
    "o1": 98,
    "o2": 97,
}
ALIAS_EXPR = nested(7)

LOCAL = {"unique": "a", "ambiguous": "a CROSS JOIN b", "missing": "c"}
OUTER = {"none": "p", "unique": "o", "ambiguous": "o1 CROSS JOIN o2"}
OUTER_TABLE = {"unique": "o"}

# Reference forms on s: (form, path keys, root resolves as a bare name); rendering is separate.
FORMS: list[tuple[str, list[str], bool]] = [
    ("bare", [], True),
    *[(f"dotted{d}", KEYS[:d], False) for d in range(1, 7)],
    ("bracket", KEYS[:2], True),
    ("mixed_dot_then_bracket", KEYS[:2], False),
    ("mixed_bracket_then_dot", KEYS[:2], True),
]


def render(form: str, keys: list[str], root: str = "s") -> str:
    if form == "bare":
        return root
    if form.startswith("dotted"):
        return ".".join([root, *keys])
    if form == "bracket":
        return root + "".join(f"['{k}']" for k in keys)
    if form == "mixed_dot_then_bracket":
        return f"{root}.{keys[0]}['{keys[1]}']"
    if form == "mixed_bracket_then_dot":
        return f"{root}['{keys[0]}'].{keys[1]}"
    raise AssertionError(form)


def bracketed(base: str, keys: list[str]) -> str:
    return f"({base})" + "".join(f"['{k}']" for k in keys)


# Scopes: (name, has an enclosing query, clauses it supports, can hold a SELECT alias).
SCOPES = [
    ("plain", False, ("where", "select"), True),
    ("cte", False, ("where", "select"), True),
    ("union", False, ("where", "select"), True),
    ("scalar_subquery", True, ("where",), False),
    ("exists", True, ("where",), True),
    ("in_subquery", True, ("where",), False),
    ("lateral", True, ("where", "select"), True),
]
ALIASES = ["absent", "earlier", "later"]


@dataclass(frozen=True)
class Case:
    local: str
    outer: str
    alias: str
    form: str
    clause: str
    scope: str

    @property
    def id(self) -> str:
        return "-".join([self.scope, self.clause, self.local, self.outer, self.alias, self.form])

    def keys(self) -> list[str]:
        return next(k for f, k, _ in FORMS if f == self.form)

    def bare_root(self) -> bool:
        return next(r for f, _, r in FORMS if f == self.form)

    def alias_visible(self) -> bool:
        return self.alias != "absent" and (self.clause == "where" or self.alias == "earlier")

    def decision(self) -> tuple[str, str | None]:
        """(table row, target column) per vendor/datafusion-sql/PROVENANCE.txt."""
        if self.local == "unique":
            return "R1", "a.s"
        if self.local == "ambiguous":
            # Stock: a bare root may bind the outer column (upstream issue); a dotted path errors.
            if self.bare_root() and self.outer == "unique":
                return "R2", "o.s"
            return "R2", None
        if self.outer == "unique":
            return "R3", "o.s"
        if self.outer == "ambiguous":
            return "R4", None
        return ("R5", "alias") if self.alias_visible() else ("R6", None)

    def needs_chowder(self) -> bool:
        if self.form == "mixed_bracket_then_dot":
            return True  # `expr.field` on an expression result is Chowder's in every row
        row, target = self.decision()
        if target is None:
            return False
        return row == "R5" or (row == "R3" and not self.bare_root())

    def target_sql(self) -> str:
        _, target = self.decision()
        base = ALIAS_EXPR if target == "alias" else target
        return bracketed(base, self.keys())

    def sql(self, ref: str, target: str | None) -> str:
        """The case's query; `target` adds the explicit expected value."""
        local = LOCAL[self.local]
        alias = f"{ALIAS_EXPR} AS s"
        if self.clause == "where":
            pred = (
                f"CAST({ref} AS VARCHAR) = CAST({target} AS VARCHAR)"
                if target
                else f"CAST({ref} AS VARCHAR) IS NOT NULL"
            )
            items = ["1 AS one"]
        else:
            pred = "TRUE"
            items = ["1 AS one", f"CAST({ref} AS VARCHAR) AS r"]
            if target:
                items.append(f"CAST({target} AS VARCHAR) AS expected")
        if self.alias == "earlier":
            items.insert(0, alias)
        elif self.alias == "later":
            items.append(alias)
        inner = f"SELECT {', '.join(items)} FROM {local} WHERE {pred}"
        outer = OUTER[self.outer]
        return {
            "plain": inner,
            "cte": f"WITH q AS ({inner}) SELECT * FROM q",
            "union": f"{inner} UNION ALL {inner}",
            "scalar_subquery": (
                f"SELECT (SELECT count(*) FROM {local} WHERE {pred}) AS n FROM {outer}"
            ),
            "exists": f"SELECT 1 AS one FROM {outer} WHERE EXISTS ({inner})",
            "in_subquery": (
                f"SELECT 1 AS one FROM {outer} WHERE 1 IN (SELECT 1 FROM {local} WHERE {pred})"
            ),
            "lateral": f"SELECT l.* FROM {outer}, LATERAL ({inner}) AS l",
        }[self.scope]


def cases() -> list[Case]:
    out = []
    for scope, enclosed, clauses, alias_ok in SCOPES:
        for local, outer, alias, (form, _, _), clause in itertools.product(
            LOCAL, OUTER, ALIASES, FORMS, clauses
        ):
            if not enclosed and outer != "none":
                continue
            if alias != "absent" and not alias_ok:
                continue
            out.append(Case(local, outer, alias, form, clause, scope))
    return out


CASES = cases()


def _setup(engine: chowder.Engine) -> None:
    for name, leaf in TABLES.items():
        engine.sql(f"CREATE TABLE {name} AS SELECT 1 AS k, {nested(leaf)} AS s").to_arrow_table()
    engine.sql("CREATE TABLE c AS SELECT 1 AS k").to_arrow_table()
    engine.sql("CREATE TABLE p AS SELECT 1 AS k").to_arrow_table()


@pytest.fixture(scope="module")
def engines():
    on, off = chowder.Engine(progress=False), chowder.Engine(progress=False)
    _setup(on)
    _setup(off)
    off.sql("SET chowder.sql.name_resolution_extensions = false").to_arrow_table()
    yield on, off
    on.close()
    off.close()


def outcome(engine: chowder.Engine, sql: str) -> tuple[str, object]:
    try:
        return "rows", engine.sql(sql).to_arrow_table().to_pylist()
    except chowder.SQLError as error:
        return "error", str(error).splitlines()[0]


def test_matrix_size() -> None:
    assert len(CASES) > 1500


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_name_resolution(case: Case, engines) -> None:
    on, off = engines
    ref = render(case.form, case.keys())
    row, target = case.decision()
    target_sql = case.target_sql() if target else None
    kind, got = outcome(on, case.sql(ref, target_sql))
    # Reference: the explicit target, stock-valid, planned with the switch off.
    ref_kind, ref_rows = (
        outcome(off, case.sql(target_sql, target_sql)) if target_sql else ("error", None)
    )
    if target_sql is None or ref_kind == "error":
        # The table says error, or stock cannot plan the explicit target either (e.g. an outer
        # reference under LATERAL): never an answer.
        assert kind == "error", (row, case.id, got)
    else:
        assert kind == "rows" and got == ref_rows, (row, case.id, got, ref_rows)
        assert got, (row, case.id)  # every row matched its target
        if case.clause == "select":
            assert all(r["r"] == r["expected"] for r in got), (row, case.id, got)
    # Stock rows: identical to stock, rows or error.
    if not case.needs_chowder():
        assert (kind, got) == outcome(off, case.sql(ref, target_sql)), (row, case.id)
    # Switch off: no Chowder fallback.
    elif target_sql is not None:
        off_kind, off_got = outcome(off, case.sql(ref, target_sql))
        assert off_kind == "error", (row, case.id, off_got)
