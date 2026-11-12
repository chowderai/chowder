"""The fuzzer's one name resolver: what each SELECT of a query's AST can see.

Everything in the fuzzer that resolves names, qualifiers, aliases or scopes goes through this
module: the bracket twin (``bracket_twin``), the parser's reading of ``x.y`` (``resolve_fields``),
the equivalence rewriter's columns (``from_columns``), and known-finding signatures (collisions,
the R2 shape, historical pre-binder alias analysis). Per SQL scoping:

- a SELECT sees the relations and columns of its own FROM items (a table by its alias, else its
  name; a derived table by its alias; a CTE where a FROM item names it), plus those of every
  enclosing scope (correlated subqueries; LATERAL also sees its own SELECT's FROM);
- a derived table (not LATERAL) sees only the enclosing scopes of its SELECT, not its siblings;
- a SELECT alias is an ``Item.alias`` of one SELECT, never a relation alias or a CTE name.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any

from tests.sql_fuzz.gen import SCHEMAS
from tests.sql_fuzz.sqlast import (
    Col,
    Derived,
    Exists,
    Field,
    FromItem,
    InSub,
    Join,
    Query,
    Scalar,
    Select,
    SetOp,
    Table,
    With,
)


def norm(name: str) -> str:
    """An identifier as DataFusion normalizes it: quoted exact, unquoted lower case."""
    return name[1:-1] if name.startswith('"') else name.lower()


def col_name(col: Col) -> str:
    return col.name if col.quoted else col.name.lower()


@dataclass
class Scope:
    select: Select
    columns: list[tuple[str, str]]  # (relation qualifier, column), normalized
    relations: set[str]  # qualifiers of this SELECT's own FROM items
    enclosing: list[Scope] = field(default_factory=list)  # innermost first

    @property
    def aliases(self) -> list[str]:
        return [norm(i.alias) for i in self.select.items if i.alias]

    def local(self, name: str) -> list[str]:
        """Qualifiers of the local columns called ``name``."""
        return [q for q, c in self.columns if c == name]

    def sees_outer(self, name: str) -> bool:
        return any(s.local(name) for s in self.enclosing)

    def visible_relations(self) -> set[str]:
        out = set(self.relations)
        for s in self.enclosing:
            out |= s.relations
        return out


# ── columns of FROM items ───────────────────────────────────────────────────────────────────

Names = Callable[[Query], "list[str] | None"]


def output_names(q: Query, ctes: dict[str, list[str]], complete: bool = False) -> list[str] | None:
    """A query's output names where statically known (aliases, bare or qualified columns, ``*``).
    With ``complete``, None when some output is an unnamed expression."""
    if isinstance(q, With):
        inner = dict(ctes)
        for name, cq in q.ctes:
            inner[norm(name)] = output_names(cq, inner) or []
        return output_names(q.body, inner, complete)
    if isinstance(q, SetOp):
        return output_names(q.left, ctes, complete)
    out: list[str] = []
    for item in q.items:
        if item.alias:
            out.append(norm(item.alias))
        elif isinstance(item.expr, Col):
            out.append(col_name(item.expr))
        elif item.expr is None:
            cols = from_columns(q.from_, ctes)
            out.extend(c for qual, c in cols if item.star_of is None or qual == norm(item.star_of))
        elif complete:
            return None
    return out


def relations_of(item: FromItem | None) -> set[str]:
    if isinstance(item, Table):
        return {norm(item.alias or item.name)}
    if isinstance(item, Join):
        return relations_of(item.left) | relations_of(item.right)
    if isinstance(item, Derived):
        return {norm(item.alias)}
    return set()


def from_columns(
    item: FromItem | None,
    ctes: dict[str, list[str]],
    names: Callable[[Derived, FromItem | None], list[str]] | None = None,
    left: FromItem | None = None,
) -> list[tuple[str, str]]:
    """``(qualifier, column)`` pairs a FROM clause exposes. ``names`` supplies a derived table's
    output names when they aren't static (the rewriter asks Chowder); ``left`` is a LATERAL item's
    left side, for that lookup."""
    if item is None:
        return []
    if isinstance(item, Table):
        name = norm(item.name)
        qual = norm(item.alias or item.name)
        cols = ctes.get(name)
        if cols is None:
            if name not in SCHEMAS:
                raise KeyError(f"unknown table {name}")
            cols = list(SCHEMAS[name])
        return [(qual, c) for c in cols]
    if isinstance(item, Join):
        return from_columns(item.left, ctes, names, left) + from_columns(
            item.right, ctes, names, item.left
        )
    if isinstance(item, Derived):
        static = output_names(item.query, ctes, complete=True)
        if static is None:
            if names is None:
                static = output_names(item.query, ctes) or []
            else:
                static = names(item, left if item.lateral else None)
        return [(norm(item.alias), c) for c in static]
    return []


# ── the scope walker ────────────────────────────────────────────────────────────────────────

ExprFn = Callable[[Any, Scope], Any]


def map_selects(q: Query, fn: ExprFn) -> Query:
    """Rebuild ``q`` applying ``fn(node, scope)`` bottom-up to every expression node, where
    ``scope`` is the SELECT the expression belongs to (subqueries are their own scopes)."""
    return _map_query(q, [], {}, fn, [])  # type: ignore[no-any-return]


def scopes(q: Query) -> list[Scope]:
    """Every SELECT of the query with what it sees, outermost first."""
    found: list[Scope] = []
    _map_query(q, [], {}, lambda node, scope: node, found)
    return found


def _map_query(
    q: Query, enclosing: list[Scope], ctes: dict[str, list[str]], fn: ExprFn, out: list[Scope]
) -> Query:
    if isinstance(q, With):
        inner = dict(ctes)
        defs = []
        for name, cq in q.ctes:
            defs.append((name, _map_query(cq, enclosing, inner, fn, out)))
            inner[norm(name)] = output_names(cq, inner) or []
        return With(tuple(defs), _map_query(q.body, enclosing, inner, fn, out))
    if isinstance(q, SetOp):
        left = _map_query(q.left, enclosing, ctes, fn, out)
        right = _map_query(q.right, enclosing, ctes, fn, out)
        return replace(q, left=left, right=right)  # type: ignore[arg-type]
    try:
        columns = from_columns(q.from_, ctes)
    except KeyError:
        columns = []
    scope = Scope(q, columns, relations_of(q.from_), enclosing)
    out.append(scope)
    new_from = _map_from(q.from_, scope, enclosing, ctes, fn, out)

    def expr(e: Any) -> Any:
        return _map_expr(e, scope, ctes, fn, out)

    return replace(
        q,
        items=tuple(
            replace(it, expr=expr(it.expr)) if it.expr is not None else it for it in q.items
        ),
        from_=new_from,
        where=expr(q.where) if q.where is not None else None,
        group_by=tuple(g if isinstance(g, int) else expr(g) for g in q.group_by),
        having=expr(q.having) if q.having is not None else None,
        qualify=expr(q.qualify) if q.qualify is not None else None,
        order_by=tuple(
            o if isinstance(o.key, int) else replace(o, key=expr(o.key)) for o in q.order_by
        ),
    )


def _map_from(
    item: FromItem | None,
    scope: Scope,
    enclosing: list[Scope],
    ctes: dict[str, list[str]],
    fn: ExprFn,
    out: list[Scope],
) -> FromItem | None:
    if isinstance(item, Join):
        left = _map_from(item.left, scope, enclosing, ctes, fn, out)
        right = _map_from(item.right, scope, enclosing, ctes, fn, out)
        on = _map_expr(item.on, scope, ctes, fn, out) if item.on is not None else None
        return replace(item, left=left, right=right, on=on)  # type: ignore[arg-type]
    if isinstance(item, Derived):
        # Not LATERAL: only the enclosing scopes; LATERAL: also its own SELECT's FROM.
        sees = [scope, *enclosing] if item.lateral else enclosing
        return replace(item, query=_map_query(item.query, sees, ctes, fn, out))
    return item


def _map_expr(
    e: Any, scope: Scope, ctes: dict[str, list[str]], fn: ExprFn, out: list[Scope]
) -> Any:
    if isinstance(e, (Scalar, Exists, InSub)):
        e = replace(e, query=_map_query(e.query, [scope, *scope.enclosing], ctes, fn, out))
        if isinstance(e, InSub):
            e = replace(e, arg=_map_expr(e.arg, scope, ctes, fn, out))
        return fn(e, scope)
    if isinstance(e, tuple):
        return tuple(_map_expr(x, scope, ctes, fn, out) for x in e)
    if is_dataclass(e) and not isinstance(e, type):
        changed = {f.name: _map_expr(getattr(e, f.name), scope, ctes, fn, out) for f in fields(e)}
        return fn(replace(e, **changed), scope)
    return e


# ── twin and field resolution ───────────────────────────────────────────────────────────────


def _root(e: Any) -> Any:
    while isinstance(e, Field):
        e = e.base
    return e


def bracket_twin(q: Query) -> Query:
    """The same query with every struct field access in bracket form. A dotted path whose root is
    a relation visible in its SELECT (``t1.a``) is a qualified column and stays; resolution is
    per scope, so a relation alias in a nested subquery doesn't shadow an outer SELECT alias.
    Bracket keys are exact: an unquoted dot field means its lower-cased spelling."""

    def fn(node: Any, scope: Scope) -> Any:
        if isinstance(node, Field) and not node.bracket:
            base = _root(node)
            if not isinstance(base, Col):
                return node
            relation_root = base.qual is None and col_name(base) in scope.visible_relations()
            # `rel.col.f`: `rel.col` is a qualified column (its first hop stays a dot), every hop
            # after it is field access — however the tree spells the qualifier.
            if relation_root and node.base is base:
                return node
            key = node.name if node.quoted else node.name.lower()
            return replace(node, bracket=True, quoted=False, name=key)
        return node

    return map_selects(q, fn)


def resolve_fields(q: Query) -> Query:
    """The parser's ``x.y`` (read as a qualified column) becomes field ``y`` of column ``x``
    when ``x`` is not a relation visible in that SELECT."""

    def fn(node: Any, scope: Scope) -> Any:
        if (
            isinstance(node, Col)
            and node.qual is not None
            and norm(node.qual) not in scope.visible_relations()
        ):
            quoted = node.qual.startswith('"')
            bare = node.qual[1:-1] if quoted else node.qual
            return Field(Col(bare, quoted=quoted), node.name, quoted=node.quoted)
        return node

    return map_selects(q, fn)


# ── references, collisions and historical pre-binder alias analysis
# ───────────────────────────────────────────


def roots(node: object) -> Iterator[Col]:
    """Unqualified names referenced by an expression: bare columns and path roots, not inside a
    subquery."""
    if isinstance(node, Col):
        if node.qual is None:
            yield node
        return
    if isinstance(node, Field):
        yield from roots(node.base)
        return
    if isinstance(node, (Scalar, Exists, InSub, Select, SetOp, With)):
        return
    if isinstance(node, tuple):
        for x in node:
            yield from roots(x)
        return
    if is_dataclass(node) and not isinstance(node, type):
        for f in fields(node):
            yield from roots(getattr(node, f.name))


def alias_references(select: Select, qualifiers: bool = False) -> dict[str, int]:
    """For each SELECT alias of ``select``, how many references to its name the SELECT's WHERE
    and its other items make: bare names and path roots (and, with ``qualifiers``, a column's
    qualifier ``name.col``)."""
    aliases = {norm(i.alias) for i in select.items if i.alias}
    counts: dict[str, int] = {}

    def count(expr: object, own: str | None) -> None:
        names = [col_name(c) for c in roots(expr)]
        if qualifiers:
            # A qualified column counts by its qualifier and by its own name (`t1.st['y']`).
            names += [norm(c.qual) for c in _qualified(expr)]  # type: ignore[arg-type]
            names += [col_name(c) for c in _qualified(expr)]
        for name in names:
            if name in aliases and name != own:
                counts[name] = counts.get(name, 0) + 1

    for item in select.items:
        count(item.expr, norm(item.alias) if item.alias else None)
    if select.where is not None:
        count(select.where, None)
    return counts


def _qualified(node: object) -> Iterator[Col]:
    if isinstance(node, Col):
        if node.qual is not None:
            yield node
        return
    if isinstance(node, (Scalar, Exists, InSub, Select, SetOp, With)):
        return
    if isinstance(node, tuple):
        for x in node:
            yield from _qualified(x)
        return
    if is_dataclass(node) and not isinstance(node, type):
        for f in fields(node):
            yield from _qualified(getattr(node, f.name))


def colliding_aliases(q: Query, referenced: bool = False) -> list[tuple[int, str]]:
    """``(scope index, alias)`` for every SELECT alias equal to a column its own SELECT sees, or
    to another output name of the same SELECT; with ``referenced``, only aliases the SELECT's
    WHERE or another SELECT item refers to."""
    out = []
    for i, scope in enumerate(scopes(q)):
        local = {c for _, c in scope.columns}
        names = [
            norm(it.alias) if it.alias else (col_name(it.expr) if isinstance(it.expr, Col) else "")
            for it in scope.select.items
        ]
        refs = alias_references(scope.select)
        for alias in scope.aliases:
            if (alias in local or names.count(alias) > 1) and (not referenced or refs.get(alias)):
                out.append((i, alias))
    return out


def ambiguous_with_outer(q: Query) -> list[str]:
    """Names a subquery's WHERE references bare that two of its own FROM relations carry and an
    enclosing scope carries too (the R2 shape: ambiguous locally, also an outer column)."""
    out = []
    for scope in scopes(q):
        if not scope.enclosing or scope.select.where is None:
            continue
        for col in roots(scope.select.where):
            name = col_name(col)
            if len(scope.local(name)) >= 2 and scope.sees_outer(name):
                out.append(name)
    return out
