"""A small SQL AST for the differential fuzzer: just enough structure to render SQL that several
engines accept, and to shrink a failing query node by node.

Nodes are frozen dataclasses. Rendering is the only engine-facing surface; everything else
(generation, shrinking) works on the tree, so a minimized repro is always valid to re-render.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields, is_dataclass, replace

# The SQL dialect nodes render in: "datafusion" (Chowder and stock) or "duckdb" (the Oracle 2
# reference). Only the constructs whose spelling differs consult it.
_DIALECT: contextvars.ContextVar[str] = contextvars.ContextVar("dialect", default="datafusion")


def render(node: object, dialect: str = "datafusion") -> str:
    """``node.sql()`` in ``dialect``."""
    token = _DIALECT.set(dialect)
    try:
        return node.sql()  # type: ignore[attr-defined,no-any-return]
    finally:
        _DIALECT.reset(token)


# ── Expressions ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Col:
    """A column reference, or a bare name that may resolve to a SELECT alias. ``name`` is the
    spelling as written: unquoted names normalize to lower case, quoted ones are exact."""

    name: str
    qual: str | None = None
    quoted: bool = False

    def sql(self) -> str:
        name = f'"{self.name}"' if self.quoted else self.name
        return f"{self.qual}.{name}" if self.qual else name


@dataclass(frozen=True)
class Field:
    """Struct field access: ``base.f`` (dot), ``base."F"`` (quoted dot) or ``base['f']`` (bracket).

    An unquoted dot field normalizes to lower case; a quoted one and a bracket key are exact."""

    base: Expr
    name: str
    bracket: bool = False
    quoted: bool = False

    def sql(self) -> str:
        base = self.base.sql()
        if self.bracket:
            return f"{base}['{self.name}']"
        name = f'"{self.name}"' if self.quoted else self.name
        if isinstance(self.base, (Col, Field)):
            return f"{base}.{name}"
        return f"({base}).{name}"


@dataclass(frozen=True)
class Lit:
    value: object

    def sql(self) -> str:
        v = self.value
        if v is None:
            return "NULL"
        if isinstance(v, bool):
            return "TRUE" if v else "FALSE"
        if isinstance(v, str):
            return "'" + v.replace("'", "''") + "'"
        if isinstance(v, float):
            return repr(v)
        return str(v)


@dataclass(frozen=True)
class Bin:
    op: str
    left: Expr
    right: Expr

    def sql(self) -> str:
        return f"({self.left.sql()} {self.op} {self.right.sql()})"


@dataclass(frozen=True)
class Un:
    """Prefix (``NOT``, ``-``) or postfix (``IS NULL``, ``IS NOT NULL``) operator."""

    op: str
    arg: Expr

    def sql(self) -> str:
        if self.op in ("IS NULL", "IS NOT NULL"):
            return f"({self.arg.sql()} {self.op})"
        return f"({self.op} {self.arg.sql()})"


@dataclass(frozen=True)
class Func:
    name: str
    args: tuple[Expr, ...]

    def sql(self) -> str:
        if _DIALECT.get() == "duckdb" and self.name.lower() == "named_struct":
            # DuckDB has no named_struct: struct_pack("k" := v, ...). Keys are string literals.
            keys, values = self.args[0::2], self.args[1::2]
            pairs = []
            for k, v in zip(keys, values, strict=True):
                if not (isinstance(k, Lit) and isinstance(k.value, str)):
                    raise ValueError(f"named_struct key is not a string literal: {k!r}")
                pairs.append(f'"{k.value}" := {v.sql()}')
            return f"struct_pack({', '.join(pairs)})"
        return f"{self.name}({', '.join(a.sql() for a in self.args)})"


@dataclass(frozen=True)
class Cast:
    arg: Expr
    to: str

    def sql(self) -> str:
        return f"CAST({self.arg.sql()} AS {self.to})"


@dataclass(frozen=True)
class TryCast:
    arg: Expr
    to: str

    def sql(self) -> str:
        return f"TRY_CAST({self.arg.sql()} AS {self.to})"


@dataclass(frozen=True)
class ArrayLit:
    """``[a, b, …]``; DataFusion plans the elements in their own planner context, a separate
    site for name resolution."""

    items: tuple[Expr, ...]

    def sql(self) -> str:
        return "[" + ", ".join(i.sql() for i in self.items) + "]"


@dataclass(frozen=True)
class MapLit:
    """``MAP {'k': v, …}``."""

    pairs: tuple[tuple[str, Expr], ...]

    def sql(self) -> str:
        return "MAP {" + ", ".join(f"{Lit(k).sql()}: {v.sql()}" for k, v in self.pairs) + "}"


@dataclass(frozen=True)
class Index:
    """A subscript: ``base[i]`` on an array (1-based) or ``base['k']`` on a map."""

    base: Expr
    index: Expr

    def sql(self) -> str:
        base = self.base.sql()
        if not isinstance(self.base, (ArrayLit, MapLit, Index, Col, Field)):
            base = f"({base})"
        return f"{base}[{self.index.sql()}]"


@dataclass(frozen=True)
class Case:
    cond: Expr
    then: Expr
    other: Expr

    def sql(self) -> str:
        return f"(CASE WHEN {self.cond.sql()} THEN {self.then.sql()} ELSE {self.other.sql()} END)"


@dataclass(frozen=True)
class InList:
    arg: Expr
    items: tuple[Expr, ...]
    negated: bool = False

    def sql(self) -> str:
        neg = " NOT" if self.negated else ""
        return f"({self.arg.sql()}{neg} IN ({', '.join(i.sql() for i in self.items)}))"


@dataclass(frozen=True)
class Like:
    arg: Expr
    pattern: str

    def sql(self) -> str:
        return f"({self.arg.sql()} LIKE {Lit(self.pattern).sql()})"


@dataclass(frozen=True)
class Agg:
    """An aggregate call; ``arg=None`` renders ``count(*)``. ``extra`` are further arguments
    (``string_agg``'s separator), ``order`` an ORDER BY inside the call, ``filter`` a
    ``FILTER (WHERE …)`` clause."""

    name: str
    arg: Expr | None = None
    distinct: bool = False
    extra: tuple[Expr, ...] = ()
    order: Expr | None = None
    filter: Expr | None = None

    def sql(self) -> str:
        if self.arg is None:
            call = f"{self.name}(*)"
        else:
            d = "DISTINCT " if self.distinct else ""
            args = ", ".join(a.sql() for a in (self.arg, *self.extra))
            order = f" ORDER BY {self.order.sql()}" if self.order is not None else ""
            call = f"{self.name}({d}{args}{order})"
        if self.filter is not None:
            call += f" FILTER (WHERE {self.filter.sql()})"
        return call


@dataclass(frozen=True)
class Win:
    """A window call supporting an aggregate over a partition, or rank/dense_rank."""

    func: str
    arg: Expr | None
    partition: tuple[Expr, ...] = ()
    order: tuple[Expr, ...] = ()

    def sql(self) -> str:
        call = f"{self.func}({self.arg.sql() if self.arg is not None else ''})"
        parts = []
        if self.partition:
            parts.append("PARTITION BY " + ", ".join(p.sql() for p in self.partition))
        if self.order:
            parts.append("ORDER BY " + ", ".join(f"{o.sql()} NULLS FIRST" for o in self.order))
        return f"{call} OVER ({' '.join(parts)})"


@dataclass(frozen=True)
class Scalar:
    query: Query

    def sql(self) -> str:
        return f"({self.query.sql()})"


@dataclass(frozen=True)
class Exists:
    query: Query
    negated: bool = False

    def sql(self) -> str:
        neg = "NOT " if self.negated else ""
        return f"({neg}EXISTS ({self.query.sql()}))"


@dataclass(frozen=True)
class InSub:
    arg: Expr
    query: Query
    negated: bool = False

    def sql(self) -> str:
        neg = " NOT" if self.negated else ""
        return f"({self.arg.sql()}{neg} IN ({self.query.sql()}))"


Expr = (
    Col
    | Field
    | Lit
    | Bin
    | Un
    | Func
    | Cast
    | TryCast
    | ArrayLit
    | MapLit
    | Index
    | Case
    | InList
    | Like
    | Agg
    | Win
    | Scalar
    | Exists
    | InSub
)

# ── FROM items ───────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Table:
    name: str
    alias: str | None = None

    def sql(self) -> str:
        return f"{self.name} AS {self.alias}" if self.alias else self.name


@dataclass(frozen=True)
class Join:
    left: FromItem
    right: FromItem
    kind: str = "JOIN"
    on: Expr | None = None

    def sql(self) -> str:
        if self.kind == ",":
            return f"{self.left.sql()}, {self.right.sql()}"
        on = f" ON {self.on.sql()}" if self.on is not None else ""
        return f"{self.left.sql()} {self.kind} {self.right.sql()}{on}"


@dataclass(frozen=True)
class Derived:
    query: Query
    alias: str
    lateral: bool = False

    def sql(self) -> str:
        lat = "LATERAL " if self.lateral else ""
        return f"{lat}({self.query.sql()}) AS {self.alias}"


FromItem = Table | Join | Derived

# ── Queries ──────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Item:
    """A SELECT item; ``expr=None`` renders ``*`` (``star_of.*`` for one relation's columns)."""

    expr: Expr | None
    alias: str | None = None
    star_of: str | None = None

    def sql(self) -> str:
        if self.expr is None:
            return f"{self.star_of}.*" if self.star_of else "*"
        return f"{self.expr.sql()} AS {self.alias}" if self.alias else self.expr.sql()


@dataclass(frozen=True)
class Order:
    """An ORDER BY key: an expression, a bare name, or a 1-based output position."""

    key: Expr | int
    desc: bool = False
    nulls_first: bool = True

    def sql(self) -> str:
        key = str(self.key) if isinstance(self.key, int) else self.key.sql()
        direction = "DESC" if self.desc else "ASC"
        return f"{key} {direction} NULLS {'FIRST' if self.nulls_first else 'LAST'}"


@dataclass(frozen=True)
class Select:
    items: tuple[Item, ...]
    from_: FromItem | None
    where: Expr | None = None
    group_by: tuple[Expr | int, ...] = ()
    having: Expr | None = None
    qualify: Expr | None = None
    order_by: tuple[Order, ...] = ()
    limit: int | None = None
    distinct: bool = False

    def sql(self) -> str:
        out = [
            "SELECT",
            "DISTINCT" if self.distinct else "",
            ", ".join(i.sql() for i in self.items),
        ]
        if self.from_ is not None:
            out.append("FROM " + self.from_.sql())
        if self.where is not None:
            out.append("WHERE " + self.where.sql())
        if self.group_by:
            out.append(
                "GROUP BY "
                + ", ".join(str(g) if isinstance(g, int) else g.sql() for g in self.group_by)
            )
        if self.having is not None:
            out.append("HAVING " + self.having.sql())
        if self.qualify is not None:
            out.append("QUALIFY " + self.qualify.sql())
        if self.order_by:
            out.append("ORDER BY " + ", ".join(o.sql() for o in self.order_by))
        if self.limit is not None:
            out.append(f"LIMIT {self.limit}")
        return " ".join(p for p in out if p)


@dataclass(frozen=True)
class SetOp:
    op: str
    left: Select
    right: Select
    order_by: tuple[Order, ...] = ()
    limit: int | None = None

    def sql(self) -> str:
        out = f"{self.left.sql()} {self.op} {self.right.sql()}"
        if self.order_by:
            out += " ORDER BY " + ", ".join(o.sql() for o in self.order_by)
        if self.limit is not None:
            out += f" LIMIT {self.limit}"
        return out


@dataclass(frozen=True)
class With:
    ctes: tuple[tuple[str, Query], ...]
    body: Query

    def sql(self) -> str:
        defs = ", ".join(f"{name} AS ({q.sql()})" for name, q in self.ctes)
        return f"WITH {defs} {self.body.sql()}"


Query = Select | SetOp | With

Node = Expr | FromItem | Query | Item | Order


def transform(node: object, fn: Callable[[object], object]) -> object:
    """Rebuild the tree bottom-up, applying ``fn`` to every node (CTE pairs included)."""
    if isinstance(node, tuple):
        return tuple(transform(n, fn) for n in node)
    if not is_dataclass(node) or isinstance(node, type):
        return node
    changed = {f.name: transform(getattr(node, f.name), fn) for f in fields(node)}
    return fn(replace(node, **changed))


def bracket_twin(query: Query) -> Query:
    """See ``scopes.bracket_twin`` (scope-aware: the fuzzer's one resolver)."""
    from tests.sql_fuzz.scopes import bracket_twin as twin

    return twin(query)


def size(node: object) -> int:
    """Node count — the shrinker's measure of progress."""
    if isinstance(node, tuple):
        return sum(size(n) for n in node)
    if not is_dataclass(node):
        return 0
    return 1 + sum(size(getattr(node, f.name)) for f in fields(node))


def walk(node: object) -> Iterator[object]:
    if isinstance(node, tuple):
        for n in node:
            yield from walk(n)
        return
    if not is_dataclass(node):
        return
    yield node
    for f in fields(node):
        yield from walk(getattr(node, f.name))


__all__ = [
    "Agg",
    "Bin",
    "Case",
    "Cast",
    "Col",
    "Derived",
    "Exists",
    "Expr",
    "Field",
    "FromItem",
    "Func",
    "InList",
    "InSub",
    "Item",
    "Join",
    "Like",
    "Lit",
    "Order",
    "Query",
    "Scalar",
    "Select",
    "SetOp",
    "Table",
    "Un",
    "Win",
    "With",
    "field",
    "replace",
    "size",
    "walk",
]
