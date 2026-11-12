"""Random tables and random SQL for the differential fuzzer.

The generator is type-aware so most queries plan, and it deliberately aims at the dialect
layer's conveniences: SELECT aliases that collide (or not) with input columns and other aliases,
bare names that may mean a column or an alias in WHERE / sibling SELECT items / GROUP BY / HAVING /
ORDER BY / QUALIFY, struct field access on columns, qualified columns and correlated outer
references, subqueries, CTEs, joins with duplicate column names, LATERAL, set operations, DISTINCT
and LIMIT. Everything is driven by one seeded ``random.Random`` so a seed reproduces a query.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

import pyarrow as pa

from tests.sql_fuzz.sqlast import (
    Agg,
    ArrayLit,
    Bin,
    Case,
    Cast,
    Col,
    Derived,
    Exists,
    Expr,
    Field,
    FromItem,
    Func,
    Index,
    InList,
    InSub,
    Item,
    Join,
    Like,
    Lit,
    MapLit,
    Order,
    Query,
    Scalar,
    Select,
    SetOp,
    Table,
    TryCast,
    Un,
    Win,
    With,
)

INT, STR, FLOAT, BOOL, STRUCT = "int", "str", "float", "bool", "struct"
# Struct shapes, by type token: the table column shape `st`, and nested shapes reachable by dot
# paths of depth 1-6 (`s6.outer.core.inner.deep.nested.value`). DataFusion's own identifier
# resolution stops at 4 parts, so paths of 5+ parts exercise Chowder's own field access.
S1, S2, S3, S4, S5, S6 = "s1", "s2", "s3", "s4", "s5", "s6"
SHAPES: dict[str, dict[str, str]] = {
    STRUCT: {"x": INT, "y": STR},
    S1: {"value": INT, "name": STR},
    S2: {"nested": S1, "v": INT},
    S3: {"deep": S2, "w": STR},
    S4: {"inner": S3, "u": INT},
    S5: {"core": S4, "z": STR},
    S6: {"outer": S5, "q": INT},
    # Case-sensitive field names: only quoted `cs."Key"` or bracket `cs['Key']` reach Key; an
    # unquoted `cs.Key` normalizes to `key`, which doesn't exist.
    "sc": {"Key": INT, "v": INT},
}
# Struct types for generated SELECT items, weighted toward the deep shapes (paths of 4-6 hops).
STRUCT_ITEM_TYPES = [S1, S2, S3, S4, S4, S5, S5, S6, S6, STRUCT]
STRUCT_FIELDS = SHAPES[STRUCT]


def is_struct(typ: str) -> bool:
    return typ in SHAPES


def field_paths(typ: str, max_depth: int = 6) -> list[tuple[tuple[str, ...], str]]:
    """Every (path, type) reachable from a struct of ``typ`` in 1..max_depth hops."""
    out: list[tuple[tuple[str, ...], str]] = []
    if max_depth <= 0 or not is_struct(typ):
        return out
    for name, ftyp in SHAPES[typ].items():
        out.append(((name,), ftyp))
        out.extend(((name, *rest), t) for rest, t in field_paths(ftyp, max_depth - 1))
    return out


# name -> type; t1 and t2 share id/a/s/g so joins have duplicate column names.
SCHEMAS: dict[str, dict[str, str]] = {
    "t1": {
        "id": INT,
        "a": INT,
        "b": INT,
        "s": STR,
        "g": INT,
        "f": FLOAT,
        "flag": BOOL,
        "st": STRUCT,
        "ns": S2,
        "dn": S5,
        "cs": "sc",
    },
    # "Mixed" is a case-sensitive column: only the quoted spelling reaches it.
    "t2": {"id": INT, "a": INT, "c": INT, "s": STR, "g": INT, "Mixed": INT},
}
STRINGS = ["start x", "Other", "a", "B", "", "start"]


def random_tables(rng: random.Random) -> dict[str, pa.Table]:
    """Small tables with NULLs. ``id`` is unique per table; structs are never NULL themselves
    (DataFusion reads a NULL struct's child slots, DuckDB returns NULL — a known engine
    difference outside the dialect layer), but their fields may be."""
    out: dict[str, pa.Table] = {}
    for name, schema in SCHEMAS.items():
        n = rng.choice([0, 1, 3, 5, 6, 8])

        def ints(lo: int, hi: int, nulls: float = 0.2, n: int = n) -> list[int | None]:
            return [None if rng.random() < nulls else rng.randint(lo, hi) for _ in range(n)]

        cols: dict[str, pa.Array] = {}
        for col, typ in schema.items():
            if col == "id":
                cols[col] = pa.array(rng.sample(range(n * 2 + 1), n), pa.int64())
            elif col == "g":
                cols[col] = pa.array(ints(0, 2, 0.1), pa.int64())
            elif typ == INT:
                cols[col] = pa.array(ints(-2, 4), pa.int64())
            elif typ == STR:
                cols[col] = pa.array(
                    [None if rng.random() < 0.2 else rng.choice(STRINGS) for _ in range(n)],
                    pa.string(),
                )
            elif typ == FLOAT:
                cols[col] = pa.array(
                    [
                        None if rng.random() < 0.2 else rng.choice([0.5, -1.25, 2.0, 3.75])
                        for _ in range(n)
                    ],
                    pa.float64(),
                )
            elif typ == BOOL:
                cols[col] = pa.array(
                    [None if rng.random() < 0.2 else rng.random() < 0.5 for _ in range(n)],
                    pa.bool_(),
                )
            elif is_struct(typ):

                def struct_array(shape: str, n: int = n) -> pa.Array:
                    arrays, names = [], []
                    for fname, ftyp in SHAPES[shape].items():
                        names.append(fname)
                        if is_struct(ftyp):
                            arrays.append(struct_array(ftyp))
                        elif ftyp == INT:
                            arrays.append(pa.array(ints(-2, 4), pa.int64()))
                        else:
                            arrays.append(
                                pa.array(
                                    [
                                        None if rng.random() < 0.2 else rng.choice(STRINGS)
                                        for _ in range(n)
                                    ],
                                    pa.string(),
                                )
                            )
                    return pa.StructArray.from_arrays(arrays, names=names)

                cols[col] = struct_array(typ)
        out[name] = pa.table(cols)
    return out


@dataclass(frozen=True)
class ScopeCol:
    qual: str | None
    name: str
    typ: str


@dataclass
class Ctx:
    """What an expression may reference at its position."""

    scope: list[ScopeCol]
    outer: list[ScopeCol]
    aliases: dict[str, str]  # lateral alias name -> type, usable as a bare name
    agg: bool = False  # aggregates allowed
    win: bool = False  # window calls allowed
    sub: bool = True  # subqueries allowed
    depth: int = 0


class Gen:
    def __init__(self, rng: random.Random, max_depth: int = 3, bias: str | None = None) -> None:
        """``bias="nullability"`` favours shapes whose output nullability DataFusion must infer:
        outer joins, coalesce/nullif, CASE, UNION ALL, scalar subqueries, aggregates over empty
        input and window functions."""
        self.rng = rng
        self.nullability = bias == "nullability"
        self.max_depth = max_depth
        self._fresh = 0
        self.ctes: dict[str, list[ScopeCol]] = {}

    # ── helpers ──────────────────────────────────────────────────────────────────────────
    def p(self, prob: float) -> bool:
        return self.rng.random() < prob

    def fresh(self, prefix: str = "x") -> str:
        self._fresh += 1
        return f"{prefix}{self._fresh}"

    def pick(self, seq):  # type: ignore[no-untyped-def]
        return self.rng.choice(list(seq))

    # ── columns and names ────────────────────────────────────────────────────────────────
    def case(self, name: str) -> str:
        """An unquoted spelling of a lower-case identifier; all normalize to the same name."""
        r = self.rng.random()
        if r < 0.1:
            return name.upper()
        if r < 0.2:
            return name[:1].upper() + name[1:]
        return name

    def col_ref(self, c: ScopeCol, scope: list[ScopeCol]) -> Expr:
        ambiguous = sum(1 for s in scope if s.name == c.name) > 1
        qual = self.case(c.qual) if c.qual else None
        if c.name != c.name.lower():
            # A case-sensitive column: mostly quoted; unquoted it normalizes away (an error).
            quoted = self.p(0.85)
            return Col(c.name, qual if (ambiguous or self.p(0.35)) else None, quoted=quoted)
        if c.qual and (ambiguous or self.p(0.35)):
            return Col(self.case(c.name), qual)
        return Col(self.case(c.name))

    def path(self, base: Expr, names: tuple[str, ...]) -> Expr:
        """``base.a.b.c``: mostly dots (unquoted in any case, or quoted when the field name is
        case-sensitive), sometimes a bracket hop with the exact key. The forms must agree."""
        for name in names:
            if self.p(0.15):
                base = Field(base, name, bracket=True)
            elif name != name.lower():
                base = Field(base, name, quoted=self.p(0.85))
            else:
                base = Field(base, self.case(name))
        return base

    def struct_refs(self, base: Expr, struct_typ: str, typ: str) -> list[Expr]:
        paths = [p for p, t in field_paths(struct_typ) if t == typ]
        # Weight the deep paths (4-6 hops) up: they reach past DataFusion's 4-part identifiers.
        weighted = paths + [p for p in paths if len(p) >= 4] * 2
        return [self.path(base, p) for p in weighted]

    def leaf(self, typ: str, ctx: Ctx) -> Expr:
        options: list[Expr] = []
        for c in ctx.scope:
            if c.typ == typ:
                options.append(self.col_ref(c, ctx.scope))
            elif is_struct(c.typ):
                options.extend(self.struct_refs(self.col_ref(c, ctx.scope), c.typ, typ))
        for name, atyp in ctx.aliases.items():
            if atyp == typ and self.p(0.7):
                options.append(Col(name))
            elif is_struct(atyp) and self.p(0.7):
                # Dot paths on a SELECT alias (`hit.nested.value`): the convenience under test.
                options.extend(self.struct_refs(Col(name), atyp, typ))
        if ctx.outer and self.p(0.3):
            for c in ctx.outer:
                if c.typ == typ and c.qual:
                    options.append(Col(c.name, c.qual))
                elif is_struct(c.typ) and c.qual:
                    options.extend(self.struct_refs(Col(c.name, c.qual), c.typ, typ))
        if options and self.p(0.8):
            return self.pick(options)
        return self.literal(typ)

    def literal(self, typ: str) -> Expr:
        if typ == INT:
            return Lit(self.rng.randint(-2, 4))
        if typ == STR:
            return Lit(self.pick(STRINGS))
        if typ == FLOAT:
            return Lit(self.pick([0.5, 1.5, -2.0]))
        if typ == BOOL:
            return Lit(self.p(0.5))
        if is_struct(typ):
            return self.named_struct(typ, None)
        return Lit(None)

    def named_struct(self, typ: str, ctx: Ctx | None) -> Expr:
        args: list[Expr] = []
        for name, ftyp in SHAPES[typ].items():
            args.append(Lit(name))
            args.append(self.expr(ftyp, ctx) if ctx is not None else self.literal(ftyp))
        return Func("named_struct", tuple(args))

    # ── expressions ──────────────────────────────────────────────────────────────────────
    def expr(self, typ: str, ctx: Ctx) -> Expr:
        if is_struct(typ):
            if self.p(0.6):
                sub_ctx = Ctx(ctx.scope, ctx.outer, ctx.aliases, False, False, False, ctx.depth + 1)
                return self.named_struct(typ, sub_ctx)
            return self.leaf(typ, ctx)
        if ctx.depth >= self.max_depth or self.p(0.35):
            return self.leaf(typ, ctx)
        sub = Ctx(ctx.scope, ctx.outer, ctx.aliases, ctx.agg, False, ctx.sub, ctx.depth + 1)
        if ctx.agg and typ in (INT, FLOAT, STR) and self.p(0.4):
            return self.aggregate(
                typ, Ctx(ctx.scope, ctx.outer, ctx.aliases, False, False, False, ctx.depth + 1)
            )
        if ctx.win and typ in (INT, FLOAT) and self.p(0.3):
            return self.window(typ, ctx)
        if typ in (INT, STR, BOOL) and self.p(0.15):
            return self.position(typ, sub)
        r = self.rng.random()
        if typ == INT:
            if r < 0.35:
                return Bin(self.pick("+-*"), self.expr(INT, sub), self.expr(INT, sub))
            if r < 0.45:
                return Func("abs", (self.expr(INT, sub),))
            if r < 0.55:
                return Func("length", (self.expr(STR, sub),))
            if r < 0.7:
                if self.nullability and self.p(0.3):
                    # CASE without ELSE is NULL when no branch matches.
                    return Case(self.expr(BOOL, sub), self.expr(INT, sub), Lit(None))
                return Case(self.expr(BOOL, sub), self.expr(INT, sub), self.expr(INT, sub))
            if r < 0.8:
                if self.nullability and self.p(0.5):
                    return Func("nullif", (self.expr(INT, sub), self.expr(INT, sub)))
                return Func("coalesce", (self.expr(INT, sub), self.expr(INT, sub)))
            if r < (0.95 if self.nullability else 0.88) and ctx.sub:
                return self.scalar_sub(INT, ctx)
            return self.leaf(INT, ctx)
        if typ == STR:
            if r < 0.3:
                return Func(self.pick(["upper", "lower"]), (self.expr(STR, sub),))
            if r < 0.45:
                return Bin("||", self.expr(STR, sub), self.expr(STR, sub))
            if r < 0.6:
                return Case(self.expr(BOOL, sub), self.expr(STR, sub), self.expr(STR, sub))
            if r < 0.7:
                return Cast(self.expr(INT, sub), "VARCHAR")
            if r < 0.8:
                return Func("coalesce", (self.expr(STR, sub), self.expr(STR, sub)))
            return self.leaf(STR, ctx)
        if typ == FLOAT:
            if r < 0.4:
                return Bin(self.pick("+-*"), self.expr(FLOAT, sub), self.expr(FLOAT, sub))
            if r < 0.6:
                return Cast(self.expr(INT, sub), "DOUBLE")
            return self.leaf(FLOAT, ctx)
        if typ == BOOL:
            if r < 0.3:
                t = self.pick([INT, INT, STR])
                return Bin(
                    self.pick(["=", "<", ">", "<=", ">=", "<>"]),
                    self.expr(t, sub),
                    self.expr(t, sub),
                )
            if r < 0.45:
                return Bin(self.pick(["AND", "OR"]), self.expr(BOOL, sub), self.expr(BOOL, sub))
            if r < 0.52:
                return Un("NOT", self.expr(BOOL, sub))
            if r < 0.6:
                return Un(
                    self.pick(["IS NULL", "IS NOT NULL"]), self.expr(self.pick([INT, STR]), sub)
                )
            if r < 0.67:
                return Like(self.expr(STR, sub), self.pick(["%start%", "a%", "%", "_"]))
            if r < 0.74:
                # No subqueries in the list: `x IN ((SELECT …), 4)` doesn't parse.
                items_ctx = replace(sub, sub=False)
                return InList(
                    self.expr(INT, sub),
                    tuple(
                        self.expr(INT, items_ctx) if self.p(0.4) else self.literal(INT)
                        for _ in range(self.rng.randint(1, 3))
                    ),
                    self.p(0.3),
                )
            if r < 0.82 and ctx.sub:
                return Exists(self.subquery(ctx, want=None), self.p(0.3))
            if r < 0.9 and ctx.sub:
                return InSub(self.expr(INT, sub), self.subquery(ctx, want=[INT]), self.p(0.3))
            return self.leaf(BOOL, ctx)
        return self.leaf(typ, ctx)

    def position(self, typ: str, ctx: Ctx) -> Expr:
        """A ``typ`` value whose sub-expressions sit in a position DataFusion plans separately
        (array and map literals, nested arrays, subscripts, TRY_CAST, array functions), so a
        SELECT alias, an outer reference or a dotted alias path is resolved there too."""

        def ints(lo: int = 1, hi: int = 3) -> tuple[Expr, ...]:
            return tuple(self.expr(INT, ctx) for _ in range(self.rng.randint(lo, hi)))

        r = self.rng.random()
        if typ == INT:
            if r < 0.3:
                items = ints()
                if self.p(0.35):
                    nested = ArrayLit((ArrayLit(items), ArrayLit(ints())))
                    return Index(Index(nested, Lit(self.rng.randint(1, 2))), Lit(1))
                return Index(ArrayLit(items), Lit(self.rng.randint(1, len(items))))
            if r < 0.45:
                return Func("array_length", (ArrayLit(ints()),))
            if r < 0.55:
                # A struct inside an array: [named_struct(…)][1]['value'].
                element = self.named_struct(S1, ctx)
                return Field(Index(ArrayLit((element,)), Lit(1)), "value", bracket=True)
            if r < 0.65:
                # Map literals with non-constant values plan everywhere but fail to execute on
                # DataFusion 54; the regression oracle still compares whether they plan.
                pairs = (("k", self.expr(INT, ctx)), ("j", self.literal(INT)))
                return Index(MapLit(pairs), Lit("k"))
            if r < 0.8:
                return TryCast(self.expr(STR, ctx), "BIGINT")
            return Func("cardinality", (ArrayLit(ints()),))
        if typ == STR:
            if r < 0.4:
                items = tuple(self.expr(STR, ctx) for _ in range(self.rng.randint(1, 3)))
                return Index(ArrayLit(items), Lit(self.rng.randint(1, len(items))))
            if r < 0.7:
                return TryCast(self.expr(INT, ctx), "VARCHAR")
            items = tuple(self.expr(STR, ctx) for _ in range(self.rng.randint(1, 3)))
            return Func("array_to_string", (ArrayLit(items), Lit(",")))
        if r < 0.6:
            return Func("array_has", (ArrayLit(ints()), self.expr(INT, ctx)))
        return Func("array_has", (ArrayLit((ArrayLit(ints()),)), ArrayLit(ints(1, 1))))

    def aggregate(self, typ: str, ctx: Ctx) -> Expr:
        agg = self._aggregate(typ, ctx)
        if isinstance(agg, Agg) and self.p(0.25):
            # FILTER (WHERE …) is planned beside the call, a separate resolution site.
            agg = replace(agg, filter=self.expr(BOOL, ctx))
        return agg

    def _aggregate(self, typ: str, ctx: Ctx) -> Expr:
        if typ == STR and self.p(0.25):
            # ORDER BY inside the call; ordering by the argument keeps it deterministic.
            arg = self.expr(STR, ctx)
            return Agg("string_agg", arg, extra=(Lit(","),), order=arg)
        if typ == INT and self.p(0.15):
            arg = self.expr(INT, ctx)
            return Func("array_length", (Agg("array_agg", arg, order=arg),))
        if typ == INT:
            choice = self.rng.random()
            if choice < 0.3:
                return Agg("count", None)
            if choice < 0.5:
                return Agg("count", self.expr(self.pick([INT, STR]), ctx), self.p(0.3))
            return Agg(self.pick(["sum", "min", "max"]), self.expr(INT, ctx))
        if typ == FLOAT:
            return (
                Agg("avg", self.expr(INT, ctx))
                if self.p(0.6)
                else Agg("sum", self.expr(FLOAT, ctx))
            )
        return Agg(self.pick(["min", "max"]), self.expr(STR, ctx))

    def window(self, typ: str, ctx: Ctx) -> Expr:
        # PARTITION BY / ORDER BY / the argument see this SELECT's aliases and outer columns.
        wctx = Ctx(ctx.scope, ctx.outer, ctx.aliases, depth=self.max_depth)
        part = tuple(self.leaf(INT, wctx) for _ in range(self.rng.randint(0, 1)))
        if typ == INT and self.p(0.4):
            order = (self.leaf(INT, wctx),)
            return Win(self.pick(["rank", "dense_rank"]), None, part, order)
        if typ == FLOAT:
            return Win("avg", self.leaf(INT, wctx), part)
        return Win(self.pick(["sum", "min", "max", "count"]), self.leaf(INT, wctx), part)

    # ── subqueries ───────────────────────────────────────────────────────────────────────
    def scalar_sub(self, typ: str, ctx: Ctx) -> Expr:
        inner_tbl = self.pick(["t1", "t2"])
        alias = self.fresh("u")
        scope = [ScopeCol(alias, n, t) for n, t in SCHEMAS[inner_tbl].items()]
        ictx = Ctx(
            scope, ctx.scope + ctx.outer, {}, agg=True, win=False, sub=False, depth=ctx.depth + 1
        )
        where = (
            self.expr(BOOL, Ctx(scope, ctx.scope + ctx.outer, {}, sub=False, depth=ctx.depth + 1))
            if self.p(0.7)
            else None
        )
        agg = self.aggregate(typ, Ctx(scope, ictx.outer, {}, sub=False, depth=self.max_depth - 1))
        return Scalar(Select((Item(agg),), Table(inner_tbl, alias), where=where))

    def subquery(self, ctx: Ctx, want: list[str] | None) -> Query:
        inner_tbl = self.pick(["t1", "t2"])
        alias = self.fresh("u")
        scope = [ScopeCol(alias, n, t) for n, t in SCHEMAS[inner_tbl].items()]
        sctx = Ctx(scope, ctx.scope + ctx.outer, {}, sub=False, depth=ctx.depth + 1)
        items = tuple(Item(self.expr(t, sctx)) for t in (want or [INT]))
        where = self.expr(BOOL, sctx) if self.p(0.8) else None
        return Select(items, Table(inner_tbl, alias), where=where)

    # ── FROM ─────────────────────────────────────────────────────────────────────────────
    def table(self, name: str) -> tuple[FromItem, list[ScopeCol]]:
        alias = self.pick(["x", "y", "T1"]) if self.p(0.25) else None
        if name in self.ctes:
            q = alias or name
            return Table(self.case(name), alias), [
                ScopeCol(q, c.name, c.typ) for c in self.ctes[name]
            ]
        q = alias or name
        return Table(self.case(name), alias), [
            ScopeCol(q.lower() if alias == "T1" else q, n, t) for n, t in SCHEMAS[name].items()
        ]

    def from_item(self, depth: int) -> tuple[FromItem, list[ScopeCol]]:
        r = self.rng.random()
        names = ["t1", "t1", "t2", *self.ctes]
        if r < (0.3 if self.nullability else 0.55) or depth >= self.max_depth:
            return self.table(self.pick(names))
        if r < 0.75:
            lt, lscope = self.table("t1")
            rt, rscope = self.table("t2") if self.p(0.8) else self.table("t1")
            lq, rq = lscope[0].qual, rscope[0].qual
            if lq == rq:  # self-join needs distinct qualifiers
                rt = Table(rt.name, "r")  # type: ignore[union-attr]
                rscope = [ScopeCol("r", c.name, c.typ) for c in rscope]
                rq = "r"
            key = self.pick(["id", "a", "g"])
            on = Bin("=", Col(key, lq), Col(key, rq))
            kind = self.pick(
                ["LEFT JOIN", "RIGHT JOIN", "FULL JOIN", "JOIN"]
                if self.nullability
                else ["JOIN", "JOIN", "LEFT JOIN"]
            )
            return Join(lt, rt, kind, on), lscope + rscope
        if r < 0.9:
            q, outs = self.select(depth + 1, [], derived=True)
            alias = self.fresh("d")
            return Derived(q, alias), [ScopeCol(alias, n, t) for n, t in outs]
        # comma LATERAL join correlated on the left side
        lt, lscope = self.table("t1")
        inner, iscope = self.table("t2")
        ialias = self.fresh("u")
        inner = Table(inner.name, ialias)  # type: ignore[union-attr]
        iscope = [ScopeCol(ialias, c.name, c.typ) for c in iscope]
        ictx = Ctx(iscope, lscope, {}, sub=False, depth=depth + 1)
        items = (Item(self.expr(INT, ictx), "lv"), Item(self.expr(STR, ictx), "ls"))
        where = Bin("=", Col("g", ialias), Col("g", lscope[0].qual))
        alias = self.fresh("l")
        lat = Derived(Select(items, inner, where=where), alias, lateral=True)
        return Join(lt, lat, ","), [*lscope, ScopeCol(alias, "lv", INT), ScopeCol(alias, "ls", STR)]

    # ── SELECT ───────────────────────────────────────────────────────────────────────────
    def alias_for(
        self, scope: list[ScopeCol], taken: list[str], derived: bool, struct: bool = False
    ) -> str | None:
        r = self.rng.random()
        if struct and r < 0.55:
            # A struct alias whose name is also a table qualifier, a column (`st`, `ns`) or the
            # default schema: `hit.nested.value` vs `t1.a` vs `public.t1`.
            quals = sorted({c.qual for c in scope if c.qual})
            pool = [*quals, *(c.name for c in scope if is_struct(c.typ)), "public", "hit"]
            name = self.pick(pool)
            if derived and name.lower() in (t.lower() for t in taken):
                name = self.fresh()
            return name
        if not derived and r < 0.15:
            return None
        names = [c.name for c in scope]
        if r < 0.5 and names:
            name = self.pick(names)  # collides with an input column
        elif r < 0.58 and names:
            name = self.pick(names).upper()  # collides after identifier normalization
        elif r < 0.6 and taken and not derived:
            name = self.pick(taken)  # duplicates another alias (usually rejected everywhere)
        else:
            name = self.fresh()
        if derived and name.lower() in (t.lower() for t in taken):
            name = self.fresh()
        return name

    def select(
        self,
        depth: int,
        outer: list[ScopeCol],
        derived: bool = False,
        want: list[str] | None = None,
    ) -> tuple[Select, list[tuple[str, str]]]:
        from_, scope = self.from_item(depth)
        aggregate = self.p(0.5 if self.nullability else 0.35)
        n_items = len(want) if want else self.rng.randint(1, 4)
        items: list[Item] = []
        outs: list[tuple[str, str]] = []
        lateral: dict[str, str] = {}
        group_keys: list[Expr] = []
        key_types: list[str] = []
        if aggregate:
            for _ in range(self.rng.randint(0, 2)):
                if self.p(0.25):
                    # A struct group key: named_struct('value', g) AS hit ... GROUP BY hit
                    leaf = Ctx(scope, [], {}, depth=self.max_depth)
                    group_keys.append(Func("named_struct", (Lit("value"), self.leaf(INT, leaf))))
                    key_types.append(S1)
                    continue
                t = self.pick([INT, STR])
                group_keys.append(self.leaf(t, Ctx(scope, [], {}, depth=self.max_depth)))
                key_types.append(t)
        pool = [INT, INT, STR, FLOAT] if aggregate else [INT, INT, STR, FLOAT, BOOL]
        types = want or [
            self.pick(STRUCT_ITEM_TYPES) if not aggregate and self.p(0.18) else self.pick(pool)
            for _ in range(n_items)
        ]
        for i, typ in enumerate(types):
            if aggregate and i < len(group_keys) and not want:
                e: Expr = group_keys[i]
                typ = key_types[i]
                if not is_struct(typ) and self.p(0.5):
                    # Alias the group key as a DIFFERENT input column (not grouped), e.g.
                    # `h2 AS h ... GROUP BY h2`, so a bare `h` elsewhere must stay the column.
                    others = [
                        c.name
                        for c in scope
                        if not (isinstance(e, Col) and c.name == e.name.lower())
                    ]
                    if others:
                        items.append(Item(e, self.pick(others)))
                        outs.append((items[-1].alias or "", typ))
                        lateral[items[-1].alias or ""] = typ
                        continue
            else:
                ctx = Ctx(
                    scope,
                    outer,
                    dict(lateral) if self.p(0.6) else {},
                    agg=aggregate,
                    win=not derived and self.p(0.6 if self.nullability else 0.3),
                    depth=1,
                )
                if aggregate and typ != BOOL and self.p(0.9):
                    actx = Ctx(scope, outer, ctx.aliases, sub=False, depth=2)
                    e = self.aggregate(typ, actx)
                else:
                    e = self.expr(typ, ctx)
            alias = self.alias_for(
                scope, [it.alias for it in items if it.alias], derived, struct=is_struct(typ)
            )
            items.append(Item(e, alias))
            outs.append((alias or self._out_name(e, i), typ))
            if alias and not isinstance(e, (Agg, Win)):
                lateral[alias] = typ
        if not aggregate and not want and self.p(0.06):
            # UNNEST's argument (an array literal) is another resolution site.
            uctx = Ctx(scope, outer, dict(lateral), sub=False, depth=2)
            elements = tuple(self.expr(INT, uctx) for _ in range(self.rng.randint(1, 3)))
            alias = self.fresh("x")
            items.append(Item(Func("unnest", (ArrayLit(elements),)), alias))
            outs.append((alias, INT))
        deep_cols = [c for c in scope if is_struct(c.typ) and len(field_paths(c.typ)) > 4]
        if not aggregate and not want and deep_cols and self.p(0.15):
            # An unrelated lateral alias reference (`k + 1`) beside a REAL column's long path
            # (`t1.dn.Core.inner.DEEP.nested.value`): the alias convenience must not rewrite the
            # real path, and must normalize its unquoted parts if it splits it.
            k = self.fresh("k")
            c = self.pick(deep_cols)
            scalar = [p for p, t in field_paths(c.typ) if t in (INT, STR) and len(p) >= 3]
            path, typ = self.pick([(p, t) for p, t in field_paths(c.typ) if p in scalar])
            base = Col(self.case(c.name), self.case(c.qual) if c.qual and self.p(0.5) else None)
            items += [
                Item(Lit(1), k),
                Item(Bin("+", Col(k), Lit(1)), self.fresh("z")),
                Item(self.path(base, path), self.fresh("v")),
            ]
            outs += [(k, INT), (items[-2].alias or "", INT), (items[-1].alias or "", typ)]
        if not derived and not want and self.p(0.05):
            items = [Item(None)]
            outs = [(c.name, c.typ) for c in scope]
        wctx = Ctx(scope, outer, lateral if self.p(0.75) else {}, depth=1)
        where = self.expr(BOOL, wctx) if self.p(0.6) else None
        if self.nullability and self.p(0.2):
            where = Lit(False)  # aggregates and windows over empty input
        # Bias toward the dialect layer's hard case: a bare WHERE name that is BOTH an input column
        # and a SELECT alias (of another column, a group key or an aggregate), including columns
        # absent from GROUP BY. Standard SQL binds it to the column.
        columns = {c.name for c in scope}
        colliding = [it.alias for it in items if it.alias and it.alias.lower() in columns]
        if colliding and self.p(0.5):
            name = self.pick(colliding)
            typ = next((c.typ for c in scope if c.name == name.lower()), INT)
            if is_struct(typ):
                scalar = [(p, t) for p, t in field_paths(typ) if t in (INT, STR)]
                path, typ = self.pick(scalar)
                ref: Expr = self.path(Col(name), path)
            else:
                ref = Col(name)
            if typ == BOOL:
                probe: Expr = ref
            elif typ == STR:
                probe = Like(ref, self.pick(["%start%", "a%", "%"]))
            else:
                probe = Bin(
                    self.pick([">", "<", "=", "<>", ">="]),
                    ref,
                    self.literal(INT if typ == INT else FLOAT),
                )
            where = (
                probe
                if where is None or self.p(0.5)
                else Bin(self.pick(["AND", "OR"]), probe, where)
            )
        group_by: tuple[Expr | int, ...] = ()
        having = None
        if aggregate and group_keys:
            rendered: list[Expr | int] = []
            for i, k in enumerate(group_keys):
                r = self.rng.random()
                alias = items[i].alias if i < len(items) else None
                if r < 0.25 and i < len(items):
                    rendered.append(i + 1)
                elif r < 0.5 and alias:
                    rendered.append(Col(alias))
                elif r < 0.6 and alias and is_struct(key_types[i]):
                    rendered.append(self.path(Col(alias), ("value",)))
                else:
                    rendered.append(k)
            group_by = tuple(rendered)
        if aggregate and self.p(0.4):
            if self.p(0.75):
                # Compare an aggregate, an aggregate alias or a group key with a literal.
                agg_aliases = [it.alias for it in items if it.alias and isinstance(it.expr, Agg)]
                lhs: Expr
                if agg_aliases and self.p(0.4):
                    lhs = Col(self.pick(agg_aliases))
                elif group_keys and self.p(0.3):
                    lhs = self.pick(group_keys)
                else:
                    lhs = self.aggregate(INT, Ctx(scope, outer, {}, sub=False, depth=2))
                having = Bin(self.pick(["=", "<", ">", ">=", "<>"]), lhs, self.literal(INT))
            else:
                having = self.expr(
                    BOOL, Ctx(scope, outer, lateral if self.p(0.5) else {}, agg=True, depth=1)
                )
        qualify = None
        if (
            not aggregate
            and not derived
            and any(isinstance(it.expr, Win) for it in items)
            and self.p(0.3)
        ):
            qualify = self.expr(BOOL, Ctx(scope, outer, lateral, depth=2))
        order: tuple[Order, ...] = ()
        limit = None
        if not derived and self.p(0.5):
            keys: list[Order] = []
            for _ in range(self.rng.randint(1, 2)):
                r = self.rng.random()
                struct_aliases = [(a, t) for a, t in lateral.items() if is_struct(t)]
                if struct_aliases and self.p(0.4):
                    name, styp = self.pick(struct_aliases)
                    scalar_paths = [p for p, t in field_paths(styp) if t in (INT, STR)]
                    keys.append(
                        Order(self.path(Col(name), self.pick(scalar_paths)), self.p(0.3), True)
                    )
                elif r < 0.4 and items[0].expr is not None:
                    keys.append(Order(self.rng.randint(1, len(items)), self.p(0.3), self.p(0.5)))
                elif r < 0.7 and any(it.alias for it in items):
                    keys.append(
                        Order(
                            Col(self.pick([it.alias for it in items if it.alias])),
                            self.p(0.3),
                            self.p(0.5),
                        )
                    )
                else:
                    keys.append(
                        Order(
                            self.leaf(
                                self.pick([INT, STR]), Ctx(scope, [], {}, depth=self.max_depth)
                            ),
                            self.p(0.3),
                            self.p(0.5),
                        )
                    )
            if self.p(0.4) and items[0].expr is not None and not any(map(is_struct, types)):
                # LIMIT only under a total order over every output column, so engines agree.
                # Stock DataFusion 54.1 orders some struct keys nondeterministically (seen with
                # grouped structs over NULL fields), so no LIMIT over struct outputs.
                keys += [Order(i + 1, False, True) for i in range(len(items))]
                limit = self.rng.randint(0, 4)
            order = tuple(keys)
        distinct = not aggregate and self.p(0.1)
        if distinct:
            order = ()
            limit = None
        return Select(
            tuple(items), from_, where, group_by, having, qualify, order, limit, distinct
        ), outs

    def _type_of(self, e: Expr, scope: list[ScopeCol]) -> str | None:
        if isinstance(e, Field):
            return STRUCT_FIELDS.get(e.name)
        if isinstance(e, Col):
            for c in scope:
                if c.name == e.name.lower() and (e.qual is None or e.qual == c.qual):
                    return c.typ
        return None

    @staticmethod
    def _out_name(e: Expr, i: int) -> str:
        return e.name.lower() if isinstance(e, Col) else f"_c{i}"

    # ── top level ────────────────────────────────────────────────────────────────────────
    def ambiguous_correlated(self) -> Query:
        """A name that is AMBIGUOUS in a correlated subquery (both of its FROM items have it) and
        also a column of the outer query: a bare or dotted reference must be an ambiguity error
        (standard SQL resolves the innermost scope first and finds two candidates); it must
        never silently bind to the outer column, to one side, or to a same-named alias.

        ``s`` is a scalar column (t1.s and t2.s) or a struct column of depth 1-6 built from a
        derived table, referenced bare (`s`) or by a dotted path (`s.core.inner.deep.v`). The
        subquery sits in EXISTS, IN, a scalar subquery or LATERAL, optionally as a set-operation
        branch or one nested level deeper."""
        struct = self.p(0.6)
        if struct:
            typ = self.pick([STRUCT, S1, S2, S5, S6, S6])
            src = {STRUCT: "st", S2: "ns", S5: "dn"}.get(typ)

            def side(alias: str) -> FromItem:
                value: Expr = Col(src) if src else self.named_struct(typ, None)
                return Derived(Select((Item(value, "s"),), Table("t1")), alias)

            a, b, o = side("a"), side("b"), side("o")
            scalar = [(p, t) for p, t in field_paths(typ) if t in (INT, STR)]
            # Every depth equally likely, so S6's depth-6 leaves aren't drowned by shallow ones.
            depth = self.pick(sorted({len(p) for p, _ in scalar}))
            path, leaf_typ = self.pick([(p, t) for p, t in scalar if len(p) == depth])
            ref: Expr = self.path(Col(self.case("s")), path) if self.p(0.8) else Col("s")
            if isinstance(ref, Col):
                leaf_typ = typ
        else:
            a, b, o = Table("t1", "a"), Table("t2", "b"), Table("t1", "o")
            ref, leaf_typ = Col(self.case("s")), STR
        if leaf_typ == INT:
            pred: Expr = Bin(self.pick(["=", ">", "<>"]), ref, self.literal(INT))
        elif leaf_typ == STR:
            pred = Bin(self.pick(["=", "<>"]), ref, self.literal(STR))
        else:
            pred = Un("IS NOT NULL", ref)
        inner_items: tuple[Item, ...] = (Item(Lit(1)),)
        if self.p(0.3):
            # An alias named like the ambiguous column, in the subquery's own SELECT list.
            inner_items = (Item(Lit(1), self.case("s")),)
        inner = Select(inner_items, Join(a, b, self.pick([",", "CROSS JOIN"])), where=pred)
        outer_items = (Item(Lit(1), self.case("s") if self.p(0.3) else None),)

        def wrap(q: Select) -> Query:
            """The ambiguous SELECT as a set-operation branch, or one more subquery level
            (whose own FROM has no ``s``, or a scalar ``s``), so the outer ``s`` is two
            scopes away; otherwise unchanged."""
            r = self.rng.random()
            if r < 0.25:
                other = Select(q.items, Table("t1", "u"), where=Bin("=", Col("id"), Lit(-1)))
                op = self.pick(["UNION ALL", "UNION", "INTERSECT", "EXCEPT"])
                return SetOp(op, *((q, other) if self.p(0.5) else (other, q)))
            if r < 0.5:
                middle: FromItem = (
                    Table("t2", "m")
                    if self.p(0.5)
                    else Derived(Select((Item(Col("id")),), Table("t2")), "m")
                )
                return Select(q.items, middle, where=Exists(replace(q, items=(Item(Lit(1)),))))
            return q

        r = self.rng.random()
        if r < 0.3:
            return Select(outer_items, o, where=Exists(wrap(inner), self.p(0.3)))
        if r < 0.5:
            return Select(outer_items, o, where=InSub(Lit(1), wrap(inner), self.p(0.3)))
        if r < 0.65:
            return Select(
                (*outer_items, Item(Scalar(replace(inner, items=(Item(Agg("count")),))))), o
            )
        lateral = Derived(wrap(replace(inner, items=(Item(Lit(1), "hit"),))), "l", lateral=True)
        return Select(outer_items, Join(o, lateral, ","))

    def query(self) -> Query:
        if self.p(0.06):
            return self.ambiguous_correlated()
        self.ctes = {}
        ctes: list[tuple[str, Query]] = []
        if self.p(0.15):
            q, outs = self.select(1, [], derived=True)
            ctes.append(("cte1", q))
            self.ctes["cte1"] = [ScopeCol("cte1", n, t) for n, t in outs]
        r = self.rng.random()
        if r < (0.4 if self.nullability else 0.12):
            left, outs = self.select(1, [])
            left = Select(
                left.items,
                left.from_,
                left.where,
                left.group_by,
                left.having,
                None,
                (),
                None,
                left.distinct,
            )
            right, _ = (
                self.select(1, [], want=[t for _, t in outs])
                if left.items[0].expr is not None
                else self.select(1, [])
            )
            right = Select(
                right.items,
                right.from_,
                right.where,
                right.group_by,
                right.having,
                None,
                (),
                None,
                right.distinct,
            )
            order: tuple[Order, ...] = ()
            limit = None
            if self.p(0.4):
                order = tuple(Order(i + 1, False, True) for i in range(len(left.items)))
                limit = self.rng.randint(0, 4) if self.p(0.5) else None
            ops = (
                ["UNION ALL", "UNION ALL", "UNION"] if self.nullability else ["UNION", "UNION ALL"]
            )
            body: Query = SetOp(self.pick(ops), left, right, order, limit)
        else:
            body, _ = self.select(0, [])
        return With(tuple(ctes), body) if ctes else body
