"""Parse the fuzzer's SQL subset back into its AST (``sqlast``).

Every query the fuzzer runs is rendered from an AST, except the hand-written regression shapes and
SQL that crosses a process boundary (worker requests, findings). This parser turns that text back
into the same node types, so every structural use — the DuckDB rendering, the bracket twin, scope
analysis in known-finding signatures — works on a tree instead of on strings.

It accepts what ``sqlast`` renders (fully parenthesized) and hand-written SQL in the same subset,
with SQL operator precedence (OR < AND < NOT < comparison/IS/LIKE/IN < || < +,- < *,/ < unary
minus < postfix [], .). ``parse(q.sql()).sql() == q.sql()`` for every generated ``q``
(test_sql_fuzz_parse.py checks it over thousands of queries).

A dotted name ``x.y`` is a qualified column when ``x`` is a relation visible in that SELECT, and a
struct field access on column ``x`` otherwise (``scopes.resolve_fields``, the one resolver).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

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

AGGREGATES = {"count", "sum", "min", "max", "avg", "string_agg", "array_agg"}
KEYWORDS = {
    "select", "from", "where", "group", "by", "having", "qualify", "order", "limit", "distinct",
    "as", "and", "or", "not", "in", "is", "null", "like", "exists", "case", "when", "then",
    "else", "end", "cast", "try_cast", "true", "false", "join", "left", "right", "full", "inner",
    "cross", "on", "lateral", "union", "all", "intersect", "except", "with", "asc", "desc",
    "nulls", "first", "last", "over", "partition", "filter", "map",
}  # fmt: skip


class ParseError(ValueError):
    """The text is outside the fuzzer's SQL subset."""


@dataclass(frozen=True)
class Tok:
    kind: str  # ident | qident | str | num | op | kw | eof
    text: str
    pos: int


_TOKEN = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<str>'(?:[^']|'')*')
  | (?P<qident>"[^"]*")
  | (?P<num>\d+\.\d+|\d+)
  | (?P<op><>|<=|>=|\|\||:=|[=<>+\-*/(),.\[\]{}:])
  | (?P<word>[A-Za-z_][A-Za-z_0-9]*)
    """,
    re.X,
)


def tokenize(sql: str) -> list[Tok]:
    out, pos = [], 0
    while pos < len(sql):
        m = _TOKEN.match(sql, pos)
        if m is None:
            raise ParseError(f"unexpected character {sql[pos]!r} at {pos}")
        kind = m.lastgroup
        text = m.group()
        if kind == "word":
            kind = "kw" if text.lower() in KEYWORDS else "ident"
        if kind != "ws":
            out.append(Tok(kind or "", text, pos))
        pos = m.end()
    out.append(Tok("eof", "", pos))
    return out


class _Parser:
    def __init__(self, sql: str) -> None:
        self.sql = sql
        self.toks = tokenize(sql)
        self.i = 0

    # ── token helpers ──────────────────────────────────────────────────────────────────────
    def peek(self, k: int = 0) -> Tok:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def at(self, *words: str, k: int = 0) -> bool:
        t = self.peek(k)
        if t.kind == "kw":
            return t.text.lower() in words
        return t.kind == "op" and t.text in words

    def take(self, *words: str) -> Tok:
        t = self.peek()
        if not self.at(*words):
            raise ParseError(f"expected {' or '.join(words)} at {t.pos}, found {t.text!r}")
        self.i += 1
        return t

    def accept(self, *words: str) -> bool:
        if self.at(*words):
            self.i += 1
            return True
        return False

    def ident(self) -> tuple[str, bool]:
        """An identifier as written (unquoted spelling, or the quoted name) and whether quoted."""
        t = self.peek()
        if t.kind == "ident":
            self.i += 1
            return t.text, False
        if t.kind == "qident":
            self.i += 1
            return t.text[1:-1], True
        # Non-reserved keywords used as names (e.g. a column called `first`) are not generated.
        raise ParseError(f"expected a name at {t.pos}, found {t.text!r}")

    def raw_name(self) -> str:
        """An alias or relation name, kept as written (quotes included)."""
        t = self.peek()
        if t.kind in ("ident", "qident"):
            self.i += 1
            return t.text
        raise ParseError(f"expected a name at {t.pos}, found {t.text!r}")

    # ── queries ────────────────────────────────────────────────────────────────────────────
    def query(self) -> Query:
        if self.accept("with"):
            ctes = []
            while True:
                name = self.raw_name()
                self.take("as")
                self.take("(")
                q = self.query()
                self.take(")")
                ctes.append((name, q))
                if not self.accept(","):
                    break
            return With(tuple(ctes), self.query())
        left = self.select_core()
        if self.at("union", "intersect", "except"):
            op = self.peek().text.upper()
            self.i += 1
            if self.accept("all"):
                op += " ALL"
            right = self.select_core()
            order, limit = self.order_limit()
            return SetOp(op, left, right, order, limit)
        order, limit = self.order_limit()
        return replace(left, order_by=order, limit=limit)

    def order_limit(self) -> tuple[tuple[Order, ...], int | None]:
        order: list[Order] = []
        if self.accept("order"):
            self.take("by")
            while True:
                order.append(self.order_key())
                if not self.accept(","):
                    break
        limit = None
        if self.accept("limit"):
            t = self.peek()
            if t.kind != "num":
                raise ParseError(f"expected a LIMIT count at {t.pos}")
            self.i += 1
            limit = int(t.text)
        return tuple(order), limit

    def order_key(self) -> Order:
        t = self.peek()
        if t.kind == "num" and (
            self.peek(1).kind == "eof" or self.at("asc", "desc", "nulls", ",", ")", "limit", k=1)
        ):
            self.i += 1
            key: Expr | int = int(t.text)
        else:
            key = self.expr()
        desc = False
        if self.accept("desc"):
            desc = True
        else:
            self.accept("asc")
        nulls_first = desc  # DataFusion's default: ASC NULLS LAST, DESC NULLS FIRST
        if self.accept("nulls"):
            nulls_first = self.take("first", "last").text.lower() == "first"
        return Order(key, desc, nulls_first)

    def select_core(self) -> Select:
        self.take("select")
        distinct = self.accept("distinct")
        items = [self.item()]
        while self.accept(","):
            items.append(self.item())
        from_ = self.from_clause() if self.accept("from") else None
        where = self.expr() if self.accept("where") else None
        group_by: list[Expr | int] = []
        if self.accept("group"):
            self.take("by")
            while True:
                t = self.peek()
                if t.kind == "num" and (
                    self.peek(1).kind == "eof"
                    or self.at(",", "having", "qualify", "order", "limit", ")", k=1)
                ):
                    self.i += 1  # an output position
                    group_by.append(int(t.text))
                else:
                    group_by.append(self.expr())
                if not self.accept(","):
                    break
        having = self.expr() if self.accept("having") else None
        qualify = self.expr() if self.accept("qualify") else None
        return Select(
            tuple(items), from_, where, tuple(group_by), having, qualify, distinct=distinct
        )

    def item(self) -> Item:
        if self.accept("*"):
            return Item(None)
        if self.peek().kind in ("ident", "qident") and self.at(".", k=1) and self.at("*", k=2):
            star_of = self.raw_name()
            self.i += 2
            return Item(None, star_of=star_of)
        e = self.expr()
        alias = self.raw_name() if self.accept("as") else None
        return Item(e, alias)

    def from_clause(self) -> FromItem:
        left = self.from_item()
        while True:
            if self.accept(","):
                left = Join(left, self.from_item(), ",")
                continue
            kind = []
            for word in ("left", "right", "full", "inner", "cross"):
                if self.at(word) and self.at("join", k=1):
                    kind.append(self.peek().text.upper())
                    self.i += 1
            if self.accept("join"):
                kind.append("JOIN")
                right = self.from_item()
                on = self.expr() if self.accept("on") else None
                left = Join(left, right, " ".join(kind), on)
                continue
            if kind:
                raise ParseError(f"expected JOIN at {self.peek().pos}")
            return left

    def from_item(self) -> FromItem:
        lateral = self.accept("lateral")
        if self.accept("("):
            q = self.query()
            self.take(")")
            self.accept("as")  # optional in hand-written SQL; rendered with AS
            return Derived(q, self.raw_name(), lateral)
        name = self.raw_name()
        alias = self.raw_name() if self.accept("as") else None
        return Table(name, alias)

    # ── expressions (precedence climbing) ──────────────────────────────────────────────────
    def expr(self) -> Expr:
        return self.or_()

    def or_(self) -> Expr:
        e = self.and_()
        while self.accept("or"):
            e = Bin("OR", e, self.and_())
        return e

    def and_(self) -> Expr:
        e = self.not_()
        while self.accept("and"):
            e = Bin("AND", e, self.not_())
        return e

    def not_(self) -> Expr:
        if self.at("not") and not self.at("exists", k=1):
            self.i += 1
            return Un("NOT", self.not_())
        return self.comparison()

    def comparison(self) -> Expr:
        e = self.concat()
        while True:
            if self.at("=", "<>", "<", ">", "<=", ">="):
                op = self.peek().text
                self.i += 1
                e = Bin(op, e, self.concat())
            elif self.at("is"):
                self.i += 1
                op = "IS NOT NULL" if self.accept("not") else "IS NULL"
                self.take("null")
                e = Un(op, e)
            elif self.at("like"):
                self.i += 1
                t = self.peek()
                if t.kind != "str":
                    raise ParseError(f"LIKE needs a string pattern at {t.pos}")
                self.i += 1
                e = Like(e, t.text[1:-1].replace("''", "'"))
            elif self.at("in") or (self.at("not") and self.at("in", k=1)):
                negated = self.accept("not")
                self.take("in")
                self.take("(")
                if self.at("select", "with"):
                    q = self.query()
                    self.take(")")
                    e = InSub(e, q, negated)
                else:
                    items = [self.expr()]
                    while self.accept(","):
                        items.append(self.expr())
                    self.take(")")
                    e = InList(e, tuple(items), negated)
            else:
                return e

    def concat(self) -> Expr:
        e = self.additive()
        while self.accept("||"):
            e = Bin("||", e, self.additive())
        return e

    def additive(self) -> Expr:
        e = self.multiplicative()
        while self.at("+", "-"):
            op = self.peek().text
            self.i += 1
            e = Bin(op, e, self.multiplicative())
        return e

    def multiplicative(self) -> Expr:
        e = self.unary()
        while self.at("*", "/"):
            op = self.peek().text
            self.i += 1
            e = Bin(op, e, self.unary())
        return e

    def unary(self) -> Expr:
        t = self.peek()
        if t.kind == "op" and t.text == "-":
            nxt = self.peek(1)
            if nxt.kind == "num" and nxt.pos == t.pos + 1:
                # `-2` is a literal as the renderer writes it (`(- x)` is the operator).
                self.i += 2
                return self.postfix(_number("-" + nxt.text))
            self.i += 1
            return Un("-", self.unary())
        return self.postfix(self.primary())

    def postfix(self, e: Expr) -> Expr:
        while True:
            if self.accept("["):
                key = self.expr()
                self.take("]")
                if isinstance(key, Lit) and isinstance(key.value, str):
                    e = Field(e, key.value, bracket=True)
                else:
                    e = Index(e, key)
            elif self.at(".") and self.peek(1).kind in ("ident", "qident", "kw"):
                self.i += 1
                name, quoted = self.ident_or_keyword()
                e = Field(e, name, quoted=quoted)
            else:
                return e

    def ident_or_keyword(self) -> tuple[str, bool]:
        t = self.peek()
        if t.kind == "kw":  # a field named like a keyword (`.value` is not one, `.first` is)
            self.i += 1
            return t.text, False
        return self.ident()

    def primary(self) -> Expr:
        t = self.peek()
        if t.kind == "num":
            self.i += 1
            return _number(t.text)
        if t.kind == "str":
            self.i += 1
            return Lit(t.text[1:-1].replace("''", "'"))
        if self.accept("true"):
            return Lit(True)
        if self.accept("false"):
            return Lit(False)
        if self.accept("null"):
            return Lit(None)
        if self.at("not") and self.at("exists", k=1):
            self.i += 2
            return Exists(self.subquery(), True)
        if self.accept("exists"):
            return Exists(self.subquery(), False)
        if self.accept("("):
            if self.at("select", "with"):
                q = self.query()
                self.take(")")
                return Scalar(q)
            e = self.expr()
            self.take(")")
            return e
        if self.accept("["):
            items: list[Expr] = []
            if not self.at("]"):
                items.append(self.expr())
                while self.accept(","):
                    items.append(self.expr())
            self.take("]")
            return ArrayLit(tuple(items))
        if self.accept("map"):
            self.take("{")
            pairs = []
            while True:
                k = self.peek()
                if k.kind != "str":
                    raise ParseError(f"MAP keys are string literals (at {k.pos})")
                self.i += 1
                self.take(":")
                pairs.append((k.text[1:-1].replace("''", "'"), self.expr()))
                if not self.accept(","):
                    break
            self.take("}")
            return MapLit(tuple(pairs))
        if self.accept("case"):
            self.take("when")
            cond = self.expr()
            self.take("then")
            then = self.expr()
            other: Expr = Lit(None)
            if self.accept("else"):
                other = self.expr()
            self.take("end")
            return Case(cond, then, other)
        if self.at("cast", "try_cast"):
            node = Cast if self.peek().text.lower() == "cast" else TryCast
            self.i += 1
            self.take("(")
            arg = self.expr()
            self.take("as")
            to = self.raw_name()
            self.take(")")
            return node(arg, to)
        if t.kind in ("ident", "qident"):
            if t.kind == "ident" and self.at("(", k=1):
                return self.call()
            name, quoted = self.ident()
            if self.at(".") and self.peek(1).kind in ("ident", "qident", "kw"):
                # `x.y`: a qualified column for now; resolve_fields() turns it into field
                # access when `x` is not a relation of the query.
                self.i += 1
                col, cq = self.ident_or_keyword()
                return Col(col, qual=name if not quoted else f'"{name}"', quoted=cq)
            return Col(name, quoted=quoted)
        raise ParseError(f"unexpected {t.text!r} at {t.pos}")

    def subquery(self) -> Query:
        self.take("(")
        q = self.query()
        self.take(")")
        return q

    def call(self) -> Expr:
        name = self.peek().text
        self.i += 2  # name (
        lname = name.lower()
        if lname in AGGREGATES or self.window_follows():
            return self.aggregate_or_window(name)
        args: list[Expr] = []
        if not self.at(")"):
            args.append(self.expr())
            while self.accept(","):
                args.append(self.expr())
        self.take(")")
        return Func(name, tuple(args))

    def window_follows(self) -> bool:
        """``name(...) OVER``: scan to the matching ``)`` and look at the next token."""
        depth, k = 1, 0
        while depth:
            t = self.peek(k)
            if t.kind == "eof":
                return False
            if t.kind == "op" and t.text in "([{":
                depth += 1
            elif t.kind == "op" and t.text in ")]}":
                depth -= 1
            k += 1
        return self.at("over", k=k)

    def aggregate_or_window(self, name: str) -> Expr:
        arg: Expr | None = None
        distinct = False
        extra: list[Expr] = []
        order: Expr | None = None
        if self.accept("*"):
            arg = None
        elif not self.at(")"):
            distinct = self.accept("distinct")
            arg = self.expr()
            while self.accept(","):
                extra.append(self.expr())
            if self.accept("order"):
                self.take("by")
                order = self.expr()
        self.take(")")
        if self.accept("over"):
            self.take("(")
            partition: list[Expr] = []
            worder: list[Expr] = []
            if self.accept("partition"):
                self.take("by")
                partition.append(self.expr())
                while self.accept(","):
                    partition.append(self.expr())
            if self.accept("order"):
                self.take("by")
                while True:
                    worder.append(self.expr())
                    self.take("nulls")
                    self.take("first")
                    if not self.accept(","):
                        break
            self.take(")")
            return Win(name, arg, tuple(partition), tuple(worder))
        filter_: Expr | None = None
        if self.accept("filter"):
            self.take("(")
            self.take("where")
            filter_ = self.expr()
            self.take(")")
        return Agg(name, arg, distinct, tuple(extra), order, filter_)


def _number(text: str) -> Lit:
    return Lit(float(text) if "." in text else int(text))


def parse(sql: str) -> Query:
    """The AST of ``sql`` (one query), with dotted names resolved against the query's relations."""
    p = _Parser(sql)
    q = p.query()
    if p.peek().kind != "eof":
        raise ParseError(f"trailing text at {p.peek().pos}: {sql[p.peek().pos :][:40]!r}")
    from tests.sql_fuzz.scopes import resolve_fields

    return resolve_fields(q)
