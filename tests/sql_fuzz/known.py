"""Signatures for known single-build findings: each one PREDICTS the exact output of the behaviour
it names and excuses a finding only when Chowder's output equals that prediction.

A signature has a finding kind, a shape read from the query's AST (``scopes.py``, the one
resolver), and a predictor per spelling — the query itself and, for DOT_BRACKET, its bracket twin.
A predictor builds the query whose stock DataFusion output the behaviour must reproduce and
compares Chowder’s rows and names, verified reference types, normalized error
class, or panic message as appropriate:

- ``STOCK``: stock DataFusion on the same SQL (Chowder keeps stock's behaviour).
- ``SPEC``: stock on the spec's mechanical rewrite (``gates.Rewriter``: aliases inlined, outer
  references qualified, brackets) — what vendor/datafusion-sql/PROVENANCE.txt says it means.
- ``BRACKET``: stock on the query's all-bracket form (``expr.field`` behaves like
  ``expr['field']``, including stock's outer binding of an ambiguous root, upstream #379).
- ``R6_PREFIX``: stock's error for an R6 path's dotted prefix, planned in the same FROM.

``scope`` says why the behaviour is accepted: ``spec`` or ``upstream`` (stock behaves the same).
There are no signatures for historical pre-binder dialect builds: its defects can't be predicted
exactly without re-implementing it, so the differential CI test requires binder-level name
resolution (#378) and skips otherwise.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from tests.sql_fuzz.engines import Engines, Outcome, compare, panic_message
from tests.sql_fuzz.gates import Decline, RewriteCrash, Rewriter, _make_array, error_class
from tests.sql_fuzz.parse import ParseError, parse
from tests.sql_fuzz.runner import total_order
from tests.sql_fuzz.scopes import (
    ambiguous_with_outer,
    col_name,
    norm,
    roots,
    scopes,
)
from tests.sql_fuzz.sqlast import (
    Col,
    Field,
    Item,
    Query,
    Select,
    bracket_twin,
    transform,
    walk,
)

Finding = dict[str, object]


def _parse(sql: str) -> Query | None:
    try:
        return parse(sql)
    except ParseError:
        return None


def _twin_of(finding: Finding) -> str:
    """The finding's bracket twin: recorded with it, else derived from its AST."""
    twin = finding.get("twin")
    if twin:
        return str(twin)
    q = _parse(str(finding["sql"]))
    return bracket_twin(q).sql() if q is not None else ""


# ── equality with a prediction ──────────────────────────────────────────────────────────────


def same(mine: Outcome, ref: Outcome, ordered: bool, rename: str | None = None) -> bool:
    """Chowder's outcome equals the predicted one exactly: both panic with the same message, both
    fail with the same normalized error class, or both answer with the same rows and
    names (and types when verified by the reference). ``rename``
    maps the prediction's renamed duplicate names back (``x__dup`` is ``x``)."""
    if mine.panic or ref.panic:
        return mine.panic and ref.panic and panic_message(mine.error) == panic_message(ref.error)
    if mine.ok != ref.ok:
        return False
    if not mine.ok:
        return error_class(mine.error) == error_class(ref.error)
    if rename is not None:
        ref = replace(ref, names=tuple(n.removesuffix(rename) for n in ref.names))
    return compare(mine, ref, ordered, loose=False) is None


Predictor = Callable[[Engines, str], bool]


def _ordered(sql: str) -> bool:
    q = _parse(sql)
    return total_order(q) if q is not None else False


def STOCK(eng: Engines, sql: str) -> bool:
    """Chowder's output equals stock's on the same SQL."""
    return same(eng.run_chowder(sql), eng.run_stock(sql), _ordered(sql))


def spec_rewrite(eng: Engines, sql: str) -> str | None:
    q = _parse(sql)
    if q is None:
        return None
    try:
        rewritten = Rewriter(eng, eng.tables).query(q, [], {})
    except (Decline, RewriteCrash):
        return None
    return transform(rewritten, _make_array).sql()  # type: ignore[attr-defined,no-any-return]


def SPEC(eng: Engines, sql: str) -> bool:
    """Chowder's output equals stock's on the spec's rewrite."""
    rewrite = spec_rewrite(eng, sql)
    return rewrite is not None and same(eng.run_chowder(sql), eng.run_stock(rewrite), _ordered(sql))


def BRACKET(eng: Engines, sql: str) -> bool:
    """Chowder's output equals stock's on the all-bracket form."""
    q = _parse(sql)
    if q is None:
        return False
    return same(eng.run_chowder(sql), eng.run_stock(bracket_twin(q).sql()), total_order(q))


def R6_PREFIX(eng: Engines, sql: str) -> bool:
    """R6 where stock fails the whole query earlier for another reason (a dot after a bracket, a
    SELECT alias stock can't see): Chowder's error is exactly stock's error for one all-dot path
    rooted at ``public`` (`public.inner.Deep`), planned alone over the same relations — taken
    from the spec rewrite, so stock can plan them (the rewrite keeps every SELECT in place)."""
    q = _parse(sql)
    if q is None:
        return False
    mine = eng.run_chowder(sql)
    if mine.ok or mine.panic:
        return False
    try:
        rewritten = transform(Rewriter(eng, eng.tables).query(q, [], {}), _make_array)
    except (Decline, RewriteCrash):
        return False
    stock_scopes = scopes(rewritten)  # type: ignore[arg-type]
    for index, scope in enumerate(scopes(q)):
        if "public" not in scope.aliases or index >= len(stock_scopes):
            continue
        from_ = stock_scopes[index].select.from_
        for node in walk(scope.select):
            prefix = _dotted_prefix(node)
            if prefix is not None:
                probe = Select((Item(prefix),), from_)
                if same(mine, eng.run_stock(probe.sql()), False):
                    return True
    return False


def _dotted_prefix(node: object) -> Field | None:
    """An all-dot path rooted at ``public`` (the whole path, or the part before a bracket)."""
    if not isinstance(node, Field) or node.bracket:
        return None
    root: object = node
    while isinstance(root, Field):
        if root.bracket:
            return None
        root = root.base
    if isinstance(root, Col) and root.qual is None and col_name(root) == "public":
        return node
    return None


def either(*predictors: Predictor) -> Predictor:
    return lambda eng, sql: any(p(eng, sql) for p in predictors)


# ── shapes and predicted messages, from the AST ─────────────────────────────────────────────


def ambiguous_local(q: Query) -> bool:
    return bool(ambiguous_with_outer(q))


def mixed_path_on_ambiguous_root(q: Query) -> bool:
    """A dotted field after a bracket (``S['outer'].core``) whose root is the R2 shape's name."""
    names = set(ambiguous_with_outer(q))
    for node in walk(q):
        if isinstance(node, Field) and not node.bracket:
            base: object = node.base
            saw_bracket = False
            while isinstance(base, Field):
                saw_bracket |= base.bracket
                base = base.base
            if (
                saw_bracket
                and isinstance(base, Col)
                and base.qual is None
                and col_name(base) in names
            ):
                return True
    return False


def alias_path_named_like_schema(q: Query) -> bool:
    """A dotted path rooted at a SELECT alias named ``public`` (the default schema): R6."""
    for scope in scopes(q):
        if "public" not in scope.aliases:
            continue
        for node in walk(scope.select):
            if (
                isinstance(node, Field)
                and isinstance(node.base, Col)
                and node.base.qual is None
                and col_name(node.base) == "public"
            ):
                return True
            if isinstance(node, Col) and node.qual is not None and norm(node.qual) == "public":
                return True
    return False


def alias_in_group_having_order_over_ambiguous(q: Query) -> bool:
    """A SELECT alias referenced in its GROUP BY / HAVING / ORDER BY whose name is also an
    ambiguous local column (DataFusion's own alias handling resolves it to the alias)."""
    for scope in scopes(q):
        s = scope.select
        keys = [g for g in s.group_by if not isinstance(g, int)] + [s.having]
        keys += [o.key for o in s.order_by if not isinstance(o.key, int)]
        for col in roots(tuple(k for k in keys if k is not None)):
            name = col_name(col)
            if name in scope.aliases and len(scope.local(name)) >= 2:
                return True
    return False


# ── signatures ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Signature:
    name: str
    scope: str  # spec | upstream | main
    kind: str  # fullmatch on the finding kind
    shape: Callable[[Query], bool] | None  # from the query's AST; None: any query
    query: Predictor | None  # the query's own output must equal this prediction
    twin: Predictor | None = None  # and its bracket twin's (DOT_BRACKET)
    panic: bool = False  # the prediction is a shared panic (CRASH)

    def matches(self, finding: Finding, eng: Engines | None) -> bool:
        if eng is None or not re.fullmatch(self.kind, str(finding["kind"])):
            return False
        sql = str(finding["sql"])
        if self.shape is not None:
            q = _parse(sql)
            if q is None or not self.shape(q):
                return False
        if self.panic:
            return shared_panic(eng, finding)
        if self.query is not None and not self.query(eng, sql):
            return False
        if self.twin is not None:
            twin = _twin_of(finding)
            if not twin or not self.twin(eng, twin):
                return False
        return True


def shared_panic(eng: Engines, finding: Finding) -> bool:
    """Stock panics with Chowder's panic message on the query, its bracket twin or its spec
    rewrite (where stock can't plan the original's names)."""
    text = panic_message(str(finding["detail"]))
    if not text:
        return False
    sql = str(finding["sql"])
    tries = [sql, _twin_of(finding), spec_rewrite(eng, sql)]
    for q in tries:
        if q:
            out = eng.run_stock(q)
            if out.panic and panic_message(out.error) == text:
                return True
    return False


def signatures(per_seed: int = 40) -> list[Signature]:
    """Every known behaviour with its predictor (``per_seed`` is kept for callers: every
    finding's SQL is parsed, no query is regenerated)."""
    del per_seed
    return [
        # ── spec (vendor/datafusion-sql/PROVENANCE.txt) ────────────────────────────────────────
        # R6: `public.x` on an alias named public is stock's error; `public['x']` is the alias.
        Signature("r6-default-schema-first-part", "spec", "DOT_BRACKET",
                  alias_path_named_like_schema, either(STOCK, R6_PREFIX), SPEC),
        # R2: an ambiguous local name with an outer column; both spellings behave as stock.
        Signature("r2-ambiguous-local-stock-spellings", "spec", "DOT_BRACKET",
                  ambiguous_local, STOCK, STOCK),
        Signature("r2-stock-binds-ambiguous-correlated", "spec", "AMBIGUITY_ACCEPT",
                  ambiguous_local, STOCK),
        # `expr.field` == `expr['field']`, stock's binding of an ambiguous root included (#379).
        Signature("expr-field-as-bracket-on-ambiguous-root", "spec", "AMBIGUITY_ACCEPT",
                  mixed_path_on_ambiguous_root, BRACKET),
        Signature("expr-field-as-bracket-on-ambiguous-root", "spec", "DOT_BRACKET",
                  mixed_path_on_ambiguous_root, BRACKET, STOCK),
        # GROUP BY / HAVING / ORDER BY keep DataFusion's alias handling: the spec rewrite.
        Signature("stock-alias-handling-over-ambiguous-column", "spec", "AMBIGUITY_ACCEPT",
                  alias_in_group_having_order_over_ambiguous, SPEC),
        # ── DataFusion's own behaviour ───────────────────────────────────────────────────────
        # DuckDB disagrees, but Chowder answers exactly as stock answers the spec rewrite.
        Signature("datafusion-vs-duckdb-semantics", "upstream", "O2_MISMATCH|NOTE_MISMATCH",
                  None, SPEC),
        # Both spellings exactly as stock (e.g. upstream 04, stock's outer-path limits).
        Signature("stock-dot-bracket-disagreement", "upstream", "DOT_BRACKET", None, STOCK, STOCK),
        # Stock panics with the same message (upstream 07, map literal).
        Signature("upstream-shared-panic", "upstream", "CRASH", None, None, panic=True),
    ]  # fmt: skip


def match(finding: Finding, sigs: list[Signature], eng: Engines | None) -> Signature | None:
    return next((s for s in sigs if s.matches(finding, eng)), None)
