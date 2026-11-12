"""Single-build gates for binder-level name resolution (vendor/datafusion-sql/PROVENANCE.txt).

- **Stock identity:** every query stock DataFusion plans gets stock's initial logical plan from
  Chowder, switch on (rows R1, R2, R3 bare, R4, R6 are stock).
- **Switch-off identity:** with the name-resolution switch off (``SWITCH``) every query, valid or
  not, gets stock's initial logical plan or stock's error.
- **Equivalence:** every query only Chowder answers is rewritten mechanically into stock-valid SQL
  (R5 alias references inlined, R3 outer references qualified, dotted struct paths in bracket
  form) and must give Chowder's rows on stock DataFusion.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any

from tests.sql_fuzz import scopes
from tests.sql_fuzz import sqlast as A
from tests.sql_fuzz.engines import Engines, Outcome, _norm, attempt, is_panic, panic_message
from tests.sql_fuzz.gen import Gen, random_tables
from tests.sql_fuzz.runner import REGRESSION_ASTS, REGRESSION_SHAPES, total_order

# The session option that turns Chowder's name-resolution extensions off (#378).
SWITCH = "chowder.sql.name_resolution_extensions"


class NoSwitch(Exception):
    """This Chowder build has no name-resolution switch."""


def switch_off(engine: Any) -> str:
    """Turn the name-resolution extensions off on ``engine``; returns the option name."""
    import chowder

    # A fixed session statement, not a query: nothing to render from an AST.
    _, error = attempt(lambda: engine.sql(f"SET {SWITCH} = false").to_arrow_table())
    if error is None:
        return SWITCH
    if isinstance(error, chowder.SQLError):
        raise NoSwitch(f"this Chowder build has no {SWITCH}: {error}") from error
    # A panic (or any other failure) setting the option is not "no switch".
    raise SwitchFailed(f"SET {SWITCH} = false: {type(error).__name__}: {error}") from error


class SwitchFailed(RuntimeError):
    """Setting the name-resolution switch failed for a reason other than an unknown option."""


MAX_EXAMPLES = 60


@dataclass
class GateReport:
    counts: Counter[str] = field(default_factory=Counter)
    examples: list[dict[str, Any]] = field(default_factory=list)

    def add(self, kind: str, **example: Any) -> None:
        """Count ``kind``; an upper-case kind is a gate failure and keeps an example."""
        self.counts[kind] += 1
        if kind.isupper() and len(self.examples) < MAX_EXAMPLES:
            self.examples.append({"kind": kind, **example})

    @property
    def failures(self) -> int:
        return sum(n for kind, n in self.counts.items() if kind.isupper())


def _queries(seed: int, per_seed: int, shapes: bool = True) -> Iterator[tuple[str, A.Query | None]]:
    """The runner's queries for one dataset (same RNG streams), then the regression shapes."""
    for j in range(per_seed):
        q = Gen(random.Random((seed << 20) | j)).query()
        yield q.sql(), q
    if shapes:
        for sql in REGRESSION_SHAPES:
            yield sql, REGRESSION_ASTS[sql]


# ── plan identity ─────────────────────────────────────────────────────────────────────────────

_ERROR_PREFIX = re.compile(
    r"^(SQLPlanningError|SQLError|ValueError|Exception|DataFusionError|SQLExecutionError|"
    r"This feature is not implemented|Schema error|Error during planning|"
    r"Optimizer rule '[^']*' failed|Invalid argument error|Arrow error|Internal error|"
    r"type_coercion|Execution error):?\s*"
)


def error_class(message: str) -> str:
    """An engine error message reduced to what it says: the first line, without the wrapper
    prefixes Chowder and datafusion-python add and without Chowder's appended hint."""
    lines = [ln for ln in message.splitlines() if ln.strip()]
    if "caused by" in lines:
        # A wrapped error ("type_coercion / caused by / <cause>"): the innermost cause.
        lines = lines[len(lines) - 1 - lines[::-1].index("caused by") + 1 :] or lines
    text = lines[0] if lines else ""
    wrappers = re.compile(r"^(PanicException|\w*Error|DataFusion error):\s*")
    while True:
        stripped = wrappers.sub("", _ERROR_PREFIX.sub("", text, count=1), count=1)
        if stripped == text:
            break
        text = stripped
    if m := re.fullmatch(r'SQL error: ParserError\("(.*)"\)', text.strip()):
        text = m[1]
    return text.split("; hint:")[0].strip()


def error_text(error: BaseException) -> str:
    """The error's first line without the wrapper prefixes Chowder and datafusion-python add."""
    text = str(error).splitlines()[0] if str(error) else type(error).__name__
    while (stripped := _ERROR_PREFIX.sub("", text, count=1)) != text:
        text = stripped
    # datafusion-python wraps parser errors as SQL error: ParserError("…").
    if m := re.fullmatch(r'SQL error: ParserError\("(.*)"\)', text.strip()):
        text = m[1]
    return text.strip()


def initial_plan(run: Callable[[str], Any], sql: str) -> tuple[str | None, str | None]:
    """``(initial logical plan, None)`` or ``(None, error text)``. Panic text
    carries a marker that ``plan_verdict`` prioritizes as CRASH."""
    # EXPLAIN VERBOSE wraps the statement as a whole; the query text itself is not edited.
    rows, error = attempt(lambda: run("EXPLAIN VERBOSE " + sql).to_arrow_table().to_pylist())
    if error is not None:
        return None, (f"PANIC: {error}" if is_panic(error) else error_text(error))
    plan = next((r["plan"] for r in rows if r["plan_type"] == "initial_logical_plan"), None)
    return plan, None


def plan_verdict(stock: tuple[str | None, str | None], mine: tuple[str | None, str | None]) -> str:
    (sp, se), (mp, me) = stock, mine
    if me is not None and me.startswith("PANIC: "):
        return "CRASH"
    if se is None and me is None:
        return "identical_plan" if sp == mp else "PLAN_DIFFERS"
    if se is not None and me is not None:
        return "same_error" if se == me else "ERROR_TEXT_DIFFERS"
    return "CHOWDER_ONLY_ERROR" if me is not None else "CHOWDER_ONLY_PLANS"


def stock_identity(
    seeds: range, per_seed: int, engines: Callable[[dict[str, Any]], Engines] = Engines
) -> GateReport:
    """Switch on: every query stock plans gets stock's initial plan."""
    report = GateReport()
    for seed in seeds:
        eng = _engines_for(report, seed, engines)
        if eng is None:
            continue
        try:
            for sql, _ in _queries(seed, per_seed):
                stock = initial_plan(eng.stock.sql, sql)
                if stock[1] is not None:
                    report.add("stock_rejects")
                    continue
                mine = initial_plan(eng.chowder.sql, sql)
                report.add(plan_verdict(stock, mine), seed=seed, sql=sql, stock=stock, chowder=mine)
        finally:
            eng.close()
    return report


def switch_off_identity(
    seeds: range, per_seed: int, engines: Callable[[dict[str, Any]], Engines] = Engines
) -> GateReport:
    """Switch off: every query gets stock's initial plan or stock's error."""
    report = GateReport()
    for seed in seeds:
        eng = _engines_for(report, seed, engines)
        if eng is None:
            continue
        try:
            _, error = attempt(lambda eng=eng: switch_off(eng.chowder))
            if error is not None:
                kind = "CRASH" if is_panic(error.__cause__ or error) else "HARNESS_ERROR"
                report.add(kind, seed=seed, sql="SET <switch> = false", chowder=str(error)[:300])
                continue
            for sql, _ in _queries(seed, per_seed):
                stock, mine = initial_plan(eng.stock.sql, sql), initial_plan(eng.chowder.sql, sql)
                report.add(plan_verdict(stock, mine), seed=seed, sql=sql, stock=stock, chowder=mine)
        finally:
            eng.close()
    return report


def _engines_for(
    report: GateReport, seed: int, engines: Callable[[dict[str, Any]], Engines]
) -> Engines | None:
    """The dataset's engines, or None with a HARNESS_ERROR (or CRASH) recorded: one dataset
    that can't be built never aborts the gate."""
    eng, error = attempt(lambda: engines(random_tables(random.Random(seed))))
    if error is not None:
        kind = "CRASH" if is_panic(error) else "HARNESS_ERROR"
        report.add(kind, seed=seed, sql="<dataset>", chowder=f"{type(error).__name__}: {error}")
        return None
    return eng  # type: ignore[no-any-return]


# ── equivalence ───────────────────────────────────────────────────────────────────────────────


class Decline(Exception):
    """No mechanical stock-valid equivalent; the message is the category."""


class RewriteCrash(Exception):
    """Chowder panicked planning a query the rewriter needs (a derived table's schema)."""


def _ident(name: str, quoted: bool) -> str:
    return name if quoted else name.lower()


Scope = list[tuple[str, str]]  # (relation qualifier, column), both normalized


class Rewriter:
    """Rewrite a query Chowder answers into the stock-valid SQL the spec says it means."""

    def __init__(self, eng: Engines, tables: dict[str, Any]) -> None:
        self.eng = eng
        self.tables = {k.lower(): [f.name for f in t.schema] for k, t in tables.items()}
        self.cte_defs: list[tuple[str, A.Query]] = []

    # Scope columns

    def _names(self, sql: str, reason: str) -> list[str]:
        import chowder

        names, error = attempt(lambda: list(self.eng.chowder.sql(sql).schema.names))
        if error is None:
            return names  # type: ignore[no-any-return]
        if is_panic(error):
            raise RewriteCrash(f"planning {sql[:200]}: {error}") from error
        if isinstance(error, chowder.SQLError):
            raise Decline(reason) from error
        raise error

    def output_names(self, q: A.Query) -> list[str]:
        """``q``'s output names, from Chowder planning ``SELECT * FROM (q) AS __x LIMIT 0``."""
        probe = A.Select((A.Item(None),), A.Derived(q, "__x"), limit=0)
        return self._names(probe.sql(), "derived table has no standalone schema (correlated)")

    def with_ctes(self, q: A.Query) -> A.Query:
        """``q`` under the CTEs rewritten so far."""
        return A.With(tuple(self.cte_defs), q) if self.cte_defs else q

    def from_cols(self, item: A.FromItem | None, ctes: dict[str, list[str]]) -> Scope:
        """The columns a FROM clause exposes, from the fuzzer's one resolver
        (``scopes.from_columns``); Chowder supplies a derived table's names only when they
        aren't static (an unnamed expression, or a LATERAL item read beside its left side)."""

        def names(derived: A.Derived, left: A.FromItem | None) -> list[str]:
            if derived.lateral and left is not None:
                probe = A.Select(
                    (A.Item(None, star_of=derived.alias),),
                    A.Join(left, derived, ","),
                    limit=0,
                )
                return self._names(
                    self.with_ctes(probe).sql(), "lateral derived table has no schema"
                )
            return self.output_names(self.with_ctes(derived.query))

        try:
            return scopes.from_columns(item, ctes, names)
        except KeyError as error:
            raise Decline(str(error)) from error

    # Rewriting

    def query(self, q: A.Query, outers: list[Scope], ctes: dict[str, list[str]]) -> A.Query:
        if isinstance(q, A.With):
            ctes = dict(ctes)
            defs: list[tuple[str, A.Query]] = []
            for name, cq in q.ctes:
                self.cte_defs = list(defs)
                defs.append((name, self.query(cq, [], ctes)))
                self.cte_defs = list(defs)
                try:
                    ctes[name.lower()] = self.output_names(
                        A.With(tuple(defs), A.Select((A.Item(None),), A.Table(name)))
                    )
                except Decline:
                    # An unreferenced CTE whose body fails only at analysis (a type error):
                    # DataFusion never analyzes it, so its columns are never consulted.
                    ctes[name.lower()] = []
            self.cte_defs = defs
            return A.With(tuple(defs), self.query(q.body, outers, ctes))
        if isinstance(q, A.SetOp):
            left, right = self.query(q.left, outers, ctes), self.query(q.right, outers, ctes)
            return replace(q, left=left, right=right)
        return self.select(q, outers, ctes)

    def select(self, s: A.Select, outers: list[Scope], ctes: dict[str, list[str]]) -> A.Select:
        local = self.from_cols(s.from_, ctes)
        new_from = self.from_item(s.from_, outers, ctes, local)
        aliases = [
            (_ident(i.alias, False), i.expr) for i in s.items if i.alias and i.expr is not None
        ]
        planned: dict[int, A.Expr] = {}

        def alias_expr(idx: int) -> A.Expr:
            if idx not in planned:
                planned[idx] = self.expr(
                    aliases[idx][1], local, outers, ctes, aliases, idx, alias_expr
                )
            return planned[idx]

        items, seen = [], 0
        for it in s.items:
            if it.expr is None:
                items.append(it)
                continue
            items.append(
                replace(it, expr=self.expr(it.expr, local, outers, ctes, aliases, seen, alias_expr))
            )
            if it.alias:
                seen += 1
        where = (
            self.expr(s.where, local, outers, ctes, aliases, len(aliases), alias_expr)
            if s.where is not None
            else None
        )

        # GROUP BY / HAVING / QUALIFY / ORDER BY keep DataFusion's own resolution; only their
        # subqueries are rewritten, and dot paths become brackets.
        def keep(e: Any) -> Any:
            return self.passthrough(e, [local, *outers], ctes)

        return replace(
            s,
            items=tuple(items),
            from_=new_from,
            where=where,
            group_by=tuple(g if isinstance(g, int) else keep(g) for g in s.group_by),
            having=keep(s.having) if s.having is not None else None,
            qualify=keep(s.qualify) if s.qualify is not None else None,
            order_by=tuple(
                o if isinstance(o.key, int) else replace(o, key=keep(o.key)) for o in s.order_by
            ),
        )

    def from_item(
        self, item: Any, outers: list[Scope], ctes: dict[str, list[str]], local: Scope
    ) -> Any:
        if isinstance(item, A.Join):
            return replace(
                item,
                left=self.from_item(item.left, outers, ctes, local),
                right=self.from_item(item.right, outers, ctes, local),
                on=self.passthrough(item.on, [local, *outers], ctes)
                if item.on is not None
                else None,
            )
        if isinstance(item, A.Derived):
            inner_outers = [local, *outers] if item.lateral else outers
            return replace(item, query=self.query(item.query, inner_outers, ctes))
        return item

    def passthrough(self, e: Any, outers: list[Scope], ctes: dict[str, list[str]]) -> Any:
        def fn(node: object) -> object:
            if isinstance(node, (A.Scalar, A.Exists, A.InSub)):
                return replace(node, query=self.query(node.query, outers, ctes))
            if isinstance(node, A.Field) and not node.bracket:
                return replace(
                    node, bracket=True, quoted=False, name=_ident(node.name, node.quoted)
                )
            return node

        return A.transform(e, fn)

    def expr(
        self,
        e: Any,
        local: Scope,
        outers: list[Scope],
        ctes: dict[str, list[str]],
        aliases: list[tuple[str, Any]],
        visible: int,
        alias_fn: Callable[[int], Any],
    ) -> Any:
        """Rewrite the references of ``e``, a WHERE clause or SELECT item of this scope."""
        quals_local = {q for q, _ in local}

        def path_of(node: Any) -> tuple[Any, list[tuple[str, bool, bool]]]:
            keys = []
            while isinstance(node, A.Field):
                keys.append((node.name, node.bracket, node.quoted))
                node = node.base
            return node, list(reversed(keys))

        def resolve_root(col: A.Col, dotted: bool) -> tuple[str, Any]:
            """('keep', None) | ('outer', qualifier) | ('alias', index), per the spec's lookup
            order: local columns, enclosing columns innermost first, relation qualifiers, then
            a visible alias."""
            if col.qual is not None:
                return ("keep", None)
            n = _ident(col.name, col.quoted)
            if any(c == n for _, c in local) or (dotted and n in quals_local):
                return ("keep", None)
            for scope in outers:
                hits = [q for q, c in scope if c == n]
                if len(hits) == 1:
                    return ("outer", hits[0])
                if len(hits) > 1 or (dotted and n in {q for q, _ in scope}):
                    return ("keep", None)
            matches = [i for i, (a, _) in enumerate(aliases[:visible]) if a == n]
            return ("alias", matches[0]) if len(matches) == 1 else ("keep", None)

        def rebuild(base: Any, keys: list[tuple[str, bool, bool]]) -> Any:
            for name, bracket, quoted in keys:
                base = A.Field(base, name if bracket else _ident(name, quoted), bracket=True)
            return base

        def walk_tuple(v: tuple[Any, ...]) -> tuple[Any, ...]:
            # Nested tuples: a map literal's (key, value) pairs.
            return tuple(
                walk_tuple(x) if isinstance(x, tuple) else walk(x) if is_dataclass(x) else x
                for x in v
            )

        def walk(node: Any) -> Any:
            if isinstance(node, A.Field):
                root, keys = path_of(node)
                if not isinstance(root, A.Col):
                    return rebuild(walk(root), keys)
                # A bracket right after the root leaves the root a bare name.
                kind, target = resolve_root(root, not keys[0][1])
                if kind == "outer":
                    return rebuild(replace(root, qual=target), keys)
                if kind == "alias":
                    return rebuild(alias_fn(target), keys)
                return rebuild(root, keys)
            if isinstance(node, A.Col):
                kind, target = resolve_root(node, False)
                if kind == "outer":
                    return replace(node, qual=target)
                return alias_fn(target) if kind == "alias" else node
            if isinstance(node, (A.Scalar, A.Exists, A.InSub)):
                node = replace(node, query=self.query(node.query, [local, *outers], ctes))
                return replace(node, arg=walk(node.arg)) if isinstance(node, A.InSub) else node
            if is_dataclass(node) and not isinstance(node, type):
                changed: dict[str, Any] = {}
                for f in fields(node):
                    v = getattr(node, f.name)
                    if isinstance(v, tuple):
                        changed[f.name] = walk_tuple(v)
                    elif is_dataclass(v):
                        changed[f.name] = walk(v)
                return replace(node, **changed) if changed else node
            return node

        return walk(e)


# Upstream panics reproduced in stock DataFusion, matched by message.
UPSTREAM_PANICS = {"list array": "datafusion-upstream/07 map literal with a column value"}


def _shared_panic(eng: Engines, q: A.Query, mine: Outcome) -> str | None:
    """The upstream bug a Chowder panic is, when stock DataFusion panics with the same message on
    the spec's rewrite of the query (the original's names may not plan on stock); None
    otherwise, and the panic is a gate failure."""
    text = panic_message(mine.error)
    if not text:
        return None
    try:
        rewritten = Rewriter(eng, eng.tables).query(q, [], {})
    except (Decline, RewriteCrash):
        return None
    stock = eng.run_stock(A.transform(rewritten, _make_array).sql())  # type: ignore[attr-defined]
    if not (stock.panic and text in stock.error):
        return None
    return UPSTREAM_PANICS.get(text, f"stock panics alike: {text}")


def _stock_plans(eng: Engines, sql: str) -> bool:
    """Whether stock DataFusion builds a logical plan for ``sql`` (``SessionContext.sql`` plans
    without executing)."""
    _, error = attempt(lambda: eng.stock.sql(sql))
    return error is None


def _make_array(node: object) -> object:
    return A.Func("make_array", node.items) if isinstance(node, A.ArrayLit) else node


def _sorted_rows(out: Outcome, ordered: bool) -> list[str]:
    rows = [repr(_norm(list(r), True)) for r in out.rows]
    return rows if ordered else sorted(rows)


def equivalence(
    seeds: range, per_seed: int, engines: Callable[[dict[str, Any]], Engines] = Engines
) -> GateReport:
    """Every generated query only Chowder answers must equal its stock-valid rewrite on stock."""
    report = GateReport()
    for seed in seeds:
        eng = _engines_for(report, seed, engines)
        if eng is None:
            continue
        try:
            for sql, q in _queries(seed, per_seed, shapes=False):
                assert q is not None
                _, error = attempt(
                    lambda sql=sql, q=q, eng=eng, seed=seed: _equivalent(report, eng, seed, sql, q)
                )
                if error is not None:
                    kind = "CRASH" if is_panic(error) else "HARNESS_ERROR"
                    report.add(kind, seed=seed, sql=sql, chowder=f"{type(error).__name__}: {error}")
        finally:
            eng.close()
    return report


def _equivalent(report: GateReport, eng: Engines, seed: int, sql: str, q: A.Query) -> None:
    """One query of the equivalence gate."""
    tables = eng.tables
    mine = eng.run_chowder(sql)
    if mine.panic:
        upstream = _shared_panic(eng, q, mine)
        if upstream is not None:
            report.add(f"upstream_shared_panic: {upstream}")
        else:
            report.add("CRASH", seed=seed, sql=sql, chowder=f"{mine.phase}: {mine.error}")
        return
    if not mine.ok:
        report.add("chowder_rejects")
        return
    if eng.run_stock(sql).ok:
        report.add("stock_also_answers")
        return
    ordered = total_order(q)
    try:
        rewritten = Rewriter(eng, tables).query(q, [], {})
        # Stock plans `[…]` elements without the outer scope (upstream); make_array
        # is the same array, resolved like any function call.
        twin = A.transform(rewritten, _make_array).sql()  # type: ignore[attr-defined]
    except RewriteCrash as crash:
        report.add("CRASH", seed=seed, sql=sql, chowder=f"rewrite: {crash}")
        return
    except Decline as d:
        # An answer nothing verifies is a gate failure, not a skip.
        report.add("NO_EQUIVALENT", seed=seed, sql=sql, reason=str(d))
        return
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        # A rewriter gap is reported, never hidden.
        report.add("REWRITER_ERROR", seed=seed, sql=sql, error=repr(error)[:300])
        return
    ref = eng.run_stock(twin)
    if not ref.ok and "Execution error" in ref.error and _stock_plans(eng, twin):
        # Stock plans the rewrite but can't execute it (map literals with column
        # values on DataFusion 54). Stock accepting the rewrite's names, plus Chowder
        # answering the rewrite exactly as the original, is the check instead.
        own = eng.run_chowder(twin)
        if own.ok and _sorted_rows(own, ordered) == _sorted_rows(mine, ordered):
            report.add("equiv_match_stock_plans_only")
        else:
            report.add(
                "EQUIV_DIFF",
                seed=seed,
                sql=sql,
                rewrite=twin,
                chowder=_sorted_rows(mine, ordered)[:5],
                chowder_rewrite=own.error[:200] or _sorted_rows(own, ordered)[:5],
            )
        return
    if not ref.ok:
        report.add(
            "EQUIV_STOCK_REJECTS_REWRITE",
            seed=seed,
            sql=sql,
            rewrite=twin,
            stock=ref.error[:300],
        )
    elif _sorted_rows(ref, ordered) == _sorted_rows(mine, ordered):
        report.add("equiv_match")
    else:
        report.add(
            "EQUIV_DIFF",
            seed=seed,
            sql=sql,
            rewrite=twin,
            chowder=_sorted_rows(mine, ordered)[:5],
            stock=_sorted_rows(ref, ordered)[:5],
        )


GATES: dict[str, Callable[[range, int], GateReport]] = {
    "stock-identity": stock_identity,
    "switch-off": switch_off_identity,
    "equivalence": equivalence,
}
