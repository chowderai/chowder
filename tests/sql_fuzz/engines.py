"""Run one SQL string on Chowder, stock DataFusion and DuckDB over the same in-memory tables, and
classify the outcome.

Oracle 1: when stock DataFusion plans and runs a query, Chowder must return the same result
(same rows, same column names and types; same order when the query's
ORDER BY is total). Any difference, rejection or panic is a finding.

Oracle 2 (the convenience layer): when stock DataFusion rejects a query only because a name
didn't resolve (Chowder's lateral-alias convenience may engage) and DuckDB — which has the same
convenience with column-wins semantics — accepts it, Chowder's rows are compared with DuckDB's
values. DuckDB is a reference, not gospel: a difference is a candidate to triage.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any

import pyarrow as pa

# Stock DataFusion failing to resolve a name or a field path: what the conveniences exist for.
# "Dot access not supported for non-string expr", "compound identifier" and "Nested identifiers
# are not yet supported for OuterReferenceColumn" are stock's limits on dotted paths (after a
# bracket, beyond 4 parts, on an outer column).
_FIELD_NOT_FOUND = re.compile(
    r"No field named|not found in struct|Schema error: No field|Invalid reference"
    r"|Dot access not supported for non-string expr|compound identifier"
    r"|Nested identifiers are not yet supported for OuterReferenceColumn",
    re.I,
)


_TASK_PANIC = re.compile(
    r"\btask \d+ panicked\b|\bpanicked at\b|\bexecution panicked with message\b"
)


def is_panic(error: BaseException) -> bool:
    """A native panic: a ``PanicException`` (a ``BaseException``, not an ``Exception``) on the
    calling thread, or one that comes back as an ordinary error: inside an execution task
    ("task 12 panicked with message ...") or caught on the thread that waits for the query
    ("query execution panicked with message ...")."""
    return type(error).__name__ == "PanicException" or bool(_TASK_PANIC.search(str(error)))


def panic_message(text: str) -> str:
    """The panic's own message ("list array") from a panic error's text, or "" if none."""
    found = re.search(r'panicked with message "([^"]+)"|PanicException: (\S.*)', text)
    return next((g for g in found.groups() if g), "").strip() if found else ""


def attempt(fn: Any) -> tuple[Any, BaseException | None]:
    """``(fn(), None)`` or ``(None, error)`` for any failure of a call into an engine, a native
    panic included; only KeyboardInterrupt and SystemExit propagate."""
    try:
        return fn(), None
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:  # a panic is a BaseException; every failure is recorded
        return None, error


@dataclass(frozen=True)
class Outcome:
    ok: bool
    rows: tuple[tuple[Any, ...], ...] = ()
    names: tuple[str, ...] = ()
    types: tuple[str, ...] = ()
    error: str = ""
    panic: bool = False
    materialize_error: str = ""
    # False only for a stock result with no rows whose optimized types couldn't be probed: its
    # ``types`` then come from the unoptimized schema and are not authoritative.
    types_verified: bool = True
    # Where a failure happened: "plan" (building the plan) or "execute" (streaming batches).
    phase: str = ""
    # The harness could not run this engine on the query (e.g. no AST to render DuckDB SQL
    # from): a HARNESS_ERROR finding, never a silent reference failure.
    harness: bool = False

    @property
    def field_not_found(self) -> bool:
        return not self.ok and bool(_FIELD_NOT_FOUND.search(self.error))


@dataclass(frozen=True)
class Finding:
    kind: str
    detail: str


def _norm(value: Any, loose: bool) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((k, _norm(v, loose)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(_norm(v, loose) for v in value)
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)) or hasattr(value, "__float__"):
        f = float(value)
        if math.isnan(f):
            return "NaN"
        if f == 0:
            f = 0.0
        if loose or isinstance(value, float):
            return round(f, 6)
        return value
    return value


def _rows(table: pa.Table, loose: bool) -> tuple[tuple[Any, ...], ...]:
    cols = [c.to_pylist() for c in table.columns]
    return tuple(tuple(_norm(col[i], loose) for col in cols) for i in range(table.num_rows))


def _relaxed(schema: pa.Schema) -> pa.Schema:
    return pa.schema([f.with_nullable(True) for f in schema])


def _outcome(fn: Any, loose: bool) -> Outcome:
    """``fn`` returns ``(plan_schema, batches)``. Rows are compared after casting every batch to
    the plan schema with nullability relaxed, so a batch whose nullability flag differs from
    another branch's (UNION ALL) doesn't decide the comparison; that defect is reported separately
    as ``materialize_error``. Types and names come from the plan schema."""
    result, error = attempt(fn)
    if error is not None:
        return Outcome(False, error=f"{type(error).__name__}: {error}"[:600], panic=is_panic(error))
    schema, batches = result
    materialize_error = ""
    try:
        pa.Table.from_batches(batches, schema=schema)
    except (pa.ArrowInvalid, pa.ArrowTypeError) as error:
        materialize_error = str(error)[:300]
    relaxed = _relaxed(schema)
    try:
        # Positional: UNION branches may also carry their own field names in their batches.
        conformed = [
            pa.RecordBatch.from_arrays(
                [col.cast(field.type) for col, field in zip(b.columns, relaxed, strict=True)],
                schema=relaxed,
            )
            for b in batches
        ]
        table = pa.Table.from_batches(conformed, schema=relaxed)
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError, ValueError) as error:
        return Outcome(False, error=f"batches do not match the plan schema: {error}"[:600])
    return Outcome(
        True,
        _rows(table, loose),
        tuple(schema.names),
        tuple(str(t) for t in schema.types),
        materialize_error=materialize_error,
    )


def duckdb_sql(query: Any) -> str:
    """The DuckDB spelling of a query, rendered from its AST (``named_struct`` becomes
    ``struct_pack``); never by editing SQL text."""
    from tests.sql_fuzz.sqlast import render

    return render(query, "duckdb")


def ast_of(sql: str, query: Any = None) -> Any:
    """``query`` when the caller has the AST; otherwise ``sql`` parsed back into one."""
    from tests.sql_fuzz.parse import parse

    return query if query is not None else parse(sql)


class Engines:
    """The three engines over one dataset. Close when done."""

    def __init__(self, tables: dict[str, pa.Table]) -> None:
        import chowder
        import datafusion
        import duckdb

        self.tables = tables
        self.chowder = chowder.Engine()
        for name, table in tables.items():
            self.chowder._register_named(name, table)
        self.stock = datafusion.SessionContext()
        for name, table in tables.items():
            # One partition holds all table batches; an empty table still needs a schema batch.
            batches = table.to_batches() or [pa.RecordBatch.from_pylist([], schema=table.schema)]
            self.stock.register_record_batches(name, [batches])
        self.last_stock = Outcome(False)
        self.last_duck = Outcome(False)
        self.duck = duckdb.connect()
        # The generator may ORDER BY a constant; DuckDB rejects that by default, the others don't.
        self.duck.execute("SET order_by_non_integer_literal = true")
        for name, table in tables.items():
            self.duck.register(name, table)

    def close(self) -> None:
        self.chowder.close()
        self.duck.close()

    def run_chowder(self, sql: str, loose: bool = False) -> Outcome:
        phase = ["plan"]

        def run() -> tuple[pa.Schema, list[pa.RecordBatch]]:
            relation = self.chowder.sql(sql)  # plans eagerly
            schema = relation.schema
            phase[0] = "execute"
            return schema, list(relation)

        out = _outcome(run, loose)
        return out if out.ok else replace(out, phase=phase[0])

    def run_stock(self, sql: str, loose: bool = False) -> Outcome:
        def run() -> tuple[pa.Schema, list[pa.RecordBatch]]:
            # datafusion-python's DataFrame.schema() is the UNOPTIMIZED logical schema, which can
            # disagree with the batches it produces (e.g. CASE/UNION coercion: schema int64,
            # batches string). The batches are the truth; fall back to schema() only when there
            # are none, and then don't compare types.
            frame = self.stock.sql(sql)
            phase[0] = "execute"
            batches = frame.collect()
            planned = frame.schema()
            if batches:
                # Names from the plan (a UNION's batches may carry a later branch's names), types
                # from the batches.
                # Keep the batch's nullability: rebuilding a field as nullable makes a
                # non-nullable literal (`SELECT 1`) look like a stock materialization failure.
                return pa.schema(
                    [f.with_name(n) for n, f in zip(planned.names, batches[0].schema, strict=True)]
                ), batches
            probed = self._stock_types(sql)
            if probed is None:
                unverified.append(True)
                return planned, batches
            # Names from the plan; types from a probe row (nullable: the probe's outer join).
            fields = [
                pa.field(n, t, f.nullable)
                for n, t, f in zip(planned.names, probed, planned, strict=True)
            ]
            return pa.schema(fields), batches

        unverified: list[bool] = []
        phase = ["plan"]
        out = _outcome(run, loose)
        if not out.ok:
            out = replace(out, phase=phase[0])
        return replace(out, types_verified=False) if unverified else out

    def _stock_types(self, sql: str) -> list[pa.DataType] | None:
        """Stock's executed column types for a query with no rows. ``DataFrame.schema()`` is
        the unoptimized schema (e.g. ``decimal128(20, 0)`` where the batches are ``(21, 0)``),
        so one all-NULL row is forced through a LEFT JOIN, built on the query's AST:
        ``SELECT __q.* FROM (SELECT 1) AS __one LEFT JOIN (q) AS __q ON TRUE``. None when the
        query can't be parsed or can't be a derived table (duplicate output names)."""
        from tests.sql_fuzz.parse import ParseError
        from tests.sql_fuzz.sqlast import Derived, Item, Join, Lit, Select

        try:
            q = ast_of(sql)
        except ParseError:
            return None
        one = Derived(Select((Item(Lit(1)),), None), "__one")
        probe = Select(
            (Item(None, star_of="__q"),), Join(one, Derived(q, "__q"), "LEFT JOIN", Lit(True))
        ).sql()
        batches, error = attempt(lambda: self.stock.sql(probe).collect())
        if error is not None:
            return None  # an error or a panic of the probe: the types stay unverified
        return list(batches[0].schema.types) if batches else None

    def run_duck(self, sql: str, query: Any = None) -> Outcome:
        """DuckDB's answer to the query, rendered in DuckDB's dialect from ``query`` (or from
        ``sql`` parsed)."""
        from tests.sql_fuzz.parse import ParseError

        try:
            duck_sql = duckdb_sql(ast_of(sql, query))
        except (ParseError, ValueError) as error:
            return Outcome(False, error=f"no DuckDB rendering: {error}", harness=True)

        def fetch() -> tuple[pa.Schema, list[pa.RecordBatch]]:
            result = self.duck.sql(duck_sql)
            if result is None:
                return pa.schema([]), []
            arrow = result.arrow()
            table = arrow.read_all() if hasattr(arrow, "read_all") else arrow
            return table.schema, table.to_batches()

        return _outcome(fetch, True)


def compare(chowder_out: Outcome, ref: Outcome, ordered: bool, loose: bool) -> str | None:
    """Return a description of the first difference, or None when equivalent. Names are compared
    regardless of row count; types are compared only when
    the reference verified them (``loose`` — DuckDB, a different engine — skips them)."""
    if len(chowder_out.names) != len(ref.names):
        return f"column count {len(chowder_out.names)} != {len(ref.names)}"
    if ordered:
        if chowder_out.rows != ref.rows:
            mine, theirs = list(chowder_out.rows)[:8], list(ref.rows)[:8]
            return f"ordered rows differ: chowder={mine} ref={theirs}"
    elif Counter(chowder_out.rows) != Counter(ref.rows):
        only_c = list((Counter(chowder_out.rows) - Counter(ref.rows)).elements())[:6]
        only_r = list((Counter(ref.rows) - Counter(chowder_out.rows)).elements())[:6]
        counts = f"chowder {len(chowder_out.rows)} rows, ref {len(ref.rows)}"
        return f"rows differ: only chowder={only_c} only ref={only_r} ({counts})"
    if not loose:
        if chowder_out.names != ref.names:
            return f"names differ: chowder={chowder_out.names} ref={ref.names}"
        if ref.types_verified and chowder_out.types != ref.types:
            return f"types differ: chowder={chowder_out.types} ref={ref.types}"
    return None


def materialize_finding(mine: Outcome, stock: Outcome) -> Finding | None:
    """Chowder's batches don't fit its own plan schema (``Relation.to_arrow_table`` fails). It is
    shared — informational — only when stock DataFusion fails the same way on the same query."""
    if not (mine.ok and mine.materialize_error):
        return None
    if stock.ok and stock.materialize_error:
        return Finding("MATERIALIZE_SHARED", mine.materialize_error)
    return Finding(
        "MATERIALIZE",
        f"to_arrow_table fails where stock's batches conform: {mine.materialize_error}",
    )


# Most severe first. Every check runs on every query; the first kind is the query's verdict and
# none hides another.
SEVERITY = (
    "CRASH",
    "HARNESS_ERROR",
    "O1_MISMATCH",
    "O1_NAMES",
    "O1_REJECT",
    "DOT_BRACKET",
    "MATERIALIZE",
    "AMBIGUITY_ACCEPT",
    "O2_MISMATCH",
    "NOTE_MISMATCH",
    "NOTE_ACCEPT",
    "TYPES_UNVERIFIED",
    "O2_ACCEPT_ONLY_CHOWDER",
    "MATERIALIZE_SHARED",
)


def classify(
    eng: Engines, sql: str, ordered: bool, twin: str | None = None, query: Any = None
) -> Finding | None:
    """The most severe of ``classify_all``'s findings, or None."""
    found = classify_all(eng, sql, ordered, twin, query)
    return found[0] if found else None


def classify_all(
    eng: Engines, sql: str, ordered: bool, twin: str | None = None, query: Any = None
) -> list[Finding]:
    """Run every oracle on one query and return all findings, most severe first.

    ``twin`` is the same query with struct field access in bracket form (``hit['a']['b']`` for
    ``hit.a.b``). Oracle 3: Chowder must treat both spellings identically — same acceptance and
    same rows. It runs whatever the other oracles found."""
    result, error = attempt(lambda: _oracles(eng, sql, ordered, query))
    if error is not None:
        # The oracles themselves failed (each engine call is guarded; this is the harness): a
        # finding, never an aborted run.
        kind = "CRASH" if is_panic(error) else "HARNESS_ERROR"
        return [Finding(kind, f"oracles: {type(error).__name__}: {error}"[:600])]
    found, mine = result
    if twin is not None and twin != sql:
        other = eng.run_chowder(twin)
        if other.panic:
            found.append(
                Finding(
                    "CRASH", f"bracket form panicked ({other.phase}): {other.error[:300]} | {twin}"
                )
            )
        elif mine.ok != other.ok:
            dot = "ok" if mine.ok else mine.error[:240]
            bracket = "ok" if other.ok else other.error[:240]
            found.append(
                Finding("DOT_BRACKET", f"dot form: {dot} | bracket form: {bracket} | {twin}")
            )
        elif mine.ok:
            # Names differ by spelling (`hit.a` vs `hit[a]`); rows and types must not.
            diff = compare(mine, replace(other, names=mine.names), ordered, loose=False)
            if diff is not None:
                found.append(Finding("DOT_BRACKET", f"{diff} | bracket form: {twin}"))
    return sorted(found, key=lambda f: SEVERITY.index(f.kind))


AMBIGUOUS = re.compile(r"ambiguous", re.I)


def _oracles(
    eng: Engines, sql: str, ordered: bool, query: Any = None
) -> tuple[list[Finding], Outcome]:
    """Every single-query oracle; none is skipped because another fired."""
    found: list[Finding] = []
    stock = eng.run_stock(sql)
    eng.last_stock = stock
    mine = eng.run_chowder(sql)
    if mine.panic:
        found.append(Finding("CRASH", f"{mine.phase} panic: {mine.error}"))
    duck = eng.run_duck(sql, query) if mine.ok else Outcome(False)
    eng.last_duck = duck
    if duck.harness:
        # No DuckDB comparison could be made: report it rather than reading it as DuckDB
        # rejecting the query (which would make a Chowder-only answer merely informational).
        found.append(Finding("HARNESS_ERROR", duck.error))
    if mine.ok and not duck.ok and not duck.harness and AMBIGUOUS.search(duck.error):
        # DuckDB reports an ambiguous reference and Chowder answers anyway. Stock DataFusion may
        # answer too (it resolves some ambiguous correlated names silently), so Oracle 1's
        # agreement doesn't clear it.
        found.append(Finding("AMBIGUITY_ACCEPT", f"duckdb: {duck.error[:200]}"))
    materialized = materialize_finding(mine, stock)
    if materialized is not None:
        found.append(materialized)
    if stock.ok:
        if not mine.ok and not mine.panic:
            found.append(Finding("O1_REJECT", f"stock DataFusion ran it; chowder: {mine.error}"))
        elif mine.ok:
            diff = compare(mine, stock, ordered, loose=False)
            if diff is not None:
                kind = "O1_NAMES" if diff.startswith(("names", "types")) else "O1_MISMATCH"
                found.append(Finding(kind, diff))
            elif not stock.types_verified and mine.types != stock.types:
                found.append(
                    Finding(
                        "TYPES_UNVERIFIED",
                        f"no rows, and stock's executed types couldn't be probed: chowder="
                        f"{mine.types} stock (unoptimized)={stock.types}",
                    )
                )
    elif mine.ok and not duck.harness:
        # Chowder accepted a query stock DataFusion rejected; classify the rejection reason.
        if not duck.ok:
            kind = "O2_ACCEPT_ONLY_CHOWDER" if stock.field_not_found else "NOTE_ACCEPT"
            found.append(Finding(kind, f"stock: {stock.error[:200]} | duckdb: {duck.error[:200]}"))
        else:
            mine_loose = eng.run_chowder(sql, loose=True)
            diff = compare(mine_loose, duck, ordered, loose=True)
            if diff is not None:
                kind = "O2_MISMATCH" if stock.field_not_found else "NOTE_MISMATCH"
                found.append(Finding(kind, f"vs DuckDB: {diff} | stock: {stock.error[:160]}"))
    return found, mine
