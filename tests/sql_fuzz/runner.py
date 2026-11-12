"""Drive the generator over seeds, classify each query with the oracle set, shrink findings."""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field

from tests.sql_fuzz.engines import Engines, Finding, attempt, classify_all, is_panic
from tests.sql_fuzz.gen import Gen, random_tables
from tests.sql_fuzz.parse import parse
from tests.sql_fuzz.shrink import shrink
from tests.sql_fuzz.sqlast import Order, Query, Select, SetOp, With, bracket_twin


def total_order(q: Query) -> bool:
    """True when the outermost ORDER BY covers every output position, so engines must agree on
    row order (the generator appends this whenever it adds a LIMIT)."""
    if isinstance(q, With):
        return total_order(q.body)
    if isinstance(q, (Select, SetOp)) and q.order_by:
        n = len(q.left.items) if isinstance(q, SetOp) else len(q.items)
        positions = {o.key for o in q.order_by if isinstance(o, Order) and isinstance(o.key, int)}
        return all(i + 1 in positions for i in range(n))
    return False


@dataclass
class Report:
    queries: int = 0
    datasets: int = 0
    outcomes: Counter[str] = field(default_factory=Counter)
    # Shrunk examples, at most ``max_per_signature`` per message shape.
    findings: list[dict[str, object]] = field(default_factory=list)
    # Every finding of every query, unshrunk: what a KNOWN_OPEN list must account for.
    all_findings: list[dict[str, object]] = field(default_factory=list)


def _signature(f: Finding) -> str:
    # Group findings by kind and the shape of their message (numbers/names stripped).
    text = re.sub(r"\d+", "N", f.detail)
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "S", text)
    return f"{f.kind}:{text[:90]}"


# Hand-written shapes from reviews, run on every dataset alongside the generated queries.
# Regression shapes: SQL as written by hand. Their ASTs come from the parser (parse.py), and
# their dot/bracket twins from the AST (bracket_twin), never from string edits.
REGRESSION_SHAPES: list[str] = [
    # #366 review P1: a probe failure caused by another candidate must not make a real column
    # alias-only (expected one row (7, -1, 1)).
    (
        "SELECT sum(g2) AS g, h2 AS h, 1 AS k FROM (SELECT 1 AS g, 2 AS h, 7 AS g2, -1 AS h2) t "
        "WHERE g > 0 AND h > 0 AND k > 0 GROUP BY h2"
    ),
    # A WHERE name that is an input column absent from GROUP BY and also a group key's alias.
    "SELECT h2 AS h, count(*) AS n FROM (SELECT 1 AS h, 3 AS h2) t WHERE h > 2 GROUP BY h2",
    "SELECT g AS a, count(*) AS n FROM t1 WHERE a > 0 GROUP BY g",
    "SELECT sum(a) AS g, count(*) AS n FROM t1 WHERE g > 0",
    # Duplicate output names, a type error and an ambiguous join column must not let an alias
    # replace a real column.
    "SELECT c, 3 AS c FROM t2",
    "SELECT TRUE AS g FROM t2 WHERE g",
    "SELECT t1.g AS f FROM t1 JOIN t1 AS y ON TRUE WHERE f > 0",
    "SELECT a AS x1, x1 AS x2, f, '' AS f FROM t1",
    # Standard SQL: the column wins in WHERE.
    "SELECT upper(s) AS s FROM t1 WHERE s LIKE '%start%'",
    # #366 review: nested dot access on a SELECT alias, in a sibling item and in WHERE, must work
    # and equal the bracket form.
    "SELECT named_struct('nested', named_struct('value', 7)) AS hit, hit.nested.value AS x",
    (
        "SELECT named_struct('nested', named_struct('value', a)) AS hit FROM t1 WHERE "
        "hit.nested.value > 0"
    ),
    (
        "SELECT named_struct('nested', named_struct('value', a)) AS hit, hit.nested.value AS x "
        "FROM t1 ORDER BY hit.nested.value NULLS FIRST"
    ),
    # A struct alias named like the table: `t1.a` is the table's column (stock DataFusion agrees).
    "SELECT named_struct('a', 7) AS t1, t1.a AS x FROM t1",
    "SELECT ns AS hit, hit.nested.value AS x FROM t1",
    # #366 review: alias paths of 5+ parts, beyond DataFusion's 4-part identifiers.
    (
        "SELECT named_struct('a', named_struct('b', named_struct('c', named_struct('d', 1)))) AS "
        "hit, hit.a.b.c.d AS x"
    ),
    "SELECT dn AS hit FROM t1 WHERE hit.core.inner.deep.nested.value > 0",
    # #366 review: an unrelated lateral alias must not break a real column's long path, and
    # unquoted parts normalize to lower case.
    (
        "SELECT 1 AS k, k + 1 AS z, st.a.b.c.D AS v FROM (SELECT named_struct('a', "
        "named_struct('b', named_struct('c', named_struct('d', 1)))) AS st) AS t"
    ),
    "SELECT 1 AS k, k + 1 AS z, T1.DN.Core.inner.DEEP.nested.Value AS v FROM t1",
    # Quoted identifiers are exact: "Key" is a field, unquoted Key means key.
    'SELECT cs."Key" AS x, "Mixed" FROM t1 JOIN t2 ON t1.id = t2.id',
    # #378 review: an ambiguous local name with a same-named outer column must be an error.
    (
        "WITH a AS (SELECT named_struct('v', 1) AS s), b AS (SELECT named_struct('v', 2) AS s), "
        "o AS (SELECT named_struct('v', 99) AS s) SELECT 1 FROM o WHERE EXISTS (SELECT 1 FROM a "
        "CROSS JOIN b WHERE s.v = 99)"
    ),
    # #378 review: aliases, outer references and dotted alias paths in every separately planned
    # expression position (array/map literals, subscripts, UNNEST, FILTER, aggregate ORDER BY,
    # window clauses, TRY_CAST, IN lists, CASE branches, function arguments).
    "SELECT 1 AS k, [k] AS b FROM t1",
    "SELECT 1 AS k FROM t1 WHERE array_has([k], 1)",
    "SELECT 1 AS k, unnest([k, k + 1]) AS u FROM t1",
    "SELECT 1 AS k, [[k], [k + 1]][2][1] AS b FROM t1",
    "SELECT 1 AS k, MAP {'k': k}['k'] AS m FROM t1 WHERE FALSE",
    "SELECT ns AS hit, [hit.nested.value][1] AS x FROM t1",
    "SELECT 1 AS k, sum(a) FILTER (WHERE k > 0) AS s FROM t1",
    "SELECT 'x' AS k, string_agg(s, ',' ORDER BY k) AS s2 FROM t1",
    "SELECT 1 AS k, sum(a) OVER (PARTITION BY k ORDER BY k NULLS FIRST) AS w FROM t1",
    "SELECT '1' AS k, TRY_CAST(k AS BIGINT) AS n FROM t1",
    "SELECT 1 AS k, (CASE WHEN k > 0 THEN [k][1] ELSE k END) AS c, abs(k) AS f FROM t1",
    "SELECT 1 AS k FROM t1 WHERE a IN (k, k + 1)",
    "SELECT id FROM t1 WHERE EXISTS (SELECT 1 FROM t2 WHERE array_has([b], t2.a))",
    "SELECT id FROM t1 WHERE EXISTS (SELECT 1 FROM t2 WHERE array_has([st.x], t2.a))",
]
REGRESSION_ASTS: dict[str, Query] = {sql: parse(sql) for sql in REGRESSION_SHAPES}
REGRESSION_TWINS: dict[str, str] = {
    sql: twin for sql, q in REGRESSION_ASTS.items() if (twin := bracket_twin(q).sql()) != q.sql()
}


def run(
    seeds: range,
    queries_per_seed: int = 40,
    shrink_findings: bool = True,
    max_per_signature: int = 2,
    stock_stats: bool = True,
) -> Report:
    report = Report()
    seen: Counter[str] = Counter()
    for seed in seeds:
        rng = random.Random(seed)
        tables = random_tables(rng)
        eng, error = attempt(lambda tables=tables: Engines(tables))
        if error is not None:
            # A dataset whose engines can't be built is a finding, not an aborted run.
            kind = "CRASH" if is_panic(error) else "HARNESS_ERROR"
            report.outcomes[kind] += 1
            detail = f"engines for seed {seed}: {type(error).__name__}: {error}"
            report.all_findings.append(
                {"kind": kind, "seed": seed, "query_index": -1, "sql": "", "detail": detail}
            )
            continue
        report.datasets += 1
        try:
            for j in range(queries_per_seed + len(REGRESSION_SHAPES)):
                if j < queries_per_seed:
                    q = Gen(random.Random((seed << 20) | j)).query()
                    sql = q.sql()
                else:
                    sql = REGRESSION_SHAPES[j - queries_per_seed]
                    q = None  # type: ignore[assignment]
                report.queries += 1
                ast = q if q is not None else REGRESSION_ASTS[sql]
                ordered = total_order(ast)
                twin = bracket_twin(ast).sql()
                found = classify_all(eng, sql, ordered, twin, ast)
                if stock_stats:
                    report.outcomes["finding" if found else "agree"] += 1
                for finding in found:
                    report.outcomes[finding.kind] += 1
                    report.all_findings.append(
                        {
                            "kind": finding.kind,
                            "seed": seed,
                            "query_index": j,
                            "sql": sql,
                            "twin": twin if twin != sql else None,
                            "detail": finding.detail,
                        }
                    )
                    sig = _signature(finding)
                    seen[sig] += 1
                    if seen[sig] > max_per_signature:
                        continue
                    small_sql, detail = sql, finding.detail
                    if shrink_findings and q is not None:

                        def still(
                            candidate: object, kind: str = finding.kind, eng: Engines = eng
                        ) -> bool:
                            cq = candidate  # a Query
                            got = classify_all(
                                eng,
                                cq.sql(),  # type: ignore[attr-defined]
                                total_order(cq),  # type: ignore[arg-type]
                                bracket_twin(cq).sql(),  # type: ignore[arg-type]
                                cq,
                            )
                            return any(g.kind == kind for g in got)

                        small = shrink(q, still)
                        small_sql = small.sql()  # type: ignore[attr-defined]
                        again = classify_all(
                            eng,
                            small_sql,
                            total_order(small),  # type: ignore[arg-type]
                            bracket_twin(small).sql(),  # type: ignore[arg-type]
                            small,
                        )
                        detail = next((g.detail for g in again if g.kind == finding.kind), detail)
                    report.findings.append(
                        {
                            "kind": finding.kind,
                            "seed": seed,
                            "query_index": j,
                            "sql": small_sql,
                            "original_sql": sql,
                            "detail": detail,
                            "tables": {n: t.to_pylist() for n, t in tables.items()},
                        }
                    )
        finally:
            eng.close()
    return report
