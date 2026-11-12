"""Name resolution that lives in Chowder's vendored DataFusion binder (vendor/datafusion-sql):
nested paths on outer columns and dot access on expression results resolve with DataFusion's own
scoping, so a local relation always wins over an outer one."""

from __future__ import annotations

import chowder


def _rows(engine: chowder.Engine, sql: str) -> list[tuple]:
    return [tuple(row.values()) for row in engine.sql(sql).to_arrow_table().to_pylist()]


def test_a_local_schema_qualified_column_wins_over_an_outer_alias_of_the_same_name() -> None:
    # Inside the subquery, `s.emb.output` is the local column `output` of table `s.emb` (stock: 1),
    # never the outer relation `s`'s struct field `emb.output` (99).
    with chowder.Engine(progress=False) as engine:
        engine.sql("CREATE SCHEMA s").to_arrow_table()
        engine.sql("CREATE TABLE s.emb AS SELECT 1 AS output").to_arrow_table()
        engine.sql("CREATE TABLE t AS SELECT named_struct('output', 99) AS emb").to_arrow_table()
        assert _rows(engine, "SELECT (SELECT s.emb.output FROM s.emb) AS v FROM t AS s") == [(1,)]


def test_a_nested_outer_path_resolves_at_any_depth() -> None:
    with chowder.Engine(progress=False) as engine:
        engine.sql(
            "CREATE TABLE o AS SELECT named_struct('a', named_struct('b', named_struct('c', "
            "named_struct('d', 7)))) AS emb, 1 AS id"
        ).to_arrow_table()
        engine.sql("CREATE TABLE i AS SELECT 1 AS id").to_arrow_table()
        dotted = "SELECT o.id FROM o WHERE EXISTS (SELECT 1 FROM i WHERE i.id = o.emb.a.b.c.d - 6)"
        bracketed = (
            "SELECT o.id FROM o WHERE EXISTS "
            "(SELECT 1 FROM i WHERE i.id = o.emb['a']['b']['c']['d'] - 6)"
        )
        assert _rows(engine, dotted) == _rows(engine, bracketed) == [(1,)]


def test_a_dot_field_on_an_expression_folds_like_an_identifier() -> None:
    with chowder.Engine(progress=False) as engine:
        assert _rows(engine, "SELECT (named_struct('a', 1)).A AS x") == [(1,)]
        assert _rows(engine, "SELECT (named_struct('A', 1)).\"A\" AS x") == [(1,)]
