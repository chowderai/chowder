"""The dialect layer's remaining syntactic passes.

See vendor/datafusion-sql/PROVENANCE.txt for name-resolution changes.

- the infer type transport tokenizes with the session's SQL dialect, so it never edits text the
  session's own tokenizer reads as something else (a MySQL string with backslash escapes);
- ``"infer"(…)`` gets the same sugar as ``infer(…)``: both name the same UDF, so a name is
  Chowder's ``infer`` exactly when it normalizes to ``infer`` under the session's rules;
- ``COPY (query) TO …`` plans its query exactly like the bare query, sugar included;
- ``neighbors(emb, k, t.*)`` carries ``t``'s columns only, as DataFusion expands ``t.*``.

No model runs: infer plans against the mock inference harness and is checked at plan level.
"""

from __future__ import annotations

import chowder
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.engine._mock_inference import mock_backed_by

_DOCS = pa.table({"content": ["alpha"], "page": [0]})


def _register_docs(engine: object) -> None:
    from chowder._native import PyGenProvider

    def factory(hints) -> object:
        columns = hints.columns
        for b in _DOCS.to_batches():
            yield b if columns is None else b.select(columns)

    engine._session.register_table("docs", PyGenProvider(_DOCS.schema, factory))  # type: ignore[attr-defined]


def _docs() -> pa.Table:
    vecs = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    flat = pa.array([x for v in vecs for x in v], type=pa.float32())
    emb = pa.FixedSizeListArray.from_arrays(flat, 3)
    return pa.table({"id": pa.array(["a", "b", "c", "d"]), "embedding": emb})


# ── Pass 0: the session's dialect decides what is a string ───────────────────────────────────


def test_infer_type_transport_never_edits_a_string_the_session_dialect_reads() -> None:
    # MySQL strings take backslash escapes, so this is ONE literal under MySQL. A Generic tokenizer
    # sees `'x\'`, then an `infer(` call, and would quote `STRUCT<c INT>` inside the literal.
    with chowder.Engine(progress=False) as e:
        e.sql("SET datafusion.sql_parser.dialect = 'MySQL'").to_arrow_table()
        out = e.sql("SELECT 'x\\' infer(a, b, STRUCT<c INT>) \\'' AS s").to_arrow_table()
    assert out.to_pylist() == [{"s": "x' infer(a, b, STRUCT<c INT>) '"}]


def test_infer_type_transport_still_applies_under_mysql() -> None:
    with mock_backed_by() as e:
        _register_docs(e)
        e.sql("SET datafusion.sql_parser.dialect = 'MySQL'").to_arrow_table()
        plan = e._session.physical_plan_string(
            "SELECT infer(content, 'q', STRUCT<label VARCHAR>) AS out FROM docs"
        )
    assert "AiProjectExec" in plan


# ── infer named however it resolves ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "call",
    [
        "\"infer\"(content, 'q', BOOL)",
        "\"infer\"(content, 'q', STRUCT<label VARCHAR>)",
        "INFER(content, 'q', BOOL)",
    ],
)
def test_every_spelling_that_names_infer_gets_its_sugar(call: str) -> None:
    with mock_backed_by() as e:
        _register_docs(e)
        plan = e._session.physical_plan_string(f"SELECT {call} AS out FROM docs")
    assert "AiProjectExec" in plan


def test_a_spelling_that_names_another_function_is_left_alone() -> None:
    # Quoted names are exact: `"INFER"` is not `infer`, so it stays stock (an unknown function),
    # with the type word untouched.
    with mock_backed_by() as e, pytest.raises(chowder.SQLError) as raised:
        _register_docs(e)
        e._session.physical_plan_string("SELECT \"INFER\"(content, 'q', BOOL) AS out FROM docs")
    assert "INFER" in str(raised.value)


# ── COPY plans its query like the bare query ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "infer_call",
    ["infer(content, 'q', BOOL)", "infer(content, 'q', STRUCT<label VARCHAR>)"],
)
def test_copy_plans_infer_sugar_like_the_bare_query(infer_call: str, tmp_path) -> None:
    query = f"SELECT {infer_call} AS out FROM docs"
    with mock_backed_by() as e:
        _register_docs(e)
        bare = e._session.physical_plan_string(query)
        copied = e._session.physical_plan_string(f"COPY ({query}) TO '{tmp_path / 'o.parquet'}'")
    assert "AiProjectExec" in bare
    assert "AiProjectExec" in copied


def test_copy_canonicalizes_the_infer_schema_under_the_session_policy(tmp_path) -> None:
    # With identifier normalization off, the schema literal canonicalizes to a quoted `"Foo"`; the
    # COPY's query must plan the same literal as the bare query (EXPLAIN shows the logical call).
    query = "SELECT infer(content, 'q', STRUCT<Foo VARCHAR>) AS out FROM docs"

    def logical(engine: object, sql: str) -> str:
        rows = engine.sql(f"EXPLAIN {sql}").to_arrow_table().to_pylist()  # type: ignore[attr-defined]
        return next(r["plan"] for r in rows if r["plan_type"] == "logical_plan")

    with mock_backed_by() as e:
        _register_docs(e)
        e.sql("SET datafusion.sql_parser.enable_ident_normalization = false").to_arrow_table()
        bare = logical(e, query)
        copied = logical(e, f"COPY ({query}) TO '{tmp_path / 'o.parquet'}'")
    assert '"Foo"' in bare, bare
    assert '"Foo"' in copied, copied


def test_copy_resolves_names_like_the_bare_query(tmp_path) -> None:
    out = tmp_path / "o.parquet"
    with chowder.Engine(progress=False) as e:
        e.sql(f"COPY (SELECT 1 AS a, a + 1 AS b) TO '{out}'").to_arrow_table()
    assert pq.read_table(out).to_pylist() == [{"a": 1, "b": 2}]


# ── neighbors(emb, k, t.*) carries t's columns, as DataFusion expands t.* ─────────────────────


def test_neighbors_qualified_star_carries_only_that_relations_columns() -> None:
    a = _docs()  # noqa: F841 — autocaptured
    b = pa.table({"id": ["a", "b", "c", "d"], "score": [1, 2, 3, 4]})  # noqa: F841
    with chowder.Engine(progress=False) as e:
        out = e.sql(
            "SELECT a.id, neighbors(a.embedding, 1, a.*) AS n "
            "FROM a JOIN b ON a.id = b.id ORDER BY a.id"
        ).to_arrow_table()
    inner = out.schema.field("n").type.value_type
    assert {inner.field(i).name for i in range(inner.num_fields)} == {
        "similarity",
        "id",
        "embedding",
    }
    nearest = {row["id"]: row["n"][0]["id"] for row in out.to_pylist()}
    assert nearest["a"] == "b" and nearest["b"] == "a"


def test_neighbors_unqualified_star_over_a_join_matches_datafusions_expansion() -> None:
    # `*` over a join is every column of both sides, as `SELECT *` would project; duplicate names
    # are then rejected the same way they would be in a struct (not silently merged).
    a = _docs()  # noqa: F841 — autocaptured
    b = pa.table({"key": ["a", "b", "c", "d"], "score": [1, 2, 3, 4]})  # noqa: F841
    with chowder.Engine(progress=False) as e:
        out = e.sql(
            "SELECT neighbors(a.embedding, 1, *) AS n FROM a JOIN b ON a.id = b.key"
        ).to_arrow_table()
    inner = out.schema.field("n").type.value_type
    assert {inner.field(i).name for i in range(inner.num_fields)} == {
        "similarity",
        "id",
        "embedding",
        "key",
        "score",
    }


def test_neighbors_unknown_qualifier_is_an_error() -> None:
    a = _docs()  # noqa: F841 — autocaptured
    with chowder.Engine(progress=False) as e, pytest.raises(chowder.SQLError):
        e.sql("SELECT neighbors(embedding, 1, nope.*) AS n FROM a").to_arrow_table()


# ── infer's schema grammar is the same in every session dialect ──────────────────────────────

# Every dialect DataFusion accepts for `datafusion.sql_parser.dialect`.
_DIALECTS = [
    "Generic",
    "MySQL",
    "PostgreSQL",
    "Hive",
    "SQLite",
    "Snowflake",
    "Redshift",
    "MsSQL",
    "ClickHouse",
    "BigQuery",
    "Ansi",
    "DuckDB",
    "Databricks",
]

# Representative supported type forms, including a fourth-argument registered model alias.
_TYPES = [
    "STRUCT<a VARCHAR, b INT>",
    'STRUCT<"Foo" VARCHAR>',
    "STRUCT<Foo INT>",
    "STRUCT<e ARRAY<STRUCT<n VARCHAR, k VARCHAR>>>",
    "ARRAY<VARCHAR>",
    "ARRAY<DOUBLE>[3]",
    "ENUM('pos', 'neg')",
    "INT[3]",
    "VARCHAR[]",
    "VARCHAR[][]",
]


def _logical_infer_call(engine: object, sql: str) -> str:
    rows = engine.sql(f"EXPLAIN {sql}").to_arrow_table().to_pylist()  # type: ignore[attr-defined]
    plan = next(r["plan"] for r in rows if r["plan_type"] == "logical_plan")
    return next(line.strip() for line in plan.splitlines() if "infer(" in line)


@pytest.mark.parametrize("dialect", _DIALECTS)
def test_infer_schema_types_plan_identically_in_every_session_dialect(dialect: str) -> None:
    # The session dialect decides only where strings, comments and quoted names are; the type is
    # Chowder's dialect-independent grammar, so every dialect plans the Generic dialect's call.
    queries = [f"SELECT infer('hello', 'q', {t}) AS out" for t in _TYPES]
    with mock_backed_by() as e:
        generic = [_logical_infer_call(e, q) for q in queries]
        e.sql(f"SET datafusion.sql_parser.dialect = '{dialect}'").to_arrow_table()
        for query, want in zip(queries, generic, strict=True):
            assert _logical_infer_call(e, query) == want, (dialect, query)


# ── infer is named as DataFusion names functions, independent of identifier normalization ────

_POSITIONS = {
    "select": "EXPLAIN {q}",
    "copy": "EXPLAIN COPY ({q}) TO '/nonexistent/o.parquet'",
    "ctas": "EXPLAIN CREATE TABLE t_out AS {q}",
}


def _logical_projection(engine: object, sql: str) -> str:
    rows = engine.sql(sql).to_arrow_table().to_pylist()  # type: ignore[attr-defined]
    plan = next(r["plan"] for r in rows if r["plan_type"] == "logical_plan")
    return next(line.strip() for line in plan.splitlines() if "infer(" in line)


@pytest.mark.parametrize("normalize", ["true", "false"])
@pytest.mark.parametrize("spelling", ["infer", "INFER", "Infer", '"infer"'])
@pytest.mark.parametrize("position", sorted(_POSITIONS))
def test_every_spelling_datafusion_resolves_to_infer_gets_the_same_sugar(
    normalize: str, spelling: str, position: str
) -> None:
    # DataFusion lower-cases an unquoted FUNCTION name whatever enable_ident_normalization says
    # (that setting governs column and relation names), and keeps a quoted one exact. The sugar
    # follows the name; the normalization setting decides only the schema's FIELD names.
    field = '"Foo"' if normalize == "false" else "foo"
    want = {
        "BOOL": 'Utf8("BOOLEAN")',
        "STRUCT<Foo VARCHAR>": f'Utf8("STRUCT<{field} VARCHAR>")',
        "'STRUCT<Foo VARCHAR>'": f'Utf8("STRUCT<{field} VARCHAR>")',
    }
    with mock_backed_by() as e:
        _register_docs(e)
        e.sql(
            f"SET datafusion.sql_parser.enable_ident_normalization = {normalize}"
        ).to_arrow_table()
        for type_arg, literal in want.items():
            q = f"SELECT {spelling}(content, 'q', {type_arg}) AS out FROM docs"
            line = _logical_projection(e, _POSITIONS[position].format(q=q))
            assert f'infer(docs.content, Utf8("q"), {literal})' in line, (type_arg, line)


@pytest.mark.parametrize("normalize", ["true", "false"])
@pytest.mark.parametrize("spelling", ['"INFER"', '"Infer"'])
def test_a_quoted_name_datafusion_does_not_resolve_stays_unresolved(
    normalize: str, spelling: str
) -> None:
    # Same as stock for any function: `"ABS"(-1)` is "Invalid function 'ABS'".
    with mock_backed_by() as e:
        _register_docs(e)
        e.sql(
            f"SET datafusion.sql_parser.enable_ident_normalization = {normalize}"
        ).to_arrow_table()
        for type_arg in ["'BOOL'", "'STRUCT<Foo VARCHAR>'"]:
            with pytest.raises(chowder.SQLError, match="Invalid function"):
                e.sql(
                    f"SELECT {spelling}(content, 'q', {type_arg}) AS out FROM docs"
                ).to_arrow_table()
