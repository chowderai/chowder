"""Self-kNN owns its input relation through every optimizer pass and AI lowering."""

from __future__ import annotations

from types import SimpleNamespace

import chowder
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from chowder._native import PyGenProvider

from tests.engine._mock_inference import (
    _StubBackedServer,
    mock_backed_by,
    qwen_embedding_user_text,
)

_VECTORS = [[1.0, 0.0], [0.8, 0.6], [0.99, 0.1], [0.95, 0.3]]


def _table() -> pa.Table:
    return pa.table(
        {
            "id": list("abcd"),
            "content": [f"doc {i}" for i in range(4)],
            "emb": pa.array(_VECTORS, type=pa.list_(pa.float32(), 2)),
            "unused": ["wide payload " * 1000] * 4,
        }
    )


def _source(engine, table, kind, tmp_path) -> str:
    if kind == "memory":
        engine._session.register_memtable("docs", table)
        return "docs"
    if kind == "parquet":
        path = tmp_path / "vectors.parquet"
        pq.write_table(table, path, row_group_size=1)
        return f"'{path}'"

    def factory(hints):
        for batch in table.to_batches(max_chunksize=1):
            yield batch if hints.columns is None else batch.select(hints.columns)

    engine._session.register_table("docs", PyGenProvider(table.schema, factory))
    return "docs"


def _call(function: str, embedding: str = "emb") -> str:
    if function == "neighbors":
        return f"neighbors({embedding}, 1, (id))"
    return f"clusterize({embedding}, 0.9, 1)"


def _identities(rows, function):
    return [
        (row["id"], [n["id"] for n in row["result"]] if function == "neighbors" else row["result"])
        for row in rows
    ]


@pytest.mark.parametrize("kind", ["memory", "stream", "parquet"])
@pytest.mark.parametrize("function", ["neighbors", "clusterize"])
@pytest.mark.parametrize("wrapper", ["filter", "cte", "join"])
def test_outer_relational_operations_preserve_knn_input(tmp_path, kind, function, wrapper):
    with chowder.Engine(progress=False) as engine:
        source = _source(engine, _table(), kind, tmp_path)
        inner = f"SELECT id, {_call(function)} AS result FROM {source}"
        full = engine.sql(inner + " ORDER BY id").to_arrow_table().to_pylist()
        if wrapper == "filter":
            query = f"SELECT * FROM ({inner}) WHERE id IN ('a', 'b') ORDER BY id"
        elif wrapper == "cte":
            query = (
                f"WITH graph AS ({inner}) SELECT * FROM graph WHERE id IN ('a', 'b') ORDER BY id"
            )
        else:
            query = (
                f"SELECT graph.* FROM ({inner}) graph "
                "JOIN (VALUES ('a'), ('b')) allowed(id) USING (id) ORDER BY id"
            )
        actual = engine.sql(query).to_arrow_table().to_pylist()
        assert _identities(actual, function) == _identities(full[:2], function)
        # The same restriction inside the input query deliberately changes the pool.
        restricted = (
            engine.sql(
                f"SELECT id, {_call(function)} AS result FROM {source} "
                "WHERE id IN ('a', 'b') ORDER BY id"
            )
            .to_arrow_table()
            .to_pylist()
        )
        if function == "neighbors":
            assert _identities(restricted, function) == [("a", ["b"]), ("b", ["a"])]
        else:
            assert len({row["result"] for row in restricted}) == 2
        assert actual[0]["id"] == "a" and len(actual) == 2


@pytest.mark.parametrize("kind", ["memory", "stream", "parquet"])
@pytest.mark.parametrize("function", ["neighbors", "clusterize"])
@pytest.mark.parametrize("form", ["sibling_infer", "sibling_embed", "nested_embed"])
def test_ai_topk_preserves_knn_input(tmp_path, kind, function, form):
    def embed(text):
        index = int(qwen_embedding_user_text(text).split()[-1])
        return _VECTORS[index] + [0.0] * 1022

    class Ask:
        def batch(self, items):
            return [SimpleNamespace(answer=True, confidence=None) for _ in items]

    server = _StubBackedServer(ask=Ask(), embed=embed)
    with mock_backed_by(server=server) as engine:
        source = _source(engine, _table(), kind, tmp_path)
        expected = (
            engine.sql(f"SELECT id, {_call(function)} AS result FROM {source} ORDER BY id")
            .to_arrow_table()
            .to_pylist()[:2]
        )
        if form == "nested_embed":
            columns = f"id, {_call(function, 'embed(content).output')} AS result"
        else:
            ai = (
                "infer(content, 'q?', BOOL).output"
                if form == "sibling_infer"
                else "embed(content).output"
            )
            columns = f"id, {_call(function)} AS result, {ai} AS ai"
        relation = engine.sql(f"SELECT {columns} FROM {source} ORDER BY id LIMIT 2")
        plan = relation.explain()
        actual = relation.to_arrow_table().to_pylist()
        assert _identities(actual, function) == _identities(expected, function)
        assert "AiProjectExec" in plan
        # Nested embedding must evaluate the FULL pool; sibling AI needs only output rows.
        assert len(server.at_start) == (4 if form == "nested_embed" else 2)
        if form == "nested_embed":
            assert plan.index("KnnGraphExec") < plan.index("AiProjectExec"), plan


@pytest.mark.parametrize("kind", ["memory", "stream"])
@pytest.mark.parametrize("function", ["neighbors", "clusterize"])
def test_knn_embedding_keeps_concurrency_across_single_row_batches(tmp_path, kind, function):
    batches = [pa.record_batch({"id": [str(i)], "content": [f"distinct {i}"]}) for i in range(24)]
    table = pa.Table.from_batches(batches)
    parallel = 4
    server = _StubBackedServer(hold_until_inflight=parallel + 1)
    runtime = chowder.LocalRuntimeConfig(llama_cpp={"parallel": parallel})
    with mock_backed_by(server=server, local_runtime=runtime) as engine:
        source = _source(engine, table, kind, tmp_path)
        relation = engine.sql(
            f"SELECT id, {_call(function, 'embed(content).output')} AS result FROM {source} LIMIT 1"
        )
        plan = relation.explain()
        assert plan.index("KnnGraphExec") < plan.index("AiProjectExec"), plan
        assert relation.to_arrow_table().num_rows == 1
    assert len(server.at_start) == 24, "the full candidate relation must be embedded"
    assert server.peak_inflight == parallel, "embedding drained at each one-row batch boundary"


@pytest.mark.parametrize("kind", ["memory", "stream", "parquet"])
def test_graph_composes_in_windows_and_constant_expressions(tmp_path, kind):
    with chowder.Engine(progress=False) as engine:
        source = _source(engine, _table(), kind, tmp_path)
        rows = (
            engine.sql(
                "SELECT id, count(*) OVER (PARTITION BY clusterize(emb, 0.45 + 0.45, 1)) n "
                f"FROM {source} ORDER BY id LIMIT 2"
            )
            .to_arrow_table()
            .to_pylist()
        )
        assert rows == [{"id": "a", "n": 4}, {"id": "b", "n": 4}]
        rows = (
            engine.sql(f"SELECT neighbors(emb, 1 + 1, (id)) AS nn FROM {source} LIMIT 1")
            .to_arrow_table()
            .to_pylist()
        )
        assert len(rows[0]["nn"]) == 2


def test_graph_operands_allow_source_column_pruning():
    table = _table()
    requests = []

    def factory(hints):
        requests.append(hints.columns)
        for batch in table.to_batches():
            yield batch if hints.columns is None else batch.select(hints.columns)

    with chowder.Engine(progress=False) as engine:
        engine._session.register_table("docs", PyGenProvider(table.schema, factory))
        engine.sql("SELECT id, neighbors(emb, 1, (id)) FROM docs LIMIT 1").to_arrow_table()
    assert requests and all(set(columns) == {"id", "emb"} for columns in requests)


def test_stored_struct_embedding_keeps_index_cache_identity():
    table = _table()
    vectors = pa.table(
        {
            "id": table["id"],
            "stored": pa.StructArray.from_arrays([table["emb"].combine_chunks()], ["output"]),
            "__knn_result_0": ["user column"] * 4,
        }
    )
    with chowder.Engine(progress=False) as engine:
        engine._session.register_memtable("docs", vectors)
        query = "SELECT id, neighbors(stored.output, 1, (id)) nn, __knn_result_0 FROM docs LIMIT 1"
        first = engine.sql(query).to_arrow_table().to_pylist()
        assert first[0]["nn"][0]["id"] == "c"
        assert first[0]["__knn_result_0"] == "user column"
        assert engine._session.knn_index_builds() == 1
        assert engine.sql(query).to_arrow_table().to_pylist() == first
        assert engine._session.knn_index_builds() == 1


@pytest.mark.parametrize("kind", ["memory", "stream", "parquet"])
def test_ai_carried_operand_is_evaluated_for_the_neighbor_relation(tmp_path, kind):
    class Ask:
        def batch(self, pairs):
            return [
                SimpleNamespace(answer=document == "doc 2", confidence=None)
                for _, document in pairs
            ]

    server = _StubBackedServer(ask=Ask())
    with mock_backed_by(server=server) as engine:
        source = _source(engine, _table(), kind, tmp_path)
        relation = engine.sql(
            "SELECT id, neighbors(emb, 1, id, infer(content, 'q?', BOOL).output) nn "
            f"FROM {source} ORDER BY id LIMIT 1"
        )
        assert relation.schema.field("nn").type.value_type.names == ["similarity", "id", "col_1"]
        plan = relation.explain()
        rows = relation.to_arrow_table().to_pylist()
        assert rows[0]["nn"][0]["id"] == "c"
        assert rows[0]["nn"][0]["col_1"] is True
        assert plan.index("KnnGraphExec") < plan.index("AiProjectExec"), plan
    assert len(server.at_start) == 4


@pytest.mark.parametrize("kind", ["memory", "stream", "parquet"])
@pytest.mark.parametrize("function", ["neighbors", "clusterize"])
@pytest.mark.parametrize("consumer", ["count", "id", "limited", "filtered", "union", "window"])
def test_unused_graph_and_embedding_producers_are_eliminated(tmp_path, kind, function, consumer):
    server = _StubBackedServer()
    with mock_backed_by(server=server) as engine:
        source = _source(engine, _table(), kind, tmp_path)
        inner = f"SELECT id, {_call(function, 'embed(content).output')} nn FROM {source}"
        if consumer == "count":
            query, expected = f"SELECT count(*) n FROM ({inner})", [{"n": 4}]
        elif consumer == "id":
            query = f"SELECT id FROM ({inner}) ORDER BY id"
            expected = [{"id": x} for x in "abcd"]
        elif consumer == "limited":
            query, expected = f"SELECT count(*) n FROM ({inner} LIMIT 2)", [{"n": 2}]
        elif consumer == "filtered":
            query = f"SELECT id FROM ({inner}) WHERE id IN ('a', 'b') ORDER BY id"
            expected = [{"id": x} for x in "ab"]
        elif consumer == "window":
            query = f"SELECT id, row_number() OVER (ORDER BY id) rn FROM ({inner}) ORDER BY id"
            expected = [{"id": x, "rn": i + 1} for i, x in enumerate("abcd")]
        else:
            query = f"SELECT id FROM (({inner}) UNION ALL ({inner})) ORDER BY id"
            expected = [{"id": x} for x in "aabbccdd"]
        relation = engine.sql(query)
        plan = relation.explain()
        assert relation.to_arrow_table().to_pylist() == expected
        assert "KnnGraphExec" not in plan, plan
        assert "AiProjectExec" not in plan, plan
    assert server.at_start == [], "unused graph operands must make zero embedding requests"


@pytest.mark.parametrize("function", ["neighbors", "clusterize"])
@pytest.mark.parametrize("consumer", ["predicate", "sort", "distinct", "group"])
def test_graph_is_retained_when_its_result_affects_relational_behavior(
    tmp_path, function, consumer
):
    server = _StubBackedServer()
    with mock_backed_by(server=server) as engine:
        source = _source(engine, _table(), "memory", tmp_path)
        inner = f"SELECT id, {_call(function, 'embed(content).output')} nn FROM {source}"
        value = "array_length(nn)" if function == "neighbors" else "nn"
        if consumer == "predicate":
            query = f"SELECT id FROM ({inner}) WHERE {value} >= 0"
        elif consumer == "sort":
            query = f"SELECT id FROM ({inner}) ORDER BY {value} LIMIT 1"
        elif consumer == "group":
            query = f"SELECT count(*) n FROM ({inner}) GROUP BY {value}"
        else:
            query = f"SELECT count(*) n FROM (SELECT DISTINCT nn FROM ({inner}))"
        relation = engine.sql(query)
        assert "KnnGraphExec" in relation.explain()
        assert relation.to_arrow_table().num_rows > 0
    assert len(server.at_start) == 4


def test_dead_graph_elimination_reaches_a_fixed_point_in_one_optimizer_pass(tmp_path):
    server = _StubBackedServer()
    with mock_backed_by(server=server) as engine:
        source = _source(engine, _table(), "memory", tmp_path)
        engine.sql("SET datafusion.optimizer.max_passes = 1").to_arrow_table()
        embedded = f"SELECT id, embed(content).output vector FROM {source}"
        first = f"SELECT id, vector, neighbors(vector, 1, (id)) first FROM ({embedded})"
        second = f"SELECT id, neighbors(vector, 1, id, first) second FROM ({first})"
        relation = engine.sql(f"SELECT id FROM ({second}) ORDER BY id")
        plan = relation.explain()
        assert relation.to_arrow_table().to_pylist() == [{"id": x} for x in "abcd"]
        assert "KnnGraphExec" not in plan, plan
        assert "AiProjectExec" not in plan, plan
    assert server.at_start == []


def test_dead_graph_keeps_an_embedding_selected_by_another_consumer(tmp_path):
    server = _StubBackedServer()
    with mock_backed_by(server=server) as engine:
        source = _source(engine, _table(), "memory", tmp_path)
        embedded = f"SELECT id, embed(content).output vector FROM {source}"
        inner = f"SELECT id, vector, neighbors(vector, 1, (id)) nn FROM ({embedded})"
        relation = engine.sql(f"SELECT id, vector FROM ({inner}) ORDER BY id")
        plan = relation.explain()
        rows = relation.to_arrow_table().to_pylist()
        assert [row["id"] for row in rows] == list("abcd")
        assert all(len(row["vector"]) == 1024 for row in rows)
        assert "KnnGraphExec" not in plan, plan
        assert "AiProjectExec" in plan, plan
    assert len(server.at_start) == 4


@pytest.mark.parametrize("function", ["neighbors", "clusterize"])
def test_correlated_predicate_keeps_graph_result(tmp_path, function):
    server = _StubBackedServer()
    with mock_backed_by(server=server) as engine:
        source = _source(engine, _table(), "memory", tmp_path)
        inner = f"SELECT id, {_call(function, 'embed(content).output')} nn FROM {source}"
        value = "array_length(graph.nn)" if function == "neighbors" else "graph.nn"
        relation = engine.sql(
            f"SELECT id FROM ({inner}) graph WHERE EXISTS (SELECT 1 WHERE {value} >= 0)"
        )
        assert "KnnGraphExec" in relation.explain()
        assert relation.to_arrow_table().num_rows > 0
    assert len(server.at_start) == 4


def test_unnest_keeps_graph_even_when_only_its_row_count_is_used(tmp_path):
    server = _StubBackedServer()
    with mock_backed_by(server=server) as engine:
        source = _source(engine, _table(), "memory", tmp_path)
        inner = f"SELECT neighbors(embed(content).output, 1, (id)) nn FROM {source}"
        relation = engine.sql(f"SELECT count(*) n FROM (SELECT unnest(nn) edge FROM ({inner}))")
        assert "KnnGraphExec" in relation.explain()
        assert relation.to_arrow_table().to_pylist() == [{"n": 4}]
    assert len(server.at_start) == 4
