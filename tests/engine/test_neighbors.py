"""`neighbors()` — the relation-aware kNN operator (KnnGraphExec). Non-AI: a plain
`FixedSizeList<float32, N>` embedding column, no model / no mock inference. Verifies the output
struct shape, self-exclusion, payload gathering, and k-clamping (src/knn/mod.rs)."""

from __future__ import annotations

from pathlib import Path

import chowder
import pyarrow as pa
import pytest
from chowder._native import format_sql_types


def _docs() -> pa.Table:
    # a≈b (nearly parallel), c/d orthogonal → a's nearest = b, b's nearest = a (cosine).
    vecs = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    flat = pa.array([x for v in vecs for x in v], type=pa.float32())
    emb = pa.FixedSizeListArray.from_arrays(flat, 3)
    return pa.table({"id": pa.array(["a", "b", "c", "d"]), "embedding": emb})


@pytest.mark.parametrize("file_source", [False, True], ids=["memory", "parquet"])
@pytest.mark.parametrize(
    ("query", "start", "stop"),
    [
        ("SELECT {cols} FROM {source} LIMIT 1", 0, 1),
        ("SELECT {cols} FROM {source} LIMIT 2 OFFSET 1", 1, 3),
        ("SELECT {cols} FROM {source} ORDER BY id LIMIT 1", 0, 1),
        ("SELECT * FROM (SELECT {cols} FROM {source}) LIMIT 2", 0, 2),
        ("SELECT * FROM (SELECT {cols} FROM {source} LIMIT 3) LIMIT 2", 0, 2),
        ("SELECT {cols} FROM {source} LIMIT 0", 0, 0),
    ],
)
@pytest.mark.parametrize(
    "expr",
    ["neighbors(embedding, 1, (id))", "clusterize(embedding, 0.9, 1)"],
    ids=["neighbors", "clusterize"],
)
def test_output_limit_preserves_knn_candidate_pool(
    tmp_path, file_source: bool, query: str, start: int, stop: int, expr: str
) -> None:
    import pyarrow.parquet as pq

    # a's nearest is c, b's nearest is d: both lie outside LIMIT 2.
    # The full graph connects a-c-d-b, while the first two rows are separate clusters.
    vecs = [[1.0, 0.0], [0.8, 0.6], [0.99, 0.1], [0.95, 0.3]]
    t = pa.table(
        {
            "id": list("abcd"),
            "embedding": pa.FixedSizeListArray.from_arrays(
                pa.array([x for v in vecs for x in v], type=pa.float32()), 2
            ),
        }
    )
    source = "t"
    if file_source:
        path = tmp_path / "vectors.parquet"
        pq.write_table(t, path, row_group_size=2)
        source = f"'{path}'"
    cols = f"id, {expr} AS result"
    with chowder.Engine(progress=False) as e:
        full = e.sql(f"SELECT {cols} FROM {source} ORDER BY id").to_arrow_table().to_pylist()
        if expr.startswith("neighbors"):
            assert full[0]["result"][0]["id"] == "c"
            assert full[1]["result"][0]["id"] == "d"
        else:
            assert len({r["result"] for r in full}) == 1
        actual = e.sql(query.format(cols=cols, source=source)).to_arrow_table().to_pylist()
        assert actual == full[start:stop]

        # A limit deliberately INSIDE the input relation still defines a smaller pool.
        limited_input = (
            e.sql(f"SELECT {cols} FROM (SELECT * FROM {source} LIMIT 2) LIMIT 2")
            .to_arrow_table()
            .to_pylist()
        )
        if expr.startswith("neighbors"):
            assert [r["result"][0]["id"] for r in limited_input] == ["b", "a"]
        else:
            assert len({r["result"] for r in limited_input}) == 2


def test_neighbors_across_multiple_input_batches() -> None:
    # A MULTI-BATCH MemTable (2 record batches) exercises the operator's per-batch build/probe and
    # the cross-seam `interleave` gather: a neighbor in a DIFFERENT batch than the row querying it.
    # Distinct angles make every row's nearest unambiguous (no HNSW-order-dependent tie). Global
    # ordinals span the seam: a,b in batch 0; c,d in batch 1.
    def _rb(ids: list[str], vecs: list[list[float]]) -> pa.RecordBatch:
        flat = pa.array([x for v in vecs for x in v], type=pa.float32())
        emb = pa.FixedSizeListArray.from_arrays(flat, 3)
        return pa.record_batch({"id": pa.array(ids), "emb": emb})

    b0 = _rb(["a", "b"], [[1.0, 0.0, 0.0], [0.94, 0.34, 0.0]])
    b1 = _rb(["c", "d"], [[0.57, 0.82, 0.0], [-0.17, 0.98, 0.0]])
    t = pa.Table.from_batches([b0, b1])
    assert len(t.to_batches()) == 2, "the test needs a genuinely multi-batch input"
    with chowder.Engine(progress=False) as e:
        out = e.sql(
            "SELECT id, neighbors(emb, 1, (id)) AS nbrs FROM t ORDER BY id"
        ).to_arrow_table()
        nearest = {row["id"]: row["nbrs"][0]["id"] for row in out.to_pylist()}
        # a↔b closest; c's nearest is b (across the seam); d's nearest is c.
        assert nearest == {"a": "b", "b": "a", "c": "b", "d": "c"}, nearest
        clusters = e.sql("SELECT clusterize(emb, 0.9) AS c FROM t ORDER BY id").to_arrow_table()
        # a,b merge (cosine dist ~0.06 < 0.1); c, d each their own singleton.
        cl = clusters.column("c").to_pylist()
        assert cl[0] == cl[1] and len({*cl}) == 3, cl


def test_out_of_core_spill_path_matches_in_memory(tmp_path: object) -> None:
    # A file scan takes the SPILL path (run_spilled); a MemTable takes the HOLD path (run_held).
    # Over identical data they must agree, proving the spill round-trip. row_group_size=2 makes a
    # multi-batch scan, so the cross-batch build + gather run through the spill file, across seams.
    import pyarrow.parquet as pq

    # Two well-separated groups on the unit circle; distinct pairwise gaps -> every nearest is
    # unambiguous (no HNSW-order-dependent tie) and clusterize gives exactly {a,b,c} and {d,e,f}.
    pts = [
        [1.0, 0.0, 0],
        [0.978, 0.208, 0],
        [0.906, 0.423, 0],  # a,b,c near 0-25deg
        [-0.866, 0.5, 0],
        [-0.956, 0.292, 0],
        [-0.999, 0.035, 0],  # d,e,f near 150-178deg
    ]
    flat = pa.array([x for v in pts for x in v], type=pa.float32())
    emb = pa.FixedSizeListArray.from_arrays(flat, 3)
    tbl = pa.table({"id": pa.array(list("abcdef")), "emb": emb})
    path = tmp_path / "vec.parquet"  # type: ignore[operator]
    pq.write_table(tbl, path, row_group_size=2)  # multiple row groups -> multi-batch file scan

    def partition(rows: list[dict]) -> frozenset:
        by_label: dict = {}
        for r in rows:
            by_label.setdefault(r["c"], set()).add(r["id"])
        return frozenset(frozenset(s) for s in by_label.values())

    def nearest(rows: list[dict]) -> dict:
        return {r["id"]: r["nn"][0]["id"] for r in rows}

    with chowder.Engine(progress=False) as e:
        t = tbl  # noqa: F841 — in-memory MemTable (hold path), autocaptured into the query below
        e._session.register_listing("vfile", [str(path)], "parquet", "", tbl.schema, pa.schema([]))
        cq = "SELECT id, clusterize(emb, 0.9) AS c FROM {} ORDER BY id"
        nq = "SELECT id, neighbors(emb, 1, (id)) AS nn FROM {} ORDER BY id"
        mem_c = e.sql(cq.format("t")).to_arrow_table().to_pylist()
        file_c = e.sql(cq.format("vfile")).to_arrow_table().to_pylist()
        mem_n = e.sql(nq.format("t")).to_arrow_table().to_pylist()
        file_n = e.sql(nq.format("vfile")).to_arrow_table().to_pylist()

    assert partition(mem_c) == partition(file_c), (partition(mem_c), partition(file_c))
    assert nearest(mem_n) == nearest(file_n), (nearest(mem_n), nearest(file_n))


def test_out_of_core_wide_projection_spill_matches_in_memory(tmp_path: object) -> None:
    # (a) A WIDE neighbors() projection (id + big text) over a file source (always out-of-core)
    # drives the mmap-backed carried gather (run_spilled Spill): carried columns are read back
    # zero-copy off the carried spill, not re-materialized into heap. Must match in-memory.
    import pyarrow.parquet as pq

    # Two well-separated groups on the unit circle (distinct pairwise gaps → unambiguous top-2, no
    # HNSW-order tie); each group's 2 nearest are its same-group members.
    pts = [
        [1.0, 0.0, 0],
        [0.978, 0.208, 0],
        [0.906, 0.423, 0],  # a,b,c near 0-25deg
        [-0.866, 0.5, 0],
        [-0.956, 0.292, 0],
        [-0.999, 0.035, 0],  # d,e,f near 150-178deg
    ]
    flat = pa.array([x for v in pts for x in v], type=pa.float32())
    emb = pa.FixedSizeListArray.from_arrays(flat, 3)
    # A "wide" carried column so the gather is a real payload, not a rounding error.
    notes = pa.array([f"row {c} " + ("lorem ipsum dolor " * 16) for c in "abcdef"])
    tbl = pa.table({"id": pa.array(list("abcdef")), "note": notes, "emb": emb})
    path = tmp_path / "wide.parquet"  # type: ignore[operator]
    pq.write_table(tbl, path, row_group_size=2)  # multi-batch scan → cross-batch gather

    q = "SELECT id, neighbors(emb, 2, (id, note)) AS nn FROM {} ORDER BY id"

    def gathered(rows: list[dict]) -> dict:
        # per source row: [(neighbor_id, neighbor_note), ...] nearest-first — the carried payload.
        return {r["id"]: [(n["id"], n["note"]) for n in r["nn"]] for r in rows}

    with chowder.Engine(progress=False) as e:
        t = tbl  # noqa: F841 — in-memory MemTable (run_held; carried held as zero-copy views)
        mem = gathered(e.sql(q.format("t")).to_arrow_table().to_pylist())

    with chowder.Engine(progress=False) as e:
        e._session.register_listing("vfile", [str(path)], "parquet", "", tbl.schema, pa.schema([]))
        spilled = gathered(e.sql(q.format("vfile")).to_arrow_table().to_pylist())

    assert spilled == mem, (spilled, mem)
    ids, ns = tbl.column("id").to_pylist(), tbl.column("note").to_pylist()
    src_note = dict(zip(ids, ns, strict=True))
    for lst in spilled.values():
        for nid, note in lst:
            assert note == src_note[nid] and len(note) > 100, note


def test_out_of_core_file_source_spills(tmp_path: object) -> None:
    # File sources must remain correct through the spill path; separated groups
    # make nearest neighbors unambiguous.
    import pyarrow.parquet as pq

    pts = [
        [1.0, 0.0, 0],
        [0.978, 0.208, 0],
        [0.906, 0.423, 0],
        [-0.866, 0.5, 0],
        [-0.956, 0.292, 0],
        [-0.999, 0.035, 0],
    ]
    flat = pa.array([x for v in pts for x in v], type=pa.float32())
    emb = pa.FixedSizeListArray.from_arrays(flat, 3)
    tbl = pa.table({"id": pa.array(list("abcdef")), "emb": emb})
    path = tmp_path / "spill.parquet"  # type: ignore[operator]
    pq.write_table(tbl, path, row_group_size=2)
    with chowder.Engine(progress=False) as e:
        e._session.register_listing("t", [str(path)], "parquet", "", tbl.schema, pa.schema([]))
        q = "SELECT id, neighbors(emb, 1, (id)) AS nn FROM t ORDER BY id"
        nn = e.sql(q).to_arrow_table().to_pylist()
        nearest = {r["id"]: r["nn"][0]["id"] for r in nn}
        assert nearest == {"a": "b", "b": "a", "c": "b", "d": "e", "e": "d", "f": "e"}, nearest
        cl = (
            e.sql("SELECT clusterize(emb, 0.9) AS c FROM t")
            .to_arrow_table()
            .column("c")
            .to_pylist()
        )
        assert len({*cl}) == 2, cl  # {a,b,c} and {d,e,f}


def test_out_of_core_spill_handles_dictionary_columns(tmp_path: object) -> None:
    # A Dictionary-encoded ECHOED column with different per-row-group dictionaries must round-trip
    # through the spill. The IPC STREAM writer allows dictionary replacement; the FILE writer errors
    # ("Dictionary replacement detected"). It works on the in-memory hold path (no IPC), so the
    # out-of-core spill path must not regress it into a run_held-vs-run_spilled asymmetry.
    import pyarrow.parquet as pq

    vecs = [[1.0, 0, 0], [0.9, 0.1, 0], [0, 1.0, 0], [0, 0.1, 1.0], [0.8, 0.2, 0], [0, 0, 1.0]]
    flat = pa.array([x for v in vecs for x in v], type=pa.float32())
    emb = pa.FixedSizeListArray.from_arrays(flat, 3)
    tbl = pa.table({"cat": pa.array(list("xyzwpq")), "emb": emb})
    path = tmp_path / "dict.parquet"  # type: ignore[operator]
    pq.write_table(tbl, path, row_group_size=2)  # 3 row groups, distinct values -> distinct dicts
    # Declaring cat as Dictionary makes the scan yield a differently-dictionaried array per group.
    dict_t = pa.dictionary(pa.int32(), pa.string())
    sch = pa.schema([("cat", dict_t), ("emb", pa.list_(pa.float32(), 3))])
    with chowder.Engine(progress=False) as e:
        e._session.register_listing("vd", [str(path)], "parquet", "", sch, pa.schema([]))
        out = e.sql("SELECT cat, clusterize(emb, 0.8) AS c FROM vd ORDER BY cat").to_arrow_table()
        assert out.column("cat").to_pylist() == list("pqwxyz"), out.column("cat").to_pylist()


def test_neighbors_huge_k_is_clamped_not_ooms() -> None:
    # Use enormous k to prove clamping happens before probe/output allocation.
    # usearch’s later result clamp alone would OOM.
    docs = _docs()  # noqa: F841 — 4 rows, autocaptured
    with chowder.Engine(progress=False) as e:
        out = e.sql(
            "SELECT id, neighbors(embedding, 1000000000, (id)) AS nn FROM docs"
        ).to_arrow_table()
        for nbrs in out.column("nn").to_pylist():
            assert len(nbrs) == 3, f"k must clamp to n-1=3 others, got {len(nbrs)}"


def test_neighbors_nested_self_form_nests_full_rows() -> None:
    docs = _docs()  # noqa: F841 — autocaptured
    with chowder.Engine(progress=False) as e:
        out = e.sql("SELECT id, neighbors(embedding, 2, *) AS nn FROM docs").to_arrow_table()

    inner = {f.name for f in out.column("nn").type.value_type}
    assert {"similarity", "id", "embedding"} == inner
    rows = dict(zip(out.column("id").to_pylist(), out.column("nn").to_pylist(), strict=True))
    assert rows["a"][0]["id"] == "b"
    assert rows["a"][0]["similarity"] >= rows["a"][1]["similarity"], "nearest-first (highest first)"
    assert all(n["id"] != src for src, lst in rows.items() for n in lst), "self excluded"


def test_neighbors_with_struct_field_embedding() -> None:
    vecs = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    flat = pa.array([x for v in vecs for x in v], type=pa.float32())
    te = pa.StructArray.from_arrays([pa.FixedSizeListArray.from_arrays(flat, 3)], names=["output"])
    docs = pa.table({"id": pa.array(["a", "b", "c", "d"]), "text_embedding": te})  # noqa: F841
    with chowder.Engine(progress=False) as e:
        out = e.sql(
            "SELECT id, neighbors(text_embedding.output, 2, (id)) AS nn FROM docs"
        ).to_arrow_table()

    rows = dict(zip(out.column("id").to_pylist(), out.column("nn").to_pylist(), strict=True))
    assert rows["a"][0]["id"] == "b", "a's nearest is b (struct-field embedding works)"
    assert all(n["id"] != src for src, lst in rows.items() for n in lst), "self excluded"


def test_neighbors_column_subset_projection() -> None:
    docs = _docs()  # noqa: F841 — autocaptured
    with chowder.Engine(progress=False) as e:
        out = e.sql("SELECT id, neighbors(embedding, 2, (id)) AS nn FROM docs").to_arrow_table()
    assert {f.name for f in out.column("nn").type.value_type} == {"similarity", "id"}


def test_neighbors_projection_arg_is_mandatory() -> None:
    import pytest

    docs = _docs()  # noqa: F841 — autocaptured
    with chowder.Engine(progress=False) as e, pytest.raises(Exception, match="projection"):
        e.sql("SELECT neighbors(embedding, 3) FROM docs").to_arrow_table()


def test_neighbors_too_few_args_is_a_clean_error_not_a_panic() -> None:
    # neighbors() has a variadic signature, so a 1-arg call reaches plan-time type resolution
    # (return_field_from_args). It must return the placeholder type / a clean error — NOT panic on
    # `arg_fields[2..]`. A Rust panic surfaces as PanicException / a bare SystemError, so assert the
    # error type is an ordinary one.
    docs = _docs()  # noqa: F841 — autocaptured
    too_few = ("SELECT neighbors(embedding) FROM docs", "SELECT neighbors(embedding, 3) FROM docs")
    for sql in too_few:
        with chowder.Engine(progress=False) as e:
            try:
                e.sql(sql).to_arrow_table()
                raise AssertionError(f"expected an error for {sql!r}")
            except Exception as err:
                assert type(err).__name__ not in ("PanicException", "SystemError"), (
                    f"{sql!r} should error cleanly, not panic: {type(err).__name__}: {err!r}"
                )


def test_neighbors_star_or_tuple_projection_composes_in_an_aggregate() -> None:
    # Projection args must expand inside aggregate expressions too, preserving schema
    # names for parent references.
    docs = _docs()  # noqa: F841 — autocaptured (id, embedding; 4 rows)
    with chowder.Engine(progress=False) as e:
        star = e.sql(
            "SELECT array_agg(neighbors(embedding, 2, *)) AS agg FROM docs"
        ).to_arrow_table()
        assert star.num_rows == 1, star.num_rows
        inner = star.column("agg").type.value_type.value_type
        assert {f.name for f in inner} == {"similarity", "id", "embedding"}
        tup = e.sql(
            "SELECT array_length(array_agg(neighbors(embedding, 2, (id, embedding)))) AS n "
            "FROM docs"
        ).to_arrow_table()
        assert tup.to_pylist()[0]["n"] == 4


def test_neighbors_star_projection_composes_inside_subqueries() -> None:
    docs = _docs()  # noqa: F841 — autocaptured
    with chowder.Engine(progress=False) as e:
        scal = e.sql(
            "SELECT (SELECT array_length(array_agg(neighbors(embedding, 2, *))) FROM docs) AS s"
        ).to_arrow_table()
        assert scal.to_pylist()[0]["s"] == 4
        ex = e.sql(
            "SELECT id FROM docs WHERE EXISTS (SELECT 1 FROM "
            "(SELECT array_length(neighbors(embedding, 2, *)) AS k FROM docs) WHERE k > 0)"
        ).to_arrow_table()
        assert ex.num_rows == 4


def test_neighbors_star_projection_in_a_join_condition_errors_cleanly() -> None:
    # The one position a `*`/`(cols)` arg genuinely can't be lowered is a multi-input node (a JOIN
    # condition), where the relation `*` refers to is ambiguous — reject with a clear message rather
    # than a confusing physical-planning failure.
    import pytest

    left = _docs()  # noqa: F841 — autocaptured
    right = _docs()  # noqa: F841 — autocaptured
    with chowder.Engine(progress=False) as e, pytest.raises(Exception, match="can't be resolved"):
        e.sql(
            "SELECT left.id FROM left JOIN right "
            "ON array_length(neighbors(left.embedding, 1, *)) = 1"
        ).to_arrow_table()


def test_knn_non_constant_k_is_a_targeted_error() -> None:
    # A non-constant k / min_similarity (a column, not a literal) yields a TARGETED plan-time error
    # ("requires a constant …"), not the misleading operator-only "no row-at-a-time form" message
    # (which points at the position, not the real cause — the non-literal argument).
    import pytest

    vecs = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    flat = pa.array([x for v in vecs for x in v], type=pa.float32())
    kt = pa.table(  # noqa: F841 — autocaptured
        {
            "id": pa.array(["a", "b", "c", "d"]),
            "emb": pa.FixedSizeListArray.from_arrays(flat, 3),
            "kk": pa.array([2, 2, 2, 2], type=pa.int64()),
            "dd": pa.array([0.3, 0.3, 0.3, 0.3], type=pa.float64()),
        }
    )
    with chowder.Engine(progress=False) as e, pytest.raises(Exception, match="constant integer"):
        e.sql("SELECT neighbors(emb, kk, *) FROM kt").to_arrow_table()
    with chowder.Engine(progress=False) as e, pytest.raises(Exception, match="constant numeric"):
        e.sql("SELECT id, clusterize(emb, dd) AS c FROM kt").to_arrow_table()


def test_clusterize_groups_similar_rows_and_separates_far() -> None:
    # two tight pairs (a≈b, c≈d), the pairs far apart → 2 clusters of 2.
    vecs = [[1.0, 0.0, 0.0], [0.99, 0.01, 0.0], [0.0, 1.0, 0.0], [0.01, 0.99, 0.0]]
    flat = pa.array([x for v in vecs for x in v], type=pa.float32())
    clu = pa.table(  # noqa: F841 — autocaptured by name
        {
            "id": pa.array(["a", "b", "c", "d"]),
            "embedding": pa.FixedSizeListArray.from_arrays(flat, 3),
        }
    )
    with chowder.Engine(progress=False) as e:
        out = e.sql("SELECT id, clusterize(embedding, 0.9) AS c FROM clu").to_arrow_table()
        out3 = e.sql("SELECT id, clusterize(embedding, 0.9, 3) AS c FROM clu").to_arrow_table()
        out_alias = e.sql("SELECT id, clus(embedding, 0.1) AS c FROM clu").to_arrow_table()

    assert out_alias.to_pylist() == out.to_pylist(), "clus() must match clusterize()"

    labels = dict(zip(out.column("id").to_pylist(), out.column("c").to_pylist(), strict=True))
    assert labels["a"] == labels["b"], "tight pair a/b should share a cluster"
    assert labels["c"] == labels["d"], "tight pair c/d should share a cluster"
    assert labels["a"] != labels["c"], "the two pairs are far apart → distinct clusters"
    assert len(set(labels.values())) == 2
    labels3 = dict(zip(out3.column("id").to_pylist(), out3.column("c").to_pylist(), strict=True))
    assert labels3 == labels, "explicit k gives the same clustering here"


def test_clusterize_default_min_similarity_is_tight() -> None:
    # Straddle the default threshold: a/d cosine≈0.995, a/b=0.8. The one-arg call
    # must match explicit 0.9; the old 0.7 would merge the extra edge.
    vecs = [
        [1.0, 0.0, 0.0],
        [0.8, 0.6, 0.0],  # b — cosine 0.8 to a (unit length, so the sim is exact)
        [0.0, 0.0, 1.0],  # c — orthogonal to both
        [0.995, 0.0998, 0.0],  # d — cosine ~0.995 to a, ~0.856 to b
    ]
    flat = pa.array([x for v in vecs for x in v], type=pa.float32())
    dt = pa.table(  # noqa: F841 — autocaptured by name
        {"id": pa.array(["a", "b", "c", "d"]), "emb": pa.FixedSizeListArray.from_arrays(flat, 3)}
    )
    with chowder.Engine(progress=False) as e:
        bare = e.sql("SELECT id, clusterize(emb) AS c FROM dt ORDER BY id").to_arrow_table()
        explicit = e.sql(
            "SELECT id, clusterize(emb, 0.9) AS c FROM dt ORDER BY id"
        ).to_arrow_table()
        loose = e.sql("SELECT id, clusterize(emb, 0.7) AS c FROM dt ORDER BY id").to_arrow_table()

    assert bare.to_pylist() == explicit.to_pylist(), "the default must be min_similarity = 0.9"
    labels = dict(zip(bare.column("id").to_pylist(), bare.column("c").to_pylist(), strict=True))
    assert labels["a"] == labels["d"], "0.995 is far above the threshold → a/d merge"
    assert labels["a"] != labels["b"], "0.8 is below the 0.9 default → a/b stay apart"
    assert len(set(labels.values())) == 3, labels
    # The control: at 0.7 the a/b edge survives and the three-way chain collapses to 2 clusters —
    # proving the assertion above is about the THRESHOLD, not about the data being unclusterable.
    loose_labels = dict(
        zip(loose.column("id").to_pylist(), loose.column("c").to_pylist(), strict=True)
    )
    assert loose_labels["a"] == loose_labels["b"], "at 0.7 the 0.8 edge merges a/b"
    assert len(set(loose_labels.values())) == 2, loose_labels


def _clu_table() -> pa.Table:
    vecs = [[1.0, 0.0, 0.0], [0.99, 0.01, 0.0], [0.0, 1.0, 0.0], [0.01, 0.99, 0.0]]
    flat = pa.array([x for v in vecs for x in v], type=pa.float32())
    return pa.table(
        {"id": pa.array(["a", "b", "c", "d"]), "emb": pa.FixedSizeListArray.from_arrays(flat, 3)}
    )


def test_clusterize_in_group_by() -> None:
    # Regression: clusterize in AggregateExec's group key raised "no row-at-a-time form".
    # KnnRule must insert KnnGraphExec below the aggregate and rewrite the key;
    # requiring a user-written subquery would restore the bug this query pins.
    t = _clu_table()  # noqa: F841 — autocaptured
    with chowder.Engine(progress=False) as e:
        out = e.sql(
            "SELECT clusterize(emb, 0.9) AS cluster, array_agg(id) AS ids "
            "FROM t GROUP BY cluster ORDER BY cluster"
        ).to_arrow_table()
    rows = out.to_pylist()
    assert len(rows) == 2, f"expected 2 clusters, got {rows}"
    assert {frozenset(r["ids"]) for r in rows} == {frozenset(["a", "b"]), frozenset(["c", "d"])}


def test_clusterize_in_order_by_and_nested_group() -> None:
    t = _clu_table()  # noqa: F841 — autocaptured
    with chowder.Engine(progress=False) as e:
        order = e.sql("SELECT id FROM t ORDER BY clusterize(emb, 0.9), id").to_arrow_table()
        assert order.num_rows == 4, "ORDER BY clusterize() runs (Sort position materialized)"
        nested = e.sql(
            "SELECT clusterize(emb, 0.9) + 10 AS c, count(*) AS n FROM t "
            "GROUP BY clusterize(emb, 0.9) + 10 ORDER BY c"
        ).to_arrow_table()
        labels = [r["c"] for r in nested.to_pylist()]
        assert labels == [10, 11], f"nested group key offset by 10 → {labels}"


def test_clusterize_in_grouping_sets() -> None:
    # A successful grouping-set query proves kNN materialization while preserving
    # null masks and rollup totals.
    t = _clu_table()  # noqa: F841 — autocaptured
    with chowder.Engine(progress=False) as e:
        for gs in (
            "ROLLUP(clusterize(emb, 0.9))",
            "CUBE(clusterize(emb, 0.9))",
            "GROUPING SETS((clusterize(emb, 0.9)), ())",
        ):
            rows = e.sql(
                f"SELECT clusterize(emb, 0.9) AS c, count(*) AS n FROM t "
                f"GROUP BY {gs} ORDER BY c NULLS LAST"
            ).to_arrow_table()
            counts = {r["c"]: r["n"] for r in rows.to_pylist()}
            assert counts.get(None) == 4, f"{gs}: grand-total row missing/wrong: {counts}"
            pair = sorted(n for c, n in counts.items() if c is not None)
            assert pair == [2, 2], f"{gs}: {counts}"


def test_clusterize_composes_in_value_aggregates() -> None:
    # Two tight pairs give labels [0, 0, 1, 1]: sum=2, max=1, min=0, mean=2/4,
    # and two distinct labels. KnnRule must materialize aggregate arguments too.
    t = _clu_table()  # noqa: F841 — autocaptured
    with chowder.Engine(progress=False) as e:
        row = (
            e.sql(
                "SELECT sum(clusterize(emb, 0.9)) AS s, max(clusterize(emb, 0.9)) AS mx, "
                "min(clusterize(emb, 0.9)) AS mn, avg(clusterize(emb, 0.9)) AS av FROM t"
            )
            .to_arrow_table()
            .to_pylist()[0]
        )
    assert row["s"] == 2, row
    assert row["mx"] == 1, row
    assert row["mn"] == 0, row
    assert row["av"] == 0.5, row
    with chowder.Engine(progress=False) as e:
        n = (
            e.sql("SELECT count(DISTINCT clusterize(emb, 0.9)) AS n FROM t")
            .to_arrow_table()
            .to_pylist()
        )
    assert n[0]["n"] == 2, n


def test_two_distinct_knn_calls_error_not_wrong_results() -> None:
    # Two distinct kNN calls across aggregate use-sites must fail; one graph cannot
    # silently supply two different results.
    import pytest

    t = _clu_table()  # noqa: F841 — autocaptured
    for sql in (
        "SELECT sum(clusterize(emb, 0.9)), max(clusterize(emb, 0.8)) FROM t",
        "SELECT clusterize(emb, 0.9) AS c, max(clusterize(emb, 0.8)) FROM t GROUP BY c",
    ):
        with chowder.Engine(progress=False) as e, pytest.raises(Exception, match="only one"):
            e.sql(sql).to_arrow_table()


def test_neighbors_composes_with_unnest_and_aggregates() -> None:
    # Four rows × two neighbors = eight edges after UNNEST. Aggregating the
    # unexpanded neighbor arrays gives length four; flattening first gives eight.
    docs = _docs()  # noqa: F841 — autocaptured (id, embedding; 4 rows)
    with chowder.Engine(progress=False) as e:
        flat = e.sql(
            "SELECT unnest(neighbors(embedding, 2, (id))) AS nb FROM docs"
        ).to_arrow_table()
        assert flat.num_rows == 8, flat.num_rows
        assert {f.name for f in flat.column("nb").type} == {"similarity", "id"}
        agg = e.sql(
            "SELECT array_length(array_agg(neighbors(embedding, 2, (id)))) AS n FROM docs"
        ).to_arrow_table()
        assert agg.to_pylist()[0]["n"] == 4, agg.to_pylist()
        both = e.sql(
            "SELECT array_length(array_agg(x)) AS n FROM "
            "(SELECT unnest(neighbors(embedding, 2, (id))) AS x FROM docs)"
        ).to_arrow_table()
        assert both.to_pylist()[0]["n"] == 8, both.to_pylist()


def test_clusterize_in_where() -> None:
    t = _clu_table()  # noqa: F841 — autocaptured
    with chowder.Engine(progress=False) as e:
        got = e.sql("SELECT id FROM t WHERE clusterize(emb, 0.9) = 0 ORDER BY id").to_arrow_table()
        # cluster 0 is one whole tight pair (a≈b or c≈d), never a cross-pair mix.
        assert got.num_rows == 2, got.to_pylist()
        assert set(got.column("id").to_pylist()) in ({"a", "b"}, {"c", "d"})
        # SELECT * must NOT leak the internal __knn_0 column.
        star = e.sql("SELECT * FROM t WHERE clusterize(emb, 0.9) = 0").to_arrow_table()
        assert star.column_names == ["id", "emb"], star.column_names


def test_knn_over_a_file_scan(tmp_path: object) -> None:
    # A parquet FILE scan (not a MemTable): ProjectionPushdown would inline the kNN call into the
    # scan and delete the ProjectionExec the late KnnRule matches, so the call would hit the UDF
    # stub's runtime error. The early, file-scan-scoped KnnRule must claim it first.
    import pyarrow.parquet as pq

    vecs = [[1.0, 0.0, 0.0], [0.99, 0.01, 0.0], [0.0, 1.0, 0.0], [0.01, 0.99, 0.0]]
    flat = pa.array([x for v in vecs for x in v], type=pa.float32())
    emb = pa.FixedSizeListArray.from_arrays(flat, 3)
    tbl = pa.table({"id": pa.array(["a", "b", "c", "d"]), "embedding": emb})
    path = tmp_path / "vectors.parquet"  # type: ignore[operator]
    pq.write_table(tbl, path)

    with chowder.Engine(progress=False) as e:
        e._session.register_listing(
            "vectors", [str(path)], "parquet", "", tbl.schema, pa.schema([])
        )
        q = "SELECT id, clusterize(embedding, 0.9) FROM vectors"
        plan = e._session.physical_plan_string(q)
        assert "KnnGraphExec" in plan, f"KnnGraphExec must form over a file scan; got:\n{plan}"
        clu = e.sql("SELECT id, clusterize(embedding, 0.9) AS c FROM vectors").to_arrow_table()
        nbr = e.sql("SELECT id, neighbors(embedding, 1, *) AS n FROM vectors").to_arrow_table()

    labels = dict(zip(clu.column("id").to_pylist(), clu.column("c").to_pylist(), strict=True))
    assert labels["a"] == labels["b"] != labels["c"], "clustering is correct over a file scan"
    assert nbr.num_rows == 4, "neighbors() returns one row per input row over a file scan"


@pytest.mark.parametrize(
    "projection",
    [
        "neighbors(embedding, 1, (title, release_year))",
        "unnest(neighbors(embedding, 1, (title, release_year)))",
    ],
    ids=["neighbor-list", "unnested-neighbor"],
)
def test_describe_matches_neighbors_result_schema(tmp_path: Path, projection: str) -> None:
    import pyarrow.parquet as pq

    movies = _docs().rename_columns(["title", "embedding"])
    movies = movies.append_column("release_year", pa.array([2001, 2002, 2003, 2004], pa.int32()))
    path = tmp_path / "movies.parquet"
    pq.write_table(movies, path)
    query = f"SELECT {projection} AS similar_movies FROM read_parquet('{path}')"

    with chowder.Engine(progress=False) as engine:
        described = engine.sql(f"DESCRIBE {query}").to_arrow_table().to_pylist()
        schema = engine.sql(query).to_arrow_table().schema

    assert described == [
        {
            "column_name": field.name,
            "data_type": data_type,
            "is_nullable": "YES" if field.nullable else "NO",
        }
        for field, data_type in zip(schema, format_sql_types(schema), strict=True)
    ]


def test_zero_vector_row_gets_null_semantics() -> None:
    """A zero-magnitude embedding behaves like a null row (`sim()`'s cosine
    undefined → NULL' rule, enforced once at the shared usearch boundary): it gets no neighbors
    and is never anyone ELSE's neighbor."""
    vecs = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 0.0]]
    flat = pa.array([x for v in vecs for x in v], type=pa.float32())
    emb = pa.FixedSizeListArray.from_arrays(flat, 3)
    t = pa.table({"id": pa.array(["a", "b", "zero"]), "emb": emb})  # noqa: F841 — frame-captured
    with chowder.Engine(progress=False) as e:
        out = e.sql(
            "SELECT id, neighbors(emb, 2, (id)) AS nbrs FROM t ORDER BY id"
        ).to_arrow_table()
        nbrs = {row["id"]: [n["id"] for n in row["nbrs"]] for row in out.to_pylist()}
        assert nbrs["zero"] == [], nbrs
        assert nbrs["a"] == ["b"] and nbrs["b"] == ["a"], nbrs


def test_negative_k_reports_a_range_error_not_a_constant_error() -> None:
    """A negative constant `k` is a bad value, not a non-constant expression. The old
    `Option`-returning literal parse collapsed both to `None`, so `neighbors(emb, -1, …)` reported
    the misleading 'requires a constant integer … got the non-constant expression' — sending the
    user to fix constant-ness when the real problem is the value."""
    flat = pa.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], type=pa.float32())
    emb = pa.FixedSizeListArray.from_arrays(flat, 3)
    t = pa.record_batch({"id": pa.array(["a", "b"]), "emb": emb})  # noqa: F841 — frame-captured
    with (
        chowder.Engine(progress=False) as e,
        pytest.raises(Exception, match=r"non-negative integer `k`.*got -1"),
    ):
        e.sql("SELECT neighbors(emb, -1, (id)) FROM t").to_arrow_table()


def test_k_zero_returns_no_neighbors() -> None:
    """`k = 0` must yield an empty neighbor list per row; the
    loop now checks `len >= k` BEFORE the push). NOTE: with DISTINCT vectors this passes on the
    pre-fix code too — the self-kNN path fetches `k + 1 = 1`, and that single nearest is the row
    itself, which is self-excluded. The spurious neighbor only leaked on a DUPLICATE row (a
    non-self tie at distance 0), which usearch returns nondeterministically — so this is a
    regression guard on the invariant, not a discriminating both-directions test."""
    flat = pa.array([1.0, 0.0, 0.0, 0.99, 0.14, 0.0], type=pa.float32())
    emb = pa.FixedSizeListArray.from_arrays(flat, 3)
    t = pa.record_batch({"id": pa.array(["a", "b"]), "emb": emb})  # noqa: F841 — frame-captured
    with chowder.Engine(progress=False) as e:
        out = e.sql("SELECT id, neighbors(emb, 0, (id)) AS n FROM t ORDER BY id").to_arrow_table()
        assert [r["n"] for r in out.to_pylist()] == [[], []]


def test_computed_carried_args_get_unique_struct_field_names() -> None:
    """A >=4-arg flat neighbors() with COMPUTED carried args must produce a neighbor struct with
    uniquely named fields. The old fixed 'col' fallback named every computed arg 'col',
    yielding a STRUCT with duplicate field names."""
    flat = pa.array([1.0, 0.0, 0.9, 0.1], type=pa.float32())
    emb = pa.FixedSizeListArray.from_arrays(flat, 2)
    t = pa.record_batch(  # noqa: F841 — frame-captured
        {"id": pa.array(["a", "b"]), "name": pa.array(["X", "Y"]), "emb": emb}
    )
    with chowder.Engine(progress=False) as e:
        out = e.sql(
            "SELECT neighbors(emb, 1, id, upper(name), lower(name)) AS n FROM t"
        ).to_arrow_table()
        fields = [f.name for f in out.schema.field("n").type.value_type]
        assert len(fields) == len(set(fields)), f"duplicate carried field names: {fields}"
        assert "id" in fields
