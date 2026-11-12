"""The session-scoped kNN index cache: a re-run of the same neighbors()/clusterize() query over an
immutable in-memory column REUSES the built usearch index instead of rebuilding it (the notebook
interactive rerun case). Keyed on the buffer IDENTITY of the source embedding column — Arrow
in-memory data is immutable, so a re-scan hands back the same buffers → same key → reuse. The index
is k-independent, so ONE cached index serves clusterize() AND neighbors() over the same column.

`ChowderSession.knn_index_builds()` counts builds through the admitted cache path (misses), not
uncached filtered/file builds — the observable the cache
turns into a re-use assertion (see `src/knn/cache.rs`)."""

from __future__ import annotations

import chowder
import pyarrow as pa
import pytest


def _table(ids: list[str], vecs: list[list[float]]) -> pa.Table:
    flat = pa.array([x for v in vecs for x in v], type=pa.float32())
    emb = pa.FixedSizeListArray.from_arrays(flat, len(vecs[0]))
    return pa.table({"id": pa.array(ids), "emb": emb})


def test_exports_zero_copy_classifies_by_property_not_type() -> None:
    # The MemTable/cache gate is the zero-copy PROPERTY, not a hardcoded type. A polars frame
    # aliases its buffers (True); pandas COPIES a numpy/object column per export (False -> stays
    # bounded, so a big pandas frame can't OOM the no-spill hold path); a copying wrapper is False.
    from chowder.engine._native_scan import _exports_zero_copy

    pl = pytest.importorskip("polars")
    t = _table(["a", "b"], [[1.0, 0, 0], [0, 1.0, 0]])
    assert _exports_zero_copy(pl.from_arrow(t)) is True, "polars is Arrow-native (zero-copy)"

    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"emb": [[1.0, 0.0], [0.0, 1.0]]})  # object column → fresh Arrow copy/export
    assert _exports_zero_copy(df) is False, "pandas object column copies on export"

    class _Copying:  # re-materializes fresh Arrow each export (like a lazy/recomputing source)
        def __arrow_c_stream__(self, schema: object = None) -> object:
            return pa.table({"x": pa.array([1.0, 2.0, 3.0])}).__arrow_c_stream__(schema)

    assert _exports_zero_copy(_Copying()) is False, "fresh-copy-per-export is not zero-copy"


def test_zero_copy_frame_registers_as_memtable_and_caches() -> None:
    # A Polars cache hit proves zero-copy MemTable admission; spilling fresh buffers
    # would never reuse the pointer-keyed index.
    pl = pytest.importorskip("polars")
    result = pl.from_arrow(  # noqa: F841 — a polars frame → zero-copy → MemTable, autocaptured
        _table(["a", "b", "c", "d"], [[1.0, 0, 0], [0.99, 0.01, 0], [0, 1.0, 0], [0.01, 0.99, 0]])
    )
    with chowder.Engine(progress=False) as e:
        s = e._session
        sql = "SELECT id, clusterize(emb, 0.9) AS c FROM result ORDER BY id"
        e.sql(sql).to_arrow_table()
        assert s.knn_index_builds() == 1, "first run builds the index (held as MemTable)"
        e.sql(sql).to_arrow_table()
        assert s.knn_index_builds() == 1, "a zero-copy frame reuses the index at budget 0"


def test_rerun_over_an_immutable_table_reuses_the_index() -> None:
    t = _table(["a", "b", "c", "d"], [[1.0, 0, 0], [0.99, 0.01, 0], [0, 1.0, 0], [0.01, 0.99, 0]])  # noqa: F841
    with chowder.Engine(progress=False) as e:
        s = e._session
        assert s.knn_index_builds() == 0
        sql = "SELECT id, clusterize(emb, 0.9) AS c FROM t ORDER BY id"
        r1 = e.sql(sql).to_arrow_table()
        assert s.knn_index_builds() == 1, "first run builds the index"
        r2 = e.sql(sql).to_arrow_table()
        assert s.knn_index_builds() == 1, "re-run over the immutable table must reuse the index"
        assert r1.to_pylist() == r2.to_pylist(), "reuse must not change results"


def test_index_is_shared_across_clusterize_and_neighbors() -> None:
    # The index is k-independent (k / min_similarity are query params) — a neighbors() query reuses
    # the index a clusterize() query over the same column already built.
    t = _table(["a", "b", "c", "d"], [[1.0, 0, 0], [0.99, 0.01, 0], [0, 1.0, 0], [0.01, 0.99, 0]])  # noqa: F841
    with chowder.Engine(progress=False) as e:
        s = e._session
        e.sql("SELECT clusterize(emb, 0.9) FROM t").to_arrow_table()
        assert s.knn_index_builds() == 1
        e.sql("SELECT unnest(neighbors(emb, 2, (id))) FROM t").to_arrow_table()
        assert s.knn_index_builds() == 1, "neighbors() reuses the index clusterize() built"
        e.sql("SELECT clusterize(emb, 0.7, 8) FROM t").to_arrow_table()
        assert s.knn_index_builds() == 1, "a different k/min_similarity still reuses the same index"


def test_different_data_rebuilds() -> None:
    t = _table(["a", "b"], [[1.0, 0, 0], [0, 1.0, 0]])  # noqa: F841 — autocaptured
    u = _table(["x", "y"], [[1.0, 0, 0], [0.5, 0.5, 0]])  # noqa: F841 — autocaptured
    with chowder.Engine(progress=False) as e:
        s = e._session
        e.sql("SELECT clusterize(emb, 0.9) FROM t").to_arrow_table()
        assert s.knn_index_builds() == 1
        e.sql("SELECT clusterize(emb, 0.9) FROM u").to_arrow_table()
        assert s.knn_index_builds() == 2, "different data must rebuild"


def _multibatch(n_batches: int, rows_per: int, dim: int) -> pa.Table:
    # Stored as MANY record batches, so `split_balanced` spreads them across partitions: the
    # multi-partition shape where the join's and neighbors' coalesce orders used to diverge.
    batches = []
    for bi in range(n_batches):
        ids = pa.array([f"r{bi}_{i}" for i in range(rows_per)])
        flat = []
        for i in range(rows_per):
            v = [0.0] * dim
            v[(bi * rows_per + i) % dim] = 1.0
            flat.extend(v)
        emb = pa.FixedSizeListArray.from_arrays(pa.array(flat, type=pa.float32()), dim)
        batches.append(pa.record_batch({"id": ids, "emb": emb}))
    return pa.Table.from_batches(batches)


def test_index_shared_across_knn_join_and_neighbors(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force multiple partitions and approximate mode so the join builds a cacheable
    # index. Both join and self-kNN must coalesce corpus batches in the same order
    # for shared cache hits, independently of host core count.
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "8")
    monkeypatch.setenv("CHOWDER_MIN_PARTITION_ROWS", "100")
    monkeypatch.setenv("CHOWDER_KNN_JOIN_MODE", "approx")
    t = _multibatch(16, 200, 8)  # noqa: F841 — 16 batches → multi-partition, autocaptured
    join_sql = (
        "SELECT a.id, c.id AS nbr FROM t AS a, "
        "LATERAL (SELECT b.id, sim(a.emb, b.emb) AS s FROM t AS b ORDER BY s DESC LIMIT 3) AS c"
    )
    nbrs_sql = "SELECT unnest(neighbors(emb, 3, (id))) FROM t"
    with chowder.Engine(progress=False) as e:
        s = e._session
        e.sql(join_sql).to_arrow_table()
        assert s.knn_index_builds() == 1, "the join builds the index (approx mode)"
        e.sql(nbrs_sql).to_arrow_table()
        assert s.knn_index_builds() == 1, (
            "neighbors() reuses the join's index (same column, same order)"
        )
        e.sql(join_sql).to_arrow_table()
        assert s.knn_index_builds() == 1, "the join's own re-run reuses it (deterministic order)"


def test_filtered_memtable_run_does_not_insert_dead_cache_entries() -> None:
    """A `WHERE`-filtered MemTable scan reaches the held path (holding is cheap) but its
    FilterExec emits FRESH compacted arrays per execution — a fingerprint over those can never hit,
    so pre-fix every re-run inserted a new never-hit entry whose pin owned the filtered embedding
    copy (dead memory the byte-weigher never counted). Admission is now gated on a verified
    pointer-stable chain: the filtered runs build their index OUTSIDE the cache entirely
    (`knn_index_builds()` counts cache-path builds — it must stay 0)."""
    t = _table(  # noqa: F841 — in-scope, autocaptured
        ["a", "b", "c", "d"], [[1.0, 0, 0], [0.99, 0.01, 0], [0, 1.0, 0], [0.01, 0.99, 0]]
    )
    with chowder.Engine(progress=False) as e:
        s = e._session
        sql = "SELECT id, clusterize(emb, 0.9) AS c FROM t WHERE id <> 'd' ORDER BY id"
        r1 = e.sql(sql).to_arrow_table()
        assert r1.num_rows == 3, "the filtered query itself works"
        assert s.knn_index_builds() == 0, "a copying (filtered) input must not touch the cache"
        e.sql(sql).to_arrow_table()
        assert s.knn_index_builds() == 0, "re-runs must not mint dead entries either"
        # The bare scan over the SAME table still caches (the gate blocks only copying chains).
        bare = "SELECT id, clusterize(emb, 0.9) AS c FROM t ORDER BY id"
        e.sql(bare).to_arrow_table()
        e.sql(bare).to_arrow_table()
        assert s.knn_index_builds() == 1, "the pointer-stable bare scan caches + reuses as before"


def test_knn_join_file_corpus_does_not_insert_dead_cache_entries(tmp_path, monkeypatch) -> None:
    """The lateral kNN join's index arm must apply the stability gate: a
    file/parquet corpus decodes fresh buffers every execution, so each run inserted a never-hit
    entry pinning the whole decoded corpus embedding column. With the shared gate, a file corpus
    builds outside the cache (builds() stays 0); the MemTable-corpus reuse path is pinned by the
    existing cross-operator cache tests."""
    import pyarrow.parquet as pq

    monkeypatch.setenv("CHOWDER_KNN_JOIN_MODE", "approx")  # force the index arm regardless of size
    corpus = _table(
        ["c1", "c2", "c3", "c4"], [[1.0, 0, 0], [0.9, 0.1, 0], [0, 1.0, 0], [0.1, 0.9, 0]]
    )
    pq.write_table(corpus, tmp_path / "corpus.parquet")
    queries = _table(["q1", "q2"], [[1.0, 0, 0], [0, 1.0, 0]])  # noqa: F841 — in-scope
    with chowder.Engine(progress=False) as e:
        s = e._session
        sql = (
            f"SELECT q.id, nn.id AS neighbor FROM queries q CROSS JOIN LATERAL ("
            f"  SELECT c.id, sim(q.emb, c.emb) AS s"
            f"  FROM read_parquet('{tmp_path}/corpus.parquet') c"
            f"  ORDER BY s DESC LIMIT 1) nn"
        )
        rows = e.sql(sql).to_arrow_table()
        assert rows.num_rows == 2, "the join itself works over the file corpus"
        assert s.knn_index_builds() == 0, "a file corpus (fresh buffers per run) must not cache"
        e.sql(sql).to_arrow_table()
        assert s.knn_index_builds() == 0, "re-runs must not mint dead entries"
