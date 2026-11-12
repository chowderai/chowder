"""Cross-table kNN JOIN — the canonical `CROSS JOIN LATERAL (… ORDER BY sim(a,b) DESC LIMIT k)`
idiom, lowered to `KnnJoinExec` (chowder's first custom LOGICAL operator).

DataFusion 54 leaves that idiom as an un-decorrelated correlated subquery it CANNOT physically
plan (the surviving `OuterReferenceColumn` is unsupported). `KnnLateralJoinRule` — a logical
decorrelation rule spliced right after DataFusion's own `decorrelate_lateral_join` — rewrites it
into a `KnnJoinNode` (`Extension`) that an `ExtensionPlanner` lowers to the shared
exact/approximate/auto operator. These
tests pin: the query now plans+executes, routes through `KnnJoinExec`, and matches the
window-function brute-force oracle in these exact-mode fixtures row-for-row
(src/knn/mod.rs). Non-AI input: a plain
`FixedSizeList<float32, N>` column.
"""

from __future__ import annotations

import chowder
import pyarrow as pa

VEC = pa.list_(pa.float32(), 4)


def _tbl(rows: list[tuple[int, list[float]]]) -> pa.Table:
    return pa.table(
        {
            "id": pa.array([r[0] for r in rows], pa.int64()),
            "vector": pa.array([r[1] for r in rows], VEC),
        }
    )


_LATERAL = """
SELECT a.id AS a_id, nn.id AS neighbor_id, nn.sim_score
FROM a CROSS JOIN LATERAL (
    SELECT b.id, sim(a.vector, b.vector) AS sim_score
    FROM b ORDER BY sim_score DESC LIMIT 2
) nn
"""

# The portable, exact brute-force spelling — the correctness ORACLE (a full a×b cross product +
# ROW_NUMBER top-k). Must agree with the LATERAL/KnnJoinExec path row-for-row.
_WINDOW = """
SELECT a_id, neighbor_id, sim_score FROM (
    SELECT a.id AS a_id, b.id AS neighbor_id, sim(a.vector, b.vector) AS sim_score,
           ROW_NUMBER() OVER (PARTITION BY a.id ORDER BY sim(a.vector, b.vector) DESC) AS rn
    FROM a CROSS JOIN b
) t WHERE rn <= 2
"""

# The defensive `LEFT JOIN LATERAL … ON true` spelling of `_LATERAL` (keeps unmatched query rows).
_LEFT = _LATERAL.replace("CROSS JOIN LATERAL", "LEFT JOIN LATERAL").replace(") nn", ") nn ON true")


def _rows(engine: chowder.Engine, q: str, a: pa.Table, b: pa.Table) -> list[tuple]:
    # `a`/`b` are params (not just for reuse): chowder captures in-scope frames by name off the
    # DIRECT
    # caller of `.sql()` — so the tables must be locals of THIS frame, i.e. passed in here.
    d = engine.sql(q).to_arrow_table().to_pydict()
    trips = zip(d["a_id"], d["neighbor_id"], (round(s, 5) for s in d["sim_score"]), strict=True)
    return sorted(trips)  # LATERAL and window may differ in inter-group order; compare as a set


def test_lateral_knn_join_executes_and_routes_through_operator() -> None:
    # a: 2 query rows on distinct axes; b: 4 corpus rows. Nearest neighbours are unambiguous.
    a = _tbl([(1, [1.0, 0.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0, 0.0])])  # noqa: F841 — frame-captured
    b = _tbl(  # noqa: F841 — registered via chowder's in-scope frame capture
        [
            (10, [0.9, 0.1, 0.0, 0.0]),
            (20, [0.0, 0.95, 0.0, 0.0]),
            (30, [0.2, 0.2, 0.9, 0.0]),
            (40, [1.0, 0.0, 0.0, 0.0]),
        ]
    )
    with chowder.Engine(progress=False) as e:
        # The rewrite is load-bearing: without it this query ERRORS at physical planning (the
        # OuterReferenceColumn is unsupported). Reaching a physical plan proves the rule fired.
        plan = e.sql(_LATERAL).explain()
        assert "KnnJoinExec" in plan, plan

        out = e.sql(_LATERAL).to_arrow_table().to_pydict()
        assert len(out["a_id"]) == 4, out
        triples = zip(out["a_id"], out["neighbor_id"], out["sim_score"], strict=True)
        by_a: dict[int, list[tuple[int, float]]] = {1: [], 2: []}
        for aid, nid, s in triples:
            by_a[aid].append((nid, round(s, 4)))
        got = by_a
        # a1 (=[1,0,0,0]): exact 40 (1.0) then 10. a2 (=[0,1,0,0]): 20 (1.0) then 30.
        assert got[1][0][0] == 40 and abs(got[1][0][1] - 1.0) < 1e-4, got
        assert got[1][1][0] == 10, got
        assert got[2][0][0] == 20 and abs(got[2][0][1] - 1.0) < 1e-4, got
        assert got[2][1][0] == 30, got


def test_lateral_matches_window_oracle() -> None:
    import random

    rng = random.Random(11)
    a = _tbl([(100 + i, [rng.gauss(0, 1) for _ in range(4)]) for i in range(6)])
    b = _tbl([(i, [rng.gauss(0, 1) for _ in range(4)]) for i in range(30)])
    with chowder.Engine(progress=False) as e:
        lat = _rows(e, _LATERAL, a, b)
        win = _rows(e, _WINDOW, a, b)
        assert len(lat) == 6 * 2, lat
        assert lat == win, (lat, win)


def test_left_join_lateral_on_true_matches_cross_join_lateral() -> None:
    a = _tbl([(1, [1.0, 0.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0, 0.0])])
    b = _tbl([(10, [0.9, 0.1, 0.0, 0.0]), (20, [0.1, 0.9, 0.0, 0.0])])
    with chowder.Engine(progress=False) as e:
        assert _rows(e, _LEFT, a, b) == _rows(e, _LATERAL, a, b)


def _grp_tbl(rows: list[tuple[int, int]]) -> pa.Table:
    # (id, grp) — for the regular-lateral safety cases (no vector column needed).
    return pa.table(
        {
            "id": pa.array([r[0] for r in rows], pa.int64()),
            "grp": pa.array([r[1] for r in rows], pa.int64()),
        }
    )


def test_regular_lateral_joins_are_untouched() -> None:
    # SAFETY: the rule fires ONLY on the correlated top-k `sim(...)` pattern. Regular lateral joins,
    # which DataFusion handles natively, must NOT route through KnnJoinExec and must stay correct.
    a = _grp_tbl([(1, 10), (2, 20)])  # noqa: F841 — frame-captured by chowder.sql
    b = _grp_tbl([(100, 10), (200, 20), (300, 10)])  # noqa: F841 — frame-captured
    with chowder.Engine(progress=False) as e:
        where_lat = (
            "SELECT a.id AS aid, nn.bid FROM a CROSS JOIN LATERAL "
            "(SELECT b.id AS bid FROM b WHERE b.grp = a.grp) nn ORDER BY aid, nn.bid"
        )
        assert "KnnJoinExec" not in e.sql(where_lat).explain()
        out = e.sql(where_lat).to_arrow_table().to_pydict()
        # a1(grp10) → b {100,300}; a2(grp20) → b {200}. 3 rows, native join, not our operator.
        assert sorted(zip(out["aid"], out["bid"], strict=True)) == [(1, 100), (1, 300), (2, 200)]

        uncorr = (
            "SELECT a.id AS aid, nn.bid FROM a CROSS JOIN LATERAL "
            "(SELECT b.id AS bid FROM b ORDER BY b.id LIMIT 2) nn"
        )
        assert "KnnJoinExec" not in e.sql(uncorr).explain()
        assert e.sql(uncorr).to_arrow_table().num_rows == 4


def test_left_join_lateral_preserves_unmatched_rows() -> None:
    # LEFT preserves unmatched query rows with NULL neighbors; CROSS/INNER drops them.
    a = _tbl([(1, [1.0, 0.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0, 0.0])])  # noqa: F841
    b = _tbl([])  # noqa: F841 — empty corpus (frame-captured)
    with chowder.Engine(progress=False) as e:
        left = e.sql(_LEFT).to_arrow_table().to_pydict()
        assert left["a_id"] == [1, 2]
        assert left["neighbor_id"] == [None, None]
        assert left["sim_score"] == [None, None]
        assert e.sql(_LATERAL).to_arrow_table().num_rows == 0


def test_left_join_lateral_k0_preserves_rows() -> None:
    # k=0 (no neighbors requested) under LEFT also preserves the query row with NULL nn.*.
    a = _tbl([(1, [1.0, 0.0, 0.0, 0.0])])  # noqa: F841
    b = _tbl([(10, [1.0, 0.0, 0.0, 0.0])])  # noqa: F841 — non-empty, but k=0 yields no neighbors
    with chowder.Engine(progress=False) as e:
        out = e.sql(_LEFT.replace("LIMIT 2", "LIMIT 0")).to_arrow_table().to_pydict()
        assert out["a_id"] == [1]
        assert out["neighbor_id"] == [None]


def test_extra_corpus_correlation_declines_cleanly() -> None:
    # A correlated top-k lateral with an EXTRA correlation in the corpus (a WHERE on `a`) is not
    # something we can lift (we only strip the sim's query vector), so the rule DECLINES — the
    # query then errors as stock DataFusion would, rather than emitting an unplannable node.
    import pytest

    a = _tbl([(1, [1.0, 0.0, 0.0, 0.0])])  # noqa: F841
    b = _tbl([(10, [1.0, 0.0, 0.0, 0.0])])  # noqa: F841
    bad = (
        "SELECT a.id, nn.id, nn.s FROM a CROSS JOIN LATERAL ("
        "SELECT b.id, sim(a.vector, b.vector) AS s FROM b "
        "WHERE b.id <> a.id ORDER BY s DESC LIMIT 2) nn"
    )
    with chowder.Engine(progress=False) as e, pytest.raises(RuntimeError):
        e.sql(bad).to_arrow_table()


def test_approx_index_path_finds_planted_neighbors(monkeypatch) -> None:
    # The APPROXIMATE index path (CHOWDER_KNN_JOIN_MODE=approx) must route through the HNSW index
    # AND retain useful recall: each query is a distinct corpus row nudged by tiny noise, so its
    # unambiguous exact nearest neighbor is that row. HNSW is approximate and its parallel insertion
    # order differs across hosts, so requiring perfect recall from a four-query sample made this a
    # machine-dependent test. Recall@1 over a larger sample is the actual ANN correctness signal.
    import random

    monkeypatch.setenv("CHOWDER_KNN_JOIN_MODE", "approx")
    rng = random.Random(0)
    corpus = [(i, [rng.gauss(0, 1) for _ in range(4)]) for i in range(60)]
    picks = list(range(0, 60, 3))
    queries = [(q, [c + rng.gauss(0, 0.001) for c in corpus[p][1]]) for q, p in enumerate(picks)]
    a = _tbl(queries)  # noqa: F841 — frame-captured
    b = _tbl(corpus)  # noqa: F841 — frame-captured

    with chowder.Engine(progress=False) as e:
        assert "approx(hnsw)" in e.sql(_LATERAL).explain()
        d = e.sql(_LATERAL).to_arrow_table().to_pydict()
        top1: dict[int, int] = {}
        for aid, nid in zip(d["a_id"], d["neighbor_id"], strict=True):
            top1.setdefault(aid, nid)  # nearest-first, so the first row per query is its top-1
        hits = sum(top1[qid] == expected for qid, expected in enumerate(picks))
        assert hits / len(picks) >= 0.8, (hits, len(picks), top1)


# ON filters already-chosen top-k neighbors. It cannot change which k are selected;
# LEFT must null-pad query rows with no surviving neighbors.

# a3's nearest neighbor (30) has cosine ≈ 0.707 (< 0.9); a1/a2 each have an exact (1.0) neighbor.
# So a threshold between 0.707 and 1.0 separates them — no float-tie flakiness at the boundary.
_ABC_A = [(1, [1.0, 0.0, 0.0, 0.0]), (2, [0.0, 1.0, 0.0, 0.0]), (3, [0.5, 0.5, 0.7071, 0.0])]
_ABC_B = [(10, [1.0, 0.0, 0.0, 0.0]), (20, [0.0, 1.0, 0.0, 0.0]), (30, [0.0, 0.0, 1.0, 0.0])]

_ON_INNER = """
SELECT a.id AS a_id, nn.id AS neighbor_id, nn.sim_score
FROM a JOIN LATERAL (
    SELECT b.id, sim(a.vector, b.vector) AS sim_score
    FROM b ORDER BY sim_score DESC LIMIT 1
) nn ON nn.sim_score >= 0.9
"""

# Oracle for the INNER case: full a×b cross product + per-a ROW_NUMBER top-k, THEN the same
# residual predicate as a plain WHERE. No lateral, no operator — a different execution path.
_ON_INNER_ORACLE = """
SELECT a_id, neighbor_id, sim_score FROM (
    SELECT a.id AS a_id, b.id AS neighbor_id, sim(a.vector, b.vector) AS sim_score,
           ROW_NUMBER() OVER (PARTITION BY a.id ORDER BY sim(a.vector, b.vector) DESC) AS rn
    FROM a CROSS JOIN b
) t WHERE rn <= 1 AND sim_score >= 0.9
"""

# The unfiltered k=1 baseline (CROSS JOIN LATERAL) — control for the `ON true` / comma forms.
_NOFILTER_K1 = """
SELECT a.id AS a_id, nn.id AS neighbor_id
FROM a CROSS JOIN LATERAL (
    SELECT b.id, sim(a.vector, b.vector) AS sim_score
    FROM b ORDER BY sim_score DESC LIMIT 1
) nn
"""


def _pairs(engine: chowder.Engine, q: str, a: pa.Table, b: pa.Table) -> list[tuple]:
    # `a`/`b` are params so they're locals of THIS frame — chowder captures in-scope tables off the
    # caller of `.sql()` (see `_rows`).
    d = engine.sql(q).to_arrow_table().to_pydict()
    return sorted(zip(d["a_id"], d["neighbor_id"], strict=True))


def test_inner_lateral_on_predicate_filters_and_drops() -> None:
    a = _tbl(_ABC_A)
    b = _tbl(_ABC_B)
    with chowder.Engine(progress=False) as e:
        assert "on-filter" in e.sql(_ON_INNER).explain()
        assert _rows(e, _ON_INNER, a, b) == _rows(e, _ON_INNER_ORACLE, a, b)
        assert [r[0] for r in _rows(e, _ON_INNER, a, b)] == [1, 2]


def test_left_lateral_on_predicate_preserves_and_filters() -> None:
    # LEFT: a3's only neighbor fails the ON, so a3 has ZERO survivors → preserved once with NULL
    # nn.* (INNER drops it; this is the null-padding-coupled-to-the-predicate case).
    a = _tbl(_ABC_A)  # noqa: F841
    b = _tbl(_ABC_B)  # noqa: F841
    left = _ON_INNER.replace("a JOIN LATERAL", "a LEFT JOIN LATERAL")
    with chowder.Engine(progress=False) as e:
        d = e.sql(left).to_arrow_table().to_pydict()
        got = sorted(zip(d["a_id"], d["neighbor_id"], d["sim_score"], strict=True))
        assert got == [(1, 10, 1.0), (2, 20, 1.0), (3, None, None)], got


def test_lateral_on_carried_non_sim_column() -> None:
    a = _tbl(_ABC_A)
    b = _tbl(_ABC_B)
    q = _ON_INNER.replace("nn.sim_score >= 0.9", "nn.id <> 30")
    with chowder.Engine(progress=False) as e:
        assert _pairs(e, q, a, b) == [(1, 10), (2, 20)]


def test_lateral_on_predicate_references_outer_column() -> None:
    # Predicate relating the OUTER row to neighbor: `nn.sim_score > 0.99 OR a.id = 3`. a1/a2 pass
    # via the score; a3 passes only via the outer-column disjunct — proving both sides are in scope.
    a = _tbl(_ABC_A)
    b = _tbl(_ABC_B)
    q = _ON_INNER.replace("nn.sim_score >= 0.9", "nn.sim_score > 0.99 OR a.id = 3")
    with chowder.Engine(progress=False) as e:
        assert _pairs(e, q, a, b) == [(1, 10), (2, 20), (3, 30)]


def test_inner_join_lateral_on_true_is_unfiltered() -> None:
    a = _tbl(_ABC_A)
    b = _tbl(_ABC_B)
    q = _NOFILTER_K1.replace("CROSS JOIN LATERAL", "JOIN LATERAL").replace(") nn", ") nn ON true")
    with chowder.Engine(progress=False) as e:
        plan = e.sql(q).explain()
        assert "KnnJoinExec" in plan and "on-filter" not in plan
        assert _pairs(e, q, a, b) == _pairs(e, _NOFILTER_K1, a, b)


def test_comma_lateral_routes_through_operator() -> None:
    a = _tbl(_ABC_A)
    b = _tbl(_ABC_B)
    q = _NOFILTER_K1.replace("FROM a CROSS JOIN LATERAL", "FROM a, LATERAL")
    with chowder.Engine(progress=False) as e:
        assert "KnnJoinExec" in e.sql(q).explain()
        assert _pairs(e, q, a, b) == _pairs(e, _NOFILTER_K1, a, b)


def test_order_by_asc_errors_targetedly() -> None:
    # ASC = FARTHEST, not nearest — not the kNN top-k. Never silently reordered; and because the
    # spine + projected sim() prove the query IS the kNN idiom, the error is the rule's TARGETED
    # message naming the required shape, not DataFusion's opaque unplannable-subquery.
    import pytest

    a = _tbl(_ABC_A)  # noqa: F841
    b = _tbl(_ABC_B)  # noqa: F841
    q = _NOFILTER_K1.replace("DESC", "ASC")
    with chowder.Engine(progress=False) as e, pytest.raises(RuntimeError, match="DESC"):
        e.sql(q).to_arrow_table()


def test_sort_key_not_sim_errors_targetedly() -> None:
    # ORDER BY a NON-sim column (sim merely projected) is a top-k by THAT column, not a kNN —
    # never a silent cosine-reorder misfire; the targeted message points at the required key.
    import pytest

    a = _tbl(_ABC_A)  # noqa: F841
    b = _tbl(_ABC_B)  # noqa: F841
    q = _NOFILTER_K1.replace("ORDER BY sim_score DESC", "ORDER BY b.id DESC")
    with chowder.Engine(progress=False) as e, pytest.raises(RuntimeError, match="ORDER BY key"):
        e.sql(q).to_arrow_table()


def test_offset_errors_targetedly() -> None:
    import pytest

    a = _tbl(_ABC_A)  # noqa: F841
    b = _tbl(_ABC_B)  # noqa: F841
    q = _NOFILTER_K1.replace("LIMIT 1", "LIMIT 1 OFFSET 1")
    with chowder.Engine(progress=False) as e, pytest.raises(RuntimeError, match="OFFSET"):
        e.sql(q).to_arrow_table()


def test_unaliased_order_by_sim_routes() -> None:
    a = _tbl(_ABC_A)
    b = _tbl(_ABC_B)
    q = _NOFILTER_K1.replace("ORDER BY sim_score DESC", "ORDER BY sim(a.vector, b.vector) DESC")
    with chowder.Engine(progress=False) as e:
        assert "KnnJoinExec" in e.sql(q).explain()
        assert _pairs(e, q, a, b) == _pairs(e, _NOFILTER_K1, a, b)


def test_lateral_on_length_of_carried_text() -> None:
    a = _tbl([(1, [1.0, 0.0, 0.0, 0.0])])  # noqa: F841
    b = pa.table(  # noqa: F841 — (id, vector, text); frame-captured
        {
            "id": pa.array([10, 20, 30], pa.int64()),
            "vector": pa.array(
                [[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0], [0.8, 0.2, 0.0, 0.0]], VEC
            ),
            "text": pa.array(["short", "a longer string", "hi"], pa.string()),
        }
    )
    q = """
    SELECT a.id AS a_id, nn.id AS neighbor_id, nn.text
    FROM a JOIN LATERAL (
        SELECT b.id, b.text, sim(a.vector, b.vector) AS sim_score
        FROM b ORDER BY sim_score DESC LIMIT 3
    ) nn ON length(nn.text) > 5
    """
    with chowder.Engine(progress=False) as e:
        assert "on-filter" in e.sql(q).explain()
        d = e.sql(q).to_arrow_table().to_pydict()
        # top-3 = {10:"short"(5), 20:"a longer string"(15), 30:"hi"(2)}; only len>5 survives → 20.
        assert sorted(zip(d["a_id"], d["neighbor_id"], d["text"], strict=True)) == [
            (1, 20, "a longer string")
        ]


def test_knn_join_mode_default_is_auto_and_is_forceable(monkeypatch) -> None:
    # `auto` is the DEFAULT (picks exact-vs-index per query from the real cardinalities), and is
    # EXPLAIN-visible. `exact`/`approx` force a path. (The plan-time mode shown here is
    # the policy; the realized auto choice — small corpus → exact — happens at execution time.)
    a = _tbl(_ABC_A)  # noqa: F841 — frame-captured
    b = _tbl(_ABC_B)  # noqa: F841
    with chowder.Engine(progress=False) as e:
        assert "metric=cosine, auto" in e.sql(_NOFILTER_K1).explain()
    monkeypatch.setenv("CHOWDER_KNN_JOIN_MODE", "exact")
    with chowder.Engine(progress=False) as e:
        assert "metric=cosine, exact" in e.sql(_NOFILTER_K1).explain()
    monkeypatch.setenv("CHOWDER_KNN_JOIN_MODE", "approx")
    with chowder.Engine(progress=False) as e:
        assert "metric=cosine, approx(hnsw)" in e.sql(_NOFILTER_K1).explain()


def test_zero_vector_rows_get_null_semantics_in_both_modes(
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    """A zero-magnitude embedding is 'cosine undefined' — `sim()` returns NULL for it, and the
    join's two arms must agree: the zero corpus row is never anyone's neighbor, and
    the zero QUERY row matches nothing (LEFT preserves it once with NULL nn.*). Before the shared
    zero-norm guard, the exact arm skipped such rows while the usearch arm indexed and probed
    them — the row SET flipped with the auto-mode threshold."""
    a = _tbl([(1, [1.0, 0.0, 0.0, 0.0]), (2, [0.0, 0.0, 0.0, 0.0])])  # noqa: F841 — frame-captured
    b = _tbl(  # noqa: F841 — zero row 99 must never be a neighbor
        [
            (10, [0.9, 0.1, 0.0, 0.0]),
            (20, [0.0, 0.95, 0.0, 0.0]),
            (30, [0.2, 0.2, 0.9, 0.0]),
            (99, [0.0, 0.0, 0.0, 0.0]),
        ]
    )
    by_mode = {}
    for mode in ("exact", "approx"):
        monkeypatch.setenv("CHOWDER_KNN_JOIN_MODE", mode)
        with chowder.Engine(progress=False) as e:
            d = e.sql(_LEFT).to_arrow_table().to_pydict()
            by_mode[mode] = sorted(
                zip(d["a_id"], d["neighbor_id"], strict=True), key=lambda t: (t[0], t[1] or -1)
            )
    assert by_mode["exact"] == by_mode["approx"], by_mode
    rows = by_mode["exact"]
    assert (2, None) in rows, rows
    assert all(nid != 99 for _, nid in rows), rows
    assert [aid for aid, nid in rows if aid == 1 and nid is not None], rows


def test_float64_embeddings_join_in_both_modes(
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    """Dtype parity across the two arms: the exact arm casts a Float64
    embedding to f32 while the index arm hard-errored — the same query failed only once the
    corpus crossed the auto-mode threshold (or under approx). The index feed now normalizes to
    FixedSizeList<Float32> with the exact arm's acceptance; a cast corpus bypasses the
    buffer-identity index cache (H9 admission: fresh buffers per run must not pin entries)."""
    import pyarrow as pa

    def _tbl64(rows: list[tuple[int, list[float]]]) -> pa.Table:
        return pa.table(
            {
                "id": pa.array([r[0] for r in rows], pa.int64()),
                "vector": pa.array([r[1] for r in rows], pa.list_(pa.float64(), 4)),
            }
        )

    by_mode = {}
    for mode in ("exact", "approx"):
        monkeypatch.setenv("CHOWDER_KNN_JOIN_MODE", mode)
        with chowder.Engine(progress=False) as e:
            a = _tbl64(_ABC_A)  # noqa: F841 — frame-captured
            b = _tbl64(_ABC_B)  # noqa: F841
            d = e.sql(_NOFILTER_K1).to_arrow_table().to_pydict()
            by_mode[mode] = sorted(zip(d["a_id"], d["neighbor_id"], strict=True))
    assert by_mode["exact"] == by_mode["approx"], by_mode
    assert len(by_mode["exact"]) == len(_ABC_A)
