"""The kNN join prunes `carried` OUTPUT columns that nothing above uses.

`KnnJoinNode` opts out of generic column pruning to protect its two-child column-index refs. So a
corpus column the LATERAL subquery projects but no ancestor uses — e.g. a raw embedding surfaced via
a lateral alias (`SELECT b.emb.output AS v, sim(a.emb.output, v) …`) — would otherwise be gathered
per (query row × k neighbor) and dropped only by the projection above. `PruneKnnJoinCarriedRule`
drops it before the gather, firing on the robust `Projection → Extension(KnnJoinNode)` shape: the
projection is the node's sole consumer, so its refs are the complete use set. Any column the outer
query — or the node's own `ON` predicate — references is kept.
"""

from __future__ import annotations

import chowder
import numpy as np
import pyarrow as pa

_DIM = 16
_N = 40
_RNG = np.random.default_rng(7)


def _unit(v: np.ndarray) -> list[float]:
    return (v / np.linalg.norm(v)).astype(np.float32).tolist()


VEC = pa.list_(pa.float32(), _DIM)
EMB = pa.struct([("output", VEC)])
result = pa.table(
    {
        "title": pa.array([f"doc{i}" for i in range(_N)], pa.string()),
        "text_embedding": pa.array(
            [{"output": _unit(_RNG.standard_normal(_DIM))} for _ in range(_N)], EMB
        ),
    }
)

# Inlined `sim` — the lean baseline (subquery outputs title + score only).
_INLINE = """
SELECT a.title, c.title AS nbr, c.cosine_sim
FROM result AS a, LATERAL (
    SELECT b.title, sim(a.text_embedding.output, b.text_embedding.output) AS cosine_sim
    FROM result AS b ORDER BY cosine_sim DESC LIMIT 5
) AS c
"""
# Same query via a lateral alias `b_vector` — projects the WIDE embedding as an extra output column
# the outer query never selects. Without pruning the join carries it per neighbor.
_ALIAS = """
SELECT a.title, c.title AS nbr, c.cosine_sim
FROM result AS a, LATERAL (
    SELECT b.title, b.text_embedding.output AS b_vector,
           sim(a.text_embedding.output, b_vector) AS cosine_sim
    FROM result AS b ORDER BY cosine_sim DESC LIMIT 5
) AS c
"""


def test_unused_carried_embedding_is_pruned() -> None:
    with chowder.Engine(progress=False) as e:
        assert e.sql(_ALIAS).explain() == e.sql(_INLINE).explain()
        # cosine_sim sits at output index 3 (query.title, query.emb, nn.title, nn.score) — i.e. NO
        # nn embedding column in the join output.
        assert "cosine_sim@3" in e.sql(_ALIAS).explain()


def test_pruning_preserves_results() -> None:
    with chowder.Engine(progress=False) as e:
        got = e.sql(_ALIAS).to_arrow_table().to_pydict()
        assert got == e.sql(_INLINE).to_arrow_table().to_pydict()
        assert len(got["cosine_sim"]) == _N * 5


def test_carried_embedding_kept_when_selected_downstream() -> None:
    q = """
    SELECT a.title, c.b_vector
    FROM result AS a, LATERAL (
        SELECT b.title, b.text_embedding.output AS b_vector,
               sim(a.text_embedding.output, b_vector) AS cosine_sim
        FROM result AS b ORDER BY cosine_sim DESC LIMIT 3
    ) AS c
    """
    with chowder.Engine(progress=False) as e:
        # b_vector (carried[1]) is selected so kept; nn.title (carried[0]) is unused so pruned. The
        # kept b_vector lands at index 2 (title@0, emb@1, b_vector@2) — it would be @3 if nn.title
        # still rode through. A partial prune, proven by the index.
        assert "b_vector@2" in e.sql(q).explain()
        d = e.sql(q).to_arrow_table().to_pydict()
        assert len(d["b_vector"]) == _N * 3
        assert len(d["b_vector"][0]) == _DIM


def test_partial_prune_drops_only_the_unused_carried_column() -> None:
    # Two carried columns: nn.title (used by the outer SELECT) and `extra` (unused). Only `extra`
    # is dropped, so the score lands at index 3 (title@0, emb@1, nn.title@2, score@3) — @4 if
    # `extra` still rode through. A selective prune that keeps a still-used sibling column.
    q = """
    SELECT a.title, c.title AS nbr, c.cosine_sim
    FROM result AS a, LATERAL (
        SELECT b.title, b.title AS extra,
               sim(a.text_embedding.output, b.text_embedding.output) AS cosine_sim
        FROM result AS b ORDER BY cosine_sim DESC LIMIT 5
    ) AS c
    """
    with chowder.Engine(progress=False) as e:
        assert "cosine_sim@3" in e.sql(q).explain()
        d = e.sql(q).to_arrow_table().to_pydict()
        assert len(d["cosine_sim"]) == _N * 5
        assert "nbr" in d


def test_carried_column_used_only_by_on_predicate_is_kept() -> None:
    # `tcopy` is referenced ONLY by the join's ON predicate, never by the outer projection — it must
    # be kept (pruning it would break the residual filter). Planning + running proves it survived.
    q = """
    SELECT a.title, c.cosine_sim
    FROM result AS a LEFT JOIN LATERAL (
        SELECT b.title, b.title AS tcopy,
               sim(a.text_embedding.output, b.text_embedding.output) AS cosine_sim
        FROM result AS b ORDER BY cosine_sim DESC LIMIT 5
    ) AS c ON length(c.tcopy) > 4
    """
    with chowder.Engine(progress=False) as e:
        assert "KnnJoinExec" in e.sql(q).explain()
        d = e.sql(q).to_arrow_table().to_pydict()
        assert len(d["cosine_sim"]) > 0
