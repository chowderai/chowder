"""The continuous projection scheduler feeds each model's row window concurrently.

Hermetic: the mock server (`_StubBackedServer`) backs both endpoints. Their first callbacks
rendezvous through events, so neither can finish until both `/v1/chat/completions` (infer) and
`/v1/embeddings` (embed) are in flight. The OLD sequential path times out at that gate.
"""

from __future__ import annotations

import pyarrow as pa
from _mock_inference import _StubBackedServer, mock_backed_by


def test_projection_runs_two_models_concurrently() -> None:
    import threading
    from types import SimpleNamespace

    # Both model windows process rows from the same source batch concurrently.
    rows = pa.table({"content": [f"document number {i}" for i in range(8)], "page": list(range(8))})
    infer_started = threading.Event()
    embed_started = threading.Event()

    class CoordinatedAsk:
        def batch(self, items: list) -> list:
            infer_started.set()
            assert embed_started.wait(timeout=5), "embed did not start alongside infer"
            return [SimpleNamespace(answer=True, confidence=None) for _ in items]

    def coordinated_embed(_text: str) -> list[float]:
        embed_started.set()
        assert infer_started.wait(timeout=5), "infer did not start alongside embed"
        return [0.1] * 1024

    server = _StubBackedServer(ask=CoordinatedAsk(), embed=coordinated_embed)

    with mock_backed_by(server=server) as engine:
        from chowder._native import PyGenProvider

        def factory(hints) -> object:
            columns = hints.columns
            for b in rows.to_batches():
                yield b if columns is None else b.select(columns)

        engine._session.register_table("docs", PyGenProvider(rows.schema, factory))

        out = engine.sql(
            "SELECT page, infer(content, 'is it a doc?', BOOL)['output'] AS a, "
            "embed(content)['output'] AS v FROM docs ORDER BY page"
        ).to_arrow_table()

    assert out.num_rows == 8
    assert out.column("a").to_pylist() == [True] * 8
    assert {len(v) for v in out.column("v").to_pylist()} == {1024}
    assert out.column("page").to_pylist() == list(range(8))

    assert server.cross_overlap, (
        "infer (/completion) and embed (/v1/embeddings) never overlapped — the projection is "
        "still round-robining the models instead of feeding them concurrently"
    )
    assert server.peak_inflight > 1, "no concurrency observed at all"


def test_projection_pairs_each_row_with_its_own_embedding() -> None:
    """Row/result pairing under the concurrent projection scheduler: with W
    results in flight, a scatter-back bug that swapped two rows' cells was invisible while the
    mock returned one direction for every text. Distinct per-text directions (mock_embedding)
    make pairing assertable: every row's output must be ITS text's vector, exactly."""
    import math

    import pyarrow as pa

    from tests.engine._mock_inference import _NATIVE_DIM, mock_backed_by, mock_embedding

    texts = [f"document number {i}" for i in range(16)]
    with mock_backed_by() as engine:
        docs = pa.table({"content": pa.array(texts)})  # noqa: F841 — frame-captured
        out = engine.sql("SELECT content, embed(content) AS e FROM docs").to_arrow_table()
    rows = out.to_pylist()
    assert len(rows) == 16
    for row in rows:
        got = row["e"]["output"]
        assert got is not None and len(got) == _NATIVE_DIM
        want = mock_embedding(row["content"])
        norm = math.sqrt(sum(x * x for x in want))
        want_unit = [x / norm for x in want]
        dot = sum(a * b for a, b in zip(got, want_unit, strict=True))
        assert abs(dot - 1.0) < 1e-4, (
            f"row {row['content']!r} carries another row's embedding (cos={dot:.4f})"
        )
