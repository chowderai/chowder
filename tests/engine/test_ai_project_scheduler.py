"""Step 3 of the continuous multi-model scheduler: the projection feeds its model(s)
ROW-continuously (no batch-seam drain, P5) and emits in INPUT order via a bounded reorder buffer.

`src/operators/ai_conveyor.rs`. The earlier operator pulled one input batch,
`try_join_all`'d the columns, emitted, then pulled the next — so the in-flight window drained to 0
at EVERY batch seam. The scheduler keeps each model's window full across seams (the conveyor's
invariant, ported to the projection), and reassembles source order regardless of completion order.

Hermetic: the mock server (`_StubBackedServer`) backs the endpoints. Event gates fill the initial
window and keep each batch's tail live until the following batch starts, proving every seam is
crossed without depending on elapsed time or probabilistic request overlap.
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pyarrow as pa
import pytest
from _mock_inference import _StubBackedServer, mock_backed_by, qwen_embedding_user_text

_W = 4


@pytest.fixture(autouse=True)
def _four_slot_scheduler_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give scheduler mechanics a multi-slot test window.

    Production Qwen3-VL exposes one conservative embedding slot. These tests exercise the generic
    projection
    scheduler's cross-slot and cross-batch invariants against a mock server, so they retain a
    synthetic four-slot window.
    """
    import chowder.llm.models as models

    monkeypatch.setattr(
        models,
        "QWEN3_VL_EMBED_LLAMA_CPP",
        replace(models.QWEN3_VL_EMBED_LLAMA_CPP, parallel=_W),
    )


class _ContinuousEmbedProbe:
    """Force a full first window and hand parked tail slots across every batch seam."""

    def __init__(
        self,
        n_batches: int,
        *,
        started: threading.Event | None = None,
        peer_started: threading.Event | None = None,
    ) -> None:
        self._n_batches = n_batches
        self._started = started
        self._peer_started = peer_started
        self._lock = threading.Lock()
        self._live: dict[int, int] = {}
        self.co_resident: set[int] = set()
        self._initial_window = threading.Barrier(_W, timeout=5)
        self._release_tail = [
            [threading.Event() for _ in range(_W - 1)] for _ in range(n_batches - 1)
        ]

    def __call__(self, text: str) -> list[float]:
        index = int(qwen_embedding_user_text(text).split()[-1])
        batch_index, row_index = divmod(index, _W)

        with self._lock:
            self._live[batch_index] = self._live.get(batch_index, 0) + 1
            live = set(self._live)
            self.co_resident.update(i for i in live if i + 1 in live)
        try:
            if self._started is not None:
                self._started.set()
                assert self._peer_started is not None
                assert self._peer_started.wait(timeout=5), "infer did not start alongside embed"

            if batch_index == 0:
                self._initial_window.wait()
            # Each new-batch start releases one old-tail call. Rows 1..W-1 then park as the new
            # tail, so the feed hands live slots forward instead of releasing a generation at once.
            if batch_index > 0 and row_index < _W - 1:
                self._release_tail[batch_index - 1][row_index].set()
            if row_index > 0 and batch_index < self._n_batches - 1:
                assert self._release_tail[batch_index][row_index - 1].wait(timeout=5), (
                    f"embed batch {batch_index + 1} did not hand off tail row {row_index}"
                )
            return [0.1] * 1024
        finally:
            with self._lock:
                self._live[batch_index] -= 1
                if not self._live[batch_index]:
                    del self._live[batch_index]


def _register_batches(engine: object, schema: pa.Schema, batches: list[pa.RecordBatch]) -> None:
    from chowder._native import PyGenProvider

    def factory(hints) -> object:
        columns = hints.columns
        for b in batches:
            yield b if columns is None else b.select(columns)

    engine._session.register_table("docs", PyGenProvider(schema, factory))  # type: ignore[attr-defined]


_SCHEMA = pa.schema([("content", pa.string()), ("page", pa.int64())])


def _batch(base: int, n: int) -> pa.RecordBatch:
    return pa.table(
        {"content": [f"doc {base + j}" for j in range(n)], "page": [base + j for j in range(n)]}
    ).to_batches()[0]


def test_single_model_feed_is_continuous_across_batch_seams() -> None:
    """P5: the projection feeds its model continuously ACROSS input batch seams — in-flight does NOT
    drain to 0 at each batch boundary (the batch-synchronous Step 1 did). After the window first
    fills (the warmup ramp), a continuous feed keeps in-flight > 0 across every seam; a per-batch
    operator drains to a cold start (in-flight 0→1) once per batch. Event gates keep ``W - 1`` tail
    rows live until the next batch starts, making every seam causal rather than timing-dependent."""
    n_batches = 6
    batches = [_batch(bi * _W, _W) for bi in range(n_batches)]

    embed = _ContinuousEmbedProbe(n_batches)
    server = _StubBackedServer(embed=embed)
    with mock_backed_by(server=server) as engine:
        _register_batches(engine, _SCHEMA, batches)
        out = engine.sql("SELECT page, embed(content)['output'] AS v FROM docs").to_arrow_table()

    assert out.num_rows == n_batches * _W
    # The barriers force a full initial window and causal overlap at every batch seam.
    assert server.peak_inflight == _W
    assert embed.co_resident == set(range(n_batches - 1))


def test_output_is_input_order_under_out_of_order_completion() -> None:
    """Output is emitted in INPUT order (the reorder buffer reassembles source order) even when the
    model completes rows OUT of order. The stub sleeps LONGER for LOWER page indices, encouraging
    out-of-order completion within a
    window without imposing an exact scheduling order; without the buffer the output would be
    completion order."""
    n = 8

    def reversed_delay_embed(text: str) -> list[float]:
        idx = int(qwen_embedding_user_text(text).split()[-1])
        # Lower row indices get longer delays, encouraging out-of-order completion.
        time.sleep(0.005 * (n - idx))
        return [0.1] * 1024

    server = _StubBackedServer(embed=reversed_delay_embed)
    with mock_backed_by(server=server) as engine:
        _register_batches(engine, _SCHEMA, [_batch(0, n)])
        # NO ORDER BY — the output order IS the operator's emission order.
        out = engine.sql("SELECT page, embed(content)['output'] AS v FROM docs").to_arrow_table()

    assert out.column("page").to_pylist() == list(range(n)), (
        "output is not in input order — the reorder buffer didn't reassemble source order"
    )


def test_limit_is_zero_waste_inference() -> None:
    """A `LIMIT k` over N≫k input rows runs the model on EXACTLY k rows. DataFusion's logical
    limit-pushdown commutes the `LIMIT` BELOW this row-preserving projection, so the operator's
    input is pre-truncated to k — the inference is zero-waste with no operator-level fusion (the
    framework does it). This guards that property against a pushdown regression."""
    calls = {"n": 0}

    def counting_embed(_text: str) -> list[float]:
        calls["n"] += 1
        return [0.1] * 1024

    server = _StubBackedServer(embed=counting_embed)
    with mock_backed_by(server=server) as engine:
        _register_batches(engine, _SCHEMA, [_batch(0, 20)])
        out = engine.sql(
            "SELECT page, embed(content)['output'] AS v FROM docs LIMIT 5"
        ).to_arrow_table()

    assert out.num_rows == 5
    assert calls["n"] == 5, f"LIMIT 5 over 20 rows inferred {calls['n']} rows — not zero-waste"
    assert out.column("page").to_pylist() == [0, 1, 2, 3, 4]


def test_limit_offset_is_zero_waste_inference() -> None:
    """`LIMIT k OFFSET s`: the skipped rows are dropped by the pushed-down limit BEFORE the
    projection, so only the k emitted rows are inferred (not s + k)."""
    calls = {"n": 0}

    def counting_embed(_text: str) -> list[float]:
        calls["n"] += 1
        return [0.1] * 1024

    server = _StubBackedServer(embed=counting_embed)
    with mock_backed_by(server=server) as engine:
        _register_batches(engine, _SCHEMA, [_batch(0, 20)])
        out = engine.sql(
            "SELECT page, embed(content)['output'] AS v FROM docs LIMIT 4 OFFSET 3"
        ).to_arrow_table()

    assert out.num_rows == 4
    assert calls["n"] == 4, (
        f"LIMIT 4 OFFSET 3 inferred {calls['n']} rows — not zero-waste on offset"
    )
    assert out.column("page").to_pylist() == [3, 4, 5, 6]


@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize("n_rows", [0, 3])
def test_projection_skips_empty_batches_during_setup_and_row_admission(
    constant: bool, n_rows: int
) -> None:
    calls: list[str] = []

    def counting_embed(text: str) -> list[float]:
        calls.append(text)
        return [0.1] * 1024

    empty = _batch(0, 1).slice(0, 0)
    batches = [empty]
    for index in range(n_rows):
        batches.extend([_batch(index, 1), empty])
    argument = "'constant'" if constant else "content"
    with mock_backed_by(server=_StubBackedServer(embed=counting_embed)) as engine:
        _register_batches(engine, _SCHEMA, batches)
        out = engine.sql(
            f"SELECT page, embed({argument})['output'] AS v FROM docs"
        ).to_arrow_table()

    assert out.column("page").to_pylist() == list(range(n_rows))
    assert len(calls) == (min(n_rows, 1) if constant else n_rows)
    assert all(len(vector) == 1024 for vector in out.column("v").to_pylist())


_Q2 = (
    "SELECT page, infer(content, 'is it a doc?', BOOL)['output'] AS a, "
    "embed(content)['output'] AS v FROM docs"
)


def test_two_models_concurrent_and_continuous_across_seams() -> None:
    """3b: a projection over TWO models (infer + embed) feeds BOTH concurrently AND keeps the
    combined feed warm ACROSS batch seams — the per-row join + dual windows don't reintroduce a seam
    drain. `cross_overlap` proves the two servers ran at the same instant; the seam probe proves the
    combined in-flight never drained to a cold start in steady state (Step 1 drains both at every
    seam)."""
    n_batches = 6
    batches = [_batch(bi * _W, _W) for bi in range(n_batches)]
    infer_started = threading.Event()
    embed_started = threading.Event()

    class CoordinatedAsk:
        def batch(self, items: list) -> list:
            infer_started.set()
            assert embed_started.wait(timeout=5), "embed did not start alongside infer"
            return [SimpleNamespace(answer=True, confidence=None) for _ in items]

    embed = _ContinuousEmbedProbe(n_batches, started=embed_started, peer_started=infer_started)
    server = _StubBackedServer(ask=CoordinatedAsk(), embed=embed)
    with mock_backed_by(server=server) as engine:
        _register_batches(engine, _SCHEMA, batches)
        out = engine.sql(_Q2 + " ORDER BY page").to_arrow_table()

    assert out.num_rows == n_batches * _W
    assert out.column("a").to_pylist() == [True] * (n_batches * _W)
    assert {len(v) for v in out.column("v").to_pylist()} == {1024}
    assert server.cross_overlap, "the two models never overlapped — not fed concurrently"
    # The embed tail handoff proves the combined scheduler crossed every input-batch seam.
    assert embed.co_resident == set(range(n_batches - 1))


def test_two_model_per_row_join_is_input_order_under_skew() -> None:
    """3b: the per-row join (a row emits only once BOTH columns resolve) holds input order even when
    the two models complete on very different schedules. embed is slow on LOW indices, infer is
    slow on HIGH ones — so neither model's completion order matches input order — yet the join +
    reorder buffer must still emit rows 0,1,2,… with both columns correct."""
    n = 10

    def embed_slow_low(text: str) -> list[float]:
        idx = int(qwen_embedding_user_text(text).split()[-1])
        time.sleep(0.004 * (n - idx))  # slow on low indices
        return [0.1] * 1024

    class _SkewAsk:
        def batch(self, items: list) -> list:
            out = []
            for _q, doc in items:
                idx = int(doc.split()[-1])
                time.sleep(0.004 * idx)  # slow on high indices
                out.append(SimpleNamespace(answer=(idx % 2 == 0), confidence=None))
            return out

    server = _StubBackedServer(ask=_SkewAsk(), embed=embed_slow_low)
    with mock_backed_by(server=server) as engine:
        _register_batches(engine, _SCHEMA, [_batch(0, n)])
        out = engine.sql(_Q2).to_arrow_table()  # NO ORDER BY — emission order is the operator's

    assert out.column("page").to_pylist() == list(range(n)), "per-row join broke input order"
    assert out.column("a").to_pylist() == [i % 2 == 0 for i in range(n)]
    assert {len(v) for v in out.column("v").to_pylist()} == {1024}
