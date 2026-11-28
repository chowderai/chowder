"""Hybrid Flight execution: the location-agnostic compute switch + the infer Remote adapter.

CHOWDER_REMOTE with CHOWDER_API_URL routes AI inference remote; unset, inference runs locally.
Deterministic model callbacks use the production reference server's bounded duplex exchange,
capabilities and completion receipts. No retired batch protocol is kept as a test oracle.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder.engine._flight import ChowderFlightServer
from chowder.serving import SecurityConfig


class _StubInferServer(ChowderFlightServer):
    """A deterministic infer-face DoExchange server (no model) — proves the client transport + wire
    contract end to end. Boolean infer: output True iff the document starts with 'y'. General
    constrained infer: output the
    constrained JSON `{"n": len(document)}`. A null document -> null output either way."""

    confidence_method = "stub-confidence:v1"
    infer_model = "stub-infer"
    infer_model_hash: str | None = None

    def __init__(self, location: str) -> None:
        super().__init__(location, security=SecurityConfig(), inference_endpoints=self._endpoints())
        self.rows_shipped = 0
        self.exchanges = 0

    def _endpoints(self) -> dict[str, Any]:
        return {
            "infer:bool": {"url": "http://unused", "model": "stub-boolean", "concurrency": 4},
            "infer": {
                "url": "http://unused",
                "model": self.infer_model,
                "model_hash": self.infer_model_hash,
                "confidence_method": self.confidence_method,
                "concurrency": 4,
            },
        }

    def _server_capabilities(self) -> dict[str, Any]:
        capabilities = super()._server_capabilities()
        infer = capabilities["models"].get("infer")
        if infer is not None:
            # The deterministic scorer, not the production confidence scorer,
            # produces these fixture scores. Advertise its exact identity.
            infer["confidence_method"] = self.confidence_method
        return capabilities

    def do_exchange(
        self, context: Any, descriptor: flight.FlightDescriptor, reader: Any, writer: Any
    ) -> None:
        cmd = json.loads(bytes(descriptor.command).decode())
        assert cmd.get("v") == FLIGHT_WIRE_VERSION, cmd
        self.exchanges += 1
        super().do_exchange(context, descriptor, reader, writer)

    def _do_infer(self, cmd: dict[str, Any], context: Any, reader: Any, writer: Any) -> None:
        docs = reader.read_all().column("document").to_pylist()
        self.rows_shipped += len(docs)
        if cmd.get("fn") == "infer" and cmd.get("route") == "infer:bool":
            self._boolean(docs, writer)
        elif cmd.get("fn") == "infer" and cmd.get("route") == "infer":
            self._infer(docs, writer)
        else:
            raise flight.FlightServerError(f"stub: unknown fn {cmd.get('fn')!r}")

    def _boolean(self, docs: list[Any], writer: Any) -> None:
        outs = [None if d is None else d.strip().lower().startswith("y") for d in docs]
        n = len(outs)
        confs = [None if o is None else 0.9 for o in outs]
        # Deliberately NULL-GATE model per row (a "different but conformant" server): the client
        # reads it as query-constant (first valid) and `build_boolean_envelope` broadcasts to EVERY
        # row, so even the null-input row carries the model — proving the CLIENT owns the envelope
        # invariant, not the server. `confidence` is float64 (BooleanParsed's raw width).
        models = [None if o is None else "stub-boolean" for o in outs]
        env = pa.record_batch(
            {
                "output": pa.array(outs, pa.bool_()),
                "confidence": pa.array(confs, pa.float64()),
                "confidence_method": pa.array(
                    [None if o is None else "emitted_token_probability" for o in outs],
                    pa.string(),
                ),
                "confidence_error": pa.array([None] * n, pa.string()),
                "error": pa.array([None] * n, pa.string()),
                "model": pa.array(models, pa.string()),
                "model_hash": pa.array([None] * n, pa.string()),
                "prompt_n": pa.array([None] * n, pa.int64()),
                "prompt_ms": pa.array([None] * n, pa.float64()),
                "predicted_n": pa.array([None] * n, pa.int64()),
                "predicted_ms": pa.array([None] * n, pa.float64()),
            }
        )
        writer.begin(env.schema)
        writer.write_batch(env)

    def _infer(self, docs: list[Any], writer: Any) -> None:
        n = len(docs)
        ojs = [None if d is None else json.dumps({"n": len(d)}) for d in docs]
        cjs = [None if d is None else json.dumps({"n": 0.8}) for d in docs]
        methods = [None if d is None else self.confidence_method for d in docs]
        models = [None if d is None else self.infer_model for d in docs]
        model_hashes = [None if d is None else self.infer_model_hash for d in docs]
        wire = pa.record_batch(
            {
                "output_json": pa.array(ojs, pa.string()),
                "confidence_json": pa.array(cjs, pa.string()),
                "confidence_error": pa.array([None] * n, pa.string()),
                "confidence_method": pa.array(methods, pa.string()),
                "truncated": pa.array([False] * n, pa.bool_()),
                "error": pa.array([None] * n, pa.string()),
                "prompt_n": pa.array([None] * n, pa.int64()),
                "prompt_ms": pa.array([None] * n, pa.float64()),
                "predicted_n": pa.array([None] * n, pa.int64()),
                "predicted_ms": pa.array([None] * n, pa.float64()),
                "model": pa.array(models, pa.string()),
                "model_hash": pa.array(model_hashes, pa.string()),
            }
        )
        writer.begin(wire.schema)
        writer.write_batch(wire)


class _NoConfidenceStructuredStub(_StubInferServer):
    """Fault injection: a peer omits scores promised by its capability contract."""

    def _infer(self, docs: list[Any], writer: Any) -> None:
        n = len(docs)
        wire = pa.record_batch(
            {
                "output_json": pa.array(
                    [None if d is None else json.dumps({"n": len(d)}) for d in docs], pa.string()
                ),
                "confidence_json": pa.array([None] * n, pa.string()),
                "confidence_error": pa.array([None] * n, pa.string()),
                "confidence_method": pa.array([None] * n, pa.string()),
                "truncated": pa.array([False] * n, pa.bool_()),
                "error": pa.array([None] * n, pa.string()),
                "prompt_n": pa.array([None] * n, pa.int64()),
                "prompt_ms": pa.array([None] * n, pa.float64()),
                "predicted_n": pa.array([None] * n, pa.int64()),
                "predicted_ms": pa.array([None] * n, pa.float64()),
                "model": pa.array([None if d is None else self.infer_model for d in docs]),
                "model_hash": pa.array([None] * n, pa.string()),
            }
        )
        writer.begin(wire.schema)
        writer.write_batch(wire)


def _ready_port(server: flight.FlightServerBase) -> int:
    """Return the bound loopback port only after a client proves the server is reachable.

    ``FlightServerBase`` starts during construction; ``serve()`` only blocks until shutdown. A
    daemon thread around ``serve()`` is therefore redundant and leaves an unjoined lifecycle thread
    behind each test server. The explicit availability probe makes sequential server replacement
    deterministic instead of relying on scheduler timing.
    """
    port = server.port
    client = flight.FlightClient(f"grpc://127.0.0.1:{port}")
    try:
        client.wait_for_available(timeout=5)
    except BaseException:
        server.shutdown()
        raise
    finally:
        client.close()
    return port


def _serve_stub(cls: type = _StubInferServer) -> tuple[Any, int]:
    """Start `cls` on an ephemeral loopback port and hand back `(server, ready_port)`."""
    server = cls("grpc://127.0.0.1:0")
    return server, _ready_port(server)


class _HashedInferStub(_StubInferServer):  # type: ignore[misc]
    """A general infer target that advertises its exact model hash."""

    infer_model = "stub-legal"
    infer_model_hash = "0123456789abcdef" * 4


def test_configured_remote_endpoint_takes_the_flight_path(monkeypatch: pytest.MonkeyPatch) -> None:
    server, port = _serve_stub()
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        t = pa.table({"c": pa.array(["Yes it is", "no way", None])})  # noqa: F841 — autocaptured
        with chowder.Engine(progress=False) as e:
            rows = (
                e.sql("SELECT infer(c, 'affirmative?', BOOL) AS env FROM t")
                .to_arrow_table()
                .to_pylist()
            )
        assert [r["env"]["output"] for r in rows] == [True, False, None]
        assert rows[0]["env"]["model"] == "stub-boolean", "server provenance rides the envelope"
        assert rows[2]["env"]["model"] == "stub-boolean", "null row carries broadcast model"
    finally:
        server.shutdown()


def test_remote_boolean_under_limit_tears_down_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    server, port = _serve_stub()
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        t = pa.table({"c": pa.array(["yes"] * 200)})  # noqa: F841 — autocaptured
        with chowder.Engine(progress=False) as e:
            rows = (
                e.sql("SELECT infer(c, 'q?', BOOL) AS env FROM t LIMIT 3")
                .to_arrow_table()
                .to_pylist()
            )
        assert len(rows) == 3 and all(r["env"]["output"] is True for r in rows)
    finally:
        server.shutdown()


def test_remote_create_table_announces_during_submission(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from chowder._progress._renderers import LineRenderer

    server, port = _serve_stub()
    notice = "Running AI compute on the remote server"
    processing = threading.Event()
    release = threading.Event()
    announced = threading.Event()
    boolean = server._boolean
    write_progress = LineRenderer._write

    def process_row(docs, writer):
        processing.set()
        assert release.wait(timeout=20)
        boolean(docs, writer)

    def record_progress(renderer, event):
        write_progress(renderer, event)
        if event.label == notice:
            announced.set()

    monkeypatch.setattr(server, "_boolean", process_row)
    monkeypatch.setattr(LineRenderer, "_write", record_progress)
    try:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{port}", cache_dir=str(tmp_path), progress="json"
        ) as engine:
            engine._session.register_memtable("data", pa.table({"text": ["yes"]}))
            with ThreadPoolExecutor(max_workers=1) as pool:
                statement = pool.submit(
                    engine.sql,
                    "CREATE TABLE inferred AS SELECT infer(text, 'affirmative?', BOOL)['output'] "
                    "AS out FROM data",
                )
                try:
                    assert processing.wait(timeout=5), "the Flight request never reached the server"
                    assert announced.wait(timeout=5), "no progress while the server was processing"
                    assert not statement.done()
                finally:
                    release.set()
                result = statement.result(timeout=5)
            submission = capsys.readouterr()
            assert not submission.out
            events = [json.loads(line) for line in submission.err.splitlines()]
            assert len({event["run_id"] for event in events}) == 1
            assert [
                (event["event"], event["label"]) for event in events if event["kind"] == "query"
            ] == [
                ("started", "Chowder query"),
                ("updated", notice),
                ("finished", "Chowder query"),
            ]
            assert server.exchanges == 1

            result.to_arrow_table()
            assert not capsys.readouterr().err
            assert server.exchanges == 1
            assert engine.sql("SELECT out FROM inferred").to_arrow_table().to_pylist() == [
                {"out": True}
            ]
    finally:
        server.shutdown()


class _VersionedConfidenceStub(_StubInferServer):
    """Advertises the scoring identity needed for safe constrained-result caching."""

    infer_model_hash = "stable-model-hash"

    def __init__(self, location: str, method: str) -> None:
        self.confidence_method = method
        super().__init__(location)


def test_remote_filter_ships_only_what_the_limit_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    """`WHERE infer(..., BOOL).output LIMIT k` over Flight is bounded by the QUOTA, not by the input
    batch.

    `AiFilterRemoteStream` used to ship the
    whole cheap-pruned batch in one `DoExchange`, so this query measured **200** inferences where
    the local conveyor spends 1 — inverting the moat exactly when a user reaches for a remote GPU.
    The current stream uses persistent bounded duplex transport and remaining-quota
    continuous admission; it does not open one exchange per selectivity-implied chunk.

    NOTE the documents are DISTINCT on purpose. With 200 copies of one string, within-batch dedup
    (`src/ai/call.rs`) collapses them to a single inference and this test passes vacuously — that
    exact confound produced a false 'already fixed' reading while the bug was live.
    """
    server, port = _serve_stub()
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    n = 200
    try:
        t = pa.table({"c": pa.array([f"yes doc {i}" for i in range(n)])})  # noqa: F841
        with chowder.Engine(progress=False) as e:
            rows = e.sql(
                "SELECT c FROM t WHERE infer(c, 'q?', BOOL)['output'] LIMIT 1"
            ).to_arrow_table()
        assert rows.num_rows == 1, "the LIMIT is still honored"
        assert server.rows_shipped < n, (
            f"the remote filter shipped {server.rows_shipped}/{n} rows for LIMIT 1 — "
            "it is shipping the whole batch again (finding 9)"
        )
        # Remaining-quota admission bounds shipped rows. Keep a generous ceiling for
        # scheduler changes while staying far below the former 200-row whole-batch request.
        assert server.rows_shipped <= 10, f"expected a quota-sized chunk, got {server.rows_shipped}"
    finally:
        server.shutdown()


def test_remote_projection_limit_still_pushes_below_the_operator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The projection arm was never affected by finding 9 — DataFusion commutes the LIMIT below the
    row-preserving `AiProjectExec`, so the input is pre-truncated. Pin that, so a future change to
    `supports_limit_pushdown` can't quietly turn `SELECT infer(..., BOOL) LIMIT 1` into a batch-wide
    inference the way the filter arm was."""
    server, port = _serve_stub()
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        t = pa.table({"c": pa.array([f"yes doc {i}" for i in range(200)])})  # noqa: F841
        with chowder.Engine(progress=False) as e:
            rows = e.sql("SELECT infer(c, 'q?', BOOL) AS env FROM t LIMIT 1").to_arrow_table()
        assert rows.num_rows == 1
        assert server.rows_shipped == 1, (
            f"a row-preserving projection under LIMIT 1 must infer exactly 1 row, "
            f"got {server.rows_shipped}"
        )
    finally:
        server.shutdown()


@pytest.mark.parametrize("progress", ["tty", "plain", "json", False])
def test_remote_results_are_cached_across_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], progress
) -> None:
    """A REPEAT remote query must hit the persistent results cache, like the local arm does.

    The LMDB cache used to live inside the
    `Local` arm's per-row wrappers, so a remote engine had NO cache — a re-run re-paid every
    inference (measured 200-for-200). It could not simply be hoisted, either: the cache key must be
    identity-bearing, and the client cannot learn the server's model identity from the wire until
    AFTER the first response. Capabilities resolve the output identity before cacheable inference,
    possibly during
    execution setup rather than planning.

    Counted at the UPSTREAM mock, not the Flight server: what matters is whether a model actually
    ran."""
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    from tests.engine._mock_inference import MockInference

    mock = MockInference(keyword="yes")
    mock.start()
    endpoints = {
        "infer:bool": {
            "url": mock.url,
            "model": "srv-boolean",
            "model_hash": "srv-hash-v1",
        }
    }
    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
    )
    port = _ready_port(server)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        t = pa.table({"c": pa.array([f"yes doc {i}" for i in range(8)])})  # noqa: F841
        q = "SELECT infer(c, 'q?', BOOL) AS e, infer(c, 'second?', BOOL) AS e2 FROM t"
        notice = "Running AI compute on the remote server"
        with chowder.Engine(progress=progress) as e:
            first = e.sql(q).to_arrow_table()
            ran_first = mock.requests
            cold_output = capsys.readouterr()
            second = e.sql(q).to_arrow_table()
            ran_second = mock.requests - ran_first
            warm_output = capsys.readouterr()
        assert ran_first == 16, f"cold run must infer every distinct row, got {ran_first}"
        assert ran_second == 0, f"a repeat remote query must be served from cache, got {ran_second}"
        assert not cold_output.out and not warm_output.out
        assert cold_output.err.count(notice) == int(bool(progress))
        assert notice not in warm_output.err
        assert f"127.0.0.1:{port}" not in cold_output.err
        if progress == "plain":
            line = next(line for line in cold_output.err.splitlines() if notice in line)
            assert "event=updated phase=query kind=query" in line
        if progress == "json":
            events = [json.loads(line) for line in cold_output.err.splitlines()]
            assert [
                (event["event"], event["label"]) for event in events if event["kind"] == "query"
            ] == [("started", "Chowder query"), ("updated", notice), ("finished", "Chowder query")]
        cold = [r["output"] for r in first.column("e").to_pylist()]
        warm = [r["output"] for r in second.column("e").to_pylist()]
        assert cold == warm and all(cold)
        assert {r["model"] for r in second.column("e").to_pylist()} == {"srv-boolean"}
    finally:
        server.shutdown()
        mock.stop()


def test_remote_structured_cache_keys_include_the_advertised_confidence_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scorer upgrade must miss old scores even when model weights are unchanged."""
    table = pa.table({"c": pa.array(["ab", "abcd"])})
    query = "SELECT infer(c, 'q', 'STRUCT<n INT>') AS env FROM t"

    def run(method: str) -> tuple[list[dict[str, Any]], int]:
        server = _VersionedConfidenceStub("grpc://127.0.0.1:0", method)
        port = _ready_port(server)
        monkeypatch.setenv("CHOWDER_REMOTE", "1")
        monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
        try:
            t = table  # noqa: F841 — autocaptured by Engine
            with chowder.Engine(progress=False) as engine:
                rows = engine.sql(query).to_arrow_table().to_pylist()
                first_run = server.rows_shipped
                cached = engine.sql(query).to_arrow_table().to_pylist()
            assert cached == rows
            assert server.rows_shipped == first_run
            return rows, first_run
        finally:
            server.shutdown()

    _, v1_shipped = run("stub-confidence:v1")
    _, v2_shipped = run("stub-confidence:v2")

    assert v1_shipped == table.num_rows
    assert v2_shipped == table.num_rows, "v2 must not replay a v1 score from the persistent cache"


def test_remote_without_capabilities_fails_before_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing capabilities are not an uncached compatibility execution route."""

    class MissingContractServer(flight.FlightServerBase):  # type: ignore[misc]
        exchanges = 0

        def do_exchange(self, *_args: Any) -> None:
            self.exchanges += 1
            raise AssertionError("incompatible peer received query input")

    server, port = _serve_stub(MissingContractServer)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        t = pa.table({"c": pa.array([f"yes doc {i}" for i in range(5)])})  # noqa: F841
        q = "SELECT infer(c, 'q?', BOOL) AS e FROM t"
        with chowder.Engine(progress=False) as e:
            for _ in range(2):
                with pytest.raises(chowder.SQLExecutionError, match="current bounded duplex"):
                    e.sql(q).to_arrow_table()
        assert server.exchanges == 0
    finally:
        server.shutdown()


def test_chowder_serve_infer_face_round_trips(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exercise the reference Flight server with a real Rust adapter and mock upstream
    # inference, without re-entering the client’s local/remote switch.
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    from tests.engine._mock_inference import MockInference

    mock = MockInference(keyword="yes", delay=0.05)
    mock.start()
    endpoints = {
        "infer:bool": {
            "url": mock.url,
            "model": "srv-boolean",
            "model_hash": "sh",
            "concurrency": 4,
        }
    }
    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
    )
    port = _ready_port(server)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        documents = [f"yes {i}" if i % 2 == 0 else f"no {i}" for i in range(8)]
        t = pa.table({"c": pa.array([*documents, None])})  # noqa: F841 — autocaptured
        with chowder.Engine(progress=False) as e:
            rows = e.sql("SELECT infer(c, 'q?', BOOL) AS env FROM t").to_arrow_table().to_pylist()
        assert [r["env"]["output"] for r in rows] == [
            *[i % 2 == 0 for i in range(8)],
            None,
        ]
        assert rows[0]["env"]["model"] == "srv-boolean", "server provenance rides the envelope"
        assert rows[-1]["env"]["model"] == "srv-boolean", "null row carries broadcast model"
        assert mock.peak == 4, "the Boolean batch must use its configured bounded concurrency"
    finally:
        mock.stop()
        server.shutdown()


def test_remote_infer_projection_round_trips(monkeypatch: pytest.MonkeyPatch) -> None:
    server, port = _serve_stub()
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        t = pa.table({"c": pa.array(["ab", "abcd", None])})  # noqa: F841 — autocaptured
        with chowder.Engine(progress=False) as e:
            sql = "SELECT infer(c, 'q', 'STRUCT<n INT>') AS env FROM t"
            rows = e.sql(sql).to_arrow_table().to_pylist()
        assert [r["env"]["output"] for r in rows] == [{"n": 2}, {"n": 4}, None]
        assert [r["env"]["confidence"]["n"] for r in rows[:2]] == pytest.approx([0.8, 0.8])
        assert rows[2]["env"]["confidence"] is None
        assert rows[0]["env"]["model"] == "stub-infer", "server provenance rides the envelope"
    finally:
        server.shutdown()


def test_remote_missing_requested_confidence_preserves_output_with_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing promised scores retain usable output but carry an explicit scoring error."""
    server, port = _serve_stub(_NoConfidenceStructuredStub)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        t = pa.table({"c": pa.array(["ab", "abcd"])})  # noqa: F841 — autocaptured
        query = """
            WITH inferred AS (
                SELECT infer(c, 'q', 'STRUCT<n INT>') AS env FROM t
            )
            SELECT env FROM inferred
        """
        with chowder.Engine(progress=False) as engine:
            rows = engine.sql(query).to_arrow_table().to_pylist()

        assert [row["env"]["output"] for row in rows] == [{"n": 2}, {"n": 4}]
        assert all(row["env"]["confidence"] is None for row in rows)
        assert all("scoring was expected" in row["env"]["error"] for row in rows)
    finally:
        server.shutdown()


def test_chowder_serve_infer_face_decodes_struct(monkeypatch: pytest.MonkeyPatch) -> None:
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    from tests.engine._mock_inference import _StubBackedServer

    # Returns deterministic schema-conforming objects; delay makes bounded concurrency observable.
    mock = _StubBackedServer(delay=0.05)
    mock.start()
    # Use a dedicated structured-infer route; the Boolean classifier is not a fallback.
    endpoints = {
        "infer": {
            "url": mock.url,
            "model": "srv-infer",
            "model_hash": "ih",
            "concurrency": 4,
        }
    }
    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
    )
    port = _ready_port(server)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    schema = "STRUCT<sentiment ENUM(''positive'', ''neutral''), score INT, tags ARRAY<VARCHAR>>"
    try:
        t = pa.table({"c": pa.array([f"document {i}" for i in range(8)])})  # noqa: F841
        with chowder.Engine(progress=False) as e:
            sql = f"SELECT infer(c, 'Classify', '{schema}') AS env FROM t"
            rows = e.sql(sql).to_arrow_table().to_pylist()
        for r in rows:
            assert r["env"]["output"] == {"sentiment": "positive", "score": 0, "tags": ["x"]}
            assert r["env"]["error"] is None
            assert r["env"]["model"] == "srv-infer"
        assert mock.peak_inflight == 4, "the infer batch must use bounded concurrency"
    finally:
        mock.stop()
        server.shutdown()


def test_chowder_serve_infer_face_preserves_free_form_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flight must preserve the absence of a grammar, not serialize it as JSON ``null`` text."""
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    from tests.engine._mock_inference import _StubBackedServer

    mock = _StubBackedServer()
    mock.start()
    endpoints = {"infer": {"url": mock.url, "model": "srv-infer", "model_hash": "ih"}}
    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
    )
    port = _ready_port(server)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        t = pa.table({"c": pa.array(["alpha", "beta"])})  # noqa: F841 — autocaptured
        with chowder.Engine(progress=False) as e:
            rows = (
                e.sql("SELECT infer(c, 'Summarize', TEXT) AS env FROM t")
                .to_arrow_table()
                .to_pylist()
            )
        assert [row["env"]["output"] for row in rows] == ["summary: alpha", "summary: beta"]
        assert all(row["env"]["error"] is None for row in rows)
        assert all(row["env"]["model"] == "srv-infer" for row in rows)
        assert mock.free_calls == 2
        assert mock.constrained_calls == 0
        assert mock.boolean_calls == 0
    finally:
        mock.stop()
        server.shutdown()


def test_remote_embed_dimension_uses_cached_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    # Remote embed's FixedSizeList<f32, N> output type is resolved at PLAN time from the exact model
    # capability negotiated once per session. The legacy embed_dim action must not add a second
    # connection/action when that cached fact is already available.
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    endpoints = {"embed": {"url": "http://unused", "dim": 8, "model": "srv-embed"}}
    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
    )

    actions = []
    action_handler = server.do_action

    def tracked_action(context: Any, action: Any) -> Any:
        actions.append(action.type)
        return action_handler(context, action)

    monkeypatch.setattr(server, "do_action", tracked_action)
    port = _ready_port(server)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        t = pa.table({"c": pa.array(["hello"])})  # noqa: F841 — autocaptured
        with chowder.Engine(progress=False) as e:
            schema = e.sql("SELECT embed(c) AS emb FROM t").schema
        output = schema.field("emb").type.field("output").type
        assert pa.types.is_fixed_size_list(output) and output.list_size == 8
        assert actions == ["server_capabilities"]
    finally:
        server.shutdown()


def test_chowder_serve_embed_face_round_trips(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    from tests.engine._mock_inference import _StubBackedServer, qwen_embedding_user_text

    seen: list[str] = []

    def embed(text: str) -> list[float]:
        seen.append(text)
        return [float(len(text) + i) for i in range(8)]

    mock = _StubBackedServer(embed=embed, delay=0.05)
    mock.start()
    endpoints = {
        "embed": {
            "url": mock.url,
            "dim": 8,
            "model": "srv-embed",
            "concurrency": 4,
            "prompt_contract": "qwen3-vl-chat-v1",
        }
    }
    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
    )
    port = _ready_port(server)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        texts = [f"hello {i}" for i in range(8)]
        t = pa.table({"c": pa.array([*texts, None])})  # noqa: F841 — autocaptured
        with chowder.Engine(progress="json") as e:
            rows = e.sql("SELECT embed(c) AS env FROM t").to_arrow_table().to_pylist()
        assert rows[-1]["env"]["output"] is None, "null input -> null vector"
        vector = rows[0]["env"]["output"]
        assert vector is not None and len(vector) == 8, "the 8-dim vector round-tripped"
        assert rows[0]["env"]["model"] == "srv-embed", "server provenance rides the envelope"
        assert {qwen_embedding_user_text(prompt) for prompt in seen} == set(texts)
        assert all(prompt != qwen_embedding_user_text(prompt) for prompt in seen), (
            "Flight sent raw text instead of the managed Qwen prompt contract"
        )
        assert mock.peak_inflight == 4, "the server-side batch must use bounded concurrency"
        events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
        assert [
            event["label"]
            for event in events
            if event["kind"] == "query" and event["event"] == "updated"
        ] == ["Running AI compute on the remote server"]
        finished = [
            event for event in events if event["kind"] == "embed" and event["event"] == "finished"
        ]
        assert len(finished) == 1
        assert all(event["metrics"]["input_tokens"] == 56 for event in finished)
        assert all(event["metrics"]["input_token_observations"] == 8 for event in finished)
    finally:
        mock.stop()
        server.shutdown()


def test_remote_embed_rejects_a_different_prompt_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default SQL embed route is Qwen3-VL. A server configured as a raw OpenAI embedder must
    fail before returning incomparable vectors under the managed model's cache identity."""
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    endpoints = {
        "embed": {
            "url": "http://unused",
            "dim": 8,
            "model": "raw-embedder",
            "prompt_contract": "raw",
        }
    }
    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
    )
    port = _ready_port(server)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        with (
            chowder.Engine(progress=False) as engine,
            pytest.raises(Exception, match="prompt-contract mismatch"),
        ):
            engine.sql("SELECT embed('hello')").to_arrow_table()
    finally:
        server.shutdown()


def test_remote_embed_rejects_missing_prompt_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An otherwise current peer must declare its vector space before execution."""
    server = ChowderFlightServer(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"embed": {"url": "http://unused", "dim": 8}},
    )
    capabilities = server._server_capabilities()
    capabilities["models"]["embed"].pop("prompt_contract")
    monkeypatch.setattr(server, "_server_capabilities", lambda: capabilities)
    exchanges = []
    monkeypatch.setattr(server, "do_exchange", lambda *args: exchanges.append(args))
    port = _ready_port(server)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        with (
            chowder.Engine(progress=False) as engine,
            pytest.raises(Exception, match="did not advertise a prompt contract"),
        ):
            engine.sql("SELECT embed('hello')").to_arrow_table()
        assert exchanges == []
    finally:
        server.shutdown()


@pytest.mark.parametrize("token", ["secret", "secret.front-door"])
def test_client_refuses_credentials_over_plaintext_to_non_loopback(token: str) -> None:
    """Secure-by-bind on the CLIENT: any credential (an account key alone or with a front-door
    credential) to a NON-loopback PLAINTEXT endpoint would ship
    the credential in cleartext, so the client refuses (mirrors the server's ``require_safe_bind``,
    but on the side that actually transmits the token). Loopback plaintext is fine; TLS is fine."""
    # embed negotiates capabilities at PLAN time → opens the channel → the
    # client-side guard fires before any bytes (and before the token) leave the process. The second
    # host is the fail-OPEN trap: a DNS name that merely STARTS with "127." is NOT loopback (that is
    # decided by parsing the host as an IP), so the token must still be refused.
    for host in ("example.com:50051", "127.0.0.1.evil.com:50051"):
        with (
            chowder.Engine(location=f"grpc://{host}", token=token) as engine,
            pytest.raises(Exception, match=r"cleartext|TLS endpoint|refus"),
        ):
            engine.sql("SELECT embed('hello')").to_arrow_table()


def test_env_configured_engine_is_remote_and_reports_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The local-vs-remote decision is made ONCE (Python and Rust agree). A
    ``CHOWDER_REMOTE`` opt-in with no ``location`` makes the engine REMOTE at ``CHOWDER_API_URL``
    — and ``status()``/``repr`` say so (not a mislabelled 'local'), with a ``RemoteBackend``.
    Regression: Python decided on ``location is None`` while Rust used ``location OR env``, so an
    env engine ran remote while reporting local (and set unused local pins)."""
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", "grpc://127.0.0.1:50051")
    with chowder.Engine(progress=False) as engine:
        assert engine.status()["mode"] == "remote"
        assert engine.status()["location"] == "grpc://127.0.0.1:50051"
        assert "remote" in repr(engine)
        assert type(engine._backend).__name__ == "RemoteBackend"


def test_remote_infer_uses_its_advertised_persistent_cache_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    server, port = _serve_stub(_HashedInferStub)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "results"))
    try:
        t = pa.table({"c": pa.array(["document"])})  # noqa: F841 — autocaptured
        query = "SELECT infer(c, 'q', 'STRUCT<n INT>') AS result FROM t"
        with chowder.Engine(progress=False) as engine:
            cold = engine.sql(query).to_arrow_table().to_pylist()
            assert server.exchanges == 1
            warm = engine.sql(query).to_arrow_table().to_pylist()

        assert warm == cold
        assert server.exchanges == 1, "the repeat query must come from persistent memo"
        assert warm[0]["result"]["model_id"] == "0123456789ab"
    finally:
        server.shutdown()


def test_remote_image_infer_uses_the_transport_capability_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, port = _serve_stub(_HashedInferStub)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        images = pa.table({"image": pa.array([b"image"], type=pa.large_binary())})  # noqa: F841
        with (
            chowder.Engine(progress=False) as engine,
            pytest.raises(Exception, match="unsupported by this peer"),
        ):
            engine.sql("SELECT infer(image, 'q', 'STRUCT<n INT>') FROM images").to_arrow_table()
    finally:
        server.shutdown()


def test_remote_infer_without_a_dedicated_endpoint_errors_clearly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A server advertising only infer:bool must refuse general structured infer, not borrow that
    endpoint.

    It used to borrow it: constrained decoding still guarantees the JSON shape,
    so the query SUCCEEDED — with the extraction generated by a yes/no QA model instead of the
    instruct model used locally. Same SQL, silently different results local vs remote, visible only
    in the envelope's ``model`` field. Erroring is the only honest answer; the message has to name
    the env var that fixes it.
    """
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    from tests.engine._mock_inference import BooleanResult, _StubBackedServer

    class _AlwaysTrue:
        def batch(self, pairs: list[tuple[str, str]]) -> list[BooleanResult]:
            return [BooleanResult(True, 1.0, "true") for _ in pairs]

    mock = _StubBackedServer(ask=_AlwaysTrue())
    mock.start()
    endpoints = {"infer:bool": {"url": mock.url, "model": "srv-boolean", "model_hash": "sh"}}
    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints=endpoints
    )
    port = _ready_port(server)
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", f"http://127.0.0.1:{port}")
    try:
        t = pa.table({"c": pa.array(["alpha"])})  # noqa: F841 — autocaptured
        with (
            chowder.Engine(progress=False) as e,
            pytest.raises(Exception, match="no advertised inference support"),
        ):
            e.sql("SELECT infer(c, 'q', 'STRUCT<n INT>') AS env FROM t").to_arrow_table()
        with chowder.Engine(progress=False) as e:
            out = e.sql("SELECT infer(c, 'q?', BOOL) AS hit FROM t").to_arrow_table()
            assert out.num_rows == 1
            hit = out.column("hit").to_pylist()[0]
            assert hit["error"] is None, hit
            assert hit["output"] is True, hit
    finally:
        server.shutdown()
        mock.stop()


def test_remote_embed_takes_no_model_selector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second argument is a planning error, never a server-side artifact/download request."""
    from chowder.engine import _flight

    seen: list[None] = []

    def _spy() -> int:
        seen.append(None)
        return 4

    monkeypatch.setattr("chowder.llm.models.embed.resolve_embed_dim", _spy)
    server = _flight.build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"embed": {"url": "http://unused", "dim": 4}},
    )
    try:
        with (
            chowder.Engine(location=f"grpc://127.0.0.1:{_ready_port(server)}") as engine,
            pytest.raises(chowder.SQLPlanningError),
        ):
            engine.sql("SELECT embed('text', 'evil-org/backdoor-model')")
    finally:
        server.shutdown()
    assert seen == []


def test_remote_embed_dim_resolves_without_downloading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder.engine import _flight

    server = _flight.build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"embed": {"dim": 384, "url": "http://unused"}},
    )
    monkeypatch.setattr(
        "chowder.llm.models.embed.resolve_embed_dim",
        lambda: pytest.fail("the client attempted local artifact resolution"),
    )

    try:
        with chowder.Engine(location=f"grpc://127.0.0.1:{_ready_port(server)}") as engine:
            schema = engine.sql("SELECT embed('text') AS e").schema
        assert schema.field("e").type.field("output").type.list_size == 384
    finally:
        server.shutdown()


def test_embed_dim_does_not_inherit_environment_for_programmatic_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder.engine import _flight

    monkeypatch.setenv("CHOWDER_EMBED_INFERENCE_DIM", "1024")
    server = _flight.build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"embed": {"url": "http://unused"}},
    )
    try:
        with (
            chowder.Engine(location=f"grpc://127.0.0.1:{_ready_port(server)}") as engine,
            pytest.raises(chowder.SQLPlanningError, match="requires a positive dimension"),
        ):
            engine.sql("SELECT embed('text')")
    finally:
        server.shutdown()
