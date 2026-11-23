"""Behavioral gates for remote row replenishment, independent of Arrow batch seams.

These tests hold the first model request, allow the second to finish, and require
the third to start before releasing the first. A timeout is only a test escape;
the assertion concerns causality, not a throughput/latency threshold.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._native import AiServingRuntime, PyGenProvider, boolean_batch, embed_batch, infer_batch
from chowder.engine._ai_stream import ROW_ID
from chowder.engine._flight import build_flight_server
from chowder.serving import SecurityConfig

from tests.engine._mock_inference import (
    YesAsk,
    _embedding_input_key,
    _extract_document,
    _message_content,
    _StubBackedServer,
)


@pytest.mark.parametrize("missing", ["feature", "window"])
def test_obsolete_ai_contract_fails_before_exchange(serve_flight, tmp_path, monkeypatch, missing):
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer": {"url": "http://unused", "concurrency": 2}},
    )
    capabilities = server._server_capabilities

    def obsolete():
        result = capabilities()
        if missing == "feature":
            result["features"].remove("ai_stream")
        else:
            result["models"]["infer"].pop("ai_stream_window")
        return result

    exchanges = []
    monkeypatch.setattr(server, "_server_capabilities", obsolete)
    monkeypatch.setattr(server, "do_exchange", lambda *args: exchanges.append(args))
    with chowder.Engine(location=serve_flight(server), cache_dir=str(tmp_path)) as engine:
        engine._session.register_memtable("docs", pa.table({"content": ["test"]}).to_reader())
        with pytest.raises(chowder.SQLExecutionError, match="current bounded duplex streaming"):
            engine.sql("SELECT infer(content, 'q?', TEXT) FROM docs").to_arrow_table()
    assert exchanges == []


class _ReplenishmentGate:
    def __init__(self, held: str = "row-0", replacement: str = "row-2") -> None:
        self.held = held
        self.expected_replacement = replacement
        self.release = threading.Event()
        self.first = threading.Event()
        self.replacement = threading.Event()

    def __call__(self, kind: str, request: dict) -> None:
        document = (
            _embedding_input_key(request)
            if kind == "embed"
            else _extract_document(_message_content(request))
        )
        if self.held in document:
            self.first.set()
            if not self.release.wait(timeout=15):
                raise TimeoutError("test did not release the held inference")
        elif self.expected_replacement in document:
            self.replacement.set()


@pytest.mark.parametrize("route", ["infer:bool", "infer", "embed"])
def test_native_serving_requires_an_explicit_runtime_owner(route):
    call, args = (
        (embed_batch, ("http://unused", [], True, "raw"))
        if route == "embed"
        else (boolean_batch if route == "infer:bool" else infer_batch, ("http://unused", [], []))
    )
    with pytest.raises(TypeError, match="runtime"):
        call(*args)
    with pytest.raises(TypeError, match="api_key"):
        call(*args, runtime=AiServingRuntime(max_inflight=1), api_key="not-owned-here")


@pytest.mark.parametrize("route", ["infer:bool", "infer", "embed"])
def test_native_serving_replenishes_behind_slow_first_row(route: str) -> None:
    """Completion ordering must not control replacement of active model requests."""
    gate = _ReplenishmentGate()
    mock = _StubBackedServer(ask=YesAsk(), reject_request=gate)
    mock.start()
    documents = [f"row-{i}" for i in range(3)]
    runtime = AiServingRuntime(max_inflight=2)

    def run():
        if route == "embed":
            return embed_batch(mock.url, documents, True, "raw", concurrency=2, runtime=runtime)
        call = boolean_batch if route == "infer:bool" else infer_batch
        return call(mock.url, ["q?"] * 3, documents, concurrency=2, runtime=runtime)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(run)
            try:
                assert gate.first.wait(timeout=5), "first model request never entered"
                assert gate.replacement.wait(timeout=2), (
                    "an available model slot stayed idle behind the held first row"
                )
            finally:
                gate.release.set()
                result = task.result(timeout=10)
            assert len(result["error"]) == 3
            assert result["error"] == [None] * 3
            assert mock.peak_inflight <= 2
    finally:
        gate.release.set()
        mock.stop()


@pytest.mark.parametrize("route", ["infer:bool", "infer", "embed"])
def test_scalar_uses_negotiated_row_capacity(tmp_path, route):
    """ORDER BY must admit another row while the first scalar inference is held."""
    gate = _ReplenishmentGate(replacement="row-1")
    mock = _StubBackedServer(ask=YesAsk(), reject_request=gate)
    mock.start()
    endpoint = {"url": mock.url, "concurrency": 2}
    if route == "embed":
        endpoint.update(dim=1024, prompt_contract="qwen3-vl-chat-v1")
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={route: endpoint},
    )
    serving = threading.Thread(target=server.serve, daemon=True)
    serving.start()
    expression = (
        "embed(content)['output'][1]"
        if route == "embed"
        else f"infer(content, 'q?', {'BOOL' if route == 'infer:bool' else 'TEXT'})['output']"
    )
    try:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
        ) as engine:
            rows = pa.record_batch({"content": ["row-0", "row-1", "row-2"]})
            engine._session.register_table(
                "docs", PyGenProvider(rows.schema, lambda _: iter([rows]))
            )
            with ThreadPoolExecutor(max_workers=1) as pool:
                task = pool.submit(
                    lambda: engine.sql(
                        f"SELECT content FROM docs ORDER BY {expression}"
                    ).to_arrow_table()
                )
                try:
                    assert gate.first.wait(5), "scalar inference never entered"
                    assert gate.replacement.wait(2), "scalar path ignored negotiated capacity"
                finally:
                    gate.release.set()
                    result = task.result(timeout=10)
                assert result.num_rows == 3
                assert mock.peak_inflight <= 2
    finally:
        gate.release.set()
        server.shutdown()
        serving.join(5)
        mock.stop()


@pytest.mark.parametrize("nested", [False, True])
def test_expressions_share_replica_capacity_without_holding_idle_slots(tmp_path, nested):
    mock = _StubBackedServer(ask=YesAsk(), delay=0.05)
    mock.start()
    endpoint = {"url": mock.url, "concurrency": 2}
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer:bool": endpoint, "infer": endpoint},
    )
    serving = threading.Thread(target=server.serve, daemon=True)
    serving.start()
    rows = pa.record_batch({"content": [f"row-{i}" for i in range(12)], "page": list(range(12))})

    def factory(hints):
        for batch in pa.Table.from_batches([rows]).to_batches(max_chunksize=2):
            yield batch if hints.columns is None else batch.select(hints.columns)

    sql = (
        "SELECT page, infer(content, 'explain', TEXT) AS explanation FROM docs "
        "WHERE infer(content, 'keep?', BOOL)['output']"
        if nested
        else "SELECT page, infer(content, 'keep?', BOOL) AS keep, "
        "infer(content, 'explain', TEXT) AS explanation FROM docs"
    )
    try:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
        ) as e:
            e._session.register_table("docs", PyGenProvider(rows.schema, factory))
            result = e.sql(sql).to_arrow_table()
        assert result.num_rows == 12
        assert mock.peak_inflight == 2
        assert server._ai_model_resources("infer") is server._ai_model_resources("infer:bool")
    finally:
        server.shutdown()
        serving.join(timeout=5)
        mock.stop()


@pytest.mark.parametrize("route", ["infer:bool", "infer", "embed"])
@pytest.mark.parametrize("operator", ["project", "alias"])
def test_remote_projection_delivers_before_slow_tail_finishes(
    tmp_path, route: str, operator
) -> None:
    gate = _ReplenishmentGate(held="row-2", replacement="row-0")
    mock = _StubBackedServer(ask=YesAsk(), reject_request=gate)
    mock.start()
    endpoint = {"url": mock.url, "concurrency": 3}
    if route == "embed":
        endpoint.update(dim=1024, prompt_contract="qwen3-vl-chat-v1")
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={route: endpoint},
    )
    serving = threading.Thread(target=server.serve, daemon=True)
    serving.start()
    rows = pa.record_batch({"content": [f"row-{i}" for i in range(3)], "page": [0, 1, 2]})

    def factory(hints):
        yield rows if hints.columns is None else rows.select(hints.columns)

    expression = (
        "embed(content)"
        if route == "embed"
        else f"infer(content, 'q?', {'BOOL' if route == 'infer:bool' else 'TEXT'})"
    )
    try:
        with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine:
            engine._session.register_table("docs", PyGenProvider(rows.schema, factory))
            sql = f"SELECT page, {expression} AS prediction FROM docs"
            if operator == "alias":
                sql = f"SELECT * FROM ({sql}) q WHERE prediction['output'] IS NOT NULL"
            reader = iter(engine.sql(sql))
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    first = pool.submit(next, reader)
                    try:
                        batch = first.result(timeout=2)
                        assert batch.column("page").to_pylist()[0] == 0
                        assert not gate.release.is_set()
                    finally:
                        gate.release.set()
                        first.result(timeout=10)
                list(reader)
            finally:
                gate.release.set()
                reader.close()
    finally:
        gate.release.set()
        server.shutdown()
        serving.join(timeout=5)
        mock.stop()


@pytest.mark.parametrize("operator", ["project", "filter", "alias"])
@pytest.mark.parametrize("route", ["infer:bool", "infer", "embed"])
def test_remote_conveyor_replenishes_across_input_batches(
    tmp_path, monkeypatch: pytest.MonkeyPatch, operator: str, route: str
) -> None:
    """The replacement row is in a different Arrow batch from the held row."""
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")
    gate = _ReplenishmentGate()
    mock = _StubBackedServer(ask=YesAsk(), reject_request=gate)
    mock.start()
    endpoint = {"url": mock.url, "concurrency": 2}
    if route == "embed":
        endpoint.update(dim=1024, prompt_contract="qwen3-vl-chat-v1")
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={route: endpoint},
    )
    serving = threading.Thread(target=server.serve, daemon=True)
    serving.start()
    rows = pa.table({"content": [f"row-{i}" for i in range(3)], "page": [0, 1, 2]})

    def factory(hints):
        for batch in rows.to_batches(max_chunksize=2):
            yield batch if hints.columns is None else batch.select(hints.columns)

    expression = (
        "embed(content)"
        if route == "embed"
        else f"infer(content, 'q?', {'BOOL' if route == 'infer:bool' else 'TEXT'})"
    )
    sql = (
        f"SELECT page, {expression} AS prediction FROM docs"
        if operator == "project"
        else f"SELECT page FROM docs WHERE {expression}['output'] IS NOT NULL"
    )
    if operator == "alias":
        sql = (
            f"SELECT page, prediction FROM (SELECT page, {expression} AS prediction FROM docs) q "
            "WHERE prediction['output'] IS NOT NULL"
        )
    try:
        with chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine:
            engine._session.register_table("docs", PyGenProvider(rows.schema, factory))
            with ThreadPoolExecutor(max_workers=1) as pool:
                task = pool.submit(lambda: engine.sql(sql).to_arrow_table())
                try:
                    assert gate.first.wait(timeout=5), "first model request never entered"
                    assert gate.replacement.wait(timeout=2), (
                        "Arrow batch boundaries prevented replenishing a free model slot"
                    )
                finally:
                    gate.release.set()
                    result = task.result(timeout=10)
                assert result.column("page").to_pylist() == [0, 1, 2]
                if operator == "alias" and route == "infer":
                    assert [row["prediction"]["output"] for row in result.to_pylist()] == [
                        f"summary: row-{i}" for i in range(3)
                    ], "carried envelopes were paired with the wrong input row"
                assert mock.peak_inflight <= 2
    finally:
        gate.release.set()
        server.shutdown()
        serving.join(timeout=5)
        mock.stop()


SCALAR_QUERIES = {
    "bare_text": "SELECT content FROM docs ORDER BY infer(content, 'q?', TEXT)['output']",
    "bare_bool": "SELECT content FROM docs ORDER BY infer(content, 'q?', BOOL)['output']",
    "bare_struct": "SELECT content FROM docs "
    "ORDER BY infer(content, 'q?', STRUCT<answer BOOL>)['output']['answer']",
    "bare_embed": "SELECT content FROM docs ORDER BY embed(content)['output'][1]",
}


@pytest.mark.parametrize("shape", ["single", "mixed_project", "mixed_filter", *SCALAR_QUERIES])
@pytest.mark.parametrize(
    ("fault", "message"),
    [
        (None, None),
        ("duplicate_identity_column", "invalid AI response identity schema"),
        ("unknown_identity", "unknown or duplicate AI row identity"),
        ("missing_receipt", "incomplete AI stream"),
        ("incorrect_count", "incomplete AI stream"),
        ("duplicate_receipt", "duplicate AI completion receipt"),
        ("unknown_control", "unknown AI stream control frame"),
        ("error_after_results", "synthetic trailer failure"),
        ("stalled_trailers", "Flight AI completion deadline exceeded"),
    ],
)
def test_remote_client_rejects_malformed_completion(tmp_path, monkeypatch, fault, message, shape):
    """All routes use duplex; partial rows cannot turn malformed completion into SQL success."""
    release = threading.Event()
    if fault == "stalled_trailers":
        monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "1")
    mock = _StubBackedServer(ask=YesAsk())
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={
            "infer": {"url": mock.url, "concurrency": 2},
            "infer:bool": {"url": mock.url, "concurrency": 2},
            "embed": {
                "url": mock.url,
                "concurrency": 2,
                "dim": 1024,
                "prompt_contract": "qwen3-vl-chat-v1",
            },
        },
    )
    original = server.do_exchange
    completions = []

    class Writer:
        def __init__(self, writer):
            self.writer = writer

        def begin(self, schema):
            if fault == "duplicate_identity_column":
                schema = schema.append(schema.field(ROW_ID))
            self.writer.begin(schema)

        def write_batch(self, batch):
            if fault == "duplicate_identity_column":
                batch = batch.append_column(batch.schema.field(ROW_ID), batch.column(ROW_ID))
            elif fault == "unknown_identity":
                batch = batch.set_column(
                    batch.schema.get_field_index(ROW_ID),
                    batch.schema.field(ROW_ID),
                    pa.array([999], type=pa.uint64()),
                )
            self.writer.write_batch(batch)

        def write_metadata(self, metadata):
            if json.loads(metadata)["type"] != "ai_complete":
                self.writer.write_metadata(metadata)
                return
            completions.append(True)
            if fault == "missing_receipt":
                return
            if fault == "incorrect_count":
                metadata = b'{"type":"ai_complete","rows":999}'
            elif fault == "unknown_control":
                metadata = b'{"type":"unsupported"}'
            self.writer.write_metadata(metadata)
            if fault == "duplicate_receipt":
                self.writer.write_metadata(metadata)
            elif fault == "error_after_results":
                raise flight.FlightServerError("synthetic trailer failure")
            elif fault == "stalled_trailers":
                release.wait(5)

    def corrupt(context, descriptor, reader, writer):
        request = json.loads(descriptor.command)
        streaming = request.get("fn") in {"infer", "embed"}
        original(context, descriptor, reader, Writer(writer) if streaming else writer)

    monkeypatch.setattr(server, "do_exchange", corrupt)
    serving = threading.Thread(target=server.serve, daemon=True)
    serving.start()
    docs = pa.table({"content": ["unique document"]})  # noqa: F841
    try:
        with (
            chowder.Engine(
                location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
            ) as engine,
            pytest.raises(chowder.SQLExecutionError, match=message) if fault else nullcontext(),
        ):
            sql = {
                **SCALAR_QUERIES,
                "single": "SELECT infer(content, 'q?', TEXT) FROM docs",
                "mixed_project": "SELECT infer(content, 'q?', TEXT), "
                "infer(content, 'keep?', BOOL) FROM docs",
                "mixed_filter": "SELECT * FROM docs WHERE "
                "infer(content, 'q?', TEXT)['output'] IS NOT NULL "
                "AND infer(content, 'keep?', BOOL)['output']",
            }[shape]
            relation = engine.sql(sql)
            if shape in SCALAR_QUERIES:
                plan = engine._session.physical_plan_string(sql)
                assert "AiProjectExec" not in plan and "AiFilterExec" not in plan, plan
            result = relation.to_arrow_table()
            assert result.num_rows == 1
        if fault not in {"duplicate_identity_column", "unknown_identity"}:
            assert completions, "natural EOF skipped the negotiated completion handshake"
    finally:
        release.set()
        server.shutdown()
        serving.join(5)
        mock.stop()


@pytest.mark.parametrize("shape", SCALAR_QUERIES)
def test_scalar_completion_wait_is_cancellable_and_recovers(tmp_path, monkeypatch, shape):
    """Interrupt must retire a scalar runtime even after rows but before final RPC trailers."""
    entered, release, exited = (threading.Event() for _ in range(3))
    mock = _StubBackedServer(ask=YesAsk())
    mock.start()
    route = {"bare_bool": "infer:bool", "bare_embed": "embed"}.get(shape, "infer")
    endpoint = {"url": mock.url, "concurrency": 2}
    if route == "embed":
        endpoint.update(dim=1024, prompt_contract="qwen3-vl-chat-v1")
    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), inference_endpoints={route: endpoint}
    )
    original = server.do_exchange

    class Writer:
        def __init__(self, writer):
            self.writer = writer

        def __getattr__(self, name):
            return getattr(self.writer, name)

        def write_metadata(self, metadata):
            self.writer.write_metadata(metadata)
            if json.loads(metadata)["type"] == "ai_complete" and not entered.is_set():
                entered.set()
                assert release.wait(10), "test did not release held trailers"

    def hold_trailers(context, descriptor, reader, writer):
        try:
            original(context, descriptor, reader, Writer(writer))
        finally:
            exited.set()

    monkeypatch.setattr(server, "do_exchange", hold_trailers)
    serving = threading.Thread(target=server.serve, daemon=True)
    serving.start()
    docs = pa.table({"content": ["unique document"]})  # noqa: F841
    try:
        with (
            chowder.Engine(
                location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
            ) as engine,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            relation = engine.sql(SCALAR_QUERIES[shape])
            task = pool.submit(relation.to_arrow_table)
            try:
                assert entered.wait(5), "scalar execution did not reach completion"
                assert not task.done(), "scalar results escaped before final trailers"
                engine.interrupt()
                with pytest.raises(chowder.QueryCancelledError):
                    task.result(timeout=2)
            finally:
                release.set()
            assert exited.wait(5), "cancelled exchange did not exit"
            assert engine.sql(SCALAR_QUERIES[shape]).to_arrow_table().num_rows == 1
    finally:
        release.set()
        server.shutdown()
        serving.join(5)
        mock.stop()


def test_remote_slow_frontier_bounds_replenishment_and_recovers(tmp_path, monkeypatch):
    """A free model slot must NOT bypass a full ordered-result window."""
    monkeypatch.setenv("CHOWDER_AI_PROJECT_BUFFER", "4")
    release, frontier_full, overrun = (threading.Event() for _ in range(3))

    def gate(kind, request):
        document = _extract_document(_message_content(request))
        index = int(document.removeprefix("row-"))
        if index == 0 and not release.wait(5):
            raise TimeoutError("test did not release frontier")
        if index == 3:
            frontier_full.set()
        if index >= 4 and not release.is_set():
            overrun.set()

    mock = _StubBackedServer(ask=YesAsk(), reject_request=gate)
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer": {"url": mock.url, "concurrency": 2}},
    )
    serving = threading.Thread(target=server.serve, daemon=True)
    serving.start()
    docs = pa.table({"content": [f"row-{i}" for i in range(32)]})  # noqa: F841
    try:
        with (
            chowder.Engine(
                location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
            ) as engine,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            relation = engine.sql("SELECT infer(content, 'q?', TEXT) AS prediction FROM docs")
            task = pool.submit(relation.to_arrow_table)
            try:
                assert frontier_full.wait(3), "conveyor never filled its bounded result window"
                assert not overrun.wait(0.2), "completed results grew past the blocked frontier"
            finally:
                release.set()
                result = task.result(timeout=10)
            assert result.num_rows == 32
            assert [r["output"] for r in result.column("prediction").to_pylist()] == [
                f"summary: row-{i}" for i in range(32)
            ]
            assert mock.peak_inflight <= 2
    finally:
        release.set()
        server.shutdown()
        serving.join(5)
        mock.stop()


def test_nested_ai_pipeline_replenishes_before_upstream_eof(tmp_path, monkeypatch):
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")
    release, upstream_tail, downstream_row = (threading.Event() for _ in range(3))

    def gate(kind, request):
        prompt = _message_content(request)
        document = _extract_document(prompt)
        # Both Boolean and text inference request logprobs for confidence.
        # Identify these two logical stages by their distinct questions.
        if "keep?" in prompt and document == "row-11":
            upstream_tail.set()
            if not release.wait(5):
                raise TimeoutError("test did not release upstream tail")
        elif "describe" in prompt and document == "row-2":
            downstream_row.set()

    mock = _StubBackedServer(ask=YesAsk(), reject_request=gate, delay=0.02)
    mock.start()
    endpoint = {"url": mock.url, "concurrency": 2}
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer": endpoint, "infer:bool": endpoint},
    )
    serving = threading.Thread(target=server.serve, daemon=True)
    serving.start()
    docs = pa.table({"content": [f"row-{i}" for i in range(12)]})  # noqa: F841
    try:
        with (
            chowder.Engine(
                location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
            ) as engine,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            relation = engine.sql(
                "SELECT infer(content, 'describe', TEXT) FROM docs "
                "WHERE infer(content, 'keep?', BOOL)['output']"
            )
            task = pool.submit(relation.to_arrow_table)
            try:
                assert upstream_tail.wait(3)
                assert downstream_row.wait(0.5), "downstream AI waited for upstream EOF"
            finally:
                release.set()
                result = task.result(timeout=10)
            assert result.num_rows == 12
    finally:
        release.set()
        server.shutdown()
        serving.join(5)
        mock.stop()
