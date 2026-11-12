"""The chowder Arrow Flight server (``chowder/engine/_flight.py``) — the remote/hybrid
transport. Each test spins the server on an ephemeral loopback port in a daemon thread.

The parse/AI fixtures exercise: ``parse`` (ship blobs → stream pages back, stubbed pipeline, no ML)
and
AI (infer/embed over ``DoExchange``). Flight also carries source-backed media
and lease/control exchanges, whose dispatch/capabilities are covered here. The server runs inference
against its OWN
llama-server; a ``MockInference`` HTTP server stands in for that. The GIL-free RUST Flight client
(``chowder.Engine(location=…)``) drives the real client-side operators (short-circuit / conveyor).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder.arrow._producer import document as document_producer
from chowder.engine._flight import (
    ChowderFlightServer,
    build_flight_server,
)
from chowder.pipeline import WorkUnit
from chowder.serving import SecurityConfig

from tests._pdf_corpus import requires_pdf_models
from tests.arrow import _factory as f
from tests.engine._mock_inference import (
    MockInference,
    MockTranscriptionServer,
    _StubBackedServer,
)

# Semantic fixture inputs; _exchange encodes only the current wire schema.
PARSE_INPUT_SCHEMA = pa.schema([("name", pa.string()), ("data", pa.large_binary())])


def _outputs(column: object) -> list:
    return [row["output"] for row in column.to_pylist()]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "policy,expected",
    [({}, "weights"), ({"output_identity": None}, None), ({"output_identity": "policy"}, "policy")],
)
def test_reference_proxy_publishes_explicit_output_policy(policy, expected):
    from chowder.engine._flight import _endpoint_output_identity

    assert _endpoint_output_identity({"model_hash": "weights", **policy}) == expected


@pytest.mark.parametrize(
    "version", [float(FLIGHT_WIRE_VERSION), str(FLIGHT_WIRE_VERSION), True, None, [], {}]
)
def test_exchange_version_requires_canonical_integer(version):
    server = object.__new__(ChowderFlightServer)
    server.exchange_counts = {}
    with pytest.raises(flight.FlightServerError, match="wire-contract version"):
        server._exchange_request(json.dumps({"v": version, "fn": "parse"}).encode())
    assert server.exchange_counts == {}


def test_exchange_diagnostics_only_retain_known_operations():
    server = object.__new__(ChowderFlightServer)
    server.exchange_counts = {}
    for operation in [None, [], {}, 5, True, *[f"unknown-{i}" for i in range(100)]]:
        with pytest.raises(flight.FlightServerError, match="unknown exchange fn"):
            server._exchange_request(
                json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": operation}).encode()
            )
    assert server.exchange_counts == {}
    for operation in ("infer", "embed", "parse", "media"):
        request = {"v": FLIGHT_WIRE_VERSION, "fn": operation}
        assert server._exchange_request(json.dumps(request).encode()) == request
    assert server.exchange_counts == dict.fromkeys(("infer", "embed", "parse", "media"), 1)


def test_the_retired_pcm_transcribe_exchange_is_an_unknown_operation():
    """Transcription crosses the wire only inside the source-backed ``media`` exchange."""
    server = object.__new__(ChowderFlightServer)
    server.exchange_counts = {}
    with pytest.raises(flight.FlightServerError, match="unknown exchange fn 'transcribe'"):
        server._exchange_request(
            json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "transcribe"}).encode()
        )
    assert server.exchange_counts == {}


def _stub_pipeline(monkeypatch: pytest.MonkeyPatch, env_factory: Any) -> None:
    def _fake(units: Iterator[WorkUnit[bytes]], **_kw: object) -> Iterator[object]:
        for unit in units:
            yield WorkUnit(
                payload=env_factory().replace(doc_id=unit.unit_id), parent_id=unit.unit_id
            )
            # Match the native driver's ownership boundary before pulling the next source.
            del unit

    monkeypatch.setattr(document_producer, "_run_documents", _fake)


def _exchange(client: flight.FlightClient, command: bytes, table: pa.Table) -> pa.Table:
    from chowder.engine._ai_stream import ROW_ID
    from chowder.engine._parse_stream import CHUNKED_INPUT_SCHEMA
    from chowder.reader_config import ReaderConfig

    request = json.loads(command)
    is_ai = request.get("fn") in {"infer", "embed"}
    if request.get("fn") == "parse":
        request.update(source_window_v=1, source_chunks_v=1, source_count=table.num_rows)
        request.setdefault("source_concurrency", ReaderConfig().source_concurrency)
        if "data" in table.column_names:
            table = pa.Table.from_arrays(
                [
                    table["name"],
                    table["data"],
                    pa.array([len(value) for value in table["data"].to_pylist()], pa.uint64()),
                    pa.array([0] * table.num_rows, pa.uint64()),
                ],
                schema=CHUNKED_INPUT_SCHEMA,
            )
    elif is_ai:
        table = table.append_column(ROW_ID, pa.array(range(table.num_rows), pa.uint64()))
    command = json.dumps(request).encode()
    writer, reader = client.do_exchange(flight.FlightDescriptor.for_command(command))
    writer.begin(table.schema)
    for b in table.to_batches(max_chunksize=1):
        writer.write_batch(b)
    writer.done_writing()
    result = reader.read_all()
    return result.sort_by([(ROW_ID, "ascending")]).drop([ROW_ID]) if is_ai else result


@pytest.mark.parametrize("cancelled", [False, True])
def test_exchange_uses_ingress_cancellation_without_a_watcher(monkeypatch, cancelled):
    from types import SimpleNamespace

    server = ChowderFlightServer.__new__(ChowderFlightServer)
    server.exchange_counts = {}
    context = SimpleNamespace(is_cancelled=lambda: cancelled)
    observed = []

    def dispatch(_self, _req, actual_context, _reader, _writer, cancel_check):
        assert actual_context is context
        observed.append(cancel_check())

    monkeypatch.setattr(ChowderFlightServer, "_dispatch_exchange", dispatch)
    monkeypatch.setattr(threading.Thread, "start", lambda _: pytest.fail("unexpected watcher"))
    server.do_exchange(
        context,
        flight.FlightDescriptor.for_command(
            json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "parse"}).encode()
        ),
        None,
        None,
    )
    assert observed == [cancelled]


def test_transcription_capability_normalizes_a_missing_audio_backend() -> None:
    class MissingRuntime:
        @staticmethod
        def resolve(_operation: str) -> object:
            raise ModuleNotFoundError("audio feature missing")

    server = type(
        "Server", (), {"_whisper_runtime": MissingRuntime(), "_transcription_proxy": None}
    )()

    with pytest.raises(flight.FlightServerError, match="audio feature missing"):
        ChowderFlightServer._transcription_capability(server)  # type: ignore[arg-type]


def test_transcription_capability_advertises_selected_identity_and_transport_window() -> None:
    from types import SimpleNamespace

    plan = SimpleNamespace(
        fingerprint="deployment",
        model_path="/server/model.bin",
        native_json="{}",
        model_hash="b" * 64,
        resident=SimpleNamespace(artifact=SimpleNamespace(name="model.bin")),
        execution=SimpleNamespace(decoder_contract_version=1),
        scheduling=SimpleNamespace(media_window=4),
    )

    class Runtime:
        @staticmethod
        def resolve(_operation: str) -> object:
            return plan

        @staticmethod
        def cache_output_identity(_plan: object) -> str:
            return "a" * 64

        @staticmethod
        def cache_candidate_identities(_plan: object) -> tuple[str, ...]:
            return ("a" * 64, "c" * 64)

    server = type("Server", (), {"_whisper_runtime": Runtime(), "_transcription_proxy": None})()

    capability = ChowderFlightServer._transcription_capability(server)  # type: ignore[arg-type]

    assert capability["output_equivalence_id"] == "a" * 64
    assert capability["output_equivalence_ids"] == ["a" * 64, "c" * 64]
    assert capability["max_inflight_transcriptions"] == 4


def test_flight_parse_roundtrip(serve_flight, tmp_path, monkeypatch) -> None:
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page(), f.fast_page()))
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    client = flight.FlightClient(serve_flight(server))
    blobs = pa.table(
        {"name": ["d1.pdf", "d2.pdf"], "data": [b"%PDF-1.4\na\n", b"%PDF-1.4\nb\n"]},
        schema=PARSE_INPUT_SCHEMA,
    )
    out = _exchange(
        client,
        json.dumps({"v": FLIGHT_WIRE_VERSION, "fn": "parse", "columns": None}).encode(),
        blobs,
    )
    assert out.num_rows == 4
    # Independent sources may complete in either order. The shipped filename and
    # each document's page order still survive the shared concurrent pipeline.
    rows = out.to_pylist()
    assert {row["source"] for row in rows} == {"d1.pdf", "d2.pdf"}
    for source in ("d1.pdf", "d2.pdf"):
        assert [row["page_number"] for row in rows if row["source"] == source] == [1, 2]


def test_flight_parse_projection(serve_flight, tmp_path, monkeypatch) -> None:
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()))
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    client = flight.FlightClient(serve_flight(server))
    blobs = pa.table({"name": ["d.pdf"], "data": [b"%PDF-1.4\nx\n"]}, schema=PARSE_INPUT_SCHEMA)
    out = _exchange(
        client,
        json.dumps(
            {
                "v": FLIGHT_WIRE_VERSION,
                "fn": "parse",
                "columns": ["source", "page_number", "content"],
            }
        ).encode(),
        blobs,
    )
    assert out.schema.names == ["source", "page_number", "content"]
    assert out.num_rows == 1


def test_flight_parse_forwards_structural_filters(serve_flight, tmp_path, monkeypatch) -> None:
    """The server half of remote filter pushdown: `_do_parse` reads the wire `filters` and forwards
    them to the document producer as the SAME `(name, op, value)` tuples the local scan pushes."""
    captured: dict[str, Any] = {}
    real = document_producer.iter_document_batches_from_blobs

    def _cap(blobs: Any, **kw: Any) -> Any:
        captured["filters"] = kw.get("filters")
        return real(blobs, **kw)

    monkeypatch.setattr(document_producer, "iter_document_batches_from_blobs", _cap)
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()))
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    client = flight.FlightClient(serve_flight(server))
    blobs = pa.table({"name": ["d.pdf"], "data": [b"%PDF-1.4\nx\n"]}, schema=PARSE_INPUT_SCHEMA)
    cmd = json.dumps(
        {
            "v": FLIGHT_WIRE_VERSION,
            "fn": "parse",
            "columns": None,
            "filters": [["page_number", "<=", 2]],
        }
    ).encode()
    _exchange(client, cmd, blobs)
    # Deserialized back to the producer's tuple form (not the JSON list), forwarded verbatim.
    assert captured["filters"] == [("page_number", "<=", 2)]


def test_remote_read_documents_pushes_page_filter_over_the_wire(
    serve_flight, tmp_path, monkeypatch
) -> None:
    """End-to-end client half: a ``WHERE page_number <= k`` on a REMOTE ``read_documents`` is
    pushed by the client's source provider (``supports_filters_pushdown`` → Inexact), serialized
    into the parse command, and received by the server — closing the remote-vs-local structural
    pushdown parity gap (previously the remote path forwarded no filters). The FilterExec stays, so
    correctness still requires conservative remote pruning (the residual cannot restore
    omitted rows); this asserts the *push* reached the wire."""
    import chowder

    captured: dict[str, Any] = {}
    real = document_producer.iter_document_batches_from_blobs

    def _cap(blobs: Any, **kw: Any) -> Any:
        captured["filters"] = kw.get("filters")
        return real(blobs, **kw)

    monkeypatch.setattr(document_producer, "iter_document_batches_from_blobs", _cap)
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()))
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    loc = serve_flight(server)

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.pdf").write_bytes(b"%PDF-1.4\na\n")

    with chowder.Engine(location=loc) as e:
        e.sql(
            f"SELECT page_number FROM read_documents('{docs}/*.pdf') WHERE page_number <= 2"
        ).to_arrow_table()
    assert captured["filters"] == [("page_number", "<=", 2)]


def test_flight_parse_bad_column_errors_cleanly_and_server_still_serves(
    serve_flight, tmp_path, monkeypatch
):
    """A bad client projection must raise a clean error — not hang — and leave the
    server able to serve the next valid parse. (The projection is now validated BEFORE
    the upload-reader thread starts, so a bad column can't leak a spinning reader thread
    by skipping the stop/drain path.)"""
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()))
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    loc = serve_flight(server)
    blobs = pa.table({"name": ["d.pdf"], "data": [b"%PDF-1.4\nx\n"]}, schema=PARSE_INPUT_SCHEMA)

    bad = json.dumps(
        {"v": FLIGHT_WIRE_VERSION, "fn": "parse", "columns": ["no_such_column"]}
    ).encode()
    with pytest.raises(Exception, match="no_such_column"):
        _exchange(flight.FlightClient(loc), bad, blobs)

    good = json.dumps(
        {"v": FLIGHT_WIRE_VERSION, "fn": "parse", "columns": ["source", "page_number", "content"]}
    ).encode()
    out = _exchange(flight.FlightClient(loc), good, blobs)
    assert out.schema.names == ["source", "page_number", "content"]
    assert out.num_rows == 1  # a real row served — proves recovery, not just a schema-only response


def _parse_server(tmp_path: Any, serve_flight) -> str:
    """A running Flight server (no inference) for a source-parse round-trip; returns its URL."""
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    return serve_flight(server)


def test_engine_remote_read_documents(serve_flight, tmp_path, monkeypatch) -> None:
    """Engine(location=…) reads the glob's bytes locally, ships them, and the server
    parses + streams pages back — the source column carries the client filename."""
    import chowder

    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page(), f.fast_page()))
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    loc = serve_flight(server)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.pdf").write_bytes(b"%PDF-1.4\na\n")
    (docs / "b.pdf").write_bytes(b"%PDF-1.4\nb\n")

    with chowder.Engine(location=loc) as engine:
        assert engine.status()["mode"] == "remote"
        out = engine.sql(
            f"SELECT source, page_number, content FROM read_documents('{docs}/*.pdf')"
        ).to_arrow_table()
    assert out.num_rows == 4
    assert set(out.column("source").to_pylist()) == {str(docs / "a.pdf"), str(docs / "b.pdf")}


@requires_pdf_models
def test_remote_read_documents_streams_a_query_through_one_exchange(serve_flight, tmp_path) -> None:
    """A query's documents stream through ONE parse exchange, parsed by the server's real
    pipeline: rows equal a local parse, and the server's per-document completions let the
    client cache each document, so a repeat query needs no exchange at all."""
    import shutil

    import chowder
    from chowder.engine._flight import ChowderFlightServer

    class CountingServer(ChowderFlightServer):
        def __init__(self, location: str) -> None:
            super().__init__(location)
            self.parse_exchanges = 0

        def do_exchange(self, context: Any, descriptor: Any, reader: Any, writer: Any) -> None:
            if json.loads(bytes(descriptor.command))["fn"] == "parse":
                self.parse_exchanges += 1
            super().do_exchange(context, descriptor, reader, writer)

    data = Path(__file__).resolve().parents[1] / "data"
    docs = tmp_path / "docs"
    docs.mkdir()
    for name in (
        "synthetic-text-one-page.pdf",
        "synthetic-nested-images-one-page.pdf",
        "synthetic-text-one-page.pdf",
    ):
        shutil.copy(data / name, docs / name)
    sql = f"SELECT source, page_number, content FROM read_documents('{docs}/*.pdf')"

    def rows(table: Any) -> list[tuple[str, int, str]]:
        return sorted(
            (Path(r["source"]).name, r["page_number"], r["content"]) for r in table.to_pylist()
        )

    with chowder.Engine(cache_dir=str(tmp_path / "local-cache")) as local:
        expected = rows(local.sql(sql).to_arrow_table())
    server = CountingServer("grpc://127.0.0.1:0")
    loc = serve_flight(server)
    with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client-cache")) as engine:
        assert rows(engine.sql(sql).to_arrow_table()) == expected
        assert server.parse_exchanges == 1  # three documents, one exchange
        repeat = engine.sql(
            f"SELECT source, page_number, content, metadata FROM read_documents('{docs}/*.pdf')"
        ).to_arrow_table()
        assert all(r["metadata"]["cached"] for r in repeat.to_pylist())
        assert server.parse_exchanges == 1  # every document confirmed and cached
    assert len(expected) == 3 and all(content for _, _, content in expected)


def test_remote_runtime_is_dormant_and_byte_absent_from_flight(
    serve_flight, tmp_path, monkeypatch
) -> None:
    """A one-line local→remote switch retains local tuning only for status.

    Inspect every action body and exchange descriptor the server receives.  A deliberately unique
    provider option makes this a byte-level protocol assertion, while selecting a locally
    unavailable provider proves remote Engine construction/parse never resolves that local plan.
    """
    import chowder
    from chowder.engine._flight import ChowderFlightServer

    sentinel = "CHOWDER_LOCAL_RUNTIME_SENTINEL_DO_NOT_SEND"

    class CapturingServer(ChowderFlightServer):
        def __init__(self, location: str) -> None:
            super().__init__(location)
            self.action_bodies: list[bytes] = []
            self.descriptors: list[bytes] = []

        def do_action(self, context: Any, action: Any) -> Any:
            self.action_bodies.append(bytes(action.body))
            return super().do_action(context, action)

        def do_exchange(self, context: Any, descriptor: Any, reader: Any, writer: Any) -> None:
            self.descriptors.append(bytes(descriptor.command))
            super().do_exchange(context, descriptor, reader, writer)

    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()))
    server = CapturingServer("grpc://127.0.0.1:0")
    loc = serve_flight(server)
    document = tmp_path / "one.pdf"
    document.write_bytes(b"%PDF-1.4\ncontent\n")
    runtime = chowder.LocalRuntimeConfig(
        llama_cpp={"parallel": 37, "ctx_size": 65536},
        onnx_runtime={
            "providers": ["CUDAExecutionProvider"],
            "provider_options": {"CUDAExecutionProvider": {"device_id": sentinel}},
        },
        transcription={
            "model": f"/models/{sentinel}.bin",
            "whisper_cpp": {"use_gpu": False, "threads": 23},
        },
    )
    try:
        with chowder.Engine(location=loc, local_runtime=runtime) as engine:
            before = engine.status()
            assert before["local_runtime"]["active"] is False
            assert before["remote_capabilities"] == {"state": "not_negotiated"}
            assert (
                engine.sql(f"SELECT source, content FROM read_documents('{document}')")
                .to_arrow_table()
                .num_rows
                == 1
            )
            after = engine.status()
        assert after["remote_capabilities"]["state"] == "negotiated"
        assert after["remote_capabilities"]["wire_version"] == FLIGHT_WIRE_VERSION

        wire = b"\n".join(server.action_bodies + server.descriptors)
        assert server.action_bodies and server.descriptors
        for forbidden in (
            b"local_runtime",
            b"llama_cpp",
            b"onnx_runtime",
            b"transcription",
            b"whisper_cpp",
            b"parallel",
            b"ctx_size",
            b"use_gpu",
            b"CUDAExecutionProvider",
            sentinel.encode(),
        ):
            assert forbidden not in wire
    finally:
        server.shutdown()


def test_server_capabilities_are_semantic_and_exclude_deployment_state() -> None:
    from chowder.engine._flight import build_flight_server

    upstream = "http://upstream-runtime.example.test:8000"
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(token="server-secret"),
        inference_endpoints={
            "infer:bool": {
                "url": upstream,
                "model": "boolean-model",
                "model_hash": "sha256:model",
                "concurrency": 91,
            }
        },
    )
    try:
        capabilities = server._server_capabilities()
        assert capabilities["wire_version"] == FLIGHT_WIRE_VERSION
        assert capabilities["faces"]["sources"]
        assert capabilities["faces"]["ai"] == ["infer:bool"]
        assert capabilities["limits"]["max_file_bytes"] > 0
        assert "max_file_bytes" not in capabilities
        assert capabilities["models"]["infer:bool"] == {
            "model": "boolean-model",
            "model_hash": "sha256:model",
            "output_identity": "sha256:model",
            "ai_stream_window": 182,  # 91 model slots plus one bounded ready-input window.
        }

        encoded = json.dumps(capabilities, sort_keys=True)
        for forbidden in (
            "server-secret",
            upstream,
            "local_runtime",
            "llama_cpp",
            "onnx_runtime",
            "vllm",
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "gpu_memory_utilization",
            "max_num_seqs",
            "concurrency",
            "replica",
        ):
            assert forbidden not in encoded
    finally:
        server.shutdown()


def test_server_rejects_unknown_inference_endpoint_route() -> None:
    from chowder.engine._flight import build_flight_server

    with pytest.raises(ValueError, match=r"unknown inference endpoint route.*infer:boolean"):
        build_flight_server(
            "grpc://127.0.0.1:0",
            security=SecurityConfig(),
            inference_endpoints={"infer:boolean": {"url": "http://unused"}},
        )


def test_advertised_empty_ai_faces_fail_before_exchange(serve_flight, tmp_path) -> None:
    import chowder

    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
    )
    loc = serve_flight(server)
    try:
        with chowder.Engine(location=loc, progress=False) as engine:
            with pytest.raises(Exception, match="no advertised inference support for AI route"):
                engine.sql("SELECT infer('document', 'question?', BOOL)").to_arrow_table()
            status = engine.status()["remote_capabilities"]
        assert status["state"] == "negotiated"
        assert status["faces"]["ai"] == []
        assert server.exchange_counts.get("infer", 0) == 0
    finally:
        server.shutdown()


def test_advertised_missing_source_face_fails_before_upload(
    serve_flight, tmp_path, monkeypatch
) -> None:
    import chowder
    from chowder.engine._flight import ChowderFlightServer

    class NoDocumentServer(ChowderFlightServer):
        def _server_capabilities(self) -> dict[str, Any]:
            capabilities = super()._server_capabilities()
            capabilities["faces"]["sources"] = ["image"]
            return capabilities

    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()))
    server = NoDocumentServer("grpc://127.0.0.1:0")
    loc = serve_flight(server)
    document = tmp_path / "one.pdf"
    document.write_bytes(b"%PDF-1.4\ncontent\n")
    try:
        with (
            chowder.Engine(location=loc) as engine,
            pytest.raises(
                Exception,
                match=r"document result contract is incompatible.*No document was uploaded",
            ),
        ):
            engine.sql(f"SELECT * FROM read_documents('{document}')").to_arrow_table()
        assert server.exchange_counts.get("parse", 0) == 0
    finally:
        server.shutdown()


def test_engine_remote_count_star_uses_client_side_probe(
    serve_flight, tmp_path, monkeypatch
) -> None:
    """``count(*)`` over a REMOTE engine is answered by the CLIENT-side page-tree probe —
    sources are client-read, so ``CountStarProbeRule`` sees the same provider — with no upload
    and no parse anywhere (client and server share this process, and the parse seam explodes)."""
    import chowder

    from tests.engine.test_engine_df import _PDF_10P, _page_count

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("remote count(*) shipped + parsed instead of using the client probe")

    monkeypatch.setattr(document_producer, "_run_documents", _boom)
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    loc = serve_flight(server)
    docs = tmp_path / "docs"
    docs.mkdir()
    shutil.copy(_PDF_10P, docs / "a.pdf")

    with chowder.Engine(location=loc) as engine:
        assert engine.status()["mode"] == "remote"
        n = (
            engine.sql(f"SELECT count(*) AS n FROM read_documents('{docs}/*.pdf')")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
    assert n == _page_count(_PDF_10P) > 0


def test_engine_remote_read_images(serve_flight, tmp_path) -> None:
    """A remote engine reads `read_images` on the client, exactly as a local one: the same rows,
    and the server never receives a source (its only parsed kind is documents)."""
    import chowder
    from PIL import Image

    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    loc = serve_flight(server)
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    for i, w in enumerate((10, 20, 30)):
        Image.new("RGB", (w, 12)).save(imgs / f"i{i}.png")
    sql = (
        f"SELECT source, width, height, size_bytes FROM read_images('{imgs}/*.png') ORDER BY width"
    )
    with chowder.Engine(location=loc) as engine:
        remote = engine.sql(sql).to_arrow_table()
        count = engine.sql(
            f"SELECT count(*) AS n FROM read_images('{imgs}/*.png')"
        ).to_arrow_table()
        limited = engine.sql(
            f"SELECT source FROM read_images('{imgs}/*.png') LIMIT 2"
        ).to_arrow_table()
    with chowder.Engine() as engine:
        local = engine.sql(sql).to_arrow_table()
    assert remote.column("width").to_pylist() == [10, 20, 30]
    assert remote.column("source")[0].as_py() == str(imgs / "i0.png")
    assert remote.equals(local), "offload must not change which images are read or how"
    assert count.column("n").to_pylist() == [3] and limited.num_rows == 2
    assert server.exchange_counts.get("parse", 0) == 0


def test_server_parse_serves_documents_only(serve_flight, tmp_path, monkeypatch) -> None:
    """Images and text are read by clients, so a server parses only documents from blobs."""
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()))
    loc = _parse_server(tmp_path, serve_flight)
    for kind in ("image", "text"):
        cmd = json.dumps(
            {"v": FLIGHT_WIRE_VERSION, "fn": "parse", "kind": kind, "columns": ["source"]}
        ).encode()
        blob = pa.table({"name": ["a"], "data": [b"x"]}, schema=PARSE_INPUT_SCHEMA)
        with pytest.raises(Exception, match=f"source kind '{kind}' is not supported"):
            _exchange(flight.FlightClient(loc), cmd, blob)


def test_engine_remote_read_text(serve_flight, tmp_path) -> None:
    """A Flight-configured engine still reads text through its client-side native file table;
    a non-AI ``WHERE`` filters correctly above that scan."""
    import chowder

    loc = _parse_server(tmp_path, serve_flight)
    d = tmp_path / "logs"
    d.mkdir()
    (d / "a.txt").write_text("one\ntwo\n")
    (d / "b.txt").write_text("three\n")
    with chowder.Engine(location=loc) as engine:
        out = engine.sql(
            f"SELECT content FROM read_text('{d}/*.txt') WHERE content LIKE 't%' ORDER BY content"
        ).to_arrow_table()
    assert out.column("content").to_pylist() == ["three", "two"]


def test_engine_remote_read_videos_threads_window_s(serve_flight, tmp_path) -> None:
    """A remote `read_videos('glob', window_s)` over Flight: proves the `window_s` TVF arg crosses
    the wire (threaded onto the source-backed media exchange command). A 5 s clip at `window_s=1`
    yields 5 window rows;
    if `window_s` were dropped (default 5), it'd yield 1 — so the count is the proof."""
    import chowder

    from tests._media_fixtures import write_video

    d = tmp_path / "vids"
    d.mkdir()
    p = d / "clip.mp4"
    write_video(p, seconds=5, src_fps=5, width=32, height=24)

    loc = _parse_server(tmp_path, serve_flight)
    with chowder.Engine(location=loc) as engine:
        out = engine.sql(f"SELECT window_number FROM read_videos('{p}', 1)").to_arrow_table()
    assert out.num_rows == 5  # window_s=1 crossed the wire (default 5 → 1 row)


def test_engine_remote_location_drives_ai_over_flight(serve_flight, tmp_path) -> None:
    """The reconciled config surface: ONE ``chowder.serve()`` endpoint via ``Engine(location=...)``
    drives AI inference over Arrow Flight ``DoExchange`` — superseding the retired advertised-URL
    HTTP path (where the client hit the server's llama-server directly). The AI-aware planner stays
    CLIENT-side (the native ``AiProjectExec`` still forms — the moat), but the calls ship to the
    server, which runs them against its OWN llama-server. Proven: the plan uses the native operator;
    the verdict comes from the server's model; the SERVER (not the client) hit the mock."""
    import chowder

    mock = MockInference(keyword="firm")  # the SERVER's llama-server (the client never touches it)
    mock.start()
    server = build_flight_server(
        # Anonymous loopback (auth is covered by test_engine_remote_ai_over_flight_authenticated).
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={
            "infer:bool": {"url": mock.url, "model": "remote-boolean", "model_hash": "rh"}
        },
    )
    loc = serve_flight(server)
    try:
        with chowder.Engine(location=loc) as engine:
            res = engine.sql(
                "SELECT infer('a firm', 'q?', BOOL) AS x, infer('nope', 'q?', BOOL) AS y"
            )
            assert "AiProjectExec" in res.explain()
            out = res.to_arrow_table()
        assert _outputs(out.column("x")) == [True]
        assert _outputs(out.column("y")) == [False]
        assert mock.requests == 2
    finally:
        mock.stop()


def test_engine_remote_structured_confidence_over_flight(serve_flight, tmp_path) -> None:
    """Flight carries compact confidence JSON, not the provider's raw token stream."""
    import chowder

    mock = _StubBackedServer()
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={
            "infer": {
                "url": mock.url,
                "model": "remote-structured",
                "model_hash": "structured-hash",
            }
        },
    )
    loc = serve_flight(server)
    try:
        with chowder.Engine(location=loc) as engine:
            out = engine.sql(
                "SELECT infer('document', 'q?', "
                "STRUCT<label VARCHAR, nested STRUCT<score FLOAT>, tags ARRAY<VARCHAR>>) AS x"
            ).to_arrow_table()

        [env] = out.column("x").to_pylist()
        assert env["output"] == {"label": "x", "nested": {"score": 0.0}, "tags": ["x"]}
        scores = [
            env["confidence"]["label"],
            env["confidence"]["nested"]["score"],
            env["confidence"]["tags"][0],
        ]
        assert all(0.0 < score <= 1.0 for score in scores)
        assert len(set(scores)) == len(scores)
        assert env["error"] is None
        assert mock.constrained_calls == 1
        assert server.exchange_counts["infer"] == 1
    finally:
        mock.stop()


def test_remote_boolean_missing_logprobs_is_diagnostic_and_not_cached(
    serve_flight, tmp_path, monkeypatch
) -> None:
    """A provider confidence failure crosses Flight without invalidating the verdict or poisoning
    the client's persistent results cache."""
    import chowder

    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "results"))
    mock = MockInference(keyword="", logprob=None)  # always True, deliberately omits logprobs
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={
            "infer:bool": {
                "url": mock.url,
                "model": "remote-boolean",
                "model_hash": "missing-logprobs-hash",
            }
        },
    )
    loc = serve_flight(server)
    try:
        with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client-cache")) as engine:
            sql = "SELECT infer('document', 'q?', BOOL) AS x"
            first = engine.sql(sql).to_arrow_table().column("x").to_pylist()[0]
            second = engine.sql(sql).to_arrow_table().column("x").to_pylist()[0]

        for env in (first, second):
            assert env["output"] is True
            assert env["confidence"] is None
            assert "confidence unavailable" in env["error"].lower()
            assert "logprob" in env["error"].lower()
        assert mock.requests == 2, "confidence failures must miss the persistent cache"
    finally:
        mock.stop()


@pytest.mark.parametrize(
    "query,expected",
    [
        ("SELECT infer('a firm', 'q?', BOOL)['output'] AS x", [True]),
        ("SELECT 'ok' AS x WHERE infer('a firm', 'q?', BOOL)['output']", ["ok"]),
    ],
)
@pytest.mark.parametrize("legacy", [False, True])
def test_unavailable_ai_discovery_is_execution_local_and_can_recover(
    serve_flight, tmp_path, monkeypatch, query, expected, legacy
):
    """Unknown metadata must settle setup, not recursively re-enter its boundary."""
    import chowder

    # The server's own Unavailable is its answer, raised at once (never waited for); the
    # bound only keeps a regression from waiting long.
    monkeypatch.setenv("CHOWDER_FLIGHT_READY_TIMEOUT_S", "1")
    mock = MockInference(keyword="firm")
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer:bool": {"url": mock.url}},
    )
    original = server._server_capabilities
    attempts = []
    unavailable = True

    def discover():
        attempts.append(unavailable)
        if legacy:
            raise NotImplementedError("legacy peer has no capabilities action")
        if unavailable:
            raise flight.FlightUnavailableError("discovery temporarily unavailable")
        return original()

    monkeypatch.setattr(server, "_server_capabilities", discover)
    loc = serve_flight(server)
    try:
        with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client")) as engine:
            with pytest.raises(chowder.SQLError) as refused:
                engine.sql(query).to_arrow_table()
            if legacy:
                assert "current bounded duplex streaming contract" in str(refused.value)
            else:
                # The server's own Unavailable is its refusal: raised at once, typed.
                assert str(refused.value) == "discovery temporarily unavailable"
                assert refused.value.status == "UNAVAILABLE"
            assert server.exchange_counts.get("infer", 0) == 0
            unavailable = False
            if legacy:
                for _ in range(2):
                    with pytest.raises(
                        Exception, match="current bounded duplex streaming contract"
                    ):
                        engine.sql(query).to_arrow_table()
                assert attempts == [True], "incompatible discovery must be shared across queries"
                assert server.exchange_counts.get("infer", 0) == 0
                return
            assert engine.sql(query).to_arrow_table()["x"].to_pylist() == expected
            settled = len(attempts)
            assert engine.sql(query).to_arrow_table()["x"].to_pylist() == expected
            assert len(attempts) == settled
        assert True in attempts and False in attempts
    finally:
        mock.stop()


class _Refused:
    """The requests a front end has refused so far (``len``), read live from the server."""

    def __init__(self, native):
        self._native = native

    def __len__(self):
        return self._native.front_end_refused


def _starting_server(serve_flight, monkeypatch):
    """A Flight server whose front end keeps answering HTTP 503, like a deployment whose server
    is still starting; returns its location and the requests refused so far. (A server's own
    Unavailable is its answer, not "starting", and is never waited for.)"""
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    location = serve_flight(server)
    server._native_server.front_end_refusals(1_000_000)
    return location, _Refused(server._native_server)


def test_one_query_waits_for_a_starting_server_once(serve_flight, tmp_path, monkeypatch):
    import chowder

    monkeypatch.setenv("CHOWDER_FLIGHT_READY_TIMEOUT_S", "2")
    loc, _requests = _starting_server(serve_flight, monkeypatch)
    docs = pa.table({"doc": ["a firm", "a shop"]})  # noqa: F841 - SQL captures docs
    with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client")) as engine:
        started = time.monotonic()
        with pytest.raises(chowder.SQLExecutionError, match="timed out waiting"):
            engine.sql(
                "SELECT infer(doc, 'a?', BOOL)['output'] AS a, "
                "infer(doc, 'b?', BOOL)['output'] AS b, "
                "infer(doc, 'c?', BOOL)['output'] AS c FROM docs"
            ).to_arrow_table()
        # Three expressions share one readiness budget (2 s, partly spent while connecting),
        # not one each; and the starting server was waited for, not refused at once.
        assert 1 <= time.monotonic() - started < 3.5


@pytest.mark.parametrize("stop", ["interrupt", "close"])
def test_stopping_a_query_ends_its_wait_for_a_starting_server(
    serve_flight, tmp_path, monkeypatch, stop
):
    import chowder

    monkeypatch.setenv("CHOWDER_FLIGHT_READY_TIMEOUT_S", "30")
    loc, requests = _starting_server(serve_flight, monkeypatch)
    engine = chowder.Engine(location=loc, cache_dir=str(tmp_path / "client"))
    failures = []

    def run():
        docs = pa.table({"doc": ["a firm"]})  # noqa: F841 - SQL captures docs
        try:
            engine.sql("SELECT infer(doc, 'a?', BOOL)['output'] AS a FROM docs").to_arrow_table()
        except Exception as error:
            failures.append(error)

    query = threading.Thread(target=run)
    query.start()
    deadline = time.monotonic() + 10
    while not requests and time.monotonic() < deadline:
        time.sleep(0.05)
    assert requests, "the query never reached the starting server"
    if stop == "interrupt":
        engine.interrupt()
    else:
        engine.close()
    query.join(timeout=10)
    assert not query.is_alive() and failures
    # No readiness request is sent after the stop.
    settled = len(requests)
    time.sleep(2)
    assert len(requests) == settled
    if stop == "interrupt":
        engine.close()


def test_engine_remote_ai_over_flight_authenticated(serve_flight, tmp_path, monkeypatch) -> None:
    """auth on the Rust Flight AI client: a token-secured ``chowder.serve()`` accepts the
    ``chowder-account-key`` header the client bakes in from ``Engine(location=…, token=…)``, so one
    location+token drives every face. A matching key round-trips (with or without a front-door
    credential after the first ``.``); a missing token is rejected Unauthenticated (never
    silently); the ``CHOWDER_API_TOKEN`` env var authenticates with no ``token=`` kwarg.
    """
    import chowder

    # Isolate from any ambient CHOWDER_API_TOKEN so the no-token engine is genuinely anonymous.
    monkeypatch.delenv("CHOWDER_API_TOKEN", raising=False)
    mock = MockInference(keyword="firm")
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(token="sk-secret"),
        inference_endpoints={"infer:bool": {"url": mock.url}},
    )
    loc = serve_flight(server)
    try:
        # Matching token → the AI DoExchange authenticates, the operator runs, the verdict is right.
        with chowder.Engine(location=loc, token="sk-secret") as engine:
            out = engine.sql("SELECT infer('a firm', 'q?', BOOL)['output'] AS x").to_arrow_table()
        assert out.column("x").to_pylist() == [True]
        assert mock.requests == 1

        # A front-door credential rides `authorization` for a proxy; this server reads only the key.
        with chowder.Engine(location=loc, token="sk-secret.front.door") as engine:
            out = engine.sql("SELECT infer('a firm', 'q?', BOOL)['output'] AS x").to_arrow_table()
        assert out.column("x").to_pylist() == [True]

        # A wrong account key is refused even with a front-door credential.
        with (
            chowder.Engine(location=loc, token="sk-wrong.sk-secret") as engine,
            pytest.raises(Exception, match=r"[Uu]nauthenticated|invalid credentials"),
        ):
            engine.sql("SELECT infer('a firm', 'q?', BOOL)['output'] AS x").to_arrow_table()

        # No token → the server rejects the AI DoExchange; the error surfaces hard (no silent skip).
        with (
            chowder.Engine(location=loc) as engine,
            pytest.raises(Exception, match=r"[Uu]nauthenticated|invalid credentials"),
        ):
            engine.sql("SELECT infer('a firm', 'q?', BOOL)['output'] AS x").to_arrow_table()

        # Env fallback: CHOWDER_API_TOKEN authenticates with no token= kwarg (client contract).
        monkeypatch.setenv("CHOWDER_API_TOKEN", "sk-secret")
        with chowder.Engine(location=loc) as engine:
            out = engine.sql("SELECT infer('a firm', 'q?', BOOL)['output'] AS x").to_arrow_table()
        assert out.column("x").to_pylist() == [True]
    finally:
        mock.stop()


def test_engine_remote_systemic_ai_failure_fails_loud_in_both_positions(
    serve_flight, tmp_path
) -> None:
    """A remote server that can't run AI (no inference backend) → BOTH surface the SYSTEMIC
    failure LOUDLY (a hard transport error), never a silent wrong answer:

    * SELECT projection (``AiProjectExec``) propagates the batch error → the query raises.
    * WHERE conveyor (``AiFilterExec``) ALSO fails loud on a systemic transport/auth error (a
      whole-endpoint outage): it raises rather than isolating every row to a non-match and returning
      0 rows. Only a genuine PER-ROW model failure — which rides the ENVELOPE (null output + error
      field), never a hard error — is isolated. A dead/misauthed endpoint must not masquerade as
      "nothing matched" (the silent-wrong-answer this asserts against).

    Read paths are unaffected (``test_engine_remote_read_documents``)."""
    import chowder
    from chowder._native import PyGenProvider

    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig()
    )  # no inference_endpoints → the server's AI faces raise FlightServerError
    loc = serve_flight(server)
    rows = pa.table({"content": ["a firm", "nope"], "page": [0, 1]})

    def factory(hints) -> Any:
        cols = hints.columns
        for b in rows.to_batches():
            yield b if cols is None else b.select(cols)

    err = r"infer inference endpoint|no .*inference|FlightServerError|Flight"
    with chowder.Engine(location=loc) as engine:
        engine._session.register_table("docs", PyGenProvider(rows.schema, factory))
        with pytest.raises(Exception, match=err):
            engine.sql("SELECT infer('a firm', 'q?', BOOL)['output'] AS x").to_arrow_table()
        with pytest.raises(Exception, match=err):
            engine.sql(
                "SELECT page FROM docs WHERE infer(content, 'q?', BOOL)['output']"
            ).to_arrow_table()


def test_engine_remote_full_query(serve_flight, tmp_path, monkeypatch) -> None:
    """The headline DX over a remote server: read_documents (remote parse) + infer-in-WHERE +
    LIMIT, all client-planned — the operator short-circuits client-side and infers against the
    advertised endpoint."""
    import chowder

    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page(), f.fast_page()))
    mock = MockInference(keyword="")  # empty keyword ⇒ matches every document (always True)
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer:bool": {"url": mock.url}},
    )
    loc = serve_flight(server)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.pdf").write_bytes(b"%PDF-1.4\na\n")
    (docs / "b.pdf").write_bytes(b"%PDF-1.4\nb\n")
    try:
        with chowder.Engine(location=loc) as engine:
            out = engine.sql(
                f"SELECT source, page_number FROM read_documents('{docs}/*.pdf') "
                "WHERE infer(content, 'q?', BOOL)['output'] LIMIT 3"
            ).to_arrow_table()
        assert out.num_rows == 3  # always-true filter, LIMIT 3 of the 4 pages
    finally:
        mock.stop()


def test_engine_remote_parse_short_circuits(serve_flight, tmp_path, monkeypatch) -> None:
    """The remote parse short-circuits under a ``LIMIT``: the lazy interleaved exchange stops
    shipping + parsing shortly past the LIMIT instead of draining the whole upload. A slow per-doc
    stub gives the client time to cancel; we assert the server parsed far fewer than the 60 docs."""
    import time

    import chowder

    parsed = {"n": 0}

    def _slow(units: Iterator[WorkUnit[bytes]], **_kw: object) -> Iterator[object]:
        for unit in units:
            parsed["n"] += 1
            time.sleep(0.03)  # realistic per-doc parse cost so the cancel can win the race
            yield WorkUnit(
                payload=f.envelope(f.fast_page()).replace(doc_id=unit.unit_id),
                parent_id=unit.unit_id,
            )
            del unit

    monkeypatch.setattr(document_producer, "_run_documents", _slow)
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    loc = serve_flight(server)
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(60):
        (docs / f"d{i:02d}.pdf").write_bytes(b"%PDF-1.4\n" + str(i).encode() + b"\n")

    with chowder.Engine(location=loc) as engine:
        out = engine.sql(
            f"SELECT source, content FROM read_documents('{docs}/*.pdf') LIMIT 1"
        ).to_arrow_table()
    assert out.num_rows == 1
    assert parsed["n"] < 60, f"remote parse should short-circuit well under 60, got {parsed['n']}"


def test_engine_interrupt_cancels_remote_parse_and_both_sides_reuse(
    serve_flight, tmp_path, monkeypatch
) -> None:
    """The client-owned query token drops Flight; the server inherits that call's cancellation
    context into its parse pipeline. Neither the client Engine nor the server is poisoned."""
    import time

    import chowder
    from chowder._cancel import is_cancelled

    entered = threading.Event()
    server_stopped = threading.Event()
    runs = 0

    def _cancellable(units: Iterator[WorkUnit[bytes]], **_kw: object) -> Iterator[object]:
        nonlocal runs
        runs += 1
        for unit in units:
            if runs == 1:
                entered.set()
                while not is_cancelled():
                    time.sleep(0.01)
                server_stopped.set()
                return
            yield WorkUnit(
                payload=f.envelope(f.fast_page()).replace(doc_id=unit.unit_id),
                parent_id=unit.unit_id,
            )
            del unit

    monkeypatch.setattr(document_producer, "_run_documents", _cancellable)
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    loc = serve_flight(server)
    document = tmp_path / "one.pdf"
    document.write_bytes(b"%PDF-1.4\ncontent\n")

    with chowder.Engine(location=loc, progress=False) as engine:
        result = engine.sql(f"SELECT source, content FROM read_documents('{document}')")
        raised: list[BaseException] = []

        def _drain() -> None:
            try:
                result.to_arrow_table()
            except BaseException as error:
                raised.append(error)

        worker = threading.Thread(target=_drain, name="remote-query-drain")
        worker.start()
        assert entered.wait(3)
        engine.interrupt()
        worker.join(3)

        assert not worker.is_alive()
        assert len(raised) == 1 and isinstance(raised[0], chowder.QueryCancelledError)
        assert server_stopped.wait(3), "the Flight server's parse pipeline observed disconnect"
        again = engine.sql(
            f"SELECT source, content FROM read_documents('{document}')"
        ).to_arrow_table()
        assert again.num_rows == 1


def test_engine_remote_limit_pushdown_bounds_server_parse(
    serve_flight, tmp_path, monkeypatch
) -> None:
    """Page-grain remote pushdown: a pushed-down ``LIMIT k`` rides the parse ``DoExchange``
    command, so the SERVER bounds its parse to a static k-page budget (claimed by its REAL
    budget-aware ``DecomposeStage``) — the over-the-wire analog of the local static budget. Ships a
    real 10-page PDF and asserts the server explodes exactly 2 pages under ``LIMIT 2``."""
    import chowder

    from tests.engine.test_engine_df import _PDF_10P, _mini_parse_pipeline, _page_count

    exploded: dict[str, int] = {}
    monkeypatch.setattr(
        document_producer, "get_pipeline", lambda **_kw: _mini_parse_pipeline(exploded)
    )
    n_pages = _page_count(_PDF_10P)
    assert n_pages > 2  # the fixture must exceed the LIMIT for this to prove anything

    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    loc = serve_flight(server)
    with chowder.Engine(location=loc) as engine:
        out = engine.sql(
            f"SELECT page_number, incomplete FROM read_documents('{_PDF_10P}') LIMIT 2"
        ).to_arrow_table()
    assert out.num_rows == 2
    assert out.column("incomplete").to_pylist() == [True, True]
    assert sum(exploded.values()) == 2, (
        f"remote LIMIT 2 exploded {sum(exploded.values())} server-side pages — the wire-carried "
        "budget must bound the SERVER parse to 2 (page-grain remote pushdown, not whole-doc)"
    )


def test_engine_remote_inference_short_circuits(serve_flight, tmp_path, monkeypatch) -> None:
    """Over the network, ``WHERE infer(..., BOOL) LIMIT 1`` runs the model on ~only the rows
    the LIMIT needs — the AI-aware operator short-circuits CLIENT-side, so the advertised endpoint
    sees ~1 inference, not 20."""
    import chowder

    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()))
    mock = MockInference(keyword="")
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer:bool": {"url": mock.url}},
    )
    loc = serve_flight(server)
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(20):
        (docs / f"d{i:02d}.pdf").write_bytes(b"%PDF-1.4\n" + str(i).encode() + b"\n")
    try:
        with chowder.Engine(location=loc) as engine:
            out = engine.sql(
                f"SELECT source FROM read_documents('{docs}/*.pdf') "
                "WHERE infer(content, 'q', BOOL)['output'] LIMIT 1"
            ).to_arrow_table()
        assert out.num_rows == 1
        assert mock.requests <= 3, (
            f"remote inference should short-circuit to ~1, got {mock.requests}"
        )
    finally:
        mock.stop()


def test_engine_remote_where_conveyor_over_flight(serve_flight, tmp_path) -> None:
    """Remote Boolean infer still uses client-side AiFilterExec and continuous bounded admission.
    A shared duplex Flight exchange multiplexes rows under negotiated result credits and
    server capacity. This fixture checks the local plan and remote end-to-end results."""
    import chowder
    from chowder._native import PyGenProvider

    mock = MockInference(keyword="")  # empty keyword ⇒ every document matches (always True)
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer:bool": {"url": mock.url}},
    )
    loc = serve_flight(server)

    n = 48
    rows = pa.table({"content": [f"doc{i}" for i in range(n)], "page": list(range(n))})

    def factory(hints) -> Any:
        cols = hints.columns
        for b in rows.to_batches():
            yield b if cols is None else b.select(cols)

    try:
        with chowder.Engine(location=loc) as engine:
            # local in-memory scan, REMOTE infer — AiFilterExec ships batches over Flight.
            engine._session.register_table("docs", PyGenProvider(rows.schema, factory))
            res = engine.sql("SELECT page FROM docs WHERE infer(content, 'q?', BOOL)['output']")
            assert "AiFilterExec" in res.explain()
            out = res.to_arrow_table()

        assert out.num_rows == n
        assert len(mock.at_start) == n
    finally:
        mock.stop()


def test_engine_remote_where_ships_one_exchange_per_batch(serve_flight, tmp_path) -> None:
    """Remote Boolean infer over one input batch of N rows
    opens exactly ONE infer ``DoExchange`` — the client ships the whole batch and the SERVER owns
    concurrency, NOT one exchange per row. The reference server counts exchanges; a per-row
    regression would show N. This guards batch streaming; see hybrid-flight-execution.md,
    "Shared semantics"."""
    import chowder
    from chowder._native import PyGenProvider

    mock = MockInference(keyword="")  # always True → all N match, no LIMIT so no short-circuit
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer:bool": {"url": mock.url}},
    )
    loc = serve_flight(server)

    n = 8
    # One source batch and one exchange establish stream reuse, not atomic whole-batch shipment.
    batch = pa.record_batch({"content": [f"doc{i}" for i in range(n)], "page": list(range(n))})

    def factory(hints) -> Any:
        cols = hints.columns
        yield batch if cols is None else batch.select(cols)

    try:
        with chowder.Engine(location=loc) as engine:
            engine._session.register_table("docs", PyGenProvider(batch.schema, factory))
            out = engine.sql(
                "SELECT page FROM docs WHERE infer(content, 'q?', BOOL)['output']"
            ).to_arrow_table()
        assert out.num_rows == n
        assert server.exchange_counts.get("infer") == 1, (
            f"batch streaming must open ONE exchange for the {n}-row batch, got "
            f"{server.exchange_counts.get('infer')} (per-row transport regression?)"
        )
    finally:
        mock.stop()


def test_engine_remote_select_ships_one_exchange_per_batch(serve_flight, tmp_path) -> None:
    """A remote variable Boolean projection opens one infer DoExchange across this input batch.
    AiProjectExec uses its continuous scheduler for remote targets too; the shared duplex
    stream carries bounded row work under negotiated capacity. See hybrid-flight-execution.md."""
    import chowder
    from chowder._native import PyGenProvider

    mock = MockInference(keyword="")
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer:bool": {"url": mock.url}},
    )
    loc = serve_flight(server)

    n = 8
    batch = pa.record_batch({"content": [f"doc{i}" for i in range(n)], "page": list(range(n))})

    def factory(hints) -> Any:
        cols = hints.columns
        yield batch if cols is None else batch.select(cols)

    try:
        with chowder.Engine(location=loc) as engine:
            engine._session.register_table("docs", PyGenProvider(batch.schema, factory))
            out = engine.sql(
                "SELECT page, infer(content, 'q?', BOOL)['output'] AS matched FROM docs"
            ).to_arrow_table()
        assert out.num_rows == n
        assert out.column("matched").to_pylist() == [True] * n
        assert server.exchange_counts.get("infer") == 1, (
            f"projection batch streaming must open ONE exchange for the {n}-row batch, got "
            f"{server.exchange_counts.get('infer')} (per-row transport regression?)"
        )
    finally:
        mock.stop()


def test_engine_remote_dedups_identical_rows_before_shipping(serve_flight, tmp_path) -> None:
    """Step 3c: identical input rows are DEDUPED before shipping, so the server infers each DISTINCT
    input once. Boolean infer over content = [a, a, b, a] ships 2 distinct rows →
    the endpoint runs 2 inferences, not 4 — while the 4-row output still aligns 1:1 in input order.
    (The same dedup collapses a constant column to a single inference — the local const-path's win,
    now on the wire.) Still ONE exchange: dedup rides inside the single batch-streamed exchange."""
    import chowder
    from chowder._native import PyGenProvider

    mock = MockInference(keyword="")  # always True → matched is all True regardless of dedup
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer:bool": {"url": mock.url}},
    )
    loc = serve_flight(server)

    content = ["a", "a", "b", "a"]  # 2 DISTINCT (question is a constant literal)
    batch = pa.record_batch({"content": content, "page": list(range(len(content)))})

    def factory(hints) -> Any:
        cols = hints.columns
        yield batch if cols is None else batch.select(cols)

    try:
        with chowder.Engine(location=loc) as engine:
            engine._session.register_table("docs", PyGenProvider(batch.schema, factory))
            out = engine.sql(
                "SELECT content, infer(content, 'q?', BOOL)['output'] AS m FROM docs"
            ).to_arrow_table()
        assert out.num_rows == 4
        assert out.column("content").to_pylist() == content
        assert out.column("m").to_pylist() == [True, True, True, True]
        assert mock.requests == 2, (
            f"dedup must ship the 2 DISTINCT inputs, so the endpoint runs 2 inferences, "
            f"got {mock.requests}"
        )
        assert server.exchange_counts.get("infer") == 1
    finally:
        mock.stop()


def test_engine_remote_constant_column_inferred_once_across_batches(serve_flight, tmp_path) -> None:
    """A CONSTANT AI call in a remote SELECT is inferred ONCE for the WHOLE query, like the local
    scheduler's const_result cache — NOT once per input batch. A constant Boolean infer over
    3 input batches runs exactly ONE inference; without the cross-batch const cache it would run 3
    (one per batch). Batches are ≥ the coalesce target so they reach the operator as 3 distinct
    batches (the whole point being cross-BATCH caching)."""
    import chowder
    from chowder._native import PyGenProvider

    mock = MockInference(keyword="")
    mock.start()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"infer:bool": {"url": mock.url}},
    )
    loc = serve_flight(server)

    n_per, n_batches = 8200, 3  # > 8192 so CoalesceBatches passes each through unmerged
    batch = pa.record_batch({"page": list(range(n_per))})

    def factory(hints) -> Any:
        cols = hints.columns
        for _ in range(n_batches):
            yield batch if cols is None else batch.select(cols)

    try:
        with chowder.Engine(location=loc) as engine:
            engine._session.register_table("docs", PyGenProvider(batch.schema, factory))
            out = engine.sql(
                "SELECT page, infer('fixed doc', 'q?', BOOL)['output'] AS m FROM docs"
            ).to_arrow_table()
        # Three 8200-row fixture batches exercise stream reuse while the constant is inferred
        # once through one exchange; total row count alone does not prove physical batch count.
        assert out.num_rows == n_per * n_batches
        assert out.column("m").to_pylist() == [True] * (n_per * n_batches)
        assert mock.requests == 1, (
            f"a CONSTANT call must be inferred ONCE across all {n_batches} batches, "
            f"got {mock.requests} (cross-batch const cache regressed?)"
        )
        assert server.exchange_counts.get("infer") == 1
    finally:
        mock.stop()


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl for a self-signed cert")
def test_flight_tls_roundtrip(serve_flight, tmp_path, monkeypatch) -> None:
    """A grpc+tls:// server (self-signed cert + bearer token): the REAL Rust Flight client trusts
    the cert via CHOWDER_FLIGHT_TLS_ROOT, authenticates with the token, and runs infer over TLS.
    This covers the native client's TLS handshake with a pinned trust root and bearer."""
    import chowder

    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    # Use a self-signed leaf with IP SAN and CA:FALSE. rustls rejects CA:TRUE
    # certificates as server leaves even if OpenSSL accepts them.
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-keyout", str(key), "-out", str(cert),
         "-days", "1", "-nodes", "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1",
         "-addext", "basicConstraints=critical,CA:FALSE"],
        check=True,
        capture_output=True,
    )  # fmt: skip
    mock = MockInference(keyword="firm")
    mock.start()
    sec = SecurityConfig(token="sk-tls", tls_cert_path=str(cert), tls_key_path=str(key))
    server = build_flight_server(
        "grpc+tls://127.0.0.1:0",
        security=sec,
        inference_endpoints={"infer:bool": {"url": mock.url}},
    )
    loc = f"grpc+tls://127.0.0.1:{server.port}"
    serve_flight(server)
    # The Rust client trusts the self-signed cert via CHOWDER_FLIGHT_TLS_ROOT (a PEM path).
    monkeypatch.setenv("CHOWDER_FLIGHT_TLS_ROOT", str(cert))
    try:
        with chowder.Engine(location=loc, token="sk-tls") as engine:
            out = engine.sql("SELECT infer('a firm', 'q?', BOOL)['output'] AS x").to_arrow_table()
        assert out.column("x")[0].as_py() is True
    finally:
        mock.stop()


def test_flight_malformed_upload_fails_exchange_loudly(serve_flight, tmp_path, monkeypatch) -> None:
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()))
    loc = _parse_server(tmp_path, serve_flight)
    cmd = json.dumps(
        {"v": FLIGHT_WIRE_VERSION, "fn": "parse", "kind": "document", "columns": ["source"]}
    ).encode()

    # Wrong schema must fail rather than produce an empty successful result.
    bad = pa.table({"name": ["a.pdf"], "payload": [b"%PDF-1.4\nx\n"]})
    with pytest.raises(Exception, match=r"parse.*schema"):
        _exchange(flight.FlightClient(loc), cmd, bad)

    # A conforming upload on the SAME server still parses — the failure was isolated.
    good = pa.table({"name": ["a.pdf"], "data": [b"%PDF-1.4\nx\n"]}, schema=PARSE_INPUT_SCHEMA)
    out = _exchange(flight.FlightClient(loc), cmd, good)
    assert out.num_rows == 1 and out.schema.names == ["source"]


@pytest.mark.parametrize("version", [FLIGHT_WIRE_VERSION - 1, FLIGHT_WIRE_VERSION + 1])
def test_wire_version_is_mandatory_and_mismatch_rejected(
    serve_flight, tmp_path, monkeypatch, version
) -> None:
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()))
    loc = _parse_server(tmp_path, serve_flight)
    blobs = pa.table({"name": ["d.pdf"], "data": [b"%PDF-1.4\nx\n"]}, schema=PARSE_INPUT_SCHEMA)

    future = json.dumps(
        {"v": version, "fn": "parse", "kind": "document", "columns": ["source"]}
    ).encode()
    with pytest.raises(Exception, match="unsupported wire-contract version"):
        _exchange(flight.FlightClient(loc), future, blobs)

    absent = json.dumps({"fn": "parse", "columns": ["source", "page_number"]}).encode()
    with pytest.raises(Exception, match="unsupported wire-contract version"):
        _exchange(flight.FlightClient(loc), absent, blobs)


def test_remote_bare_dir_reads_select_the_same_files_as_local(serve_flight, tmp_path) -> None:
    """A remote engine reads a bare directory on the client, so it selects exactly the files a
    local engine does: recursive, extension-filtered, hidden entries pruned."""
    import chowder
    from PIL import Image

    loc = _parse_server(tmp_path, serve_flight)
    imgs = tmp_path / "imgs"
    (imgs / "sub").mkdir(parents=True)
    (imgs / ".hidden").mkdir()
    Image.new("RGB", (10, 12)).save(imgs / "a.png")
    Image.new("RGB", (20, 12)).save(imgs / "sub" / "b.jpg")
    Image.new("RGB", (30, 12)).save(imgs / ".hidden" / "c.png")
    (imgs / "notes.txt").write_text("not an image")
    sql = f"SELECT source, width FROM read_images('{imgs}/') ORDER BY source"
    with chowder.Engine(location=loc) as engine:
        remote = engine.sql(sql).to_arrow_table()
    with chowder.Engine() as engine:
        local = engine.sql(sql).to_arrow_table()
    assert remote.column("width").to_pylist() == [10, 20]
    assert remote.equals(local)


def test_remote_scheme_glob_errors_targetedly(serve_flight, tmp_path, monkeypatch) -> None:
    """Remote source discovery failures must raise, not become an empty local glob.

    Remote document compute supports object-store sources; inject a discovery
    error at the shared source seam rather than contacting an arbitrary S3 bucket.
    """
    import chowder
    from chowder.engine import _backends

    discovered = []

    # Listing is injected below; resolving real AWS credentials before reaching
    # it would make this isolated error-path test depend on the developer's host.
    monkeypatch.setattr(_backends, "_resolve_remote_config", lambda glob: {})

    def fail_listing(glob, config, exts):
        discovered.append(glob)
        raise OSError("injected object-store listing denied")

    monkeypatch.setattr(_backends, "_open_remote_listing", fail_listing)

    loc = _parse_server(tmp_path, serve_flight)
    with (
        chowder.Engine(location=loc) as engine,
        pytest.raises(chowder.SQLExecutionError, match="injected object-store listing denied"),
    ):
        engine.sql("SELECT source FROM read_documents('s3://bucket/docs/*.pdf')").to_arrow_table()
    assert discovered == ["s3://bucket/docs/*.pdf"]


def test_serve_proxy_forwards_bearer_to_inference_endpoint(tmp_path) -> None:
    """The native serving runtime forwards its configured default shared-secret API key to a
    protected inference endpoint. This calls boolean_batch directly and observes the HTTP
    Authorization header; it does not traverse a Flight AI handler."""
    import http.server
    import threading

    captured: list[str | None] = []

    class _Capture(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # type: ignore[no-untyped-def]
            captured.append(self.headers.get("Authorization"))
            body = (
                b'{"choices":[{"message":{"content":"true"},'
                b'"logprobs":{"content":[{"token":"true","logprob":-0.01,"top_logprobs":[]}]}}]}'
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):  # type: ignore[no-untyped-def]
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", 0), _Capture)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}"
        server = build_flight_server(
            "grpc://127.0.0.1:0",
            security=SecurityConfig(token="s3cret"),
            inference_endpoints={"infer:bool": {"url": url}},
        )
        assert server._inference_api_key == "s3cret"
        # Drive the native serving runtime HTTP adapter directly.
        from chowder._native import boolean_batch

        parsed = boolean_batch(
            url, ["q?"], ["doc"], runtime=server._ai_model_resources("infer:bool").runtime
        )
        assert parsed["output"] == [True]
        assert captured == ["Bearer s3cret"], "the proxy must forward the bearer"
    finally:
        httpd.shutdown()


# Test media transcription over Flight with real model artifacts.
_WHISPER_MODEL = os.environ.get("CHOWDER_TEST_WHISPER_MODEL")
_needs_whisper = pytest.mark.skipif(
    not (_WHISPER_MODEL and Path(_WHISPER_MODEL).exists()),
    reason="set CHOWDER_TEST_WHISPER_MODEL to run the remote media transcription test",
)


def _flight_whisper_runtime() -> Any:
    """Typed, CPU-pinned server configuration for deterministic real-model transport tests."""

    from tests.engine.test_read_audio import _local_transcription_runtime

    assert _WHISPER_MODEL is not None
    return _local_transcription_runtime(_WHISPER_MODEL, use_gpu=False)


@_needs_whisper
def test_engine_remote_read_audio_offloads_transcription(serve_flight, tmp_path) -> None:
    """Built-in native serving uses incremental media, not whole-file PCM offload.

    The client owns source verification and complete-source replay. The server
    recomputes cold native continuation but retains no reusable transcript state.
    """
    import chowder

    from tests.engine.test_read_audio import _jfk_wav

    jfk = _jfk_wav()
    server = build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        local_runtime=_flight_whisper_runtime(),
    )
    loc = serve_flight(server)
    # A COLD client transcript cache (fresh dir) so the transcript isn't served locally — the
    # offload must actually run for the segments to appear.
    with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client")) as engine:
        rows = (
            engine.sql(
                f"SELECT window_number, transcript FROM read_audio('{jfk}', 5) "
                "ORDER BY window_number"
            )
            .to_arrow_table()
            .to_pylist()
        )
        first_exchange_count = server.exchange_counts.get("media", 0)
        repeated = engine.sql(
            f"SELECT window_number, transcript FROM read_audio('{jfk}', 5) ORDER BY window_number"
        ).to_arrow_table()
        remote_status = engine.status()["transcription"]
        assert engine.status()["cache"]["kinds"]["media"]["entries"] == 1
    segs = [s for r in rows for s in (r["transcript"] or [])]
    text = " ".join(s["text"] for s in segs).lower()
    assert "country" in text, f"expected the JFK phrase, got: {text!r}"
    assert server.exchange_counts.get("media", 0) >= 1, (
        "media decoding and transcription must run on the server"
    )
    assert repeated.to_pylist() == rows
    assert server.exchange_counts.get("media", 0) == first_exchange_count
    assert remote_status["state"] == "effective"
    assert remote_status["capability"]["revision"]
    assert remote_status["effective"]["output_equivalence_id"]
    assert server.exchange_counts.get("parse", 0) == 0


def test_engine_remote_read_audio_count_star_stays_client_side(serve_flight, tmp_path) -> None:
    """`count(*)` over a REMOTE read_audio is answered by the client-side duration probe — no
    whisper, no upload. Proves the media carve-out keeps the cheap count local (no model needed)."""
    import chowder

    _write_tone_wav = _import_tone_wav()
    a = tmp_path / "a.wav"
    _write_tone_wav(a, seconds=12)
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    loc = serve_flight(server)
    with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client")) as engine:
        n = (
            engine.sql(f"SELECT count(*) AS n FROM read_audio('{a}', 5)")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
    assert n == 3
    assert server.exchange_counts.get("transcribe", 0) == 0, "count(*) never transcribes"
    assert server.exchange_counts.get("parse", 0) == 0, "count(*) never uploads the file"


def test_remote_media_skips_a_source_above_the_servers_limit(
    serve_flight, tmp_path, monkeypatch
) -> None:
    """A media server refuses a source above the ``max_file_bytes`` it advertises, so the client
    skips that source (with a warning naming the server's limit) and the rest of the query runs.
    Before, the client sent it anyway and the refusal failed the whole query."""
    import chowder
    from chowder.arrow._producer import media_wire, shared
    from chowder.engine import _media_exchange

    write = _import_tone_wav()
    for name, seconds in (("a.wav", 6), ("b.wav", 6), ("big.wav", 60)):
        write(tmp_path / name, seconds=seconds)
    small, big = (tmp_path / "a.wav").stat().st_size, (tmp_path / "big.wav").stat().st_size
    limit = (small + big) // 2
    # The server advertises and enforces a limit below big.wav; the client's own cap is above it.
    monkeypatch.setattr(shared, "_max_file_bytes", lambda: limit)
    monkeypatch.setattr(_media_exchange, "_max_file_bytes", lambda: limit)
    monkeypatch.setattr(media_wire, "_max_file_bytes", lambda: 10 * big)
    server = build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
    loc = serve_flight(server)
    with (
        pytest.warns(RuntimeWarning, match="the compute server's limit"),
        chowder.Engine(location=loc, cache_dir=str(tmp_path / "client")) as engine,
    ):
        rows = engine.sql(
            f"SELECT source, window_number FROM read_audio('{tmp_path}/*.wav', 5)"
        ).to_arrow_table()
    sources = sorted({Path(s).name for s in rows.column("source").to_pylist()})
    assert sources == ["a.wav", "b.wav"] and rows.num_rows > 0
    # count(*) counts under the same limit, so it agrees with the scan (review of #344).
    with chowder.Engine(location=loc, cache_dir=str(tmp_path / "count")) as engine:
        count = engine.sql(f"SELECT count(*) AS n FROM read_audio('{tmp_path}/*.wav', 5)")
        assert count.to_arrow_table().to_pylist() == [{"n": rows.num_rows}]


def test_a_media_source_above_the_servers_limit_is_refused_by_name(monkeypatch) -> None:
    from chowder.engine import _media_exchange

    monkeypatch.setattr(_media_exchange, "_max_file_bytes", lambda: 100)
    with pytest.raises(Exception, match="101 bytes exceeds this server's 100-byte limit"):
        _media_exchange.validate_media_request({"kind": "audio", "size": 101})


def _import_tone_wav() -> Any:
    """The synthetic tone-WAV writer from the read_audio tests (no speech, no model, no network)."""
    from tests.engine.test_read_audio import _write_tone_wav

    return _write_tone_wav


# Use MockTranscriptionServer for the hosted /v1/audio/transcriptions arm.
# The same Flight exchange runs without local whisper weights.
_TRANSCRIBE_MODEL_HASH = "c" * 64


def _transcribe_endpoint(url: str, **over: Any) -> dict[str, Any]:
    endpoint: dict[str, Any] = {
        "url": url,
        "model": "openai/whisper-large-v3",
        "model_hash": _TRANSCRIBE_MODEL_HASH,
    }
    endpoint.update(over)
    return endpoint


@pytest.fixture
def transcription_tier() -> Iterator[MockTranscriptionServer]:
    mock = MockTranscriptionServer()
    mock.start()
    try:
        yield mock
    finally:
        mock.stop()


def _proxy_server(tmp_path: Path, url: str, **over: Any) -> ChowderFlightServer:
    return build_flight_server(
        "grpc://127.0.0.1:0",
        security=SecurityConfig(),
        inference_endpoints={"transcribe": _transcribe_endpoint(url, **over)},
    )


def test_shutdown_releases_the_transcription_runtime(tmp_path) -> None:
    """The pooled transcription runtime owns worker threads and connections; a stopped server
    must not keep it, or repeated create/shutdown accumulates them."""
    import sys

    server = _proxy_server(tmp_path, "http://127.0.0.1:1")
    runtime = server._transcription_runtime()
    assert server._transcription_runtime() is runtime, "one pooled runtime per server"
    server.shutdown()
    assert server._transcription_serving is None
    # Only this test's local name (and getrefcount's argument) still refers to it, so dropping
    # it runs the runtime's own shutdown.
    assert sys.getrefcount(runtime) == 2


def test_transcription_capability_from_the_proxy_route_never_touches_whisper(tmp_path) -> None:
    """The hosted arm's identity is static configuration: no whisper.cpp plan is resolved (which
    on a bare server would try to resolve the managed default model), and the payload has the
    exact shape the client validator requires — the same shape the in-process arm advertises."""
    from chowder.whisper.proxy import TRANSCRIPTION_PROXY_BACKEND

    server = _proxy_server(tmp_path, "http://127.0.0.1:1", concurrency=3)

    class Untouchable:
        @staticmethod
        def resolve(_operation: str) -> object:
            pytest.fail("the proxy route must not resolve a whisper.cpp plan")

    server._whisper_runtime = Untouchable()
    capability = server._transcription_capability()
    route = server._transcription_proxy
    assert route is not None
    assert capability["backend"] == TRANSCRIPTION_PROXY_BACKEND
    assert capability["model"] == "openai/whisper-large-v3"
    assert capability["model_hash"] == _TRANSCRIBE_MODEL_HASH
    assert capability["revision"] == route.revision
    assert capability["output_equivalence_ids"] == [capability["output_equivalence_id"]]
    assert capability["max_inflight_transcriptions"] == 3
    assert "transcribe" in server._inference_endpoints
    # Never advertised as an AI face: read_audio/read_videos have no model selector to route.
    assert "transcribe" not in server._server_capabilities()["models"]


def test_media_face_transcribes_planned_speech_spans_on_a_speech_regions_endpoint(
    serve_flight, tmp_path, monkeypatch, transcription_tier: MockTranscriptionServer
) -> None:
    """A remote read_audio on a `speech_regions` endpoint plans speech and transcribes planned
    spans through the one media face (src/ai/transcription.rs): no whole-clip
    requests, the bearer and model on every call, stage observations for VAD and transcription,
    and a media identity that names the planned chunking."""
    import chowder
    from chowder.engine._media import media_capability

    monkeypatch.setenv("CHOWDER_INFERENCE_API_KEY", "tier-secret")
    clip = tmp_path / "tone.wav"
    _import_tone_wav()(clip, seconds=12)
    server = _proxy_server(tmp_path, transcription_tier.url, speech_regions=True)
    stages: list[tuple[str, int]] = []
    server._media_observer = lambda _request: (  # type: ignore[method-assign]
        lambda stage, _seconds, units: stages.append((stage, units))
    )
    loc = serve_flight(server)
    with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client")) as engine:
        rows = (
            engine.sql(
                f"SELECT window_number, transcript FROM read_audio('{clip}', 5) "
                "ORDER BY window_number"
            )
            .to_arrow_table()
            .to_pylist()
        )
    texts = [s["text"].strip() for r in rows for s in (r["transcript"] or [])]
    assert texts == [f"second {i}" for i in range(12)]
    assert transcription_tier.requests == [], "media must not use whole-clip transcription"
    paths = [r["path"] for r in transcription_tier.speech_requests]
    assert "/v1/audio/speech-regions" in paths and "/v1/audio/span-transcriptions" in paths
    for request in transcription_tier.speech_requests:
        assert request["authorization"] == "Bearer tier-secret"
        assert request["model"] == "openai/whisper-large-v3"
        assert request["content_type"] == "application/octet-stream"
    spans = [r for r in transcription_tier.speech_requests if r["path"].endswith("transcriptions")]
    # The tone is all speech to the mock's VAD: planned spans cover it exactly once.
    assert sum(r["samples"] for r in spans) == 12 * 16_000
    observed = {stage for stage, _ in stages}
    assert {"vad", "transcribe"} <= observed
    assert sum(units for stage, units in stages if stage == "transcribe") == sum(
        r["samples"] for r in spans
    )
    route = server._transcription_proxy
    assert route is not None and route.speech_regions
    plain = _proxy_server(tmp_path, transcription_tier.url)
    try:
        assert media_capability(route) != media_capability(plain._transcription_proxy)
        assert route.revision != plain._transcription_proxy.revision
    finally:
        plain.shutdown()


@pytest.mark.parametrize(("media_concurrency", "concurrency", "window"), [(12, 3, 12), (0, 10, 10)])
def test_one_media_source_keeps_the_routes_media_concurrency_in_flight(
    serve_flight, tmp_path, monkeypatch, media_concurrency: int, concurrency: int, window: int
) -> None:
    """A source's planned spans run up to the route's own `media_concurrency`, not a fixed eight:
    the client requests the contract's ceiling, so the serving route bounds the window. Unset
    (0), the window is the route's `concurrency`; both windows exceed the former cap of eight."""
    import chowder
    from chowder._flight_contract import MEDIA_CHUNK_CONCURRENCY_MAX

    monkeypatch.delenv("CHOWDER_MEDIA_CHUNK_CONCURRENCY", raising=False)
    assert 8 < window <= MEDIA_CHUNK_CONCURRENCY_MAX
    # Spans are held until one more than the window is in flight, or 3 s pass: the peak is the
    # window exactly when the client keeps that many in flight and no more.
    tier = MockTranscriptionServer(span_gate=(window + 1, 3.0))
    tier.start()
    try:
        clip = tmp_path / "tone.wav"
        # Two more planned spans of 30 s than the window, so the window is what binds.
        seconds = 30 * (window + 2)
        _import_tone_wav()(clip, seconds=seconds)
        server = _proxy_server(
            tmp_path,
            tier.url,
            concurrency=concurrency,
            speech_regions=True,
            media_concurrency=media_concurrency,
        )
        loc = serve_flight(server)
        with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client")) as engine:
            rows = engine.sql(f"SELECT transcript FROM read_audio('{clip}', 30)").to_arrow_table()
        assert sum(len(t or []) for t in rows.column("transcript").to_pylist()) == seconds
        assert tier.span_peak == window
    finally:
        tier.stop()


def test_silent_audio_on_a_speech_regions_endpoint_commits_to_the_client_cache(
    serve_flight, tmp_path, transcription_tier: MockTranscriptionServer
) -> None:
    """VAD finds no speech, so no span is transcribed; the plan alone is the identity's result.
    The receipt must still be sent, or the client re-decodes and re-plans silence every query."""
    import wave

    import chowder

    clip = tmp_path / "silence.wav"
    with wave.open(str(clip), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(bytes(2 * 16_000 * 8))
    server = _proxy_server(tmp_path, transcription_tier.url, speech_regions=True)
    loc = serve_flight(server)
    query = f"SELECT window_number, transcript FROM read_audio('{clip}', 5)"
    with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client")) as engine:
        rows = engine.sql(query).to_arrow_table().to_pylist()
        assert all(not row["transcript"] for row in rows)
        paths = [r["path"] for r in transcription_tier.speech_requests]
        assert "/v1/audio/speech-regions" in paths
        assert "/v1/audio/span-transcriptions" not in paths, "silence transcribes nothing"
        assert engine.status()["cache"]["kinds"]["media"]["entries"] == 1
        planned = len(transcription_tier.speech_requests)
        assert engine.sql(query).to_arrow_table().to_pylist() == rows
        assert len(transcription_tier.speech_requests) == planned, "replayed from the cache"


def test_engine_remote_read_audio_transcribes_through_the_proxy(
    serve_flight, tmp_path, monkeypatch, transcription_tier: MockTranscriptionServer
) -> None:
    """Cold ranges cross Flight; warm transcripts belong to the client's result cache. Each bounded
    inference chunk/span
    uses a ``/v1/audio/transcriptions`` request carrying the configured model, ``verbose_json``,
    the tier's bearer, and the clip as a decodable 16 kHz mono 16-bit WAV."""
    import io
    import wave

    import chowder
    from chowder.whisper.proxy import TRANSCRIPTION_PROXY_BACKEND

    _write_tone_wav = _import_tone_wav()
    clip = tmp_path / "clip.wav"
    _write_tone_wav(clip, seconds=12)
    monkeypatch.setenv("CHOWDER_INFERENCE_API_KEY", "tier-secret")
    server = _proxy_server(tmp_path, transcription_tier.url)
    loc = serve_flight(server)
    query = f"SELECT window_number, transcript FROM read_audio('{clip}', 5) ORDER BY window_number"
    with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client")) as engine:
        rows = engine.sql(query).to_arrow_table().to_pylist()
        first_exchange_count = server.exchange_counts.get("media", 0)
        repeated = engine.sql(query).to_arrow_table().to_pylist()
        remote_status = engine.status()["transcription"]
    by_window = {r["window_number"]: [s["text"] for s in (r["transcript"] or [])] for r in rows}
    assert by_window == {
        1: [f"second {i}" for i in range(0, 5)],
        2: [f"second {i}" for i in range(5, 10)],
        3: ["second 10", "second 11"],
    }
    assert first_exchange_count >= 1, "transcription must cross the wire, not run locally"
    assert len(transcription_tier.requests) == first_exchange_count
    for request in transcription_tier.requests:
        assert {k: v for k, v in request["fields"].items() if k != "language"} == {
            "model": "openai/whisper-large-v3",
            "response_format": "verbose_json",
            "timestamp_granularities[]": "segment",
            "temperature": "0",
        }
        assert request["authorization"] == "Bearer tier-secret", "the proxy forwards the bearer"
        with wave.open(io.BytesIO(request["wav"])) as reader:
            assert (reader.getnchannels(), reader.getframerate(), reader.getsampwidth()) == (
                1,
                16000,
                2,
            )
            assert reader.getnframes() > 0
    assert repeated == rows
    assert server.exchange_counts.get("media", 0) == first_exchange_count, (
        "verified client audio replay must not contact the media decoder"
    )
    assert not hasattr(server, "_media_cache")
    assert remote_status["backend"] == f"remote_{TRANSCRIPTION_PROXY_BACKEND}"
    assert remote_status["state"] == "effective"
    route = server._transcription_proxy
    assert route is not None
    assert remote_status["effective"]["output_equivalence_id"] == route.output_equivalence_id
    assert server.exchange_counts.get("parse", 0) == 0, "media must not upload a whole file"


@pytest.mark.parametrize("native", [False, True])
def test_incremental_media_filters_and_cancel_recovery(
    serve_flight, tmp_path, transcription_tier, monkeypatch, native
):
    """Real Flight/range decoding, deterministic ASR, and both server adapters."""
    from types import SimpleNamespace

    import chowder
    from chowder.arrow._producer import media_stream

    clip = tmp_path / "clip.wav"
    _import_tone_wav()(clip, seconds=180)
    server = _proxy_server(tmp_path, transcription_tier.url)
    native_calls = []
    native_closed = []
    if native:
        capability = dict(server._transcription_capability(), backend="whisper_cpp")
        plan = SimpleNamespace(fingerprint=capability["revision"])
        runtime = SimpleNamespace(
            resolve=lambda _: plan,
            output_identity=lambda _: capability["output_equivalence_id"] if native_calls else None,
        )

        class Native:
            def run(self, pcm, left, eof, cancel):
                native_calls.append(len(pcm))
                segments = [(i + 0.1, i + 0.5, "speech") for i in range(len(pcm) // 64000)]
                return segments, min(25 * 16000, len(pcm) // 4 - left)

            def close(self):
                native_closed.append(True)

        server._transcription_proxy = None
        server._whisper_runtime = runtime
        monkeypatch.setattr(server, "_transcription_capability", lambda: capability)
        monkeypatch.setattr(
            media_stream, "local_transcriber", lambda *args: SimpleNamespace(native_windows=Native)
        )
    loc = serve_flight(server)
    try:
        with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client")) as engine:
            query = f"SELECT window_number, transcript FROM read_audio('{clip}', 5)"
            expected = engine.sql(query + " ORDER BY window_number").to_arrow_table().to_pylist()
            for number in (1, 6, 7, 11):
                selected = (
                    engine.sql(query + f" WHERE window_number = {number}")
                    .to_arrow_table()
                    .to_pylist()
                )
                assert expected[number - 1]["transcript"]
                assert selected == [expected[number - 1]]
            assert server.exchange_counts.get("media", 0) == 1, "filters rebucket the client hit"
            # Cancellation/recovery must exercise live work, not just cached replay.
            monkeypatch.setenv("CHOWDER_MEDIA_CACHE", "0")
            reader = iter(engine.sql(query))
            try:
                assert next(reader).num_rows > 0
            finally:
                reader.close()
            recovered = engine.sql(query + " LIMIT 1").to_arrow_table().to_pylist()
            assert recovered == expected[:1]
            assert engine.status()["transcription"]["state"] == "effective"
            assert server.exchange_counts.get("media", 0) == 3
        assert server.exchange_counts.get("transcribe", 0) == 0
        assert server.exchange_counts.get("parse", 0) == 0
        if native:
            assert native_closed and max(native_calls) <= 30300 * 64
    finally:
        server.shutdown()


def _remote_read_audio(tmp_path: Path, serve_flight: Any, url: str) -> None:
    import chowder

    clip = tmp_path / "clip.wav"
    _import_tone_wav()(clip, seconds=2)
    loc = serve_flight(_proxy_server(tmp_path, url))
    with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client")) as engine:
        engine.sql(f"SELECT transcript FROM read_audio('{clip}', 5)").to_arrow_table()


def test_remote_read_audio_reconnects_when_the_revision_changes_after_plan_discovery(
    serve_flight, tmp_path, monkeypatch, transcription_tier: MockTranscriptionServer
) -> None:
    """A server redeployed between the client's plan discovery and its media exchange refuses
    the exchange with the stale-revision code before any transcription; the client re-plans
    against the new revision once and the query succeeds. The client recognises the refusal by
    its structured code, which the error message no longer carries."""
    import chowder
    from chowder.arrow._producer.media._transcript import _WhisperPlanPin
    from chowder.whisper.proxy import OpenAITranscriptionRoute

    _write_tone_wav = _import_tone_wav()
    clip = tmp_path / "clip.wav"
    _write_tone_wav(clip, seconds=12)
    server = _proxy_server(tmp_path, transcription_tier.url)
    loc = serve_flight(server)
    original = _WhisperPlanPin.resolve
    rotated: list[str] = []

    def resolve(pin: Any) -> Any:
        plan = original(pin)
        if not rotated:
            rotated.append(server._transcription_proxy.revision)
            server._transcription_proxy = OpenAITranscriptionRoute.from_endpoint(
                _transcribe_endpoint(transcription_tier.url, model_hash="d" * 64)
            )
        return plan

    monkeypatch.setattr(_WhisperPlanPin, "resolve", resolve)
    query = f"SELECT window_number, transcript FROM read_audio('{clip}', 5) ORDER BY window_number"
    with chowder.Engine(location=loc, cache_dir=str(tmp_path / "client")) as engine:
        rows = engine.sql(query).to_arrow_table().to_pylist()
    assert rotated and rotated[0] != server._transcription_proxy.revision
    assert [r["window_number"] for r in rows] == [1, 2, 3]
    assert all(r["transcript"] for r in rows)
    # The refused exchange reached no upstream; every request came from the re-planned attempt.
    assert transcription_tier.requests
    assert len(transcription_tier.requests) == server.exchange_counts["media"] - 1


def test_remote_read_audio_requires_segment_timestamps_from_the_proxy(
    serve_flight, tmp_path
) -> None:
    """An endpoint that returns only `text` cannot feed `window_s` buckets; the proxy fails the
    query loudly instead of spanning the text over the clip."""
    mock = MockTranscriptionServer(drop_segments=True)
    mock.start()
    try:
        with pytest.raises(Exception, match="segment"):
            _remote_read_audio(tmp_path, serve_flight, mock.url)
    finally:
        mock.stop()


def test_remote_read_audio_surfaces_the_tier_rejection(serve_flight, tmp_path, monkeypatch) -> None:
    """A structured non-2xx from the tier reaches the client with the status and its message. A 503
    is first waited out within the per-request ceiling, shortened here."""
    monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "1")
    mock = MockTranscriptionServer(reject=(503, {"error": {"message": "model is loading"}}))
    mock.start()
    try:
        with pytest.raises(Exception, match=r"HTTP 503.*model is loading"):
            _remote_read_audio(tmp_path, serve_flight, mock.url)
    finally:
        mock.stop()
