"""Review regressions owned by Chowder, using real Flight and native AI operators."""

import json
from types import SimpleNamespace

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder._flight_contract import FLIGHT_WIRE_VERSION
from chowder.engine._flight import ChowderFlightServer

from tests.engine._mock_inference import MockInference
from tests.engine.test_flight import _exchange


@pytest.mark.parametrize("route", ["infer", "infer:bool", "embed", "transcribe"])
@pytest.mark.parametrize("value", [True, 1.5, "2", None, 0, -1])
def test_invalid_endpoint_concurrency_fails_before_binding(route, value):
    with pytest.raises(ValueError, match="concurrency must be a positive integer"):
        ChowderFlightServer(
            "not-a-valid-location",
            inference_endpoints={route: {"url": "http://unused", "concurrency": value}},
        )


@pytest.mark.parametrize(
    "context", [None, SimpleNamespace(), SimpleNamespace(ai_serving_runtime=None)]
)
def test_native_callback_requires_exchange_owned_runtime(context):
    with pytest.raises(flight.FlightServerError, match="exchange-owned serving runtime"):
        ChowderFlightServer._ai_native_runtime(context)


def test_native_callback_uses_exact_exchange_owned_runtime():
    runtime = object()
    assert (
        ChowderFlightServer._ai_native_runtime(SimpleNamespace(ai_serving_runtime=runtime))
        is runtime
    )


def test_endpoint_concurrency_is_a_server_owned_snapshot():
    endpoint = {"url": "http://unused"}
    server = ChowderFlightServer("grpc://127.0.0.1:0", inference_endpoints={"infer": endpoint})
    try:
        assert "concurrency" not in endpoint
        endpoint["concurrency"] = -1
        assert server._inference_endpoints["infer"]["concurrency"] == 1
    finally:
        server.shutdown()


def test_streaming_row_progress_counts_once(serve_flight, tmp_path, capsys):
    requests = []

    class Server(ChowderFlightServer):
        def _do_infer(self, req, context, reader, writer):
            requests.append(req)
            return super()._do_infer(req, context, reader, writer)

    mock = MockInference(keyword="row", delay=0.08)
    mock.start()
    server = Server(
        "grpc://127.0.0.1:0",
        inference_endpoints={"infer": {"url": mock.url, "model": "mock", "concurrency": 1}},
    )
    location = serve_flight(server)
    data = pa.table({"text": [f"row-{i}" for i in range(12)]})  # noqa: F841
    try:
        with chowder.Engine(location=location, cache_dir=str(tmp_path), progress="json") as engine:
            result = engine.sql(
                "SELECT infer(text, 'q', VARCHAR) AS answer FROM data"
            ).to_arrow_table()
        assert result.num_rows == mock.requests == 12
        assert requests
        events = [
            json.loads(line)
            for line in capsys.readouterr().err.splitlines()
            if line.startswith("{")
        ]
        counts = [event["completed"] for event in events if event["kind"] == "infer"]
        assert counts[-1] == 12 and counts == sorted(counts)
        assert any(0 < count < 12 for count in counts)
    finally:
        server.shutdown()
        mock.stop()


@pytest.mark.parametrize("route", ["infer", "infer:bool", "embed"])
def test_stale_output_identity_fails_before_reading_input(route):
    endpoint = {"url": "http://unused", "output_identity": "current"}
    server = ChowderFlightServer("grpc://127.0.0.1:0", inference_endpoints={route: endpoint})
    reader = SimpleNamespace(read_all=lambda: pytest.fail("stale request consumed input"))
    req = {"route": route, "output_identity": "stale"}
    try:
        method = server._do_embed if route == "embed" else server._do_infer
        with pytest.raises(flight.FlightServerError, match="identity changed"):
            method(req, None, reader, None)
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        # Images need an endpoint that declares them (the vllm dialect's chat embeddings).
        ("image", "does not support image embeddings"),
        ("unknown", "unsupported embed input kind"),
        ([], "unsupported embed input kind"),
        (None, "unsupported embed input kind"),
    ],
)
def test_reference_embed_rejects_unsupported_kind_before_input(kind, message):
    server = ChowderFlightServer(
        "grpc://127.0.0.1:0", inference_endpoints={"embed": {"url": "http://unused"}}
    )
    reader = SimpleNamespace(read_all=lambda: pytest.fail("unsupported request consumed input"))
    try:
        with pytest.raises(flight.FlightServerError, match=message):
            server._do_embed({"input_kind": kind}, None, reader, None)
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    "configured,requested,accepted",
    [
        ("current", "current", True),
        ("current", "stale", False),
        (None, "current", False),
        (None, None, True),
    ],
)
def test_reference_output_identity_guard(configured, requested, accepted):
    endpoint = {"output_identity": configured} if configured else {}
    request = {"output_identity": requested} if requested else {}
    if accepted:
        ChowderFlightServer._validate_output_identity(endpoint, request)
    else:
        with pytest.raises(flight.FlightServerError, match="identity changed"):
            ChowderFlightServer._validate_output_identity(endpoint, request)


_GEOMETRY = {"factor": 32, "min_pixels": 65_536, "max_pixels": 256 * 32 * 32}


def _image_server(**infer_endpoint):
    return ChowderFlightServer(
        "grpc://127.0.0.1:0",
        inference_endpoints={
            "infer": {"url": "http://unused", "supports_images": True, **infer_endpoint}
        },
    )


def test_reference_server_advertises_image_geometry_from_endpoint_config():
    server = _image_server(image_geometry=dict(_GEOMETRY))
    try:
        infer = server._server_capabilities()["models"]["infer"]
        assert infer["image_geometry"] == _GEOMETRY
    finally:
        server.shutdown()
    server = _image_server()
    try:
        infer = server._server_capabilities()["models"]["infer"]
        assert "image_geometry" not in infer
    finally:
        server.shutdown()


_EMBED_GEOMETRY = {"factor": 32, "min_pixels": 8 * 32 * 32, "max_pixels": 256 * 32 * 32}


def _embed_image_server(**embed_endpoint):
    return ChowderFlightServer(
        "grpc://127.0.0.1:0",
        inference_endpoints={
            "embed": {"url": "http://unused", "supports_images": True, "dim": 2, **embed_endpoint}
        },
    )


def test_reference_server_advertises_embed_image_geometry_from_endpoint_config():
    server = _embed_image_server(image_geometry=dict(_EMBED_GEOMETRY))
    try:
        embed = server._server_capabilities()["models"]["embed"]
        assert embed["image_geometry"] == _EMBED_GEOMETRY
    finally:
        server.shutdown()
    server = _embed_image_server()
    try:
        assert "image_geometry" not in server._server_capabilities()["models"]["embed"]
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    ("endpoints", "message"),
    [
        (
            {"infer": {"url": "u", "image_geometry": _GEOMETRY}},
            "only to an infer or embed endpoint with supports_images",
        ),
        (
            {"embed": {"url": "u", "image_geometry": _GEOMETRY}},
            "only to an infer or embed endpoint with supports_images",
        ),
        (
            {"infer:bool": {"url": "u", "supports_images": True, "image_geometry": _GEOMETRY}},
            "only to an infer or embed endpoint with supports_images",
        ),
        (
            {"infer": {"url": "u", "supports_images": True, "image_geometry": [32, 1, 2]}},
            "must be a mapping of exactly",
        ),
        (
            {
                "infer": {
                    "url": "u",
                    "supports_images": True,
                    "image_geometry": {"factor": 32, "min_pixels": 1},
                }
            },
            "must be a mapping of exactly",
        ),
        *(
            (
                {
                    "infer": {
                        "url": "u",
                        "supports_images": True,
                        "image_geometry": {**_GEOMETRY, key: value},
                    }
                },
                f"image_geometry {key} must be a positive integer",
            )
            for key in ("factor", "min_pixels", "max_pixels")
            for value in (0, -1, 1.5, "32", True, None)
        ),
        (
            {
                "infer": {
                    "url": "u",
                    "supports_images": True,
                    "image_geometry": {**_GEOMETRY, "min_pixels": _GEOMETRY["max_pixels"] + 1},
                }
            },
            "min_pixels must not exceed max_pixels",
        ),
    ],
)
def test_invalid_image_geometry_fails_before_binding(endpoints, message):
    with pytest.raises(ValueError, match=message):
        ChowderFlightServer("not-a-valid-location", inference_endpoints=endpoints)


def _png(width, height):
    import io

    from PIL import Image

    image = Image.new("RGB", (width, height))
    image.putdata([(x % 251, y % 251, (x + y) % 251) for y in range(height) for x in range(width)])
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


@pytest.mark.parametrize("advertised", [False, True])
def test_reference_server_receives_images_prepared_to_its_geometry(
    serve_flight, monkeypatch, tmp_path, advertised
):
    import io

    from chowder import _native
    from PIL import Image

    received = []

    def infer(_url, questions, _documents, _schema, **kwargs):
        received.extend(kwargs["image_documents"])
        n = len(questions)
        result = {
            key: [None] * n
            for key in (
                "confidence_json",
                "confidence_error",
                "confidence_method",
                "error",
                "prompt_n",
                "prompt_ms",
                "predicted_n",
                "predicted_ms",
            )
        }
        return {**result, "output_json": ["caption"] * n, "truncated": [False] * n}

    monkeypatch.setattr(_native, "infer_batch", infer)
    server = _image_server(**({"image_geometry": dict(_GEOMETRY)} if advertised else {}))
    location = serve_flight(server)
    original = _png(2000, 1500)
    try:
        images = pa.table({"image": pa.array([original], pa.large_binary())})  # noqa: F841
        with chowder.Engine(location=location, cache_dir=str(tmp_path)) as engine:
            result = engine.sql("SELECT infer(image, 'q', VARCHAR) AS answer FROM images")
            answers = result.to_arrow_table().column("answer").to_pylist()
        assert answers[0]["output"] == "caption"
        assert len(received) == 1
        if not advertised:
            # A server that advertises no geometry receives the original bytes, as before.
            assert received[0] == original
        else:
            # smart_resize(1500, 2000) at 256 tokens of 32 x 32 px: 416 x 576, as a JPEG.
            prepared = Image.open(io.BytesIO(received[0]))
            assert prepared.format == "JPEG"
            assert prepared.size == (576, 416)
            assert received[0] != original
    finally:
        server.shutdown()


@pytest.mark.parametrize("advertised", [False, True])
def test_reference_server_receives_embed_images_prepared_to_its_geometry(
    serve_flight, monkeypatch, tmp_path, advertised
):
    import io

    from chowder import _native
    from PIL import Image

    received = []

    def embed(_url, texts, _normalize, _contract, **kwargs):
        received.extend(kwargs["images"])
        n = len(texts)
        return {"vector": [[3.0, 4.0]] * n, "processed_tokens": [None] * n, "error": [None] * n}

    monkeypatch.setattr(_native, "embed_batch", embed)
    server = _embed_image_server(
        **({"image_geometry": dict(_EMBED_GEOMETRY)} if advertised else {})
    )
    location = serve_flight(server)
    original = _png(2000, 1500)
    try:
        images = pa.table({"image": pa.array([original], pa.large_binary())})  # noqa: F841
        with chowder.Engine(location=location, cache_dir=str(tmp_path)) as engine:
            result = engine.sql("SELECT embed(image) AS vector FROM images")
            vectors = result.to_arrow_table().column("vector").to_pylist()
        assert vectors[0]["error"] is None
        assert vectors[0]["output"] == pytest.approx([3.0, 4.0])
        assert len(received) == 1
        if not advertised:
            # A server that advertises no geometry receives the original bytes, as before.
            assert received[0] == original
        else:
            # smart_resize(1500, 2000) at 256 tokens of 32 x 32 px: 416 x 576, as a JPEG.
            prepared = Image.open(io.BytesIO(received[0]))
            assert prepared.format == "JPEG"
            assert prepared.size == (576, 416)
    finally:
        server.shutdown()


@pytest.mark.parametrize("native_client", [False, True])
def test_reference_image_infer_preserves_large_binary_transport(
    serve_flight, monkeypatch, tmp_path, native_client
):
    from chowder import _native

    calls = []

    def infer(_url, questions, documents, _schema, **kwargs):
        calls.append((questions, documents, kwargs["image_documents"]))
        result = {
            key: [None]
            for key in (
                "confidence_json",
                "confidence_error",
                "confidence_method",
                "error",
                "prompt_n",
                "prompt_ms",
                "predicted_n",
                "predicted_ms",
            )
        }
        return {**result, "output_json": ["caption"], "truncated": [False]}

    monkeypatch.setattr(_native, "infer_batch", infer)
    server = ChowderFlightServer(
        "grpc://127.0.0.1:0",
        inference_endpoints={"infer": {"url": "http://unused", "supports_images": True}},
    )
    location = serve_flight(server)
    try:
        assert "infer_image_input" in server._server_capabilities()["features"]
        table = pa.table(
            {"document": pa.array([b"image-bytes"], type=pa.large_binary()), "question": ["q"]}
        )
        if native_client:
            images = pa.table({"image": pa.array([b"image-bytes"], pa.large_binary())})  # noqa: F841
            with chowder.Engine(location=location, cache_dir=str(tmp_path)) as engine:
                result = engine.sql(
                    "SELECT infer(image, 'q', VARCHAR) AS answer FROM images"
                ).to_arrow_table()
            assert result.column("answer").to_pylist()[0]["output"] == "caption"
        else:
            with flight.FlightClient(location) as client:
                result = _exchange(
                    client,
                    json.dumps(
                        {
                            "v": FLIGHT_WIRE_VERSION,
                            "fn": "infer",
                            "route": "infer",
                            "input_kind": "image",
                        }
                    ).encode(),
                    table,
                )
            assert result.column("output_json").to_pylist() == ["caption"]
        assert calls == [(["q"], [None], [b"image-bytes"])]
    finally:
        server.shutdown()
