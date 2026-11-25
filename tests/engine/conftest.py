"""Shared fixtures for the SQL-engine tests."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

from tests.engine._s3_requests import S3Response, record_s3_reads


@pytest.fixture
def serve_flight():
    """Own each endpoint and its serving thread through test teardown."""
    with ExitStack() as cleanup:

        def start(server: Any) -> str:
            thread = threading.Thread(target=server.serve, daemon=True)

            def retire() -> None:
                try:
                    server.shutdown()
                finally:
                    if thread.ident is not None:
                        thread.join(timeout=10)
                    assert not thread.is_alive(), "Flight serving thread did not retire"

            cleanup.callback(retire)
            thread.start()
            return f"grpc://127.0.0.1:{server.port}"

        yield start


@pytest.fixture
def schema_types() -> Callable[[pa.Schema], dict[str, pa.DataType]]:
    """A field-name → type map, for asserting a result's schema equals a canonical source schema
    regardless of planning-time nullability tweaks. Shared by the source-reader tests
    (``read_images`` / ``read_text`` / …), which each compared field types the same way."""

    def _types(schema: pa.Schema) -> dict[str, pa.DataType]:
        return {name: schema.field(name).type for name in schema.names}

    return _types


@pytest.fixture(autouse=True)
def _isolate_result_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every engine test its own cold unified-result cache root.

    The LMDB cache (``src/ai/memo.rs``) is route-specific (Boolean example: ``(model, question,
    document)``; general infer/
    embedding keys also carry their declared modality/schema/generation/confidence contracts)
    and persists across sessions/processes. It stays ON (so within-query dedup still works — the
    CSE / CTE / alias tests rely on a repeat ``(question, document)`` in one query classifying
    once), but each test gets a FRESH, empty dir so there is no CROSS-test /
    warm default-result-cache contamination: a stale verdict would let the operator skip the
    mock,
    breaking the inference-count assertions (``ran 0 inferences``, ``0 == 48``) depending on run
    order. Each Engine resolves ``CHOWDER_CACHE_DIR`` at construction, so a fresh root here means a
    cold cache. A test that runs MULTIPLE independent inference
    deployments refines this to per-deployment (``mock_backed_by`` / ``mock_inference`` each set
    their own fresh dir); subprocess cache tests set their own dir too. Autouse: every engine test
    needs it; a no-op for the ones that never call an AI function. Never changes a RESULT, only
    which calls are (re)counted.
    """
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "results"))


@pytest.fixture
def docs_table() -> pa.Table:
    return pa.table(
        {
            "content": ["a consulting firm", "nope", "another firm", "x", "the firm", "y"],
            "page": list(range(6)),
        }
    )


@pytest.fixture
def s3_responses() -> list[S3Response]:
    return []


@pytest.fixture
def moto_s3_app(request: pytest.FixtureRequest):
    """Record reads on the docs bucket for tests that request s3_responses."""
    pytest.importorskip("moto")
    from moto.server import DomainDispatcherApplication, create_backend_app

    app = DomainDispatcherApplication(create_backend_app)
    if "s3_responses" in request.fixturenames:
        return record_s3_reads(app, request.getfixturevalue("s3_responses"))
    return app


@pytest.fixture
def moto_s3(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, moto_s3_app):
    """A real in-process S3 server (moto, server mode) with the env chain pointed at it, a
    boto3 client for seeding objects, and a matching pyarrow ``S3FileSystem``. Server mode is
    REQUIRED — chowder's reads go Rust object_store → reqwest, bypassing boto3, so moto's
    in-process ``@mock_aws`` patching would never see them. Creates the ``docs`` bucket and
    yields ``(s3_client, s3_filesystem)``; stops the server on teardown.

    Shared by the native-streaming source tests (``read_json`` / ``read_text`` / ``read_videos``
    over ``s3://``). Also isolates the Arrow document cache to a per-test tmp dir
    (``CHOWDER_CACHE_DIR``) so a remote-source test starts COLD + deterministic and never
    writes
    the user's real cache — and
    so the URI cache persists across runs *within* a test (the v2 warm-cache proof needs that)."""
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "results"))
    boto3 = pytest.importorskip("boto3")
    import pyarrow.fs as pafs
    from werkzeug.serving import make_server

    server = make_server("127.0.0.1", 0, moto_s3_app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        # Reset moto’s process-global S3 state so objects from one server/test cannot
        # contaminate later glob results.
        import urllib.request

        urllib.request.urlopen(
            urllib.request.Request(f"{endpoint}/moto-api/reset", method="POST")
        ).close()
        # from_env() reads these (AWS_ENDPOINT + AWS_ALLOW_HTTP let it hit the local plaintext
        # moto endpoint); monkeypatch auto-restores on teardown.
        for k, v in {
            "AWS_ENDPOINT": endpoint,
            "AWS_ALLOW_HTTP": "true",
            "AWS_ACCESS_KEY_ID": "testing",
            "AWS_SECRET_ACCESS_KEY": "testing",
            "AWS_REGION": "us-east-1",
            "AWS_DEFAULT_REGION": "us-east-1",
        }.items():
            monkeypatch.setenv(k, v)
        s3 = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name="us-east-1",
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
        )
        s3.create_bucket(Bucket="docs")
        s3fs = pafs.S3FileSystem(
            endpoint_override=endpoint,
            scheme="http",
            access_key="testing",
            secret_key="testing",
            region="us-east-1",
        )
        yield s3, s3fs
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
