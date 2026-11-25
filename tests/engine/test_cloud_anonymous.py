"""Exercise GCS and Azure credential discovery against local storage and metadata peers."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

import chowder
import pytest
from chowder._native import RemoteSource, SQLPlanningError


@pytest.fixture(params=["gcs", "azure"])
def cloud_peer(request, monkeypatch, tmp_path):
    cloud = request.param
    for key in os.environ.copy():
        if key.startswith(("GOOGLE_", "GCE_METADATA_", "AZURE_")) or key in {
            "IDENTITY_ENDPOINT",
            "IDENTITY_HEADER",
            "SERVICE_ACCOUNT",
        }:
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    state = {"discovery": "absent", "storage_requests": [], "metadata_requests": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, status, payload=b"", **headers):
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key.replace("_", "-"), value)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(payload)

        def read(self):
            url = urlsplit(self.path)
            path = unquote(url.path)
            if path.startswith(("/computeMetadata/", "/metadata/")):
                state["metadata_requests"] += 1
                if state["discovery"] == "failure":
                    self.respond(403, b"metadata service rejected the token request")
                elif state["discovery"] == "signed":
                    self.respond(
                        200,
                        json.dumps(
                            {
                                "access_token": "test-token",
                                "expires_in": 3600,
                                "expires_on": "4102444800",
                            }
                        ).encode(),
                    )
                elif cloud == "gcs":
                    self.respond(404, Metadata_Flavor="Google")
                else:
                    self.respond(
                        400, b'{"error":"invalid_request","error_description":"Identity not found"}'
                    )
                return

            auth = self.headers.get("Authorization")
            state["storage_requests"].append((self.command, path, auth))
            query = parse_qs(url.query)
            if "comp" in query or "list-type" in query:
                if query.get("prefix") == ["empty/"]:
                    listing = (
                        b"<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>"
                        if cloud == "gcs"
                        else b"<EnumerationResults><Blobs/></EnumerationResults>"
                    )
                    self.respond(200, listing)
                else:
                    self.respond(403)
            elif path == "/bucket/public.csv" or (
                path == "/bucket/private.csv" and auth == "Bearer test-token"
            ):
                obj = b"value\n42\n"
                headers = {"Last_Modified": "Mon, 01 Jan 2024 00:00:00 GMT", "ETag": '"v1"'}
                byte_range = self.headers.get("Range")
                if byte_range:
                    start, end = byte_range.removeprefix("bytes=").split("-")
                    first, last = int(start), int(end) if end else len(obj) - 1
                    headers["Content_Range"] = f"bytes {first}-{last}/{len(obj)}"
                    self.respond(206, obj[first : last + 1], **headers)
                else:
                    self.respond(200, obj, **headers)
            elif cloud == "azure":
                self.respond(404, x_ms_error_code="ResourceNotFound")
            else:
                self.respond(403)

        do_GET = read
        do_HEAD = read

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        host = f"127.0.0.1:{server.server_port}"
        if cloud == "gcs":
            monkeypatch.setenv("GCE_METADATA_HOST", host)
            monkeypatch.setenv("GCE_METADATA_IP", host)
            monkeypatch.setenv("GOOGLE_BASE_URL", f"http://{host}")
            monkeypatch.setenv("GOOGLE_ALLOW_HTTP", "true")
            uri = "gs://bucket"
        else:
            monkeypatch.setenv("AZURE_MSI_ENDPOINT", f"http://{host}/metadata/token")
            monkeypatch.setenv("AZURE_STORAGE_ENDPOINT", f"http://{host}")
            monkeypatch.setenv("AZURE_ALLOW_HTTP", "true")
            monkeypatch.setenv("AZURE_USE_AZURE_CLI", "false")
            uri = "abfss://bucket@acct.blob.core.windows.net"

        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield cloud, uri, state
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_anonymous_public_object_reads(cloud_peer):
    _, uri, state = cloud_peer
    public = f"{uri}/public.csv"
    with chowder.Engine() as engine:
        assert engine.read_csv(public).to_arrow_table().to_pylist() == [{"value": 42}]
    assert not RemoteSource.is_dir(public)
    assert list(RemoteSource(f"{uri}/empty/*")) == []
    assert state["metadata_requests"] > 0
    assert {method for method, _, _ in state["storage_requests"]} == {"GET", "HEAD"}
    assert all(auth is None for _, _, auth in state["storage_requests"])


def test_private_denial_and_later_managed_credentials(cloud_peer):
    _, uri, state = cloud_peer
    private = f"{uri}/private.csv"
    with (
        chowder.Engine() as engine,
        pytest.raises(
            SQLPlanningError, match=r"Anonymous access was denied.*require authentication"
        ),
    ):
        engine.read_csv(private).to_arrow_table()
    state["discovery"] = "signed"
    with chowder.Engine() as engine:
        assert engine.read_csv(private).to_arrow_table().to_pylist() == [{"value": 42}]
    assert state["storage_requests"][-1][2] == "Bearer test-token"


def test_signed_queries_reuse_the_discovered_token(cloud_peer):
    _, uri, state = cloud_peer
    state["discovery"] = "signed"
    private = f"{uri}/private.csv"
    with chowder.Engine() as engine:
        for _ in range(2):
            assert engine.read_csv(private).to_arrow_table().to_pylist() == [{"value": 42}]
    assert state["metadata_requests"] == 1
    assert all(auth == "Bearer test-token" for _, _, auth in state["storage_requests"])


def test_credential_failure_stays_visible_and_retries_next_query(cloud_peer):
    _, uri, state = cloud_peer
    state["discovery"] = "failure"
    with chowder.Engine() as engine:
        with pytest.raises(SQLPlanningError, match="metadata service rejected the token request"):
            engine.read_csv(f"{uri}/public.csv").to_arrow_table()
        assert state["storage_requests"] == []
        state["discovery"] = "absent"
        assert engine.read_csv(f"{uri}/public.csv").to_arrow_table().to_pylist() == [{"value": 42}]


def test_explicit_credentials_failure_stays_visible(cloud_peer, monkeypatch, tmp_path):
    cloud, uri, state = cloud_peer
    if cloud == "gcs":
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "missing.json"))
        match = "missing.json"
    else:
        monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_KEY", "invalid key!")
        match = "Invalid Access Key"
    with chowder.Engine() as engine, pytest.raises(OSError, match=match):
        engine.read_csv(f"{uri}/public.csv").to_arrow_table()
    assert state["metadata_requests"] == 0
    assert state["storage_requests"] == []


@pytest.mark.skipif(os.name == "nt", reason="uses a local POSIX Azure CLI stub")
def test_azure_cli_distinguishes_logged_out_from_failed(cloud_peer, monkeypatch, tmp_path):
    cloud, uri, state = cloud_peer
    if cloud != "azure":
        pytest.skip("Azure CLI applies only to Azure Blob")
    monkeypatch.delenv("AZURE_USE_AZURE_CLI")
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    cli = tmp_path / "az"
    cli.write_text('#!/bin/sh\nprintf "%s\\n" "ERROR: provider unavailable" >&2\nexit 1\n')
    cli.chmod(0o755)
    public = f"{uri}/public.csv"
    with chowder.Engine() as engine:
        with pytest.raises(SQLPlanningError, match="provider unavailable"):
            engine.read_csv(public).to_arrow_table()
        assert state["storage_requests"] == []
        cli.write_text(
            '#!/bin/sh\nprintf "%s\\n" "ERROR: Please run \'az login\' to setup account." >&2\n'
            "exit 1\n"
        )
        assert engine.read_csv(public).to_arrow_table().to_pylist() == [{"value": 42}]
    assert state["metadata_requests"] == 0
    assert all(auth is None for _, _, auth in state["storage_requests"])
