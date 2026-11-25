"""Exercise GCS and Azure credential discovery against local storage and metadata peers."""

import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import chowder
import pytest
from chowder._native import RemoteSource, SQLPlanningError


def _list_page(cloud, names, more):
    if cloud == "gcs":
        objects = "".join(
            f"<Contents><Key>{name}</Key><Size>1</Size>"
            "<LastModified>2024-01-01T00:00:00Z</LastModified></Contents>"
            for name in names
        )
        marker = "<NextContinuationToken>next</NextContinuationToken>" if more else ""
        return f"<ListBucketResult>{objects}{marker}</ListBucketResult>".encode()
    objects = "".join(
        f"<Blob><Name>{name}</Name><Properties><Content-Length>1</Content-Length>"
        "<Content-Type>text/csv</Content-Type>"
        "<Last-Modified>Mon, 01 Jan 2024 00:00:00 GMT</Last-Modified></Properties></Blob>"
        for name in names
    )
    marker = "<NextMarker>next</NextMarker>" if more else ""
    return f"<EnumerationResults><Blobs>{objects}</Blobs>{marker}</EnumerationResults>".encode()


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

    state = {
        "discovery": "absent",
        "storage_requests": [],
        "metadata_requests": 0,
        "objects": {"public.csv": b"value\n42\n", "private.csv": b"value\n42\n"},
        "accept_adc": False,
        "sign_in_on_denial": False,
    }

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
            name = path.rsplit("/", 1)[-1]
            signed = auth == "Bearer test-token" or (
                state["accept_adc"] and auth and auth.startswith("Bearer ey")
            )
            if "comp" in query or "list-type" in query:
                prefix = query.get("prefix", [""])[0]
                if prefix == "private-dir/":
                    if signed:
                        self.respond(200, _list_page(cloud, ["private-dir/a.csv"], more=False))
                    else:
                        state["discovery"] = "signed"
                        self.respond(403)
                elif prefix == "paged/":
                    if signed:
                        state["page_resume"] = query.get("start-after", query.get("startFrom"))
                        names = (
                            ["paged/a.csv", "paged/b.csv"] if cloud == "azure" else ["paged/b.csv"]
                        )
                        self.respond(200, _list_page(cloud, names, more=False))
                    elif "continuation-token" in query or "marker" in query:
                        state["discovery"] = "signed"
                        self.respond(403)
                    else:
                        self.respond(200, _list_page(cloud, ["paged/a.csv"], more=True))
                elif prefix == "empty/" or (
                    state["sign_in_on_denial"] and prefix in state["objects"]
                ):
                    listing = (
                        b"<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>"
                        if cloud == "gcs"
                        else b"<EnumerationResults><Blobs/></EnumerationResults>"
                    )
                    self.respond(200, listing)
                else:
                    self.respond(403)
            elif name in state["objects"] and (name.startswith("public.") or signed):
                obj = state["objects"][name]
                headers = {"Last_Modified": "Mon, 01 Jan 2024 00:00:00 GMT", "ETag": '"v1"'}
                byte_range = self.headers.get("Range")
                if byte_range:
                    start, end = byte_range.removeprefix("bytes=").split("-")
                    first, last = int(start), int(end) if end else len(obj) - 1
                    headers["Content_Range"] = f"bytes {first}-{last}/{len(obj)}"
                    self.respond(206, obj[first : last + 1], **headers)
                else:
                    self.respond(200, obj, **headers)
            else:
                if state["sign_in_on_denial"]:
                    state["discovery"] = "signed"
                if cloud == "azure":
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


def test_object_only_public_reader_discovers_credentials_once(cloud_peer):
    from chowder.engine._backends import _open_remote_listing

    cloud, uri, state = cloud_peer
    public = f"{uri}/public.csv"
    source, entries = _open_remote_listing(public, {}, frozenset({"csv"}))
    assert [source.get_pinned(entry) for entry in entries] == [b"value\n42\n"]
    # A single GCS discovery tries both metadata addresses when credentials are absent.
    assert state["metadata_requests"] == (2 if cloud == "gcs" else 1)
    assert state["storage_requests"][0] == ("GET", "/bucket", None)
    assert state["storage_requests"][-1] == ("GET", "/bucket/public.csv", None)


def test_directory_scan_refreshes_after_a_denied_probe(cloud_peer):
    from chowder.engine._backends import _open_remote_listing

    cloud, uri, state = cloud_peer
    _, entries = _open_remote_listing(f"{uri}/private-dir/", {}, frozenset({"csv"}))
    # Opening the reader does the probe. Consuming the listing may refresh credentials.
    lookups = 2 if cloud == "gcs" else 1
    assert state["metadata_requests"] == lookups
    assert [entry[0] for entry in entries] == [f"{uri}/private-dir/a.csv"]
    assert state["metadata_requests"] == lookups + 1


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
def test_private_denial_and_later_managed_credentials(cloud_peer, kind):
    cloud, uri, state = cloud_peer
    if kind == "json":
        content = b'{"value": 42}\n'
    elif kind == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        out = io.BytesIO()
        pq.write_table(pa.table({"value": [42]}), out)
        content = out.getvalue()
    else:
        content = b"value\n42\n"
    state["objects"].update({f"public.{kind}": content, f"private.{kind}": content})

    private = f"{uri}/private.{kind}"
    public = f"{uri}/public.{kind}"
    expected = [{"value": 42}]
    with chowder.Engine() as engine:
        read = getattr(engine, f"read_{kind}")
        assert read(public).to_arrow_table().to_pylist() == expected
        lookups = state["metadata_requests"]
        assert lookups == (2 if cloud == "gcs" else 1)
        assert read(public).to_arrow_table().to_pylist() == expected
        assert state["metadata_requests"] == lookups

        with pytest.raises(
            SQLPlanningError, match=r"Anonymous access was denied.*require authentication"
        ):
            read(private).to_arrow_table()
        assert state["metadata_requests"] == 2 * lookups
        state["discovery"] = "failure"
        with pytest.raises(SQLPlanningError, match="metadata service rejected the token request"):
            read(private).to_arrow_table()

        state["discovery"] = "signed"
        assert read(private).to_arrow_table().to_pylist() == expected
        assert state["storage_requests"][-1][2] == "Bearer test-token"
        lookups = state["metadata_requests"]
        assert read(private).to_arrow_table().to_pylist() == expected
        assert state["metadata_requests"] == lookups


@pytest.mark.parametrize("cloud_peer", ["gcs"], indirect=True)
def test_signed_retry_picks_up_new_gcs_adc_file(cloud_peer, tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    _, uri, state = cloud_peer
    adc_dir = tmp_path / ("gcloud" if os.name == "nt" else ".config/gcloud")
    public, private = f"{uri}/public.csv", f"{uri}/private.csv"
    with chowder.Engine() as engine:
        assert engine.read_csv(public).to_arrow_table().num_rows == 1
        lookups = state["metadata_requests"]
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pem = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        adc_dir.mkdir(parents=True)
        (adc_dir / "application_default_credentials.json").write_text(
            json.dumps(
                {
                    "type": "service_account",
                    "private_key": pem.decode(),
                    "private_key_id": "local-test-key",
                    "client_email": "local-test@example.invalid",
                }
            )
        )
        state["accept_adc"] = True
        assert engine.read_csv(private).to_arrow_table().num_rows == 1
    assert state["metadata_requests"] == lookups
    assert state["storage_requests"][-1][2].startswith("Bearer ey")


@pytest.mark.parametrize("cloud_peer", ["azure"], indirect=True)
def test_azure_environment_credentials_added_mid_session(cloud_peer, monkeypatch):
    _, uri, state = cloud_peer
    public, private = f"{uri}/public.csv", f"{uri}/private.csv"
    source = RemoteSource(public)
    with chowder.Engine() as engine:
        assert engine.read_csv(public).to_arrow_table().num_rows == 1
        assert source.head(public)[1] > 0
        lookups = state["metadata_requests"]
        monkeypatch.setenv("AZURE_STORAGE_TOKEN", "test-token")
        assert engine.read_csv(private).to_arrow_table().num_rows == 1
        assert source.get_pinned(source.head(private)) == b"value\n42\n"
    assert state["metadata_requests"] == lookups
    assert state["storage_requests"][-1][2] == "Bearer test-token"


@pytest.mark.parametrize(
    "reader,extension",
    [
        ("read_text", "txt"),
        ("read_documents", "pdf"),
        ("read_images", "png"),
    ],
)
def test_remote_source_readers_recover_from_denied_head(cloud_peer, reader, extension):
    from PIL import Image

    _, uri, state = cloud_peer
    if extension == "pdf":
        content = (Path(__file__).parents[1] / "data" / "synthetic-text-one-page.pdf").read_bytes()
    elif extension == "png":
        out = io.BytesIO()
        Image.new("RGB", (8, 8)).save(out, format="PNG")
        content = out.getvalue()
    else:
        content = b"hello\n"
    name = f"private.{extension}"
    state["objects"][name] = content
    state["sign_in_on_denial"] = True
    with chowder.Engine() as engine:
        result = engine.sql(f"SELECT source FROM {reader}('{uri}/{name}')").to_arrow_table()
    assert result.to_pylist() == [{"source": f"{uri}/{name}"}]
    assert ("HEAD", f"/bucket/{name}", None) in state["storage_requests"]
    assert ("HEAD", f"/bucket/{name}", "Bearer test-token") in state["storage_requests"]


def test_listing_resumes_after_a_denied_page(cloud_peer):
    _, uri, state = cloud_peer
    source = RemoteSource(f"{uri}/paged/*.csv")
    assert [obj[0] for obj in source] == [f"{uri}/paged/a.csv", f"{uri}/paged/b.csv"]
    assert state["page_resume"] == ["paged/a.csv"]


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
        assert all(auth is None for _, _, auth in state["storage_requests"])
        response = json.dumps(
            {
                "accessToken": "test-token",
                "expiresOn": "2099-01-01 00:00:00.000000",
                "tokenType": "Bearer",
            }
        )
        cli.write_text(f"#!/bin/sh\nprintf '%s\\n' '{response}'\n")
        assert engine.read_csv(f"{uri}/private.csv").to_arrow_table().to_pylist() == [{"value": 42}]
    assert state["metadata_requests"] == 0
    assert state["storage_requests"][-1][2] == "Bearer test-token"
