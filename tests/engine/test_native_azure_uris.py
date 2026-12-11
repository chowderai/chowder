"""Azure alias normalization for native source readers."""

import http.server
import re
import threading
from contextlib import contextmanager
from urllib.parse import urlsplit

import chowder
import pytest
from chowder.engine import _backends

from tests.engine.test_read_mcap import write_mcap
from tests.engine.test_read_tabular_directory import _write


@pytest.mark.parametrize("scheme, service", [("az", "blob"), ("azure", "dfs")])
@pytest.mark.parametrize(
    "kind, extension",
    [
        ("csv", "csv"),
        ("json", "jsonl"),
        ("parquet", "parquet"),
        ("mcap", "mcap"),
        ("text", "txt"),
    ],
)
def test_native_azure_alias_registers_and_scans_same_authority(
    scheme, service, kind, extension, tmp_path, monkeypatch
):
    filename = f"values.{extension}"
    file = tmp_path / filename
    if kind == "mcap":
        write_mcap(file)
    elif kind == "text":
        file.write_text("hello\n")
    else:
        _write(file, kind, 7)
    expected_path = f"/container/folder/{filename}"
    other_path = f"/other/folder/{filename}"
    objects = {expected_path: file.read_bytes()}
    if kind == "csv":
        objects[other_path] = b"v\n8\n"
    with _azure_peer(monkeypatch, objects) as (requests, _):
        host = f"acct.{service}.core.windows.net"
        uri = f"{scheme}://{host}{expected_path}"
        with chowder.Engine() as engine:
            table = engine.sql(f"SELECT * FROM read_{kind}('{uri}')").to_arrow_table()
            assert set(engine._native_stores_registered) == {f"abfss://container@{host}"}
            if kind in {"text", "mcap"}:
                assert set(table["source"].to_pylist()) == {uri}
            else:
                assert table.to_pylist() == [{"v": 7}]
            if kind == "csv":
                other_uri = f"{scheme}://{host}{other_path}"
                query = f"SELECT v FROM read_csv('{other_uri}') UNION ALL SELECT v FROM '{uri}'"
                rows = engine.sql(query).to_arrow_table().to_pylist()
                assert sorted(row["v"] for row in rows) == [7, 8]
                assert other_path in requests
        assert expected_path in requests


@contextmanager
def _azure_peer(monkeypatch, objects, listed=None, returned='"test-v1"'):
    requests = []
    matches = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, *, head):
            url = urlsplit(self.path)
            if url.path.rstrip("/") == "/container" and "comp=list" in url.query:
                blobs = "".join(
                    f"<Blob><Name>{path.removeprefix('/container/')}</Name><Properties>"
                    f"<Content-Length>{len(body)}</Content-Length>"
                    "<Content-Type>application/octet-stream</Content-Type>"
                    "<Last-Modified>Mon, 01 Jan 2024 00:00:00 GMT</Last-Modified>"
                    f"<Etag>{listed}</Etag></Properties></Blob>"
                    for path, body in objects.items()
                    if listed is not None
                )
                payload = (
                    f"<EnumerationResults><Blobs>{blobs}</Blobs></EnumerationResults>".encode()
                )
                self.send_response(200)
            elif url.path in objects:
                requests.append(url.path)
                if not head:
                    matches.append(self.headers.get("If-Match"))
                body = objects[url.path]
                payload = body
                byte_range = self.headers.get("Range") or self.headers.get("x-ms-range")
                if byte_range:
                    start, end = re.fullmatch(r"bytes=(\d+)-(\d*)", byte_range).groups()
                    first, last = int(start), int(end) if end else len(body) - 1
                    payload = body[first : last + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {first}-{last}/{len(body)}")
                else:
                    self.send_response(200)
                self.send_header("Last-Modified", "Mon, 01 Jan 2024 00:00:00 GMT")
                self.send_header("ETag", returned)
            else:
                self.send_error(404)
                return
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if not head:
                self.wfile.write(payload)

        def do_HEAD(self):
            self.respond(head=True)

        def do_GET(self):
            self.respond(head=False)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        config = {
            "azure_storage_endpoint": f"http://127.0.0.1:{server.server_port}",
            "azure_allow_http": "true",
            "azure_skip_signature": "true",
        }
        monkeypatch.setattr(_backends, "_resolve_remote_config", lambda _uri: config)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield requests, matches
        finally:
            server.shutdown()
            thread.join(timeout=5)


@pytest.mark.parametrize("scheme, service", [("az", "blob"), ("azure", "dfs")])
@pytest.mark.parametrize("suffix", ["", "*.parquet"], ids=["directory", "glob"])
@pytest.mark.parametrize("listed", ["0xABC", '"0xABC"'], ids=["bare", "quoted"])
def test_azure_parquet_listing_etag(scheme, service, suffix, listed, tmp_path, monkeypatch):
    file = tmp_path / "values.parquet"
    _write(file, "parquet", 7)
    objects = {"/container/folder/values.parquet": file.read_bytes()}
    uri = f"{scheme}://acct.{service}.core.windows.net/container/folder/{suffix}"
    with (
        _azure_peer(monkeypatch, objects, listed, '"0xABC"') as (_, matches),
        chowder.Engine() as engine,
    ):
        source = f"read_parquet('{uri}')"
        assert engine.sql(f"SELECT * FROM {source}").to_arrow_table().to_pylist() == [{"v": 7}]
        assert matches and set(matches) == {'"0xABC"'}
        matches.clear()
        assert engine.sql(f"SELECT count(*) AS n FROM {source}").to_arrow_table().to_pylist() == [
            {"n": 1}
        ]
        assert not matches


def test_azure_parquet_rejects_changed_listing_etag(tmp_path, monkeypatch):
    file = tmp_path / "values.parquet"
    _write(file, "parquet", 7)
    objects = {"/container/folder/values.parquet": file.read_bytes()}
    # The peer ignores If-Match and returns a different version of the same size.
    with (
        _azure_peer(monkeypatch, objects, "0xABC", '"0xDEF"') as (_, matches),
        chowder.Engine() as engine,
    ):
        with pytest.raises(chowder.SQLPlanningError, match="precondition"):
            engine.sql(
                "SELECT * FROM read_parquet('az://acct.blob.core.windows.net/container/folder/')"
            )
        assert matches and set(matches) == {'"0xABC"'}
