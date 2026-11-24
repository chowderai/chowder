"""HTTP source URI validation during planning."""

import http.server
import threading
from urllib.parse import unquote, urlsplit

import chowder
import pytest

_TABULAR_READERS = ("csv", "json", "parquet", "mcap")
_READERS = ("images", "documents", "videos", "audio", "text", *_TABULAR_READERS)


@pytest.mark.parametrize("reader", _READERS)
@pytest.mark.parametrize("path", ["/*/file.ext?signature=abc", "", "?redirect=/file.ext"])
def test_http_sources_reject_globs_and_missing_paths_in_planning(reader, path):
    with (
        chowder.Engine() as engine,
        pytest.raises(Exception, match="HTTP sources must be a URL to a single file"),
    ):
        engine.sql(f"SELECT * FROM read_{reader}('https://example.invalid{path}')")


@pytest.mark.parametrize("reader", _TABULAR_READERS)
@pytest.mark.parametrize("path", ["/folder/", "/file[1].ext", "/file{x}.ext"])
def test_http_tabular_sources_reject_listing_paths_in_planning(reader, path):
    with (
        chowder.Engine() as engine,
        pytest.raises(Exception, match="HTTP sources must be a URL to a single file"),
    ):
        engine.sql(f"SELECT * FROM read_{reader}('https://example.invalid{path}')")


@pytest.mark.parametrize("path", ["/*/file.jpg", "", "/file[1].csv", "/file{x}.parquet"])
def test_bare_http_sources_reject_unsupported_paths_in_planning(path):
    with (
        chowder.Engine() as engine,
        pytest.raises(Exception, match="HTTP sources must be a URL to a single file"),
    ):
        engine.sql(f"SELECT * FROM 'http://example.invalid{path}'")


@pytest.mark.parametrize(
    ("path", "bare"),
    [
        ("/download/", False),
        ("/file[1].txt", False),
        ("/file[1].txt", True),
        ("/file{x}.txt", True),
    ],
)
def test_http_text_fetches_literal_paths(path, bare):
    payload = b"hello from HTTP\n"
    requests = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, *, head):
            request_path = unquote(urlsplit(self.path).path)
            requests.append((self.command, request_path))
            if request_path != path:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Last-Modified", "Mon, 01 Jan 2024 00:00:00 GMT")
            self.send_header("ETag", '"text-v1"')
            self.end_headers()
            if not head:
                self.wfile.write(payload)

        def do_HEAD(self):
            self.respond(head=True)

        def do_GET(self):
            self.respond(head=False)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            uri = f"http://127.0.0.1:{server.server_port}{path}"
            source = f"'{uri}'" if bare else f"read_text('{uri}')"
            with chowder.Engine() as engine:
                rows = engine.sql(f"SELECT content FROM {source}").to_arrow_table().to_pylist()
            assert rows == [{"content": "hello from HTTP"}]
            assert requests == [("HEAD", path), ("GET", path)]
        finally:
            server.shutdown()
            thread.join(timeout=5)
