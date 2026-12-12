"""Azure alias normalization for native source readers."""

import http.server
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from urllib.parse import urlsplit

import chowder
import pytest
from chowder.engine import _backends

from tests.engine.test_read_mcap import write_mcap
from tests.engine.test_read_tabular_directory import _write
from tests.engine.test_tabular_freshness import _parquet_bytes, _same_size_parquet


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
def _azure_peer(monkeypatch, objects, listed=None, returned='"test-v1"', *, gate=None):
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
                if gate is not None:
                    gate(head, len(matches))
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


_BLOB = "/container/folder/values.parquet"
_SELECT = f"SELECT * FROM read_parquet('az://acct.blob.core.windows.net{_BLOB}')"


def test_parquet_schema_is_scoped_to_the_registered_store(monkeypatch):
    first = _parquet_bytes([1], column="a")
    second = _parquet_bytes([2, 3, 4], column="b")
    assert len(first) != len(second)
    with chowder.Engine() as engine, _azure_peer(monkeypatch, {_BLOB: first}):
        assert engine.sql(_SELECT).to_arrow_table().to_pylist() == [{"a": 1}]
        with _azure_peer(monkeypatch, {_BLOB: second}):
            assert engine.sql(_SELECT).to_arrow_table().to_pylist() == [
                {"b": 2},
                {"b": 3},
                {"b": 4},
            ]


def test_parquet_footer_is_scoped_to_the_registered_store(monkeypatch):
    first, second = _same_size_parquet([1, 2, 3], [4, 5, 6, 7])
    count = _SELECT.replace("*", "count(*) AS n")
    with chowder.Engine() as engine, _azure_peer(monkeypatch, {_BLOB: first}):
        saved = engine.sql(count)
        assert saved.to_arrow_table().to_pylist() == [{"n": 3}]
        with _azure_peer(monkeypatch, {_BLOB: second}) as (_, gets):
            assert engine.sql(count).to_arrow_table().to_pylist() == [{"n": 4}]
            assert len(gets) == 1
            gets.clear()
            assert saved.to_arrow_table().to_pylist() == [{"n": 4}]
            assert not gets


@pytest.mark.parametrize("replacement", ['"A"', '"B"'], ids=["same-etag", "different-etag"])
@pytest.mark.parametrize("pause", ["preflight", "head", "data"])
def test_parquet_execution_keeps_its_store(monkeypatch, replacement, pause):
    # Switch after registration, during discovery or during a data read. B's query
    # must finish independently, even when both servers reuse the same validator.
    started, resume = threading.Event(), threading.Event()

    if pause == "preflight":
        register = chowder.Engine._register_native_source_stores

        def pause_after_registration(self, query, **kwargs):
            register(self, query, **kwargs)
            if query == _SELECT:
                started.set()
                assert resume.wait(15)

        monkeypatch.setattr(
            chowder.Engine, "_register_native_source_stores", pause_after_registration
        )

    def gate(head, get_number):
        if (pause == "head" and head) or (pause == "data" and not head and get_number == 2):
            started.set()
            assert resume.wait(15)

    other = _BLOB.replace("values", "other")
    with (
        chowder.Engine() as engine,
        _azure_peer(monkeypatch, {_BLOB: _parquet_bytes([1])}, returned='"A"', gate=gate) as (_, a),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        pending = pool.submit(lambda: engine.sql(_SELECT).to_arrow_table().to_pylist())
        try:
            assert started.wait(10)
            objects = {_BLOB: _parquet_bytes([2]), other: _parquet_bytes([3])}
            with _azure_peer(monkeypatch, objects, returned=replacement) as (requests, _):
                try:
                    assert engine.sql(
                        _SELECT.replace("values", "other")
                    ).to_arrow_table().to_pylist() == [{"v": 3}]
                finally:
                    resume.set()
                assert pending.result(timeout=10) == [{"v": 1}]
                assert a and set(a) == {'"A"'}
                assert _BLOB not in requests
        finally:
            resume.set()


@pytest.mark.parametrize(
    "kind, first, renamed, replacement",
    [
        ("csv", b"a\n1\n", b"b\n2\n", b"a\n3\n"),
        ("json", b'{"a":1}\n', b'{"b":2}\n', b'{"a":3}\n'),
        (
            "parquet",
            _parquet_bytes([1], column="a"),
            _parquet_bytes([2], column="b"),
            _parquet_bytes([3], column="a"),
        ),
    ],
)
def test_lazy_scan_keeps_planning_store_until_next_execution(
    monkeypatch, kind, first, renamed, replacement
):
    # engine.sql plans the first execution. Reading is deferred until the first
    # poll, so we can force a switch without timing assumptions or worker threads.
    path = f"/container/folder/values.{kind}"
    other = path.replace("values", "other")
    query = f"SELECT * FROM read_{kind}('az://acct.blob.core.windows.net{path}')"
    with chowder.Engine() as engine, _azure_peer(monkeypatch, {path: first}):
        saved = engine.sql(query)
        objects = {path: renamed, other: renamed}
        with _azure_peer(monkeypatch, objects) as (requests, _):
            assert engine.sql(query.replace("values", "other")).to_arrow_table().to_pylist() == [
                {"b": 2}
            ]
            assert saved.to_arrow_table().to_pylist() == [{"a": 1}]
            assert path not in requests

        # A saved relation keeps its schema, but re-executing it binds the current client.
        with _azure_peer(monkeypatch, {path: replacement}):
            assert engine.sql(query).to_arrow_table().to_pylist() == [{"a": 3}]
            assert saved.to_arrow_table().to_pylist() == [{"a": 3}]


@pytest.mark.parametrize("via_view", [False, True], ids=["create", "replace-from-view"])
@pytest.mark.parametrize(
    "kind, first, second",
    [
        ("csv", b"a\n1\n", b"b\n2\n"),
        ("json", b'{"a":1}\n', b'{"b":2}\n'),
        ("parquet", _parquet_bytes([1], column="a"), _parquet_bytes([2], column="b")),
    ],
)
def test_ctas_keeps_discovery_store_during_eager_collection(
    monkeypatch, kind, first, second, via_view
):
    path = f"/container/folder/values.{kind}"
    other = path.replace("values", "other")
    query = f"SELECT * FROM read_{kind}('az://acct.blob.core.windows.net{path}')"
    started, resume = threading.Event(), threading.Event()
    armed = False

    def gate(head, _):
        if armed and head:
            started.set()
            assert resume.wait(15)

    with (
        chowder.Engine() as engine,
        _azure_peer(monkeypatch, {path: first}, gate=gate),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        statement = f"CREATE TABLE captured AS {query}"
        if via_view:
            # No URI in the statement. The source binds only when DataFusion
            # plans the view inside the eager execution context.
            engine.sql(f"CREATE VIEW source_view AS {query}").close()
            engine.sql("CREATE TABLE captured AS SELECT 0 AS a").close()
            statement = "CREATE OR REPLACE TABLE captured AS SELECT * FROM source_view"
        armed = True
        pending = pool.submit(lambda: engine.sql(statement).close())
        try:
            assert started.wait(10)
            with _azure_peer(monkeypatch, {path: second, other: second}) as (requests, _):
                try:
                    assert engine.sql(
                        query.replace("values", "other")
                    ).to_arrow_table().to_pylist() == [{"b": 2}]
                finally:
                    resume.set()
                pending.result(timeout=10)
                assert engine.sql("SELECT * FROM captured").to_arrow_table().to_pylist() == [
                    {"a": 1}
                ]
                assert path not in requests
        finally:
            resume.set()
