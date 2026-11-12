"""Remote page previews use real PDF rendering and bounded, authenticated source access."""

from __future__ import annotations

import http.server
import threading
from urllib.parse import unquote

import pyarrow as pa
import pytest
from chowder._display import _document_sources as sources
from chowder._display._api import _render_table_html
from chowder.pdf.rendering import _PdfDocumentRenderSession

from tests._hf_repository_stubs import configure_worker
from tests.test_display_documents import (
    _CROPBOX_PDF,
    _MULTI_PAGE_PDF,
    _ONE_PAGE_PDF,
    _embedded_image,
    _page_table,
    _source_cell,
)


@pytest.fixture
def pdf_origin():
    payloads = {"/report.pdf": _MULTI_PAGE_PDF.read_bytes()}
    requests: list[tuple[str, str, str | None]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, *, body: bool):
            path = unquote(self.path)
            requests.append((self.command, path, self.headers.get("Authorization")))
            if path == "/denied.pdf":
                self.send_error(403)
                return
            if path not in payloads:
                self.send_error(404)
                return
            payload = payloads[path]
            if body and path == "/changed.pdf":
                self.send_error(412)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("ETag", '"pdf-v1"')
            self.end_headers()
            if body:
                assert self.headers.get("If-Match") == '"pdf-v1"'
                self.wfile.write(payload)

        def do_HEAD(self):
            self.respond(body=False)

        def do_GET(self):
            self.respond(body=True)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", payloads, requests
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


@pytest.mark.parametrize("backend", ["arrow", "batch", "pandas", "polars"])
def test_http_preview_matches_local_with_bbox_and_reuses_document(pdf_origin, backend):
    origin, _payloads, requests = pdf_origin
    table = _page_table(f"{origin}/report.pdf", page_numbers=(1, 2))
    if backend == "batch":
        table = table.to_batches()[0]
    elif backend == "pandas":
        table = table.to_pandas()
    elif backend == "polars":
        table = pytest.importorskip("polars").from_arrow(table)
    rendered = _render_table_html(table)
    local = _render_table_html(_page_table(_MULTI_PAGE_PDF, page_numbers=(1, 2)))
    assert rendered.count('<img class="chowder-image"') == 2
    assert _embedded_image(rendered).tobytes() == _embedded_image(local).tobytes()
    assert [method for method, *_ in requests] == ["HEAD", "GET"]


def test_remote_cropbox_preview_matches_local(pdf_origin):
    origin, payloads, _requests = pdf_origin
    payloads["/crop.pdf"] = _CROPBOX_PDF.read_bytes()
    remote = _render_table_html(_page_table(f"{origin}/crop.pdf"))
    local = _render_table_html(_page_table(_CROPBOX_PDF))
    assert _embedded_image(remote).tobytes() == _embedded_image(local).tobytes()


def test_remote_source_key_is_literal_not_a_glob_or_double_decoded(pdf_origin):
    origin, payloads, requests = pdf_origin
    key = "/report %20#?[1]*.pdf"
    payloads[key] = _ONE_PAGE_PDF.read_bytes()
    rendered = _render_table_html(_page_table(origin + key))
    assert '<img class="chowder-image"' in rendered
    assert [path for _method, path, _auth in requests] == [key, key]


@pytest.mark.parametrize("options", [{"max_rows": 0}, {"max_columns": 2}])
def test_hidden_remote_pages_do_not_access_source(pdf_origin, options):
    origin, _payloads, requests = pdf_origin
    _render_table_html(_page_table(f"{origin}/report.pdf"), **options)
    assert requests == []


def test_row_limit_precedes_remote_source_acquisition(pdf_origin):
    origin, _payloads, requests = pdf_origin
    table = pa.concat_tables(
        [_page_table(f"{origin}/report.pdf"), _page_table(f"{origin}/missing.pdf")]
    )
    rendered = _render_table_html(table, max_rows=1)
    assert '<img class="chowder-image"' in rendered
    assert all(path == "/report.pdf" for _method, path, _auth in requests)


@pytest.mark.parametrize("key", ["missing", "denied", "corrupt", "changed"])
def test_remote_failure_is_cell_local_and_not_retried(pdf_origin, key):
    origin, payloads, requests = pdf_origin
    payloads["/corrupt.pdf"] = b"not a PDF"
    payloads["/changed.pdf"] = _ONE_PAGE_PDF.read_bytes()
    table = pa.concat_tables(
        [
            _page_table(f"{origin}/{key}.pdf", page_numbers=(1, 2)),
            _page_table(f"{origin}/report.pdf"),
        ]
    )
    rendered = _render_table_html(table)
    assert rendered.count("PDF page image omitted · remote source unavailable") == 2
    assert rendered.count('<img class="chowder-image"') == 1
    assert sum(method == "HEAD" and path == f"/{key}.pdf" for method, path, _ in requests) == 1


def test_source_byte_limit_precedes_get(pdf_origin, monkeypatch):
    origin, _payloads, requests = pdf_origin
    monkeypatch.setattr(sources, "_MAX_REMOTE_PDF_BYTES", 1)
    cell = _source_cell(_render_table_html(_page_table(f"{origin}/report.pdf")))
    assert "remote PDF exceeds source byte limit" in cell
    assert [method for method, *_ in requests] == ["HEAD"]


def test_configured_file_limit_is_respected(pdf_origin, monkeypatch):
    origin, _payloads, requests = pdf_origin
    monkeypatch.setenv("CHOWDER_MAX_FILE_MB", "0.000001")
    rendered = _render_table_html(_page_table(f"{origin}/report.pdf"))
    assert "remote PDF exceeds source byte limit" in rendered
    assert [method for method, *_ in requests] == ["HEAD"]


def test_display_byte_budget_counts_acquisitions(pdf_origin, monkeypatch):
    origin, payloads, requests = pdf_origin
    payloads["/second.pdf"] = payloads["/report.pdf"]
    monkeypatch.setattr(sources, "_MAX_TOTAL_REMOTE_PDF_BYTES", len(payloads["/report.pdf"]))
    table = pa.concat_tables(
        [_page_table(f"{origin}/report.pdf"), _page_table(f"{origin}/second.pdf")]
    )
    rendered = _render_table_html(table)
    assert rendered.count('<img class="chowder-image"') == 1
    assert "display remote-PDF byte budget reached" in rendered
    assert [method for method, *_ in requests] == ["HEAD", "GET"]


@pytest.mark.parametrize("kind", ["datasets", "buckets"])
def test_hf_literal_resolution_in_worker_and_native_authenticated_fetch(
    pdf_origin, tmp_path, monkeypatch, kind
):
    origin, payloads, requests = pdf_origin
    source = f"hf://{kind}/org/repo/report.pdf"
    url_path = (
        "/buckets/org/repo/resolve/report.pdf"
        if kind == "buckets"
        else "/datasets/org/repo/resolve/main/report.pdf"
    )
    payloads[url_path] = payloads["/report.pdf"]
    monkeypatch.setenv("HF_TOKEN", "preview-test-token")
    configure_worker(
        tmp_path,
        monkeypatch,
        f"""
import huggingface_hub as hub
from huggingface_hub.hf_file_system import (
    HfFileSystemResolvedBucketPath, HfFileSystemResolvedRepositoryPath,
)
class FS:
    endpoint = {origin!r}
    def resolve_path(self, path):
        assert path == {source!r}
        if {kind!r} == 'buckets':
            return HfFileSystemResolvedBucketPath(path='report.pdf', bucket_id='org/repo')
        return HfFileSystemResolvedRepositoryPath(
            repo_type='dataset', repo_id='org/repo', revision='main', path_in_repo='report.pdf',
        )
    def glob(self, *args, **kwargs):
        raise AssertionError('preview must not enumerate files')
    find = glob
    url = glob
    isdir = glob
    ls = glob
    read_bytes = glob
hub.HfFileSystem = FS
""",
    )
    rendered = _render_table_html(_page_table(source))
    assert '<img class="chowder-image"' in rendered
    assert source in rendered
    assert "preview-test-token" not in rendered
    assert [auth for *_rest, auth in requests] == ["Bearer preview-test-token"] * 2


@pytest.mark.parametrize("failure", ["budget", "oversize", "denied", "corrupt", "local-missing"])
def test_failed_replacement_preserves_cached_remote_pages(
    pdf_origin, monkeypatch, tmp_path, failure
):
    origin, payloads, requests = pdf_origin
    data = _MULTI_PAGE_PDF.read_bytes()
    tables = []
    for index in range(4):
        payloads[f"/{index}.pdf"] = data
        tables.append(_page_table(f"{origin}/{index}.pdf"))
    failed_source = f"{origin}/failure.pdf"
    if failure == "budget":
        monkeypatch.setattr(sources, "_MAX_TOTAL_REMOTE_PDF_BYTES", len(data) * 4)
        payloads["/failure.pdf"] = data
    elif failure == "oversize":
        monkeypatch.setattr(sources, "_MAX_REMOTE_PDF_BYTES", len(data))
        payloads["/failure.pdf"] = data + b"\n"
    elif failure == "denied":
        failed_source = f"{origin}/denied.pdf"
    elif failure == "corrupt":
        payloads["/failure.pdf"] = b"not a PDF"
    else:
        failed_source = str(tmp_path / "missing.pdf")
    tables.append(_page_table(failed_source))
    tables.append(_page_table(f"{origin}/0.pdf", page_numbers=(2,)))

    rendered = _render_table_html(pa.concat_tables(tables))

    assert rendered.count('<img class="chowder-image"') == 5
    assert rendered.count("PDF page image omitted") == 1
    assert [(method, path) for method, path, _ in requests if path == "/0.pdf"] == [
        ("HEAD", "/0.pdf"),
        ("GET", "/0.pdf"),
    ]


def test_remote_session_lru_releases_payloads_and_documents(pdf_origin, monkeypatch):
    origin, payloads, requests = pdf_origin
    sessions = []
    real_enter = _PdfDocumentRenderSession.__enter__
    real_render = _PdfDocumentRenderSession.render_page_if_admitted

    def record(session):
        assert sum(item._document is not None for item in sessions) <= 4
        sessions.append(session)
        return real_enter(session)

    def render(session, *args, **kwargs):
        # Only the candidate-open step may have a fifth document; rendering retains four.
        assert sum(item._document is not None for item in sessions) <= 4
        return real_render(session, *args, **kwargs)

    monkeypatch.setattr(_PdfDocumentRenderSession, "__enter__", record)
    monkeypatch.setattr(_PdfDocumentRenderSession, "render_page_if_admitted", render)
    tables = []
    for index in range(5):
        payloads[f"/{index}.pdf"] = _ONE_PAGE_PDF.read_bytes()
        tables.append(_page_table(f"{origin}/{index}.pdf"))
    rendered = _render_table_html(pa.concat_tables(tables))
    assert rendered.count('<img class="chowder-image"') == 5
    assert len(requests) == 10
    assert len(sessions) == 5
    assert all(item._document is None and item._input == b"" for item in sessions)


def test_remote_cancellation_is_not_converted_to_preview_omission(monkeypatch):
    from chowder._cancel import QueryCancelledError

    def cancelled(*_args):
        raise QueryCancelledError("cancelled")

    monkeypatch.setattr(sources._DocumentSourceBudget, "read", cancelled)
    with pytest.raises(QueryCancelledError):
        _render_table_html(_page_table("hf://buckets/org/repo/report.pdf"))


def test_expired_aws_credentials_are_cell_local(monkeypatch):
    errors = pytest.importorskip("botocore.exceptions")
    from chowder.engine import _backends

    def expired(_uri):
        raise errors.TokenRetrievalError(provider="sso", error_msg="private credential details")

    monkeypatch.setattr(_backends, "_resolve_remote_config", expired)
    rendered = _render_table_html(_page_table("s3://bucket/report.pdf"))
    assert "remote source unavailable" in rendered
    assert "private credential details" not in rendered


def test_hf_worker_error_is_cell_local_and_does_not_disclose_provider_details(
    tmp_path, monkeypatch
):
    configure_worker(
        tmp_path,
        monkeypatch,
        """
import huggingface_hub as hub
class FS:
    def resolve_path(self, path):
        raise PermissionError('private provider diagnostic')
hub.HfFileSystem = FS
""",
    )
    rendered = _render_table_html(_page_table("hf://buckets/org/repo/report.pdf"))
    assert "remote source unavailable" in rendered
    assert "private provider diagnostic" not in rendered


def test_literal_hf_revision_with_slash_is_pinned_without_listing(monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub as hub
    from chowder.engine._backends import _hf_source_url
    from huggingface_hub.hf_file_system import HfFileSystemResolvedRepositoryPath

    resolved = HfFileSystemResolvedRepositoryPath(
        repo_type="dataset", repo_id="org/repo", revision="refs/convert/pdf", path_in_repo="a.pdf"
    )
    fs = SimpleNamespace(
        resolve_path=lambda _path: resolved, endpoint="https://huggingface.co", token="test-token"
    )
    calls = []

    def metadata(url, *, token):
        calls.append((url, token))
        return SimpleNamespace(commit_hash="a" * 40)

    monkeypatch.setattr(hub, "get_hf_file_metadata", metadata)
    url = _hf_source_url(
        fs, "hf://datasets/org/repo@refs%2Fconvert%2Fpdf/a.pdf", {}, literal_file=True
    )
    assert url == f"https://huggingface.co/datasets/org/repo/resolve/{'a' * 40}/a.pdf"
    assert calls == [
        (
            "https://huggingface.co/datasets/org/repo/resolve/refs%2Fconvert%2Fpdf/a.pdf",
            "test-token",
        )
    ]


@pytest.mark.parametrize(
    ("source", "normalized"),
    [
        ("gs://bucket/report.pdf", "gs://bucket/report.pdf"),
        (
            "az://account.blob.core.windows.net/container/report.pdf",
            "abfss://container@account.blob.core.windows.net/report.pdf",
        ),
        (
            "abfss://container@account.dfs.core.windows.net/report.pdf",
            "abfss://container@account.dfs.core.windows.net/report.pdf",
        ),
        ("https://example.test/report.pdf", "https://example.test/report.pdf"),
    ],
)
def test_remote_source_uses_shared_cloud_resolution(monkeypatch, source, normalized):
    from chowder import _native
    from chowder.engine import _backends

    data = _ONE_PAGE_PDF.read_bytes()
    config_calls = []

    def config(uri):
        config_calls.append(uri)
        return {"test-credential": "secret"}

    class Remote:
        @staticmethod
        def from_url(url, config):
            assert url == normalized
            assert config == {"test-credential": "secret"}
            return Remote()

        def head(self, uri):
            assert uri == normalized
            return (uri, len(data), '"version"', None, None)

        def get_pinned(self, listed):
            assert listed == (normalized, len(data), '"version"', None, None)
            return data

    monkeypatch.setattr(_native, "RemoteSource", Remote)
    monkeypatch.setattr(_backends, "_resolve_remote_config", config)
    rendered = _render_table_html(_page_table(source))
    assert '<img class="chowder-image"' in rendered
    assert config_calls == [normalized]
    assert "secret" not in rendered
