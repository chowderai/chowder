"""S3 credential policy and source-read integration tests."""

from __future__ import annotations

import io
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import chowder
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from chowder.engine import _backends, _s3
from PIL import Image

from tests.arrow.test_media_stream import wav_bytes
from tests.test_display_documents import _ONE_PAGE_PDF


@pytest.fixture
def clean_aws(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("AWS_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


def test_forced_anonymous_never_resolves_credentials(clean_aws, monkeypatch):
    monkeypatch.setenv("AWS_SKIP_SIGNATURE", "true")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "a-partial-credential")
    monkeypatch.setattr(
        _backends, "_aws_creds_from_botocore", lambda: pytest.fail("credential discovery")
    )
    assert _backends._aws_config() == {
        "aws_skip_signature": "true",
        "chowder_s3_anonymous": "forced",
    }


@pytest.mark.parametrize(
    "value",
    ["true", "1", "on", "yes", "y", "TRUE", "YES", "false", "0", "off", "no", "n", "OFF", "NO"],
)
def test_skip_signature_accepts_object_store_boolean_spellings(clean_aws, monkeypatch, value):
    from chowder._display._document_sources import _preview_remote_config

    monkeypatch.setenv("AWS_SKIP_SIGNATURE", value)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ACCESS")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SECRET")
    monkeypatch.setattr(
        _backends, "_aws_creds_from_botocore", lambda: pytest.fail("credential chain")
    )
    config = _preview_remote_config("s3://bucket/doc.pdf")
    forced = value.lower() in {"true", "1", "on", "yes", "y"}
    assert config["aws_skip_signature"] == ("true" if forced else "false")
    assert (config.get("chowder_s3_anonymous") == "forced") == forced


@pytest.mark.parametrize("value", ["", "not-a-boolean"])
def test_invalid_skip_signature_remains_a_configuration_error_and_preview_is_bounded(
    clean_aws, monkeypatch, value
):
    from chowder._display._document_sources import _preview_remote_config

    monkeypatch.setenv("AWS_SKIP_SIGNATURE", value)
    with pytest.raises(ValueError, match="AWS_SKIP_SIGNATURE"):
        _backends._aws_config()
    with pytest.raises(OSError, match="remote source credentials unavailable: AWS_SKIP_SIGNATURE"):
        _preview_remote_config("s3://bucket/doc.pdf")


def test_false_skip_signature_allows_automatic_fallback(clean_aws, monkeypatch):
    monkeypatch.setenv("AWS_SKIP_SIGNATURE", "false")
    monkeypatch.setattr(_backends, "_aws_creds_from_botocore", lambda: None)
    assert _backends._aws_config() == {
        "aws_skip_signature": "true",
        "chowder_s3_anonymous": "fallback",
    }


def test_preview_does_not_copy_arbitrary_provider_error_text(clean_aws, monkeypatch):
    from chowder._display._document_sources import _preview_remote_config

    def fail():
        raise ValueError("provider-sensitive-detail")

    monkeypatch.setattr(_backends, "_aws_creds_from_botocore", fail)
    with pytest.raises(OSError) as caught:
        _preview_remote_config("s3://bucket/doc.pdf")
    assert str(caught.value) == "remote source credentials unavailable"
    assert isinstance(caught.value.__cause__, ValueError)


def test_unknown_registry_kind_preserves_backend_value_error():
    registry = _backends.SourceRegistry(_backends.LocalBackend(cache_dir=None))
    with pytest.raises(ValueError, match="unknown source kind"):
        registry.make("unknown", "data.any")


@pytest.mark.parametrize("forced", [False, True])
def test_anonymous_access_retains_profile_region(clean_aws, monkeypatch, tmp_path, forced):
    (tmp_path / "config").write_text("[default]\nregion = ap-southeast-2\n")
    if forced:
        monkeypatch.setenv("AWS_SKIP_SIGNATURE", "yes")
        monkeypatch.setattr(
            _backends, "_aws_creds_from_botocore", lambda: pytest.fail("credential chain")
        )
    assert _backends._aws_config()["aws_region"] == "ap-southeast-2"
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    assert _backends._aws_config()["aws_region"] == "eu-west-1"


@pytest.mark.parametrize("failure", ["sso", "profile", "partial"])
def test_provider_failures_never_become_anonymous(clean_aws, monkeypatch, failure):
    from botocore.exceptions import (
        PartialCredentialsError,
        ProfileNotFound,
        UnauthorizedSSOTokenError,
    )

    error = {
        "sso": UnauthorizedSSOTokenError(),
        "profile": ProfileNotFound(profile="missing"),
        "partial": PartialCredentialsError(provider="env", cred_var="AWS_SECRET_ACCESS_KEY"),
    }[failure]

    def fail():
        raise error

    monkeypatch.setattr(_backends, "_aws_creds_from_botocore", fail)
    with _s3.S3Access().scope("read_images"), pytest.raises(type(error)) as caught:
        _backends._resolve_remote_config("s3://bucket/key.jpg")
    assert caught.value is error
    assert caught.value.__notes__ == ["S3 reader: read_images"]


def test_missing_credentials_are_retried_next_query(clean_aws, monkeypatch):
    execution = [1]
    monkeypatch.setattr(_s3, "_execution_id", lambda: execution[0])
    calls = []
    result = [None]

    def lookup():
        calls.append(True)
        return result[0]

    monkeypatch.setattr(_backends, "_aws_creds_from_botocore", lookup)
    access = _s3.S3Access()
    with access.scope("read_images"):
        assert _backends._aws_config()["aws_skip_signature"] == "true"
        assert _backends._aws_config()["aws_skip_signature"] == "true"
        assert len(calls) == 1
        result[0] = {"aws_access_key_id": "profile", "aws_secret_access_key": "secret"}
        execution[0] = 2
        assert _backends._aws_config() == result[0]
        result[0] = None
        assert _backends._aws_config()["aws_skip_signature"] == "true"
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "env")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
        assert _backends._aws_config() == {}


def test_new_profile_file_is_visible_on_next_query(clean_aws, monkeypatch, tmp_path):
    execution = [1]
    monkeypatch.setattr(_s3, "_execution_id", lambda: execution[0])
    calls = []

    def lookup():
        calls.append(True)
        return None

    access = _s3.S3Access()
    access.credentials(lookup)
    (tmp_path / "credentials").write_text("[default]\n")
    access.credentials(lookup)
    assert len(calls) == 1
    execution[0] = 2
    access.credentials(lookup)
    assert len(calls) == 2


def test_slow_credential_provider_does_not_block_another_query(clean_aws, monkeypatch):
    monkeypatch.setattr(_s3, "_execution_id", threading.get_ident)
    access = _s3.S3Access()
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def slow():
        def lookup():
            entered.set()
            release.wait(5)
            return None

        access.credentials(lookup)

    def fast():
        access.credentials(lambda: {"aws_access_key_id": "role", "aws_secret_access_key": "secret"})
        finished.set()

    first = threading.Thread(target=slow)
    second = threading.Thread(target=fast)
    first.start()
    try:
        assert entered.wait(2)
        second.start()
        assert finished.wait(2), "a different query was blocked by the credential bookkeeping lock"
    finally:
        release.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)


def test_anonymous_logs_once_per_engine_bucket_and_mode(clean_aws, monkeypatch, caplog):
    monkeypatch.setattr(_backends, "_aws_creds_from_botocore", lambda: None)
    access = _s3.S3Access()
    with caplog.at_level(logging.INFO, logger="chowder.engine._s3"), access.scope("read_images"):
        for _ in range(3):
            _backends._resolve_remote_config("s3://bucket/private-key.jpg")
        monkeypatch.setenv("AWS_SKIP_SIGNATURE", "true")
        _backends._resolve_remote_config("s3://bucket/other-key.jpg")
    assert len(caplog.records) == 2
    assert "No AWS credentials found" in caplog.records[0].message
    assert "AWS_SKIP_SIGNATURE=true" in caplog.records[1].message
    assert "private-key" not in caplog.text
    assert "other-key" not in caplog.text


def test_unavailable_imds_total_lookup_is_bounded(clean_aws, monkeypatch):
    """Exercise botocore's real timeout/retry path."""
    release = threading.Event()
    calls = []

    class IMDS(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append(self.path)
            release.wait(5)
            self.close_connection = True

        do_PUT = do_GET

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), IMDS)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "false")
    monkeypatch.setenv(
        "AWS_EC2_METADATA_SERVICE_ENDPOINT", f"http://127.0.0.1:{server.server_port}"
    )
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    start = time.monotonic()
    try:
        assert _backends._aws_creds_from_botocore() is None
        assert time.monotonic() - start < 4.5
        assert 1 <= len(calls) <= 3
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join()


def test_explicit_imds_configuration_is_preserved(clean_aws, monkeypatch):
    import botocore.session

    monkeypatch.setenv("AWS_METADATA_SERVICE_TIMEOUT", "7")
    monkeypatch.setenv("AWS_METADATA_SERVICE_NUM_ATTEMPTS", "4")
    session = botocore.session.Session()
    monkeypatch.setattr(botocore.session, "Session", lambda: session)
    assert _backends._aws_creds_from_botocore() is None
    assert session.get_config_variable("metadata_service_timeout") == 7
    assert session.get_config_variable("metadata_service_num_attempts") == 4


class _Requests(list):
    """Requests seen by ``s3_peer``. ``signed_version_reads`` grants signed callers
    ``s3:GetObjectVersion``; ``s3:GetObject`` alone reads only the current object."""

    signed_version_reads = True


@pytest.fixture
def s3_peer(clean_aws, monkeypatch):
    """S3 endpoint with ranged reads and prefix-specific listing permissions."""
    image = io.BytesIO()
    Image.new("RGB", (16, 12), "red").save(image, format="JPEG")
    parquet = io.BytesIO()
    pq.write_table(pa.table({"v": [1, 2]}), parquet)
    objects = {
        "/bucket/image.jpg": image.getvalue(),
        "/bucket/data.parquet": parquet.getvalue(),
        "/bucket/data.csv": b"v\n1\n2\n",
        "/bucket/app.log": b"first\nsecond\n",
        "/bucket/listable-prefix": b"marker object",
        "/bucket/listable-prefix/image.jpg": image.getvalue(),
        "/bucket/doc.pdf": _ONE_PAGE_PDF.read_bytes(),
        "/bucket/audio.wav": wav_bytes(10),
    }
    requests = _Requests()

    class S3(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(
                (self.command, self.path, {k.lower(): v for k, v in self.headers.items()})
            )
            payload = objects.get(self.path)
            url = urlsplit(self.path)
            if (
                "versionId" in parse_qs(url.query)
                and self.headers.get("Authorization")
                and requests.signed_version_reads
            ):
                payload = objects.get(url.path)
            if self.path.startswith("/bucket?list-type=2&prefix=listable-prefix%2F"):
                payload = f"""<?xml version="1.0" encoding="UTF-8"?>
                <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
                  <Name>bucket</Name><IsTruncated>false</IsTruncated>
                  <Contents><Key>listable-prefix/image.jpg</Key>
                  <LastModified>2026-11-22T00:00:00.000Z</LastModified>
                  <ETag>"fixture"</ETag><Size>{len(image.getvalue())}</Size></Contents>
                </ListBucketResult>""".encode()
            if payload is None:
                missing_object = "missing" in self.path and "?list-type=" not in self.path
                self.send_response(404 if missing_object else 403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            size = len(payload)
            start, end = 0, size - 1
            range_header = self.headers.get("Range")
            if range_header:
                first, last = range_header.removeprefix("bytes=").split("-")
                if first:
                    start, end = int(first), min(int(last), end) if last else end
                else:
                    start = max(0, size - int(last))
                payload = payload[start : end + 1]
            self.send_response(206 if range_header else 200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Last-Modified", "Sun, 22 Nov 2026 00:00:00 GMT")
            self.send_header("ETag", '"fixture"')
            if range_header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)

        do_HEAD = do_GET

        def do_PUT(self):
            requests.append(
                (self.command, self.path, {k.lower(): v for k, v in self.headers.items()})
            )
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), S3)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("AWS_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("AWS_ALLOW_HTTP", "true")
    try:
        yield requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def versioned_s3_peer(s3_peer, monkeypatch):
    """GetObject is public; version-specific GETs require authenticated access."""
    original = BaseHTTPRequestHandler.send_header

    def send_header(handler, key, value):
        original(handler, key, value)
        if key == "ETag":
            original(handler, "x-amz-version-id", "current-version")

    monkeypatch.setattr(BaseHTTPRequestHandler, "send_header", send_header)
    return s3_peer


@pytest.mark.parametrize("mode", ["fallback", "forced", "signed"])
@pytest.mark.parametrize(
    "reader,key,projection",
    [
        ("read_images", "image.jpg", "width"),
        ("read_documents", "doc.pdf", "page_count"),
        ("read_audio", "audio.wav", "window_number"),
        ("read_text", "app.log", "content"),
        ("read_parquet", "data.parquet", "v"),
    ],
)
def test_versioned_public_objects_keep_current_object_permissions(
    versioned_s3_peer, monkeypatch, mode, reader, key, projection
):
    if mode == "signed":
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ACCESS")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SECRET")
    if mode == "forced":
        monkeypatch.setenv("AWS_SKIP_SIGNATURE", "true")
    with chowder.Engine() as engine:
        assert (
            engine.sql(f"SELECT {projection} FROM {reader}('s3://bucket/{key}')")
            .to_arrow_table()
            .num_rows
            > 0
        )
    gets = [
        (path, headers)
        for method, path, headers in versioned_s3_peer
        if method == "GET" and "list-type" not in path
    ]
    assert gets
    if mode != "signed":
        assert all("versionId" not in path for path, _ in gets)
        if reader != "read_parquet":
            assert all(headers.get("if-match") == '"fixture"' for _, headers in gets)
    elif reader in {"read_images", "read_documents", "read_audio"}:
        assert all("versionId=current-version" in path for path, _ in gets)


@pytest.mark.parametrize(
    "query,expected",
    [
        ("SELECT v FROM read_parquet('s3://bucket/data.parquet')", [{"v": 1}, {"v": 2}]),
        ("SELECT count(*) AS n FROM read_parquet('s3://bucket/data.parquet')", [{"n": 2}]),
    ],
)
def test_signed_parquet_reads_need_only_current_object_permission(
    versioned_s3_peer, monkeypatch, query, expected
):
    """A caller allowed ``s3:GetObject`` but not ``s3:GetObjectVersion`` reads the current
    object of a versioned bucket. Reads are validated by ETag, not by version ID."""
    versioned_s3_peer.signed_version_reads = False
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ACCESS")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SECRET")
    with chowder.Engine() as engine:
        assert engine.sql(query).to_arrow_table().to_pylist() == expected
    gets = [path for method, path, _ in versioned_s3_peer if method == "GET"]
    assert gets
    assert all("versionId" not in path for path in gets), gets


@pytest.mark.parametrize("changed_etag", ['"replacement"', None])
def test_versioned_anonymous_reads_reject_changed_or_missing_etags(
    versioned_s3_peer, monkeypatch, changed_etag
):
    from chowder._native import RemoteSource

    original = BaseHTTPRequestHandler.send_header

    def send_header(handler, key, value):
        if handler.command == "GET" and key == "ETag":
            if changed_etag is None:
                return
            value = changed_etag
        original(handler, key, value)

    monkeypatch.setattr(BaseHTTPRequestHandler, "send_header", send_header)
    uri = "s3://bucket/image.jpg"
    source = RemoteSource(uri, _backends._resolve_remote_config(uri))
    listed = source.head(uri)
    assert listed[3] is None
    with pytest.raises(OSError, match=r"(?i)(precondition|pinned identity)"):
        source.get_pinned(listed)


def test_anonymous_store_honors_an_explicit_version_request(versioned_s3_peer):
    from chowder._native import RemoteSource

    uri = "s3://bucket/image.jpg"
    source = RemoteSource(uri, _backends._resolve_remote_config(uri))
    listed = list(source.head(uri))
    listed[3] = "requested-version"
    with pytest.raises(OSError, match="No AWS credentials found"):
        source.get_pinned(tuple(listed))
    assert any("versionId=requested-version" in path for _, path, _ in versioned_s3_peer)


def test_versioned_anonymous_ranges_reject_replacement_between_reads(
    versioned_s3_peer, monkeypatch
):
    from chowder._native import RemoteSource

    uri = "s3://bucket/image.jpg"
    source = RemoteSource(uri, _backends._resolve_remote_config(uri))
    byte_source = source.open_byte_source(source.head(uri))
    reader = byte_source.open_reader(8)
    original = BaseHTTPRequestHandler.send_header

    def send_header(handler, key, value):
        if handler.command == "GET" and key == "ETag":
            value = '"replacement"'
        original(handler, key, value)

    try:
        assert len(reader.read(8)) == 8
        monkeypatch.setattr(BaseHTTPRequestHandler, "send_header", send_header)
        reader.seek(16)
        with pytest.raises(OSError, match=r"(?i)(precondition|pinned identity)"):
            reader.read(8)
    finally:
        reader.close()
        byte_source.close()


@pytest.mark.parametrize(
    "reader,key,projection",
    [
        ("read_images", "image.jpg", "source, format, width, height"),
        ("read_parquet", "data.parquet", "v"),
        ("read_documents", "doc.pdf", "source, page_count"),
    ],
)
@pytest.mark.parametrize("mode", ["fallback", "forced", "forced_partial", "signed"])
def test_public_objects_sign_only_when_credentials_are_selected(
    s3_peer, monkeypatch, reader, key, projection, mode
):
    if mode in {"forced", "forced_partial", "signed"}:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "TESTACCESS")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "TESTSECRET")
    if mode.startswith("forced"):
        monkeypatch.setenv("AWS_SKIP_SIGNATURE", "true")
    if mode == "forced_partial":
        monkeypatch.delenv("AWS_SECRET_ACCESS_KEY")
    with chowder.Engine() as engine:
        rows = engine.sql(
            f"SELECT {projection} FROM {reader}('s3://bucket/{key}')"
        ).to_arrow_table()
    assert rows.num_rows == (2 if reader == "read_parquet" else 1)
    assert s3_peer
    assert all(("authorization" in headers) == (mode == "signed") for _, _, headers in s3_peer)
    if reader == "read_parquet":
        assert not any("?list-type=" in path for _, path, _ in s3_peer)


@pytest.mark.parametrize(
    "reader,extension",
    [("read_images", "jpg"), ("read_parquet", "parquet"), ("read_documents", "pdf")],
)
@pytest.mark.parametrize("forced", [False, True])
def test_private_objects_explain_anonymous_mode(s3_peer, monkeypatch, reader, extension, forced):
    if forced:
        monkeypatch.setenv("AWS_SKIP_SIGNATURE", "true")
    message = "forced anonymous access" if forced else "No AWS credentials found"
    with chowder.Engine() as engine, pytest.raises(Exception, match=message) as error:
        engine.sql(f"SELECT * FROM {reader}('s3://bucket/private.{extension}')").to_arrow_table()
    assert reader in str(error.value)
    assert "aws sso login" in str(error.value)
    assert "read_documents" not in str(error.value) or reader == "read_documents"


def test_existing_engine_switches_between_anonymous_signed_and_forced(s3_peer, monkeypatch):
    query = "SELECT v FROM read_parquet('s3://bucket/data.parquet')"
    with chowder.Engine() as engine:
        assert engine.sql(query).to_arrow_table().num_rows == 2
        assert all("authorization" not in headers for _, _, headers in s3_peer)
        s3_peer.clear()
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "NEWACCESS")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "NEWSECRET")
        assert engine.sql(query).to_arrow_table().num_rows == 2
        assert s3_peer and all("authorization" in headers for _, _, headers in s3_peer)
        s3_peer.clear()
        monkeypatch.setenv("AWS_SKIP_SIGNATURE", "true")
        assert engine.sql(query).to_arrow_table().num_rows == 2
        assert s3_peer and all("authorization" not in headers for _, _, headers in s3_peer)


def test_alternating_native_readers_reuse_bucket_store(s3_peer):
    class SessionProxy:
        def __init__(self, inner):
            self.inner = inner
            self.registrations = []

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def register_object_store(self, uri, config):
            self.registrations.append((uri, config))
            return self.inner.register_object_store(uri, config)

    with chowder.Engine() as engine:
        session = SessionProxy(engine._session)
        engine._session = session
        for kind in ["csv", "parquet", "csv"]:
            assert (
                engine.sql(f"SELECT v FROM read_{kind}('s3://bucket/data.{kind}')")
                .to_arrow_table()
                .num_rows
                == 2
            )
        assert len(session.registrations) == 1
        assert "chowder_s3_reader" not in session.registrations[0][1]


@pytest.mark.parametrize("denied", ["csv", "parquet"])
def test_join_denial_names_the_failing_reader(s3_peer, denied):
    csv = "private.csv" if denied == "csv" else "data.csv"
    parquet = "private.parquet" if denied == "parquet" else "data.parquet"
    with (
        chowder.Engine() as engine,
        pytest.raises(Exception, match="No AWS credentials found") as error,
    ):
        engine.sql(
            f"SELECT a.v FROM read_csv('s3://bucket/{csv}') a "
            f"CROSS JOIN read_parquet('s3://bucket/{parquet}') b"
        ).to_arrow_table()
    assert f"read_{denied}:" in str(error.value)
    other = "parquet" if denied == "csv" else "csv"
    assert f"read_{other}: No AWS credentials found" not in str(error.value)


@pytest.mark.parametrize("scheme", ["s3", "gs", "az"])
def test_dataset_registration_preserves_scheme_credential_refresh(
    clean_aws, monkeypatch, caplog, scheme
):
    from chowder.engine import _engine

    monkeypatch.setattr(
        _engine,
        "_native_file_spec",
        lambda _: (
            ["bucket/a.parquet", "bucket/b.parquet"],
            scheme,
            "parquet",
            pa.schema([("v", pa.int64())]),
            None,
        ),
    )
    execution = [1]
    monkeypatch.setattr(_s3, "_execution_id", lambda: execution[0])
    lookups, labels, registrations = [], [], []

    def lookup():
        lookups.append(True)
        return None

    original = _backends._resolve_remote_config

    def resolve(uri):
        labels.append(_s3.current()[1])
        return original(uri)

    class Session:
        def register_object_store(self, uri, config):
            registrations.append((uri, config))

        def register_listing(self, *args, **kwargs):
            pass

        def interrupt(self):
            return 0

    monkeypatch.setattr(_backends, "_aws_creds_from_botocore", lookup)
    monkeypatch.setattr(_backends, "_resolve_remote_config", resolve)
    engine = object.__new__(_engine.Engine)
    engine._s3_access = _s3.S3Access()
    engine._store_lock = threading.Lock()
    engine._native_stores_registered = {}
    engine._session = Session()
    with caplog.at_level(logging.INFO, logger="chowder.engine._s3"):
        engine._register_dataset("first", object())
        engine._register_dataset("second", object())
    assert labels == ["dataset first", "dataset second"]
    assert len(lookups) == (1 if scheme == "s3" else 0)
    assert len(caplog.records) == (1 if scheme == "s3" else 0)
    assert len(registrations) == (1 if scheme == "s3" else 2)
    assert all("chowder_s3_reader" not in config for _, config in registrations)
    execution[0] = 2
    engine._register_dataset("third", object())
    assert len(lookups) == (2 if scheme == "s3" else 0)
    assert len(registrations) == (1 if scheme == "s3" else 3)
    if scheme != "s3":
        assert engine._native_stores_registered == {}


def test_missing_objects_keep_not_found_diagnostic(s3_peer):
    from chowder._native import RemoteSource

    source = RemoteSource(
        "s3://bucket/missing.jpg", _backends._resolve_remote_config("s3://bucket/missing.jpg")
    )
    with pytest.raises(OSError, match=r"(?i)(not found|404)") as error:
        source.head("s3://bucket/missing.jpg")
    assert "anonymous access" not in str(error.value)


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("folder", ["missing-folder", "private-folder"])
def test_denied_listing_keeps_original_error_when_marker_head_is_missing(
    s3_peer, monkeypatch, signed, folder
):
    from chowder._native import RemoteSource

    if signed:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ACCESS")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SECRET")
    uri = f"s3://bucket/{folder}"
    message = "403 Forbidden" if signed else "No AWS credentials found"
    with pytest.raises(OSError, match=message) as error:
        RemoteSource.is_dir(uri, _backends._resolve_remote_config(uri))
    assert "not found" not in str(error.value).lower()
    assert "list-type" in str(error.value)
    assert any(method == "HEAD" and path == f"/bucket/{folder}" for method, path, _ in s3_peer)


@pytest.mark.parametrize("signed", [False, True])
def test_denied_listing_does_not_hide_transient_head_failure(s3_peer, monkeypatch, signed):
    from chowder._native import RemoteSource

    if signed:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ACCESS")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SECRET")
    original = BaseHTTPRequestHandler.send_response

    def send_response(handler, code, message=None):
        if handler.command == "HEAD":
            code = 503
        original(handler, code, message)

    monkeypatch.setattr(BaseHTTPRequestHandler, "send_response", send_response)
    uri = "s3://bucket/unavailable-folder"
    with pytest.raises(OSError, match="503") as error:
        RemoteSource.is_dir(uri, _backends._resolve_remote_config(uri))
    assert "No AWS credentials found" not in str(error.value)
    assert "list-type" not in str(error.value)


def test_credential_service_denial_does_not_retry_as_object_head(s3_peer):
    from chowder._native import RemoteSource

    config = {
        "aws_skip_signature": "false",
        "aws_metadata_endpoint": os.environ["AWS_ENDPOINT"],
        "aws_imdsv1_fallback": "false",
    }
    with pytest.raises(OSError, match="403"):
        RemoteSource.is_dir("s3://bucket/report.pdf", config)
    assert len(s3_peer) == 1, "credential denial incorrectly triggered another lookup via HEAD"
    method, path, _ = s3_peer[0]
    assert method == "PUT" and path.endswith("/latest/api/token")


@pytest.mark.parametrize("signed", [False, True])
def test_directory_prefix_does_not_require_getobject_permission(s3_peer, monkeypatch, signed):
    from chowder._native import RemoteSource

    if signed:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ACCESS")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SECRET")
    uri = "s3://bucket/listable-prefix"
    assert RemoteSource.is_dir(uri, _backends._resolve_remote_config(uri))
    assert not any(method == "HEAD" for method, _, _ in s3_peer)


def test_object_and_folder_collision_keeps_directory_precedence(s3_peer):
    with chowder.Engine() as engine:
        rows = (
            engine.sql("SELECT source, width FROM read_images('s3://bucket/listable-prefix')")
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"source": "s3://bucket/listable-prefix/image.jpg", "width": 16}]
    assert not any(method == "HEAD" for method, _, _ in s3_peer)


@pytest.mark.parametrize("mode", ["signed", "fallback", "forced"])
def test_remote_media_reads_s3_on_client_and_sends_no_aws_credentials(
    s3_peer, monkeypatch, tmp_path, mode
):
    from chowder.engine._flight import ChowderFlightServer

    if mode != "fallback":
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "CLIENTACCESS")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "CLIENTSECRET")
        monkeypatch.setenv("AWS_SESSION_TOKEN", "CLIENTTOKEN")
    if mode == "forced":
        monkeypatch.setenv("AWS_SKIP_SIGNATURE", "true")
    seen = []
    server = ChowderFlightServer("grpc://127.0.0.1:0")
    original = server._media_observer

    def observe(request):
        seen.append(request)
        return original(request)

    monkeypatch.setattr(server, "_media_observer", observe)
    try:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path / "cache")
        ) as engine:
            rows = engine.sql(
                "SELECT window_number FROM read_audio('s3://bucket/audio.wav', 5)"
            ).to_arrow_table()
        assert rows.num_rows == 2
        assert seen and s3_peer
        assert all(("authorization" in headers) == (mode == "signed") for _, _, headers in s3_peer)
        if mode == "signed":
            assert any(
                headers.get("x-amz-security-token") == "CLIENTTOKEN" for _, _, headers in s3_peer
            )
        serialized = repr(seen)
        for credential in [
            "CLIENTACCESS",
            "CLIENTSECRET",
            "CLIENTTOKEN",
            "aws_access_key_id",
            "aws_secret_access_key",
            "aws_session_token",
        ]:
            assert credential not in serialized
    finally:
        server.shutdown()


@pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_S3_PUBLIC") != "1", reason="opt-in live public S3 check"
)
@pytest.mark.parametrize("region", [None, "us-west-2"])
def test_live_public_s3_image_without_credentials_or_region(clean_aws, monkeypatch, region):
    if region is not None:
        monkeypatch.setenv("AWS_REGION", region)
    uri = "s3://amazon-berkeley-objects/images/original/1e/1e33b274.jpg"
    with chowder.Engine() as engine:
        row = (
            engine.sql(f"SELECT width, height FROM read_images('{uri}')")
            .to_arrow_table()
            .to_pylist()
        )
    assert len(row) == 1
    assert row[0]["width"] > 0 and row[0]["height"] > 0
