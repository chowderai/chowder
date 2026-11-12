"""Managed artifact tests for the provider-aware transport boundary."""

from __future__ import annotations

import contextlib
import inspect
import logging
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import boto3
import chowder.runtime.artifact_source._fsspec as fsspec_source_module
import chowder.runtime.artifact_source._hf_bucket as hf_bucket_module
import fsspec
import httpx
import huggingface_hub
import pytest
from botocore.exceptions import ClientError
from chowder._cancel import QueryCancelledError
from chowder.runtime.artifact_source import (
    ArtifactNotFoundError,
    FsspecArtifactSource,
    GitHubReleaseArtifactSource,
    HfBucketArtifactSource,
    HttpsArtifactSource,
    LocalArtifactSource,
    S3ArtifactSource,
    artifact_file_path,
    artifact_source,
)
from fsspec.callbacks import Callback, TqdmCallback
from moto import mock_aws


class _FakeFileSystem:
    def __init__(self, payloads: dict[str, bytes] | None = None) -> None:
        self.payloads = payloads or {}
        self.requested: list[str] = []
        self.callbacks: list[Callback | None] = []

    def get_file(self, path: str, destination: str, **kwargs: Any) -> None:
        data = self.payloads[path]
        self.requested.append(path)
        callback = kwargs.get("callback")
        self.callbacks.append(callback)
        if callback is not None:
            callback.set_size(len(data))
            midpoint = len(data) // 2
            callback.relative_update(midpoint)
            callback.relative_update(len(data) - midpoint)
        Path(destination).write_bytes(data)


def _configure_hf_worker_sitecustomize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    """Inject a child-only fake HfApi while exercising the packaged worker module."""

    support = tmp_path / "worker-support"
    support.mkdir()
    (support / "sitecustomize.py").write_text(source, encoding="utf-8")
    existing = os.environ.get("PYTHONPATH")
    python_path = str(support) if not existing else f"{support}{os.pathsep}{existing}"
    monkeypatch.setenv("PYTHONPATH", python_path)


def test_artifact_source_selects_native_bucket_transport_and_ambient_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = object()

    monkeypatch.setenv("HF_TOKEN", "  private-token\r\n")
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)

    source = artifact_source("hf://buckets/chowder/runtime/artifacts/")

    assert isinstance(source, HfBucketArtifactSource)
    assert source.location == "hf://buckets/chowder/runtime/artifacts"
    assert source.bucket_id == "chowder/runtime"
    assert source.root == "artifacts"
    assert source.token == "private-token"
    assert source._api is api
    assert isinstance(source._small_file_source, hf_bucket_module.HfBucketHttpArtifactSource)


def test_native_bucket_source_honors_explicit_hugging_face_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "ambient-token")
    monkeypatch.setattr(huggingface_hub, "HfApi", object)

    source = artifact_source("hf://buckets/chowder/runtime", hf_token="explicit-token")

    assert isinstance(source, HfBucketArtifactSource)
    assert source.token == "explicit-token"
    assert "explicit-token" not in repr(source)


@pytest.mark.parametrize("retired_value", ["fsspec", "native", "magic"])
def test_hf_bucket_transport_always_uses_canonical_provider(
    monkeypatch: pytest.MonkeyPatch,
    retired_value: str,
) -> None:
    monkeypatch.setenv("CHOWDER_HF_BUCKET_TRANSPORT", retired_value)
    monkeypatch.setattr(huggingface_hub, "HfApi", object)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda **_kwargs: _FakeFileSystem())
    monkeypatch.setattr(
        fsspec.core, "url_to_fs", lambda *_args, **_kwargs: pytest.fail("alternate dispatch")
    )

    source = artifact_source("hf://buckets/org/bucket", hf_token="token")

    assert isinstance(source, HfBucketArtifactSource)
    assert source.token == "token"
    assert isinstance(source._small_file_source, hf_bucket_module.HfBucketHttpArtifactSource)


def test_native_bucket_source_batches_metadata_and_xet_downloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = {
        "prefix/a": b"alpha",
        "prefix/nested/b": b"bravo",
    }

    class FakeApi:
        def __init__(self) -> None:
            self.info_calls: list[tuple[str, list[str], object]] = []
            self.download_calls: list[tuple[str, list[tuple[object, Path]], bool, object]] = []

        def get_bucket_paths_info(
            self, bucket_id: str, paths: list[str], *, token: object
        ) -> list[object]:
            self.info_calls.append((bucket_id, paths, token))
            return [
                SimpleNamespace(path=path, size=len(payloads[path]), xet_hash=f"hash-{path}")
                for path in paths
            ]

        def download_bucket_files(
            self,
            bucket_id: str,
            files: list[tuple[object, Path]],
            *,
            raise_on_missing_files: bool,
            token: object,
        ) -> None:
            self.download_calls.append((bucket_id, files, raise_on_missing_files, token))
            for metadata, destination in files:
                destination.write_bytes(payloads[metadata.path])

    api = FakeApi()

    def fake_isolated_download(bucket_id, files, token, _cancel_check) -> None:
        api.download_bucket_files(
            bucket_id,
            files,
            raise_on_missing_files=True,
            token=token,
        )

    monkeypatch.setattr(hf_bucket_module, "run_isolated_hf_bucket_download", fake_isolated_download)
    source = HfBucketArtifactSource(
        "hf://buckets/org/bucket/prefix",
        "org/bucket",
        "prefix",
        "token",
        api,
    )
    advances: list[int] = []

    source.download_many(
        [("a", tmp_path / "a"), ("nested/b", tmp_path / "nested" / "b")],
        advance=advances.append,
    )

    assert api.info_calls == [("org/bucket", ["prefix/a", "prefix/nested/b"], "token")]
    assert len(api.download_calls) == 1
    bucket_id, downloads, strict_missing, token = api.download_calls[0]
    assert bucket_id == "org/bucket"
    assert [metadata.path for metadata, _ in downloads] == ["prefix/a", "prefix/nested/b"]
    assert strict_missing is True
    assert token == "token"
    assert (tmp_path / "a").read_bytes() == b"alpha"
    assert (tmp_path / "nested" / "b").read_bytes() == b"bravo"
    assert advances == [len(b"alpha") + len(b"bravo")]


def test_bucket_source_routes_small_batch_to_faster_http_path(tmp_path: Path) -> None:
    class FakeApi:
        def get_bucket_paths_info(
            self, _bucket_id: str, paths: list[str], *, token: object
        ) -> list[object]:
            assert token is None
            return [SimpleNamespace(path=path, size=170, xet_hash="hash") for path in paths]

        def download_bucket_files(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("small batch must not pay Xet setup cost")

    class FakeSmallSource:
        location = "hf://buckets/org/bucket"

        def download_many(
            self,
            files: list[tuple[str, Path]],
            *,
            advance,
            cancel_check,
        ) -> None:
            assert cancel_check is None
            for _path, destination in files:
                destination.write_bytes(b"small")
                advance(len(b"small"))

        def download(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("batch path expected")

    source = HfBucketArtifactSource(
        "hf://buckets/org/bucket",
        "org/bucket",
        "",
        None,
        FakeApi(),
        _small_file_source=FakeSmallSource(),  # type: ignore[arg-type]
    )
    advances: list[int] = []

    source.download("small.json", tmp_path / "small.json", advance=advances.append)

    assert (tmp_path / "small.json").read_bytes() == b"small"
    assert advances == [len(b"small")]


def test_bucket_source_routes_large_batch_to_xet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeApi:
        def __init__(self) -> None:
            self.downloaded = False

        def get_bucket_paths_info(
            self, _bucket_id: str, paths: list[str], *, token: object
        ) -> list[object]:
            assert token is None
            return [
                SimpleNamespace(
                    path=path,
                    size=hf_bucket_module.HF_BUCKET_XET_MIN_BATCH_BYTES,
                    xet_hash="hash",
                )
                for path in paths
            ]

        def download_bucket_files(
            self,
            _bucket_id: str,
            files: list[tuple[object, Path]],
            **_kwargs: object,
        ) -> None:
            self.downloaded = True
            for _metadata, destination in files:
                destination.write_bytes(b"large")

    class RejectFallback:
        location = "hf://buckets/org/bucket"

        def download_many(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("large batch must use Xet")

        def download(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("large batch must use Xet")

    api = FakeApi()

    def fake_isolated_download(bucket_id, files, token, _cancel_check) -> None:
        api.download_bucket_files(bucket_id, files, token=token)

    monkeypatch.setattr(hf_bucket_module, "run_isolated_hf_bucket_download", fake_isolated_download)
    source = HfBucketArtifactSource(
        "hf://buckets/org/bucket",
        "org/bucket",
        "",
        None,
        api,
        _small_file_source=RejectFallback(),  # type: ignore[arg-type]
    )

    source.download("large.gguf", tmp_path / "large.gguf")

    assert api.downloaded is True
    assert (tmp_path / "large.gguf").read_bytes() == b"large"


def test_production_bucket_source_routes_large_batch_through_isolated_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeApi:
        def get_bucket_paths_info(
            self, _bucket_id: str, paths: list[str], *, token: object
        ) -> list[object]:
            return [
                SimpleNamespace(
                    path=path,
                    size=hf_bucket_module.HF_BUCKET_XET_MIN_BATCH_BYTES,
                    xet_hash="hash",
                )
                for path in paths
            ]

        def download_bucket_files(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("production source must isolate native Xet")

    calls: list[tuple[str, object, object]] = []

    def fake_isolated_download(bucket_id, files, token, cancel_check) -> None:
        calls.append((bucket_id, token, cancel_check))
        for _metadata, destination in files:
            destination.write_bytes(b"isolated")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda **_kwargs: _FakeFileSystem())
    monkeypatch.setattr(
        hf_bucket_module,
        "run_isolated_hf_bucket_download",
        fake_isolated_download,
    )
    source = artifact_source("hf://buckets/org/bucket", hf_token="token")

    source.download("large.gguf", tmp_path / "large.gguf")

    assert (tmp_path / "large.gguf").read_bytes() == b"isolated"
    assert calls == [("org/bucket", "token", None)]


def test_production_bucket_source_falls_back_to_http_when_hf_xet_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote_path = "buckets/org/bucket/large.gguf"
    filesystem = _FakeFileSystem({remote_path: b"http-fallback"})

    class FakeApi:
        def get_bucket_paths_info(
            self, _bucket_id: str, paths: list[str], *, token: object
        ) -> list[object]:
            return [
                SimpleNamespace(
                    path=path,
                    size=hf_bucket_module.HF_BUCKET_XET_MIN_BATCH_BYTES,
                    xet_hash="hash",
                )
                for path in paths
            ]

    def unavailable(*_args: object, **_kwargs: object) -> None:
        raise hf_bucket_module.HfBucketNativeTransportUnavailable("hf_xet missing")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda **_kwargs: filesystem)
    monkeypatch.setattr(hf_bucket_module, "run_isolated_hf_bucket_download", unavailable)
    source = artifact_source("hf://buckets/org/bucket")
    advances: list[int] = []

    source.download("large.gguf", tmp_path / "large.gguf", advance=advances.append)

    assert (tmp_path / "large.gguf").read_bytes() == b"http-fallback"
    assert filesystem.requested == [remote_path]
    assert sum(advances) == len(b"http-fallback")


def test_native_bucket_source_fails_before_transfer_when_metadata_is_missing(
    tmp_path: Path,
) -> None:
    class FakeApi:
        def get_bucket_paths_info(self, *_args: object, **_kwargs: object) -> list[object]:
            return []

        def download_bucket_files(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("download must not start with missing metadata")

    source = HfBucketArtifactSource("hf://buckets/org/bucket", "org/bucket", "", None, FakeApi())

    with pytest.raises(ArtifactNotFoundError, match=r"missing\.bin"):
        source.download("missing.bin", tmp_path / "missing.bin")


def test_native_bucket_source_checks_cancellation_before_provider_call(tmp_path: Path) -> None:
    class FakeApi:
        def get_bucket_paths_info(self, *_args: object, **_kwargs: object) -> list[object]:
            raise AssertionError("cancelled download must not call provider")

    source = HfBucketArtifactSource("hf://buckets/org/bucket", "org/bucket", "", None, FakeApi())

    with pytest.raises(QueryCancelledError):
        source.download("object", tmp_path / "object", cancel_check=lambda: True)


def test_isolated_bucket_download_terminates_and_joins_worker_before_cancellation_returns(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "worker-started"
    command = [
        sys.executable,
        "-c",
        "import os,pickle,signal,sys,time;"
        "signal.signal(signal.SIGTERM,signal.SIG_IGN);"
        "_,files,_=pickle.load(sys.stdin.buffer);"
        "open(files[0][1],'w').write(str(os.getpid()));"
        "time.sleep(60)",
    ]

    with pytest.raises(QueryCancelledError):
        hf_bucket_module.run_isolated_hf_bucket_download(
            "org/bucket",
            [(object(), marker)],
            None,
            marker.exists,
            _command=command,
        )

    pid = int(marker.read_text(encoding="utf-8"))
    if os.name != "nt":
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_hf_bucket_worker_module_round_trips_a_successful_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_hf_worker_sitecustomize(
        tmp_path,
        monkeypatch,
        """
import huggingface_hub
from pathlib import Path

class FakeApi:
    def download_bucket_files(self, bucket_id, files, **kwargs):
        assert bucket_id == "org/bucket"
        assert kwargs["token"] == "token"
        assert kwargs["raise_on_missing_files"] is True
        for metadata, destination in files:
            Path(destination).write_bytes(metadata.payload)

huggingface_hub.HfApi = FakeApi
""",
    )
    destination = tmp_path / "downloaded"
    metadata = SimpleNamespace(path="object", size=7, xet_hash="hash", payload=b"payload")

    hf_bucket_module.run_isolated_hf_bucket_download(
        "org/bucket",
        [(metadata, destination)],
        "token",
        None,
    )

    assert destination.read_bytes() == b"payload"


def test_hf_bucket_worker_serializes_provider_errors_as_stable_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_hf_worker_sitecustomize(
        tmp_path,
        monkeypatch,
        """
import huggingface_hub

class KeywordOnlyError(Exception):
    def __init__(self, message, *, code):
        super().__init__(message)
        self.code = code

class FakeApi:
    def download_bucket_files(self, *args, **kwargs):
        raise KeywordOnlyError("provider exploded", code=7)

huggingface_hub.HfApi = FakeApi
""",
    )

    with pytest.raises(RuntimeError, match="KeywordOnlyError: provider exploded"):
        hf_bucket_module.run_isolated_hf_bucket_download(
            "org/bucket",
            [(SimpleNamespace(path="object"), tmp_path / "unused")],
            None,
            None,
        )


def test_isolated_bucket_download_reports_early_worker_exit_instead_of_broken_pipe(
    tmp_path: Path,
) -> None:
    command = [
        sys.executable,
        "-c",
        "import sys; sys.stdin.close(); "
        "sys.stderr.write('early worker failure'); sys.stderr.flush(); raise SystemExit(7)",
    ]
    metadata = SimpleNamespace(path="x" * 1_000_000)

    with pytest.raises(RuntimeError, match="early worker failure"):
        hf_bucket_module.run_isolated_hf_bucket_download(
            "org/bucket",
            [(metadata, tmp_path / "unused")],
            None,
            None,
            _command=command,
        )


@pytest.mark.parametrize(
    "location",
    ["hf://buckets", "hf://buckets/namespace", "hf://buckets/namespace/"],
)
def test_native_bucket_source_requires_namespace_and_bucket(location: str) -> None:
    with pytest.raises(ValueError, match="namespace and bucket"):
        artifact_source(location)


def test_artifact_source_selects_native_s3_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_client(service: str) -> object:
        calls.append(service)
        return object()

    monkeypatch.setattr(boto3, "client", fake_client)

    source = artifact_source("s3://artifact-bucket/releases/0.0.1/")

    assert isinstance(source, S3ArtifactSource)
    assert source.location == "s3://artifact-bucket/releases/0.0.1"
    assert source.bucket == "artifact-bucket"
    assert source.root == "releases/0.0.1"
    assert calls == []


def test_native_s3_source_uses_managed_download_and_reports_provider_bytes(
    tmp_path: Path,
) -> None:
    config = object()

    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[tuple[object, ...]] = []

        def download_file(self, *args: object, **kwargs: object) -> None:
            self.calls.append(args)
            callback = kwargs["callback"]
            callback(3)
            callback(4)
            Path(str(args[2])).write_bytes(b"payload")

    client = FakeClient()
    source = S3ArtifactSource(
        "s3://bucket/prefix",
        "bucket",
        "prefix",
        lambda: contextlib.nullcontext(client),
        lambda opened_client, _config: contextlib.nullcontext(opened_client),
        config,
    )
    advances: list[int] = []

    source.download("nested/object", tmp_path / "nested" / "object", advance=advances.append)

    assert client.calls == [("bucket", "prefix/nested/object", str(tmp_path / "nested/object"))]
    assert (tmp_path / "nested/object").read_bytes() == b"payload"
    assert advances == [3, 4]


def test_native_s3_source_reuses_one_transfer_manager_and_overlaps_batch(
    tmp_path: Path,
) -> None:
    barrier = threading.Barrier(2)
    lifecycle: list[str] = []

    class FakeTransfer:
        def download_file(
            self,
            _bucket: str,
            key: str,
            filename: str,
            *,
            callback,
        ) -> None:
            barrier.wait(timeout=2)
            Path(filename).write_bytes(key.encode())
            callback(len(key))

    @contextlib.contextmanager
    def transfer_factory(_client: object, _config: object):
        lifecycle.append("opened")
        try:
            yield FakeTransfer()
        finally:
            lifecycle.append("closed")

    source = S3ArtifactSource(
        "s3://bucket/prefix",
        "bucket",
        "prefix",
        lambda: contextlib.nullcontext(object()),
        transfer_factory,
        object(),
    )

    source.download_many([("a", tmp_path / "a"), ("b", tmp_path / "b")])

    assert (tmp_path / "a").read_bytes() == b"prefix/a"
    assert (tmp_path / "b").read_bytes() == b"prefix/b"
    assert lifecycle == ["opened", "closed"]


def test_native_s3_source_propagates_mid_transfer_cancellation(tmp_path: Path) -> None:
    cancelled = threading.Event()

    class FakeClient:
        def download_file(self, *_args: object, **kwargs: object) -> None:
            callback = kwargs["callback"]
            callback(1)
            cancelled.set()
            callback(1)

    client = FakeClient()
    source = S3ArtifactSource(
        "s3://bucket",
        "bucket",
        "",
        lambda: contextlib.nullcontext(client),
        lambda opened_client, _config: contextlib.nullcontext(opened_client),
        object(),
    )

    with pytest.raises(QueryCancelledError):
        source.download("object", tmp_path / "object", cancel_check=cancelled.is_set)


def test_native_s3_source_normalizes_missing_object(tmp_path: Path) -> None:
    class FakeClient:
        def download_file(self, *_args: object, **_kwargs: object) -> None:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey", "Message": "missing"}},
                "GetObject",
            )

    client = FakeClient()
    source = S3ArtifactSource(
        "s3://bucket",
        "bucket",
        "",
        lambda: contextlib.nullcontext(client),
        lambda opened_client, _config: contextlib.nullcontext(opened_client),
        object(),
    )

    with pytest.raises(ArtifactNotFoundError) as caught:
        source.download("missing", tmp_path / "missing")
    assert isinstance(caught.value.__cause__, ClientError)


@mock_aws
def test_native_s3_source_round_trips_through_managed_sdk(tmp_path: Path) -> None:
    client = boto3.client("s3", region_name="us-east-1")
    client.create_bucket(Bucket="artifact-bucket")
    client.put_object(Bucket="artifact-bucket", Key="prefix/object", Body=b"managed-payload")
    source = artifact_source("s3://artifact-bucket/prefix")
    advances: list[int] = []

    source.download("object", tmp_path / "object", advance=advances.append)

    assert (tmp_path / "object").read_bytes() == b"managed-payload"
    assert sum(advances) == len(b"managed-payload")


def test_artifact_source_selects_explicit_github_release_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = object()
    monkeypatch.setenv("GITHUB_TOKEN", "  github-secret\r\n")
    monkeypatch.setattr(httpx, "Client", lambda **_kwargs: client)

    source = artifact_source("github-release://chowder-org/artifacts/build%2F10454/prefix/")

    assert isinstance(source, GitHubReleaseArtifactSource)
    assert source.location == "github-release://chowder-org/artifacts/build%2F10454/prefix"
    assert source.owner == "chowder-org"
    assert source.repository == "artifacts"
    assert source.tag == "build/10454"
    assert source.root == "prefix"
    assert source.token == "github-secret"
    assert "github-secret" not in repr(source)
    assert source._client_factory() is client


def test_github_release_source_maps_nested_paths_through_labels_and_strips_redirect_auth(
    tmp_path: Path,
) -> None:
    seen: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("authorization")))
        if request.url.path.endswith("/releases/tags/v1"):
            return httpx.Response(200, json={"id": 7})
        if request.url.path.endswith("/releases/7/assets"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "object.bin",
                        "label": "prefix/nested/object.bin",
                        "url": "https://api.github.com/repos/org/repo/releases/assets/11",
                    }
                ],
            )
        if request.url.host == "api.github.com":
            return httpx.Response(
                302,
                headers={"location": "https://release-assets.example/object.bin?signature=ok"},
            )
        assert request.url.host == "release-assets.example"
        return httpx.Response(200, content=b"release-payload")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        source = GitHubReleaseArtifactSource(
            "github-release://org/repo/v1/prefix",
            "org",
            "repo",
            "v1",
            "prefix",
            "secret",
            lambda: contextlib.nullcontext(client),
        )
        advances: list[int] = []
        source.download("nested/object.bin", tmp_path / "object.bin", advance=advances.append)

    assert (tmp_path / "object.bin").read_bytes() == b"release-payload"
    assert sum(advances) == len(b"release-payload")
    assert seen[-2][1] == "Bearer secret"
    assert seen[-1][1] is None


def test_github_release_source_reports_missing_labeled_asset(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/releases/tags/v1"):
            return httpx.Response(200, json={"id": 7})
        return httpx.Response(200, json=[])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        source = GitHubReleaseArtifactSource(
            "github-release://org/repo/v1",
            "org",
            "repo",
            "v1",
            "",
            None,
            lambda: contextlib.nullcontext(client),
        )
        with pytest.raises(ArtifactNotFoundError, match="missing"):
            source.download("missing", tmp_path / "missing")


def test_github_release_source_propagates_mid_stream_cancellation(tmp_path: Path) -> None:
    cancelled = threading.Event()

    class CancelStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"first"
            cancelled.set()
            yield b"second"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/releases/tags/v1"):
            return httpx.Response(200, json={"id": 7})
        if request.url.path.endswith("/releases/7/assets"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "object",
                        "url": "https://api.github.com/repos/org/repo/releases/assets/11",
                    }
                ],
            )
        return httpx.Response(200, stream=CancelStream())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        source = GitHubReleaseArtifactSource(
            "github-release://org/repo/v1",
            "org",
            "repo",
            "v1",
            "",
            None,
            lambda: contextlib.nullcontext(client),
        )
        with pytest.raises(QueryCancelledError):
            source.download("object", tmp_path / "object", cancel_check=cancelled.is_set)


def test_github_release_source_overlaps_independent_assets(tmp_path: Path) -> None:
    barrier = threading.Barrier(2)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/releases/tags/v1"):
            return httpx.Response(200, json={"id": 7})
        if request.url.path.endswith("/releases/7/assets"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": name,
                        "url": f"https://api.github.com/repos/org/repo/releases/assets/{index}",
                    }
                    for index, name in enumerate(("a", "b"), start=11)
                ],
            )
        barrier.wait(timeout=2)
        return httpx.Response(200, content=request.url.path.rsplit("/", 1)[-1].encode())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        source = GitHubReleaseArtifactSource(
            "github-release://org/repo/v1",
            "org",
            "repo",
            "v1",
            "",
            None,
            lambda: contextlib.nullcontext(client),
        )
        source.download_many([("a", tmp_path / "a"), ("b", tmp_path / "b")])

    assert (tmp_path / "a").read_bytes() == b"11"
    assert (tmp_path / "b").read_bytes() == b"12"


@pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_GITHUB_NETWORK") != "1",
    reason="set CHOWDER_TEST_GITHUB_NETWORK=1 to fetch a pinned public release asset",
)
def test_github_release_source_real_public_asset(tmp_path: Path) -> None:
    source = artifact_source("github-release://BurntSushi/ripgrep/14.1.1")
    destination = tmp_path / "ripgrep.tar.gz"
    advances: list[int] = []

    source.download(
        "ripgrep-14.1.1-aarch64-apple-darwin.tar.gz",
        destination,
        advance=advances.append,
    )

    assert destination.stat().st_size == 1_787_248
    assert sum(advances) == destination.stat().st_size


def test_https_source_delegates_bearer_auth_to_fsspec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_url_to_fs(location: str, **storage_options: object) -> tuple[Any, str]:
        captured.update(location=location, storage_options=storage_options)
        return _FakeFileSystem(), location

    monkeypatch.setenv("CHOWDER_ARTIFACT_TOKEN", "  secret\r\n")
    monkeypatch.setattr(fsspec.core, "url_to_fs", fake_url_to_fs)

    source = artifact_source("https://artifacts.chowder.ai/runtime/")

    assert isinstance(source, HttpsArtifactSource)
    assert source.location == "https://artifacts.chowder.ai/runtime"
    assert captured == {
        "location": "https://artifacts.chowder.ai/runtime",
        "storage_options": {"headers": {"Authorization": "Bearer secret"}},
    }


def test_artifact_source_selects_native_local_transport(tmp_path: Path) -> None:
    root = tmp_path / "mirror"

    plain = artifact_source(str(root))
    uri = artifact_source(root.as_uri())

    assert isinstance(plain, LocalArtifactSource)
    assert isinstance(uri, LocalArtifactSource)
    assert plain.root == root
    assert uri.root == root


def test_local_file_uri_decodes_percent_escapes_exactly_once(tmp_path: Path) -> None:
    root = tmp_path / "literal%2Fsegment"
    root.mkdir()
    (root / "object").write_bytes(b"payload")

    source = artifact_source(root.as_uri())
    destination = tmp_path / "downloaded"
    source.download("object", destination)

    assert isinstance(source, LocalArtifactSource)
    assert source.root == root
    assert destination.read_bytes() == b"payload"


def test_local_source_copies_with_progress_and_normalizes_missing(tmp_path: Path) -> None:
    root = tmp_path / "mirror"
    source_file = root / "nested" / "object"
    source_file.parent.mkdir(parents=True)
    source_file.write_bytes(b"local-payload")
    source = LocalArtifactSource(root.as_uri(), root)
    advances: list[int] = []

    source.download("nested/object", tmp_path / "installed" / "object", advance=advances.append)

    assert (tmp_path / "installed" / "object").read_bytes() == b"local-payload"
    assert sum(advances) == len(b"local-payload")
    with pytest.raises(ArtifactNotFoundError):
        source.download("missing", tmp_path / "missing")


def test_local_source_propagates_cancellation_before_copy(tmp_path: Path) -> None:
    root = tmp_path / "mirror"
    root.mkdir()
    (root / "object").write_bytes(b"payload")
    source = LocalArtifactSource(root.as_uri(), root)

    with pytest.raises(QueryCancelledError):
        source.download("object", tmp_path / "destination", cancel_check=lambda: True)


def test_local_file_uri_rejects_remote_host() -> None:
    with pytest.raises(ValueError, match="remote host"):
        artifact_source("file://other-host/artifacts")


@pytest.mark.parametrize(
    "location",
    [
        "http://artifacts.chowder.ai/runtime",
        "simplecache::http://artifacts.chowder.ai/runtime",
        "simplecache::https://example.test/runtime?token=secret",
        "https://user:secret@example.test/runtime",
        "https://example.test/runtime?token=secret",
        "https://example.test/runtime#fragment",
    ],
)
def test_artifact_source_rejects_insecure_or_secret_bearing_urls(location: str) -> None:
    with pytest.raises(ValueError):
        artifact_source(location)


def test_artifact_source_allows_ipv6_literal_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[str] = []

    def fake_url_to_fs(location: str, **_storage_options: object) -> tuple[Any, str]:
        captured.append(location)
        return _FakeFileSystem(), location

    monkeypatch.setattr(fsspec.core, "url_to_fs", fake_url_to_fs)

    source = artifact_source("https://[::1]/runtime")

    assert source.location == "https://[::1]/runtime"
    assert captured == ["https://[0000:0000:0000:0000:0000:0000:0000:0001]/runtime"]


@pytest.mark.parametrize(
    "location",
    [
        "simplecache::https://example.test/runtime",
        "zip://archive.zip::s3://bucket/runtime",
    ],
)
def test_artifact_source_rejects_chain_delimiters_outside_ipv6_literals(location: str) -> None:
    with pytest.raises(ValueError, match="chained artifact filesystem URLs"):
        artifact_source(location)


@pytest.mark.parametrize(
    "path",
    ["", ".", "/absolute", "../secret", "build/../../secret", "./file", r"..\..\secret"],
)
def test_artifact_source_rejects_unsafe_object_paths(path: str, tmp_path: Path) -> None:
    source = FsspecArtifactSource("memory://runtime", _FakeFileSystem(), "runtime")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="canonical and relative"):
        source.download(path, tmp_path / "payload")
    with pytest.raises(ValueError, match="canonical and relative"):
        artifact_file_path(tmp_path, path)


def test_fsspec_download_reports_incremental_bytes(tmp_path: Path) -> None:
    filesystem = _FakeFileSystem({"runtime/build/llama-server": b"runtime"})
    source = FsspecArtifactSource("memory://runtime", filesystem, "runtime")  # type: ignore[arg-type]
    advances: list[int] = []
    destination = tmp_path / "nested" / "llama-server"

    source.download("build/llama-server", destination, advance=advances.append)

    assert destination.read_bytes() == b"runtime"
    assert sum(advances) == len(b"runtime")
    assert filesystem.requested == ["runtime/build/llama-server"]
    assert isinstance(filesystem.callbacks[-1], TqdmCallback)


def test_fsspec_download_does_not_double_count_provider_retry_bytes(tmp_path: Path) -> None:
    class RetryingFileSystem(_FakeFileSystem):
        def get_file(self, path: str, destination: str, **kwargs: Any) -> None:
            data = self.payloads[path]
            callback = kwargs["callback"]
            callback.set_size(len(data))
            callback.relative_update(3)
            callback.relative_update(-3)
            callback.relative_update(len(data))
            Path(destination).write_bytes(data)

    filesystem = RetryingFileSystem({"runtime/build/llama-server": b"0123456789"})
    source = FsspecArtifactSource("memory://runtime", filesystem, "runtime")  # type: ignore[arg-type]
    advances: list[int] = []

    source.download("build/llama-server", tmp_path / "llama-server", advance=advances.append)

    assert sum(advances) == 10
    assert advances == [3, 7]


def _xet_group_report(completed: int, transfer: int, total: int) -> SimpleNamespace:
    return SimpleNamespace(
        total_bytes=total,
        total_bytes_completed=completed,
        total_bytes_completion_rate=float(completed),
        total_transfer_bytes_completed=transfer,
        total_transfer_bytes_completion_rate=float(transfer),
    )


def test_fsspec_download_accepts_hub_xet_reporter_display_calls(tmp_path: Path) -> None:
    """Mirror Hub 2.x ``HfFileSystem.get_file`` Xet calls on the callback's reused bar."""

    class XetFileSystem(_FakeFileSystem):
        def get_file(self, path: str, destination: str, **kwargs: Any) -> None:
            data = self.payloads[path]
            callback = kwargs["callback"]
            callback.set_size(len(data))
            bar = callback.tqdm
            # XetDownloadProgressReporter.update_progress with external_reconstruction_bar.
            for completed in (4, 10):
                bar.update(completed - bar.n)
                bar.set_postfix_str("  4.0B/s  ", refresh=False)
                bar.total = max(bar.total or 0, len(data))
            bar.set_postfix(rate="4.0B/s", refresh=False)
            bar.set_description("reconstructing file", refresh=False)
            bar.refresh()
            Path(destination).write_bytes(data)

    filesystem = XetFileSystem({"runtime/build/llama-server": b"0123456789"})
    source = FsspecArtifactSource("hf://buckets/runtime", filesystem, "runtime")  # type: ignore[arg-type]
    advances: list[int] = []

    source.download("build/llama-server", tmp_path / "llama-server", advance=advances.append)

    assert advances == [4, 6]


def test_hub_xet_download_reporter_drives_transfer_progress_external_bar(
    tmp_path: Path,
) -> None:
    """Drive Hub's own Xet reporter, which reuses the fsspec callback bar from ``get_file``."""

    reporting = pytest.importorskip("huggingface_hub.utils._xet_progress_reporting")
    reporter_cls = getattr(reporting, "XetDownloadProgressReporter", None)
    if (
        reporter_cls is None
        or "external_reconstruction_bar" not in inspect.signature(reporter_cls).parameters
    ):
        pytest.skip("installed huggingface_hub predates the external-bar Xet reporter")

    class HubXetFileSystem(_FakeFileSystem):
        def get_file(self, path: str, destination: str, **kwargs: Any) -> None:
            data = self.payloads[path]
            callback = kwargs["callback"]
            callback.set_size(len(data))
            with reporter_cls(
                reconstruction_desc="llama-server: reconstructing file",
                total=len(data),
                log_level=logging.WARNING,
                external_reconstruction_bar=callback.tqdm,
            ) as progress:
                progress.update_progress(_xet_group_report(4, 3, len(data)))
                progress.update_progress(_xet_group_report(10, 8, len(data)))
            Path(destination).write_bytes(data)

    filesystem = HubXetFileSystem({"runtime/build/llama-server": b"0123456789"})
    source = FsspecArtifactSource("hf://buckets/runtime", filesystem, "runtime")  # type: ignore[arg-type]
    advances: list[int] = []

    source.download("build/llama-server", tmp_path / "llama-server", advance=advances.append)

    assert advances == [4, 6]


@pytest.mark.parametrize("client", ["httpx", "httpx2"])
def test_hub_transient_errors_cover_the_hub_client_of_either_major(client: str) -> None:
    """Hub 1.x raises ``httpx`` errors and hub 2.x ``httpx2`` errors: same names, different classes.
    A timeout or network error from whichever client is installed must classify as transient."""
    from chowder.runtime.artifact_source._hf_bucket import _hub_transient_errors

    module = pytest.importorskip(client)
    errors = _hub_transient_errors()
    assert issubclass(module.ConnectTimeout, errors)
    assert issubclass(module.ConnectError, errors)
    assert not issubclass(module.HTTPStatusError, errors)


def test_hf_bucket_http_retries_transient_status_without_double_counting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class TransientFileSystem(_FakeFileSystem):
        def __init__(self) -> None:
            super().__init__({"buckets/org/bucket/model": b"0123456789"})
            self.attempts = 0

        def get_file(self, path: str, destination: str, **kwargs: Any) -> None:
            self.attempts += 1
            if self.attempts == 1:
                callback = kwargs["callback"]
                callback.set_size(10)
                callback.relative_update(4)
                Path(destination).write_bytes(b"0123")
                response = httpx.Response(
                    503,
                    request=httpx.Request(
                        "GET",
                        "https://cdn.test/object?Policy=private&Signature=secret&Key-Pair-Id=key",
                    ),
                )
                raise huggingface_hub.errors.HfHubHTTPError(
                    f"temporary bucket CDN failure for {response.url}",
                    response=response,
                )
            super().get_file(path, destination, **kwargs)

    monkeypatch.setattr(hf_bucket_module, "_HF_HTTP_RETRY_DELAYS_S", (0.0,))
    filesystem = TransientFileSystem()
    source = hf_bucket_module.HfBucketHttpArtifactSource(
        "hf://buckets/org/bucket",
        filesystem,  # type: ignore[arg-type]
        "buckets/org/bucket",
    )
    advances: list[int] = []

    source.download("model", tmp_path / "model", advance=advances.append)

    assert filesystem.attempts == 2
    assert (tmp_path / "model").read_bytes() == b"0123456789"
    assert sum(advances) == 10
    assert "HfHubHTTPError" in caplog.text
    assert "Policy=" not in caplog.text
    assert "Signature=" not in caplog.text
    assert "Key-Pair-Id=" not in caplog.text


@pytest.mark.parametrize(
    ("status", "url"),
    [
        (403, "https://cdn.test/object"),
        (429, "https://cdn.test/object"),
        (503, "https://huggingface.co/api/buckets/org/bucket/path"),
    ],
)
def test_hf_bucket_http_does_not_repeat_sdk_owned_or_deterministic_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    url: str,
) -> None:
    class MissingFileSystem(_FakeFileSystem):
        def __init__(self) -> None:
            super().__init__()
            self.attempts = 0

        def get_file(self, _path: str, _destination: str, **_kwargs: Any) -> None:
            self.attempts += 1
            response = httpx.Response(status, request=httpx.Request("GET", url))
            raise huggingface_hub.errors.HfHubHTTPError("provider failure", response=response)

    monkeypatch.setattr(hf_bucket_module, "_HF_HTTP_RETRY_DELAYS_S", (0.0,))
    filesystem = MissingFileSystem()
    source = hf_bucket_module.HfBucketHttpArtifactSource(
        "hf://buckets/org/bucket",
        filesystem,  # type: ignore[arg-type]
        "buckets/org/bucket",
    )

    with pytest.raises(huggingface_hub.errors.HfHubHTTPError, match="provider failure"):
        source.download("model", tmp_path / "model")

    assert filesystem.attempts == 1


def test_hf_bucket_http_retry_backoff_remains_cancellable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled = threading.Event()

    class FailingFileSystem(_FakeFileSystem):
        def get_file(self, _path: str, _destination: str, **_kwargs: Any) -> None:
            cancelled.set()
            response = httpx.Response(503, request=httpx.Request("GET", "https://cdn.test"))
            raise huggingface_hub.errors.HfHubHTTPError("temporary", response=response)

    monkeypatch.setattr(hf_bucket_module, "_HF_HTTP_RETRY_DELAYS_S", (10.0,))
    source = hf_bucket_module.HfBucketHttpArtifactSource(
        "hf://buckets/org/bucket",
        FailingFileSystem(),  # type: ignore[arg-type]
        "buckets/org/bucket",
    )

    with pytest.raises(QueryCancelledError):
        source.download("model", tmp_path / "model", cancel_check=cancelled.is_set)


def test_fsspec_download_without_chowder_progress_suppresses_provider_ui(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    filesystem = _FakeFileSystem({"runtime/MANIFEST.json": b"{}"})
    source = FsspecArtifactSource("hf://buckets/runtime", filesystem, "runtime")  # type: ignore[arg-type]

    source.download("MANIFEST.json", tmp_path / "MANIFEST.json")

    assert isinstance(filesystem.callbacks[-1], TqdmCallback)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_artifact_source_normalizes_surrounding_configuration_whitespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    def fake_url_to_fs(location: str, **_storage_options: object) -> tuple[Any, str]:
        captured.append(location)
        return _FakeFileSystem(), location

    monkeypatch.setattr(fsspec.core, "url_to_fs", fake_url_to_fs)

    source = artifact_source("  https://artifacts.chowder.ai/runtime/ \n")

    assert source.location == "https://artifacts.chowder.ai/runtime"
    assert captured == [source.location]


def test_fsspec_source_normalizes_missing_objects(tmp_path: Path) -> None:
    class MissingFileSystem(_FakeFileSystem):
        def get_file(self, path: str, destination: str, **kwargs: Any) -> None:
            del destination, kwargs
            raise FileNotFoundError(path)

    source = FsspecArtifactSource("memory://runtime", MissingFileSystem(), "runtime")  # type: ignore[arg-type]

    with pytest.raises(ArtifactNotFoundError) as caught:
        source.download("missing.json", tmp_path / "missing.json")
    assert isinstance(caught.value.__cause__, FileNotFoundError)


def test_fsspec_source_does_not_misclassify_auth_failure_as_missing(tmp_path: Path) -> None:
    class ForbiddenFileSystem(_FakeFileSystem):
        def get_file(self, path: str, destination: str, **kwargs: Any) -> None:
            del path, destination, kwargs
            raise PermissionError("forbidden")

    source = FsspecArtifactSource("memory://runtime", ForbiddenFileSystem(), "runtime")  # type: ignore[arg-type]

    with pytest.raises(PermissionError, match="forbidden"):
        source.download("manifest.json", tmp_path / "manifest.json")


def test_transfer_callback_reports_missing_required_dependency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    filesystem = _FakeFileSystem({"runtime/object": b"payload"})
    source = FsspecArtifactSource("memory://runtime", filesystem, "runtime")  # type: ignore[arg-type]

    def unavailable(*args: object, **kwargs: object) -> TqdmCallback:
        del args, kwargs
        raise ImportError("tqdm unavailable")

    monkeypatch.setattr(fsspec_source_module, "TqdmCallback", unavailable)
    with pytest.raises(ImportError, match="tqdm unavailable"):
        source.download("object", tmp_path / "object")
    assert not filesystem.requested


def test_fsspec_download_many_keeps_independent_transfers_concurrent(tmp_path: Path) -> None:
    barrier = threading.Barrier(2)

    class ConcurrentFileSystem(_FakeFileSystem):
        def get_file(self, path: str, destination: str, **kwargs: Any) -> None:
            barrier.wait(timeout=2)
            super().get_file(path, destination, **kwargs)

    filesystem = ConcurrentFileSystem({"root/a": b"a", "root/b": b"b"})
    source = FsspecArtifactSource("memory://root", filesystem, "root")  # type: ignore[arg-type]

    source.download_many([("a", tmp_path / "a"), ("b", tmp_path / "b")])

    assert (tmp_path / "a").read_bytes() == b"a"
    assert (tmp_path / "b").read_bytes() == b"b"


def test_download_many_stops_active_siblings_after_one_transfer_fails(tmp_path: Path) -> None:
    sibling_started = threading.Event()
    sibling_stopped = threading.Event()

    class FailingFileSystem(_FakeFileSystem):
        def get_file(self, path: str, destination: str, **kwargs: Any) -> None:
            callback = kwargs["callback"]
            callback.set_size(10_000)
            if path.endswith("/slow"):
                sibling_started.set()
                try:
                    while True:
                        callback.relative_update(1)
                        time.sleep(0.001)
                except QueryCancelledError:
                    sibling_stopped.set()
                    raise
            assert sibling_started.wait(timeout=2)
            raise OSError("primary transfer failed")

    filesystem = FailingFileSystem()
    source = FsspecArtifactSource("memory://root", filesystem, "root")  # type: ignore[arg-type]

    with pytest.raises(OSError, match="primary transfer failed"):
        source.download_many([("slow", tmp_path / "slow"), ("failed", tmp_path / "failed")])

    assert sibling_stopped.is_set(), "active sibling did not observe cooperative cancellation"


def test_download_many_propagates_query_cancellation(tmp_path: Path) -> None:
    cancelled = threading.Event()
    cancelled.set()
    filesystem = _FakeFileSystem({"root/a": b"a", "root/b": b"b"})
    source = FsspecArtifactSource("memory://root", filesystem, "root")  # type: ignore[arg-type]

    with pytest.raises(QueryCancelledError):
        source.download_many(
            [("a", tmp_path / "a"), ("b", tmp_path / "b")],
            cancel_check=cancelled.is_set,
        )


@pytest.mark.parametrize("fail_submit", [False, True])
def test_artifact_download_admission_is_bounded_and_submission_failure_joins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_submit: bool
) -> None:
    from concurrent.futures import Future

    from chowder.runtime.artifact_source import _parallel

    outstanding = 0
    peak = 0
    submitted = 0
    joined = False

    class Result(Future):
        def result(self, timeout=None):
            nonlocal outstanding
            outstanding -= 1
            return super().result(timeout)

    class Executor:
        def __init__(self, **kwargs):
            assert kwargs["max_workers"] == 4

        def submit(self, *args):
            nonlocal outstanding, peak, submitted
            submitted += 1
            if fail_submit and submitted == 2:
                raise RuntimeError("submission failed")
            outstanding += 1
            peak = max(peak, outstanding)
            result = Result()
            result.set_result(None)
            return result

        def shutdown(self, *, wait, cancel_futures):
            nonlocal joined
            assert wait and cancel_futures
            joined = True

    monkeypatch.setattr(_parallel, "ThreadPoolExecutor", Executor)
    files = [(str(i), tmp_path / str(i)) for i in range(100)]
    if fail_submit:
        with pytest.raises(RuntimeError, match="submission failed"):
            _parallel.download_many_parallel(files, lambda *_args: None, None)
    else:
        _parallel.download_many_parallel(files, lambda *_args: None, None)
        assert submitted == 100
        assert outstanding == 0
        assert peak <= 4, "manifest eagerly allocated futures beyond the work window"
    assert joined, "submission failure bypassed worker retirement"


def test_artifact_download_window_replenishes_before_slow_head_finishes(tmp_path: Path) -> None:
    from chowder.runtime.artifact_source._parallel import download_many_parallel

    replacement_started = threading.Event()
    head_started = threading.Event()

    def transfer(path, destination, cancelled):
        if path == "0":
            head_started.set()
            assert replacement_started.wait(2), "replacement waited for the slow head"
        else:
            assert head_started.wait(2)
            if path == "4":
                replacement_started.set()

    download_many_parallel([(str(i), tmp_path / str(i)) for i in range(8)], transfer, None)
    assert replacement_started.is_set()
