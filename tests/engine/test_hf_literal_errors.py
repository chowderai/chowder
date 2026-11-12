"""Exercise literal discovery through the real Hub filesystem's metadata method."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from chowder.engine._backends import _hf_list_files
from huggingface_hub import HfFileSystem
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError


@pytest.mark.parametrize("status", [401, 403, 500])
def test_literal_metadata_http_errors_propagate(monkeypatch, status):
    fs = HfFileSystem(token=False, skip_instance_cache=True)
    # Resolve the repository, then fail the path-info request: this is where exists() used to
    # suppress HTTP errors after successful repository resolution. No network is used.
    from huggingface_hub.hf_file_system import HfFileSystemResolvedRepositoryPath

    resolved = HfFileSystemResolvedRepositoryPath(
        repo_type="dataset", repo_id="org/repo", revision="main", path_in_repo="file.pdf"
    )
    monkeypatch.setattr(fs, "resolve_path", lambda *args, **kwargs: resolved)
    monkeypatch.setattr(fs, "ls", lambda *args, **kwargs: [])
    failure = HfHubHTTPError(
        f"HTTP {status} metadata access denied",
        response=httpx.Response(
            status, request=httpx.Request("HEAD", "https://huggingface.co/file.pdf")
        ),
    )

    def denied(*args, **kwargs):
        raise failure

    monkeypatch.setattr(fs._api, "get_paths_info", denied)
    with pytest.raises(HfHubHTTPError) as raised:
        _hf_list_files(fs, "hf://datasets/org/repo/file.pdf", frozenset({"pdf"}))
    assert raised.value is failure


def test_literal_inaccessible_repository_preserves_chained_failure(monkeypatch):
    fs = HfFileSystem(token=False, skip_instance_cache=True)
    failure = RepositoryNotFoundError(
        "401 repository access denied",
        response=httpx.Response(
            401, request=httpx.Request("GET", "https://huggingface.co/api/datasets/org/private")
        ),
    )

    def denied(*args, **kwargs):
        raise FileNotFoundError("repository not found") from failure

    monkeypatch.setattr(fs, "resolve_path", denied)
    with pytest.raises(FileNotFoundError) as raised:
        _hf_list_files(fs, "hf://datasets/org/private/file.pdf", frozenset({"pdf"}))
    assert raised.value.__cause__ is failure


def test_literal_missing_file_is_an_empty_match():
    def missing(path):
        raise FileNotFoundError(path)

    assert (
        _hf_list_files(
            SimpleNamespace(info=missing), "hf://datasets/org/repo/missing.pdf", frozenset({"pdf"})
        )
        == []
    )


def test_literal_file_uses_metadata_without_existence_or_glob():
    info = {"name": "datasets/org/repo/file.pdf", "type": "file", "size": 4}
    fs = SimpleNamespace(info=lambda path: info)
    assert _hf_list_files(fs, "hf://datasets/org/repo/file.pdf", frozenset({"pdf"})) == [
        (info["name"], info)
    ]


def test_wildcard_resolution_failure_propagates(monkeypatch):
    fs = HfFileSystem(token=False, skip_instance_cache=True)

    def denied(*args, **kwargs):
        raise PermissionError("wildcard access denied")

    monkeypatch.setattr(fs, "resolve_path", denied)
    with pytest.raises(PermissionError, match="wildcard access denied"):
        _hf_list_files(fs, "hf://datasets/org/repo/*.pdf", frozenset({"pdf"}))


def test_bare_directory_still_recurses_and_filters():
    listing = {
        "datasets/org/repo/a.pdf": {"type": "file"},
        "datasets/org/repo/sub/b.pdf": {"type": "file"},
        "datasets/org/repo/.hidden/c.pdf": {"type": "file"},
        "datasets/org/repo/note.txt": {"type": "file"},
    }
    fs = SimpleNamespace(
        info=lambda path: {"name": "datasets/org/repo", "type": "directory"},
        find=lambda path, detail: listing,
    )
    assert [
        name for name, _ in _hf_list_files(fs, "hf://datasets/org/repo", frozenset({"pdf"}))
    ] == ["datasets/org/repo/a.pdf", "datasets/org/repo/sub/b.pdf"]
