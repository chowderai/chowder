"""``chowder.engine._backends`` — the local SOURCE port (the ``LocalBackend`` adapter).

The backends are now thin source provider builders (``read_documents``/``read_images``/…; inference
is the Rust transport, not a backend concern — see ``_backends.py``). Unit-level: a bad glob raises
before any parse/network, and the bare-path kind router maps extensions to source kinds. Sources
are client-read in both modes; the ``RemoteBackend`` additionally lends documents and media its
compute transport. End-to-end routing (Engine → registry → backend, both modes)
is covered by ``test_engine_df.py`` (local) and ``test_flight.py`` (remote)."""

from __future__ import annotations

from typing import ClassVar

import pytest
from chowder.engine._backends import (
    LocalBackend,
    RemoteBackend,
    _resolve_native_text_source,
    resolve_source_kind,
)


def test_local_backend_make_provider_rejects_empty_glob() -> None:
    backend = LocalBackend(cache_dir=None)
    for kind in ("document", "image", "video"):
        with pytest.raises(ValueError, match="non-empty string"):
            backend.make_provider(kind, "   ")

    with pytest.raises(ValueError, match="non-empty string"):
        _resolve_native_text_source("   ")


def test_native_text_resolution_carries_discovered_identity(tmp_path) -> None:
    path = tmp_path / "sized.txt"
    path.write_bytes(b"one\ntwo\n")
    resolved = _resolve_native_text_source(str(path))
    assert len(resolved) == 1
    scan_url, display_source, size, etag, version, last_modified_ns = resolved[0]
    assert (scan_url, display_source, size) == (str(path), str(path), 8)
    assert etag is None and version is None
    assert last_modified_ns == path.stat().st_mtime_ns


def test_remote_backend_reads_images_on_the_client() -> None:
    """A remote engine reads images exactly as a local one; documents need the session's compute
    transport, and native file kinds never reach a Python backend."""
    backend = RemoteBackend(remote=object())
    assert type(backend.make_provider("image", "*.png")).__name__ == "PyGenProvider"
    with pytest.raises(
        RuntimeError, match="remote documents require session-owned native transport"
    ):
        backend.make_provider("document", "*.pdf")
    with pytest.raises(ValueError, match="unknown source kind"):
        backend.make_provider("text", "*.txt")


def test_local_backend_unknown_kind_raises() -> None:
    backend = LocalBackend(cache_dir=None)
    with pytest.raises(ValueError, match="unknown source kind"):
        backend.make_provider("spreadsheet", "*.xlsx")


def test_local_backend_builds_every_source_kind() -> None:
    # document/image/video/audio all build a Python provider (the heavy work — parse/probe/decode/
    # whisper — is deferred to scan time); a bad glob is rejected up front for each.
    backend = LocalBackend(cache_dir=None)
    # Native file kinds (`text`/`json`/`csv`/`parquet`) are NOT here: Rust's SourceBuilder
    # intercepts them before the Python provider registry.
    for kind, glob in (
        ("document", "*.pdf"),
        ("image", "*.png"),
        ("video", "*.mp4"),
        ("audio", "*.mp3"),
    ):
        assert backend.make_provider(kind, glob) is not None


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("/imgs/*.jpg", "image"),
        ("photo.JPEG", "image"),
        ("s3://bucket/frames/**/*.png", "image"),
        ("hf://datasets/org/repo/*.webp", "image"),
        ("clip.gif", "image"),
        ("/clips/*.mp4", "video"),
        ("movie.MOV", "video"),
        ("s3://bucket/vids/*.webm", "video"),
        ("/podcasts/*.mp3", "audio"),
        ("track.FLAC", "audio"),
        ("s3://bucket/calls/*.wav", "audio"),
        ("/docs/*.pdf", "document"),
        ("report.pdf", "document"),
        ("/logs/*.txt", "text"),
        ("notes.TXT", "text"),
        ("s3://bucket/logs/**/*.log", "text"),
        ("/data/*.json", "json"),
        ("records.JSONL", "json"),
        ("s3://bucket/events/**/*.jsonl", "json"),
        ("data.csv", "csv"),
        ("/data/*.CSV", "csv"),
        ("s3://bucket/events/**/*.csv", "csv"),
        ("data.parquet", "parquet"),
        ("s3://bucket/events/**/*.parquet", "parquet"),
        ("robot/run.mcap", "mcap"),
        ("s3://bucket/logs/**/*.mcap", "mcap"),
        ("orders", None),
        ("my_table", None),
        # http(s) URL with a query string (signed/direct CDN media) → the ext BEFORE the query is
        # what routes; the query must not fold into the extension.
        ("https://cdn.example.com/clip.mp4?token=abc&exp=1", "video"),
        ("http://host/a/b/photo.PNG?sig=xyz#frag", "image"),
        ("https://host/data.csv?v=2", "csv"),
    ],
)
def test_resolve_source_kind(name: str, kind: str | None) -> None:
    assert resolve_source_kind(name) == kind


def test_path_ext_strips_url_query_but_keeps_local_glob_wildcards() -> None:
    """The query-strip in ``_path_ext`` is gated on the HTTP(S) scheme: a signed URL's
    ``?token=…`` must not fold into the extension, but a LOCAL glob's ``?`` is a wildcard char and
    must be left intact."""
    from chowder.engine._backends import _path_ext

    assert _path_ext("https://cdn/x.mp4?token=abc") == "mp4"
    assert _path_ext("dir/*.jp?g") == "jp?g"  # local glob: '?' preserved (unchanged behavior)


def test_website_page_url_is_not_a_video_source() -> None:
    """A provider page is acquisition input, not a concrete media object.

    Direct ``.mp4`` URLs route to ``read_videos`` in the parametrized test above; a YouTube watch
    page deliberately has no source kind and therefore receives the normal explicit-reader error.
    """
    with pytest.raises(ValueError, match="can't infer a source kind"):
        resolve_source_kind("https://www.youtube.com/watch?v=example")


def test_read_stream_table_function_is_not_registered() -> None:
    """The retired acquisition API must not survive as a hidden or compatibility TVF."""
    import chowder

    with chowder.Engine() as engine, pytest.raises(Exception, match="read_stream"):
        engine.sql("SELECT * FROM read_stream('https://example.com/video')").to_arrow_table()


def test_every_source_kind_has_a_read_function_name() -> None:
    """`READ_FN_BY_KIND` is the single spelling of a reader's name, so it must cover every kind the
    router can return — otherwise the ambiguous-path guidance and `_RESERVED_NAMES` (both derived
    from it) silently omit a shipped reader."""
    from chowder.arrow._source_kinds import EXTS_BY_KIND, READ_FN_BY_KIND

    assert set(EXTS_BY_KIND) <= set(READ_FN_BY_KIND)


def test_reserved_names_covers_every_reader() -> None:
    """A local variable named after a reader (`read_text = ...`) must never be auto-captured as an
    in-scope table and shadow the UDTF. Derived, so a new kind is covered the day it registers."""
    from chowder.arrow._source_kinds import READ_FN_BY_KIND
    from chowder.engine._engine import _reserved_names

    assert set(READ_FN_BY_KIND.values()) <= _reserved_names()
    assert {"infer", "embed"} <= _reserved_names()


def test_ambiguous_path_error_offers_every_reader() -> None:
    """The bare-path 'which reader did you mean?' error must name EVERY reader — the guidance is
    enumerated from `READ_FN_BY_KIND` precisely because a hand-written list went stale (it omitted
    `read_text`, sending a folder of .txt users toward the four functions that don't read text)."""
    with pytest.raises(ValueError, match="can't infer a source kind") as exc:
        resolve_source_kind("/data/")
    from chowder.arrow._source_kinds import READ_FN_BY_KIND

    for fn in READ_FN_BY_KIND.values():
        assert fn in str(exc.value), f"{fn} missing from the ambiguous-path guidance"


@pytest.mark.parametrize(
    "name",
    [
        "/data/",
        "/data/*",
        "s3://bucket/scans/",
        "/docs/report",
    ],
)
def test_resolve_source_kind_ambiguous_path_raises(name: str) -> None:
    """A path-shaped name with no recognized extension is ambiguous (a folder/glob may hold any
    kind) — the resolver refuses to guess and raises with guidance toward the explicit functions,
    rather than the old silent ``read_documents`` default (an empty documents table over media)."""
    with pytest.raises(ValueError, match="can't infer a source kind"):
        resolve_source_kind(name)


def test_dir_file_selected_ext_and_hidden() -> None:
    """The one recursive bare-folder filter (over `_source_kinds`), shared by every remote lister:
    keep a file iff its extension is in the kind's set AND no component below the base is hidden.
    Case-insensitive on the extension; recursive (a nested key is kept)."""
    from chowder.arrow._producer.shared import _dir_file_selected, _ext_matches
    from chowder.arrow._source_kinds import DOCUMENT_EXTS

    base = "buckets/ns/name"
    assert _dir_file_selected(f"{base}/a.pdf", base, DOCUMENT_EXTS)
    assert _dir_file_selected(f"{base}/sub/deep/b.PDF", base, DOCUMENT_EXTS)
    assert not _dir_file_selected(f"{base}/notes.txt", base, DOCUMENT_EXTS)
    assert not _dir_file_selected(f"{base}/.hidden/x.pdf", base, DOCUMENT_EXTS)
    assert not _dir_file_selected(f"{base}/.x.pdf", base, DOCUMENT_EXTS)
    assert _ext_matches("A.PDF", DOCUMENT_EXTS) and not _ext_matches("a.txt", DOCUMENT_EXTS)


class _FakeHfFs:
    """Records which lister was used and returns a controlled tree — so the `_hf_blobs` dispatch
    (bare dir → recursive `find` + filter; explicit glob → verbatim) is tested WITHOUT network."""

    calls: ClassVar[list[tuple[str, str]]] = []

    def __init__(self) -> None:
        type(self).calls = []

    def info(self, path: str) -> dict[str, object]:
        return {
            "name": path.removeprefix("hf://"),
            "type": "directory" if self.isdir(path) else "file",
            "size": 10,
        }

    def isdir(self, path: str) -> bool:
        type(self).calls.append(("isdir", path))
        return not path.rstrip("/").endswith(".pdf")

    def find(self, path: str, detail: bool = True) -> dict[str, dict[str, object]]:
        type(self).calls.append(("find", path))
        base = path.removeprefix("hf://").rstrip("/")
        return {
            f"{base}/a.pdf": {"type": "file", "size": 10, "xet_hash": "h1"},
            f"{base}/sub/b.pdf": {"type": "file", "size": 20, "xet_hash": "h2"},
            f"{base}/notes.txt": {"type": "file", "size": 5, "xet_hash": "h3"},
            f"{base}/.hidden/x.pdf": {"type": "file", "size": 7, "xet_hash": "h4"},
            f"{base}/sub": {"type": "directory", "size": 0},
        }

    def glob(self, pattern: str, detail: bool = True) -> dict[str, dict[str, object]]:
        type(self).calls.append(("glob", pattern))
        base = pattern.removeprefix("hf://").split("*")[0].rstrip("/")
        return {  # an explicit glob is verbatim — include a .txt to prove NO ext filter runs
            f"{base}/a.pdf": {"type": "file", "size": 10, "xet_hash": "h1"},
            f"{base}/notes.txt": {"type": "file", "size": 5, "xet_hash": "h3"},
        }

    def read_bytes(self, path: str) -> bytes:
        return b"%PDF-"

    def url(self, path: str) -> str:
        return f"https://huggingface.co/{path}"


def test_hf_blobs_bare_dir_recurses_and_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bare `hf://` directory is expanded RECURSIVELY (`fs.find`) and filtered to the kind's
    extensions — the remote peer of the local `read_videos('/dir/')` recursion. Hidden paths, the
    wrong extension, and directory entries are all dropped; `hf://` is restored; version = xet hash;
    the byte read is deferred."""
    import chowder._native
    import huggingface_hub

    from tests._hf_source_stubs import install_inline_hf_worker

    install_inline_hf_worker(monkeypatch)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", _FakeHfFs)
    monkeypatch.setattr(chowder._native, "RemoteSource", _FakeRemoteSource)
    monkeypatch.setattr(_FakeRemoteSource, "calls", [])
    from chowder.arrow._source_kinds import DOCUMENT_EXTS
    from chowder.engine._backends import _hf_blobs

    out = list(_hf_blobs("hf://buckets/ns/name", DOCUMENT_EXTS))
    assert sorted(b.name for b in out) == [
        "hf://buckets/ns/name/a.pdf",
        "hf://buckets/ns/name/sub/b.pdf",
    ]
    assert ("find", "hf://buckets/ns/name") in _FakeHfFs.calls
    assert out[0].version in {"h1", "h2"}
    assert [kind for kind, _ in _FakeRemoteSource.calls] == ["new"]
    assert out[0].read() == b"%PDF-"
    assert out[1].read() == b"%PDF-"
    assert [kind for kind, _ in _FakeRemoteSource.calls] == ["new", "get", "get"]


def test_hf_blobs_explicit_glob_is_verbatim(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit `hf://` glob is used verbatim (`fs.glob`, no ext filter) — the user chose the
    pattern, so a non-media match it selected is kept, and `find`/`isdir` are never consulted."""
    import huggingface_hub

    from tests._hf_source_stubs import install_inline_hf_worker

    install_inline_hf_worker(monkeypatch)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", _FakeHfFs)
    from chowder.arrow._source_kinds import DOCUMENT_EXTS
    from chowder.engine._backends import _hf_blobs

    out = sorted(b.name for b in _hf_blobs("hf://datasets/ns/repo/*", DOCUMENT_EXTS))
    assert any(n.endswith("notes.txt") for n in out), "explicit glob is verbatim — no ext filter"
    assert ("glob", "hf://datasets/ns/repo/*") in _FakeHfFs.calls
    assert not any(c[0] in ("find", "isdir") for c in _FakeHfFs.calls), "wildcard skips dir stat"


def test_native_text_hf_resolution_carries_strong_content_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Hub listing's content hash becomes the strong HTTP ETag used by every native range."""
    import huggingface_hub

    from tests._hf_source_stubs import install_inline_hf_worker

    install_inline_hf_worker(monkeypatch)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", _FakeHfFs)
    resolved = _resolve_native_text_source("hf://buckets/ns/name")
    assert resolved == [
        (
            "https://huggingface.co/buckets/ns/name/notes.txt",
            "hf://buckets/ns/name/notes.txt",
            5,
            '"h3"',
            None,
            None,
        )
    ]


class _FakeRemoteSource:
    """Records is_dir/construction and returns a controlled listing — so the `_remote_blobs`
    dispatch (bare prefix → `is_dir` stat → recursive `**/*` list + filter; explicit glob / literal
    object → verbatim) is tested WITHOUT a real object store. Mirrors the Rust `RemoteSource`."""

    calls: ClassVar[list[tuple[str, str]]] = []

    @classmethod
    def from_url(cls, url, config):
        return cls(url, config)

    @staticmethod
    def uri_from_url(url):
        return url  # Fixture paths contain no URL escapes; wire tests cover normalization.

    def __init__(self, glob: str, config: dict[str, str]) -> None:
        type(self).calls.append(("new", glob))
        self._glob = glob

    @staticmethod
    def is_dir(glob: str, config: dict[str, str]) -> bool:
        _FakeRemoteSource.calls.append(("is_dir", glob))
        return not glob.rstrip("/").endswith(".pdf")

    def __iter__(self) -> object:
        if self._glob.endswith("/**/*"):
            base = self._glob[: -len("/**/*")]
            return iter(
                [
                    (f"{base}/a.pdf", 10, "e1", None, None),
                    (f"{base}/sub/b.pdf", 20, "e2", None, None),
                    (f"{base}/notes.txt", 5, "e3", None, None),
                    (f"{base}/.hidden/x.pdf", 7, "e4", None, None),
                ]
            )
        return iter([(self._glob, 10, "e1", None, None)])

    def get_pinned(self, listed: tuple[str, int, str, None, None]) -> bytes:
        type(self).calls.append(("get", listed[0]))
        return b"%PDF-"


def test_remote_blobs_bare_dir_recurses_and_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bare object-store PREFIX (a directory per `is_dir`) is listed RECURSIVELY (`**/*`) and
    filtered to the kind's extensions — the peer of the HF/local recursion. Nested keys survive; the
    wrong extension and hidden paths are dropped."""
    import chowder._native

    monkeypatch.setattr(chowder._native, "RemoteSource", _FakeRemoteSource)
    from chowder.arrow._source_kinds import DOCUMENT_EXTS
    from chowder.engine._backends import _remote_blobs

    out = sorted(b.name for b in _remote_blobs("s3://b/dir/", {}, lambda u: u, DOCUMENT_EXTS))
    assert out == ["s3://b/dir/a.pdf", "s3://b/dir/sub/b.pdf"]
    assert ("is_dir", "s3://b/dir/") in _FakeRemoteSource.calls
    assert ("new", "s3://b/dir/**/*") in _FakeRemoteSource.calls


def test_remote_blobs_literal_object_is_verbatim(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wildcard-free single object (not a directory per `is_dir`) is used verbatim — no `**/*`
    list, no ext filter (the user named the object)."""
    import chowder._native

    monkeypatch.setattr(chowder._native, "RemoteSource", _FakeRemoteSource)
    from chowder.arrow._source_kinds import DOCUMENT_EXTS
    from chowder.engine._backends import _remote_blobs

    out = [b.name for b in _remote_blobs("s3://b/dir/report.pdf", {}, lambda u: u, DOCUMENT_EXTS)]
    assert out == ["s3://b/dir/report.pdf"]
    assert not any(c == ("new", "s3://b/dir/report.pdf/**/*") for c in _FakeRemoteSource.calls)


# Resolve HF files to native HTTPS reads using a fake HfFileSystem; no network.


class _FakeHfFsJson:
    """A fake HfFileSystem returning a JSON tree, with a `url()` that mints a resolve URL — for the
    `_resolve_hf_source` dispatch (bare dir → recursive find + ext filter; glob → verbatim)."""

    def info(self, path: str) -> dict[str, object]:
        return {
            "name": path.removeprefix("hf://"),
            "type": "directory" if self.isdir(path) else "file",
            "size": 10,
        }

    def isdir(self, path: str) -> bool:
        return path.rstrip("/").rsplit(".", 1)[-1] not in {"json", "jsonl"}

    def find(self, path: str, detail: bool = True) -> dict[str, dict[str, object]]:
        base = path.removeprefix("hf://").rstrip("/")
        return {
            f"{base}/a.jsonl": {"type": "file", "size": 10},
            f"{base}/sub/b.json": {"type": "file", "size": 20},
            f"{base}/notes.txt": {"type": "file", "size": 5},
            f"{base}/sub": {"type": "directory", "size": 0},
        }

    def glob(self, pattern: str, detail: bool = True) -> dict[str, dict[str, object]]:
        base = pattern.removeprefix("hf://").split("*")[0].rstrip("/")
        return {f"{base}/a.jsonl": {"type": "file", "size": 10}}

    def url(self, path: str) -> str:
        return f"https://huggingface.co/{path}"


def test_resolve_hf_source_maps_files_to_resolve_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bare hf:// dir → the kind's files' https resolve URLs (via `fs.url`), ext-filtered. The
    `.txt` and the dir entry are dropped; the nested `.json` is kept."""
    import huggingface_hub

    from tests._hf_source_stubs import install_inline_hf_worker

    install_inline_hf_worker(monkeypatch)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", _FakeHfFsJson)
    from chowder.arrow._source_kinds import JSON_EXTS
    from chowder.engine._backends import _resolve_hf_source

    urls, stable_mapping = _resolve_hf_source("hf://buckets/ns/name", JSON_EXTS)
    assert stable_mapping
    assert sorted(urls) == [
        "https://huggingface.co/buckets/ns/name/a.jsonl",
        "https://huggingface.co/buckets/ns/name/sub/b.json",
    ]


def test_source_registry_caches_only_successful_explicit_hf_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successful stable exact-file mappings are reusable; cold resolution can perform
    listing/stat/URL I/O.
    Glob membership and empty misses are not cached as stable exact mappings."""
    import chowder.engine._backends as backends
    from chowder.engine._backends import SourceRegistry

    calls: list[str] = []

    def resolve(glob: str, _exts: frozenset[str]) -> tuple[list[str], bool]:
        calls.append(glob)
        if glob.endswith("missing.mcap"):
            return [], True
        return [f"https://huggingface.co/{glob.removeprefix('hf://')}"], True

    monkeypatch.setattr(backends, "_resolve_hf_source", resolve)
    registry = SourceRegistry(LocalBackend(cache_dir=None))
    exact = "hf://buckets/ns/name/run.mcap"
    glob = "hf://buckets/ns/name/*.mcap"
    extension_like_directory = "hf://buckets/ns/name/mcap"
    missing = "hf://buckets/ns/name/missing.mcap"

    assert registry.resolve_hf_source("mcap", exact) == registry.resolve_hf_source("mcap", exact)
    registry.resolve_hf_source("mcap", glob)
    registry.resolve_hf_source("mcap", glob)
    registry.resolve_hf_source("mcap", extension_like_directory)
    registry.resolve_hf_source("mcap", extension_like_directory)
    registry.resolve_hf_source("mcap", missing)
    registry.resolve_hf_source("mcap", missing)

    assert calls == [
        exact,
        glob,
        glob,
        extension_like_directory,
        extension_like_directory,
        missing,
        missing,
    ]


def test_source_registry_bounds_explicit_hf_file_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Engine-local exact-file cache is LRU-bounded for long-lived analytics sessions."""
    import chowder.engine._backends as backends
    from chowder.engine._backends import SourceRegistry

    calls: list[str] = []

    def resolve(glob: str, _exts: frozenset[str]) -> tuple[list[str], bool]:
        calls.append(glob)
        return [f"https://huggingface.co/{glob.removeprefix('hf://')}"], True

    monkeypatch.setattr(backends, "_resolve_hf_source", resolve)
    monkeypatch.setattr(backends, "_HF_EXPLICIT_FILE_CACHE_SIZE", 2)
    registry = SourceRegistry(LocalBackend(cache_dir=None))
    first = "hf://buckets/ns/name/first.mcap"
    second = "hf://buckets/ns/name/second.mcap"
    third = "hf://buckets/ns/name/third.mcap"

    registry.resolve_hf_source("mcap", first)
    registry.resolve_hf_source("mcap", second)
    registry.resolve_hf_source("mcap", first)  # refresh first; second becomes least-recently used
    registry.resolve_hf_source("mcap", third)
    registry.resolve_hf_source("mcap", second)

    assert calls == [first, second, third, second]


@pytest.mark.parametrize("route", ["blobs", "text", "native"])
def test_hf_encoded_revisions_use_upstream_commit_urls_per_listing(monkeypatch, route):
    from types import SimpleNamespace

    import chowder.engine._backends as backends
    import huggingface_hub
    from huggingface_hub.hf_file_system import HfFileSystemResolvedRepositoryPath

    root = "datasets/org/repo@refs/heads/branch"
    calls = []
    current = "a" * 40

    class HF:
        token = False
        endpoint = "https://huggingface.co"

        def isdir(self, _path):
            return False

        def glob(self, _path, detail):
            return {
                f"{root}/{name}.txt": {"type": "file", "size": 3, "blob_id": "content"}
                for name in ("one", "two")
            }

        def resolve_path(self, path):
            return HfFileSystemResolvedRepositoryPath(
                repo_type="dataset",
                repo_id="org/repo",
                revision="refs/heads/branch",
                path_in_repo=path.rsplit("/", 1)[1],
            )

        def url(self, path):
            resolved = self.resolve_path(path)
            return huggingface_hub.hf_hub_url(
                resolved.repo_id,
                resolved.path_in_repo,
                repo_type=resolved.repo_type,
                revision=resolved.revision,
            )

    def metadata(url, *, token):
        assert token is False
        assert "/resolve/refs%2Fheads%2Fbranch/" in url
        calls.append(url)
        return SimpleNamespace(commit_hash=current)

    from tests._hf_source_stubs import install_inline_hf_worker

    install_inline_hf_worker(monkeypatch)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", HF)
    monkeypatch.setattr(huggingface_hub, "get_hf_file_metadata", metadata)
    glob = f"hf://{root}/*.txt"

    def resolve():
        if route == "native":
            urls, stable = backends._resolve_hf_source(glob, frozenset({"txt"}))
            assert not stable
            return urls
        if route == "text":
            rows = backends._resolve_native_text_source(glob)
            assert [row[1] for row in rows] == [
                f"hf://{root}/{name}.txt" for name in ("one", "two")
            ]
            return [row[0] for row in rows]
        blobs = list(backends._hf_blobs(glob, frozenset({"txt"})))
        assert [blob.name for blob in blobs] == [
            f"hf://{root}/{name}.txt" for name in ("one", "two")
        ]
        # Deferred publication carries the resolved URL; no body is fetched.
        return [blob.read.args[0][0] for blob in blobs]

    for commit in ("a" * 40, "b" * 40):
        current = commit
        assert resolve() == [
            f"https://huggingface.co/datasets/org/repo/resolve/{commit}/{name}.txt"
            for name in ("one", "two")
        ]
    assert len(calls) == 2, "one metadata probe per revision/listing, not per file"


def test_hf_missing_revision_metadata_fails_without_caching(monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub
    from chowder.engine._backends import _hf_source_url

    fs = SimpleNamespace(
        url=lambda _: "https://huggingface.co/org/repo/resolve/refs%2Fheads%2Fbranch/a.txt",
        resolve_path=lambda _: SimpleNamespace(revision="refs/heads/branch", root="repo@branch"),
        token=False,
    )
    revisions = {}
    monkeypatch.setattr(
        huggingface_hub, "get_hf_file_metadata", lambda *_a, **_k: SimpleNamespace(commit_hash=None)
    )
    with pytest.raises(OSError, match="revision could not be resolved"):
        _hf_source_url(fs, "a.txt", revisions)
    assert revisions == {}


def test_hf_transport_etag_is_not_the_result_cache_content_hint():
    from types import SimpleNamespace

    from chowder.engine._backends import _hf_etag, _hf_version

    info = {
        "size": 123,
        "blob_id": "git-pointer",
        "lfs": SimpleNamespace(sha256="file-content"),
        "xet_hash": "xet-cas-object",
    }
    assert _hf_version(info) == "file-content"
    assert _hf_etag(info) == '"xet-cas-object"'
    del info["xet_hash"]
    assert _hf_etag(info) == '"file-content"'
    del info["lfs"]
    assert _hf_etag(info) == '"git-pointer"'
    del info["blob_id"]
    assert _hf_etag(info) is None


def test_source_registry_does_not_freeze_a_mutable_revision_commit(monkeypatch):
    import chowder.engine._backends as backends

    calls = []

    def resolve(glob, _exts):
        calls.append(glob)
        return [f"https://huggingface.co/org/repo/resolve/commit{len(calls)}/a.json"], False

    monkeypatch.setattr(backends, "_resolve_hf_source", resolve)
    registry = backends.SourceRegistry(LocalBackend(cache_dir=None))
    glob = "hf://datasets/org/repo@refs/heads/branch/a.json"
    assert registry.resolve_hf_source("json", glob) != registry.resolve_hf_source("json", glob)
    assert len(calls) == 2
    assert not registry._hf_explicit_file_urls


def test_is_hf_dataset_uri_yields_json_to_read_json() -> None:
    """The routing fix: a `hf://datasets/…` FILE with a dedicated reader's extension routes to that
    reader — `.json`/`.jsonl` → read_json, `.csv` → read_csv, `.parquet` → read_parquet, `.mcap` →
    read_mcap, `.pdf` → read_documents. Only a bare repo/split stays on the parquet dataset API."""
    from chowder.engine._hf_datasets import is_hf_dataset_uri

    assert not is_hf_dataset_uri("hf://datasets/org/repo/data.jsonl")
    assert not is_hf_dataset_uri("hf://datasets/org/repo/data.json")
    assert not is_hf_dataset_uri("hf://datasets/org/repo/*.jsonl")
    assert not is_hf_dataset_uri("hf://datasets/org/repo/data.csv")
    assert not is_hf_dataset_uri("hf://datasets/org/repo/*.csv")
    assert not is_hf_dataset_uri("hf://datasets/org/repo/data.parquet")
    assert not is_hf_dataset_uri("hf://datasets/org/repo/*.parquet")
    assert not is_hf_dataset_uri("hf://datasets/org/repo/run.mcap")
    assert not is_hf_dataset_uri("hf://datasets/org/repo/**/*.mcap")
    assert not is_hf_dataset_uri("hf://datasets/org/repo/doc.pdf")
    assert is_hf_dataset_uri("hf://datasets/org/repo")
    assert is_hf_dataset_uri("hf://datasets/org/repo/train")
