"""Local and Flight-remote source backends selected by the engine's location.

Source providers are exposed through ``SourceRegistry``; AI execution belongs to the
native transport. See ``src/flight/mod.rs``.

Session-held callbacks must capture a backend or model host, never the Engine: a
Rust-held closure back to the Engine creates a cycle invisible to Python's GC and
keeps the engine and model processes alive.
"""

from __future__ import annotations

import functools
import logging
import os
import re
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, cast

from chowder._cancel import capture_cancel_check, raise_if_cancelled
from chowder._progress import resolve_reporter
from chowder.runtime._isolated_worker import run_isolated_worker

if TYPE_CHECKING:
    from chowder.arrow._producer.shared import BlobSource
    from chowder.engine._s3 import S3Access
    from chowder.reader_config import ReaderConfig

_log = logging.getLogger(__name__)

_HF_EXPLICIT_FILE_CACHE_SIZE = 128

# Azure blob URI schemes object_store accepts. Note `az://container/path` does NOT encode the
# storage account — that comes from AZURE_STORAGE_ACCOUNT_NAME (or the `abfs://…@account…` /
# `https://account.blob.core.windows.net/…` forms carry it).
_AZURE_SCHEMES = ("az://", "abfs://", "abfss://", "adl://", "azure://")

# The subset of `_AZURE_SCHEMES` carrying the account in a dotted HOST (DuckDB's fully-qualified
# `az://{account}.blob.core.windows.net/{container}/…`) — the only forms object_store can't parse,
# so the only ones `_normalize_azure_uri` rewrites. Classify a new Azure scheme here if applicable.
_AZURE_REWRITE_SCHEMES = ("az://", "azure://")

# HuggingFace Hub uses huggingface_hub for auth, LFS and revisions, rather than
# object_store. Both feed the same blob producers.
_HF_SCHEME = "hf://"

# Glob prefixes that route ``read_documents`` to a REMOTE source (vs local): object storage via the
# Rust ``RemoteSource`` (s3/gs/az/http — same set ``register_object_store`` handles) OR HuggingFace
# Hub via ``huggingface_hub`` (``hf://``). ``_build_local_provider`` sub-routes by scheme.
_REMOTE_DOC_SCHEMES = ("s3://", "gs://", "http://", "https://", _HF_SCHEME, *_AZURE_SCHEMES)

# Object-store schemes with a `list` API — so a bare PREFIX can be a recursive "directory"
# (`RemoteSource.is_dir` + `store.list`). Plain HTTP has no listing (a bare-prefix stat would issue
# an unsupported PROPFIND), so an `http(s)` path is ALWAYS a single object / explicit URL.
_LISTABLE_SCHEMES = ("s3://", "gs://", *_AZURE_SCHEMES)


def _is_remote_doc_glob(glob: str) -> bool:
    """Whether ``glob`` points at a remote source (object storage or HuggingFace Hub) vs local."""
    return glob.startswith(_REMOTE_DOC_SCHEMES)


def _is_hf_glob(glob: str) -> bool:
    """Whether ``glob`` is a HuggingFace Hub URI (``hf://…``) — driven by ``huggingface_hub``, not
    the object_store stack."""
    return glob.startswith(_HF_SCHEME)


# Import the shared extension map lazily to avoid pyarrow cost at module load.


def _path_ext(name: str) -> str | None:
    """The lowercased extension of a path/glob's LAST component (``dir/*.jpeg`` → ``jpeg``,
    ``s3://b/x.PNG`` → ``png``), or ``None`` when there's no extension. Uses the last path
    segment so a dotted directory earlier in the path can't be mistaken for an extension."""
    tail = name.rsplit("/", 1)[-1]
    # For an http(s) URL, strip the query/fragment before the extension: a signed/direct media URL
    # (``video.mp4?token=abc``) otherwise yields ``mp4?token=abc`` and fails to route. Gated on the
    # scheme so a LOCAL glob keeps its ``?``/``#`` as literal wildcard/path chars.
    if name.startswith(("http://", "https://")):
        tail = re.split(r"[?#]", tail, maxsplit=1)[0]
    dot = tail.rfind(".")
    if dot <= 0 or dot == len(tail) - 1:
        return None
    return tail[dot + 1 :].lower()


def resolve_source_kind(name: str) -> str | None:
    """Route a bare ``FROM`` path/glob to its source kind by extension — the bare-path dispatch the
    Rust ``GlobSchemaProvider`` calls. Returns the kind (a key of ``EXTS_BY_KIND``) for a recognized
    extension, or ``None``
    for an ordinary table name (``FROM orders``) so it falls through to a normal "table not found"
    instead of being silently globbed.

    A path-shaped name (a glob metacharacter or a ``/`` separator, e.g. ``FROM '/data/'`` or
    ``FROM '/data/*'``) with NO recognized extension is genuinely AMBIGUOUS — a folder/glob may hold
    any source kind, each a *different* Arrow schema, and the engine won't silently guess one (it
    used to default to ``read_documents``, which returned a misleading empty documents table when
    the folder actually held media). It raises ``ValueError`` naming the explicit source functions
    (enumerated from ``READ_FN_BY_KIND``, so a NEW kind is offered here the day it registers — this
    guidance is exactly what goes stale when hand-maintained) and the add-an-extension escape hatch.
    An explicit ``read_documents('/data/')`` / ``read_images(...)`` / … carries the kind, so it is
    never ambiguous. A plain identifier (no ext, no path shape) → ``None``."""
    from chowder.arrow._source_kinds import EXTS_BY_KIND, READ_FN_BY_KIND

    ext = _path_ext(name)
    for kind, exts in EXTS_BY_KIND.items():
        if ext in exts:
            return kind
    if any(c in name for c in "/*?["):
        # Derive reader guidance from the kind map so new readers cannot be omitted.
        first, *rest = READ_FN_BY_KIND.values()
        readers = " / ".join([f"{first}({name!r})", *(f"{fn}(...)" for fn in rest)])
        raise ValueError(
            f"can't infer a source kind from {name!r}: a path with no file extension may hold any "
            f"of chowder's source kinds, each a different schema. Use an explicit source "
            f"function — {readers} — or add an extension to the glob (e.g. '/data/*.pdf')."
        )
    return None


class SourceRegistry:
    """Kind-keyed source-provider registry handed to the Rust ``ChowderSession``. Rust calls
    ``resolve_kind(name)`` (the bare-path router) and ``make(kind, glob)`` (build the streaming
    provider for a kind; every source is read by the client). It holds only a ``Backend`` —
    never the ``Engine`` — so the Rust session capturing it can't form the Engine cycle (see the
    module cycle note)."""

    def __init__(self, backend: Backend, s3_access: S3Access | None = None) -> None:
        from chowder.engine._s3 import S3Access

        self._backend = backend
        self._s3_access = s3_access if s3_access is not None else S3Access()
        # Most explicit HF files resolve to the same host/revision/path URL spelling. Cache
        # that pure mapping for this Engine session so Relation construction, explain(), and
        # related queries do not repeatedly invoke HfFileSystem listing. Object metadata is still
        # HEADed by the native store on every plan, so replacement/deletion and ETag/version pinning
        # remain fresh. Globs/directories and empty results are never cached because membership can
        # change.
        self._hf_explicit_file_urls: OrderedDict[tuple[str, str], tuple[str, ...]] = OrderedDict()

    def resolve_kind(self, name: str) -> str | None:
        return resolve_source_kind(name)

    def make(self, kind: str, glob: str, window_s: float | None = None) -> Any:
        # ``window_s`` is the read_videos/read_audio sampling window in seconds (None → default);
        # ignored by document/image. Passed for every kind so the Rust seam stays uniform.
        from chowder.arrow._source_kinds import READ_FN_BY_KIND

        with self._s3_access.scope(READ_FN_BY_KIND.get(kind, kind)):
            return self._backend.make_provider(kind, glob, window_s)

    def resolve_hf_source(self, kind: str, glob: str) -> list[str]:
        """Resolve a ``hf://`` glob for ``kind`` (datasets or buckets) to its files' https resolve
        URLs, so a DataFusion-native ``ListingTable`` streams them (range GETs) — the HF peer of the
        s3/gs/az object-store path. Called from Rust (``build_native_listing_table``) when a native
        source is asked for a ``hf://`` glob. HF enumeration/auth stays in ``HfFileSystem`` (its own
        robust client), never reimplemented. A bare dir is filtered to the kind's extensions."""
        from chowder.arrow._producer.shared import _has_glob_magic
        from chowder.arrow._source_kinds import EXTS_BY_KIND

        exts = EXTS_BY_KIND[kind]
        # Only an explicit single file has fixed membership. Derive "is a glob" from the same
        # predicate every source lister uses, so the cache cannot disagree with what gets listed.
        cacheable = not _has_glob_magic(glob) and _path_ext(glob) in exts
        key = (kind, glob)
        if cacheable and (cached := self._hf_explicit_file_urls.get(key)) is not None:
            self._hf_explicit_file_urls.move_to_end(key)
            return list(cached)
        resolved, stable_mapping = _resolve_hf_source(glob, exts)
        if cacheable and stable_mapping and resolved:
            self._hf_explicit_file_urls[key] = tuple(resolved)
            self._hf_explicit_file_urls.move_to_end(key)
            if len(self._hf_explicit_file_urls) > _HF_EXPLICIT_FILE_CACHE_SIZE:
                self._hf_explicit_file_urls.popitem(last=False)
        return resolved

    def resolve_text_source(self, glob: str) -> list[_ResolvedTextSource]:
        """Resolve ``read_text`` to scan/display paths plus discovered object metadata.

        Discovery remains here so the native migration preserves the existing recursive
        ``.txt``/``.log`` directory contract, hidden-file filtering, HF resolution, and URI aliases.
        DataFusion opens and streams the bytes natively without re-statting every discovered object;
        the identity fields pin those reads to the object observed here.
        """
        with self._s3_access.scope("read_text"):
            return _resolve_native_text_source(glob)


def _aws_creds_from_botocore() -> dict[str, str] | None:
    """The active AWS credentials via botocore's full provider chain — env → ``~/.aws`` profile →
    SSO → ECS → IMDS — as **object_store config keys** (``aws_access_key_id`` …). A missing chain
    returns unsigned config with the profile region, or ``None`` if no region is configured.

    object_store (chowder's remote-I/O stack) reads creds from **env vars + IMDS only** — not
    ``~/.aws/credentials`` — so a user's ``aws configure`` profile is invisible to it (the gap
    DuckDB's ``aws`` extension closes via the AWS SDK chain). botocore is that same chain; the keys
    here are handed to object_store's builder verbatim. Raises ``ModuleNotFoundError`` if botocore
    isn't installed."""
    import botocore.session  # type: ignore[import-untyped]

    session = botocore.session.Session()
    # Only an unavailable IMDS endpoint means "no instance credentials". Other provider
    # failures (SSO, assume-role, credential_process, partial credentials) must stay actionable.
    from botocore.exceptions import (  # type: ignore[import-untyped]
        ConnectTimeoutError,
        EndpointConnectionError,
        ProxyConnectionError,
        ReadTimeoutError,
    )

    for provider in session.get_component("credential_provider").providers:
        if provider.METHOD == "iam-role":
            load = provider.load

            def load_instance_credentials(load: Any = load) -> Any:
                try:
                    return load()
                except (
                    ConnectTimeoutError,
                    EndpointConnectionError,
                    ProxyConnectionError,
                    ReadTimeoutError,
                ):
                    return None

            provider.load = load_instance_credentials
    creds = session.get_credentials()
    region = session.get_config_variable("region")
    if creds is None:
        region = os.environ.get("AWS_REGION") or region
        # Region selection is useful even when the chain found no credentials.
        return (
            {
                "aws_skip_signature": "true",
                "chowder_s3_anonymous": "fallback",
                "aws_region": region,
            }
            if region
            else None
        )
    frozen = creds.get_frozen_credentials()
    config = {
        "aws_access_key_id": frozen.access_key,
        "aws_secret_access_key": frozen.secret_key,
    }
    if frozen.token:
        config["aws_session_token"] = frozen.token
    if region:
        config["aws_region"] = region
    return config


def _resolve_remote_config(glob: str) -> dict[str, str]:
    """Resolve object_store credential config for a remote glob, the way the AWS/Azure CLIs and
    DuckDB do — returned EXPLICITLY for the store builder (never written to ``os.environ``), fresh
    per build (no process-global state) so a refreshed token propagates. Empty dict = object_store's
    ``from_env`` resolves it natively.

    Per-backend, by *who can resolve what* (object_store reads env creds for all; the CLI/profile
    login differs):
    - ``s3://`` — botocore bridges the profile/SSO chain; a missing credential result selects
      unsigned access, while provider failures remain errors. See :func:`_aws_config`.
    - ``az://`` etc. — object_store uses ``az login`` only with ``azure_use_azure_cli``, flipped on
      when the CLI is present. See :func:`_azure_config`.
    - ``gs://`` — object_store reads gcloud ADC (well-known file + GOOGLE_*) natively → empty.
    - ``http(s)`` / local — no creds."""
    if glob.startswith("s3://"):
        from chowder.engine._s3 import current

        context = current()
        try:
            config = _aws_config()
        except Exception as error:
            if context is None:
                raise
            error.add_note(f"S3 reader: {context[1]}")
            raise
        mode = config.get("chowder_s3_anonymous")
        if mode is not None and context is not None:
            access, reader = context
            config = {**config, "chowder_s3_reader": reader}
            access.note("/".join(glob.split("/", 3)[:3]), mode)
        return config
    if glob.startswith(_AZURE_SCHEMES):
        return _azure_config()
    return {}


class _S3ConfigurationError(ValueError):
    """A safe, key-specific S3 configuration explanation for acquisition errors."""


def _aws_config() -> dict[str, str]:
    """Use the credential chain with unsigned fallback when it finds nothing.

    AWS_SKIP_SIGNATURE=true forces unsigned access. False leaves the normal chain and
    automatic fallback policy in effect; it does not require authenticated requests.
    """
    from chowder.engine._s3 import current

    skip = os.environ.get("AWS_SKIP_SIGNATURE", "false").lower()
    if skip not in {"true", "false", "1", "0", "on", "off", "yes", "no", "y", "n"}:
        raise _S3ConfigurationError(
            "AWS_SKIP_SIGNATURE must be a boolean (true/false, 1/0, on/off, yes/no, y/n)"
        )
    if skip in {"true", "1", "on", "yes", "y"}:
        config = {"aws_skip_signature": "true", "chowder_s3_anonymous": "forced"}
        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        if not region:
            # Read only addressing settings. Forced unsigned access must not discover or
            # refresh credentials, or require an otherwise usable credential profile.
            try:
                import botocore.session
                from botocore.exceptions import BotoCoreError
            except ModuleNotFoundError:
                pass
            else:
                with suppress(BotoCoreError):
                    region = botocore.session.Session().get_config_variable("region")
        if region:
            config["aws_region"] = region
        return config
    if os.environ.get("AWS_ACCESS_KEY_ID"):
        return {"aws_skip_signature": "false"} if "AWS_SKIP_SIGNATURE" in os.environ else {}
    try:
        context = current()
        resolved = (
            context[0].credentials(_aws_creds_from_botocore)
            if context is not None
            else _aws_creds_from_botocore()
        )
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "No AWS credentials in the environment, and botocore isn't installed "
            "to resolve your ~/.aws profile / SSO / instance role. `pip install boto3`, or export "
            "AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY."
        ) from e
    if resolved is None:
        return {"aws_skip_signature": "true", "chowder_s3_anonymous": "fallback"}
    return resolved


def _azure_config() -> dict[str, str]:
    """object_store config enabling the Azure CLI credential (``az login``) when the CLI is present.

    object_store's DEFAULT Azure chain falls to managed-identity/IMDS when no env creds are set — it
    uses ``az login`` ONLY if ``azure_use_azure_cli`` is on, so we flip it. Explicit env creds
    (account key, SAS, service principal) are checked FIRST in object_store's chain, so this never
    overrides them — the az CLI is invoked only when nothing higher-priority exists. On a host with
    no CLI (a managed-identity VM) we stay out of the way → object_store's managed-identity path.
    (An ``az://`` account comes from AZURE_STORAGE_ACCOUNT_NAME — addressing, not a credential.)"""
    import shutil

    if shutil.which("az"):
        return {"azure_use_azure_cli": "true"}
    return {}


def _normalize_azure_uri(glob: str) -> tuple[str, Callable[[str], str]]:
    """Rewrite DuckDB's fully-qualified Azure URI — ``az://{account}.{blob|dfs}.core.windows.net/
    {container}/path`` (also ``azure://``) — into object_store's native
    ``abfss://{container}@{host}/path``, so a self-contained Azure URI needs NO
    ``AZURE_STORAGE_ACCOUNT_NAME``. object_store rejects the DuckDB spelling (it reads ``az://X`` as
    container ``X`` and bars a dotted ``X``); the rewrite hands it the account-in-userinfo form it
    parses.

    Returns ``(normalized_glob, to_source)``. ``to_source`` maps a per-object URI object_store
    produces (in the normalized form) back to the shape the USER passed, so ``PAGE_SCHEMA.source``
    reflects their input rather than chowder's internal rewrite — it's the identity when nothing was
    rewritten. The short ``az://{container}/path`` (no dot in the host → account from env) and the
    already-native ``abfs[s]://…@…`` forms pass through untouched. Hand-split (not ``urllib``) so a
    glob metacharacter in the path — ``?``, ``*`` — isn't mangled as a query/fragment."""
    identity: tuple[str, Callable[[str], str]] = (glob, lambda uri: uri)
    scheme = next((s for s in _AZURE_REWRITE_SCHEMES if glob.startswith(s)), None)
    if scheme is None:
        return identity
    authority, _, path = glob[len(scheme) :].partition("/")
    if "@" in authority or "." not in authority:
        return identity  # already a userinfo form, or the short container-only form (env account)
    container, _, key = path.partition("/")
    if not container:
        return identity  # no container segment — let object_store surface a clear error
    normalized = f"abfss://{container}@{authority}/{key}"
    # Per-object URIs come back as `abfss://{container}@{authority}/{objkey}`; restore the user's
    # `{scheme}{authority}/{container}/{objkey}` shape for the source column. (Fetching still uses
    # the normalized URI — only the displayed `source` is mapped back.)
    norm_prefix = f"abfss://{container}@{authority}/"
    orig_prefix = f"{scheme}{authority}/{container}/"

    def to_source(uri: str) -> str:
        return orig_prefix + uri[len(norm_prefix) :] if uri.startswith(norm_prefix) else uri

    return normalized, to_source


def _open_remote_listing(
    glob: str, config: dict[str, str], exts: frozenset[str]
) -> tuple[Any, Iterator[tuple[str, int, str | None, str | None, int | None]]]:
    """Return one ``RemoteSource`` and its filtered object-metadata iterator.

    This is the shared owner of object-store directory detection, recursive expansion, and
    extension filtering. Blob-backed sources and native ``read_text`` discovery intentionally use
    the same listing semantics; only their consumers differ after metadata discovery.
    """
    from chowder._native import RemoteSource
    from chowder.arrow._producer.shared import _dir_file_selected, _has_glob_magic

    base: str | None = None
    listable = glob.startswith(_LISTABLE_SCHEMES) and not _has_glob_magic(glob)
    if listable and RemoteSource.is_dir(glob, config):
        base = glob.rstrip("/")
        source = RemoteSource(base + "/**/*", config)
    else:
        source = RemoteSource(glob, config)

    entries = (
        (uri, size, etag, version, last_modified_ns)
        for uri, size, etag, version, last_modified_ns in source
        if base is None or _dir_file_selected(uri, base, exts)
    )
    return source, entries


def _remote_blobs(
    glob: str, config: dict[str, str], to_source: Callable[[str], str], exts: frozenset[str]
) -> Iterator[BlobSource]:
    """Lazy ``BlobSource`` stream over object storage for a remote ``read_documents`` glob.

    ``config`` is the resolved object_store credential config (:func:`_resolve_remote_config`),
    handed to the Rust ``RemoteSource`` so the store is built with explicit creds — no env mutation.
    ``to_source`` (:func:`_normalize_azure_uri`) maps each object's URI back to the form the user
    passed, for ``PAGE_SCHEMA.source`` — the fetch uses the real (object_store) URI; only the
    displayed name is mapped. We list matching keys **without** fetching, skip oversize objects
    from the listed size (no wasted GET), and yield a ``BlobSource`` whose ``read`` defers the
    ``get``. Two laziness wins compound: a downstream ``LIMIT`` short-circuits the ``list`` (the
    parser closing this iterator), and a warm **URI cache** hit on an unchanged ``(uri, etag)``
    skips the ``read`` (the GET) — so an unchanged corpus re-runs with only a `list`. The existing
    source window and per-source size cap bound materialization. ``etag`` is the version token;
    ``None`` (no etag) → content-addressed.

    Ray-model bare-directory recursion (the peer of ``_hf_blobs`` / local ``_expand_source_glob``):
    a bare PREFIX (no glob metacharacter, and a real object-store "directory" — a prefix WITH
    children, per ``RemoteSource.is_dir``, the stat) is listed RECURSIVELY (``store.list``, which is
    inherently recursive over the flat keyspace) and filtered to the kind's ``exts`` via the SAME
    ``_dir_file_selected`` local + HF use; an explicit glob / single object is used verbatim."""
    from chowder.arrow._producer.shared import (
        BlobSource,
        _max_file_bytes,
        _ObjectStoreReader,
        _skip_oversize,
    )

    max_bytes = _max_file_bytes()
    source, entries = _open_remote_listing(glob, config, exts)
    for uri, size, etag, version, last_modified_ns in entries:
        display = to_source(uri)
        if _skip_oversize(display, size, max_bytes):
            continue
        # BlobSource.name supplies both displayed source and URI-cache identity; retain the
        # user’s spelling. The range reader uses the same store and listed size to avoid a HEAD.
        yield BlobSource(
            display,
            read=functools.partial(source.get_pinned, (uri, size, etag, version, last_modified_ns)),
            version=version or etag,
            open_handle=functools.partial(
                _ObjectStoreReader,
                source,
                uri,
                size,
                etag=etag,
                version=version,
                last_modified_ns=last_modified_ns,
            ),
            size=size,
        )


class Backend(Protocol):
    """The location-agnostic SOURCE port. ``LocalBackend`` / ``RemoteBackend`` implement it;
    the Engine picks one and every source function (``read_documents``/``read_images``) sees only
    this interface, via the :class:`SourceRegistry`."""

    def make_provider(self, kind: str, glob: str, window_s: float | None = None) -> Any:
        """Producer port: a streaming provider of ``kind``
        (``"document"``/``"image"``/``"video"``/``"audio"``) for ``glob``. ``window_s`` is the
        read_videos/read_audio sampling window in seconds (ignored otherwise)."""
        ...


# Pass dependencies explicitly: the provider retained by Rust must not capture Engine.
# Providers are created at plan time; their factories run per scan.
def _build_local_provider(
    glob: str,
    cache_dir: str | None,
    progress: Any = None,
    onnx_runtime: Any = None,
    reader_config: ReaderConfig | None = None,
    remote_transport: Any = None,
) -> Any:
    """Streaming provider for ``glob`` (in-process parse) — local filesystem, or, for a remote
    scheme, object storage (dispatched to :func:`_build_object_store_provider`). A bad glob raises
    here, before any parsing. ``progress`` is a ``ProgressRouter`` leaf (read per scan; never the
    Engine — see the cycle note above), or ``None`` to disable."""
    from chowder._native import PyGenProvider
    from chowder.arrow._producer import document
    from chowder.arrow._source_kinds import SOURCE_PROGRESS_PHASE_IDS
    from chowder.arrow.schema import PAGE_SCHEMA

    if not isinstance(glob, str) or not glob.strip():
        raise ValueError(f"read_documents: glob must be a non-empty string, got {glob!r}")
    if _is_hf_glob(glob):
        return _build_hf_provider(
            glob, cache_dir, progress, onnx_runtime, reader_config, remote_transport
        )
    if _is_remote_doc_glob(glob):
        return _build_object_store_provider(
            glob, cache_dir, progress, onnx_runtime, reader_config, remote_transport
        )

    if remote_transport is not None:
        from chowder.arrow._producer.shared import _max_file_bytes

        def count_probe() -> int | None:
            max_bytes = remote_transport.max_file_bytes
            if max_bytes is None:
                return None
            return document.count_document_pages(glob, max_bytes=min(_max_file_bytes(), max_bytes))

        return _build_blob_provider(
            functools.partial(document.local_document_blobs, glob),
            cache_dir,
            progress,
            onnx_runtime,
            reader_config,
            remote_transport,
            count_probe=count_probe,
        )

    def factory(hints: Any) -> Any:
        columns, limit, budget, filters = (
            hints.columns,
            hints.limit,
            hints.budget,
            hints.filters,
        )

        # columns and limit carry DataFusion projection and static quota pushdowns. budget
        # is the growable AI-filter parse budget when WHERE prevents LIMIT pushdown.
        # Resolve context at first pull: plan-owned providers can serve concurrent reruns.
        def _stream() -> Any:
            prog = resolve_reporter(progress)
            # Local and Flight document adapters feed the shared document pipeline;
            # their feeder and transport ownership differ.
            yield from document.iter_document_batches(
                glob,
                columns=columns,
                cache_dir=cache_dir,
                limit=limit,
                filters=filters,
                budget=budget,
                progress=prog,
                _onnx_runtime=onnx_runtime,
                _scan_progress=hints.progress,
                _reader_config=reader_config,
            )

        return _stream()

    # CountStarProbeRule probes local page counts only for count(*), never LIMIT/SELECT*.
    # Keep the module reference patchable in tests.
    count_probe = functools.partial(document.count_document_pages, glob)
    return PyGenProvider(
        PAGE_SCHEMA,
        factory,
        count_probe,
        list(document.DOCUMENT_PUSHDOWN_COLS),
        SOURCE_PROGRESS_PHASE_IDS["document"],
    )


def _build_blob_provider(
    blobs: Callable[[], Iterator[BlobSource]],
    cache_dir: str | None,
    progress: Any = None,
    onnx_runtime: Any = None,
    reader_config: ReaderConfig | None = None,
    remote_transport: Any = None,
    *,
    count_probe: Callable[[], int | None] | None = None,
) -> Any:
    """Streaming ``read_documents`` provider over a lazy ``BlobSource`` factory — the shared shape
    for every remote document source (object storage, HuggingFace Hub). ``blobs()`` is re-invoked
    per scan (a fresh feed each time). This factory forwards static ``limit`` but not
    ``hints.budget``. Object-store/HF bytes
    may be parsed locally; only the ``remote_transport`` branch sends the static page
    budget over a compute exchange. Cooperative early-exit stops remaining admitted work.
    ``progress`` is the
    execution-keyed router leaf; its exact reporter is resolved at first pull. See
    ``remote-document-sources.md``.
    """
    from chowder._native import PyGenProvider
    from chowder.arrow._producer import document
    from chowder.arrow._source_kinds import SOURCE_PROGRESS_PHASE_IDS
    from chowder.arrow.schema import PAGE_SCHEMA

    def factory(hints: Any) -> Any:
        columns, limit, filters = hints.columns, hints.limit, hints.filters

        def _stream() -> Any:
            prog = resolve_reporter(progress)
            yield from document.iter_document_batches_from_blobs(
                blobs(),
                columns=columns,
                cache_dir=cache_dir,
                limit=limit,
                filters=filters,
                progress=prog,
                _onnx_runtime=onnx_runtime,
                _scan_progress=hints.progress,
                _reader_config=reader_config,
                _remote_transport=remote_transport,
            )

        return _stream()

    provider = PyGenProvider(
        PAGE_SCHEMA,
        factory,
        count_probe,
        list(document.DOCUMENT_PUSHDOWN_COLS),
        SOURCE_PROGRESS_PHASE_IDS["document"],
    )
    if remote_transport is None:
        return provider

    def needs_parse() -> bool:
        from chowder.arrow._producer.shared import _max_file_bytes

        limit = remote_transport.max_file_bytes
        max_bytes = _max_file_bytes() if limit is None else min(_max_file_bytes(), limit)
        return document.remote_scan_needs_parse(blobs(), cache_dir=cache_dir, max_bytes=max_bytes)

    # A remote scan parses on the `parse` GPU stage unless it reads only metadata, which is
    # answered locally; its query reserves the stage only if `needs_parse` finds a source missing
    # the cache's lookup hints.
    return _on_gpu_stage(
        provider, "parse", sorted(document._DOCUMENT_METADATA_COLUMNS), needs_parse
    )


def _build_object_store_provider(
    glob: str,
    cache_dir: str | None,
    progress: Any = None,
    onnx_runtime: Any = None,
    reader_config: ReaderConfig | None = None,
    remote_transport: Any = None,
) -> Any:
    """Streaming provider for a remote ``read_documents`` glob (object storage): list+get the blob
    bytes lazily (the Rust ``RemoteSource``) into the shared blob parse engine."""
    # Accept DuckDB's fully-qualified `az://account.blob.core.windows.net/container/…` (no env var)
    # by normalizing it to object_store's native `abfss://container@account…` form. ``to_source``
    # maps each object's URI back to the user's form for the ``source`` column.
    glob, to_source = _normalize_azure_uri(glob)
    # Resolve credentials at plan time: profiles/SSO reach the native store, while a missing
    # result explicitly selects anonymous access without another native IMDS lookup.
    # The resolved config is passed EXPLICITLY to the store (no os.environ mutation).
    config = _resolve_remote_config(glob)
    from chowder.arrow._source_kinds import DOCUMENT_EXTS

    return _build_blob_provider(
        lambda: _remote_blobs(glob, config, to_source, DOCUMENT_EXTS),
        cache_dir,
        progress,
        onnx_runtime,
        reader_config,
        remote_transport,
    )


def _hf_version(info: dict[str, Any]) -> str | None:
    """The URI-cache version token: the LFS content sha256 (content-addressed) when the file is
    LFS-stored, else the git blob id, else the Xet hash. An unchanged file (same token) skips the
    re-download. (``HfFileSystem`` sets ``info['lfs']`` to a ``BlobLfsInfo``, which exposes
    ``sha256`` as an attribute — ``getattr`` covers it.)"""
    sha256 = getattr(info.get("lfs"), "sha256", None)
    return sha256 or info.get("blob_id") or info.get("xet_hash")


def _hf_source_url(
    fs: Any, path: str, revisions: dict[str, str], *, literal_file: bool = False
) -> str:
    """Resolve HF files without losing escaped revision separators in ObjectStore.

    Ordinary URLs remain aliases (and require no extra metadata request).
    Revisions containing '/' need a commit URL, as in the converted-dataset
    resolver. HF owns both resolution and URL construction; never rewrite raw
    URL segments or use an expiring CDN redirect as source authority.
    The revision map lives for one listing only, not across queries.
    """
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    url: str
    if literal_file:
        from urllib.parse import quote

        from huggingface_hub.hf_file_system import HfFileSystemResolvedBucketPath

        # fs.url() calls isdir(), which can list an entire parent directory. Materialized source
        # rows already identify files: resolve the path with HF, then construct its file URL.
        resolved = fs.resolve_path(path)
        if isinstance(resolved, HfFileSystemResolvedBucketPath):
            return f"{fs.endpoint}/buckets/{resolved.bucket_id}/resolve/{quote(resolved.path)}"
        url = hf_hub_url(
            resolved.repo_id,
            resolved.path_in_repo,
            repo_type=resolved.repo_type,
            revision=resolved.revision,
            endpoint=fs.endpoint,
        )
    else:
        url = fs.url(path)
    if "%2f" not in url.lower():
        return url
    resolved = fs.resolve_path(path)
    if "/" not in getattr(resolved, "revision", ""):
        return url
    commit = revisions.get(resolved.root)
    if commit is None:
        commit = get_hf_file_metadata(url, token=fs.token).commit_hash
        if not commit:
            raise OSError(f"HF source revision could not be resolved for {path!r}")
        revisions[resolved.root] = commit
    return hf_hub_url(
        resolved.repo_id,
        resolved.path_in_repo,
        repo_type=resolved.repo_type,
        revision=commit,
        endpoint=fs.endpoint,
    )


def _hf_etag(info: dict[str, Any]) -> str | None:
    """Derive the transport ETag from HF's listing metadata.

    Xet's final response ETag is its CAS hash, not the LFS content SHA used
    by the client result-cache hint. HF supplies both in the listing; retain
    their distinct contracts without another HEAD or parsing a redirect URL.
    """
    identity = info.get("xet_hash") or _hf_version(info)
    return None if identity is None else f'"{identity}"'


def _open_hf_media(source: Any, uri: str) -> Any:
    """Use HF's URL/auth resolution with the shared version-checked range reader.

    HEAD the resolved object at open, not its potentially stale listing. The native
    reader validates both conditional requests and each response's strong identity.
    No model/service credentials or source bytes are persisted by this opener.
    """
    from chowder.arrow._producer.shared import _ObjectStoreReader

    uri, size, etag, version, modified = source.head(uri)
    return _ObjectStoreReader(
        source,
        uri,
        size,
        etag=etag,
        version=version,
        last_modified_ns=modified,
        # Match the previous HF buffered file's five-MiB range coalescing. Smaller
        # object-store defaults amplify resolve/redirect round trips for media.
        readahead=5 * 1024 * 1024,
    )


class _ResolvedHfFile(TypedDict):
    path: str
    url: str | None  # Oversize blobs are reported without resolving their URL.
    size: int
    etag: str | None
    cache_version: str | None


def _required_hf_url(item: _ResolvedHfFile) -> str:
    url = item["url"]
    if url is None:
        raise RuntimeError(f"HF source discovery returned no URL for {item['path']!r}")
    return url


def _resolved_hf_files(
    glob: str, exts: frozenset[str], *, max_bytes: int | None = None
) -> tuple[list[_ResolvedHfFile], bool]:
    """Own HF enumeration and URL resolution in a cancellable provider process.

    Reuse the artifact worker's request, cancellation and reaping machinery, not
    its download contract. No file payloads or resident models enter this worker.
    HF auth/cache/endpoint environment is inherited; parent-only SDK mutations are
    deliberately not a supported cross-process configuration surface.
    """
    return cast(
        "tuple[list[_ResolvedHfFile], bool]",
        run_isolated_worker(
            "chowder.engine._hf_source_worker",
            (glob, exts, max_bytes),
            capture_cancel_check(),
            label="HF source discovery",
        ),
    )


def _hf_blobs(glob: str, exts: frozenset[str]) -> Iterator[BlobSource]:
    """Lazy ``BlobSource`` stream over a HuggingFace ``hf://`` path — a repo glob
    (``hf://datasets/<org>/<repo>/<path>``) OR a bucket (``hf://buckets/<ns>/<name>/<path>``); both
    are ``HfFileSystem`` paths, so ONE lister serves them.

    ``huggingface_hub.HfFileSystem`` does the ``hf://`` listing, private auth (HF token via the
    ``HF_TOKEN`` env var or ``hf auth login``), LFS/Xet, and revisions. We list matching files
    WITHOUT fetching, skip oversize from the listed size (no wasted download), and defer each byte
    ``read``. Two laziness wins compound, like the object-store path: a downstream ``LIMIT``
    short-circuits the feed (the parser closes this iterator), and a warm **URI cache** hit on an
    unchanged ``(uri, sha)`` skips the download. The existing source window and per-source cap
    bound materialization. ``hf://`` is restored onto each protocol-stripped key for
    ``PAGE_SCHEMA.source`` and the URI-cache key. Complete payloads use native pinned acquisition;
    HF's client remains responsible for listing/auth/URL resolution, not the byte-read loop.

    A bare DIRECTORY (``hf://buckets/<ns>/<name>/`` — no glob metacharacter) is expanded RECURSIVELY
    (``fs.find``, HF's ``FileSelector(recursive=True)``) and filtered to the kind's ``exts`` (the
    remote peer of local ``_expand_source_glob``); an explicit glob / literal file is used verbatim
    (``fs.glob``). ``fs.isdir`` is the stat that tells them apart — Ray Data's
    ``FileType.Directory`` check, never a name heuristic."""
    from huggingface_hub import get_token

    from chowder._native import RemoteSource
    from chowder.arrow._producer.shared import BlobSource, _max_file_bytes, _skip_oversize

    max_bytes = _max_file_bytes()
    source = None

    files, _stable = _resolved_hf_files(glob, exts, max_bytes=max_bytes)
    for item in files:
        raise_if_cancelled()
        path = item["path"]
        uri = f"{_HF_SCHEME}{path}"  # restore hf:// → user's form for source + the URI-cache key
        size = item["size"]
        if _skip_oversize(uri, size, max_bytes):
            continue
        url = _required_hf_url(item)
        listed = (url, size, item["etag"], None, None)
        if source is None:
            token = get_token()
            # One native client per listing, not one TLS/client setup per file.
            # Construction issues no HEAD/GET; warm URI-cache hits remain fetch-free.
            source = RemoteSource.from_url(listed[0], {"bearer_token": token} if token else {})
        # Native listing URIs carry raw keys, not percent-encoded URL paths.
        # Keep the external URL contract for native text resolution unchanged.
        listed = (source.uri_from_url(listed[0]), *listed[1:])
        yield BlobSource(
            uri,
            read=functools.partial(source.get_pinned, listed),
            version=item["cache_version"],
            open_handle=functools.partial(_open_hf_media, source, listed[0]),
            size=size,
        )


def _hf_list_files(fs: Any, glob: str, exts: frozenset[str]) -> list[tuple[str, dict[str, Any]]]:
    """List a ``hf://`` glob (datasets OR buckets) to ``(protocol-stripped key, info)`` pairs for
    every matching FILE — the shared ``HfFileSystem`` enumeration behind BOTH ``_hf_blobs`` (the
    whole-file blob layer for read_documents/media/…) AND :func:`_resolve_hf_source` (the
    native-streaming resolve-URL layer for read_json). Delegating enumeration to ``HfFileSystem`` is
    the load-bearing choice: repo-type/bucket/revision/Xet logic stays in HF's own client (robust by
    construction), never reimplemented.

    ``detail=True`` returns ``{key: info}`` from ONE listing call (size + version inline). A bare
    DIRECTORY (no glob metacharacter, identified by ``fs.info``) is expanded recursively
    (``fs.find``) and filtered to the kind's extensions. Explicit globs use ``fs.glob``; literal
    files use their ``fs.info`` metadata directly so existence predicates cannot hide errors.
    Keys are protocol-stripped, e.g. ``datasets/org/repo/f.jsonl`` / ``buckets/ns/name/f.jsonl``."""
    from chowder.arrow._producer.shared import _dir_file_selected, _has_glob_magic

    base: str | None = None
    if _has_glob_magic(glob):
        listing = cast("dict[str, dict[str, Any]]", fs.glob(glob, detail=True))
    else:
        # Existence predicates can suppress Hub HTTP errors (an OSError subclass). Stat directly
        # so authentication/transport failures are not silently treated as an empty file match.
        try:
            info = fs.info(glob)
        except FileNotFoundError as error:
            if error.__cause__ is not None:
                raise  # Hub wraps inaccessible repositories/revisions as chained not-found errors.
            return []
        if info.get("type") == "directory":
            base = glob.removeprefix(_HF_SCHEME).rstrip("/")
            listing = cast("dict[str, dict[str, Any]]", fs.find(glob, detail=True))
        else:
            listing = {info["name"]: info}

    out: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(listing):
        info = listing[path]
        if info.get("type") != "file":
            continue
        if base is not None and not _dir_file_selected(path, base, exts):
            continue
        out.append((path, info))
    return out


def _resolve_hf_source(glob: str, exts: frozenset[str]) -> tuple[list[str], bool]:
    """Resolve a ``hf://`` glob (datasets OR buckets) to its files' **https resolve URLs** — the HF
    peer of the s3/gs/az object-store path, for NATIVE streaming. ``HfFileSystem`` does the
    enumeration + auth + revisions (its own robust client), and the shared Python resolver maps each
    matching file
    using ``resolve_path``/``hf_hub_url`` (with ``fs.url`` as a compatibility fallback)
    to the ``https://huggingface.co/.../resolve/<rev>/<path>`` URL that DataFusion's native http
    object store reads with RANGE GETs (byte-range splits, projection/LIMIT pushdown) as supported
    by the consuming format. ``exts`` filters a bare-directory read to the kind's extensions.

    No oversize skip (unlike ``_hf_blobs``): native readers control byte access without this layer
    imposing a whole-object
    size cap. A consumer may still read all bytes. Returns the URLs and whether their mapping is
    stable across queries.
    A mutable revision resolved to its current commit must not enter the explicit
    file URL cache. Empty matches still produce an empty result upstream."""
    files, stable = _resolved_hf_files(glob, exts)
    return [_required_hf_url(item) for item in files], stable


def _build_hf_provider(
    glob: str,
    cache_dir: str | None,
    progress: Any = None,
    onnx_runtime: Any = None,
    reader_config: ReaderConfig | None = None,
    remote_transport: Any = None,
) -> Any:
    """Streaming provider for a HuggingFace Hub ``read_documents`` glob (``hf://``) — drives
    :func:`_hf_blobs` (``huggingface_hub``) into the shared blob parse engine. Auth is HF's own (the
    ``HF_TOKEN`` env var or ``hf auth login``). Literal paths use direct metadata lookup so
    authentication and transport failures propagate instead of becoming empty file matches."""
    from chowder.arrow._source_kinds import DOCUMENT_EXTS

    return _build_blob_provider(
        lambda: _hf_blobs(glob, DOCUMENT_EXTS),
        cache_dir,
        progress,
        onnx_runtime,
        reader_config,
        remote_transport,
    )


def _media_file_limit(media_transport: Any) -> int:
    """A remote media scan's effective file limit (``media_wire.file_limit``), read from the
    server's capabilities on a worker thread: planning and the count probe run on the engine's
    async thread, where the transport can't block. The worker carries the query's cancellation,
    and the wait ends when the query is cancelled, so a stalled discovery never outlives
    ``Engine.interrupt()``."""
    from chowder._cancel import (
        CANCEL_POLL_S,
        bind_cancel_token,
        capture_source_stop,
        is_cancelled,
        raise_if_cancelled,
        reset_cancel_token,
    )
    from chowder._native import _start_python_worker
    from chowder.arrow._producer import media_wire

    stop = capture_source_stop()
    outcome: list[int | BaseException] = []

    def read() -> None:
        binding = bind_cancel_token(stop)
        try:
            capabilities = media_wire.media_capabilities(media_transport)
            outcome.append(media_wire.file_limit(capabilities)[0])
        except BaseException as error:
            outcome.append(error)
        finally:
            reset_cancel_token(binding)

    worker = _start_python_worker(read, stop.set, "chowder-media-limit")
    try:
        while worker.is_alive() and not is_cancelled():
            worker.join(timeout=CANCEL_POLL_S)
    finally:
        stop.set()
    raise_if_cancelled()
    if not outcome:
        raise RuntimeError("media server limit discovery ended without a result")
    if isinstance(outcome[0], BaseException):
        raise outcome[0]
    return outcome[0]


def _build_glob_source_provider(
    glob: str,
    local_iter: Any,
    blob_iter: Any,
    *,
    kind: str,
    schema: Any,
    count_probe: Any = None,
    pushdown_cols: tuple[str, ...] = (),
    window_s: float | None = None,
    progress: Any = None,
    file_limit: Any = None,
) -> Any:
    """Streaming provider for a glob of ``kind`` files — local filesystem, object storage
    (``s3``/``gs``/``az``/``http``), or HuggingFace Hub (``hf://``). A bad glob raises here, before
    any reading. ``schema`` is the source's advertised Arrow schema (IMAGE_SCHEMA for read_images,
    VIDEO_SCHEMA for read_videos, AUDIO_SCHEMA for read_audio).

    ``count_probe`` is an optional ``() -> int | None`` that cheaply returns the EXACT row count
    without decoding frames/audio or transcribing content (images: file count; video/audio: summed
    ceil(duration /
    window_s)); the LOCAL source advertises it so ``count(*)`` is
    answered by ``CountStarProbeRule`` (no scan). It may return ``None`` (e.g. video with an unknown
    duration) → count(*) falls back to a real scan. A REMOTE image/video/audio glob builds the peer
    remote probe (``arrow._producer.media._audio._remote_count_probe``, ``window_s``-bound) —
    image = the listing count, video/audio = each file's duration header (a range-GET, no whole
    download).

    ``pushdown_cols`` names the cheap columns whose ``col <cmp> literal`` predicates this source can
    use either as row/work bounds (video/audio sampling-grid coordinates) or as source-manifest
    rejection (``size_bytes``/``duration_s``/``window_count``). It's declared to
    ``PyGenProvider`` so a matching ``WHERE`` is pushed ``Inexact`` and reaches the iterator as its
    ``filters`` arg. Empty ⟹ no
    pushdown (Rust never pushes a filter, so ``filters`` is always ``None`` for that kind — a no-op
    the iterator ignores).
    See ``src/count_star.rs``."""
    from chowder._native import PyGenProvider
    from chowder.arrow._producer.media._audio import _remote_count_probe
    from chowder.arrow._source_kinds import (
        EXTS_BY_KIND,
        READ_FN_BY_KIND,
        SOURCE_PROGRESS_PHASE_IDS,
    )

    if not isinstance(glob, str) or not glob.strip():
        raise ValueError(f"{READ_FN_BY_KIND[kind]}: glob must be a non-empty string, got {glob!r}")
    exts = EXTS_BY_KIND[kind]
    if _is_hf_glob(glob):
        blobs = functools.partial(_hf_blobs, glob, exts)
        return _build_glob_source_blob_provider(
            blobs,
            blob_iter,
            schema,
            progress,
            kind=kind,
            pushdown_cols=pushdown_cols,
            count_probe=_remote_count_probe(kind, blobs, window_s, file_limit),
        )
    if _is_remote_doc_glob(glob):
        norm, to_source = _normalize_azure_uri(glob)
        config = _resolve_remote_config(norm)
        blobs = functools.partial(_remote_blobs, norm, config, to_source, exts)
        return _build_glob_source_blob_provider(
            blobs,
            blob_iter,
            schema,
            progress,
            kind=kind,
            pushdown_cols=pushdown_cols,
            count_probe=_remote_count_probe(kind, blobs, window_s, file_limit),
        )

    def factory(hints: Any) -> Any:
        columns, limit, filters = hints.columns, hints.limit, hints.filters

        # ``budget`` (the dynamic AI-filter parse budget) is a document-parse pacing knob and
        # doesn't apply to these reads; ``limit`` (the pushed-down LIMIT) bounds output rows/work
        # (audio/video windows); the admission window separately
        # bounds whole sources in flight.
        # Every frame iterator accepts ``filters``, so forward them uniformly. Image scans use
        # size predicates; audio/video scans use their declared manifest and grid predicates.
        def _stream() -> Any:
            prog = resolve_reporter(progress)
            yield from local_iter(
                glob,
                columns=columns,
                limit=limit,
                filters=filters,
                progress=prog,
                _scan_progress=hints.progress,
            )

        return _stream()

    return PyGenProvider(
        schema,
        factory,
        count_probe,
        list(pushdown_cols) or None,
        SOURCE_PROGRESS_PHASE_IDS[kind],
    )


def _build_media_provider(
    kind: str,
    glob: str,
    window_s: float | None,
    cache_dir: str | None = None,
    progress: Any = None,
    *,
    transcribe_endpoint: str | None = None,
    transcribe_token: str | None = None,
    media_transport: Any = None,
    whisper_runtime: Any = None,
    reader_config: ReaderConfig | None = None,
) -> Any:
    """``read_videos`` / ``read_audio`` provider — the MEDIA sources (`_source_kinds.MEDIA_KINDS`)
    whose decode is fused with the read. One builder for both: they differ ONLY in the iterators,
    schema, count probe, and pushdown columns (looked up per kind); the streaming skeleton, the
    transcript-cache routing (``cache_dir``), and the endpoint plumbing are identical.

    ``transcribe_endpoint`` (set in remote-compute mode) selects the negotiated Flight media
    range transport: source access and result caching remain client-owned, while incremental
    decoding, frame extraction and transcription run on the server. ``None`` runs the shared
    pipeline locally. Video and audio both use sampled-window grain
    (``ceil(duration/window_s)`` rows); video adds a representative image.
    ``count(*)`` reads the duration header only. See
    ``python/chowder/arrow/audio_schema.py``."""
    from chowder.arrow._producer import media
    from chowder.arrow.audio_schema import AUDIO_SCHEMA
    from chowder.arrow.image_schema import VIDEO_SCHEMA

    local_fn: Any
    blob_fn: Any
    count_fn: Any
    pushdown: tuple[str, ...]
    if kind == "audio":
        local_fn, blob_fn = media.iter_audio_batches, media.iter_audio_batches_from_blobs
        schema, count_fn = AUDIO_SCHEMA, media.count_audio_windows
        pushdown = media.AUDIO_PUSHDOWN_COLS
    elif kind == "video":
        local_fn, blob_fn = media.iter_video_batches, media.iter_video_batches_from_blobs
        schema, count_fn = VIDEO_SCHEMA, media.count_video_frames
        pushdown = media.VIDEO_PUSHDOWN_COLS
    else:
        raise ValueError(f"_build_media_provider handles glob media (video/audio), not {kind!r}")

    def _bind(iter_fn: Any) -> Any:
        return functools.partial(
            iter_fn,
            window_s=window_s,
            cache_dir=cache_dir,
            compute_endpoint=transcribe_endpoint,
            compute_token=transcribe_token,
            _media_transport=media_transport,
            _whisper_runtime=whisper_runtime,
            _reader_config=reader_config,
        )

    # A remote server's lower file limit applies to count(*) as to the scan, so they agree. It is
    # read only when a count runs (see _media_file_limit).
    file_limit = None
    if media_transport is not None:
        file_limit = functools.partial(_media_file_limit, media_transport)

    def count_probe() -> int | None:
        count: int | None = count_fn(glob, window_s, None if file_limit is None else file_limit())
        return count

    return _build_glob_source_provider(
        glob,
        _bind(local_fn),
        _bind(blob_fn),
        kind=kind,
        schema=schema,
        count_probe=count_probe,
        pushdown_cols=pushdown,
        window_s=window_s,
        progress=progress,
        file_limit=file_limit,
    )


def _build_glob_source_blob_provider(
    blobs: Callable[[], Iterator[BlobSource]],
    blob_iter: Any,
    schema: Any,
    progress: Any = None,
    *,
    kind: str,
    pushdown_cols: tuple[str, ...] = (),
    count_probe: Any = None,
) -> Any:
    """Streaming provider over a lazy ``BlobSource`` factory (object storage / HuggingFace Hub) —
    the remote source-descriptor shape shared by media readers (``read_images``/``read_videos``/
    ``read_audio``). ``blobs()`` is re-invoked per scan (a fresh feed each time); ``blob_iter`` is
    the remote per-scan generator; ``schema`` is the source's advertised schema. ``pushdown_cols``
    (see :func:`_build_glob_source_provider`) declares the source's structural-pushdown columns to
    ``PyGenProvider`` — a pushed video time-range then prunes the remote grid via ``blob_iter``.
    ``count_probe`` is the remote ``count(*)`` shortcut (image listing / video-audio header count,
    ``arrow._producer.media._audio._remote_count_probe``); ``None`` ⟹ ``count(*)`` runs a real scan.
    """
    from chowder._native import PyGenProvider
    from chowder.arrow._source_kinds import SOURCE_PROGRESS_PHASE_IDS

    def factory(hints: Any) -> Any:
        columns, limit, filters = hints.columns, hints.limit, hints.filters

        def _stream() -> Any:
            prog = resolve_reporter(progress)
            yield from blob_iter(
                blobs(),
                columns=columns,
                limit=limit,
                filters=filters,
                progress=prog,
                _scan_progress=hints.progress,
            )

        return _stream()

    return PyGenProvider(
        schema,
        factory,
        count_probe,
        list(pushdown_cols) or None,
        SOURCE_PROGRESS_PHASE_IDS[kind],
    )


_ResolvedTextSource = tuple[str, str, int, str | None, str | None, int | None]


def _resolve_native_text_source(
    glob: str,
) -> list[_ResolvedTextSource]:
    """Explicit file set for DataFusion's native ``read_text`` source.

    The tuple carries an object-store URL, the exact value emitted in the SQL ``source`` column,
    and the discovered size plus source-identity validators. Keeping scan/display paths separate
    matters for ``hf://`` (scanned through its HTTPS resolve URL) and Azure's accepted URI aliases;
    retaining metadata avoids a second request and pins every physical range read to the object
    that discovery observed.
    """
    from chowder.arrow._producer.shared import _expand_source_glob
    from chowder.arrow._source_kinds import TEXT_EXTS

    if not isinstance(glob, str) or not glob.strip():
        raise ValueError(f"read_text: glob must be a non-empty string, got {glob!r}")

    if _is_hf_glob(glob):
        resolved: list[_ResolvedTextSource] = []
        files, _stable = _resolved_hf_files(glob, TEXT_EXTS)
        for item in files:
            url = _required_hf_url(item)
            resolved.append(
                (
                    url,
                    f"{_HF_SCHEME}{item['path']}",
                    item["size"],
                    item["etag"],
                    None,
                    None,
                )
            )
        return resolved

    if _is_remote_doc_glob(glob):
        norm, to_source = _normalize_azure_uri(glob)
        config = _resolve_remote_config(norm)
        _source, entries = _open_remote_listing(norm, config, TEXT_EXTS)
        remote_files: list[_ResolvedTextSource] = []
        for uri, size, etag, version, last_modified_ns in entries:
            remote_files.append((uri, to_source(uri), size, etag, version, last_modified_ns))
        return remote_files

    local_files: list[_ResolvedTextSource] = []
    for path in _expand_source_glob(glob, TEXT_EXTS):
        name = str(path)
        try:
            stat = os.stat(name)
        except OSError:
            continue  # disappeared during discovery before a scan identity was established
        local_files.append((name, name, stat.st_size, None, None, stat.st_mtime_ns))
    return local_files


class LocalBackend:
    """In-process source: ``read_documents`` parses locally. Retains cache/progress, runtime and
    reader configuration (not the Engine), so the Rust session capturing it can't pin the Engine
    alive. Inference is not a backend concern (the Rust transport hits the model host's
    llama-server directly)."""

    def __init__(
        self,
        *,
        cache_dir: str | None,
        progress: Any = None,
        onnx_runtime: Any = None,
        whisper_runtime: Any = None,
        reader_config: ReaderConfig | None = None,
    ) -> None:
        self._cache_dir = cache_dir
        self._progress = progress
        self._onnx_runtime = onnx_runtime
        self._whisper_runtime = whisper_runtime
        self._reader_config = reader_config

    def make_provider(self, kind: str, glob: str, window_s: float | None = None) -> Any:
        from chowder.arrow._source_kinds import MEDIA_KINDS

        if kind == "document":
            return _build_local_provider(
                glob,
                self._cache_dir,
                self._progress,
                self._onnx_runtime,
                self._reader_config,
            )
        if kind in MEDIA_KINDS:
            return _build_media_provider(
                kind,
                glob,
                window_s,
                self._cache_dir,
                self._progress,
                whisper_runtime=self._whisper_runtime,
                reader_config=self._reader_config,
            )
        # Native file sources (`text` / `json` / `csv` / `parquet` / `mcap`) are intercepted by Rust
        # before
        # this backend. Reaching this point for one is a wiring bug, not a fallback path.
        if kind == "image":
            return _build_image_provider(glob, window_s, self._progress, self._reader_config)
        raise ValueError(f"unknown source kind {kind!r}")


def _build_image_provider(
    glob: str, window_s: float | None, progress: Any, reader_config: ReaderConfig | None
) -> Any:
    """``read_images`` reads on the client in every execution mode: the same provider whether the
    engine is local or remote, so offload can't change which images are read or how. Image counts
    and size predicates use stat/listing metadata without reading content."""
    from chowder.arrow._producer import image
    from chowder.arrow.image_schema import IMAGE_SCHEMA

    return _build_glob_source_provider(
        glob,
        functools.partial(image.iter_image_batches, _reader_config=reader_config),
        functools.partial(image.iter_image_batches_from_blobs, _reader_config=reader_config),
        kind="image",
        schema=IMAGE_SCHEMA,
        count_probe=functools.partial(image.count_image_frames, glob),
        pushdown_cols=image.IMAGE_PUSHDOWN_COLS,
        window_s=window_s,
        progress=progress,
    )


def _on_gpu_stage(
    provider: Any,
    stage: str,
    free_columns: list[str] | None = None,
    needs: Callable[[], bool] | None = None,
) -> Any:
    """``provider``, its scans recorded as running on the remote GPU ``stage`` unless they read
    only ``free_columns``: a query's GPU stages are read from its plan before it runs. ``needs``
    answers, from cache lookup hints, whether a scan has work for the stage."""
    tag = getattr(provider, "with_gpu_stage", None)
    return tag(stage, free_columns, needs) if tag is not None else provider


class RemoteBackend:
    """Client-owned sources/cache with server-owned semantic processing.

    Every source is read by the client. Documents and audio/video lend the session's native
    Flight owner to their compute port (bounded document uploads or demand-driven media ranges);
    images are read exactly as locally, and only AI calls over them go to the server.
    Tabular/text sources remain native DataFusion sources, intercepted in Rust before this
    backend. No callback captures the Engine or creates another transport runtime.
    """

    def __init__(
        self,
        remote: Any,
        *,
        cache_dir: str | None = None,
        token: str | None = None,
        progress: Any = None,
        whisper_runtime: Any = None,
        reader_config: ReaderConfig | None = None,
    ) -> None:
        self._remote = remote
        self._media_transport: Any = None
        self._cache_dir = cache_dir
        self._token = token
        self._progress = progress
        self._whisper_runtime = whisper_runtime
        self._reader_config = reader_config

    def bind_media_transport(self, transport: Any) -> None:
        """Borrow native session ownership, never a Python Engine reference."""
        self._media_transport = transport

    def make_provider(self, kind: str, glob: str, window_s: float | None = None) -> Any:
        from chowder.arrow._source_kinds import MEDIA_KINDS

        if kind == "document":
            if self._media_transport is None:
                raise RuntimeError("remote documents require session-owned native transport")
            # Every remote document source is a blob provider on the `parse` GPU stage.
            return _build_local_provider(
                glob,
                self._cache_dir,
                self._progress,
                reader_config=self._reader_config,
                remote_transport=self._media_transport,
            )

        # Media uses the shared client source reader and negotiated range offload.
        if kind in MEDIA_KINDS:
            return _on_gpu_stage(
                _build_media_provider(
                    kind,
                    glob,
                    window_s,
                    self._cache_dir,
                    self._progress,
                    transcribe_endpoint=self._remote,
                    transcribe_token=self._token,
                    media_transport=self._media_transport,
                    whisper_runtime=self._whisper_runtime,
                    reader_config=self._reader_config,
                ),
                "media",
            )
        if kind == "image":
            return _build_image_provider(glob, window_s, self._progress, self._reader_config)
        # Native file sources (`text` / `json` / `csv` / `parquet` / `mcap`) are intercepted by
        # Rust before this backend. Reaching this point for one is a wiring bug.
        raise ValueError(f"unknown source kind {kind!r}")
