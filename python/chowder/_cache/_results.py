"""Content-addressed Arrow IPC payloads over Chowder's unified native result cache.

One cache file per source document, keyed by the SHA-256 of the file
*bytes* (rename/move still hits; any content edit misses cleanly). The
payload is an Arrow IPC **stream** of the document's page batches at the
full ``PAGE_SCHEMA`` — so a cache hit replays the exact batches without
re-parsing, and a projected read is just a column selection on the way
out.

Arrow IPC is the external payload encoding of the unified result cache. The native LMDB catalog is
the sole membership/accounting authority; a blob file by itself is never a hit. Visibility is
transactional and concurrency-safe: each writer completes a unique staging file, then the native
cache publishes it at an immutable locator and commits the descriptor. A killed or racing write
therefore cannot expose a partial stream.

``SCHEMA_VERSION`` is the parsed-document output-equivalence revision. Bump it whenever
``PAGE_SCHEMA`` or parser/model semantics can change returned values, so stale entries become
misses rather than silently replaying a prior contract.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, BinaryIO, Literal, cast

import pyarrow as pa
import pyarrow.ipc as ipc

from chowder._cache._paths import resolve_result_cache_root
from chowder._config import env_gib_bytes
from chowder._native import ResultCache, is_sha256_hex
from chowder._native import sha256_of_bytes as _native_sha256_of_bytes
from chowder._native import sha256_of_file as _native_sha256_of_file

SCHEMA_VERSION = 21
"""Bump when ``PAGE_SCHEMA`` or parser/model output semantics change.
v2: added ``pages_total`` (the doc-completeness manifest column).
v3: the analytical-base-table redesign — ``document_id`` (was ``sha256``),
``blocks`` (nested list<struct>, the source of truth), ``has_image``, and
the ``metadata`` struct (absorbing routing/n_chars/elapsed_s/cached/has_ocr;
``n_blocks`` dropped — it's ``array_length(blocks)``).
v4: ``blocks.text`` → ``blocks.content``, now the block's RENDERED markdown
fragment (grid-backed table/document_index blocks were empty before — their
content lives in the structured grid, not raw text).
v5: ``document_id`` → ``source_id`` — the UNIFIED per-source content-hash id
shared across every modality (documents, images, video, audio).
v6: ``page``/``pages_total`` → one-based ``page_number``/``page_count`` and widened both
ordinals to int64 for the shared SQL-facing grain convention.
v7: removed the public whole-document ``source_id``. The digest remains an internal cache key so
cache lookup does not change the streaming SQL schema.
v8: preserve paragraph-continuation blocks, bboxes, and source-page ownership. Newly independent
blocks appear in the nested SQL output; page ``content`` stays page-local, while the marker-free
whole-document renderer may join continuation prose across pages.
v9: ``metadata.routing`` now records the producing page route instead of deriving it from render
geometry, so existing cached rows must not preserve the old FAST-as-HYBRID misclassification.
v10: ``metadata.n_chars`` is populated on FAST pages instead of remaining structurally zero; cached
v9 rows must not preserve the missing tally under the unchanged Arrow schema.
v11: FAST and HYBRID count the same retained geometry-bearing glyph population, including
empty-text placeholders for sanitized non-whitespace undecodable glyphs; prior rows must not
preserve route-dependent counts or pre-redesign parsing under the unchanged Arrow schema.
v12: ``has_ocr`` is a top-level column beside ``has_table``/``has_image`` (it was
``metadata.has_ocr``); ``metadata.error`` is added (NULL unless the row is a FAILED placeholder);
the ``blocks.source`` provenance enum is replaced by the ``blocks.has_ocr`` boolean it derived the
page flag from. A different Arrow schema, so prior entries cannot replay.
v13: Apple Silicon may use the release-managed MNN representation of RapidOCR's PP-OCRv5 graphs.
The backend is quality-gate equivalent but not byte-identical to ONNX Runtime, so upgrading causes
one intentional document reparse instead of replaying results produced by the prior OCR contract.
v14: canonical OCR target merging and rejection of folded/degenerate detector quads change
page output semantics; prior parsed results must not replay under the corrected geometry policy.
v15: substantial-overlap reading order and predicted-row ownership checks prevent tiny edge
overlaps and displaced table dividers from changing document structure.
v16: unopened documents remain visible as uncached failure rows with NULL page identity;
remote clients and servers must agree on this result contract.
v17: zero-character pages with image/vector content route through HYBRID rather than
possibly replaying empty FAST results produced by the triage CNN.
v18: CUDA sessions default to HEURISTIC cuDNN convolution search. Output is quality-gate equivalent
but not byte-identical, and Hopper rows parsed under EXHAUSTIVE may hold tables degraded by failed
TATR crops, so they must not replay.
v19: PDFium moves to the version bundled with pypdfium2 5.13.0. Its text extraction changes
layout labels, OCR text and bounding boxes on some pages, so rows parsed under 5.9.0 must not
replay.
v20: heading and paragraph detection rank font weight by the font name's style keyword when PDFium
reports only the coarse declared weights (Medium subheadings were reported as 400 like body text),
and italic lines no longer split paragraphs on weight. Labels and block boundaries change on some
pages, so v19 rows must not replay.
v21: the heading scorer no longer promotes side labels (a column of bold row labels whose text
runs beside them, not below them). Those blocks stay ``text``, so v20 rows must not replay."""

ExternalResultNamespace = Literal["document", "transcript", "media"]


def _document_schema() -> pa.Schema:
    """Load the document default lazily so this subsystem does not cycle through ``arrow`` init."""

    from chowder.arrow.schema import PAGE_SCHEMA

    return PAGE_SCHEMA


def _catalog(cache_dir: str | Path | None, supplied: ResultCache | None = None) -> ResultCache:
    return (
        supplied
        if supplied is not None
        else _attached_catalog(resolve_result_cache_root(cache_dir))
    )


@functools.lru_cache(maxsize=16)
def _attached_catalog(root: Path) -> ResultCache:
    """Retain one producer attachment per recent root.

    Logical clear keeps the environment usable, while the finite bound prevents callers that cycle
    through arbitrary custom roots from retaining an unbounded number of mmap environments.
    Attachments adopt root policy; only an Engine owner is allowed to reconfigure it.
    """
    return ResultCache.attach(root, env_gib_bytes("CHOWDER_CACHE_GB", 8.0))


class _ChecksummedInput(io.RawIOBase):
    """Sequential file reader that validates the catalog checksum without a second hit-time read."""

    def __init__(
        self,
        path: Path,
        expected_bytes: int,
        expected_checksum: str,
        retire: Any,
        max_read_bytes: int | None = None,
    ) -> None:
        self._stream = path.open("rb")
        self._expected_bytes = expected_bytes
        self._expected_checksum = expected_checksum
        self._retire = retire
        self._hasher = hashlib.sha256()
        self._read_bytes = 0
        self._validated = False
        self._retired = False
        self._max_read_bytes = max_read_bytes

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        self._check_read_size(memoryview(buffer).nbytes)
        count = self._stream.readinto(buffer)
        if count:
            self._observe(memoryview(buffer)[:count])
        elif len(buffer):
            self._finish()
        return count

    def read(self, size: int = -1) -> bytes:
        self._check_read_size(size)
        data = self._stream.read(size)
        if data:
            self._observe(data)
        elif size != 0:
            self._finish()
        return data

    def _check_read_size(self, size: int) -> None:
        if self._max_read_bytes is not None and (size < 0 or size > self._max_read_bytes):
            # Admission, not proof of corruption: another consumer may support
            # larger batches. Refuse BEFORE allocating bytes for a forged IPC size.
            raise OSError("cache IPC read exceeds bounded replay admission")

    def _observe(self, data: Any) -> None:
        self._hasher.update(data)
        self._read_bytes += len(data)
        if self._read_bytes > self._expected_bytes:
            self._corrupt("payload grew beyond its registered size")
        if self._read_bytes == self._expected_bytes and not self._validated:
            self._validated = True
            if self._hasher.hexdigest() != self._expected_checksum:
                self._corrupt("payload checksum does not match its catalog descriptor")

    def _finish(self) -> None:
        if self._read_bytes != self._expected_bytes:
            self._corrupt("payload ended before its registered size")

    def validate_complete(self) -> None:
        """Consume any IPC trailer Arrow did not request, then validate the complete payload."""
        while data := self._stream.read(1 << 20):
            self._observe(data)
        self._finish()

    def retire(self) -> None:
        if not self._retired:
            self._retired = True
            self._retire()

    def rewind_verified(self) -> None:
        """Replay the SAME open immutable payload, not a fresh lookup or pathname open.

        Cache clear/eviction may unlink this generation while a reader owns it. The
        open descriptor keeps that generation alive until the reader closes it.
        Keep checksumming the replay as well; validation is not a license to ignore
        an out-of-band mutation of a cache file.
        """
        if not self._validated or self._read_bytes != self._expected_bytes:
            raise ValueError("cannot replay an unverified cache payload")
        self._stream.seek(0)
        self._hasher = hashlib.sha256()
        self._read_bytes = 0
        self._validated = False

    def _corrupt(self, reason: str) -> None:
        self.retire()
        raise OSError(f"corrupt Chowder result-cache payload: {reason}")

    def close(self) -> None:
        self._stream.close()
        super().close()


class _ChecksummedOutput(io.RawIOBase):
    """Streaming payload sink that computes the publication checksum without rereading the file."""

    def __init__(self, path: Path, *, max_bytes: int | None = None) -> None:
        super().__init__()
        # Set before the open: if it fails (the staging directory vanished, permissions,
        # a full disk), the half-built sink is still finalized by io.IOBase, which calls
        # flush() and close(); both must then be no-ops rather than raise.
        self._file: BinaryIO | None = None
        self._file = path.open("xb")
        self._hasher = hashlib.sha256()
        self._written = 0
        self._max_bytes = max_bytes

    @property
    def payload_bytes(self) -> int:
        return self._written

    @property
    def payload_checksum(self) -> str:
        return self._hasher.hexdigest()

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        if self._file is None:
            raise ValueError("write to an unopened cache sink")
        if (
            self._max_bytes is not None
            and self._written + memoryview(data).nbytes > self._max_bytes
        ):
            raise OSError("incremental cache staging limit exceeded")
        written = self._file.write(data)
        self._hasher.update(memoryview(data)[:written])
        self._written += written
        return written

    def tell(self) -> int:
        if self._file is None:
            raise ValueError("tell on an unopened cache sink")
        return self._file.tell()

    def flush(self) -> None:
        if not self.closed and self._file is not None:
            self._file.flush()

    def close(self) -> None:
        if not self.closed:
            try:
                super().close()
            finally:
                if self._file is not None:
                    self._file.close()


class _ValidatedReader:
    """The RecordBatch reader surface Chowder uses, with checksum finalization at stream EOS."""

    def __init__(self, reader: ipc.RecordBatchStreamReader, source: _ChecksummedInput) -> None:
        self._reader = reader
        self._source = source

    @property
    def schema(self) -> pa.Schema:
        return self._reader.schema

    def __iter__(self) -> _ValidatedReader:
        return self

    def __next__(self) -> pa.RecordBatch:
        try:
            return self._reader.read_next_batch()
        except StopIteration:
            self._source.validate_complete()
            raise
        except pa.ArrowInvalid:
            self._source.retire()
            raise

    def read_next_batch(self) -> pa.RecordBatch:
        return next(self)

    def read_all(self) -> pa.Table:
        try:
            table = self._reader.read_all()
            self._source.validate_complete()
            return table
        except pa.ArrowInvalid:
            self._source.retire()
            raise

    def close(self) -> None:
        try:
            self._reader.close()
        finally:
            self._source.close()

    def __enter__(self) -> _ValidatedReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def sha256_of_file(path: Path) -> str:
    """Streaming SHA-256 to keep memory bounded on large PDFs. Implemented in
    ``src/pdf/parse/parse_cache.rs``, which reads in 1 MiB chunks with the GIL released."""
    return _native_sha256_of_file(path)


def sha256_of_bytes(data: bytes) -> str:
    """SHA-256 hex of an in-memory buffer — the bytes-in-hand sibling of :func:`sha256_of_file`.
    Used for internal cache keys when the bytes are already loaded; byte-identical to hashing the
    same file on disk."""
    return _native_sha256_of_bytes(data)


def sha256_of_open_file(stream: BinaryIO) -> str:
    """Hash an entire already-open file without materializing it, then rewind it for a consumer.

    Holding the descriptor pins the file object across a path replacement, so a transcript cache
    key and the decoder can observe the same bytes without copying them to a temporary file. The
    incoming position is deliberately ignored: duplicated media descriptors share an OS offset,
    so an earlier header probe may have moved this stream.
    """
    # BinaryIO under-specifies the `readinto` protocol required by `file_digest`.
    stream.seek(0)
    try:
        return hashlib.file_digest(cast(Any, stream), "sha256").hexdigest()
    finally:
        stream.seek(0)


def _cache_path(
    digest: str,
    *,
    cache_dir: str | Path | None,
    namespace: ExternalResultNamespace | None = None,
    version: int = SCHEMA_VERSION,
) -> Path:
    descriptor = _catalog(cache_dir).lookup_external(namespace, version, digest)
    if descriptor is not None:
        return descriptor[0]
    # Private diagnostic/test helper for constructing an inert orphan. Real writes always stage and
    # let the native catalog choose an immutable checksum-addressed final path.
    return resolve_result_cache_root(cache_dir) / "blobs" / "orphan" / f"{digest}.arrow"


def open_reader(
    digest: str,
    *,
    cache_dir: str | Path | None,
    schema: pa.Schema | None = None,
    namespace: ExternalResultNamespace | None = None,
    version: int = SCHEMA_VERSION,
    _result_cache: ResultCache | None = None,
    max_bytes: int | None = None,
    _max_read_bytes: int | None = None,
) -> _ValidatedReader | None:
    """Return a streaming reader over the cached batches, or ``None`` on
    a miss / unreadable file. A corrupt or truncated stream (e.g. a
    killed write that somehow survived) is treated as a miss rather than
    a crash, and so is an entry whose stored schema differs from the
    expected ``schema`` (possible only if the namespace's version wasn't
    bumped with a schema change — the versioned cache namespace/key is the primary
    invalidation; this is the forgot-to-bump safety net). Positively corrupt entries are
    conditionally retired only if their observed descriptor generation is still current;
    transient I/O errors are non-destructive misses. ``schema``/``namespace``/``version`` default
    to the document cache; transcript replay supplies its own values from
    ``_producer/media_cache.py``.
    """
    schema = _document_schema() if schema is None else schema
    catalog = _catalog(cache_dir, _result_cache)
    descriptor = catalog.lookup_external(namespace, version, digest)
    if descriptor is None:
        return None
    path, expected_bytes, expected_checksum, locator = descriptor
    if max_bytes is not None and expected_bytes > max_bytes:
        return None  # Admission rejection is not evidence of corruption.

    def retire() -> None:
        catalog.retire_external_if_locator(namespace, version, digest, locator)

    source: _ChecksummedInput | None = None
    try:
        source = _ChecksummedInput(
            path,
            expected_bytes,
            expected_checksum,
            retire,
            max_read_bytes=_max_read_bytes,
        )
        reader = ipc.open_stream(source)
    except FileNotFoundError:
        if source is not None:
            with contextlib.suppress(OSError):
                source.close()
        retire()
        return None
    except pa.ArrowInvalid:
        if source is not None:
            with contextlib.suppress(OSError):
                source.close()
            source.retire()
        else:
            retire()
        return None
    except OSError:
        # Checksum/length failures retire themselves through ``_ChecksummedInput._corrupt``.
        # Other I/O failures (EMFILE, EACCES, transient storage errors) are misses without
        # destructive mutation.
        if source is not None:
            with contextlib.suppress(OSError):
                source.close()
        return None
    if not reader.schema.equals(schema):
        try:
            reader.close()
        finally:
            source.close()
        retire()
        return None
    return _ValidatedReader(reader, source)


def open_verified_reader(
    digest: str,
    *,
    cache_dir: str | Path | None,
    schema: pa.Schema,
    namespace: ExternalResultNamespace | None = None,
    version: int = SCHEMA_VERSION,
    _result_cache: ResultCache | None = None,
    max_bytes: int | None = None,
    check_cancelled: Callable[[], None] = lambda: None,
    max_read_bytes: int = 64 * 1024 * 1024,
) -> _ValidatedReader | None:
    """Validate all IPC batches before exposing any, then replay with bounded memory.

    Unlike document callers that collect ``open_reader`` into a list, this retains
    at most one decoded batch during validation. Validation and replay share the
    pinned descriptor: a racing publication, eviction or clear cannot substitute
    a different generation between the two passes. This reads the LOCAL cache
    twice, never the source object. Cancellation and unexpected exceptions escape.
    """
    check_cancelled()
    reader = open_reader(
        digest,
        cache_dir=cache_dir,
        schema=schema,
        namespace=namespace,
        version=version,
        _result_cache=_result_cache,
        max_bytes=max_bytes,
        _max_read_bytes=max_read_bytes,
    )
    if reader is None:
        return None
    try:
        while True:
            check_cancelled()
            try:
                batch = next(reader)
            except StopIteration:
                break
            batch.validate(full=True)
            del batch
        check_cancelled()
        reader._reader.close()
        reader._source.rewind_verified()
        reader._reader = ipc.open_stream(reader._source)
        return reader
    except pa.ArrowException:
        reader._source.retire()
        reader.close()
        return None
    except OSError:
        reader.close()
        return None
    except BaseException:
        reader.close()
        raise


class ExternalStreamWriter:
    """Incremental staging in the existing cache; publication requires explicit commit.

    Owns only one IPC batch at a time. Closing without commit removes the staging
    file, so cancellation cannot make a partial payload visible. Staging adopts
    the catalog's effective budget; callers may impose a stricter temporary cap.
    """

    def __init__(
        self,
        *,
        cache_dir: str | Path | None,
        schema: pa.Schema,
        namespace: ExternalResultNamespace | None = None,
        version: int = SCHEMA_VERSION,
        max_bytes: int | None = None,
        _result_cache: ResultCache | None = None,
    ) -> None:
        self.catalog = _catalog(cache_dir, _result_cache)
        budget = json.loads(self.catalog.status_json())["effective_budget_bytes"]
        if budget is not None:
            max_bytes = budget if max_bytes is None else min(max_bytes, budget)
        self.namespace, self.version, self.max_bytes = namespace, version, max_bytes
        self.path = self.catalog.new_staging_path()
        self.sink = self.writer = None
        self.closed = False
        try:
            if self.path is not None:
                self.sink = _ChecksummedOutput(self.path, max_bytes=max_bytes)
                self.writer = ipc.new_stream(self.sink, schema)
        except BaseException:
            self.close()
            raise

    def write_batch(self, batch: pa.RecordBatch) -> None:
        if self.closed:
            raise ValueError("cache writer is closed")
        if self.writer is None:
            return
        assert self.sink is not None
        if self.max_bytes is not None and self.sink.payload_bytes + batch.nbytes > self.max_bytes:
            raise OSError("incremental cache staging limit exceeded")
        self.writer.write_batch(batch)
        if self.max_bytes is not None and self.sink.payload_bytes > self.max_bytes:
            raise OSError("incremental cache staging limit exceeded")

    def commit(self, digest: str) -> bool:
        if self.closed:
            raise ValueError("cache writer is closed")
        try:
            if self.writer is None:
                return False
            assert self.sink is not None and self.path is not None
            self.writer.close()
            self.writer = None
            self.sink.close()
            return bool(
                self.catalog.register_external(
                    self.namespace,
                    self.version,
                    digest,
                    self.path,
                    (self.sink.payload_bytes, self.sink.payload_checksum),
                )
            )
        finally:
            self.close()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.writer is not None:
                self.writer.close()
        finally:
            try:
                if self.sink is not None:
                    self.sink.close()
            finally:
                if self.path is not None:
                    with contextlib.suppress(OSError):
                        self.path.unlink(missing_ok=True)

    def __enter__(self) -> ExternalStreamWriter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def write(
    digest: str,
    batches: Iterable[pa.RecordBatch],
    *,
    cache_dir: str | Path | None,
    schema: pa.Schema | None = None,
    namespace: ExternalResultNamespace | None = None,
    version: int = SCHEMA_VERSION,
    _result_cache: ResultCache | None = None,
) -> None:
    """Write ``batches`` as an Arrow IPC stream with transactional cache visibility.

    Always writes the full ``schema`` (never a projected subset) so the
    cache is authoritative for any future projection. Raises ``OSError``
    on a write failure — the caller decides whether a caching failure
    should be swallowed (it should: a successful parse/transcription must
    not be discarded because the cache dir is read-only/full).
    ``schema``/``namespace``/``version`` default to the document cache;
    transcript replay supplies its own values from ``_producer/media_cache.py``.
    """
    schema = _document_schema() if schema is None else schema
    with ExternalStreamWriter(
        cache_dir=cache_dir,
        schema=schema,
        namespace=namespace,
        version=version,
        _result_cache=_result_cache,
    ) as writer:
        if writer.path is not None:
            for batch in batches:
                writer.write_batch(batch)
            writer.commit(digest)


# Map (URI, object-store version) to a content digest to skip GETs for unchanged objects.
# This is only a hint: callers must confirm the content entry still exists and is admissible.
# The index is schema-independent; stale hints trigger a fetch and parse. Multipart etags
# are change tokens, not content hashes.
_URI_INDEX_NAMESPACE = "uri-index"


def _uri_identity(name: str, version: str) -> str:
    return hashlib.sha256(f"{name}\x00{version}".encode()).hexdigest()


def uri_index_get(
    name: str,
    version: str,
    *,
    cache_dir: str | Path | None,
    _result_cache: ResultCache | None = None,
) -> str | None:
    """The content digest previously recorded for object identity ``(name, version)``, or
    ``None`` on a miss / unreadable / malformed entry. The digest is a HINT — the caller must
    still confirm the content cache holds it (``open_reader``)."""
    digest = _catalog(cache_dir, _result_cache).hint_get(
        _URI_INDEX_NAMESPACE, _uri_identity(name, version)
    )
    if digest is None:
        return None
    digest = digest.strip()
    return digest if is_sha256_hex(digest) else None


def uri_index_put(
    name: str,
    version: str,
    digest: str,
    *,
    cache_dir: str | Path | None,
    _result_cache: ResultCache | None = None,
) -> None:
    """Record ``(name, version) → content digest`` in the catalog. Best-effort: a write failure
    only forfeits the GET-skip on the next run, never the parse. The LMDB transaction makes
    concurrent updates coherent."""
    if is_sha256_hex(digest):
        _catalog(cache_dir, _result_cache).hint_put(
            _URI_INDEX_NAMESPACE, _uri_identity(name, version), digest
        )


# Map a source without a version (a local file) and its stat identity to the content digest it
# last hashed to. Only a lookup hint, never a replay authority: the source is still hashed before
# any cached row returns. It lets a remote query decide, before its GPU reservation, whether a
# document scan needs parsing without reading a cold source.
_SOURCE_HINT_NAMESPACE = "source-hint"


def source_hint_get(name: str, hint: str, *, cache_dir: str | Path | None) -> str | None:
    """The digest recorded for source ``name`` with change detector ``hint``, or ``None``."""
    digest = _catalog(cache_dir).hint_get(_SOURCE_HINT_NAMESPACE, _uri_identity(name, hint))
    if digest is None:
        return None
    digest = digest.strip()
    return digest if is_sha256_hex(digest) else None


def source_hint_put(name: str, hint: str, digest: str, *, cache_dir: str | Path | None) -> None:
    """Record ``(name, hint) → digest``, unless already recorded. Best-effort, like
    :func:`uri_index_put`: a failure only forfeits the next query's early answer."""
    if is_sha256_hex(digest) and source_hint_get(name, hint, cache_dir=cache_dir) != digest:
        _catalog(cache_dir).hint_put(_SOURCE_HINT_NAMESPACE, _uri_identity(name, hint), digest)


def contains(digest: str, *, cache_dir: str | Path | None) -> bool:
    """Whether the catalog lists a document result for ``digest``: one catalog lookup, no payload
    read. A listed entry can still prove corrupt or be evicted before it is opened."""
    return _catalog(cache_dir).lookup_external(None, SCHEMA_VERSION, digest) is not None


def hint_get(namespace: str, identity: str, *, cache_dir: str | Path | None) -> str | None:
    """Read a small untrusted locator from the authoritative catalog."""
    return _catalog(cache_dir).hint_get(namespace, identity)


def hint_put(namespace: str, identity: str, value: str, *, cache_dir: str | Path | None) -> None:
    """Store a small locator inline in the authoritative catalog."""
    _catalog(cache_dir).hint_put(namespace, identity, value)


def clear(*, cache_dir: str | Path | None = None) -> int:
    """Test/internal whole-catalog clear. Public lifecycle goes through ``Engine.clear_cache()``."""
    snapshot = json.loads(_catalog(cache_dir).clear_json())
    return int(snapshot.get("entries", 0))


__all__ = [
    "SCHEMA_VERSION",
    "ExternalResultNamespace",
    "clear",
    "contains",
    "hint_get",
    "hint_put",
    "open_reader",
    "sha256_of_bytes",
    "sha256_of_file",
    "sha256_of_open_file",
    "source_hint_get",
    "source_hint_put",
    "uri_index_get",
    "uri_index_put",
    "write",
]
