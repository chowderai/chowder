"""Complete source-operator results in the existing client-owned ResultCache.

No decoder, transport or model implementation lives here. Callers supply the
source verifier, exact output identity and an explicit successful-completion fact.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import pyarrow as pa

from chowder._cache import _results as cache
from chowder._cancel import raise_if_cancelled
from chowder._native import is_sha256_hex

from .media_cache import SourceDigest

# v1 could relabel a historical fallback transcript with the current resident
# when changing sampling. Its complete-result entries cannot prove provenance.
VERSION = 2
_UNVERSIONED_HINT = "media-source-content-hint"
_COVERAGE_HINT = "media-source-result-coverage"
_CACHE_ERRORS = (OSError, pa.ArrowException)
MAX_BATCH_BYTES = 63 * 1024 * 1024  # Leave room for IPC alignment under the 64 MiB read cap.
MAX_STAGING_BYTES = 8 * 1024 * 1024 * 1024


def fingerprint(value: Any) -> str:
    return cache.sha256_of_bytes(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )


class SourceResultCache:
    """Transactional storage with distinct source-identity and completion proofs.

    ``source_version`` must come from a fresh, version-pinned source adapter, not
    local stat metadata or an unverified listing. Without it a saved digest is
    only a locator hint and is rehashed before a hit can be returned.
    """

    def __init__(
        self,
        *,
        name: str,
        source: SourceDigest,
        source_version: str | None,
        identity: Any,
        schema: pa.Schema,
        cache_dir: Any,
        candidates: Callable[[], Iterable[str]],
        effective: Callable[[], str | None],
        full_schema: pa.Schema | None = None,
        require_output_identity: bool = True,
    ) -> None:
        self.name, self.source, self.source_version = name, source, source_version
        self.identity, self.schema, self.cache_dir = identity, schema, cache_dir
        self.candidates, self.effective = candidates, effective
        self.full_schema = full_schema if full_schema is not None else schema
        self.require_output_identity = require_output_identity
        self.writer: cache.ExternalStreamWriter | None = None
        self.disabled = False
        self.output_used: str | None = None

    def key(self, digest: str, output: str, columns: list[str]) -> str:
        return fingerprint([digest, self.identity, output, sorted(columns)])

    def coverage(self, digest: str) -> list[Any]:
        """Bounded, best-effort coverage locators; descriptors remain the authority."""
        try:
            raw = cache.hint_get(
                _COVERAGE_HINT, fingerprint([digest, self.identity]), cache_dir=self.cache_dir
            )
            value = json.loads(raw) if raw is not None else []
            return value[:16] if isinstance(value, list) else []
        except (*_CACHE_ERRORS, ValueError, TypeError):
            return []

    def read(self) -> cache._ValidatedReader | None:
        self.source.validate()
        try:
            digest = (
                cache.uri_index_get(self.name, self.source_version, cache_dir=self.cache_dir)
                if self.source_version is not None
                else cache.hint_get(
                    _UNVERSIONED_HINT, fingerprint(self.name), cache_dir=self.cache_dir
                )
            )
        except _CACHE_ERRORS:
            return None
        if digest is None or not is_sha256_hex(digest):
            return None
        match = self._open_digest(digest)
        if match is None:
            return None
        reader, output = match
        # A locator alone must not force a full source read: incompatible,
        # evicted or corrupt payloads are misses without source verification.
        if self.source_version is None:
            try:
                verified = self.source.verify()
            except BaseException:
                reader.close()
                raise
            if verified != digest:
                reader.close()
                # The locator may describe B while this source has reverted to
                # already-cached A. Content identity, not the hint, decides reuse.
                match = self._open_digest(verified)
                if match is None:
                    return None
                reader, output = match
        self.output_used = output
        return reader

    def _open_digest(self, digest: str) -> tuple[cache._ValidatedReader, str] | None:
        """Probe compatible immutable payloads without reading source content."""
        schemas = [self.schema]
        if set(self.schema.names) < set(self.full_schema.names):
            schemas.append(self.full_schema)

        def options() -> Iterator[tuple[str, pa.Schema]]:
            outputs = set()
            for output in self.candidates():
                outputs.add(output)
                for schema in schemas:
                    yield output, schema
            for coverage in self.coverage(digest):
                if not isinstance(coverage, list) or len(coverage) != 2:
                    continue
                output, columns = coverage
                if (
                    not isinstance(output, str)
                    or not isinstance(columns, list)
                    or not all(isinstance(column, str) for column in columns)
                    or len(columns) != len(set(columns))
                    or not set(self.schema.names) <= set(columns) <= set(self.full_schema.names)
                    or (self.require_output_identity and output not in outputs)
                ):
                    continue
                yield output, pa.schema([self.full_schema.field(c) for c in columns])

        seen = set()
        for output, schema in options():
            key = self.key(digest, output, schema.names)
            if key in seen:
                continue
            seen.add(key)
            self.source.validate()
            try:
                reader = cache.open_verified_reader(
                    key,
                    cache_dir=self.cache_dir,
                    schema=schema,
                    namespace="media",
                    version=VERSION,
                    check_cancelled=raise_if_cancelled,
                )
            except _CACHE_ERRORS:
                continue
            if reader is not None:
                return reader, output
        return None

    def append(self, batch: pa.RecordBatch) -> None:
        if self.disabled:
            return
        if batch.nbytes > MAX_BATCH_BYTES:
            self.disabled = True
            self.close()
            return
        try:
            if self.writer is None:
                self.writer = cache.ExternalStreamWriter(
                    cache_dir=self.cache_dir,
                    schema=self.schema,
                    namespace="media",
                    version=VERSION,
                    max_bytes=MAX_STAGING_BYTES,
                )
            # Canonicalize column order so keys can be independent of SELECT order.
            self.writer.write_batch(batch.select(self.schema.names))
        except _CACHE_ERRORS:
            self.disabled = True
            self.close()

    def complete(self) -> bool:
        """Caller has proved full source processing; now verify and publish, if admitted."""
        if self.disabled or self.writer is None or self.writer.path is None:
            return False
        output = self.effective()
        if output is None:
            return False
        # Verification failure is a source failure, not an optional cache-write failure.
        digest = self.source.observed() or self.source.finish()
        self.source.validate()
        try:
            if not self.writer.commit(self.key(digest, output, self.schema.names)):
                return False
            if self.source_version is not None:
                cache.uri_index_put(
                    self.name, self.source_version, digest, cache_dir=self.cache_dir
                )
            else:
                cache.hint_put(
                    _UNVERSIONED_HINT, fingerprint(self.name), digest, cache_dir=self.cache_dir
                )
            selected = [output, self.schema.names]
            coverage = [selected, *[row for row in self.coverage(digest) if row != selected]][:16]
            cache.hint_put(
                _COVERAGE_HINT,
                fingerprint([digest, self.identity]),
                json.dumps(coverage),
                cache_dir=self.cache_dir,
            )
            return True
        except _CACHE_ERRORS:
            return False

    def close(self) -> None:
        if self.writer is not None:
            with contextlib.suppress(*_CACHE_ERRORS):
                self.writer.close()

    def __enter__(self) -> SourceResultCache:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def cached_batches(
    read_at: Any,
    size: int,
    name: str,
    kind: str,
    scan: Any,
    produce: Any,
    *,
    source_version: str | None,
    validate_source: Any,
    cache_dir: Any,
    processing_identity: str,
    candidates: Callable[[], tuple[str, ...]],
    effective: Callable[[], str | None],
    on_hit: Callable[[str], None] = lambda _identity: None,
    limit: int | None = None,
    source: SourceDigest | None = None,
) -> Any:
    """Deployment-neutral source-operator tee and complete-result replay.

    ``produce(source_digest, event)`` shares one verifier with transcript reuse
    while keeping the backend's existing scheduling and credit
    ownership. Only its explicit media_complete event PLUS natural iterator EOF
    permit publication; a server sending completion before a later RPC error does
    not leave a cache entry behind.
    """
    from chowder.arrow.audio_schema import AUDIO_SCHEMA
    from chowder.arrow.image_schema import VIDEO_SCHEMA

    from .media_wire import PendingMediaBatch

    full_schema = VIDEO_SCHEMA if kind == "video" else AUDIO_SCHEMA
    schema = pa.schema([field for field in full_schema if field.name in scan.proj])
    # Callers that look up one source more than once share its single verifier.
    source = source or SourceDigest(read_at, size, validate_source)
    completed = False
    audio_present = True

    def event(value: dict[str, Any]) -> None:
        nonlocal completed, audio_present
        if value.get("type") != "media_complete":
            return
        if (
            completed
            or type(value.get("audio_present")) is not bool
            or value.get("output_equivalence_id") != processing_identity
        ):
            raise RuntimeError("invalid media source completion receipt")
        audio_present = value["audio_present"]
        completed = True

    def outputs() -> Iterator[str]:
        if scan.need_transcript:
            yield "no-audio"
            yield from candidates()
        else:
            yield "frames-only"

    def output() -> str | None:
        if not scan.need_transcript:
            return "frames-only"
        return effective() if audio_present else "no-audio"

    with SourceResultCache(
        name=name,
        source=source,
        source_version=source_version,
        identity=[processing_identity, kind, scan.window_s, scan.whisper_language],
        schema=schema,
        full_schema=full_schema,
        cache_dir=cache_dir,
        candidates=outputs,
        effective=output,
        require_output_identity=scan.need_transcript,
    ) as recording:
        reader = recording.read()
        if reader is not None:
            assert recording.output_used is not None
            if scan.need_transcript:
                on_hit(recording.output_used)
            scan.record_cache_hit()
            remaining = limit
            with reader:
                for batch in reader:
                    validate_source()
                    batch = batch.select(scan.proj)
                    if "source" in batch.schema.names:
                        index = batch.schema.get_field_index("source")
                        batch = batch.set_column(
                            index, batch.schema.field(index), pa.array([name] * batch.num_rows)
                        )
                    if remaining is not None:
                        batch = batch.slice(0, remaining)
                        remaining -= batch.num_rows
                    scan.advance(batch.num_rows)
                    yield batch
                    if remaining == 0:
                        scan.mark_parallel_quota_stop()
                        scan.settle_source()
                        return
            scan.settle_source()
            return
        with contextlib.closing(produce(source, event)) as batches:
            for delivery in batches:
                batch = delivery.batch if isinstance(delivery, PendingMediaBatch) else delivery
                recording.append(batch)
                yield delivery
        if completed:
            recording.complete()
