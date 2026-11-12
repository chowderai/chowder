"""Bounded, complete-source transcript replay over Chowder's transactional cache.

No raw media or native checkpoint is persisted. A hit replays a completed stream
of native window results; it never skips individual calls in a live native session.
Source metadata is only a lookup hint; payload keys use the actual source SHA-256.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Callable, Generator
from typing import Any, cast

import pyarrow as pa

from chowder._cache import _results as cache
from chowder._cancel import raise_if_cancelled
from chowder._native import _SourceDigest

from .media_native import POLICY, NativeTranscript

VERSION = 1002
HINT_NAMESPACE = "media-stream-content-v2"
MAX_STAGING_BYTES = 32 * 1024 * 1024
MAX_WINDOW_BYTES = 1024 * 1024
SCHEMA = pa.schema(
    [
        ("start", pa.float64()),
        ("stop", pa.float64()),
        ("origin", pa.float64()),
        (
            "segments",
            pa.list_(
                pa.struct(
                    [
                        ("start", pa.float64()),
                        ("end", pa.float64()),
                        ("text", pa.string()),
                    ]
                )
            ),
        ),
    ]
)
_CACHE_ERRORS = (OSError, pa.ArrowException)


class SourceDigest:
    """Observe cold reads without read-ahead; verify candidate warm hits explicitly.

    Only a contiguous prefix is retained in the hash state, never source bytes.
    Transcript-only recording forgoes publication if normal reads leave gaps.
    Complete-result recording may explicitly finish missing coverage AFTER source
    processing; neither path performs an up-front cold hash.
    """

    def __init__(self, read_at: Any, size: int, validate: Callable[[], None]) -> None:
        self._read_at, self.size, self.validate = read_at, size, validate
        self.native_state = _SourceDigest(size)

    def read_at(self, offset: int, length: int) -> bytes:
        self.validate()
        data = self._read_at(offset, length)
        self.validate()
        if not isinstance(data, bytes) or len(data) > length or offset + len(data) > self.size:
            raise OSError("invalid media range response")
        self.native_state.observe(offset, data)
        return data

    def observed(self) -> str | None:
        self.validate()
        return self.native_state.observed()

    def verify(self) -> str:
        """One fresh bounded pass per pinned source lifetime, shared by cache layers."""
        self.validate()
        if (verified := self.native_state.verified()) is not None:
            return verified
        fresh = _SourceDigest(self.size)
        offset = 0
        while offset < self.size:
            raise_if_cancelled()
            self.validate()
            length = min(64 * 1024, self.size - offset)
            data = self._read_at(offset, length)
            if not isinstance(data, bytes) or not 0 < len(data) <= length:
                raise OSError("media source ended or returned an invalid range during verification")
            fresh.observe(offset, data)
            offset += len(data)
        self.validate()
        return self.native_state.install_verified(fresh)

    def finish(self) -> str:
        """Complete missing coverage after successful source processing, never before it.

        Seeking decoders may not visit every byte. This deliberately charges any
        remaining verification I/O to cold cache publication, rather than treating
        decoder EOF as proof of a whole-file digest. It retains no source bytes, so
        the in-order digest resumes at the first gap and rereads everything after
        it; range pulls are offered only for local sources, where that is cheap.
        """
        while (offset := self.native_state.covered) < self.size:
            raise_if_cancelled()
            data = self.read_at(offset, min(64 * 1024, self.size - offset))
            if not data:
                raise OSError("media source ended during completion verification")
        digest = self.observed()
        assert digest is not None
        return digest


def _valid_window(batch: pa.RecordBatch, previous_stop: float, *, finalized: bool = False) -> bool:
    """Validate semantic shape too: a checksum alone does not make a row usable."""
    row = batch.to_pylist()[0]
    start, stop, origin = (row[key] for key in ("start", "stop", "origin"))
    if not all(isinstance(v, float) and math.isfinite(v) for v in (start, stop, origin)):
        return False
    if (
        start != previous_stop
        or not 0 <= origin <= start < stop
        or stop - start > (32 if finalized else 30)
        or (finalized and origin != 0)
    ):
        return False
    segments = row["segments"]
    if segments is None:
        return False
    for segment in segments:
        if segment is None or not isinstance(segment["text"], str):
            return False
        a, b = segment["start"], segment["end"]
        if not all(isinstance(v, float) and math.isfinite(v) for v in (a, b)) or not 0 <= a <= b:
            return False
        if finalized:
            if not start <= a < stop or b <= a:
                return False
            start = a
    return True


class TranscriptStreamCache:
    """Best-effort storage; source validation and cancellation always fail loudly."""

    def __init__(
        self,
        source_id: str,
        validate: Callable[[], None],
        scan: Any,
        cache_dir: Any,
        *,
        origin: float,
        kind: str,
        source: SourceDigest,
        output_identity: Callable[[], str | None] | None = None,
        candidate_identities: Callable[[], tuple[str, ...]] | None = None,
        finalized: bool = False,
        pcm_identity: Any = None,
    ) -> None:
        self.validate, self.scan, self.cache_dir = validate, scan, cache_dir
        self.source = source
        self.pin = scan.whisper_plan_pin
        self.finalized = finalized
        self.duration: float | None = None
        self._output_identity = output_identity
        self._candidate_identities = candidate_identities
        self.version = VERSION + int(finalized)
        request = self.pin.cache_request_identity()
        identity = (
            [POLICY, kind, origin, scan.whisper_language, "finalized"]
            if finalized
            else [POLICY, kind, origin, scan.whisper_language, request]
        )
        if pcm_identity is not None:
            identity.append(pcm_identity)
        self.identity = json.dumps(
            identity,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        self.locator = cache.sha256_of_bytes(
            json.dumps(
                [source_id, self.identity, request] if finalized else [source_id, self.identity]
            ).encode()
        )
        self.writer: cache.ExternalStreamWriter | None = None
        self.disabled = request is None
        self.hit = False
        self.output_used: str | None = None

    def _candidates(self) -> tuple[str, ...]:
        if self._candidate_identities is not None:
            return self._candidate_identities()
        plan = self.pin.resolve()
        if plan.resident.runtime.binary_fingerprint == "unresolved":
            return ()
        return cast(tuple[str, ...], self.pin.runtime.cache_candidate_identities(plan))

    def _output(self) -> str | None:
        if self._output_identity is not None:
            return self._output_identity()
        plan = self.pin.resolve()
        if plan.resident.runtime.binary_fingerprint == "unresolved":
            return None
        return cast(str | None, self.pin.runtime.output_identity(plan))

    def key(self, source_digest: str, output_identity: str) -> str:
        return cache.sha256_of_bytes(
            json.dumps([source_digest, self.identity, output_identity]).encode()
        )

    def read(self) -> Generator[Any, None, None] | None:
        if self.disabled:
            return None
        self.validate()
        try:
            hint = cache.hint_get(HINT_NAMESPACE, self.locator, cache_dir=self.cache_dir)
        except _CACHE_ERRORS:
            return None
        if hint is None:
            return None  # Cold zero-sample sources must not resolve a model.
        try:
            value = json.loads(hint)
        except ValueError:
            return None
        if (
            not isinstance(value, list)
            or len(value) != 2
            or not all(isinstance(v, str) for v in value)
        ):
            return None
        digest, output = value
        if output not in self._candidates():
            return None
        try:
            reader = cache.open_reader(
                self.key(digest, output),
                cache_dir=self.cache_dir,
                schema=SCHEMA,
                namespace="transcript",
                version=self.version,
                max_bytes=MAX_STAGING_BYTES,
            )
        except _CACHE_ERRORS:
            return None
        if reader is None:
            return None
        # A query can stop before Arrow EOS (LIMIT, row grid, consumer close).
        # Validate the entire bounded payload before making even one cached row
        # observable. Otherwise a late checksum/I/O failure cannot become a miss.
        batches: list[pa.RecordBatch] = []
        staging_bytes = 0
        previous_stop = 0.0
        duration = None
        try:
            if self.finalized:
                try:
                    duration = float((reader.schema.metadata or {})[b"duration_s"])
                except (KeyError, ValueError, TypeError):
                    return None
                if not math.isfinite(duration) or duration <= 0:
                    return None
            while True:
                raise_if_cancelled()
                self.validate()
                try:
                    batch = next(reader)
                except StopIteration:
                    break
                except _CACHE_ERRORS:
                    return None
                if batch.num_rows != 1 or batch.nbytes > MAX_WINDOW_BYTES:
                    return None
                if not _valid_window(batch, previous_stop, finalized=self.finalized):
                    return None
                previous_stop = batch.column("stop")[0].as_py()
                staging_bytes += max(batch.nbytes, 256)
                if staging_bytes > MAX_STAGING_BYTES:
                    return None
                batches.append(batch)
            # Validate the bounded cached payload before paying for a source hash.
            # Corrupt/invalid cache entries are misses, not reasons to reread a large
            # video. Source verification still precedes every observable cached row.
            if self.source.verify() != digest:
                return None
        finally:
            with contextlib.suppress(*_CACHE_ERRORS):
                reader.close()
        self.validate()
        self.hit = True
        self.output_used = output
        self.duration = duration

        def replay() -> Generator[Any, None, None]:
            for batch in batches:
                raise_if_cancelled()
                self.validate()
                row = batch.to_pylist()[0]
                from .media_stream import FinalizedTranscript

                segment_type = FinalizedTranscript if self.finalized else NativeTranscript
                yield (
                    row["start"],
                    row["stop"],
                    row["origin"],
                    segment_type((s["start"], s["end"], s["text"]) for s in row["segments"]),
                )
            self.validate()

        return replay()

    def record(self, results: Generator[Any, None, None]) -> Generator[Any, None, None]:
        with contextlib.closing(results):
            for result in results:
                self.append(result)
                yield result

    def append(self, result: Any) -> None:
        """Stage one publication item; the client still owns commit and accounting."""
        if self.disabled:
            return
        try:
            if self.writer is None:
                schema = SCHEMA
                if self.finalized:
                    if (
                        self.duration is None
                        or not math.isfinite(self.duration)
                        or self.duration <= 0
                    ):
                        return
                    schema = schema.with_metadata({b"duration_s": repr(self.duration).encode()})
                self.writer = cache.ExternalStreamWriter(
                    cache_dir=self.cache_dir,
                    schema=schema,
                    namespace="transcript",
                    version=self.version,
                    max_bytes=MAX_STAGING_BYTES,
                )
            start, stop, origin, segments = result
            batch = pa.RecordBatch.from_pylist(
                [
                    {
                        "start": start,
                        "stop": stop,
                        "origin": origin,
                        "segments": [
                            {"start": a, "end": b, "text": text} for a, b, text in segments
                        ],
                    }
                ],
                schema=SCHEMA,
            )
            if batch.nbytes > MAX_WINDOW_BYTES:
                raise OSError("transcript window exceeds cache bound")
            self.writer.write_batch(batch)
        except _CACHE_ERRORS:
            self.disabled = True
            self.close()

    def complete(self) -> None:
        if self.hit or self.disabled or self.writer is None:
            return
        raise_if_cancelled()
        self.validate()
        output = self._output()
        if output is None:
            return  # Never label an unknown fallback as the requested resident.
        digest = self.source.observed()
        if digest is None:
            return  # Decoder skipped source bytes: no content-authoritative publication.
        try:
            if self.writer.commit(self.key(digest, output)):
                cache.hint_put(
                    HINT_NAMESPACE,
                    self.locator,
                    json.dumps([digest, output]),
                    cache_dir=self.cache_dir,
                )
        except _CACHE_ERRORS:
            pass

    def close(self) -> None:
        if self.writer is not None:
            with contextlib.suppress(*_CACHE_ERRORS):
                self.writer.close()
            self.writer = None
