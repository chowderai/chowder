"""Client-owned complete-source transcript caching around the remote media transport.

Uses the same catalog, Arrow writer, source verifier and publication rules as Local.
The server transports finalized segments; it owns no reusable transcript state.
"""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import replace
from typing import Any

import pyarrow as pa

from chowder._cache import _results as cache_results
from chowder._cancel import raise_if_cancelled
from chowder._config import env_opt_out
from chowder.arrow.image_schema import VIDEO_SCHEMA

from . import media_cache, media_wire
from .media import _audio
from .media_stream import TranscriptWindows


def output_key(media_identity: str, output_identity: str) -> str:
    return cache_results.sha256_of_bytes(json.dumps([media_identity, output_identity]).encode())


def cached_complete_remote_batches(
    read_at: Any,
    size: int,
    name: str,
    kind: str,
    scan: Any,
    endpoint: str,
    token: str | None,
    *,
    cache_dir: Any,
    source_version: str | None,
    validate_source: Any,
    native_source: Any = None,
    source_readahead: int = media_wire.READ_SIZE,
    transport: Any = None,
    limit: int | None = None,
    defer_credit: bool = False,
) -> Any:
    """Remote transport adapter for the shared complete-source result cache."""
    from .media_results import cached_batches

    capabilities = media_wire.scan_capabilities(scan, transport)
    if media_wire.POLICY not in capabilities.get("media_policies", []):
        raise RuntimeError(
            "Cloud does not support this media chunk policy; update its gateway first"
        )
    if "media_source_results" not in capabilities.get("features", []):
        raise RuntimeError("media server must be updated for client-owned complete-source results")
    revision = capabilities.get("media_revision")
    if not isinstance(revision, str) or not revision:
        raise RuntimeError("media server did not provide a media revision")
    media_identity = capabilities.get("media_transcription", {}).get("output_equivalence_id")
    effective_output: str | None = None
    allowed: dict[str, str] = {}

    def candidates() -> tuple[str, ...]:
        if not isinstance(media_identity, str) or not media_identity:
            raise RuntimeError("media server did not provide a transcription output identity")
        pin = scan.whisper_plan_pin
        allowed.update(
            (output_key(media_identity, identity), identity)
            for identity in pin.runtime.cache_candidate_identities(pin.resolve())
        )
        return tuple(allowed)

    def on_hit(identity: str) -> None:
        if identity in {"no-audio", "frames-only"}:
            return
        pin = scan.whisper_plan_pin
        pin.runtime.record_media_effective(pin.resolve(), allowed[identity], media_identity)

    def produce(
        source: media_cache.SourceDigest, event: Any, processing: str, leased: _Leased
    ) -> Any:
        def receive(value: dict[str, Any]) -> None:
            nonlocal effective_output
            if value.get("type") == "transcription":
                # media_wire has authenticated and checked the exact model/policy receipt.
                selected = output_key(
                    value["media_output_equivalence_id"], value["output_equivalence_id"]
                )
                if effective_output is not None and selected != effective_output:
                    raise RuntimeError("media transcript output identity changed within one source")
                effective_output = selected
            event(value)

        return cached_remote_batches(
            read_at,
            size,
            name,
            kind,
            scan,
            endpoint,
            token,
            limit=limit,
            defer_credit=defer_credit,
            on_event=receive,
            capabilities=capabilities,
            cache_dir=cache_dir,
            source_id=source_version or name,
            validate_source=validate_source,
            source_digest=source,
            native_source=native_source,
            source_readahead=source_readahead,
            transport=leased,
            result_identity=processing,
        )

    verifier = media_cache.SourceDigest(read_at, size, validate_source)

    def cached(processing: str, compute: Any) -> Any:
        return cached_batches(
            read_at,
            size,
            name,
            kind,
            scan,
            compute,
            source_version=source_version,
            validate_source=validate_source,
            cache_dir=cache_dir,
            processing_identity=processing,
            candidates=candidates,
            effective=lambda: effective_output,
            on_hit=on_hit,
            limit=limit,
            source=verifier,
        )

    # A complete cached result replays under an identity this endpoint's deployment
    # recently produced results with, without starting the processing server. The
    # record is per endpoint and revision (two servers can share a revision yet
    # decode on different hosts) and keeps a few identities, so processing servers
    # with different drivers behind one deployment do not evict each other.
    # Anything that computes holds a lease and uses the server's live identity.
    deployment = json.dumps([endpoint, revision])
    recorded = _recorded_identities(deployment, cache_dir)
    for identity in recorded:
        try:
            yield from cached(identity, _replay_only)
            return
        except _MustCompute:
            pass
    # Hold the lease through lookup and execution: its identity then stays the one
    # this source's exchanges run under, however long source verification takes.
    with contextlib.closing(transport.media_lease()) as hold:
        live = _held_identity(hold, revision)
        leased = _Leased(transport, hold)
        yield from cached(live, lambda source, event: produce(source, event, live, leased))
    # Record the identity hint after cached() returns normally; publication has its own completion
    # guard.
    _record_identity(deployment, live, recorded, cache_dir)


class _Leased:
    """The session transport with every media exchange on one held lease: the
    processing server whose identity this source was looked up and computed under."""

    def __init__(self, transport: Any, hold: Any) -> None:
        self._transport, self._hold = transport, hold

    def exchange(self, *args: Any, **kwargs: Any) -> Any:
        return self._transport.exchange(*args, lease=self._hold, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._transport, name)


def _held_identity(hold: Any, revision: str) -> str:
    facts = json.loads(hold.facts)
    if facts["media_revision"] != revision:
        raise RuntimeError("the media deployment changed since planning; run the query again")
    return str(facts["media_result_identity"])


_RESULT_IDENTITY = "media.result-identity.v2"
_RECORDED_IDENTITIES = 4
_CACHE_ERRORS = (OSError, pa.ArrowException)


def _recorded_identities(deployment: str, cache_dir: Any) -> list[str]:
    """Identities recently computed under ``deployment``; an unreadable record is a miss."""
    try:
        value = cache_results.hint_get(_RESULT_IDENTITY, deployment, cache_dir=cache_dir)
    except _CACHE_ERRORS:
        return []
    try:
        identities = json.loads(value) if value is not None else []
    except ValueError:
        return []
    if not isinstance(identities, list):
        return []
    return [i for i in identities if isinstance(i, str) and i][:_RECORDED_IDENTITIES]


def _record_identity(deployment: str, live: str, recorded: list[str], cache_dir: Any) -> None:
    identities = [live, *(i for i in recorded if i != live)][:_RECORDED_IDENTITIES]
    # A cache failure is a miss for the next query, never a failure of this one.
    with contextlib.suppress(*_CACHE_ERRORS):
        cache_results.hint_put(
            _RESULT_IDENTITY, deployment, json.dumps(identities), cache_dir=cache_dir
        )


class _MustCompute(Exception):
    """A replay-only lookup missed; the source must be processed."""


def _replay_only(_source: Any, _event: Any) -> Any:
    raise _MustCompute


class TranscriptRecording:
    """Validate request-scoped events; only normal EOF may publish the client's entry."""

    def __init__(self, cache: media_cache.TranscriptStreamCache) -> None:
        self.cache = cache
        self.ready = 0.0
        self.info = False
        self.complete = False
        self.effective: str | None = None

    def event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "transcription":
            # The transport already verified the authenticated capability/plan receipt.
            effective = output_key(
                event["media_output_equivalence_id"], event["output_equivalence_id"]
            )
            if self.effective is not None and self.effective != effective:
                raise RuntimeError("media transcript output identity changed within one source")
            self.effective = effective
            return
        if self.complete:
            raise RuntimeError("media transcript event after completion")
        if kind == "transcript_unavailable":
            self.cache.disabled = True
            self.cache.close()
            return
        if kind == "media_info":
            if self.info:
                raise RuntimeError("duplicate media source information")
            self.info = True
            duration = event.get("duration_s")
            if duration is None or (type(duration) in (int, float) and duration == 0):
                self.cache.disabled = True
            elif type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
                raise RuntimeError("invalid media source duration")
            else:
                self.cache.duration = float(duration)
            return
        if not self.info:
            raise RuntimeError("media transcript precedes source information")
        if kind == "transcript_complete":
            if event.get("stop") != self.ready or self.ready <= 0:
                raise RuntimeError("invalid media transcript completion")
            self.complete = True
            return
        if kind != "transcript_window":
            raise RuntimeError("invalid media transcript event")
        try:
            segments = event["segments"]
            if not isinstance(segments, list):
                raise ValueError("segments must be a list")
            row = {
                "start": event["start"],
                "stop": event["stop"],
                "origin": event["origin"],
                "segments": [{"start": a, "end": b, "text": text} for a, b, text in segments],
            }
            batch = pa.RecordBatch.from_pylist([row], schema=media_cache.SCHEMA)
            if not media_cache._valid_window(batch, self.ready, finalized=True):
                raise ValueError("invalid finalized interval")
        except (ValueError, TypeError, KeyError, pa.ArrowException) as error:
            raise RuntimeError("invalid media transcript window") from error
        self.ready = float(event["stop"])
        self.cache.append((event["start"], event["stop"], event["origin"], segments))


def cached_remote_batches(
    read_at: Any,
    size: int,
    name: str,
    kind: str,
    scan: Any,
    endpoint: str,
    token: str | None,
    *,
    cache_dir: Any,
    source_id: str | None,
    validate_source: Any,
    limit: int | None = None,
    defer_credit: bool = False,
    on_event: Any = None,
    capabilities: dict[str, Any] | None = None,
    source_digest: media_cache.SourceDigest | None = None,
    native_source: Any = None,
    source_readahead: int = media_wire.READ_SIZE,
    transport: Any = None,
    result_identity: str | None = None,
) -> Any:
    if not isinstance(transport, _Leased):
        # Every media exchange runs on a held lease; a source that was not
        # looked up under one holds its own for its whole computation. The
        # native lease already refuses a revision other than the planned one.
        if transport is None:
            raise RuntimeError("remote media requires session-owned native transport")
        with contextlib.closing(transport.media_lease()) as hold:
            yield from cached_remote_batches(
                read_at,
                size,
                name,
                kind,
                scan,
                endpoint,
                token,
                cache_dir=cache_dir,
                source_id=source_id,
                validate_source=validate_source,
                limit=limit,
                defer_credit=defer_credit,
                on_event=on_event,
                capabilities=capabilities,
                source_digest=source_digest,
                native_source=native_source,
                source_readahead=source_readahead,
                transport=_Leased(transport, hold),
                result_identity=result_identity,
            )
        return
    if not scan.need_transcript or source_id is None or not env_opt_out("CHOWDER_MEDIA_CACHE"):
        yield from media_wire.remote_batches(
            size,
            name,
            kind,
            scan,
            limit=limit,
            defer_credit=defer_credit,
            native_source=native_source,
            source_readahead=source_readahead,
            transport=transport,
            source_digest=source_digest,
            **(
                {"on_event": on_event, "capabilities": capabilities, "source_results": True}
                if on_event is not None
                else {}
            ),
        )
        return
    if capabilities is None:
        capabilities = media_wire.scan_capabilities(scan, transport)
    if media_wire.POLICY not in capabilities.get("media_policies", []):
        raise RuntimeError(
            "Cloud does not support this media chunk policy; update its gateway first"
        )
    if "media_transcript_stream" not in capabilities.get("features", []):
        raise RuntimeError(
            "media server must be updated to support client-owned transcript caching"
        )
    contract = capabilities.get("media_transcription", {})
    media_identity = contract.get("output_equivalence_id")
    if not isinstance(media_identity, str) or not media_identity:
        raise RuntimeError("media server did not provide an output identity")
    pin = scan.whisper_plan_pin
    plan = pin.resolve()
    candidates = {
        output_key(media_identity, identity): identity
        for identity in pin.runtime.cache_candidate_identities(plan)
    }
    source = source_digest or media_cache.SourceDigest(read_at, size, validate_source)
    with contextlib.ExitStack() as stack:
        cache = media_cache.TranscriptStreamCache(
            source_id,
            validate_source,
            scan,
            cache_dir,
            origin=0.0,
            kind=kind,
            source=source,
            finalized=True,
            candidate_identities=lambda: tuple(candidates),
            output_identity=lambda: recording.effective,
        )
        stack.callback(cache.close)
        recording = TranscriptRecording(cache)
        replay = cache.read()
        if replay is not None:
            stack.callback(replay.close)
            scan.record_cache_hit()
            assert cache.output_used is not None
            pin.runtime.record_media_effective(plan, candidates[cache.output_used], media_identity)
            if on_event is not None:
                on_event(
                    {
                        "type": "transcription",
                        "media_output_equivalence_id": media_identity,
                        "output_equivalence_id": candidates[cache.output_used],
                    }
                )
            assert cache.duration is not None
            transcripts = TranscriptWindows(replay, lambda result: result, scan.window_s)
            if not scan.source_may_match(cache.duration):
                scan.settle_source("filtered")
                return
            if kind == "audio":
                for row in _audio._audio_windows(
                    cache.duration, scan.window_s, name, None, scan.grid_range
                ):
                    validate_source()
                    segments = transcripts.get(row[1], row[4])
                    batch, done = scan.add(*row[:6], segments, None)
                    if done:
                        scan.mark_parallel_quota_stop()
                    if batch is not None:
                        yield batch
                    if done:
                        return
                batch = scan.flush()
                if batch is not None:
                    yield batch
                if on_event is not None and not scan.filters:
                    on_event(
                        {
                            "type": "media_complete",
                            "audio_present": True,
                            "output_equivalence_id": result_identity,
                        }
                    )
            else:
                columns = [column for column in scan.proj if column != "transcript"]
                if "window_number" not in columns:
                    columns.append("window_number")
                frames = media_wire.remote_batches(
                    size,
                    name,
                    kind,
                    replace(scan, proj=columns, need_transcript=False),
                    limit=limit,
                    defer_credit=defer_credit,
                    capabilities=capabilities,
                    on_event=on_event,
                    source_results=on_event is not None,
                    native_source=native_source,
                    source_readahead=source_readahead,
                    transport=transport,
                    source_digest=source,
                )
                stack.callback(frames.close)
                field = VIDEO_SCHEMA.field("transcript")
                for delivery in frames:
                    validate_source()
                    batch = (
                        delivery.batch
                        if isinstance(delivery, media_wire.PendingMediaBatch)
                        else delivery
                    )
                    values = [
                        transcripts.get(index - 1, min(index * scan.window_s, cache.duration))
                        for index in batch.column("window_number").to_pylist()
                    ]
                    batch = batch.append_column(field, pa.array(values, type=field.type)).select(
                        scan.proj
                    )
                    if isinstance(delivery, media_wire.PendingMediaBatch):
                        delivery.batch = batch
                        yield delivery
                    else:
                        yield batch
            validate_source()
            scan.settle_source(media_seconds=cache.duration)
            return

        def receive(value: dict[str, Any]) -> None:
            if value.get("type") != "media_complete":
                recording.event(value)
            if on_event is not None:
                on_event(value)

        batches = media_wire.remote_batches(
            size,
            name,
            kind,
            scan,
            limit=limit,
            defer_credit=defer_credit,
            on_event=receive,
            capabilities=capabilities,
            source_results=on_event is not None,
            native_source=native_source,
            source_readahead=source_readahead,
            transport=transport,
            source_digest=source,
        )
        stack.callback(batches.close)
        yield from batches
        raise_if_cancelled()
        if recording.complete and recording.effective is not None:
            cache.complete()
