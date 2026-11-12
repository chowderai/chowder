"""Versioned, demand-driven media byte-range exchange (client half).

One outstanding range at a time, with a bounded result-credit window. The native
Flight owner serves ranges while the shared producer worker consumes semantic
results. Storage fetches remain client-owned; the server receives the existing
source label/URI metadata and requested byte ranges, not a storage client.
RPC cancellation wakes both native I/O and the semantic result worker.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Generator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.flight as flight

from chowder._cancel import capture_cancel_check, raise_if_cancelled
from chowder._config import env_int
from chowder._flight_contract import (
    FLIGHT_WIRE_VERSION,
    MEDIA_CHUNK_CONCURRENCY_MAX,
    STALE_WHISPER_REVISION,
    refusal_code,
)
from chowder._native import _MEDIA_READ_SIZE, _MEDIA_RESULT_CREDITS

from .media_stream import POLICY as POLICY
from .shared import _max_file_bytes

# Wire fixture for interoperability tests; production frames are owned by Rust.
INPUT_SCHEMA = pa.schema([("offset", pa.int64()), ("data", pa.large_binary())])
RESULT_CREDITS = _MEDIA_RESULT_CREDITS
READ_SIZE = _MEDIA_READ_SIZE


def offers_ranges(native_source: Any, kind: str, scan: Any) -> bool:
    """Whether a media request offers the server range pulls of its source.

    Only sampled video frames take range advice, and only a local file answers
    a range with one positioned read. Everything else (audio, transcripts, HTTP,
    object-store and Python file-like sources, network mounts) keeps the
    sequential push, which reads each byte once and completes the digest.
    """
    return bool(
        kind == "video" and scan.need_frames and not scan.need_transcript and native_source.is_local
    )


def media_capabilities(transport: Any) -> dict[str, Any]:
    if transport is None:
        raise RuntimeError("remote media requires session-owned native transport")
    payload = json.loads(transport.capabilities())
    if not isinstance(payload, dict):
        raise RuntimeError("invalid media capabilities")
    return payload


def scan_capabilities(scan: Any, transport: Any) -> dict[str, Any]:
    """Reuse the reader's pinned contract; direct adapter calls can still discover it lazily."""
    snapshot = getattr(scan, "remote_capabilities", None)
    return media_capabilities(transport) if snapshot is None else snapshot


def server_file_limit(capabilities: dict[str, Any] | None) -> int | None:
    """The largest source a media server accepts (its advertised ``max_file_bytes``), or None
    when it advertises none. A client sends no larger source: the server would refuse it."""
    if capabilities is None:
        return None
    limits = capabilities.get("limits", {})
    if not isinstance(limits, dict):
        raise RuntimeError("invalid media server limits")
    limit = limits.get("max_file_bytes")
    if limit is None:
        return None
    if type(limit) is not int or limit <= 0:
        raise RuntimeError("invalid media server file limit")
    return limit


def file_limit(capabilities: dict[str, Any] | None) -> tuple[int, str]:
    """The largest source a media scan takes, and what would admit a larger one: the lower of the
    local ``CHOWDER_MAX_FILE_MB`` and, with a remote server, its advertised limit. Scans and
    ``count(*)`` probes apply the same limit, so a count agrees with its scan."""
    local = _max_file_bytes()
    server = server_file_limit(capabilities)
    if server is not None and server < local:
        return server, "the compute server's limit"
    return local, "raise CHOWDER_MAX_FILE_MB"


def source_window_limit(capabilities: dict[str, Any]) -> int | None:
    """A server source ceiling is independent of its transcription request capacity.

    An absent ceiling is unknown, not an inferred model-slot count. Capability payloads
    without media support also omit it; the exchange separately requires media support.
    """
    limits = capabilities.get("limits", {})
    if not isinstance(limits, dict):
        raise RuntimeError("invalid media server limits")
    if "media_source_window" not in limits:
        return None
    value = limits["media_source_window"]
    if type(value) is not int or value < 1:
        raise RuntimeError("invalid media source concurrency limit")
    return value


@dataclass
class PendingMediaBatch:
    """Keep an RPC credit attached while a batch crosses the shared source queue."""

    batch: pa.RecordBatch
    acknowledge: Callable[[], None]

    @property
    def num_rows(self) -> int:
        return int(self.batch.num_rows)


class _NativeMediaReader:
    """Semantic batches/events only; Rust owns all range traffic and buffering."""

    def __init__(self, exchange: Any) -> None:
        self.exchange = exchange

    def __iter__(self) -> Any:
        while True:
            try:
                batch, metadata = self.exchange.read_chunk()
            except StopIteration:
                return
            yield SimpleNamespace(data=batch, app_metadata=metadata)

    def cancel(self) -> None:
        self.exchange.close()


def remote_batches(
    size: int,
    name: str,
    kind: str,
    scan: Any,
    *,
    limit: int | None = None,
    defer_credit: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    capabilities: dict[str, Any] | None = None,
    source_results: bool = False,
    native_source: Any = None,
    source_readahead: int = READ_SIZE,
    transport: Any = None,
    source_digest: Any = None,
) -> Generator[Any, None, None]:
    """Refresh one explicitly stale pre-input attempt; never replay accepted work."""
    if capabilities is None:
        capabilities = getattr(scan, "remote_capabilities", None)
    for attempt in range(2):
        yielded_result = False
        native_attempt: list[Any] = []

        try:
            with contextlib.closing(
                _remote_batches_once(
                    size,
                    name,
                    kind,
                    scan,
                    limit=limit,
                    defer_credit=defer_credit,
                    on_event=on_event,
                    capabilities=capabilities if attempt == 0 else None,
                    source_results=source_results,
                    native_source=native_source,
                    source_readahead=source_readahead,
                    transport=transport,
                    source_digest=source_digest,
                    native_attempt=native_attempt,
                )
            ) as batches:
                for batch in batches:
                    yielded_result = True
                    yield batch
            return
        except (flight.FlightError, RuntimeError) as error:
            pin = scan.whisper_plan_pin
            if (
                attempt
                or yielded_result
                or (native_attempt and native_attempt[0].source_touched)
                or pin is None
                or refusal_code(error) != STALE_WHISPER_REVISION
                or pin.refresh_after_stale(error) is None
            ):
                raise


def _remote_batches_once(
    size: int,
    name: str,
    kind: str,
    scan: Any,
    *,
    limit: int | None = None,
    defer_credit: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    capabilities: dict[str, Any] | None = None,
    source_results: bool = False,
    native_source: Any = None,
    source_readahead: int = READ_SIZE,
    transport: Any = None,
    source_digest: Any = None,
    native_attempt: list[Any] | None = None,
) -> Any:
    if transport is None or native_source is None:
        raise RuntimeError("remote media requires session-owned native transport and Source I/O")
    cancel_check = capture_cancel_check()
    reader = None
    try:
        payload = media_capabilities(transport) if capabilities is None else capabilities
        if "media_ranges" not in payload.get("features", []):
            raise RuntimeError("Cloud does not support incremental media; update its gateway first")
        if POLICY not in payload.get("media_policies", []):
            raise RuntimeError(
                "Cloud does not support this media chunk policy; update its gateway first"
            )
        plan = scan.whisper_plan_pin.resolve() if scan.need_transcript else None
        revision = plan.remote_revision if plan is not None else None
        advertised_media = payload.get("media_transcription")
        request = {
            "v": FLIGHT_WIRE_VERSION,
            "fn": "media",
            "result_credits": RESULT_CREDITS,
            "chunk_concurrency": min(
                MEDIA_CHUNK_CONCURRENCY_MAX,
                env_int("CHOWDER_MEDIA_CHUNK_CONCURRENCY", MEDIA_CHUNK_CONCURRENCY_MAX),
            ),
            "policy": POLICY,
            "kind": kind,
            "name": name,
            "size": size,
            "columns": scan.proj,
            "window_s": scan.window_s,
            "limit": limit,
            "filters": scan.filters,
            "language": scan.whisper_language,
            "revision": revision,
            "transcription_receipts": isinstance(advertised_media, dict),
            **({"transcript_stream": 1} if on_event is not None else {}),
            **({"source_results": 1} if source_results else {}),
            **({"source_ranges": 1} if offers_ranges(native_source, kind, scan) else {}),
        }
        from chowder.arrow.audio_schema import AUDIO_SCHEMA
        from chowder.arrow.image_schema import VIDEO_SCHEMA

        schema = VIDEO_SCHEMA if kind == "video" else AUDIO_SCHEMA
        expected_schema = pa.schema([schema.field(column) for column in scan.proj])
        exchange = transport.exchange(
            native_source,
            json.dumps(request),
            expected_schema,
            digest=source_digest.native_state if source_digest is not None else None,
            readahead=source_readahead,
        )
        if native_attempt is not None:
            native_attempt.append(exchange)
        reader = _NativeMediaReader(exchange)
        from .shared import _threaded_batch_stream

        def pump(emit: Any, worker_stop: Any) -> None:
            received = 0
            source_complete = False
            for chunk in reader:
                if worker_stop.is_set():
                    return
                raise_if_cancelled(cancel_check)
                if chunk.app_metadata is not None:
                    raw = bytes(chunk.app_metadata)
                    if len(raw) > (1024 * 1024 if on_event is not None else 1024):
                        raise RuntimeError("invalid media range request")
                    command = json.loads(raw)
                    if command.get("type") == "transcription":
                        if (
                            plan is None
                            or not isinstance(advertised_media, dict)
                            or command.get("revision") != revision
                            # Built-in native serving advertises pipeline policy without
                            # resolving a model during generic capability discovery. Its
                            # receipt still must echo the separately pinned model revision.
                            or advertised_media.get("revision", revision) != revision
                            or command.get("media_output_equivalence_id")
                            != advertised_media.get("output_equivalence_id")
                            or command.get("output_equivalence_id")
                            not in plan.candidate_output_equivalence_ids
                        ):
                            raise RuntimeError("invalid media transcription receipt")
                        scan.whisper_plan_pin.runtime.record_media_effective(
                            plan,
                            command["output_equivalence_id"],
                            command["media_output_equivalence_id"],
                        )
                        if on_event is not None:
                            on_event(command)
                        continue
                    if command.get("type") in {
                        "media_info",
                        "transcript_window",
                        "transcript_complete",
                        "transcript_unavailable",
                        "media_complete",
                    }:
                        if on_event is None:
                            raise RuntimeError("unsolicited media transcript event")
                        if command.get("type") == "media_complete":
                            if not source_results or source_complete:
                                raise RuntimeError("unsolicited or duplicate media completion")
                            source_complete = True
                        on_event(command)
                        continue
                    raise RuntimeError("unexpected native media event")
                if chunk.data is not None:
                    if source_complete:
                        raise RuntimeError("media result arrived after source completion")
                    batch = chunk.data
                    if batch.schema != expected_schema:
                        raise RuntimeError("invalid media result schema")
                    received += batch.num_rows
                    if limit is not None and received > limit:
                        raise RuntimeError("media server exceeded requested row limit")
                    emit(batch)

        batches = _threaded_batch_stream(pump)
        try:
            for batch in batches:
                scan.advance(batch.num_rows)
                if defer_credit:
                    yield PendingMediaBatch(batch, exchange.acknowledge)
                else:
                    yield batch
                    exchange.acknowledge()  # Return credit only on downstream consumption.
        finally:
            # Cancel BEFORE joining the shared worker: it may be blocked in Flight.
            with contextlib.suppress(Exception):
                reader.cancel()
            batches.close()
        scan.settle_source()
    finally:
        if reader is not None:
            with contextlib.suppress(Exception):
                reader.cancel()
