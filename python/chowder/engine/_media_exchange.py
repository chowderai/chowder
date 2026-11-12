"""Shared bounded byte-range Flight transport for built-in and Cloud media serving."""

from __future__ import annotations

import json
import math
from contextlib import closing, contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any

import pyarrow.flight as flight

from chowder._flight_contract import MEDIA_CHUNK_CONCURRENCY_MAX
from chowder._native import _MEDIA_READAHEAD
from chowder.arrow._producer import media_stream
from chowder.arrow._producer.media_wire import RESULT_CREDITS
from chowder.arrow._producer.shared import _max_file_bytes
from chowder.arrow.audio_schema import AUDIO_SCHEMA
from chowder.arrow.image_schema import VIDEO_SCHEMA

_InvalidRequest = flight.FlightServerError

# Decoder locality is independent of Flight's 256 KiB frame bound. Each native
# decoder owns this fixed-size buffer; sharing only a client upload cursor lets
# interleaved audio/video seeks repeatedly displace its upstream read-ahead.
# No background prefetch or result cache is involved.
_DECODER_READAHEAD = _MEDIA_READAHEAD


@contextmanager
def native_media_backend(exchange: Any) -> Any:
    """Borrow one native source for the existing semantic media backend.

    Cursor refills go directly from Rust to Rust; the Python read_at reference
    is only the existing producer interface, not a callback installed in a codec.
    Source authority, buffering, result credits, and cancellation stay native.
    """
    with closing(exchange.source()) as source:
        yield SimpleNamespace(
            read_at=source.read_at,
            write_batch=exchange.write_batch,
            finish=exchange.finish,
            native_media=lambda: nullcontext(
                media_stream.NativeMediaSource(source, _DECODER_READAHEAD)
            ),
        )


class MediaTranscriptPublisher:
    """Bounded request-scoped transport only; clients own all result caching."""

    def __init__(self, request: Any, writer: Any) -> None:
        self.writer = writer
        self.enabled = request.get("transcript_stream") == 1
        self.has_window = False

    def __call__(self, event: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.has_window |= event["type"] == "transcript_window"
        try:
            payload = json.dumps(event, allow_nan=False).encode()
        except (ValueError, TypeError):
            payload = b""
        # A large result may remain queryable without being cache-admissible.
        if not payload or len(payload) > 1024 * 1024:
            self.enabled = False
            payload = b'{"type":"transcript_unavailable"}'
        self.writer.write_metadata(payload)


def validate_media_request(request: Any, invalid: Any = _InvalidRequest) -> Any:
    if "cache" in request:
        raise invalid("media result caching is client-owned; remove the obsolete cache field")
    kind, size = request.get("kind"), request.get("size")
    window, limit = request.get("window_s"), request.get("limit")
    if type(size) is int and size > _max_file_bytes():
        # Clients skip sources above the advertised cap; say why when one is sent anyway.
        raise invalid(
            f"media source of {size} bytes exceeds this server's {_max_file_bytes()}-byte limit"
        )
    chunks = request.get("chunk_concurrency")
    if type(chunks) is int and not 1 <= chunks <= MEDIA_CHUNK_CONCURRENCY_MAX:
        # Its own refusal: the ceiling is the part of the contract that moves between releases.
        raise invalid(f"chunk_concurrency must be 1 to {MEDIA_CHUNK_CONCURRENCY_MAX}, got {chunks}")
    columns = request.get("columns")
    if (
        type(request.get("result_credits")) is not int
        or not 1 <= request["result_credits"] <= RESULT_CREDITS
        or type(chunks) is not int
        or (
            request.get("source_results") is not None
            and (type(request["source_results"]) is not int or request["source_results"] != 1)
        )
        or (
            request.get("source_ranges") is not None
            and (type(request["source_ranges"]) is not int or request["source_ranges"] != 1)
        )
        or (
            request.get("transcript_stream") is not None
            and (type(request["transcript_stream"]) is not int or request["transcript_stream"] != 1)
        )
        or request.get("policy") != media_stream.POLICY
        or kind not in {"audio", "video"}
        or type(size) is not int
        or not 0 < size <= _max_file_bytes()
        or type(window) not in {float, int}
        or not math.isfinite(window)
        or window <= 0
        or (limit is not None and (type(limit) is not int or limit < 0))
        or not isinstance(columns, list)
        or not all(isinstance(c, str) for c in columns)
        or len(columns) != len(set(columns))
        or not isinstance(request.get("name"), str)
        or len(request["name"]) > 8192
        or (
            request.get("language") is not None
            and (not isinstance(request["language"], str) or len(request["language"]) > 32)
        )
    ):
        raise invalid("invalid incremental media request")
    schema = VIDEO_SCHEMA if kind == "video" else AUDIO_SCHEMA
    if any(column not in schema.names for column in columns):
        raise invalid("invalid media projection")
    raw_filters = request.get("filters")
    if raw_filters is not None and (
        not isinstance(raw_filters, list)
        or any(
            not isinstance(f, (list, tuple))
            or len(f) != 3
            or not isinstance(f[0], str)
            or not isinstance(f[1], str)
            for f in raw_filters
        )
    ):
        raise invalid("invalid media filters")
    # JSON arrays arrive as lists; the shared Rust pushdown helpers require tuples.
    filters = [tuple(f) for f in raw_filters] if raw_filters else None
    return kind, size, window, limit, columns, schema, filters


def result_completion_publisher(request: Any, writer: Any) -> Any:
    """One bounded completion receipt, not a result cache or transcript side channel."""
    if request.get("source_results") != 1:
        return None

    def publish(event: dict[str, Any]) -> None:
        writer.write_metadata(json.dumps(event, allow_nan=False).encode())

    return publish
