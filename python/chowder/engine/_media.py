"""Built-in Flight media adapter over the same bounded producer and transport as Cloud."""

from __future__ import annotations

import contextlib
import json
import threading
import time
from dataclasses import replace
from typing import Any

import pyarrow.flight as flight

from chowder._cancel import capture_cancel_check, raise_if_cancelled
from chowder._flight_contract import STALE_WHISPER_REVISION
from chowder.arrow._producer import media_native, media_stream
from chowder.arrow._producer.media._scan import _media_scan
from chowder.runtime.plan import canonical_fingerprint

from ._media_exchange import (
    MediaTranscriptPublisher,
    result_completion_publisher,
    validate_media_request,
)


def transcription_facts(route: Any) -> dict[str, Any]:
    """What a deployment's transcription is, independent of any decoder host: part
    of the static media revision a control plane and its workers share."""
    if route is None:
        return {"transcription": media_native.POLICY}
    return {"transcription": route.output_equivalence_id, "revision": route.revision}


def media_capability(route: Any) -> dict[str, Any]:
    # Native resolution remains lazy: a metadata-only query must not load weights.
    # The receipt independently pins the native deployment and selected output.
    # Transcripts depend on decoded PCM, never on the video decoder, so this
    # identity is hardware-independent: a control plane and the processing
    # servers it leases agree on it, and their receipts match.
    facts = {
        "pipeline": media_stream.POLICY,
        "pcm": media_stream.pcm_output_identity(),
        "transcription": route.output_equivalence_id if route else media_native.POLICY,
    }
    if route is not None and route.speech_regions:
        # Planned speech spans replace the pipeline's quiet-cut windows: a different transcript.
        facts["chunking"] = "speech-regions"
    capability = {"output_equivalence_id": canonical_fingerprint("chowder.flight.media", 2, facts)}
    if route is not None:
        capability["revision"] = route.revision
    return capability


def serve_media(server: Any, request: Any, reader: Any, writer: Any) -> None:
    if reader is not None:
        raise RuntimeError("media serving requires native Flight ingress")
    serve_native_media(server, request, writer)


def serve_native_media(server: Any, request: Any, exchange: Any) -> None:
    """Same backend semantics, with native ownership of source bytes and credits."""
    from ._media_exchange import native_media_backend

    with native_media_backend(exchange) as backend:
        _process_media(server, request, backend, exchange)


def _process_media(server: Any, request: Any, exchange: Any, writer: Any) -> None:
    kind, size, window, limit, columns, _schema, filters = validate_media_request(request)
    route = server._transcription_proxy
    capability = media_capability(route)
    scan = _media_scan(
        kind,
        columns=columns,
        limit=limit,
        filters=filters,
        window_s=window,
        max_batch_rows=32,
        whisper_runtime=server._whisper_runtime,
    )
    plan = None
    revision = None
    if scan is not None:
        scan = replace(scan, whisper_language=request.get("language"))
        if scan.need_transcript:
            if route is not None:
                revision = route.revision
            else:
                assert scan.whisper_plan_pin is not None
                plan = scan.whisper_plan_pin.resolve()
                # The negotiated deployment revision is shared by audio/video.
                # Their operation-specific plan fingerprints intentionally differ;
                # compare/echo the identity the client actually negotiated while
                # retaining the video plan for execution and output provenance.
                revision = server._transcription_capability()["revision"]
            if request.get("revision") != revision:
                raise flight.FlightServerError(
                    f"{STALE_WHISPER_REVISION}: transcription policy changed; reconnect"
                )
    if scan is None:
        return
    # Set once the route has produced a result under its identity, which the receipt then
    # attests: a transcribed span, or a speech plan, including one that found no speech (silent
    # audio's empty transcript is that identity's result, and the client's cache commits it).
    transcribed = threading.Event()
    transcript_events = MediaTranscriptPublisher(request, writer)
    # Optional per-exchange stage observer (stage, seconds, units): decode stages count blocks or
    # frames, "vad" and "transcribe" count PCM samples. A serving deployment's telemetry hook.
    observe = server._media_observer(request)
    runtime = server._transcription_runtime() if route is not None else None
    planned = route is not None and route.speech_regions

    def timed(stage: str, samples: int, call: Any) -> Any:
        started = time.monotonic()
        try:
            return call()
        finally:
            if observe is not None:
                observe(stage, time.monotonic() - started, samples)

    def proxy(pcm: bytes) -> Any:
        raise_if_cancelled()
        call = route.transcribe_span if planned else route.transcribe
        result = timed(
            "transcribe",
            len(pcm) // 4,
            lambda: call(
                pcm,
                request.get("language"),
                runtime=runtime,
                cancel_check=capture_cancel_check(),
            ),
        )
        raise_if_cancelled()
        transcribed.set()
        return result

    def plan_audio(audio: Any, eof: bool) -> tuple[int, int, int]:
        from chowder.arrow._producer.media_planned import next_speech_span

        raise_if_cancelled()
        regions = timed(
            "vad",
            len(audio),
            lambda: route.plan_speech(
                audio.tobytes(), runtime=runtime, cancel_check=capture_cancel_check()
            ),
        )
        raise_if_cancelled()
        transcribed.set()
        return next_speech_span(regions, len(audio), eof)

    transcribe = (
        (proxy if route is not None else media_stream.local_transcriber(scan, None))
        if scan.need_transcript
        else None
    )
    concurrency = (
        min(route.media_concurrency or route.concurrency, request["chunk_concurrency"])
        if route
        else 1
    )
    with (
        exchange.native_media() as native_media,
        contextlib.closing(
            media_stream.source_batches(
                exchange.read_at,
                size,
                request["name"],
                kind,
                scan,
                transcribe,
                stop=capture_cancel_check(),
                concurrency=concurrency,
                transcript_events=transcript_events if transcript_events.enabled else None,
                on_complete=result_completion_publisher(request, writer),
                on_stage=observe,
                native_media=native_media,
                plan_audio=plan_audio if planned and scan.need_transcript else None,
            )
        ) as batches,
    ):
        receipt_sent = False
        for batch in batches:
            raise_if_cancelled()
            output = (
                route.output_equivalence_id
                if route is not None and transcribed.is_set()
                else server._whisper_runtime.output_identity(plan)
                if plan is not None
                else None
            )
            if request.get("transcription_receipts") is True and output and not receipt_sent:
                writer.write_metadata(
                    json.dumps(
                        {
                            "type": "transcription",
                            "revision": revision,
                            "output_equivalence_id": output,
                            "media_output_equivalence_id": capability["output_equivalence_id"],
                        }
                    ).encode()
                )
                receipt_sent = True
            exchange.write_batch(batch)
    exchange.finish()
