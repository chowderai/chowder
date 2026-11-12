"""The hosted transcription route: a Chowder server's proxy to an OpenAI-compatible
``/v1/audio/transcriptions`` endpoint.

This is transcription's counterpart of the ``infer``/``embed`` proxy faces. A ``chowder.serve()``
operator who points ``CHOWDER_TRANSCRIBE_INFERENCE_URL`` at a vLLM (or any server speaking the
OpenAI audio API with ``verbose_json`` segment timestamps) makes the server's media transcription
forward audio there instead of running whisper.cpp in-process. The Flight contract a client sees is
unchanged: one ``transcription_capability`` action with exact model/revision provenance, and
``media`` results whose transcripts carry the output identity they were produced under. The client
never learns or dials the upstream URL. The protocol shape is shared, while
capability metadata identifies the backend.

Identity is deliberately two-layered, mirroring the local plan:

- the **deployment revision** pins what THIS server process is configured to call (URL, served
  model id, model hash). A client sends it back on every exchange; a changed deployment is the
  protocol's stale-revision error, never a silently different transcript.
- the **output equivalence id** is what a transcript is cached under. It covers the model content
  hash and this proxy's request contract (``verbose_json``, ``temperature=0``, 16-bit WAV) — the
  things that determine the text — and NOT the URL, which is location. It is distinct from every
  whisper.cpp identity by construction (different namespace and backend), so a local ggml
  transcript and a hosted one never replay as each other.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from chowder._config import positive_int
from chowder._flight_contract import FLIGHT_WIRE_VERSION, MEDIA_CHUNK_CONCURRENCY_MAX
from chowder.runtime.plan import canonical_fingerprint
from chowder.whisper.planning import (
    WHISPER_DECODER_CONTRACT_VERSION,
    WHISPER_OUTPUT_EQUIVALENCE_VERSION,
)

#: The backend name the transcription capability advertises for the in-process arm.
WHISPER_CPP_BACKEND = "whisper_cpp"
#: The backend name the transcription capability advertises for this proxy route.
TRANSCRIPTION_PROXY_BACKEND = "openai-audio-transcriptions"
#: The proxy's request contract: 16 kHz mono 16-bit WAV in, ``response_format=verbose_json`` with
#: segment timestamps and ``temperature=0`` out. Bump when the request the native adapter sends
#: changes in a way that can change the returned text, so cached transcripts are not replayed
#: across the change.
TRANSCRIPTION_PROXY_REQUEST_CONTRACT_VERSION = 1

_ROUTE = "transcribe"
_PREFIX = "CHOWDER_TRANSCRIBE"


@dataclass(frozen=True, slots=True)
class OpenAITranscriptionRoute:
    """One configured upstream transcription endpoint and the identities it attests."""

    url: str
    model: str
    model_hash: str
    concurrency: int = 1
    #: The endpoint also plans speech (``/v1/audio/speech-regions``) and transcribes planned spans
    #: (``/v1/audio/span-transcriptions``): the media face then transcribes VAD-planned speech spans
    #: instead of quiet-cut windows (``src/ai/transcription.rs``).
    speech_regions: bool = False
    #: Planned spans one media source may have in flight; 0 uses ``concurrency``.
    media_concurrency: int = 0

    @classmethod
    def from_endpoint(cls, endpoint: Mapping[str, Any]) -> OpenAITranscriptionRoute:
        """Build the route from ``inference_endpoints_from_env()``'s ``transcribe`` entry.

        Provenance is mandatory here, unlike the AI routes where a missing hash only disables
        caching: the transcription protocol requires exact ``model``/``model_hash`` strings, and
        the served model id is what the request's ``model`` field carries."""

        url = str(endpoint.get("url") or "").rstrip("/")
        if not url:
            raise ValueError(f"{_PREFIX}_INFERENCE_URL is required for the {_ROUTE!r} route")
        model = endpoint.get("model")
        model_hash = endpoint.get("model_hash")
        if not isinstance(model, str) or not model:
            raise ValueError(
                f"{_PREFIX}_INFERENCE_URL requires {_PREFIX}_INFERENCE_MODEL_NAME: the served "
                "model id the endpoint expects in the request's `model` field"
            )
        if not isinstance(model_hash, str) or not model_hash:
            raise ValueError(
                f"{_PREFIX}_INFERENCE_URL requires {_PREFIX}_INFERENCE_MODEL_HASH: the exact "
                "model content identity transcripts are cached under"
            )
        concurrency = endpoint.get("concurrency", 1)
        if concurrency is None:
            raise ValueError(f"{_PREFIX}_INFERENCE_CONCURRENCY must be a positive integer")
        positive_int(f"{_PREFIX}_INFERENCE_CONCURRENCY", concurrency)
        speech_regions = endpoint.get("speech_regions", False)
        if type(speech_regions) is not bool:
            raise ValueError("the transcription endpoint's speech_regions must be a Boolean")
        media_concurrency = endpoint.get("media_concurrency", 0)
        if (
            type(media_concurrency) is not int
            or not 0 <= media_concurrency <= MEDIA_CHUNK_CONCURRENCY_MAX
        ):
            raise ValueError(
                "the transcription endpoint's media_concurrency must be 0 to "
                f"{MEDIA_CHUNK_CONCURRENCY_MAX}"
            )
        return cls(
            url=url,
            model=model,
            model_hash=model_hash,
            concurrency=concurrency,
            speech_regions=speech_regions,
            media_concurrency=media_concurrency,
        )

    @property
    def revision(self) -> str:
        """The opaque deployment revision a client pins and echoes on every exchange."""

        return canonical_fingerprint(
            "chowder.transcription-proxy.revision",
            TRANSCRIPTION_PROXY_REQUEST_CONTRACT_VERSION,
            {
                "url": self.url,
                "model": self.model,
                "model_hash": self.model_hash,
                "decoder_contract_version": WHISPER_DECODER_CONTRACT_VERSION,
                # Whether media is transcribed as planned speech spans changes what a media
                # exchange returns, so a client that planned against the other setting reconnects.
                "speech_regions": self.speech_regions,
            },
        )

    @property
    def output_equivalence_id(self) -> str:
        """The exact identity a transcript from this route is cached under (location-free)."""

        return canonical_fingerprint(
            "chowder.transcription-proxy.output",
            WHISPER_OUTPUT_EQUIVALENCE_VERSION,
            {
                "backend": TRANSCRIPTION_PROXY_BACKEND,
                "model_hash": self.model_hash,
                "request_contract_version": TRANSCRIPTION_PROXY_REQUEST_CONTRACT_VERSION,
                "decoder_contract_version": WHISPER_DECODER_CONTRACT_VERSION,
            },
        )

    def capability(self) -> dict[str, Any]:
        """The ``transcription_capability`` payload, shaped exactly like the in-process arm's."""

        output = self.output_equivalence_id
        return {
            "v": FLIGHT_WIRE_VERSION,
            "backend": TRANSCRIPTION_PROXY_BACKEND,
            "revision": self.revision,
            "model": self.model,
            "model_hash": self.model_hash,
            "decoder_contract_version": WHISPER_DECODER_CONTRACT_VERSION,
            # No automatic fallback exists on this arm: the one configured endpoint either answers
            # under this identity or the exchange fails.
            "output_equivalence_id": output,
            "output_equivalence_ids": [output],
            "max_inflight_transcriptions": self.concurrency,
        }

    def transcribe(
        self,
        pcm_f32le: bytes,
        language: str | None,
        *,
        runtime: Any,
        cancel_check: Callable[[], bool] | None,
    ) -> list[tuple[float, float, str]]:
        """Forward one clip's PCM to the endpoint and return whisper-shaped segments.

        ``runtime`` is the server's pooled serving runtime: its client carries the bearer and
        reuses connections across clips."""

        from chowder._native import transcribe_openai

        return transcribe_openai(
            self.url, self.model, pcm_f32le, language, cancel_check, runtime=runtime
        )

    def plan_speech(
        self, pcm_f32le: bytes, *, runtime: Any, cancel_check: Callable[[], bool] | None
    ) -> list[tuple[int, int]]:
        """The endpoint's ordered speech regions in at most 31 s of PCM, as sample indices."""

        from chowder._native import plan_speech

        return plan_speech(self.url, self.model, pcm_f32le, cancel_check, runtime=runtime)

    def transcribe_span(
        self,
        pcm_f32le: bytes,
        language: str | None,
        *,
        runtime: Any,
        cancel_check: Callable[[], bool] | None,
    ) -> list[tuple[float, float, str]]:
        """Native segments for one planned speech span (at most 30 s), from the span's start."""

        from chowder._native import transcribe_span

        return transcribe_span(
            self.url, self.model, pcm_f32le, language, cancel_check, runtime=runtime
        )


__all__ = [
    "TRANSCRIPTION_PROXY_BACKEND",
    "TRANSCRIPTION_PROXY_REQUEST_CONTRACT_VERSION",
    "WHISPER_CPP_BACKEND",
    "OpenAITranscriptionRoute",
]
