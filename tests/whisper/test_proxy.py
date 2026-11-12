"""The hosted transcription route (``chowder.whisper.proxy``): its identities and its capability
payload, checked against the CLIENT's own validator so the two sides cannot drift."""

from __future__ import annotations

import json

import pytest
from chowder._flight_contract import FLIGHT_WIRE_VERSION, MEDIA_CHUNK_CONCURRENCY_MAX
from chowder.whisper import planning
from chowder.whisper.proxy import (
    TRANSCRIPTION_PROXY_BACKEND,
    OpenAITranscriptionRoute,
)

_HASH = "c" * 64


def _route(**over: object) -> OpenAITranscriptionRoute:
    endpoint: dict[str, object] = {
        "url": "https://gpu:8000/",
        "model": "openai/whisper-large-v3",
        "model_hash": _HASH,
    }
    endpoint.update(over)
    return OpenAITranscriptionRoute.from_endpoint(endpoint)


def test_from_endpoint_normalizes_and_requires_provenance() -> None:
    route = _route(concurrency=3)
    assert route.url == "https://gpu:8000"
    assert route.concurrency == 3
    with pytest.raises(ValueError, match="CHOWDER_TRANSCRIBE_INFERENCE_MODEL_NAME"):
        _route(model=None)
    with pytest.raises(ValueError, match="CHOWDER_TRANSCRIBE_INFERENCE_MODEL_HASH"):
        _route(model_hash="")
    with pytest.raises(ValueError, match="CHOWDER_TRANSCRIBE_INFERENCE_URL is required"):
        _route(url="")
    with pytest.raises(ValueError, match="positive integer"):
        _route(concurrency=0)


@pytest.mark.parametrize("value", [True, False, 1.5, "2", None, 0, -1])
def test_proxy_concurrency_requires_a_positive_integer(value: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        _route(concurrency=value)


def test_media_concurrency_is_bounded_by_the_contract_ceiling() -> None:
    assert _route(media_concurrency=MEDIA_CHUNK_CONCURRENCY_MAX).media_concurrency == (
        MEDIA_CHUNK_CONCURRENCY_MAX
    )
    assert _route().media_concurrency == 0
    for value in (MEDIA_CHUNK_CONCURRENCY_MAX + 1, -1, True, 1.5, "8"):
        with pytest.raises(ValueError, match=f"0 to {MEDIA_CHUNK_CONCURRENCY_MAX}"):
            _route(media_concurrency=value)


def test_revision_pins_the_deployment_but_output_identity_is_location_free() -> None:
    """A moved endpoint is a new deployment (clients must re-plan) but the SAME output identity
    (its transcripts still replay); a different model hash is a different identity."""
    base = _route()
    moved = _route(url="https://other:9000")
    other_model = _route(model_hash="d" * 64)
    assert moved.revision != base.revision
    assert moved.output_equivalence_id == base.output_equivalence_id
    assert other_model.output_equivalence_id != base.output_equivalence_id
    assert other_model.revision != base.revision
    # Deterministic across instances: the identity is configuration, not process state.
    assert _route().revision == base.revision
    assert len(base.revision) == 64 and len(base.output_equivalence_id) == 64


def test_capability_matches_the_in_process_arm_shape_and_passes_the_client_validator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _route(concurrency=2)
    capability = route.capability()
    assert capability == {
        "v": FLIGHT_WIRE_VERSION,
        "backend": TRANSCRIPTION_PROXY_BACKEND,
        "revision": route.revision,
        "model": "openai/whisper-large-v3",
        "model_hash": _HASH,
        "decoder_contract_version": planning.WHISPER_DECODER_CONTRACT_VERSION,
        "output_equivalence_id": route.output_equivalence_id,
        "output_equivalence_ids": [route.output_equivalence_id],
        "max_inflight_transcriptions": 2,
    }
    # The client's remote runtime validates every field it depends on; feed it this payload
    # verbatim (standing in for the Flight action) and check it plans a remote transcription.
    import chowder._native as native

    monkeypatch.setattr(
        native, "remote_whisper_capability", lambda _endpoint, _token: json.dumps(capability)
    )
    state = planning.RemoteWhisperRuntimeState("grpc://server", None)
    plan = state.resolve("read_audio")
    assert plan.remote_revision == route.revision
    assert plan.model_hash == _HASH
    assert plan.execution.output_equivalence_id == route.output_equivalence_id
    assert state.cache_candidate_identities(plan) == (route.output_equivalence_id,)
    assert state.media_window == 2
    assert state.status()["backend"] == f"remote_{TRANSCRIPTION_PROXY_BACKEND}"
