"""Whisper model resolution: the release catalog's managed default, or a caller's local file."""

from __future__ import annotations

from pathlib import Path

from chowder.runtime.artifact_identity import local_artifact_path
from chowder.runtime.artifact_progress import current_artifact_progress
from chowder.runtime.artifact_reference import LocalArtifactReference, ResolvedArtifact
from chowder.runtime.release_catalog import resolve_release_resource

# The package and end-to-end CI intentionally share one exact English-only artifact, the release
# catalog's, so a clean install, CI, cache provenance, and runtime identity cannot drift onto
# different Whisper bytes. Its target id is also the managed default's model spec.
WHISPER_DEFAULT_TARGET = "model.transcription.whisper-tiny-en"
WHISPER_DEFAULT_MODEL_SPEC = WHISPER_DEFAULT_TARGET


def resolve_default_whisper_resource(*, token: str | bool | None = None) -> ResolvedArtifact:
    """Resolve Chowder's English-only managed transcription default from the release catalog."""

    return resolve_release_resource(
        WHISPER_DEFAULT_TARGET,
        progress=current_artifact_progress(report_verification=False),
        hf_token=token,
    )


def resolve_whisper_resource(path: str) -> ResolvedArtifact:
    """Resolve a caller-supplied local Whisper model file.

    Only absolute, ``./``, ``../`` and ``~`` spellings are accepted, so resolution never varies with
    the process working directory and never reaches the network. A missing file fails locally.
    """

    local = local_artifact_path(path, label="Whisper model file")
    if local is None:
        raise ValueError(
            f"Whisper model {path!r} must be a local ggml file path (absolute, ./, ../ or ~); "
            "omit it to use Chowder's managed default"
        )
    return ResolvedArtifact(local, LocalArtifactReference.from_path(path))


def resolve_default_whisper_model(*, token: str | bool | None = None) -> Path:
    return resolve_default_whisper_resource(token=token).path


def resolve_whisper_model(path: str) -> Path:
    return resolve_whisper_resource(path).path


__all__ = [
    "WHISPER_DEFAULT_MODEL_SPEC",
    "WHISPER_DEFAULT_TARGET",
    "resolve_default_whisper_model",
    "resolve_whisper_model",
]
