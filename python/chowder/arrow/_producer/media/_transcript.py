"""Whisper plan pinning and lazy native model preparation."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from chowder._progress import ProgressSink, preload_once

if TYPE_CHECKING:
    from chowder.whisper.planning import (
        WhisperLaunchPlan,
    )

# Assign whisper segments to the window containing their start timestamp.
# Run transcription only when projected; see python/chowder/arrow/audio_schema.py.


@dataclass(frozen=True, slots=True)
class _Whisper:
    """Native model preparation; transcription itself belongs to NativeMediaSession.

    Tests replace both residency and preload together so substituting transcription never
    accidentally loads real model weights during preparation.
    """

    resident: Callable[[str], bool]
    preload: Callable[[str, str], None]


class _WhisperPlanPin:
    """One scan's lazy, immutable plan pin.

    Local runtime plans are already Engine-stable. A remote pin deliberately fetches a fresh
    capability on its first real audio stream, then holds that revision for every file in this
    scan. This avoids both one capability per file and an Engine-lifetime stale deployment.
    """

    def __init__(self, runtime: Any, operation: str) -> None:
        self.runtime = runtime
        self.operation = operation
        self._lock = threading.Lock()
        self._plan: Any = None

    def resolve(self) -> Any:
        with self._lock:
            if self._plan is None:
                fresh = getattr(self.runtime, "resolve_fresh", None)
                self._plan = (
                    fresh(self.operation)
                    if fresh is not None
                    else self.runtime.resolve(self.operation)
                )
            return self._plan

    def refresh_after_stale(self, error: BaseException) -> Any | None:
        refresh = getattr(self.runtime, "refresh_after_stale", None)
        if refresh is None:
            return None
        with self._lock:
            if self._plan is None:
                return None
            replacement = refresh(self._plan, error)
            if replacement is not None:
                self._plan = replacement
            return replacement

    def cache_output_identity(self, plan: Any) -> str | None:
        resolver = getattr(self.runtime, "cache_output_identity", None)
        value = resolver(plan) if resolver is not None else self.runtime.output_identity(plan)
        return cast("str | None", value)

    def cache_request_identity(self) -> str | None:
        resolver = getattr(self.runtime, "cache_request_identity", None)
        return resolver() if resolver is not None else None

    def effective_media_window(self) -> int:
        with self._lock:
            plan = self._plan
        if plan is not None and getattr(plan, "remote_revision", None) is not None:
            return int(plan.scheduling.media_window)
        return int(self.runtime.effective_media_window(self.operation))


def _require_whisper() -> _Whisper:
    """The Rust whisper binding, or a clear error if chowder was built without the ``audio``
    feature (`--no-default-features`) — the functions aren't registered then."""
    try:
        from chowder._native import preload_whisper_model, whisper_model_resident
    except ImportError as exc:
        from chowder.whisper.planning import WHISPER_AUDIO_FEATURE_ERROR

        raise ModuleNotFoundError(WHISPER_AUDIO_FEATURE_ERROR) from exc
    return _Whisper(
        resident=whisper_model_resident,
        preload=preload_whisper_model,
    )


def _preload_whisper(
    whisper: _Whisper,
    plan: object,
    progress: ProgressSink | None,
) -> str:
    """Hoist whisper's model load out of the first ``transcribe`` call, and announce it.

    It is the same load either way — ``transcribe`` would do it on first use, off the same process
    cache. Taking it here gives the cost a NAME: a ggml file is 100 MB–GB, and ggml's first Metal
    init is on top of that (7.6 s measured for ``base.en`` on an M-series Mac). Buried inside a
    transcription, all of that just looked like a slow transcription.

    LOCAL arm only: with the whisper compute offloaded to a Flight endpoint there is no local model
    to load, and the caller skips this entirely. Return the validated native payload so
    transcription can reuse it without serializing the plan again."""
    local_plan = _local_whisper_plan(plan)
    launch_plan = local_plan.native_json
    preload_once(
        progress,
        label=local_plan.artifact_reference,
        lock_key=("whisper", local_plan.resident.fingerprint),
        route=str(local_plan.operation),
        resident=lambda: whisper.resident(launch_plan),
        load=lambda: whisper.preload(local_plan.model_path, launch_plan),
    )
    return launch_plan


def _local_whisper_plan(plan: object) -> WhisperLaunchPlan:
    """Narrow to the frozen plan required by every local whisper.cpp operation."""

    from chowder.whisper.planning import _require_local_plan

    return _require_local_plan(plan)


def _whisper_language() -> str | None:
    """The forced transcription language from ``CHOWDER_WHISPER_LANG`` (ISO code), or ``None`` to
    let
    whisper auto-detect."""
    return os.environ.get("CHOWDER_WHISPER_LANG") or None


_PLACEHOLDER_FRAME_ERROR = "decode: no decodable frame at this grid point"
"""``metadata.error`` for a video window emitted without a frame."""
