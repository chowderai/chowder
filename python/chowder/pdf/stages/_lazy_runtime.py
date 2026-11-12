"""Single-flight, failure-latched initialization for conditional PDF model resources."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import cast

from chowder.pdf.model_download import ModelArtifactError

_UNSET = object()


class LazyRuntime[T]:
    """Resolve one conditional resource once and latch failure for this stage graph.

    A graph-level latch prevents every page in one failed query from retrying the same download.
    The producer identifies a failed graph through :attr:`failed` and replaces it before a later
    query, so a transient network or newly supplied credential can recover without a restart.
    """

    def __init__(self, label: str) -> None:
        self._label = label
        self._lock = threading.Lock()
        self._value: T | object = _UNSET
        self._failure: str | None = None

    @property
    def failed(self) -> bool:
        return self._failure is not None

    def get(self, loader: Callable[[], T]) -> T:
        if self._value is not _UNSET:
            return cast("T", self._value)
        if self._failure is not None:
            raise ModelArtifactError(self._failure)
        with self._lock:
            if self._value is not _UNSET:
                return cast("T", self._value)
            if self._failure is not None:
                raise ModelArtifactError(self._failure)
            try:
                value = loader()
            except Exception as error:
                # Latch the message, not the exception: every raise of one stored instance would
                # extend its traceback, keeping each failing caller's frames (and the page carriers
                # they hold) alive for the life of the stage graph.
                self._failure = (
                    f"failed to initialize {self._label}: {type(error).__name__}: {error}"
                )
                raise ModelArtifactError(self._failure) from error
            self._value = value
            return value
