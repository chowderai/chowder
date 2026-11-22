"""Engine-owned S3 lookup policy; never sent to a compute server."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_log = logging.getLogger(__name__)
_CONTEXT: ContextVar[tuple[S3Access, str] | None] = ContextVar("chowder_s3_access", default=None)


class S3Access:
    """Bound negative lookups to one minute, without retaining resolved credentials.

    Environment/profile changes invalidate the negative result immediately. A login that
    refreshes an existing SSO cache is noticed within a minute; failures are never cached.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._missing_until = 0.0
        self._missing_key: str | None = None
        self._logged: set[tuple[str, str]] = set()

    @contextmanager
    def scope(self, reader: str) -> Iterator[None]:
        token = _CONTEXT.set((self, reader))
        try:
            yield
        finally:
            _CONTEXT.reset(token)

    def credentials(self, lookup: Callable[[], dict[str, str] | None]) -> dict[str, str] | None:
        settings: list[object] = []
        settings.extend(sorted((k, v) for k, v in os.environ.items() if k.startswith("AWS_")))
        for variable, default in [
            ("AWS_CONFIG_FILE", "~/.aws/config"),
            ("AWS_SHARED_CREDENTIALS_FILE", "~/.aws/credentials"),
        ]:
            path = Path(os.environ.get(variable, default)).expanduser()
            try:
                stat = path.stat()
                settings.append((str(path), stat.st_mtime_ns, stat.st_size, stat.st_ino))
            except FileNotFoundError:
                settings.append((str(path), None))
        key = hashlib.sha256(repr(settings).encode()).hexdigest()
        with self._lock:
            if key == self._missing_key and time.monotonic() < self._missing_until:
                return None
            result = lookup()
            if result is None:
                self._missing_key = key
                self._missing_until = time.monotonic() + 60
            else:
                self._missing_key = None
                self._missing_until = 0
            return result

    def note(self, bucket: str, mode: str) -> None:
        with self._lock:
            if (bucket, mode) in self._logged:
                return
            self._logged.add((bucket, mode))
        if mode == "forced":
            _log.info("AWS_SKIP_SIGNATURE=true; reading %s anonymously", bucket)
        else:
            _log.info("No AWS credentials found; reading %s anonymously", bucket)


def current() -> tuple[S3Access, str] | None:
    return _CONTEXT.get()
