"""Engine-owned S3 lookup policy; never sent to a compute server."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_log = logging.getLogger(__name__)
_CONTEXT: ContextVar[tuple[S3Access, str] | None] = ContextVar("chowder_s3_access", default=None)


class S3Access:
    """Reuse missing credentials within one query, never across queries or after failures."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._missing: OrderedDict[tuple[int, str], dict[str, str] | None] = OrderedDict()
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
        execution = _execution_id()
        key = (
            (execution, hashlib.sha256(repr(settings).encode()).hexdigest())
            if execution is not None
            else None
        )
        if key is not None:
            with self._lock:
                if key in self._missing:
                    result = self._missing[key]
                    self._missing.move_to_end(key)
                    return None if result is None else dict(result)
        # Network/provider work must never hold the engine-wide bookkeeping lock.
        result = lookup()
        if key is not None:
            with self._lock:
                if result is None or result.get("chowder_s3_anonymous") == "fallback":
                    self._missing[key] = None if result is None else dict(result)
                    if len(self._missing) > 128:
                        self._missing.popitem(last=False)
                else:
                    self._missing.pop(key, None)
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


def _execution_id() -> int | None:
    from chowder._cancel import current_cancel_token
    from chowder._native import current_execution_id

    execution = getattr(current_cancel_token(), "progress_id", None)
    return execution if isinstance(execution, int) else current_execution_id()
