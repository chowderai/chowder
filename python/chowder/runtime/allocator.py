"""Process-wide glibc arena cap for the multithreaded parse pipeline.

Apply once before engine threads start: the cap affects arenas not yet created.
Eight arenas reduced measured peak RSS from 12.2 GB to 7.1 GB with little runtime cost;
four saved more memory but slowed parsing. This is a no-op off Linux/glibc, when
``MALLOC_ARENA_MAX`` is explicitly set, or when ``CHOWDER_MALLOC_ARENAS=0``.
"""

from __future__ import annotations

import logging
import os
import platform

from chowder._config import env_int

_log = logging.getLogger(__name__)

ENV = "CHOWDER_MALLOC_ARENAS"
DEFAULT_ARENAS = 8
# glibc mallopt parameter ID for M_ARENA_MAX, not the requested arena count.
_M_ARENA_MAX = -8

_applied: int | None = None
_decided = False


def limit_malloc_arenas() -> int | None:
    """Cap glibc's malloc arena count once per process; return the cap applied, or ``None``."""
    global _applied, _decided
    if _decided:
        return _applied
    _decided = True
    if platform.system() != "Linux" or "MALLOC_ARENA_MAX" in os.environ:
        return None
    arenas = env_int(ENV, DEFAULT_ARENAS, minimum=0)
    if arenas == 0:
        return None
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        ok = libc.mallopt(_M_ARENA_MAX, arenas)
    except (OSError, AttributeError):
        # Not glibc (musl has no mallopt): nothing to cap.
        return None
    if ok != 1:
        _log.debug("mallopt(M_ARENA_MAX, %d) was refused", arenas)
        return None
    _applied = arenas
    return arenas
