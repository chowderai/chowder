"""Internal query-cancellation subsystem: the one Python import point for cancellation.

The native ``QueryCancellation`` token (``src/query_cancel.rs``) is the single
authority. This package is its Python half: the context-local token view and safe-point checks in
:mod:`chowder._cancel._token`, plus the native exception, token class, marker literals, and poll
cadence re-exported under one roof. The Rust core imports the package by name
(``src/python_bridge/callbacks.rs``). Public API is ``Engine.interrupt()``,
``chowder.interrupt()``, and ``chowder.QueryCancelledError``; nothing here carries a compatibility
guarantee.
"""

from __future__ import annotations

from chowder._cancel._token import (
    CANCEL_POLL_S,
    StopToken,
    bind_cancel_token,
    capture_cancel_check,
    capture_source_stop,
    current_cancel_token,
    is_cancelled,
    put_cancelable,
    raise_if_cancelled,
    reset_cancel_token,
)
from chowder._native import (
    _QUERY_CANCELLED_MARKER,
    _QUERY_INTERRUPTED_MARKER,
    QueryCancelledError,
    _QueryCancelToken,
)

# Native names are private in `chowder._native`; this package is their non-underscore home.
QUERY_CANCELLED_MARKER: str = _QUERY_CANCELLED_MARKER
QUERY_INTERRUPTED_MARKER: str = _QUERY_INTERRUPTED_MARKER
QueryCancelToken = _QueryCancelToken

__all__ = [
    "CANCEL_POLL_S",
    "QUERY_CANCELLED_MARKER",
    "QUERY_INTERRUPTED_MARKER",
    "QueryCancelToken",
    "QueryCancelledError",
    "StopToken",
    "bind_cancel_token",
    "capture_cancel_check",
    "capture_source_stop",
    "current_cancel_token",
    "is_cancelled",
    "put_cancelable",
    "raise_if_cancelled",
    "reset_cancel_token",
]
