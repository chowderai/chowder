"""The context-local Event-shaped view of the native query token, and its Python safe points.

The native runtime binds the owning query's token into ``_CANCEL_TOKEN`` at the top of each
pipeline worker thread and around each Python-source poll, so producers and stages poll one
authority through :func:`is_cancelled`. The Rust core reaches the bind/reset/lookup functions by
name; those names are catalogued in ``src/python_bridge/callbacks.rs``. Mechanism and safe points:
``src/query_cancel.rs``.
"""

from __future__ import annotations

import queue as _queue
from collections.abc import Callable
from contextvars import ContextVar, Token
from typing import Any, Protocol

from chowder._native import (
    _QUERY_CANCEL_POLL_S,
    QueryCancelledError,
    _capture_current_cancel_token,
    _SourceStopToken,
)

CANCEL_POLL_S: float = _QUERY_CANCEL_POLL_S
"""Poll interval for cancelable waits, shared with the native signal poll. A wait parked on a full
queue or an idle channel rechecks the token this often; when items flow it returns immediately."""


class CancelToken(Protocol):
    """Anything Event-shaped: a ``threading.Event``, a native query token, a flume run token."""

    def is_set(self) -> bool: ...


class StopToken(CancelToken, Protocol):
    """A one-way local stop broadcast; setting it never cancels its parent."""

    def set(self) -> None: ...


_CANCEL_TOKEN: ContextVar[CancelToken | None] = ContextVar("chowder_cancel_token", default=None)


def bind_cancel_token(token: CancelToken | None) -> Token[CancelToken | None]:
    """Bind ``token`` as the current context's cancel signal."""
    return _CANCEL_TOKEN.set(token)


def reset_cancel_token(token: Token[CancelToken | None]) -> None:
    """Restore the state returned by :func:`bind_cancel_token`.

    Query execution uses this scoped form around each Python-source poll. Pipeline worker threads
    keep their run token bound for the thread's lifetime and ignore the returned token.
    """
    _CANCEL_TOKEN.reset(token)


def current_cancel_token() -> CancelToken | None:
    """The token bound in this context, if any; a pipeline run inherits its SQL/Flight owner."""
    return _CANCEL_TOKEN.get()


def capture_source_stop() -> _SourceStopToken:
    """Retain the existing cancellation scope as a native child, once per source group."""
    parent = _CANCEL_TOKEN.get()
    if parent is None:
        parent = _capture_current_cancel_token()
    return _SourceStopToken(parent)


def is_cancelled() -> bool:
    """``True`` once the current run has been cancelled; ``False`` when no token is bound."""
    token = _CANCEL_TOKEN.get()
    return token is not None and token.is_set()


def _never_cancelled() -> bool:
    return False


def capture_cancel_check() -> Callable[[], bool]:
    """Capture the current token as a thread-independent predicate.

    Foreign runtimes (whisper.cpp, artifact providers) invoke callbacks from threads that did not
    inherit Python's ``ContextVar``; the token's bound ``is_set`` carries the same per-query
    identity across that boundary. Native model pins run inside the Rust query scope rather than
    the ``ContextVar``, so that scope is consulted when nothing is bound here.
    """
    token: CancelToken | None = _CANCEL_TOKEN.get()
    if token is None:
        token = _capture_current_cancel_token()
    return token.is_set if token is not None else _never_cancelled


def raise_if_cancelled(cancel_check: Callable[[], bool] | None = None) -> None:
    """Raise :class:`QueryCancelledError` at a Python safe point; a no-op outside a query.

    Pass a predicate from :func:`capture_cancel_check` when the check runs on a thread without the
    originating Python context.
    """
    cancelled = cancel_check() if cancel_check is not None else is_cancelled()
    if cancelled:
        raise QueryCancelledError("query cancelled")


def put_cancelable(q: Any, item: Any, cancel: CancelToken, *, poll: float = CANCEL_POLL_S) -> bool:
    """Enqueue ``item``, rechecking ``cancel`` every ``poll`` seconds while the queue is full.

    Returns ``True`` if enqueued, ``False`` if ``cancel`` fired first; the item is then dropped,
    because the run is tearing down and downstream stops on the same token.
    """
    while not cancel.is_set():
        try:
            q.put(item, timeout=poll)
            return True
        except _queue.Full:
            continue
    return False
