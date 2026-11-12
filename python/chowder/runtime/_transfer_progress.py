"""Provider-neutral, forward-only byte transfer progress."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping

from chowder._cancel import QueryCancelledError
from chowder._progress import download_total


class TransferProgress:
    """Count provider updates without double-counting retries that rewind and replay bytes."""

    def __init__(
        self,
        *,
        total: int | None = None,
        initial: int | float = 0,
        advance: Callable[[int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        position = float(initial)
        if not math.isfinite(position) or position < 0:
            raise ValueError(
                f"artifact transfer initial position must be finite and non-negative: {initial!r}"
            )
        self.total = download_total(total)
        self.n: int | float = initial
        self._advance = advance
        self._cancel_check = cancel_check
        self._high_water = position
        self._reported = math.floor(position)
        self._closed = False
        self._lock = threading.Lock()
        self._raise_if_cancelled()
        if self._reported > 0 and advance is not None:
            advance(self._reported)

    def _raise_if_cancelled(self) -> None:
        if self._cancel_check is not None and self._cancel_check():
            raise QueryCancelledError("query cancelled during artifact download")

    def update(self, amount: int | float | None = 1) -> int | float:
        self._raise_if_cancelled()
        increment = float(1 if amount is None else amount)
        if not math.isfinite(increment):
            raise ValueError(f"artifact transfer update must be finite: {amount!r}")
        with self._lock:
            if self._closed:
                return self.n
            self.n += increment
            self._high_water = max(self._high_water, float(self.n))
            reportable = math.floor(self._high_water)
            forward = max(0, reportable - self._reported)
            self._reported += forward
            position = self.n
        if forward and self._advance is not None:
            self._advance(forward)
        self._raise_if_cancelled()
        return position

    # Providers that drive this counter as a tqdm bar also send display-only updates: Hugging Face
    # Hub 2.x's Xet download reporter sets a speed postfix after every update. Chowder's progress
    # renderer derives rate and labels from forwarded bytes, so provider display text is dropped.

    def set_postfix_str(self, s: str = "", refresh: bool = True) -> None:
        del s, refresh

    def set_postfix(
        self,
        ordered_dict: Mapping[str, object] | None = None,
        refresh: bool = True,
        **kwargs: object,
    ) -> None:
        del ordered_dict, refresh, kwargs

    def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
        del desc, refresh

    def refresh(self) -> None:
        return None

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            # Xet reports fractional byte deltas. Updates forward only whole cumulative bytes;
            # closing flushes the final fractional remainder once instead of truncating each delta.
            reportable = max(self._reported, round(self._high_water))
            forward = reportable - self._reported
            self._reported = reportable
        if forward and self._advance is not None:
            self._advance(forward)
