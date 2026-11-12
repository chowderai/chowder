"""Stage base for bounded concurrent mapping with optional submission-order output.

ErrorEnvelopes drain pending futures before passing through. Ordered output can stall
behind a slow head item; consumers that re-sequence results may set ``_ordered=False``.
Subclasses provide thread-safe ``_process_one``, ``_concurrency`` and optionally a thread
name. Return ErrorEnvelope for row-local failures; raise for cancellation or systemic
failures.
"""

from __future__ import annotations

import threading
from abc import abstractmethod
from collections.abc import Iterable, Iterator
from typing import ClassVar

from chowder._native import WorkerSlots, run_native_stage
from chowder.pipeline.stage import Stage

_shared_slots: dict[str, WorkerSlots] = {}
_shared_slots_lock = threading.Lock()


def shared_worker_slots(budget: str, capacity: int) -> WorkerSlots:
    """The process-wide long-lived worker budget named ``budget``, for ``_persistent_slots``.

    Every stage and run that names the same budget draws on one pool, so together they never
    retain more workers than ``capacity``. A budget describes one process-wide resource (such as
    one device's memory), so callers that size it differently share the smallest size: a plan made
    with less headroom lowers it, and a larger one never raises it.
    """
    with _shared_slots_lock:
        slots = _shared_slots.get(budget)
        if slots is None:
            slots = _shared_slots[budget] = WorkerSlots(capacity)
        else:
            slots.shrink_to(capacity)
        return slots


class ConcurrentMapStage[T_in, T_out](Stage[T_in, T_out]):
    """Stage mapping each item through ``_process_one`` with up to
    ``_concurrency`` calls in flight, in submission order by default (``_ordered=False`` uses
    completion order). See module docstring.

    Contract: both ``T_in`` and ``T_out`` include ``ErrorEnvelope`` (the
    passthrough type) — every concrete subclass's input/output unions do.
    """

    _concurrency: int = 1
    """Max per-item calls in flight. ``<= 1`` runs serially (no pool).
    Subclasses set this, usually ``self._concurrency = self._config.concurrency``
    in ``__init__``."""

    _persistent_slots: WorkerSlots | None = None
    """The shared budget of workers that stay alive between calls; ``None`` keeps all
    ``_concurrency`` of them. A worker stays alive only while it holds a slot, and every run of
    every stage holding the same ``WorkerSlots`` shares it, so concurrent runs are bounded
    together. Calls that find no free slot run on one-shot threads. Set it (usually from
    ``shared_worker_slots``) when a call retains costly per-thread native state, such as ONNX
    Runtime's per-thread CUDA context for every session it ran."""

    _thread_name: ClassVar[str] = "ConcurrentMapStage"
    """Native dispatch worker thread name — override per subclass for
    readable thread names in profiles/logs."""

    _ordered: ClassVar[bool] = True
    """Yield in submission order (the default) or, when ``False``, in completion order.
    Only a stage whose consumer does not depend on stream order may opt out; an
    ``ErrorEnvelope`` still drains the window before it is yielded either way."""

    @abstractmethod
    def _process_one(self, item: T_in) -> T_out:
        """Transform one item. Return row-local failures as ``ErrorEnvelope`` and pass an
        incoming envelope through unchanged. Systemic failures and cancellation propagate."""
        ...

    __native_stage__: ClassVar[str] = "concurrent_map"

    def run(self, stream: Iterable[T_in]) -> Iterator[T_out]:
        """Map each item with up to ``_concurrency`` calls in flight — implemented in
        ``src/pipeline_rt.rs``.

        The DISPATCH is the part in Rust: bounded in-flight submission, yielding in submission
        order (completion order when ``_ordered`` is ``False``), and draining before an
        ``ErrorEnvelope`` so it keeps its stream position.
        ``_process_one`` stays the subclass's Python transformation, and the
        dispatcher was never the thing that knew about models.

        Concurrent calls run on at most ``_concurrency`` long-lived worker threads owned by this
        run when persistent slots are available; exhausted slots use one-shot threads.
        Each call runs inside a copy of the caller's ``contextvars`` context taken when it is
        submitted, so a ``_process_one`` polling ``is_cancelled()`` sees the cancellation token.
        Serial calls share the caller's context. Every wait for a pending call releases the GIL."""
        return iter(run_native_stage(self, stream))
