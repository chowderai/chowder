"""Reduce page results into document envelopes, grouped by parent and ordered by sequence.

Missing pages become flagged placeholders. Stream-end flushes and budget-truncated
inputs produce incomplete envelopes, which must never enter the complete-result cache.
The lossless character invariant is derived by summing each page's counters:
``n_chars_in_page == n_chars_assigned + n_chars_unassigned``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, ClassVar

from chowder._native import run_native_stage
from chowder.pdf.types import DocumentEnvelope, PageResult
from chowder.pipeline import ErrorEnvelope, Stage, WorkUnit

ReducerInput = WorkUnit[PageResult] | ErrorEnvelope[Any]
ReducerOutput = WorkUnit[DocumentEnvelope] | ErrorEnvelope[Any]


# Native ReducerStage uses a bounded FIFO for recently completed document IDs,
# so duplicate-suppression memory stays bounded instead of growing with the corpus.
# src/pdf/parse/stages.rs reads CHOWDER_REDUCER_DEDUP_WINDOW through env_usize
# (default 8192); IDs older than the window are deliberately no longer remembered.


class ReducerStage(Stage[ReducerInput, ReducerOutput]):
    """Reduce ``WorkUnit[PageResult]`` (one per page) into
    ``WorkUnit[DocumentEnvelope]`` (one per parent/shard emission unit).

    See module docstring for the buffering / sort / flush semantics.
    """

    __native_stage__: ClassVar[str] = "reduce"
    """The stage runs in Rust (``src/pdf/parse/stages.rs``) — the first to use the
    streaming contract (``run_item`` + ``finish``), because a reducer buffers by parent
    and flushes at stream end.
    ``run()`` below is a thin delegation to it — there is no second implementation."""

    def run(self, stream: Iterable[ReducerInput]) -> Iterator[ReducerOutput]:
        """Fold per-page ``PageResult``s into one ``DocumentEnvelope`` per parent/shard emission
        unit,
        implemented in ``src/pdf/parse/stages.rs``. Unresolved sequences within a completed unit
        receive flagged placeholders. Complete unfiltered source scans preserve page-count
        equality; budget truncation or stopping can emit fewer source pages."""
        return iter(run_native_stage(self, stream))
