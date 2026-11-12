"""Bounded concurrency shared by adapters with independent object operations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from itertools import islice
from pathlib import Path
from threading import Event

from chowder.runtime.artifact_source._protocol import CancelCheck

_MAX_DOWNLOAD_WORKERS = 4
type DownloadOperation = Callable[[str, Path, CancelCheck | None], None]


def download_many_parallel(
    files: Sequence[tuple[str, Path]],
    operation: DownloadOperation,
    cancel_check: CancelCheck | None,
) -> None:
    """Replenish a bounded transfer window and join active work before returning."""
    if not files:
        return
    if len(files) == 1:
        path, destination = files[0]
        operation(path, destination, cancel_check)
        return

    workers = min(_MAX_DOWNLOAD_WORKERS, len(files))
    stop = Event()

    def cancelled() -> bool:
        return stop.is_set() or (cancel_check is not None and cancel_check())

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="chowder-artifact")
    remaining = iter(files)
    pending: set[Future[None]] = set()
    try:
        while True:
            for path, destination in islice(remaining, workers - len(pending)):
                pending.add(pool.submit(operation, path, destination, cancelled))
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
    finally:
        # Operations own paths in the caller's temporary directory. Join active callbacks before
        # that directory can be removed.
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
