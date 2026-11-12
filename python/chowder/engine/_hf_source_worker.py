"""HF source discovery in an owned process; file bytes stay in native Source I/O."""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from typing import Any

from chowder.engine._backends import (
    _hf_etag,
    _hf_list_files,
    _hf_source_url,
    _hf_version,
    _ResolvedHfFile,
)
from chowder.runtime._isolated_worker import worker_main
from chowder.runtime.artifact_source._hf_bucket import (
    _HF_HTTP_RETRY_DELAYS_S,
    _hub_transient_errors,
)


def _sdk_retried(error: BaseException) -> bool:
    """Whether the failed request already ran under the SDK's own retry policy.

    Every SDK retry (``http_backoff``, ``http_stream_backoff``) re-raises its final error from
    its shared backoff loop, so that loop's frames are on the traceback.
    """
    # Documented public API; the package does not re-export it for type checkers.
    from huggingface_hub.utils import http_backoff  # type: ignore[attr-defined]

    module = http_backoff.__code__.co_filename
    return any(
        frame.f_code.co_filename == module and "backoff" in frame.f_code.co_name
        for frame, _ in traceback.walk_tb(error.__traceback__)
    )


def _list_files(fs: Any, glob: str, exts: frozenset[str]) -> list[tuple[str, dict[str, Any]]]:
    """List with the Hub's transient schedule where the SDK has none.

    Under hub 1.x, ``paginate`` sends the first listing page with a plain session request and only
    later pages through ``http_backoff``, so one connect timeout on the first (often only) page
    would fail the query; hub 2.x sends every page through ``http_backoff``, so this retry then
    stands aside (``_sdk_retried``). Listing is read-only; retry transport failures of requests
    the SDK did not already retry, never HTTP statuses the SDK owns. Restarting after a later page
    exhausted ``http_backoff`` would repeat that budget for every retry here.

    ``HfFileSystem`` fills its directory cache as pages arrive, and fsspec reuses the instance.
    Clear it before every retry so an attempt never returns a partial listing as a complete one;
    this worker is fresh per query.
    """
    for delay in (*_HF_HTTP_RETRY_DELAYS_S, None):
        try:
            return _hf_list_files(fs, glob, exts)
        except _hub_transient_errors() as error:
            if delay is None or _sdk_retried(error):
                raise
            fs.invalidate_cache()
            time.sleep(delay)
    raise AssertionError("unreachable")


def resolve(
    request: tuple[str, frozenset[str], int | None], _emit: Callable[[object], None]
) -> tuple[list[_ResolvedHfFile], bool]:
    from huggingface_hub import HfFileSystem

    glob, exts, max_bytes = request
    fs = HfFileSystem()
    revisions: dict[str, str] = {}
    files: list[_ResolvedHfFile] = []
    for path, info in _list_files(fs, glob, exts):
        size = int(info.get("size") or 0)
        # Preserve the caller's oversize warning without resolving skipped objects.
        url = (
            None
            if max_bytes is not None and size > max_bytes
            else _hf_source_url(fs, path, revisions)
        )
        files.append(
            {
                "path": path,
                "url": url,
                "size": size,
                "etag": _hf_etag(info),
                "cache_version": _hf_version(info),
            }
        )
    return files, not revisions


if __name__ == "__main__":
    worker_main(resolve)
