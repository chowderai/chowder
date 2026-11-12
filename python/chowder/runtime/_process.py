"""Small shared lifecycle helpers for owned subprocesses."""

from __future__ import annotations

import contextlib
import subprocess
from typing import Any


def stop_process(process: subprocess.Popen[Any], *, timeout: float = 2.0) -> bool:
    """Terminate and reap ``process``, escalating to kill after ``timeout`` seconds.

    Returns ``True`` when graceful termination completed within the bound and ``False`` when a
    kill was required. Callers own the process and must not use it after this function returns.
    """

    # ``communicate`` tries to flush stdin before waiting. Close and detach the request pipe first
    # so teardown after a failed write cannot raise another BrokenPipeError and mask the original
    # failure. Restore the closed wrapper before returning so Popen retains its normal public state.
    stdin = process.stdin
    if stdin is not None:
        with contextlib.suppress(BrokenPipeError, OSError, ValueError):
            stdin.close()
        process.stdin = None

    if process.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
    graceful = True
    try:
        # Drain captured output while waiting. A child may flush diagnostics from a SIGTERM handler;
        # using ``wait`` alone can fill the pipe and force an otherwise graceful exit to time out.
        process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        graceful = False
    finally:
        # ``communicate`` normally closes owned pipes. Keep teardown idempotent for injected/fake
        # processes and suppress close-time BrokenPipe/OSError so cleanup never masks the exception
        # that caused the caller to stop the worker.
        for stream in (stdin, process.stdout, process.stderr):
            if stream is not None and not stream.closed:
                with contextlib.suppress(OSError, ValueError):
                    stream.close()
        process.stdin = stdin
    return graceful


__all__ = ["stop_process"]
