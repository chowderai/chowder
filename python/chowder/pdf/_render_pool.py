"""A pool of render processes, so page rasterization leaves the process-wide pdfium lock.

pdfium is single-threaded per process: every pdfium call in this process serializes on one lock,
and after the rest of the parse pipeline was trimmed, rendering was 78% of the time that lock was
held (39s of a 552-page corpus's 50s; a single vector-heavy page can take 400 ms). Rendering is a
pure function of ``(pdf_bytes, scale)``, so it can run in other processes, each with its own
pdfium: ``RenderPool`` keeps ``CHOWDER_RENDER_WORKERS`` worker processes alive for the life of this
process and hands each render to an idle one. The output is byte-identical to an in-process render
(the workers call the same native ``pdfium_render_page``).

The workers are plain ``subprocess`` children running ``python -c`` — deliberately not
``multiprocessing``: its ``spawn`` start method re-imports the parent's ``__main__`` in every child,
so a user script that parses at top level would re-run its parse inside each worker. A worker here
imports only chowder, speaks length-prefixed pickles over its own stdin/stdout, and exits on EOF —
which the OS delivers when this process dies, including ``SIGKILL``. A worker observes EOF
after its current native render returns. Explicit pool shutdown wakes admission waiters and
reaps idle workers; borrowed workers are reaped by their owning render call on return.
``CHOWDER_RENDER_WORKERS=0`` renders in-process, and any pool failure falls back to in-process
rendering with one stderr note.
"""

from __future__ import annotations

import logging
import os
import pickle
import struct
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import IO, Any

_log = logging.getLogger(__name__)

_ENV = "CHOWDER_RENDER_WORKERS"
_planned_default_workers: int | None = None
_HEADER = struct.Struct("<QQ")
"""Frame header: pickled-object length, then raw-trailer length. The rendered RGB buffer travels
as the raw trailer, read straight into one ``bytearray`` — pickling it cost the parent three extra
copies of every page (bytes join, pickle load, PIL) under the GIL, 11% of a 552-page corpus run."""


def _default_workers() -> int:
    # Rendering is CPU-bound and the workers share the machine with the assembly workers and the
    # model threads; a quarter of the logical CPUs, capped at four, measured as the knee.
    if _planned_default_workers is not None:
        return _planned_default_workers
    count = os.cpu_count() or 4
    return max(1, min(4, count // 4))


def configure_default_workers(workers: int) -> None:
    """Install the hardware plan's default before the process pool is first used.

    ``CHOWDER_RENDER_WORKERS`` remains the operator override. A process has one stable hardware
    profile, so every production pipeline resolves the same default; direct rendering retains the
    CPU-derived default when no production pipeline has been built.
    """

    global _planned_default_workers
    with _pool_lock:
        if _pool is None:
            _planned_default_workers = max(0, workers)


def workers_configured() -> int:
    raw = os.environ.get(_ENV)
    if raw is None or raw.strip() == "":
        return _default_workers()
    try:
        return max(0, int(raw))
    except ValueError:
        _log.warning("%s=%r is not an integer; rendering in-process", _ENV, raw)
        return 0


def _send(stream: IO[bytes], obj: Any, raw: bytes | bytearray | None = None) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(_HEADER.pack(len(data), len(raw) if raw is not None else 0))
    stream.write(data)
    if raw:
        stream.write(raw)
    stream.flush()


def _read_exact(stream: IO[bytes], size: int) -> bytearray:
    buf = bytearray(size)
    view = memoryview(buf)
    got = 0
    while got < size:
        n = stream.readinto(view[got:])  # type: ignore[attr-defined]
        if not n:
            raise EOFError("render pipe closed")
        got += n
    return buf


def _recv(stream: IO[bytes]) -> tuple[Any, bytearray]:
    header = stream.read(_HEADER.size)
    if len(header) < _HEADER.size:
        raise EOFError("render pipe closed")
    size, raw_size = _HEADER.unpack(header)
    obj = pickle.loads(_read_exact(stream, size))
    return obj, _read_exact(stream, raw_size)


def _worker_entry() -> None:  # pragma: no cover - runs in the child
    """The child's whole life: read ``(pdf_bytes, scale)`` requests, answer, exit on EOF."""
    from chowder._native import pdfium_render_page
    from chowder.pdf._pdfium import libpdfium_path

    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    lib = libpdfium_path()
    while True:
        try:
            request, _ = _recv(stdin)
        except EOFError:
            return  # the parent is gone (or closed us): exit, never orphan
        pdf_bytes, scale = request
        try:
            width, height, rgb = pdfium_render_page(lib, pdf_bytes, scale)
            _send(stdout, (True, (width, height)), raw=rgb)
        except Exception as exc:
            _send(stdout, (False, f"{type(exc).__name__}: {exc}"))


class RenderPool:
    """``workers`` child processes; ``render`` blocks for an idle one."""

    def __init__(self, workers: int) -> None:
        self._idle: list[subprocess.Popen[bytes]] = []
        self._cv = threading.Condition()
        self._closed = False
        if workers <= 0:
            raise ValueError("render pool requires at least one worker")
        try:
            for _ in range(workers):
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        "from chowder.pdf._render_pool import _worker_entry; _worker_entry()",
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=None,  # the worker's diagnostics reach this process's stderr
                    close_fds=True,
                )
                self._idle.append(proc)
        except BaseException:
            self.close()
            raise

    def _borrow(self) -> subprocess.Popen[bytes]:
        with self._cv:
            while not self._idle and not self._closed:
                self._cv.wait()
            if self._closed:
                raise RuntimeError("render pool is closed")
            return self._idle.pop()

    def render(self, pdf_bytes: bytes, scale: float) -> tuple[int, int, bytes | bytearray]:
        proc = self._borrow()
        received = False
        try:
            assert proc.stdin is not None and proc.stdout is not None
            _send(proc.stdin, (pdf_bytes, scale))
            (ok, payload), rgb = _recv(proc.stdout)
            received = True
        except (EOFError, OSError) as exc:
            raise RuntimeError(f"render worker {proc.pid} exited: {exc}") from exc
        finally:
            if not received:
                # Partial framing cannot be reused, regardless of exception type.
                # Close admission before releasing the borrowed worker, and keep
                # ownership even if closing another idle worker itself fails.
                try:
                    self.close()
                finally:
                    self._release(proc)
            else:
                with self._cv:
                    closed = self._closed
                    if not closed:
                        self._idle.append(proc)
                        self._cv.notify()
                if closed:
                    self._release(proc)
        if not ok:
            raise RuntimeError(f"render worker: {payload}")
        width, height = payload
        return int(width), int(height), rgb

    def close(self) -> None:
        with self._cv:
            self._closed = True
            idle, self._idle = self._idle, []
            self._cv.notify_all()
        # Each borrowed worker remains owned by its render call until that call returns.
        for proc in idle:
            self._release(proc)

    @staticmethod
    def _release(proc: subprocess.Popen[bytes]) -> None:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        finally:
            if proc.stdout is not None:
                proc.stdout.close()


_pool: RenderPool | None = None
_pool_lock = threading.Lock()
_disabled = False


def shutdown_render_pool() -> None:
    """Retire the process pool after the shared runtime has joined its callers."""
    global _pool, _disabled
    with _pool_lock:
        _disabled = True
        pool, _pool = _pool, None
    if pool is not None:
        pool.close()


def _get_pool() -> RenderPool | None:
    global _pool, _disabled
    if _disabled:
        return None
    if _pool is not None:
        return _pool
    with _pool_lock:
        if _pool is None and not _disabled:
            workers = workers_configured()
            if workers <= 0:
                _disabled = True
                return None
            try:
                _pool = RenderPool(workers)
            except (OSError, ValueError) as exc:
                _disabled = True
                print(
                    f"chowder: render workers unavailable ({exc}); rendering in-process",
                    file=sys.stderr,
                )
                return None
    return _pool


def render_via_pool(
    pdf_bytes: bytes, scale: float, fallback: Callable[[], tuple[int, int, bytes]]
) -> tuple[int, int, bytes | bytearray]:
    """Render in a pool worker, or in-process via ``fallback`` when the pool is off or broken."""
    global _disabled
    pool = _get_pool()
    if pool is None:
        return fallback()
    try:
        return pool.render(pdf_bytes, scale)
    except RuntimeError as exc:
        _disabled = True
        pool.close()
        print(
            f"chowder: render worker failed ({exc}); rendering in-process from now on",
            file=sys.stderr,
        )
        return fallback()
