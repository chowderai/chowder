"""Private request/result protocol and lifecycle for owned provider workers."""

from __future__ import annotations

import contextlib
import os
import pickle
import signal
import struct
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, BinaryIO

from chowder._cancel import raise_if_cancelled
from chowder.runtime._process import stop_process

_FRAME = struct.Struct("!Q")


class WorkerError(RuntimeError):
    """An owned worker could not start, communicate, or complete its operation."""


class WorkerRemoteError(WorkerError):
    """A provider exception serialized without depending on its Python constructor."""

    def __init__(self, details: dict[str, str]) -> None:
        self.remote_type = details["type"]
        self.message = details["message"]
        self.module = details.get("module")
        super().__init__(f"{self.remote_type}: {self.message}")


def _read_record(reader: BinaryIO, label: str) -> tuple[str, Any] | None:
    """Retry only incomplete frames; a complete but invalid record is a protocol failure."""
    position = reader.tell()
    header = reader.read(_FRAME.size)
    if len(header) != _FRAME.size:
        reader.seek(position)
        return None
    size = _FRAME.unpack(header)[0]
    if size > os.fstat(reader.fileno()).st_size - reader.tell():
        reader.seek(position)
        return None
    try:
        record = pickle.loads(reader.read(size))
    except Exception as error:
        # Unpickling can fail in imported classes as well as in pickle itself. This is a complete
        # protocol record, so surface every decode failure with worker context, never retry it.
        raise WorkerError(f"{label} worker returned an undecodable result") from error
    if not isinstance(record, tuple) or len(record) != 2 or not isinstance(record[0], str):
        raise WorkerError(f"{label} worker returned a malformed result")
    return record


def decode_worker_result(record: tuple[str, Any], *, label: str) -> Any:
    """One decoder for both callers; control-flow exceptions never become provider failures."""
    outcome, value = record
    if outcome == "ok":
        return value
    if outcome == "interrupted" and value is None:
        raise KeyboardInterrupt
    if outcome == "system-exit" and (value is None or isinstance(value, (int, str))):
        raise SystemExit(value)
    if (
        outcome == "error"
        and isinstance(value, dict)
        and isinstance(value.get("type"), str)
        and isinstance(value.get("message"), str)
        and ("module" not in value or isinstance(value["module"], str))
    ):
        raise WorkerRemoteError(value)
    raise WorkerError(f"{label} worker returned an invalid {outcome!r} result")


def run_isolated_worker(
    module: str,
    request: object,
    cancel_check: Callable[[], bool] | None,
    *,
    label: str,
    on_event: Callable[[object], None] | None = None,
    command: Sequence[str] | None = None,
) -> Any:
    """Run a module with a private request pipe and a separate, framed result channel.

    Requests stay in memory and cross a nonblocking stdin pipe, so even a child that never reads
    a large request cannot stall cancellation. Provider stdout/stderr go to a diagnostic file;
    records use a different private file, safe from Python and native/import-time fd-1 writes.
    Every exceptional exit terminates and reaps the worker before returning to the caller.
    """
    raise_if_cancelled(cancel_check)
    try:
        pending = memoryview(pickle.dumps(request))
    except Exception as error:
        raise WorkerError(f"{label} worker request could not be serialized") from error
    with tempfile.TemporaryDirectory(prefix="chowder-worker-") as directory:
        output_path = Path(directory) / "result"
        output_path.touch()
        with output_path.open("rb") as reader, tempfile.TemporaryFile() as worker_error:
            raise_if_cancelled(cancel_check)
            arguments = list(command) if command is not None else [sys.executable, "-m", module]
            try:
                process = subprocess.Popen(
                    [*arguments, str(output_path)],
                    stdin=subprocess.PIPE,
                    stdout=worker_error,
                    stderr=worker_error,
                    bufsize=0,
                )
            except OSError as error:
                raise WorkerError(f"{label} worker could not start: {error}") from error
            result: tuple[str, Any] | None = None
            input_error: OSError | None = None

            def read_records() -> None:
                nonlocal result
                while (record := _read_record(reader, label)) is not None:
                    if result is not None:
                        raise WorkerError(f"{label} worker returned records after its result")
                    outcome, value = record
                    if outcome == "event":
                        if on_event is not None:
                            on_event(value)
                    else:
                        result = record

            try:
                assert process.stdin is not None
                # Nonblocking pipes are supported on Unix and on Windows at our Python 3.12 floor.
                try:
                    os.set_blocking(process.stdin.fileno(), False)
                except OSError as error:
                    raise WorkerError(
                        f"{label} worker request pipe could not be configured"
                    ) from error
                while process.poll() is None:
                    raise_if_cancelled(cancel_check)
                    if process.stdin is not None:
                        try:
                            written = os.write(process.stdin.fileno(), pending[:65536])
                        except BlockingIOError:
                            pass
                        except OSError as error:
                            input_error = error
                            process.stdin.close()
                            process.stdin = None
                        else:
                            pending = pending[written:]
                            if not pending:
                                process.stdin.close()
                                process.stdin = None
                    read_records()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=0.05)
                # Cancellation wins even when the worker exits between polls.
                raise_if_cancelled(cancel_check)
                read_records()
                raise_if_cancelled(cancel_check)
                # A signal during startup can arrive before worker_main can send an interrupt.
                if os.name != "nt" and process.returncode == -signal.SIGINT:
                    raise KeyboardInterrupt
                if process.returncode != 0 or result is None or reader.read(1):
                    diagnostic_size = worker_error.seek(0, os.SEEK_END)
                    worker_error.seek(max(0, diagnostic_size - 65536))
                    detail = worker_error.read().decode("utf-8", errors="replace").strip()
                    suffix = f": {detail}" if detail else ""
                    state = (
                        "after publishing a result" if result is not None else "without a result"
                    )
                    raise WorkerError(
                        f"{label} worker exited {state} (exit code {process.returncode}){suffix}"
                    )
                value = decode_worker_result(result, label=label)
                if pending or input_error is not None:
                    raise WorkerError(f"{label} worker did not accept its complete request")
                return value
            except BaseException:
                stop_process(process)
                raise
            finally:
                if process.stdin is not None:
                    process.stdin.close()


def error_details(exc: BaseException) -> dict[str, str]:
    """Do not pickle arbitrary provider exception constructors across the process boundary."""
    try:
        message = str(exc)
    except BaseException:
        message = "<exception message unavailable>"
    details = {"type": f"{type(exc).__module__}.{type(exc).__qualname__}", "message": message}
    if isinstance(exc, ImportError) and exc.name:
        details["module"] = exc.name
    return details


def worker_main(operation: Callable[[Any, Callable[[object], None]], object]) -> None:
    """Dispatch one trusted request; argv contains only the private result-file path."""
    with open(sys.argv[1], "wb") as output:
        lock = threading.Lock()
        result: tuple[str, object]

        def send(record: object) -> None:
            payload = pickle.dumps(record)
            with lock:
                output.write(_FRAME.pack(len(payload)))
                output.write(payload)
                output.flush()

        try:
            with sys.stdin.buffer as worker_input:
                request = pickle.load(worker_input)
            value = operation(request, lambda event: send(("event", event)))
        except KeyboardInterrupt:
            result = ("interrupted", None)
        except SystemExit as error:
            code = error.code
            result = (
                "system-exit",
                code if code is None or isinstance(code, (int, str)) else str(code),
            )
        except BaseException as error:
            result = ("error", error_details(error))
        else:
            result = ("ok", value)
        send(result)
    # The synchronous provider call and result flush are the completion boundary. Native Xet
    # session callbacks can re-enter CPython during ordinary interpreter finalization (observed
    # as _PyImport_Init crashes after a completed result on Hub 1.24/1.29). This provider-only
    # process owns no resident model state: exit it directly, then let the parent reap it. Provider
    # context-manager cleanup has already run; no provider atexit hook is required for completion.
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(OSError, ValueError):
            stream.flush()
    os._exit(0)
