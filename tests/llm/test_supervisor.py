"""The parent-death supervisor must reap its child when the parent dies —
that's what stops ``llama-server`` orphaning on SIGKILL/OOM-kill. We test the
mechanism with a cheap ``sleep`` child instead of a real llama-server."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

_MARKER = f"29.10231{os.getpid()}"  # valid sleep duration and process-unique pgrep marker


def _child_alive() -> bool:
    return subprocess.run(["pgrep", "-f", f"sleep {_MARKER}"], capture_output=True).returncode == 0


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return predicate()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_native_manager_parent_sigkill_leaves_no_orphan(tmp_path: Path) -> None:
    """Exercise the complete Rust manager → supervisor → server parent-death chain."""
    fake_server = tmp_path / "fake-llama-server"
    child_pids = tmp_path / "child-pids"
    parent_ready = tmp_path / "parent-ready"
    model = tmp_path / "model.gguf"
    model.touch()
    fake_server.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env python3
            import http.server
            import os
            import sys
            from pathlib import Path

            port = int(sys.argv[sys.argv.index("--port") + 1])
            Path(os.environ["CHOWDER_TEST_CHILD_PIDS"]).write_text(
                f"{os.getpid()} {os.getppid()}"
            )

            class Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(200 if self.path == "/health" else 404)
                    self.end_headers()

                def log_message(self, *_args):
                    pass

            http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
            """
        )
    )
    fake_server.chmod(0o755)

    parent_code = textwrap.dedent(
        """\
        import sys
        import time
        from pathlib import Path
        from chowder._native import LocalModelManager
        from chowder.llm.model_spec import LlamaModelContract, LlmModel
        from chowder.llm.managed_binary import resolve_llama_server_binary
        from chowder.model_runtime import LlamaCppConfig

        runtime = LlamaCppConfig(
            parallel=1,
            ctx_size=128,
            batch_size=128,
            ubatch_size=128,
            gpu_layers=0,
            flash_attn="off",
            mlock=False,
            cont_batching=True,
            context_shift=False,
            kv_unified=True,
            cache_ram=None,
            threads=None,
            threads_batch=None,
        )
        contract = LlamaModelContract(
            jinja=False,
            mmproj=None,
            min_llama_build=None,
            embedding=False,
            pooling=None,
            embd_normalize=None,
        )
        spec = LlmModel(name="orphan-check", gguf_path=Path(sys.argv[1]),
                        runtime=runtime, contract=contract, llama_gpu_enabled=False,
                        server_binary=str(resolve_llama_server_binary()))
        manager = LocalModelManager(idle_seconds=0)
        _url, lease, _concurrency = manager.pin("orphan-check", lambda: spec)
        Path(sys.argv[2]).touch()
        time.sleep(300)
        """
    )
    env = {
        **os.environ,
        "CHOWDER_LLAMA_SERVER_BIN": str(fake_server),
        "CHOWDER_TEST_CHILD_PIDS": str(child_pids),
        "CHOWDER_SUPERVISOR_GRACE_S": "0.5",
    }
    env.pop("CHOWDER_TEST_LLAMA_SERVER_URL", None)
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_code, str(model), str(parent_ready)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    supervisor_pid: int | None = None
    server_pid: int | None = None
    try:
        if not _wait_until(parent_ready.exists, timeout=10.0):
            stdout, stderr = (
                parent.communicate(timeout=5) if parent.poll() is not None else ("", "")
            )
            raise AssertionError(
                f"native manager never became ready (exit={parent.poll()}):\n{stdout}\n{stderr}"
            )
        server_pid, supervisor_pid = map(int, child_pids.read_text().split())
        assert _pid_alive(server_pid)
        assert _pid_alive(supervisor_pid)

        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5)

        assert _wait_until(lambda: not _pid_alive(server_pid), timeout=8.0), (
            "llama-server survived its native-manager parent"
        )
        assert _wait_until(lambda: not _pid_alive(supervisor_pid), timeout=8.0), (
            "supervisor survived after reaping llama-server"
        )
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(parent.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            parent.wait(timeout=5)
        if supervisor_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(supervisor_pid, signal.SIGKILL)


def test_supervisor_reaps_child_when_parent_dies() -> None:
    read_fd, write_fd = os.pipe()
    sup = subprocess.Popen(
        [sys.executable, "-m", "chowder.llm._supervisor", str(read_fd), "sleep", _MARKER],
        pass_fds=(read_fd,),
        start_new_session=True,
    )
    os.close(read_fd)  # only the "parent" keeps the write end
    try:
        assert _wait_until(_child_alive), "supervisor never started the child"

        # Simulate the parent dying without a clean shutdown: the OS would
        # close every fd it held, so closing the lone write end is equivalent.
        os.close(write_fd)

        assert _wait_until(lambda: not _child_alive()), "child was not reaped after parent died"
    finally:
        with contextlib.suppress(Exception):
            os.killpg(os.getpgid(sup.pid), signal.SIGKILL)
        with contextlib.suppress(Exception):
            sup.wait(timeout=5)


_IGNORE_MARKER = f"chowder-supervisor-ignore-{os.getpid()}"


def _ignore_marker_alive() -> bool:
    # Matches the child OR the supervisor (its argv carries the child cmd); both
    # gone ⇒ the child died AND the supervisor exited (proc.wait returned).
    return subprocess.run(["pgrep", "-f", _IGNORE_MARKER], capture_output=True).returncode == 0


def test_supervisor_escalates_to_sigkill_when_child_ignores_sigterm() -> None:
    # Ignoring SIGTERM verifies escalation to SIGKILL after the grace period.
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(300)"
    read_fd, write_fd = os.pipe()
    sup = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "chowder.llm._supervisor",
            str(read_fd),
            sys.executable,
            "-c",
            code,
            _IGNORE_MARKER,
        ],
        pass_fds=(read_fd,),
        start_new_session=True,
        env={**os.environ, "CHOWDER_SUPERVISOR_GRACE_S": "0.5"},
    )
    os.close(read_fd)
    try:
        assert _wait_until(_ignore_marker_alive), "supervisor never started the child"

        os.close(write_fd)  # parent dies → reap must escalate past the ignored SIGTERM

        assert _wait_until(lambda: not _ignore_marker_alive(), timeout=6.0), (
            "SIGTERM-ignoring child was not SIGKILLed after the grace (no escalation)"
        )
    finally:
        with contextlib.suppress(Exception):
            os.killpg(os.getpgid(sup.pid), signal.SIGKILL)
        with contextlib.suppress(Exception):
            sup.wait(timeout=5)
