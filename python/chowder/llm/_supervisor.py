"""Stdlib-only parent-death supervisor for ``llama-server``.

The native manager launches::

    python -m chowder.llm._supervisor <death_fd> llama-server <args...>

The parent holds the pipe's write end. EOF after any parent exit triggers SIGTERM,
then SIGKILL after a grace period, so a detached server cannot remain orphaned.
Normal process-group shutdown also reaps the child and exits the supervisor.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
from typing import Any

from chowder._spawn import watch_parent_death


# Parse the SIGTERM grace defensively: import failure would orphan the child.
# The override lets tests shorten the wait.
def _grace_s() -> float:
    raw = os.environ.get("CHOWDER_SUPERVISOR_GRACE_S", "").strip()
    if raw:
        with contextlib.suppress(ValueError):
            return max(0.0, float(raw))
    return 5.0


_GRACE_S = _grace_s()


def main(argv: list[str]) -> int:
    death_fd = int(argv[0])
    cmd = argv[1:]
    if not cmd:
        return 2

    proc = subprocess.Popen(cmd)

    def reap_child() -> None:
        # Escalate SIGTERM to SIGKILL so a stuck child cannot retain the supervisor.
        # This runs in the parent-death watcher, where blocking wait is safe.
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        try:
            proc.wait(timeout=_GRACE_S)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()

    # If the supervisor itself is signalled (e.g. someone kills it alone,
    # without the group), take the child down with us. We must NOT proc.wait()
    # here: this handler runs in the main thread, which may already hold
    # subprocess's waitpid lock inside the main proc.wait() below — a re-entrant
    # wait would deadlock. Just forward SIGTERM and exit; the native manager owns
    # group-level escalation if the child does not drain.
    def on_sigterm(*_: Any) -> None:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        sys.exit(0)

    signal.signal(signal.SIGTERM, on_sigterm)

    watch_parent_death(death_fd, reap_child)
    return proc.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
