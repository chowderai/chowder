"""chowder._spawn — the portable parent-death watchdog primitive."""

from __future__ import annotations

import os
import threading

from chowder._spawn import make_death_pipe, watch_parent_death


def test_make_death_pipe_fd_inheritability() -> None:
    # The child inherits ONLY the read end (via pass_fds); the write end must
    # never leak into the child/grandchild, or EOF would be gated on them too.
    read_fd, write_fd = make_death_pipe()
    try:
        assert os.get_inheritable(read_fd) is True
        assert os.get_inheritable(write_fd) is False
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_watch_parent_death_fires_only_on_eof() -> None:
    read_fd, write_fd = make_death_pipe()
    closed_write = False
    fired = threading.Event()
    watch_parent_death(read_fd, fired.set)
    try:
        # Parent (write end) still open → reads block → no EOF → no callback.
        assert not fired.wait(0.2)
        # Parent "dies": the OS closing its lone write end is what triggers EOF.
        os.close(write_fd)
        closed_write = True
        assert fired.wait(2.0), "on_death did not fire after the write end closed"
    finally:
        os.close(read_fd)
        if not closed_write:
            os.close(write_fd)
