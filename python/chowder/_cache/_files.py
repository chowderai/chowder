"""Filesystem primitives for model and runtime-artifact installation and cleanup.

Each writer uses a unique staging file so concurrent writes cannot interleave bytes.
Atomic replacement installs one coherent file. Native result-cache publication enforces
its corresponding invariant in Rust.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import stat
import uuid
from collections.abc import Callable
from pathlib import Path


def atomic_write(path: Path, write_fn: Callable[[Path], object]) -> None:
    """Produce ``path`` atomically: ``write_fn`` writes the payload into a unique staging file, then
    ``os.replace`` installs it at ``path`` (atomic; last concurrent writer wins). Parent dirs are
    created. Propagates whatever ``write_fn`` / ``os.replace`` raises — the caller decides whether a
    write failure is fatal (a content cache swallows it; a required install re-raises). The staging
    file is removed on any outcome (``os.replace`` consumes it on success; a failure drops the tmp).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def tree_bytes(root: Path) -> int:
    """Return regular-file bytes below ``root``, ignoring entries that disappear mid-scan."""

    total = 0
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        metadata = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if stat.S_ISDIR(metadata.st_mode):
                        pending.append(Path(entry.path))
                    elif stat.S_ISREG(metadata.st_mode):
                        total += metadata.st_size
        except OSError:
            continue
    return total


def clear_tree(root: Path) -> tuple[int, list[str]]:
    """Remove ``root`` and return its measured bytes plus any cleanup failure."""

    freed = tree_bytes(root)
    errors: list[str] = []
    try:
        shutil.rmtree(root)
    except FileNotFoundError:
        pass
    except OSError as error:
        errors.append(f"{root}: {error}")
    return freed, errors


__all__ = ["atomic_write", "clear_tree", "tree_bytes"]
