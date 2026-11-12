"""Exact, memoized content identity for local inference artifacts."""

from __future__ import annotations

import hashlib
import logging
import stat as stat_mode
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class HashObserver(Protocol):
    """Optional read lifecycle carried by a byte callback, outside the hash memo key."""

    def begin(self, total: int) -> None: ...

    def __call__(self, size: int, /) -> None: ...


def local_artifact_path(spec: str, *, label: str) -> Path | None:
    """Resolve an explicitly path-spelled artifact, or return ``None`` for any other spelling.

    Only absolute, ``./``, ``../``, and ``~`` spellings are local. This deliberately does not
    consult the working directory for bare relative values.
    """

    candidate = Path(spec)
    if not (candidate.is_absolute() or spec.startswith(("./", "../", "~"))):
        return None
    try:
        expanded = candidate.expanduser()
    except RuntimeError as error:
        raise FileNotFoundError(f"{label} cannot expand user path {spec!r}: {error}") from error
    if not expanded.is_file():
        raise FileNotFoundError(f"{label} does not exist: {expanded}")
    return expanded.resolve()


def is_sha256_hex(value: str) -> bool:
    """Return whether ``value`` is one canonical lowercase SHA-256 digest."""

    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


#: Bypass metadata memoization for files younger than the coarsest timestamp granularity.
#: Same-tick rewrites can reproduce size/mtime/ctime/inode/device with different bytes
#: (git’s “racy clean” problem). Two seconds covers coarse filesystems such as FAT.
_RACY_WINDOW_NS = 2_000_000_000

#: Paths already warned about for future timestamps — once per process is enough. Guarded only
#: by the GIL; a duplicated warning from a benign race is acceptable.
_warned_future_stamped: set[Path] = set()

# Observation belongs to this call, never to the memo key or the cached result. The cached
# function invokes it only on a real read; a warm lookup is silent even with progress enabled.
_HASH_ADVANCE: ContextVar[Callable[[int], None] | None] = ContextVar(
    "chowder_artifact_hash_advance", default=None
)


@dataclass(frozen=True, slots=True)
class FileIdentitySnapshot:
    """The filesystem fields that invalidate process-local derived-data memos."""

    path: Path
    size_bytes: int
    mtime_ns: int
    ctime_ns: int
    inode: int
    device: int

    def age_ns(self, *, now_ns: int | None = None) -> int:
        return (time.time_ns() if now_ns is None else now_ns) - max(self.mtime_ns, self.ctime_ns)

    def memoizable(self, *, age_ns: int | None = None) -> bool:
        """Whether this snapshot is old enough to be a trustworthy cache key."""

        return (self.age_ns() if age_ns is None else age_ns) >= _RACY_WINDOW_NS


def snapshot_local_file(path: str | Path, *, label: str) -> FileIdentitySnapshot:
    """Resolve one regular file and capture the shared memo-invalidation identity."""

    try:
        expanded = Path(path).expanduser()
    except RuntimeError as error:
        raise FileNotFoundError(
            f"{label} cannot expand user path {str(path)!r}: {error}"
        ) from error
    resolved = expanded.resolve(strict=True)
    status = resolved.stat()
    if not stat_mode.S_ISREG(status.st_mode):
        raise FileNotFoundError(f"{label} is not a regular file: {resolved}")
    return FileIdentitySnapshot(
        path=resolved,
        size_bytes=status.st_size,
        mtime_ns=status.st_mtime_ns,
        ctime_ns=status.st_ctime_ns,
        inode=status.st_ino,
        device=status.st_dev,
    )


def _hash_file(path: str, advance: Callable[[int], None] | None = None) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        empty = True
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            empty = False
            digest.update(chunk)
            if advance is not None:
                advance(len(chunk))
        if empty and advance is not None:
            advance(0)
    return digest.hexdigest()


def _hash_snapshot(snapshot: FileIdentitySnapshot, advance: Callable[[int], None] | None) -> str:
    if isinstance(advance, HashObserver):
        advance.begin(snapshot.size_bytes)
    return _hash_file(str(snapshot.path), advance)


@lru_cache(maxsize=32)
def _hash_unchanged(snapshot: FileIdentitySnapshot) -> str:
    """Hash one filesystem-identity snapshot once; a replacement creates a new cache entry.

    Only :func:`identify_local_artifact` may call this, and only for snapshots old enough that a
    later rewrite cannot reproduce the key (see ``_RACY_WINDOW_NS``). Content hashes stay the
    validity authority; the metadata key is a lookup hint that must never be able to lie.
    """

    return _hash_snapshot(snapshot, _HASH_ADVANCE.get())


@dataclass(frozen=True, slots=True)
class ArtifactIdentity:
    path: Path
    name: str
    sha256: str
    size_bytes: int

    def fingerprint_material(self) -> dict[str, str | int]:
        """Path-independent identity suitable for resident and output fingerprints."""

        return {"sha256": self.sha256, "size_bytes": self.size_bytes}

    def status(self) -> dict[str, str | int]:
        return {"path": str(self.path), **self.fingerprint_material()}


def identify_local_artifact(
    path: str | Path,
    *,
    advance: Callable[[int], None] | None = None,
) -> ArtifactIdentity:
    """Resolve and content-hash one file, optionally reporting bytes read.

    Progress observes actual reads only. Reporting and silent callers share the same bounded,
    process-local hash memo; an unchanged memo hit emits no byte updates.
    """

    snapshot = snapshot_local_file(path, label="model artifact")
    resolved = snapshot.path
    # Young or future-stamped snapshots cannot prove content identity. Bypass both
    # memo lookup and insertion until the timestamp ages beyond the racy window.
    now_ns = time.time_ns()
    age_ns = snapshot.age_ns(now_ns=now_ns)
    if not snapshot.memoizable(age_ns=age_ns):
        if age_ns <= -_RACY_WINDOW_NS and resolved not in _warned_future_stamped:
            # Future timestamps force repeated full hashing; warn once with repair guidance.
            # Memoizing an unverifiable age would risk returning stale content.
            _warned_future_stamped.add(resolved)
            logging.getLogger(__name__).warning(
                "%s is timestamped in the future (mtime/ctime ahead of this clock), so "
                "its content hash cannot be memoized and every identification re-reads the "
                "whole file (%d bytes). Repair the timestamp (`touch` the file, or fix the "
                "clock skew) to restore memoization.",
                resolved,
                snapshot.size_bytes,
            )
        digest = _hash_snapshot(snapshot, advance)
    else:
        token = _HASH_ADVANCE.set(advance)
        try:
            digest = _hash_unchanged(snapshot)
        finally:
            _HASH_ADVANCE.reset(token)
    if resolved.parent.name == "blobs" and is_sha256_hex(resolved.name) and resolved.name != digest:
        raise ValueError(
            "Hugging Face cache blob content does not match its SHA-256 filename: "
            f"{resolved} (actual {digest})"
        )
    return ArtifactIdentity(
        path=resolved,
        name=Path(path).stem,
        sha256=digest,
        size_bytes=snapshot.size_bytes,
    )


__all__ = [
    "ArtifactIdentity",
    "FileIdentitySnapshot",
    "identify_local_artifact",
    "is_sha256_hex",
    "local_artifact_path",
    "snapshot_local_file",
]
