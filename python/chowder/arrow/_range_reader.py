"""Transport-neutral seekable reader over byte-range fetches.

Python file-like consumers issue small, seek-oriented reads. :class:`_RangeReader` coalesces
those reads behind a read-ahead buffer while leaving authentication and transport to its
subclass. Native media decoding instead consumes the object's retained Rust byte source;
this adapter is not its codec input buffer.
"""

from __future__ import annotations

import io
from typing import Any

_READAHEAD = 1 << 20
"""One MiB minimum read-ahead; a larger caller read determines the requested block size."""


class _RangeReader(io.RawIOBase):
    """A seekable, read-only file over byte-range fetches with bounded read-ahead.

    A subclass sets ``self._size`` before the first read and implements :meth:`_fetch_range`.
    The reader is intentionally not thread-safe; each consumer owns its handle.
    Native media codecs consume ``native_source`` directly rather than sharing this buffer.
    """

    _size: int

    def __init__(self, *, readahead: int = _READAHEAD) -> None:
        super().__init__()
        self._readahead = readahead
        self._pos = 0
        self._buf = b""
        self._buf_start = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def _fetch_range(self, offset: int, length: int) -> bytes:
        """Fetch ``[offset, offset + length)`` clamped to the backing object's end."""
        raise NotImplementedError

    def readinto(self, b: Any) -> int:
        want = min(len(b), self._size - self._pos)
        if want <= 0:
            return 0
        if not (self._buf_start <= self._pos < self._buf_start + len(self._buf)):
            block = self._fetch_range(self._pos, max(self._readahead, want))
            if not block:
                return 0
            self._buf, self._buf_start = block, self._pos
        offset = self._pos - self._buf_start
        read = min(want, len(self._buf) - offset)
        b[:read] = self._buf[offset : offset + read]
        self._pos += read
        return read
