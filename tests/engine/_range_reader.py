"""Shared test helper: a seekable in-memory reader that counts the bytes it delivers.

Used by the `read_videos` / `read_audio` seek-sampling tests to prove the remote path fetches only a
FRACTION of a file (a `LIMIT`-bounded seek, or a metadata-only header read), not the whole thing. It
stands in for the object-store handle that reads on demand.
"""

from __future__ import annotations

import io
from typing import Any


class CountingReader(io.RawIOBase):
    """A seekable in-memory file over ``data`` that records how many bytes ``readinto`` delivered
    (``bytes_read``) — so a test can assert the seek path read only a fraction of the file."""

    def __init__(self, data: bytes) -> None:
        super().__init__()
        self._data = data
        self._pos = 0
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: len(self._data)}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, b: Any) -> int:
        n = min(len(b), len(self._data) - self._pos)
        if n <= 0:
            return 0
        b[:n] = self._data[self._pos : self._pos + n]
        self._pos += n
        self.bytes_read += n
        return n
