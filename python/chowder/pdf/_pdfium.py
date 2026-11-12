"""Shared pdfium library path, error type, and process lock.

Rust drives the ``libpdfium`` binary bundled by ``pypdfium2_raw``. Pdfium has process-global state,
so native calls and Python helpers share one process mutex. Native calls acquire it
internally; Python-only helpers use :func:`pdfium_lock`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from pypdfium2._helpers.misc import PdfiumError

#: Qualified package pin matching pyproject.toml; preserves parse output, not an ABI-minimum claim.
_QUALIFIED_PYPDFIUM2 = "5.13.0"


def native_pdfium[T](call: Callable[[], T]) -> T:
    """Invoke a native pdfium bridge call.

    Report ``bind_to_library`` failures with the qualified package pin and original error.
    Binding can fail for missing symbols, loading problems, or incompatible builds.
    """
    try:
        return call()
    except RuntimeError as exc:
        message = str(exc)
        if "bind_to_library" in message:
            raise RuntimeError(
                "chowder: the native pdfium bridge could not bind to the libpdfium "
                f"pypdfium2 ships at {libpdfium_path()!r}. "
                "Reinstall Chowder's qualified dependency with "
                f"`pip install --force-reinstall 'pypdfium2=={_QUALIFIED_PYPDFIUM2}'`. "
                f"Original error: {exc}"
            ) from exc
        if message.startswith("pdfium:"):
            # Raise PdfiumError for corrupt/degenerate pages so the stages’ per-item handlers
            # isolate them. RuntimeError would escape and abort the whole pipeline.
            raise PdfiumError(message) from exc
        raise


def libpdfium_path() -> str:
    """Cached path to the ``libpdfium`` shared library bundled by ``pypdfium2_raw``."""
    global _LIBPDFIUM_PATH
    if _LIBPDFIUM_PATH is not None:
        return _LIBPDFIUM_PATH
    import pypdfium2_raw

    base = Path(pypdfium2_raw.__file__).parent
    for name in ("libpdfium.dylib", "libpdfium.so", "pdfium.dll"):
        cand = base / name
        if cand.exists():
            _LIBPDFIUM_PATH = str(cand)
            return _LIBPDFIUM_PATH
    raise FileNotFoundError(f"no bundled libpdfium found under {base}")


_LIBPDFIUM_PATH: str | None = None


def page_count(data: bytes) -> int | None:
    """Page count of a PDF from its BYTES, or ``None`` if pdfium can't load it.

    The decompose probe's entry point — it already has the parent payload in hand, so it counts
    from bytes rather than a path. Same ``None``-means-unloadable contract as
    :func:`page_count_path` (a bind failure still raises). Native; the pdfium open/count/close all
    happen inside one Rust call under the process lock."""
    from chowder._native import pdfium_page_count_bytes

    def _call() -> int | None:
        return cast("int | None", pdfium_page_count_bytes(libpdfium_path(), data))

    return native_pdfium(_call)


def page_count_path(path: str | Path) -> int | None:
    """Page count of the PDF at ``path``, or ``None`` if pdfium can't load it.

    Opens FROM THE PATH so pdfium reads the page tree / xref incrementally instead of the whole
    file — the point of the ``read_documents`` ``count(*)`` probe, where reading every byte of
    every match would defeat the exercise.

    ``None`` means a readable PDF could not be parsed. Opening the source raises ``OSError``;
    a bridge bind failure still raises because it is a
    dependency problem rather than a property of the file.
    """
    from chowder._native import pdfium_page_count_path

    def _call() -> int | None:
        return cast("int | None", pdfium_page_count_path(libpdfium_path(), str(path)))

    return native_pdfium(_call)


@contextmanager
def pdfium_lock() -> Iterator[None]:
    """Lock bounded pypdfium2 calls and handle destruction with the native pdfium mutex.

    Do not wrap native bridge calls: they already release the mutex before reacquiring
    the GIL, while an outer guard would extend that critical section. The shared mutex
    is re-entrant per thread; entering it waits with the GIL released.
    """
    from chowder._native import PdfiumLockGuard

    with PdfiumLockGuard():
        yield
