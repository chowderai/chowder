"""``PDFIUM_LOCK`` must cover pdfium TEARDOWN, not just pdfium calls — enforced statically.

pdfium is not thread-safe and `PDFIUM_LOCK` is the ONLY thing serializing it in this process:
pdfium-render's ``thread_safe`` feature is a marker (``unsafe impl Send/Sync``) that wraps no FFI
call, and pypdfium2 no longer makes pdfium calls at runtime.

The bug this pins: every leaf function in ``src/pdf/models/pdfium_render.rs`` ended with an explicit
``drop(guard)`` before returning, while its ``PdfDocument`` / ``PdfPage`` locals were still alive —
and *their* ``Drop`` is ``FPDF_CloseDocument`` / ``FPDF_ClosePage``. So each call tore its document
down OUTSIDE the lock, releasing colorspaces and decrementing pdfium's NON-ATOMIC ``RetainPtr``
refcounts on shared stock colorspaces while another thread was parsing. Use-after-free: SIGSEGV in
``CPDF_ColorSpace`` / ``CPDF_Color``, ~1 per 2000 parses at 8 concurrent streams (3 of 6 stress
rounds; 0 of 8 after the fix).

The correct mechanism is Rust's reverse-drop order: ``guard`` is declared FIRST in each function, so
it is released LAST — after the page and document are closed — with no explicit drop at all. This
test therefore forbids explicitly dropping the guard, because doing so is precisely what reorders
teardown outside the lock.

Static, not behavioural, on purpose: the race needs thousands of concurrent parses to surface, so a
runtime test would be slow AND flaky. The source-level invariant is exact and instant.

**Scope — this pins the shape that caused the bug, not every possible early release.** An inner
scope that closes before the pdfium locals, or a renamed binding dropped by hand, would slip past
these patterns. Two things make that acceptable: the guard below is the shape the code actually had,
and the *worst* variant is already covered by a stronger gate — ``let _ = PDFIUM_LOCK.lock()`` (a
non-binding let, which drops the guard immediately and leaves everything unlocked) is a hard clippy
error, ``deny(let_underscore_lock)``, caught by the repo's ``cargo clippy -- -D warnings``. Don't
re-encode that here; one mechanism per invariant.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[2] / "src" / "pdf" / "models" / "pdfium_render.rs"

# `drop(guard)` / `drop(_guard)` / `std::mem::drop(guard)` — any explicit release of the lock guard.
_EXPLICIT_DROP = re.compile(r"\bdrop\(\s*_?guard\s*\)")
# Match the three named load_pdf_from methods across receiver names and line wrapping.
_DOCUMENT_LOAD = re.compile(r"\.\s*load_pdf_from_(?:byte_slice|byte_vec|file)\s*\(")
_FUNCTION = re.compile(r"(?m)^[ \t]*(?:pub(?:\([^)]*\))?\s+)?fn\s+(\w+)\b")
# ``lock_pdfium()`` is the re-entrant wrapper every call site uses (it takes ``PDFIUM_LOCK`` on the
# outermost acquisition of a thread); a direct ``PDFIUM_LOCK.lock()`` is accepted for the wrapper.
_LOCK_ACQUIRE = re.compile(
    r"\blet\s+_?guard\s*=\s*(?:PDFIUM_LOCK\s*\.\s*lock\s*\(\s*\)|lock_pdfium\s*\(\s*\))"
)


@pytest.fixture(scope="module")
def source() -> str:
    assert _SRC.is_file(), f"missing {_SRC}"
    return _SRC.read_text(encoding="utf-8")


def test_no_explicit_guard_drop_reorders_teardown_outside_the_lock(source: str) -> None:
    """No function may release ``PDFIUM_LOCK`` explicitly — teardown rides reverse-drop order."""
    offenders = [
        f"{i}: {line.strip()}"
        for i, line in enumerate(source.splitlines(), start=1)
        if _EXPLICIT_DROP.search(line) and not line.lstrip().startswith("//")
    ]
    assert not offenders, (
        "explicit `drop(guard)` in src/pdf/models/pdfium_render.rs — the pdfium "
        "document/page locals are "
        "still alive there, so FPDF_CloseDocument/FPDF_ClosePage would run OUTSIDE the only lock "
        "serializing pdfium, racing another thread's parse over shared stock colorspaces "
        "(non-atomic RetainPtr refcounts) → use-after-free in CPDF_ColorSpace. Let the guard drop "
        "last via reverse-drop order instead.\n  " + "\n  ".join(offenders)
    )


def test_every_pdfium_entry_point_takes_the_lock(source: str) -> None:
    """Each function that loads a pdfium document must acquire ``PDFIUM_LOCK`` first.

    Guards the other half of the discipline: a new leaf that forgets the lock entirely is just as
    fatal as one that releases it early.
    """
    functions = list(_FUNCTION.finditer(source))
    loads = list(_DOCUMENT_LOAD.finditer(source))
    assert loads, "no pdfium document loads found — has this file been restructured?"

    offenders = []
    for load in loads:
        function = next((fn for fn in reversed(functions) if fn.start() < load.start()), None)
        assert function is not None, f"document load outside a function at byte {load.start()}"
        prefix = source[function.start() : load.start()]
        guard = _LOCK_ACQUIRE.search(prefix)
        bind = prefix.find("get_or_bind(")
        if guard is None or (bind >= 0 and guard.start() > bind):
            line = source.count("\n", 0, load.start()) + 1
            offenders.append(f"{function.group(1)} (load at line {line})")

    assert not offenders, (
        "pdfium document load(s) without an earlier live PDFIUM_LOCK guard in the same function: "
        + ", ".join(offenders)
        + ". pdfium-render's `thread_safe` feature adds no locking; acquire `_guard` before "
        "`get_or_bind` and let reverse-drop order release it after document teardown."
    )


def test_thread_safe_feature_is_not_described_as_locking(source: str) -> None:
    """The comment that caused the bug must not come back.

    The original text claimed pdfium-render's ``thread_safe`` feature "wraps every FFI call in its
    own mutex". It does not — in 0.9.3 the feature is `unsafe impl Send/Sync for Pdfium` plus trait
    bounds. Believing there was a second serialization layer is what made releasing PDFIUM_LOCK
    before teardown look safe.
    """
    assert "wraps every FFI call in its own mutex" not in source, (
        "src/pdf/models/pdfium_render.rs claims pdfium-render's `thread_safe` feature "
        "locks FFI calls. It "
        "does not (0.9.3: `unsafe impl Send/Sync` + trait bounds only). PDFIUM_LOCK is the sole "
        "serializer; that false premise is what produced the CPDF_ColorSpace use-after-free."
    )
