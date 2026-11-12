"""Shared helpers for the PDF-stage tests."""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING

import pypdfium2 as pdfium
from chowder.pdf._pdfium import pdfium_lock

if TYPE_CHECKING:
    import pytest


def single_page_pdf_bytes(pdf_path: Path, page_index: int = 0) -> bytes:
    """Pull one page out of ``pdf_path`` as standalone single-page PDF bytes — lets a test
    feed a single page through a Stage without going through ``DecomposeStage``."""
    with pdfium_lock():
        src = pdfium.PdfDocument(pdf_path.read_bytes())
        try:
            out = pdfium.PdfDocument.new()
            out.import_pages(src, [page_index])
            buf = io.BytesIO()
            out.save(buf)
            out.close()
            return buf.getvalue()
        finally:
            src.close()


def stub_triage_artifacts(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """Give pipeline-shape tests inert triage files without touching the private Hub.

    Callers must also force a pre-inference route or failure: the ONNX placeholder deliberately is
    not executable. Tests that exercise the real triage model remain explicitly token-gated.
    """
    from chowder.pdf.stages import triage as triage_mod

    model = root / "triage.onnx"
    threshold = root / "threshold.json"
    model.write_bytes(b"unused test artifact")
    threshold.write_text('{"tau": 0.5}', encoding="utf-8")
    artifacts = {triage_mod.TRIAGE_GRAPH: model, triage_mod.TRIAGE_THRESHOLD: threshold}
    monkeypatch.setattr(triage_mod, "ensure_model", lambda target: artifacts[target])
