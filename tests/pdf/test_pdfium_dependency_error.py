"""Dependency failures recommend the qualified package without guessing their cause."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from chowder.pdf import _pdfium


def test_diagnostic_pin_matches_the_qualified_project_dependency():
    project = Path(__file__).resolve().parents[2] / "pyproject.toml"
    dependencies = tomllib.loads(project.read_text())["project"]["dependencies"]
    assert f"pypdfium2=={_pdfium._QUALIFIED_PYPDFIUM2}" in dependencies


def test_bind_failure_preserves_cause_and_recommends_exact_pin(monkeypatch):
    monkeypatch.setattr(_pdfium, "libpdfium_path", lambda: "/qualified/libpdfium.dylib")
    failure = RuntimeError("bind_to_library: incompatible architecture")

    def fail():
        raise failure

    with pytest.raises(RuntimeError) as caught:
        _pdfium.native_pdfium(fail)
    assert caught.value.__cause__ is failure
    message = str(caught.value)
    assert "pypdfium2==5.13.0" in message
    assert "--force-reinstall" in message
    assert "/qualified/libpdfium.dylib" in message
    assert "incompatible architecture" in message
    assert "older" not in message


def test_corrupt_pdf_errors_keep_their_per_item_error_type():
    def corrupt():
        raise RuntimeError("pdfium: failed to load page")

    with pytest.raises(_pdfium.PdfiumError, match="failed to load page"):
        _pdfium.native_pdfium(corrupt)


def test_unrelated_runtime_errors_propagate_unchanged():
    failure = RuntimeError("unrelated failure")

    def fail():
        raise failure

    with pytest.raises(RuntimeError) as caught:
        _pdfium.native_pdfium(fail)
    assert caught.value is failure


def test_success_preserves_the_call_result():
    sentinel = object()
    assert _pdfium.native_pdfium(lambda: sentinel) is sentinel
