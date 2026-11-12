"""Optional historical PDF regressions; public structural tests use authored fixtures."""

import os
from pathlib import Path

import pytest


def corpus_pdf(name: str) -> Path:
    root = os.environ.get("CHOWDER_TEST_PDF_CORPUS")
    return Path(root).expanduser() / name if root else Path(__file__).parent / "data" / name


def requires_pdf_corpus(*names: str):
    missing = [name for name in names if not corpus_pdf(name).is_file()]
    return pytest.mark.skipif(
        bool(missing),
        reason="Optional historical corpus: set CHOWDER_TEST_PDF_CORPUS; missing "
        + ", ".join(missing),
    )


requires_pdf_models = pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_PDF_MODELS") != "1",
    reason="Set CHOWDER_TEST_PDF_MODELS=1 with the managed PDF model artifacts available.",
)
