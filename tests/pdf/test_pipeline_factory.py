"""The canonical production DAG (``build_pdf_pipeline``) — wiring invariants.

Nothing else tests the factory itself: the e2e tests build their own mirrors. The
invariant pinned here is TOTALITY under stage failure — page-level ErrorEnvelopes
must reach the reducer (router →(error)→ errors →(default)→ reduce) so a failed
page becomes a FLAGGED placeholder row, never a silently missing one. Before the
wiring fix the errors node was a dead-end leaf: a doc whose pages all failed
triage emitted ZERO rows while ``count(*)`` reported the page count."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from chowder._native import run_pipeline
from chowder.pdf.pipeline import build_pdf_pipeline
from chowder.pipeline import WorkUnit

from tests._progress_stubs import recording_reporter
from tests.pdf._helpers import stub_triage_artifacts

DATA_DIR = Path(__file__).parent.parent / "data"
PDF = DATA_DIR / "synthetic-text-10-pages.pdf"


def _page_count(path: Path) -> int:
    doc = pdfium.PdfDocument(path)
    try:
        return len(doc)
    finally:
        doc.close()


def test_triage_failures_backfill_placeholders_not_zero_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every page fails triage → the doc still emits EXACTLY pages_total rows, each the
    flagged 'failed-reduce' placeholder, and the envelope is marked incomplete — the
    count(*) == emitted-rows exactness the totality contract promises (non-zero COUNT
    assertion, per the project rule)."""
    from chowder.pdf.stages import triage as triage_mod
    from pypdfium2 import PdfiumError

    def _boom(*args: object, **kwargs: object) -> object:
        raise PdfiumError("injected triage failure")

    monkeypatch.setattr(triage_mod, "_pdfium_classify_or_render", _boom)
    stub_triage_artifacts(monkeypatch, tmp_path)

    n_pages = _page_count(PDF)
    assert n_pages > 0
    pipe = build_pdf_pipeline()
    unit: WorkUnit[bytes] = WorkUnit(payload=PDF.read_bytes(), parent_id="doc")
    out = list(run_pipeline(pipe, iter([unit])))

    envelopes = [u.payload for u in out if isinstance(u, WorkUnit)]
    assert len(envelopes) == 1, f"one doc in → one envelope out, got {out!r}"
    env = envelopes[0]
    assert env.page_count == n_pages and len(env.pages) == n_pages, (
        "a fully-failed doc must emit its full page set, not zero rows"
    )
    assert all(p.worker_id == "failed-reduce" for p in env.pages)
    assert all(p.route == "FAILED" for p in env.pages)
    assert env.incomplete, "backfilled placeholders must mark the envelope incomplete"


def test_each_artifact_fetch_names_itself_during_the_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every artifact fetch inside the build narrates itself, BY ARTIFACT — no hand-written list of
    which Stages own models, so a Stage that grows one later is covered for free.

    Acquisition narration concerns artifact fetching and verification, not a weight load:
    model sessions initialize lazily in Rust (OCR may use MNN or ORT) — unused table/OCR graphs need
    not load.
    Warm cache/catalog hits need not fetch or rehash artifacts on each request."""
    from chowder.pdf import model_download
    from chowder.runtime import release_catalog as release
    from chowder.runtime.artifact_progress import current_artifact_progress

    from tests.test_release_catalog import _MemorySource

    payload = b"x"
    digest = hashlib.sha256(payload).hexdigest()
    targets = {
        f"document.{name}": release.ReleaseTarget(
            f"document.{name}",
            "model",
            None,
            (
                release.ReleaseVariant(
                    "default",
                    {},
                    {},
                    (
                        release.ReleaseFile(
                            f"artifacts/{name}/sha256/{digest}/model.onnx",
                            "model.onnx",
                            "graph",
                            digest,
                            len(payload),
                            False,
                        ),
                    ),
                ),
            ),
        )
        for name in ("a", "b")
    }
    catalog = release.ReleaseCatalog(2, "0.0.1", targets)
    source = _MemorySource(payload)
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(release, "release_catalog", lambda: catalog)
    monkeypatch.setattr(release, "configured_artifact_source", lambda **_kwargs: source)

    def fetch(target_id: str) -> None:
        release.resolve_release_file(target_id, progress=current_artifact_progress())

    reporter, events = recording_reporter()

    with model_download.announcing_fetches(reporter, route="read_documents"):
        for target_id in targets:
            fetch(target_id)
    assert len(source.downloaded) == 2
    # Outside the block a fetch is silent — the narration is scoped to the build that asked for it.
    # Clear the install so this is a real cold fetch, not a silent warm hit.
    shutil.rmtree(release.release_artifact_cache_root())
    fetch("document.a")
    assert len(source.downloaded) == 3

    assert [
        event.label for event in events if event.kind == "download" and event.event == "started"
    ] == [
        "Download document.a/model.onnx",
        "Download document.b/model.onnx",
    ]
