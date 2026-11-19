"""FAST pipeline integration with identity placeholders for the other channels.

Verify nonempty FAST results, preserved parent identity and complete page accounting.
Model-dependent cases require access to the managed triage artifact.
"""

from __future__ import annotations

import io
import os
from collections.abc import Iterable
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from chowder._native import run_pipeline
from chowder.pdf._pdfium import pdfium_lock
from chowder.pdf.stages import (
    EMPTY_CHANNEL,
    ERROR_CHANNEL,
    FAST_CHANNEL,
    HYBRID_CHANNEL,
    DecomposeStage,
    EmptyPageStage,
    FastParseStage,
    PageRouterStage,
    TriageStage,
)
from chowder.pdf.types import Page, PageResult
from chowder.pipeline import ErrorEnvelope, IdentityStage, Pipeline, WorkUnit
from chowder.pipeline.pipeline import DagNode

pytestmark = pytest.mark.skipif(
    not os.environ.get("HF_TOKEN"),
    reason="TriageStage downloads from the private release bucket; set HF_TOKEN to run.",
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

MICROSOFT = DATA_DIR / "microsoft-stock-purchase-plan-2025.pdf"
BOOLQ = DATA_DIR / "boolq-natural-yes-no-questions.pdf"
CROPBOX = DATA_DIR / "synthetic-cropbox-7-pages.pdf"


def _build_pipeline() -> Pipeline:
    """Exercise FAST and EMPTY stages; preserve HYBRID and error outputs."""
    return Pipeline.from_dag(
        {
            "decompose": DagNode(DecomposeStage()),
            "triage": DagNode(TriageStage(), after=("decompose",)),
            "router": DagNode(PageRouterStage(), after=("triage",)),
            "fast": DagNode(
                FastParseStage(),
                after=("router",),
                channel=FAST_CHANNEL,
            ),
            "empty": DagNode(
                EmptyPageStage(),
                after=("router",),
                channel=EMPTY_CHANNEL,
            ),
            "hybrid": DagNode(
                IdentityStage(),
                after=("router",),
                channel=HYBRID_CHANNEL,
            ),
            "errors": DagNode(
                IdentityStage(),
                after=("router",),
                channel=ERROR_CHANNEL,
            ),
        }
    )


def _run(pdf_bytes: bytes, parent_id: str) -> list[object]:
    return list(
        run_pipeline(_build_pipeline(), iter([WorkUnit(payload=pdf_bytes, parent_id=parent_id)]))
    )


def _split(
    items: Iterable[object],
) -> tuple[
    list[WorkUnit[PageResult]],
    list[WorkUnit[Page]],
    list[WorkUnit[PageResult]],
    list[ErrorEnvelope[object]],
]:
    fast_results: list[WorkUnit[PageResult]] = []
    hybrid_passthroughs: list[WorkUnit[Page]] = []
    empty_results: list[WorkUnit[PageResult]] = []
    errors: list[ErrorEnvelope[object]] = []
    for item in items:
        if isinstance(item, ErrorEnvelope):
            errors.append(item)
        elif isinstance(item, WorkUnit):
            if isinstance(item.payload, PageResult):
                if item.payload.route == "FAST":
                    fast_results.append(item)
                elif item.payload.route == "EMPTY":
                    empty_results.append(item)
                else:
                    raise AssertionError(f"unexpected PageResult route: {item.payload.route}")
            elif isinstance(item.payload, Page):
                hybrid_passthroughs.append(item)
            else:
                raise AssertionError(
                    f"unexpected payload type in output: {type(item.payload).__name__}"
                )
        else:
            raise AssertionError(f"unexpected output item: {type(item).__name__}")
    return fast_results, hybrid_passthroughs, empty_results, errors


@pytest.mark.parametrize("shard_pages", [5000, 2], ids=["unsharded", "sharded"])
@pytest.mark.parametrize("pdf_path,page_count", [(MICROSOFT, 10), (BOOLQ, 13), (CROPBOX, 7)])
def test_pipeline_emits_one_item_per_page(
    pdf_path: Path, page_count: int, shard_pages: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every page survives routing, with global identity preserved across shards."""
    monkeypatch.setenv("CHOWDER_SHARD_PAGES", str(shard_pages))
    fast, hybrid, empty, errors = _split(_run(pdf_path.read_bytes(), parent_id=pdf_path.stem))

    assert errors == [], f"unexpected errors: {errors}"
    pages = fast + hybrid + empty
    assert len(pages) == page_count
    assert sorted(unit.metadata["page_number"] for unit in pages) == list(range(1, page_count + 1))


@pytest.mark.parametrize("pdf_path", [MICROSOFT, BOOLQ])
def test_pipeline_produces_some_fast_results_on_each_pdf(pdf_path: Path) -> None:
    """These fixtures are expected to yield at least one FAST PageResult; an empty
    result indicates an upstream regression for the fixture."""
    out = _run(pdf_path.read_bytes(), parent_id=pdf_path.stem)
    fast, _, _, errors = _split(out)
    assert errors == []
    assert fast, (
        f"Expected ≥1 FAST-routed PageResult on {pdf_path.name}; got none. "
        "Either the triage CNN is broken or the pipeline wiring is."
    )


def test_fast_results_have_non_empty_content() -> None:
    out = _run(BOOLQ.read_bytes(), parent_id=BOOLQ.stem)
    fast, _, _, errors = _split(out)
    assert errors == []
    assert fast, "expected FAST results to exercise the assertions below"

    for unit in fast:
        result = unit.payload
        assert result.content, f"FAST-routed page seq={unit.sequence} emitted empty PageResult"
        for block in result.content:
            assert block.kind in ("text", "section_header")
            assert block.text.strip(), "empty ContentBlock.text slipped through"


def test_fast_results_share_parent_id_for_grouping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every emitted page in this unsharded fixture must share the parent document
    unit ID so ReducerStage can collect the pages. The WorkUnit receives its
    unit_id before DecomposeStage; children inherit it as their parent_id."""
    monkeypatch.setenv("CHOWDER_SHARD_PAGES", "5000")
    out = _run(BOOLQ.read_bytes(), parent_id=BOOLQ.stem)
    fast, hybrid, empty, errors = _split(out)
    assert errors == []

    all_units = fast + hybrid + empty
    assert all_units, "expected some pages from the pipeline"
    parent_ids = {unit.parent_id for unit in all_units}
    assert len(parent_ids) == 1, f"all pages from one doc must share parent_id; got {parent_ids}"


def test_fast_results_record_worker_metadata() -> None:
    """Each PageResult carries a worker_id + elapsed_s for observability."""
    out = _run(BOOLQ.read_bytes(), parent_id=BOOLQ.stem)
    fast, _, _, errors = _split(out)
    assert errors == []
    assert fast, "expected FAST results to exercise the assertions below"

    for unit in fast:
        result = unit.payload
        assert result.worker_id.startswith("fast-")
        assert result.elapsed_s > 0.0


@pytest.mark.parametrize("shard_pages", [5000, 2], ids=["unsharded", "sharded"])
@pytest.mark.parametrize(
    "page_number,anchors",
    [
        (2, ("non-factoid information", "2 Related Work", "Yes/No questions make up a subset")),
        (
            3,
            (
                "studied area of research",
                "3 The BoolQ Dataset",
                "An example in our dataset",
                "We include the article title",
                "3.1 Data Collection",
                "We gather data",
            ),
        ),
    ],
)
def test_boolq_fast_reading_order(
    page_number: int, anchors: tuple[str, ...], shard_pages: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read the left column before the right, including page 3's continued sentence."""
    monkeypatch.setenv("CHOWDER_SHARD_PAGES", str(shard_pages))
    fast, _, _, errors = _split(_run(BOOLQ.read_bytes(), parent_id=BOOLQ.stem))
    assert errors == []
    pages = {unit.metadata["page_number"]: unit.payload for unit in fast}
    assert page_number in pages, f"BoolQ page {page_number} must exercise the FAST route"
    text = " ".join(" ".join(block.text.split()) for block in pages[page_number].content)
    for anchor in anchors:
        assert text.count(anchor) == 1, f"missing or ambiguous reading-order anchor: {anchor}"
    positions = [text.index(anchor) for anchor in anchors]
    assert positions == sorted(positions), "text crossed columns or reordered section headings"


@pytest.mark.parametrize("shard_pages", [5000, 1], ids=["unsharded", "sharded"])
def test_pipeline_preserves_empty_pages(shard_pages: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHOWDER_SHARD_PAGES", str(shard_pages))
    with pdfium_lock(), pdfium.PdfDocument(str(BOOLQ)) as source, pdfium.PdfDocument.new() as doc:
        doc.import_pages(source, [1])
        doc.new_page(612.0, 792.0).close()
        buf = io.BytesIO()
        doc.save(buf)

    fast, hybrid, empty, errors = _split(_run(buf.getvalue(), parent_id="text-and-empty"))
    assert errors == []
    assert hybrid == []
    assert len(fast) == len(empty) == 1
    assert fast[0].metadata["page_number"] == 1
    assert fast[0].payload.content
    assert empty[0].metadata["page_number"] == 2
    assert empty[0].payload.content == ()


def test_pipeline_handles_malformed_pdf_without_crashing() -> None:
    """A corrupt doc → DecomposeStage wraps it in an ErrorEnvelope →
    PageRouterStage forwards it on the ERROR channel → IdentityStage
    passes it through. Nothing crashes; the envelope reaches the sink."""
    out = _run(b"NOT A PDF AT ALL", parent_id="corrupt-doc")
    fast, hybrid, empty, errors = _split(out)

    assert fast == []
    assert hybrid == []
    assert empty == []
    assert len(errors) == 1
    assert errors[0].stage_name == "DecomposeStage"
