"""FAST pipeline integration with identity placeholders for the other channels.

Verify nonempty FAST results, preserved parent identity and complete page accounting.
Model-dependent cases require access to the managed triage artifact.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

import pytest
from chowder._native import run_pipeline
from chowder.pdf.stages import (
    ERROR_CHANNEL,
    FAST_CHANNEL,
    HYBRID_CHANNEL,
    DecomposeStage,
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

FORM_11K = DATA_DIR / "synthetic-text-10-pages.pdf"
RECSYS = DATA_DIR / "synthetic-cropbox-7-pages.pdf"


def _build_pipeline() -> Pipeline:
    """The canonical FAST-path pipeline. HYBRID + ERROR channels get
    placeholder IdentityStages so every Tagged output has a consumer
    (an unsubscribed channel's output is dropped, so a mis-wired DAG loses rows silently)."""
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
    list[ErrorEnvelope[object]],
]:
    fast_results: list[WorkUnit[PageResult]] = []
    hybrid_passthroughs: list[WorkUnit[Page]] = []
    errors: list[ErrorEnvelope[object]] = []
    for item in items:
        if isinstance(item, ErrorEnvelope):
            errors.append(item)
        elif isinstance(item, WorkUnit):
            if isinstance(item.payload, PageResult):
                fast_results.append(item)
            elif isinstance(item.payload, Page):
                hybrid_passthroughs.append(item)
            else:
                raise AssertionError(
                    f"unexpected payload type in output: {type(item.payload).__name__}"
                )
        else:
            raise AssertionError(f"unexpected output item: {type(item).__name__}")
    return fast_results, hybrid_passthroughs, errors


def test_recsys_pipeline_emits_one_item_per_page() -> None:
    """Every input page produces exactly one downstream item (either a
    FastParseStage PageResult or a passthrough Page on the HYBRID
    channel). No silent drops."""
    out = _run(RECSYS.read_bytes(), parent_id=RECSYS.stem)
    fast, hybrid, errors = _split(out)

    assert errors == [], f"unexpected errors: {errors}"
    assert len(fast) + len(hybrid) == 7, (
        f"Recsys has 7 pages; got {len(fast)} fast + {len(hybrid)} hybrid"
    )


@pytest.mark.parametrize("pdf_path", [FORM_11K, RECSYS])
def test_pipeline_produces_some_fast_results_on_each_pdf(pdf_path: Path) -> None:
    """These fixtures are expected to yield at least one FAST PageResult; an empty
    result indicates an upstream regression for the fixture."""
    out = _run(pdf_path.read_bytes(), parent_id=pdf_path.stem)
    fast, _, errors = _split(out)
    assert errors == []
    assert fast, (
        f"Expected ≥1 FAST-routed PageResult on {pdf_path.name}; got none. "
        "Either the triage CNN is broken or the pipeline wiring is."
    )


def test_fast_results_have_non_empty_content() -> None:
    out = _run(RECSYS.read_bytes(), parent_id=RECSYS.stem)
    fast, _, _ = _split(out)

    for unit in fast:
        result = unit.payload
        assert result.content, f"FAST-routed page seq={unit.sequence} emitted empty PageResult"
        for block in result.content:
            assert block.kind in ("text", "section_header")
            assert block.text.strip(), "empty ContentBlock.text slipped through"


def test_fast_results_share_parent_id_for_grouping() -> None:
    """Every emitted page in this unsharded fixture must share the parent document
    unit ID so ReducerStage can collect the pages. The WorkUnit receives its
    unit_id before DecomposeStage; children inherit it as their parent_id."""
    out = _run(RECSYS.read_bytes(), parent_id=RECSYS.stem)
    fast, hybrid, _ = _split(out)

    all_units = fast + hybrid
    assert all_units, "expected some pages from the pipeline"
    parent_ids = {unit.parent_id for unit in all_units}
    assert len(parent_ids) == 1, f"all pages from one doc must share parent_id; got {parent_ids}"


def test_fast_results_record_worker_metadata() -> None:
    """Each PageResult carries a worker_id + elapsed_s for observability."""
    out = _run(RECSYS.read_bytes(), parent_id=RECSYS.stem)
    fast, _, _ = _split(out)

    for unit in fast:
        result = unit.payload
        assert result.worker_id.startswith("fast-")
        assert result.elapsed_s > 0.0


def test_pipeline_handles_malformed_pdf_without_crashing() -> None:
    """A corrupt doc → DecomposeStage wraps it in an ErrorEnvelope →
    PageRouterStage forwards it on the ERROR channel → IdentityStage
    passes it through. Nothing crashes; the envelope reaches the sink."""
    out = _run(b"NOT A PDF AT ALL", parent_id="corrupt-doc")
    fast, hybrid, errors = _split(out)

    assert fast == []
    assert hybrid == []
    assert len(errors) == 1
    assert errors[0].stage_name == "DecomposeStage"
