"""``PageRouterStage`` unit tests.

Covers:
- FAST triage   → ``Tagged(FAST_CHANNEL, ...)``
- HYBRID triage → ``Tagged(HYBRID_CHANNEL, ...)``
- SCAN triage   → ``Tagged(HYBRID_CHANNEL, ...)`` (collapsed into HYBRID)
- EMPTY triage  → ``Tagged(EMPTY_CHANNEL, ...)``
- Missing/invalid ``metadata["triage"]`` → ``Tagged(ERROR_CHANNEL, ErrorEnvelope)``
- Upstream ``ErrorEnvelope`` forwarded on the error channel, not mis-routed
- WorkUnit identity preserved across the Tag wrapper
"""

from __future__ import annotations

from chowder.pdf.stages import (
    EMPTY_CHANNEL,
    ERROR_CHANNEL,
    FAST_CHANNEL,
    HYBRID_CHANNEL,
    PageRouterStage,
    TriageDecision,
)
from chowder.pdf.types import Page, PageClass
from chowder.pipeline import ErrorEnvelope, Tagged, WorkUnit


def _page_unit(*, label: PageClass | None = PageClass.FAST) -> WorkUnit[Page]:
    """A synthetic single-page WorkUnit with an attached triage decision.

    Pass ``label=None`` to simulate upstream that forgot to attach the
    decision (the programmer-error path).
    """
    payload = Page(pdf_bytes=b"%PDF-1.4\n%mock")  # bytes aren't opened by the router
    metadata: dict = {}
    if label is not None:
        if label in (PageClass.FAST, PageClass.HYBRID):
            metadata["triage"] = TriageDecision(
                label=label,
                source="cnn",
                routing_prob=0.42 if label == PageClass.HYBRID else 0.03,
                threshold=0.249,
                model_version="triage-cnn-v2",
            )
        else:
            # EMPTY / SCAN come from the pdfium pre-check
            metadata["triage"] = TriageDecision(
                label=label,
                source="pdfium_empty" if label == PageClass.EMPTY else "pdfium_scan",
            )
    return WorkUnit(
        payload=payload,
        parent_id="doc",
        sequence=0,
        total_in_parent=1,
        metadata=metadata,
    )


def test_fast_triage_routes_to_fast_channel() -> None:
    stage = PageRouterStage()
    unit = _page_unit(label=PageClass.FAST)
    out = list(stage.run([unit]))

    assert len(out) == 1
    assert isinstance(out[0], Tagged)
    assert out[0].channel == FAST_CHANNEL
    assert out[0].value is unit


def test_hybrid_triage_routes_to_hybrid_channel() -> None:
    stage = PageRouterStage()
    unit = _page_unit(label=PageClass.HYBRID)
    out = list(stage.run([unit]))

    assert len(out) == 1
    assert isinstance(out[0], Tagged)
    assert out[0].channel == HYBRID_CHANNEL
    assert out[0].value is unit


def test_scan_triage_routes_to_hybrid_channel() -> None:
    """SCAN routes through HYBRID. OCR targeting can choose regional candidates
    or the full-page short circuit when text is absent or replaceable."""
    stage = PageRouterStage()
    unit = _page_unit(label=PageClass.SCAN)
    out = list(stage.run([unit]))

    assert len(out) == 1
    assert out[0].channel == HYBRID_CHANNEL
    assert out[0].value is unit


def test_empty_triage_routes_to_empty_channel() -> None:
    stage = PageRouterStage()
    unit = _page_unit(label=PageClass.EMPTY)
    out = list(stage.run([unit]))

    assert len(out) == 1
    assert out[0].channel == EMPTY_CHANNEL
    assert out[0].value is unit


def test_missing_triage_metadata_emits_error_envelope() -> None:
    stage = PageRouterStage()
    bad = _page_unit(label=None)
    out = list(stage.run([bad]))

    assert len(out) == 1
    assert isinstance(out[0], Tagged)
    assert out[0].channel == ERROR_CHANNEL
    env = out[0].value
    assert isinstance(env, ErrorEnvelope)
    assert env.stage_name == "PageRouterStage"
    assert "triage" in str(env.exception).lower()


def test_upstream_envelope_routed_to_error_channel() -> None:
    stage = PageRouterStage()
    upstream_env: ErrorEnvelope[WorkUnit[bytes]] = ErrorEnvelope(
        item=WorkUnit(payload=b"bogus", parent_id="bad"),
        exception=RuntimeError("upstream decompose failed"),
        stage_name="DecomposeStage",
    )
    out = list(stage.run([upstream_env]))

    assert len(out) == 1
    assert isinstance(out[0], Tagged)
    assert out[0].channel == ERROR_CHANNEL
    assert out[0].value is upstream_env


def test_mixed_stream_routes_each_item_independently() -> None:
    stage = PageRouterStage()
    fast = _page_unit(label=PageClass.FAST)
    hybrid = _page_unit(label=PageClass.HYBRID)
    bad = _page_unit(label=None)
    envelope: ErrorEnvelope[WorkUnit[bytes]] = ErrorEnvelope(
        item=WorkUnit(payload=b"x", parent_id="x"),
        exception=RuntimeError("boom"),
        stage_name="DecomposeStage",
    )

    out = list(stage.run([fast, hybrid, bad, envelope]))
    channels = [t.channel for t in out]

    assert channels == [FAST_CHANNEL, HYBRID_CHANNEL, ERROR_CHANNEL, ERROR_CHANNEL]


def test_triage_metadata_preserved_on_routed_unit() -> None:
    """Downstream Stages (FastParseStage, HybridWorker) may want the
    original triage decision; the router must not strip it."""
    stage = PageRouterStage()
    unit = _page_unit(label=PageClass.FAST)
    out = list(stage.run([unit]))

    routed = out[0].value
    assert "triage" in routed.metadata
    assert isinstance(routed.metadata["triage"], TriageDecision)
