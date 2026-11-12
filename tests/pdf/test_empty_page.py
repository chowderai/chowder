"""``EmptyPageStage`` unit tests.

Verifies that:
- A ``WorkUnit[Page]`` flows through unchanged in identity (parent_id,
  sequence, total_in_parent) but with the payload swapped to an empty
  ``PageResult``.
- ``ErrorEnvelope`` items pass through untouched (upstream errors are
  not converted to empty results).
- The emitted ``PageResult.route`` identifies the page as ``EMPTY``;
  downstream code does not infer routing from content or worker IDs.
"""

from __future__ import annotations

from chowder.pdf.stages import EmptyPageStage
from chowder.pdf.types import Page, PageResult
from chowder.pipeline import ErrorEnvelope, WorkUnit


def _page_unit(*, sequence: int = 0, parent_id: str = "doc1") -> WorkUnit[Page]:
    """Minimal WorkUnit[Page] — payload bytes don't matter because
    EmptyPageStage never reads them."""
    return WorkUnit(
        payload=Page(pdf_bytes=b""),
        parent_id=parent_id,
        sequence=sequence,
        total_in_parent=3,
    )


def test_empty_page_stage_emits_empty_page_result() -> None:
    stage = EmptyPageStage()
    unit = _page_unit(sequence=2, parent_id="doc-abc")

    out = list(stage.run([unit]))

    assert len(out) == 1
    item = out[0]
    assert isinstance(item, WorkUnit)
    assert isinstance(item.payload, PageResult)
    assert item.payload.content == ()
    assert item.payload.route == "EMPTY"
    # Identity fields preserved so the reducer sees the page in
    # the right slot.
    assert item.parent_id == "doc-abc"
    assert item.sequence == 2
    assert item.total_in_parent == 3
    # The explicit route is authoritative; worker_id remains telemetry only.
    assert item.payload.worker_id.startswith("empty-")


def test_empty_page_stage_passes_error_envelope_through() -> None:
    stage = EmptyPageStage()
    upstream_error = ErrorEnvelope(
        item=_page_unit(),
        exception=RuntimeError("upstream failed"),
        stage_name="UpstreamStage",
    )

    out = list(stage.run([upstream_error]))

    assert out == [upstream_error]


def test_empty_page_stage_streams_multiple_units_in_order() -> None:
    stage = EmptyPageStage()
    inputs = [_page_unit(sequence=i) for i in range(5)]

    out = list(stage.run(inputs))

    assert len(out) == 5
    assert [u.sequence for u in out] == [0, 1, 2, 3, 4]
    assert all(isinstance(u, WorkUnit) and isinstance(u.payload, PageResult) for u in out)
