"""Native and Python geometry consumers share one layout-ownership tolerance."""

import pytest
from chowder import _native
from chowder.pdf.bbox import HERON_CENTROID_SLACK_PX, bbox_contains_centroid_of


@pytest.mark.parametrize(
    "center, claimed", [(-1.01, False), (-1, True), (0, True), (11, True), (11.01, False)]
)
def test_layout_partition_and_public_predicate_agree_at_slack_boundary(center, claimed):
    assert HERON_CENTROID_SLACK_PX == _native.HERON_CENTROID_SLACK_PX == 1.0
    region = (0.0, 0.0, 10.0, 10.0)
    span = (center, 5.0, center, 5.0)
    assert bbox_contains_centroid_of(region, span, tol=HERON_CENTROID_SLACK_PX) is claimed
    assert _native.partition_spans_by_region([region], [span]) == [0 if claimed else -1]


def test_overlapping_regions_claim_each_span_once():
    regions = [(0.0, 0.0, 10.0, 10.0), (5.0, 0.0, 15.0, 10.0)]
    spans = [(7.0, 4.0, 9.0, 6.0), (30.0, 4.0, 32.0, 6.0)]
    assert _native.partition_spans_by_region(regions, spans) == [0, -1]
