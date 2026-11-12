from __future__ import annotations

from chowder.arrow._manifest import ManifestCapability, source_may_match

MEDIA = ManifestCapability(
    integer_fields=frozenset({"window_count"}), number_fields=frozenset({"duration_s"})
)


def test_manifest_comparisons_and_conjunctions() -> None:
    facts = {"duration_s": 12.5, "window_count": 3}
    assert source_may_match(MEDIA, facts, [("duration_s", ">", 12), ("window_count", "=", 3)])
    assert not source_may_match(MEDIA, facts, [("duration_s", "<=", 12)])
    assert not source_may_match(MEDIA, facts, [("duration_s", ">=", 20), ("duration_s", "<=", 10)])


def test_manifest_unknown_and_unsupported_fall_open() -> None:
    # Missing = probe unavailable; never prune. ``!=`` is deliberately outside the initial
    # vocabulary and remains DataFusion's responsibility.
    assert source_may_match(MEDIA, {}, [("duration_s", "<", 5)])
    assert source_may_match(MEDIA, {"duration_s": 5.0}, [("duration_s", "!=", 5)])
    assert source_may_match(MEDIA, {"duration_s": 5.0}, [("duration_s", "<", "five")])
    assert source_may_match(MEDIA, {"duration_s": 5.0}, [("content", "=", 1)])
    assert not MEDIA.supports("duration_s", "!=")
    assert not MEDIA.supports("content", "=")


def test_manifest_sql_null_rejects_comparisons() -> None:
    # A present None is an authoritative SQL NULL, unlike a missing/unavailable fact.
    assert not source_may_match(MEDIA, {"duration_s": None}, [("duration_s", ">=", 0)])


def test_integer_manifest_rejects_unsafe_coercions() -> None:
    facts = {"window_count": 3}
    assert source_may_match(MEDIA, facts, [("window_count", "=", 3.0)])
    assert source_may_match(MEDIA, facts, [("window_count", "<", 3.5)])
    assert source_may_match(MEDIA, facts, [("window_count", "=", True)])
