"""Plan-shape checks for tabular parallelism and streaming/AI single-partition inputs.

Fix CHOWDER_TARGET_PARTITIONS for machine-independent assertions. Round-robin remains
enabled for analytical work but is stripped directly above streaming Python sources.
See test_round_robin_streaming.py and src/session/python.rs.
"""

from __future__ import annotations

import os

import chowder
import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import pytest


def _write_parquet(dirpath, n_files=4, rows=2000):
    dirpath.mkdir(parents=True, exist_ok=True)
    for i in range(n_files):
        pq.write_table(
            pa.table({"k": list(range(rows)), "v": list(range(rows))}),
            dirpath / f"part-{i}.parquet",
        )
    return pads.dataset(str(dirpath), format="parquet")


def test_parquet_source_groupby_parallelizes(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")
    facts = _write_parquet(tmp_path / "pq")  # noqa: F841 — in-scope → register_listing (file-groups)
    with chowder.Engine() as e:
        plan = e.sql("SELECT k, count(*) c FROM facts GROUP BY k").explain()
    assert "RepartitionExec: partitioning=Hash" in plan, plan
    assert "FinalPartitioned" in plan, plan


def test_inscope_frame_groupby_parallelizes(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")
    monkeypatch.setenv("CHOWDER_MIN_PARTITION_ROWS", "1")  # force the split on this tiny frame
    t = pa.table({"a": list(range(200)), "b": list(range(200))})  # noqa: F841 — in-scope
    with chowder.Engine() as e:
        plan = e.sql("SELECT a, count(*) c FROM t GROUP BY a").explain()
    assert "RepartitionExec: partitioning=Hash" in plan, plan
    assert "FinalPartitioned" in plan, plan
    # the aggregate path is NOT order-preserving (and DuckDB doesn't preserve it either): the rule
    # must leave it on the unordered parallel merge, NOT wrap it in OrderedCoalesceExec.
    assert "OrderedCoalesceExec" not in plan, plan


@pytest.mark.parametrize("n", [10, 13, 200])
def test_inscope_scan_preserves_input_order(tmp_path, monkeypatch, n: int) -> None:
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")
    monkeypatch.setenv("CHOWDER_MIN_PARTITION_ROWS", "1")  # force the split on this tiny frame
    # Ordered merging must preserve input order for multi-partition MemTable scans/filters.
    t = pa.table({"i": list(range(n)), "v": list(range(n))})  # noqa: F841 — in-scope
    with chowder.Engine() as e:
        plan = e.sql("SELECT i FROM t").explain()
        assert "OrderedCoalesceExec" in plan, plan
        got = e.sql("SELECT i FROM t").to_arrow_table()["i"].to_pylist()
        assert got == list(range(n)), got[:20]
        kept = e.sql("SELECT i FROM t WHERE i % 3 = 0").to_arrow_table()["i"].to_pylist()
    assert kept == [i for i in range(n) if i % 3 == 0], kept[:20]


def test_small_frame_below_floor_stays_single_partition(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")
    monkeypatch.setenv("CHOWDER_MIN_PARTITION_ROWS", "1000")  # floor > frame size
    # Below the partition floor, keep the scan whole. Aggregates may still request
    # DataFusion hash repartitioning independently.
    t = pa.table({"a": list(range(100)), "b": list(range(100))})  # noqa: F841 — 100 < 1000 floor
    with chowder.Engine() as e:
        scan = e.sql("SELECT a FROM t").explain()
        assert "partitions=1" in scan, scan
        assert "OrderedCoalesceExec" not in scan, scan
        ordered = e.sql("SELECT a FROM t").to_arrow_table()["a"].to_pylist()
    assert ordered == list(range(100)), ordered[:20]


def test_floor_caps_partition_count(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "8")
    monkeypatch.setenv("CHOWDER_MIN_PARTITION_ROWS", "100")
    # 400 rows / 100 floor = 4 partitions, capped below the 8 target — so each partition holds the
    # floor, not 8 slivers of 50. Above the floor, splitting still happens (this is not single).
    t = pa.table({"i": list(range(400))})  # noqa: F841 — in-scope
    with chowder.Engine() as e:
        scan = e.sql("SELECT i FROM t").explain()
    assert "partitions=4" in scan, scan
    assert "OrderedCoalesceExec" in scan, scan


def test_default_target_partitions_is_multicore(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("CHOWDER_TARGET_PARTITIONS", raising=False)
    if (os.cpu_count() or 1) < 2:
        pytest.skip("needs >= 2 cores to observe the multi-core default")
    facts = _write_parquet(tmp_path / "pq")  # noqa: F841
    with chowder.Engine() as e:
        plan = e.sql("SELECT k, count(*) c FROM facts GROUP BY k").explain()
    assert "RepartitionExec: partitioning=Hash" in plan, plan
