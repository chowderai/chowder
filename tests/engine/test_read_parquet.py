"""``read_parquet('glob')`` — DataFusion's NATIVE Parquet reader as a table function.

The most-native of the tabular sources: a `ParquetFormat` `ListingTable` (the same native builder
`read_json`/`read_csv` use — one `build_native_listing_table(kind, …)`, a different `FileFormat`).
Parquet carries its own typed schema, so columns/types come from the file (no inference), and
— unique among the tabular readers — its row-group statistics give **predicate pushdown** (a `WHERE`
prunes whole row groups). These tests pin the end-to-end SQL behavior + the pushdown.
"""

from __future__ import annotations

import math
from pathlib import Path

import chowder
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def _write(path: Path, table: pa.Table, **kw) -> None:
    pq.write_table(table, path, **kw)


def _types(tbl) -> dict[str, str]:
    return {f.name: str(f.type) for f in tbl.schema}


def _is_string(t: str) -> bool:
    # DataFusion may read parquet UTF-8 as string / string_view / large_string depending on version.
    return t in ("string", "string_view", "large_string")


def test_read_parquet_typed_columns(tmp_path: Path) -> None:
    """The file's own typed schema flows through — no inference. int64 + string columns."""
    _write(tmp_path / "t.parquet", pa.table({"a": [1, 2], "b": ["x", "y"]}))
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT * FROM read_parquet('{tmp_path}/t.parquet')").to_arrow_table()
    t = _types(tbl)
    assert t["a"] == "int64"
    assert _is_string(t["b"])
    assert tbl.column("a").to_pylist() == [1, 2]
    assert tbl.column("b").to_pylist() == ["x", "y"]


def test_read_parquet_preserves_types(tmp_path: Path) -> None:
    """Parquet is typed at rest — int / float / bool / string round-trip without inference."""
    table = pa.table(
        {
            "i": pa.array([1, 2], pa.int32()),
            "f": pa.array([1.5, 2.5], pa.float64()),
            "ok": pa.array([True, False], pa.bool_()),
            "s": pa.array(["a", "b"], pa.string()),
        }
    )
    _write(tmp_path / "t.parquet", table)
    with chowder.Engine() as engine:
        t = _types(
            engine.sql(f"SELECT * FROM read_parquet('{tmp_path}/t.parquet')").to_arrow_table()
        )
    assert t["i"] == "int32"
    assert t["f"] == "double"
    assert t["ok"] == "bool"
    assert _is_string(t["s"])


def test_read_parquet_projection_and_predicate_pushdown(tmp_path: Path) -> None:
    """The native reader composes with WHERE + a column projection (pushed into the scan)."""
    _write(tmp_path / "p.parquet", pa.table({"a": [1, 20, 5], "b": [20, 31, 5]}))
    with chowder.Engine() as engine:
        rows = (
            engine.sql(f"SELECT a FROM read_parquet('{tmp_path}/p.parquet') WHERE b > 25")
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"a": 20}]


def test_read_parquet_predicate_pushdown_prunes_row_groups(tmp_path: Path) -> None:
    """Parquet's bonus over json/csv: a `WHERE` is pushed to the scan as a `predicate=` (row-group
    pruning by the file stats) — the plan carries it, which the stat-less json/csv readers can't
    do. Written with a small row-group size so pruning is meaningful."""
    _write(
        tmp_path / "big.parquet",
        pa.table({"a": list(range(1000)), "b": [i % 7 for i in range(1000)]}),
        row_group_size=100,
    )
    with chowder.Engine() as engine:
        q = f"SELECT a FROM read_parquet('{tmp_path}/big.parquet') WHERE a > 950"
        plan = engine._session.physical_plan_string(q)
        rows = engine.sql(q).to_arrow_table().to_pylist()
    assert "file_type=parquet" in plan
    assert "predicate=" in plan, "parquet pushes the WHERE into the scan for row-group pruning"
    assert [r["a"] for r in rows] == list(range(951, 1000))


def test_read_parquet_glob_over_multiple_files(tmp_path: Path) -> None:
    """A glob reads every matching file into one table; aggregates span all files."""
    _write(tmp_path / "f1.parquet", pa.table({"v": [1]}))
    _write(tmp_path / "f2.parquet", pa.table({"v": [2, 3]}))
    with chowder.Engine() as engine:
        row = (
            engine.sql(
                f"SELECT count(*) AS n, sum(v) AS s FROM read_parquet('{tmp_path}/f*.parquet')"
            )
            .to_arrow_table()
            .to_pylist()[0]
        )
    assert row == {"n": 3, "s": 6}


def test_read_parquet_bare_path_matches_function(tmp_path: Path) -> None:
    """`SELECT * FROM '.../*.parquet'` routes to read_parquet by extension — same rows as the fn."""
    _write(tmp_path / "b.parquet", pa.table({"a": [1, 3], "b": [2, 4]}))
    with chowder.Engine() as engine:
        fn_sql = f"SELECT * FROM read_parquet('{tmp_path}/b.parquet') ORDER BY a"
        via_fn = engine.sql(fn_sql).to_arrow_table()
        via_bare = engine.sql(f"SELECT * FROM '{tmp_path}/b.parquet' ORDER BY a").to_arrow_table()
    assert via_fn.to_pylist() == via_bare.to_pylist()
    assert via_fn.to_pylist() == [{"a": 1, "b": 2}, {"a": 3, "b": 4}]


def test_read_parquet_count_star(tmp_path: Path) -> None:
    _write(tmp_path / "c.parquet", pa.table({"i": list(range(5))}))
    with chowder.Engine() as engine:
        n = (
            engine.sql(f"SELECT count(*) AS n FROM read_parquet('{tmp_path}/c.parquet')")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
    assert n == 5


def test_read_parquet_limit(tmp_path: Path) -> None:
    _write(tmp_path / "l.parquet", pa.table({"i": list(range(50))}))
    with chowder.Engine() as engine:
        tbl = engine.sql(
            f"SELECT i FROM read_parquet('{tmp_path}/l.parquet') LIMIT 3"
        ).to_arrow_table()
    assert tbl.num_rows == 3


def test_read_parquet_composes_with_group_by(tmp_path: Path) -> None:
    """The native source is an ordinary table — composes in GROUP BY / aggregate positions."""
    _write(tmp_path / "g.parquet", pa.table({"level": ["ERROR", "INFO", "ERROR"], "n": [1, 2, 4]}))
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                f"SELECT level, sum(n) AS total FROM read_parquet('{tmp_path}/g.parquet') "
                "GROUP BY level ORDER BY level"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"level": "ERROR", "total": 5}, {"level": "INFO", "total": 2}]


def test_engine_read_parquet_method(tmp_path: Path) -> None:
    _write(tmp_path / "e.parquet", pa.table({"a": [1, 2]}))
    with chowder.Engine() as engine:
        tbl = engine.read_parquet(f"{tmp_path}/e.parquet").to_arrow_table()
    assert tbl.column("a").to_pylist() == [1, 2]
    assert tbl.num_rows == 2


def test_read_parquet_no_match_is_empty(tmp_path: Path) -> None:
    """A glob matching no files is an empty result (0 rows) — the Chowder reader contract."""
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT * FROM read_parquet('{tmp_path}/nope*.parquet')").to_arrow_table()
        n = (
            engine.sql(f"SELECT count(*) AS n FROM read_parquet('{tmp_path}/nope*.parquet')")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
    assert tbl.num_rows == 0
    assert n == 0


def test_read_parquet_single_file_no_glob(tmp_path: Path) -> None:
    """A bare single-file path (no glob metacharacter) reads that one file."""
    _write(tmp_path / "single.parquet", pa.table({"a": [42]}))
    with chowder.Engine() as engine:
        rows = (
            engine.sql(f"SELECT a FROM read_parquet('{tmp_path}/single.parquet')")
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"a": 42}]


def test_read_parquet_hf_resolves_to_native_listing(tmp_path: Path, monkeypatch) -> None:
    """`read_parquet('hf://…')` resolves the hf glob to https URLs via HfFileSystem, then reads
    them through the native `ListingTable` — the hf peer of the s3 path. `.parquet` is reader-owned
    (routes to read_parquet, NOT the dataset API), so a specific parquet file reads directly.
    `resolve_hf_source` is mocked to local ``file://`` URLs (no HF network)."""
    from chowder.engine._backends import SourceRegistry

    _write(tmp_path / "a.parquet", pa.table({"a": [1, 2], "b": ["x", "y"]}))
    urls = [f"file://{tmp_path}/a.parquet"]
    monkeypatch.setattr(SourceRegistry, "resolve_hf_source", lambda self, kind, glob: urls)

    with chowder.Engine() as engine:
        tbl = engine.sql(
            "SELECT * FROM read_parquet('hf://datasets/org/repo/a.parquet')"
        ).to_arrow_table()
    assert tbl.column("a").to_pylist() == [1, 2]
    assert tbl.column("b").to_pylist() == ["x", "y"]


def test_read_parquet_hf_empty_resolution_is_empty(tmp_path: Path, monkeypatch) -> None:
    """An hf:// glob that resolves to no files is an empty result (0 rows), not an error."""
    from chowder.engine._backends import SourceRegistry

    monkeypatch.setattr(SourceRegistry, "resolve_hf_source", lambda self, kind, glob: [])
    with chowder.Engine() as engine:
        tbl = engine.sql(
            "SELECT * FROM read_parquet('hf://buckets/ns/name/nope/*.parquet')"
        ).to_arrow_table()
    assert tbl.num_rows == 0


@pytest.mark.parametrize("directory", [False, True])
def test_read_parquet_orders_multi_file_struct_projection_by_an_unselected_column(
    tmp_path: Path,
    directory: bool,
) -> None:
    """The ``read_json`` sort-pushdown case for Parquet, whose files do carry statistics: two
    files, two struct fields projected, ``ORDER BY`` a column that isn't selected. DataFusion 54.0
    read the sort column's per-file statistics at its projected position and panicked."""
    pq.write_table(
        pa.table({"fields": [{"route": "infer", "start": "x"}], "message": ["b"]}),
        tmp_path / "1.parquet",
    )
    pq.write_table(
        pa.table({"fields": [{"route": "embed", "start": "y"}], "message": ["a"]}),
        tmp_path / "2.parquet",
    )
    source = f"{tmp_path}/" if directory else f"{tmp_path}/*.parquet"
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                "SELECT fields.route AS r, fields.start AS s "
                f"FROM read_parquet('{source}') ORDER BY message"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"r": "embed", "s": "y"}, {"r": "infer", "s": "x"}]


@pytest.mark.parametrize("dtype", [pa.float32(), pa.float64()])
@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("layout", ["file", "row_group", "page"])
def test_parquet_nan_filters_match_memory(tmp_path: Path, dtype, external, layout) -> None:
    path = tmp_path / "values.parquet"
    values = [3.0, math.nan, -math.nan, 2.0]
    if layout != "file":
        values.extend([-20.0, 20.0, None, 0.0])
    memory = pa.table({"id": range(len(values)), "v": pa.array(values, dtype)})
    options = {
        "file": {},
        "row_group": {"row_group_size": 4},
        "page": {
            "write_page_index": True,
            "data_page_size": 1,
            "write_batch_size": 4,
            "use_dictionary": False,
        },
    }
    _write(path, memory, **options[layout])
    with chowder.Engine() as engine:
        source = f"read_parquet('{path}')"
        if external:
            engine.sql(f"CREATE EXTERNAL TABLE samples STORED AS PARQUET LOCATION '{path}'").close()
            source = "samples"
        for predicate in ("v > 10", "v >= 10", "v < -10", "v = 'NaN'::double", "v >= 2"):
            query = f"SELECT id FROM {{}} WHERE {predicate} ORDER BY id"
            expected = engine.sql(query.format("memory")).to_arrow_table()
            assert engine.sql(query.format(source)).to_arrow_table().equals(expected), predicate


@pytest.mark.parametrize("dtype", [pa.float32(), pa.float64()])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("collect", ["true", "false"])
def test_parquet_nan_is_not_constant(tmp_path: Path, dtype, sign, collect) -> None:
    path = tmp_path / "values.parquet"
    _write(path, pa.table({"v": pa.array([math.copysign(math.nan, sign), 1.5], dtype)}))
    with chowder.Engine() as engine:
        engine.sql(f"SET datafusion.execution.collect_statistics = {collect}").close()
        engine.sql(f"CREATE EXTERNAL TABLE samples STORED AS PARQUET LOCATION '{path}'").close()
        for source in (f"read_parquet('{path}')", "samples"):
            values = engine.sql(f"SELECT v FROM {source}").to_arrow_table().column("v")
            nan, finite = values.to_pylist()
            assert math.isnan(nan) and math.copysign(1.0, nan) == sign
            assert finite == 1.5


@pytest.mark.parametrize("dtype", [pa.float32(), pa.float64()])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_external_parquet_float_extrema_match_row_scan(tmp_path: Path, dtype, sign: float) -> None:
    path = tmp_path / "values.parquet"
    _write(path, pa.table({"v": pa.array([3.0, math.copysign(math.nan, sign), 2.0, None], dtype)}))
    results = []
    for collect in ("true", "false"):
        with chowder.Engine() as engine:
            engine.sql(f"SET datafusion.execution.collect_statistics = {collect}").close()
            engine.sql(f"CREATE EXTERNAL TABLE samples STORED AS PARQUET LOCATION '{path}'").close()
            result = engine.sql("SELECT MIN(v) AS lo, MAX(v) AS hi FROM samples").to_arrow_table()
            results.append(result.to_pylist()[0])

    finite, nan = ("hi", "lo") if sign < 0 else ("lo", "hi")
    assert results[0][finite] == results[1][finite] == (3.0 if sign < 0 else 2.0)
    assert all(math.isnan(row[nan]) and math.copysign(1.0, row[nan]) == sign for row in results)


def test_parquet_nan_keeps_integer_and_null_pruning(tmp_path: Path) -> None:
    path = tmp_path / "values.parquet"
    table = pa.table({"i": range(6), "v": [math.nan, 1.5, None, None, 1.5, math.nan]})
    _write(path, table, row_group_size=2)
    query = f"SELECT i FROM read_parquet('{path}') WHERE i >= 2 AND v > 10"
    with chowder.Engine() as engine:
        assert engine.sql(query).to_arrow_table().column("i").to_pylist() == [5]
        plan = engine.sql(f"EXPLAIN ANALYZE {query}").to_arrow_table()
    assert "row_groups_pruned_statistics=3 total → 1 matched" in plan.column("plan")[0].as_py()


def test_external_parquet_integer_extrema_and_count_still_use_footer(tmp_path: Path) -> None:
    path = tmp_path / "values.parquet"
    _write(path, pa.table({"f": [math.nan, 1.0, 2.0], "i": [3, None, 2]}))
    with chowder.Engine() as engine:
        engine.sql("SET datafusion.execution.collect_statistics = true").close()
        engine.sql(f"CREATE EXTERNAL TABLE samples STORED AS PARQUET LOCATION '{path}'").close()
        query = "SELECT MIN(i) AS lo, MAX(i) AS hi, COUNT(f) AS n FROM samples"
        assert engine.sql(query).to_arrow_table().to_pylist() == [{"lo": 2, "hi": 3, "n": 3}]
        assert "PlaceholderRowExec" in engine.sql(query).explain()


@pytest.mark.parametrize("progress", [False, "json"])
def test_saved_external_parquet_aggregate_keeps_nullable_schema(
    tmp_path: Path, progress: bool | str
) -> None:
    path = tmp_path / "values.parquet"
    _write(path, pa.table({"v": pa.array([1, 2], pa.int64())}))
    with chowder.Engine(progress=progress) as engine:
        engine.sql("SET datafusion.execution.collect_statistics = true").close()
        engine.sql(f"CREATE EXTERNAL TABLE samples STORED AS PARQUET LOCATION '{path}'").close()
        relation = engine.sql("SELECT MIN(v) AS m FROM samples")
        assert "PlaceholderRowExec" in relation.explain()
        first = relation.to_arrow_table()
        schema = pa.schema([pa.field("m", pa.int64(), nullable=True)])
        assert relation.schema == first.schema == schema
        assert first.to_pylist() == [{"m": 1}]

        replacement = tmp_path / "replacement.parquet"
        _write(replacement, pa.table({"v": pa.array([None, None], pa.int64())}))
        replacement.replace(path)

        second = relation.to_arrow_table()
        assert second.schema == schema
        assert second.to_pylist() == [{"m": None}]

        (batch,) = list(relation)
        assert batch.schema == schema
        assert batch.to_pylist() == [{"m": None}]

        with pa.RecordBatchReader.from_stream(relation) as reader:
            assert reader.schema == schema
            streamed = reader.read_all()
        assert streamed.schema == schema
        assert streamed.to_pylist() == [{"m": None}]
