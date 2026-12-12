"""Combinations of aliasing, producer ownership, selection and replay."""

import inspect

import chowder
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest


def wrap(data, kind):
    if kind == "manual":
        fragment = next(data.get_fragments())
        return ds.FileSystemDataset([fragment, fragment], data.schema, data.format, data.filesystem)
    if kind == "schema":
        return data.replace_schema(data.schema)
    if kind == "nested":
        return ds.dataset([data, ds.dataset([data])])
    return ds.dataset([data, data])


@pytest.mark.parametrize("kind", ["union", "manual", "nested", "schema"])
@pytest.mark.parametrize("initial", ["zero-groups", "empty-group", "rows"])
@pytest.mark.parametrize("workers", [1, 4])
def test_shared_replay_and_rebind(tmp_path, monkeypatch, kind, initial, workers):
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", str(workers))
    path = tmp_path / "shared.parquet"
    schema = pa.schema({"x": pa.int64()})
    n = 2 if initial == "rows" else 0
    if initial == "zero-groups":
        with pq.ParquetWriter(path, schema):
            pass
    else:
        pq.write_table(pa.table({"x": range(n)}, schema=schema), path)
    copies = 1 if kind == "schema" else 2
    with chowder.Engine() as engine:
        for size in [n, 39, 3]:
            if size != n:
                pq.write_table(pa.table({"x": range(size)}), path, row_group_size=10)
            source = wrap(ds.dataset(path), kind)
            expected = list(range(size)) * copies
            with engine.sql("SELECT x FROM source") as saved:
                assert saved.to_arrow_table()["x"].to_pylist() == expected
                if "cache_metadata" in inspect.signature(source.to_table).parameters:
                    source.to_table(cache_metadata=False)
                assert saved.to_arrow_table()["x"].to_pylist() == expected
            with engine.sql("SELECT count(*) AS n, sum(x) AS total FROM source") as agg:
                assert agg.to_arrow_table().to_pylist() == [
                    {"n": len(expected), "total": sum(expected) if expected else None}
                ]


def test_manifest_controls_selection(tmp_path):
    path = tmp_path / "data.parquet"
    manifest = tmp_path / "_metadata"
    pq.write_table(pa.table({"x": [0, 1]}), path)
    metadata = pq.read_metadata(path)
    metadata.set_file_path(path.name)
    metadata.write_metadata_file(manifest)
    pq.write_table(pa.table({"x": range(8)}), path, row_group_size=2)
    source = ds.parquet_dataset(str(manifest))
    expected = source.to_table()
    assert expected.num_rows == 2
    with chowder.Engine() as engine:
        assert engine.sql("SELECT * FROM source").to_arrow_table().equals(expected)
        assert engine.sql("SELECT count(*) FROM source").to_arrow_table()[0][0].as_py() == 2
        assert engine.sql("SELECT sum(x) FROM source").to_arrow_table()[0][0].as_py() == 1


@pytest.mark.parametrize("children", [0, 1, 2, 4, "mixed"])
def test_missing_hive_partition(tmp_path, children):
    for year in (2023, 2024):
        directory = tmp_path / f"year={year}"
        directory.mkdir()
        pq.write_table(pa.table({"x": [year]}), directory / "part.parquet")
    files = ds.dataset(tmp_path, partitioning="hive")
    if children == "mixed":
        memory = ds.dataset(pa.table({"x": [7], "year": [2024]}, schema=files.schema))
        source = ds.dataset([files, memory])
        expected = 2031
    else:
        source = ds.dataset([files] * children) if children else files  # noqa: F841
        expected = 2024 * max(1, children)
    (tmp_path / "year=2023" / "part.parquet").unlink()
    with chowder.Engine() as engine:
        actual = engine.sql("SELECT sum(x) FROM source WHERE year=2024").to_arrow_table()
        assert actual[0][0].as_py() == expected
