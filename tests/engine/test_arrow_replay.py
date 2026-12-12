"""Combinations of aliasing, producer ownership, selection and replay."""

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
    source = wrap(ds.dataset(path), kind)
    copies = 1 if kind == "schema" else 2
    sql = "SELECT x FROM source"
    with chowder.Engine() as engine:
        for size in [39, 3]:
            with engine.sql(sql) as saved:
                assert saved.to_arrow_table()["x"].to_pylist() == list(range(n)) * copies
                pq.write_table(pa.table({"x": range(size)}), path, row_group_size=10)
                with pytest.raises(chowder.SQLExecutionError, match="Recreate the PyArrow dataset"):
                    saved.to_arrow_table()
            for query in [sql, "SELECT count(*), sum(x) FROM source"]:
                with (
                    engine.sql(query) as stale,
                    pytest.raises(chowder.SQLExecutionError, match="rebind"),
                ):
                    stale.to_arrow_table()
            source = wrap(ds.dataset(path), kind)  # noqa: F841
            with engine.sql("SELECT count(*), sum(x) FROM source") as agg:
                assert list(agg.to_arrow_table().to_pylist()[0].values()) == [
                    size * copies,
                    sum(range(size)) * copies,
                ]
            n = size


@pytest.mark.parametrize("children", [0, 1, 2, 4])
def test_missing_hive_partition(tmp_path, children):
    for year in (2023, 2024):
        directory = tmp_path / f"year={year}"
        directory.mkdir()
        pq.write_table(pa.table({"x": [year]}), directory / "part.parquet")
    files = ds.dataset(tmp_path, partitioning="hive")
    source = ds.dataset([files] * children) if children else files  # noqa: F841
    (tmp_path / "year=2023" / "part.parquet").unlink()
    with chowder.Engine() as engine:
        assert engine.sql("SELECT sum(x) FROM source WHERE year=2024").to_arrow_table()[0][
            0
        ].as_py() == 2024 * max(1, children)
