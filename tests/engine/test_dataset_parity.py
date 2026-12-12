"""Compare SQL over datasets and caller-built scanners with the original producer."""

import chowder
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.dataset as ds
import pyarrow.feather as feather
import pyarrow.fs as fs
import pyarrow.parquet as pq
import pytest


@pytest.fixture(params=["dataset", "scanner"])
def scan(request):
    with chowder.Engine() as engine:

        def query(data, sql="SELECT * FROM src"):
            source = data if request.param == "dataset" else data.scanner()
            engine._register_dataset("src", source)
            with engine.sql(sql) as result:
                return result.to_arrow_table()

        yield query


@pytest.mark.parametrize(
    ("body", "custom"),
    [
        ('id,label\n1,\n2,""\n', False),
        ("label,id\n42,1\n", False),
        ("id,label\nNA,NULL\n", False),
        ("id,label\n1,absent\n", True),
    ],
)
def test_csv_dataset_conversion(tmp_path, scan, body, custom):
    path = tmp_path / "part.csv"
    path.write_text(body)
    fmt = (
        ds.CsvFileFormat(
            convert_options=csv.ConvertOptions(strings_can_be_null=True, null_values=["absent"])
        )
        if custom
        else ds.CsvFileFormat()
    )
    data = ds.dataset(path, format=fmt, schema=pa.schema({"id": pa.int64(), "label": pa.string()}))
    assert scan(data).equals(data.to_table())


def test_ipc_reordered_columns(tmp_path, scan):
    paths = [tmp_path / "a.feather", tmp_path / "b.feather"]
    feather.write_feather(pa.table({"a": [1], "b": [10]}), paths[0])
    feather.write_feather(pa.table({"b": [20], "a": [2]}), paths[1])
    data = ds.dataset([str(p) for p in paths], format="ipc")
    assert scan(data, "SELECT sum(a) FROM src")[0][0].as_py() == sum(
        data.to_table()["a"].to_pylist()
    )


@pytest.mark.parametrize("fmt", ["json", "parquet"])
def test_fragment_constant(tmp_path, scan, fmt):
    path = tmp_path / f"part.{fmt}"
    if fmt == "json":
        path.write_text('{"id":1}\n{"id":2}\n')
        reader = ds.JsonFileFormat()
    else:
        pq.write_table(pa.table({"id": [1, 2]}), path)
        reader = ds.ParquetFileFormat()
    local = fs.LocalFileSystem()
    fragment = reader.make_fragment(
        str(path), filesystem=local, partition_expression=ds.field("region") == "west"
    )
    data = ds.FileSystemDataset(
        [fragment], pa.schema({"id": pa.int64(), "region": pa.string()}), reader, local
    )
    assert scan(data, "SELECT * FROM src WHERE region = 'west'").equals(data.to_table())


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        (pa.array([1.5, -2.6]), pa.int64()),
        (pa.array([1234567891], type=pa.timestamp("ns")), pa.timestamp("ms")),
        (pa.array([2**54 + 1]), pa.float64()),
    ],
    ids=["float", "timestamp", "large-integer"],
)
def test_parquet_rejects_lossy_conversions(tmp_path, scan, values, dtype):
    path = tmp_path / "part.parquet"
    pq.write_table(pa.table({"x": values}), path)
    data = ds.dataset(path, format="parquet", schema=pa.schema({"x": dtype}))
    with pytest.raises(pa.ArrowInvalid):
        data.to_table()
    with pytest.raises(chowder.SQLExecutionError, match="ArrowInvalid"):
        scan(data)


@pytest.mark.parametrize("files", [1, 3])
def test_saved_dataset_refreshes_row_groups(tmp_path, files):
    paths = [tmp_path / f"{i}.parquet" for i in range(files)]
    for path in paths:
        pq.write_table(pa.table({"x": [1, 2]}), path)
    parts = ds.dataset([str(p) for p in paths])  # noqa: F841 - SQL
    with chowder.Engine() as engine:
        query = engine.sql("SELECT count(*) AS n, sum(x) AS total FROM parts")
        assert query.to_arrow_table().to_pylist() == [{"n": files * 2, "total": files * 3}]
        pq.write_table(pa.table({"x": range(39)}), paths[0], row_group_size=10)
        assert query.to_arrow_table().to_pylist() == [
            {"n": 39 + (files - 1) * 2, "total": 741 + (files - 1) * 3}
        ]


@pytest.mark.parametrize("groups", [[], [1]])
def test_manual_row_group_selection(tmp_path, groups):
    path = tmp_path / "parts.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3, 4]}), path, row_group_size=2)
    local = fs.LocalFileSystem()
    fmt = ds.ParquetFileFormat()
    fragment = fmt.make_fragment(str(path), filesystem=local, row_groups=groups)
    parts = ds.FileSystemDataset([fragment], pa.schema({"x": pa.int64()}), fmt, local)
    with chowder.Engine() as engine:
        assert engine.sql("SELECT * FROM parts").to_arrow_table().equals(parts.to_table())
