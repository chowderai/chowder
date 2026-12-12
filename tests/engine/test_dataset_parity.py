"""Compare SQL over datasets and caller-built scanners with the original producer."""

import chowder
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.dataset as ds
import pyarrow.feather as feather
import pyarrow.fs as fs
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


def test_fragment_constant(tmp_path, scan):
    path = tmp_path / "part.json"
    path.write_text('{"id":1}\n{"id":2}\n')
    reader = ds.JsonFileFormat()
    local = fs.LocalFileSystem()
    fragment = reader.make_fragment(
        str(path), filesystem=local, partition_expression=ds.field("region") == "west"
    )
    data = ds.FileSystemDataset(
        [fragment], pa.schema({"id": pa.int64(), "region": pa.string()}), reader, local
    )
    assert scan(data, "SELECT * FROM src WHERE region = 'west'").equals(data.to_table())
