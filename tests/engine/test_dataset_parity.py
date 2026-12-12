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
@pytest.mark.parametrize("pre_read", [False, True])
def test_saved_dataset_refreshes_row_groups(tmp_path, files, pre_read):
    paths = [tmp_path / f"{i}.parquet" for i in range(files)]
    for path in paths:
        pq.write_table(pa.table({"x": [1, 2]}), path)
    parts = ds.dataset([str(p) for p in paths])
    if pre_read:
        assert parts.to_table().num_rows == 2 * files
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
        assert engine.sql("SELECT count(*) FROM parts").to_arrow_table()[0][0].as_py() == 2 * len(
            groups
        )
        assert engine.sql("SELECT * FROM parts").to_arrow_table().equals(parts.to_table())
        actual = engine.sql("SELECT x FROM parts WHERE x > 1").to_arrow_table()
        assert actual.equals(parts.to_table(filter=ds.field("x") > 1))


def test_parquet_predicate_only_reaches_compatible_fragments(tmp_path, monkeypatch):
    from chowder.engine import _native_scan

    first, second = tmp_path / "one.parquet", tmp_path / "two.parquet"
    pq.write_table(pa.table({"x": [1, 2, None, 4]}), first, row_group_size=2)
    pq.write_table(pa.table({"x": ["1", "02", "3"]}), second)
    parts = ds.dataset([str(first), str(second)], schema=pa.schema({"x": pa.int64()}))  # noqa: F841
    seen = []
    original = _native_scan._pyarrow_batches

    def observe(scanner):
        for batch in original(scanner):
            seen.extend(batch.column(0).to_pylist())
            yield batch

    monkeypatch.setattr(_native_scan, "_pyarrow_batches", observe)
    with chowder.Engine() as engine:
        query = engine.sql("SELECT x FROM parts WHERE x = 2")
        assert "FilterExec" in query.explain()
        assert query.to_arrow_table().column("x").to_pylist() == [2, 2]
    # The first fragment filters in Arrow. The second casts before DataFusion
    # checks the predicate, retaining the match expressed as "02".
    assert seen == [2, 1, 2, 3]


def test_filter_preserves_parquet_conversion_errors(tmp_path):
    path = tmp_path / "part.parquet"
    pq.write_table(pa.table({"id": [1, 2], "x": [1.5, 2.0]}), path)
    parts = ds.dataset(path, schema=pa.schema({"id": pa.int64(), "x": pa.int64()}))  # noqa: F841
    with chowder.Engine() as engine, pytest.raises(chowder.SQLExecutionError, match="ArrowInvalid"):
        engine.sql("SELECT x FROM parts WHERE id=2").to_arrow_table()


def test_prune_remote_parquet_row_groups(moto_s3, s3_responses):
    client, store = moto_s3
    out = pa.BufferOutputStream()
    pq.write_table(pa.table({"id": range(262144), "val": range(262144)}), out, row_group_size=32768)
    payload = out.getvalue().to_pybytes()
    client.put_object(Bucket="docs", Key="select/a.parquet", Body=payload)
    data = ds.dataset(["docs/select/a.parquet"], filesystem=store, format="parquet")  # noqa: F841
    with chowder.Engine() as engine:
        s3_responses.clear()
        query = engine.sql("SELECT val FROM data WHERE id >= 262140 ORDER BY val")
        assert not s3_responses
        assert query.to_arrow_table().column("val").to_pylist() == list(range(262140, 262144))
        assert sum(r.body_bytes for r in s3_responses if r.method == "GET") < len(payload) // 2


@pytest.mark.parametrize("target", [0, 1])
@pytest.mark.parametrize("union", [False, True])
def test_filtered_limit_opens_only_needed_csv_files(target, union):
    import io

    from fsspec.implementations.memory import MemoryFileSystem

    opened = []

    class Store(MemoryFileSystem):
        def isfile(self, path):
            return True

        def open(self, path, *args, **kwargs):
            index = int(path.strip("/").split(".")[0])
            opened.append(index)
            return io.BytesIO(f"x\n{index}\n".encode())

    store = fs.PyFileSystem(fs.FSSpecHandler(Store(skip_instance_cache=True)))
    fmt = ds.CsvFileFormat()
    fragments = [fmt.make_fragment(f"{i}.csv", filesystem=store, file_size=4) for i in range(4)]
    parts = ds.FileSystemDataset(fragments, pa.schema({"x": pa.int64()}), fmt, store)
    if union:
        parts = ds.dataset([parts])
    with chowder.Engine() as engine:
        query = engine.sql(f"SELECT x FROM parts WHERE x = {target} LIMIT 1")
        assert opened == []
        assert query.to_arrow_table().to_pylist() == [{"x": target}]
        assert opened == list(range(target + 1))


def test_parallel_files_share_scanners_without_losing_duplicates(tmp_path, monkeypatch):
    from chowder.engine import _native_scan

    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")
    path = tmp_path / "repeat.parquet"
    pq.write_table(pa.table({"x": [1, 2]}), path)
    data = ds.dataset([str(path)] * 133)
    assert data.to_table().num_rows == 266
    scans = []
    original = _native_scan._pyarrow_batches

    def record(scanner):
        scans.append(1)
        yield from original(scanner)

    monkeypatch.setattr(_native_scan, "_pyarrow_batches", record)
    with chowder.Engine() as engine:
        engine._register_dataset("src", data)
        with engine.sql("SELECT sum(x) FROM src") as query:
            assert query.to_arrow_table()[0][0].as_py() == 133 * 3
            assert 4 < len(scans) < 133
            pq.write_table(pa.table({"x": [3, 4, 5]}), path, row_group_size=1)
            assert query.to_arrow_table()[0][0].as_py() == 133 * 12


@pytest.mark.parametrize("union", [False, True])
def test_csv_paused_after_one_batch(monkeypatch, union):
    import contextlib
    import io
    import threading
    from types import SimpleNamespace

    from chowder import _native
    from chowder.engine import _native_scan
    from fsspec.implementations.memory import MemoryFileSystem

    ahead = threading.Event()
    payload = b"x\n" + b"1\n" * 50000

    class Store(MemoryFileSystem):
        def isfile(self, path):
            return True

        def open(self, path, *args, **kwargs):
            if path.strip("/") != "0.csv":
                ahead.set()
            return io.BytesIO(payload)

    store = fs.PyFileSystem(fs.FSSpecHandler(Store(skip_instance_cache=True)))
    fmt = ds.CsvFileFormat(read_options=csv.ReadOptions(block_size=16384))
    parts = [
        fmt.make_fragment(f"{i}.csv", filesystem=store, file_size=len(payload)) for i in range(32)
    ]
    data = ds.FileSystemDataset(parts, pa.schema({"x": pa.int64()}), fmt, store)
    if union:
        with chowder.Engine() as engine:
            engine._register_dataset("src", ds.dataset([data, data]))
            with (
                engine.sql("SELECT x FROM src") as query,
                contextlib.closing(iter(query)) as stream,
            ):
                assert next(stream).num_rows > 0
                assert not ahead.wait(0.15)
            assert not ahead.wait(0.15)
        return
    # Pause one partition without depending on the executor's scheduling.
    monkeypatch.setattr(_native, "PyGenProvider", lambda schema, scan, **kw: scan)
    scan = _native_scan._pyarrow_dataset_provider(data)
    batches = scan(SimpleNamespace(columns=["x"], filters=[], partition=0, partition_count=4))
    try:
        assert next(batches).num_rows > 0
        assert not ahead.wait(0.15)
    finally:
        batches.close()


def test_parquet_empty_projection_preserves_rows_and_refreshes(tmp_path):
    path = tmp_path / "repeat.parquet"
    pq.write_table(pa.table({"x": range(40001)}), path)
    data = ds.dataset([str(path)] * 5)
    assert data.to_table().num_rows == 200005
    filtered = data.filter(ds.field("x") < 2)  # noqa: F841
    with chowder.Engine() as engine, engine.sql("SELECT count(*) FROM data") as count:
        assert count.to_arrow_table()[0][0].as_py() == 200005
        assert engine.sql("SELECT 1 FROM data").to_arrow_table().num_rows == 200005
        assert engine.sql("SELECT 1 FROM data LIMIT 3").to_arrow_table().num_rows == 3
        assert engine.sql("SELECT count(*) FROM filtered").to_arrow_table()[0][0].as_py() == 10
        pq.write_table(pa.table({"x": range(39)}), path, row_group_size=10)
        assert count.to_arrow_table()[0][0].as_py() == 195
        pq.write_table(pa.table({"x": pa.array([], type=pa.int64())}), path)
        assert count.to_arrow_table()[0][0].as_py() == 0


def test_remote_count_reads_only_parquet_footer(moto_s3, s3_responses):
    client, store = moto_s3
    out = pa.BufferOutputStream()
    pq.write_table(pa.table({"x": range(262144)}), out, row_group_size=32768)
    payload = out.getvalue().to_pybytes()
    client.put_object(Bucket="docs", Key="counts/a.parquet", Body=payload)
    data = ds.dataset(["docs/counts/a.parquet"], filesystem=store, format="parquet")  # noqa: F841
    with chowder.Engine() as engine, engine.sql("SELECT count(*) FROM data") as query:
        s3_responses.clear()
        assert query.to_arrow_table()[0][0].as_py() == 262144
        assert 0 < sum(r.body_bytes for r in s3_responses if r.method == "GET") <= 65536


@pytest.mark.parametrize("union", [False, True])
def test_skip_only_proven_empty_parquet_fragments(tmp_path, monkeypatch, union):
    from chowder.engine import _native_scan

    paths = [str(tmp_path / f"{i}.parquet") for i in range(3)]
    pq.write_table(pa.table({"x": [1, 2, 3]}), paths[0], row_group_size=1)
    pq.write_table(pa.table({"x": [1, 9]}), paths[1], write_statistics=False)
    pq.write_table(pa.table({"x": [1, 9, 3]}), paths[2], row_group_size=1)
    data = ds.dataset(paths)
    if union:
        data = ds.dataset([data])
    scanners = []
    original = _native_scan._pyarrow_batches

    def observe(scanner):
        scanners.append(1)
        yield from original(scanner)

    monkeypatch.setattr(_native_scan, "_pyarrow_batches", observe)
    with chowder.Engine() as engine, engine.sql("SELECT sum(x) FROM data WHERE x = 9") as query:
        assert query.to_arrow_table()[0][0].as_py() == 18
        assert len(scanners) == 2
        pq.write_table(pa.table({"x": [9, 9]}), paths[0])
        scanners.clear()
        assert query.to_arrow_table()[0][0].as_py() == 36
        assert len(scanners) == 3


@pytest.mark.parametrize("kind", ["schema", "manual", "union"])
def test_replay_whole_parquet_without_partitioning(tmp_path, kind):
    path = tmp_path / "part.parquet"
    pq.write_table(pa.table({"x": [1, 2]}), path)
    data = ds.dataset(path)
    if kind == "union":
        data = ds.dataset([data])
    elif kind == "schema":
        data = data.replace_schema(data.schema)
    else:
        data = ds.FileSystemDataset(
            list(data.get_fragments()), data.schema, data.format, data.filesystem
        )
    with chowder.Engine() as engine:
        engine._register_dataset("src", data)
        with (
            engine.sql("SELECT count(*) FROM src") as count,
            engine.sql("SELECT sum(x) FROM src") as total,
        ):
            assert count.to_arrow_table()[0][0].as_py() == 2
            assert total.to_arrow_table()[0][0].as_py() == 3
            pq.write_table(pa.table({"x": range(39)}), path, row_group_size=10)
            assert count.to_arrow_table()[0][0].as_py() == 39
            assert total.to_arrow_table()[0][0].as_py() == 741


@pytest.mark.parametrize("groups", [[], [0], [1]])
@pytest.mark.parametrize("pre_read", [False, True])
def test_replay_explicit_parquet_groups(tmp_path, groups, pre_read):
    path = tmp_path / "part.parquet"
    pq.write_table(pa.table({"x": range(4)}), path, row_group_size=2)
    source = ds.dataset(path)
    fragment = source.format.make_fragment(
        str(path), filesystem=source.filesystem, row_groups=groups
    )
    data = ds.FileSystemDataset([fragment], source.schema, source.format, source.filesystem)
    if pre_read:
        data.to_table()
    with chowder.Engine() as engine, engine.sql("SELECT x FROM data") as query:
        assert query.to_arrow_table()["x"].to_pylist() == [x for x in range(4) if x // 2 in groups]
        pq.write_table(pa.table({"x": range(10, 19)}), path, row_group_size=3)
        assert query.to_arrow_table()["x"].to_pylist() == [
            10 + x for x in range(9) if x // 3 in groups
        ]


def test_pre_read_schema_replacement_preserves_exposed_group_ids(tmp_path):
    path = tmp_path / "part.parquet"
    pq.write_table(pa.table({"x": [1, 2]}), path)
    data = ds.dataset(path)
    data = data.replace_schema(data.schema)
    assert data.to_table().num_rows == 2
    with chowder.Engine() as engine, engine.sql("SELECT x FROM data") as query:
        assert query.to_arrow_table()["x"].to_pylist() == [1, 2]
        pq.write_table(pa.table({"x": range(9)}), path, row_group_size=3)
        assert query.to_arrow_table()["x"].to_pylist() == [0, 1, 2]


def test_count_selected_groups_with_duplicates_and_replacement(tmp_path, monkeypatch):
    from chowder.engine import _native_scan

    path = tmp_path / "part.parquet"
    pq.write_table(pa.table({"x": range(9)}), path, row_group_size=4)
    source = ds.dataset(path)
    fragments = [
        source.format.make_fragment(str(path), filesystem=source.filesystem, row_groups=groups)
        for groups in ([], [2], [0, 2], [2], [0, 1, 2])
    ]
    selected = ds.FileSystemDataset(fragments, source.schema, source.format, source.filesystem)
    data = ds.dataset([selected])  # noqa: F841

    def unexpected_scan(*args, **kwargs):
        pytest.fail("An empty projection should use Arrow metadata")

    monkeypatch.setattr(_native_scan, "_pyarrow_batches", unexpected_scan)
    with chowder.Engine() as engine, engine.sql("SELECT count(*) FROM data") as count:
        # Group sizes 4, 4, 1. One fragment covers every group.
        assert count.to_arrow_table()[0][0].as_py() == 0 + 1 + 5 + 1 + 9
        # The same explicit selection now excludes the new fourth group.
        pq.write_table(pa.table({"x": range(11)}), path, row_group_size=3)
        assert count.to_arrow_table()[0][0].as_py() == 0 + 3 + 6 + 3 + 9
