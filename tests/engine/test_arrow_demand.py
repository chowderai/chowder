"""Verify demand and teardown through the actual consumer plan."""

import contextlib
import io
import threading
import time

import chowder
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.dataset as ds
import pyarrow.fs as fs
import pytest
from fsspec.implementations.memory import MemoryFileSystem


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT x FROM src",
        "SELECT x FROM src WHERE x = 1 LIMIT 1",
        "SELECT x FROM src UNION ALL SELECT 42",
        "SELECT row_number() OVER (), x FROM src",
    ],
)
def test_incremental_close_does_not_start_more_files(sql, monkeypatch):
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")
    opened = []
    closed = threading.Event()
    payload = b"x\n" + b"1\n" * 150000

    class File(io.BytesIO):
        def close(self):
            super().close()
            closed.set()

    class Store(MemoryFileSystem):
        def isfile(self, path):
            return True

        def open(self, path, *args, **kwargs):
            opened.append(path)
            return File(payload)

    store = fs.PyFileSystem(fs.FSSpecHandler(Store(skip_instance_cache=True)))
    fmt = ds.CsvFileFormat(
        parse_options=csv.ParseOptions(delimiter="|"),
        read_options=csv.ReadOptions(block_size=16384),
    )
    parts = [
        fmt.make_fragment(str(i), filesystem=store, file_size=len(payload)) for i in range(160)
    ]
    data = ds.FileSystemDataset(parts, pa.schema({"x": pa.int64()}), fmt, store)
    with chowder.Engine() as engine:
        engine._register_dataset("src", data)
        with engine.sql(sql) as query:
            plan = query.explain()
            with contextlib.closing(iter(query)) as batches:
                for batch in batches:
                    if 1 in batch.column(-1).to_pylist():
                        break
                else:
                    pytest.fail("missing source rows")
                time.sleep(0.1)
                paused = len(opened)
            assert closed.wait(2)
            time.sleep(0.2)
            assert (paused, len(opened)) == (1, 1)
            assert "PyGenExec: partitions=" not in plan
