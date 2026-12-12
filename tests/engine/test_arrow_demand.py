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
    ("sql", "exchange"),
    [
        ("SELECT x FROM src", False),
        ("SELECT x FROM src WHERE x = 1 LIMIT 1", False),
        ("SELECT x FROM src UNION ALL SELECT 42", False),
        ("SELECT row_number() OVER (), x FROM src", False),
        ("SELECT x + 1 FROM (SELECT x FROM src UNION ALL SELECT 42)", True),
        ("SELECT row_number() OVER (), x FROM src UNION ALL SELECT 1, 42", True),
    ],
)
def test_incremental_close_does_not_start_more_files(sql, exchange, monkeypatch):
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")
    opened = []
    closed = []
    payload = b"x\n" + b"1\n" * 150000

    class File(io.BytesIO):
        def close(self):
            super().close()
            self.done.set()

    class Store(MemoryFileSystem):
        def isfile(self, path):
            return True

        def open(self, path, *args, **kwargs):
            opened.append(path)
            handle = File(payload)
            handle.done = threading.Event()
            closed.append(handle.done)
            return handle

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
                    if batch.num_rows and batch.column(-1)[0].as_py() in (1, 2):
                        break
                else:
                    pytest.fail("missing source rows")
                time.sleep(0.1)
                paused = len(opened)
                # A DataFusion exchange may have buffered another fragment
                # before the pause. Demand must settle and every handle close.
                if exchange:
                    assert 1 <= paused <= 2
                    time.sleep(0.2)
                    assert len(opened) == paused
                else:
                    assert paused == 1
            assert all(event.wait(2) for event in closed)
            time.sleep(0.2)
            assert len(opened) == paused
            assert "PyGenExec: partitions=" not in plan


def test_cancelled_poll_returning_after_drain_closes_once():
    """Force the last poll to return after the consumer has finished reclaiming."""
    from concurrent.futures import ThreadPoolExecutor

    from chowder._native import PyGenProvider

    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    calls = []
    batch = pa.record_batch([[1]], names=["x"])

    class Source:
        def __next__(self):
            entered.set()
            assert release.wait(10)
            return batch

        def close(self):
            calls.append("close")
            closed.set()

    with chowder.Engine() as engine, ThreadPoolExecutor(max_workers=1) as worker:
        engine._session.register_table("src", PyGenProvider(batch.schema, lambda _: Source()))
        result = worker.submit(lambda: engine.sql("SELECT sum(x) FROM src").to_arrow_table())
        try:
            assert entered.wait(5)
            engine.interrupt()
            with pytest.raises(chowder.QueryCancelledError):
                result.result(timeout=2)
            assert not closed.is_set()
        finally:
            release.set()
        assert closed.wait(2)
    assert calls == ["close"]
