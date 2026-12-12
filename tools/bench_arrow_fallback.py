"""Run prepare once, then orc, csv and scanner in separate processes on each build."""

import argparse
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.dataset as ds
import pyarrow.orc as orc


def prepare(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    for fmt, rows in [("orc", 1_000_000), ("csv", 250_000)]:
        ids = np.arange(rows)
        labels = pa.array([f"category{i % 1024:04d}" for i in range(rows)])
        table = pa.table({"id": ids, "val": ids % 1009, "label": labels})
        for i in range(32):
            path = str(root / f"{i}.{fmt}")
            if fmt == "orc":
                orc.write_table(table, path)
            else:
                csv.write_csv(table, path, write_options=csv.WriteOptions(delimiter="|"))


def measure_pulls() -> None:
    import chowder

    for threaded in (True, False):
        pulls = 0

        def batches():
            nonlocal pulls
            for i in range(10_000):
                pulls += 1
                yield pa.record_batch([pa.array([i])], names=["id"])

        scanner = ds.Scanner.from_batches(
            batches(), schema=pa.schema({"id": pa.int64()}), use_threads=threaded, batch_readahead=0
        )
        with chowder.Engine() as engine:
            engine._register_dataset("src", scanner)
            bound = pulls
            with engine.sql("SELECT id FROM src LIMIT 1") as query:
                assert query.to_arrow_table().num_rows == 1
        print(f"use_threads={threaded}   registration {bound} pulls   LIMIT 1 total {pulls}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["prepare", "orc", "csv", "scanner"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.case == "prepare":
        prepare(args.root)
        return

    import chowder

    fmt = "csv" if args.case == "csv" else "orc"
    data = ds.dataset(
        [str(args.root / f"{i}.{fmt}") for i in range(32)],
        format=ds.CsvFileFormat(parse_options=csv.ParseOptions(delimiter="|"))
        if fmt == "csv"
        else ds.OrcFileFormat(),
    )
    if args.case == "scanner":
        data = data.scanner(filter=ds.field("id") >= 1, columns=["id", "val", "label"])

    with chowder.Engine() as engine:
        start = time.perf_counter()
        engine._register_dataset("src", data)
        print(f"Registration {(time.perf_counter() - start) * 1000:.2f} ms")
        for sql in (
            "SELECT id FROM src LIMIT 10",
            "SELECT id FROM src WHERE id >= 0 LIMIT 10",
            "SELECT id FROM src",
            "SELECT count(*) FROM src",
            "SELECT sum(val) FROM src WHERE id % 3 = 0",
            "SELECT label, count(*) FROM src GROUP BY label",
        ):
            times = []
            for _ in range(6):
                start = time.perf_counter()
                with engine.sql(sql) as query:
                    if sql == "SELECT id FROM src":
                        batches = iter(query)
                        result = next(batches)
                        times.append(time.perf_counter() - start)
                        batches.close()
                    else:
                        result = query.to_arrow_table()
                        times.append(time.perf_counter() - start)
                    assert result.num_rows
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            mib = rss / (2**20 if sys.platform == "darwin" else 1024)
            label = "first batch" if sql == "SELECT id FROM src" else sql
            print(f"{label}   {statistics.median(times[1:]) * 1000:.2f} ms   peak {mib:.0f} MiB")
    if args.case == "scanner":
        measure_pulls()


if __name__ == "__main__":
    main()
