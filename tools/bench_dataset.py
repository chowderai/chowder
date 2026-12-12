"""Compare PyArrow dataset scans across builds. Run each format and file count separately."""

import argparse
import contextlib
import os
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.dataset as ds
import pyarrow.feather as feather
import pyarrow.parquet as pq


def prepare(root, fmt, count, rows):
    if count < 1 or rows < 1 or rows % count or rows % 64:
        raise ValueError("rows must be divisible by files and by 64")
    size = rows // count
    paths = []
    for i in range(count):
        path = root / f"{i:05}.{fmt}"
        ids = np.arange(i * size, (i + 1) * size, dtype=np.int64)
        data = pa.table({"id": ids, "v": ids % 64})
        if fmt == "parquet":
            pq.write_table(data, path, row_group_size=32768)
        elif fmt == "csv":
            csv.write_csv(data, path)
        elif fmt == "ipc":
            feather.write_feather(data, path)
        else:
            with path.open("w") as f:
                for j in range(i * size, (i + 1) * size):
                    f.write(f'{{"id":{j},"v":{j % 64}}}\n')
        paths.append(str(path))
    return paths, data.schema


def run(args, root):
    import chowder

    n = args.rows
    paths, schema = prepare(root, args.format, args.files, n)
    with chowder.Engine() as engine:
        start = time.perf_counter()

        def dataset(files):
            return ds.dataset(files, schema=schema, format=args.format)

        if args.children:
            if not 1 <= args.children <= args.files:
                raise ValueError("each child must receive a file")
            groups = [paths[i :: args.children] for i in range(args.children)]
            if args.skew:
                groups = [[path] for path in paths[: args.children - 1]] + [
                    paths[args.children - 1 :]
                ]
            data = ds.dataset([dataset(group) for group in groups])
        else:
            data = dataset(paths)
        engine._register_dataset("src", data)
        print(
            f"pyarrow={pa.__version__} {args.format} files={args.files} rows={n} "
            f"children={args.children} skew={args.skew} replay={args.replay} registration_ms={(time.perf_counter() - start) * 1000:.2f}"
        )
        for expr, expected in [
            ("count(*) FROM src", n),
            ("sum(id) FROM src", n * (n - 1) // 2),
            ("sum(v) FROM src WHERE id >= 0", n // 64 * 2016),
            (f"count(*) FROM src WHERE id >= {n}", 0),
            (f"sum(v) FROM src WHERE id >= {n - 64}", 2016),
            ("id FROM src LIMIT 1", None),
            (f"id FROM src WHERE id >= {n - 1} LIMIT 1", n - 1),
        ]:
            sql = "SELECT " + expr
            times = []
            with engine.sql(sql) if args.replay else contextlib.nullcontext() as saved:
                for _ in range(args.repeat + 1):
                    start = time.perf_counter()
                    with contextlib.nullcontext(saved) if args.replay else engine.sql(sql) as query:
                        result = query.to_arrow_table()
                    times.append((time.perf_counter() - start) * 1000)
                    assert result.num_rows == 1
                    value = result[0][0].as_py()
                    assert 0 <= value < n if expected is None else value == expected
            plan = engine._session.physical_plan_string(sql)
            scan = next(
                (
                    line.strip().split(":")[0]
                    for line in plan.splitlines()
                    if "PyGenExec" in line or "DataSourceExec" in line
                ),
                "other",
            )
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
                2**20 if sys.platform == "darwin" else 1024
            )
            print(
                f"{scan} first_ms={times[0]:.2f} median_ms={statistics.median(times[1:]):.2f} "
                f"peak_mib={rss:.0f} {sql}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=["csv", "ipc", "parquet", "json"])
    parser.add_argument("--files", type=int, default=4)
    parser.add_argument("--rows", type=int, default=1048576)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--replay", action="store_true", help="Time execution of a saved relation")
    parser.add_argument("--children", type=int, default=0, help="Number of union children")
    parser.add_argument("--skew", action="store_true", help="Leave all but one child a single file")
    args = parser.parse_args()
    os.environ["CHOWDER_TARGET_PARTITIONS"] = "4"
    pa.set_cpu_count(4)
    pa.set_io_thread_count(4)
    with tempfile.TemporaryDirectory() as directory:
        run(args, Path(directory))
