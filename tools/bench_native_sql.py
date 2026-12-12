"""Compare native SQL readers with stock DataFusion Python on the same local files."""

import argparse
import os
import random
import re
import shutil
import statistics
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import chowder
import datafusion as df
from bench_dataset import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=["parquet", "csv", "json"])
    parser.add_argument("--files", type=int, default=1024)
    parser.add_argument("--rows", type=int, default=1048576)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--partitions", type=int, default=4)
    args = parser.parse_args()
    if args.repeat < 1 or args.partitions < 1:
        parser.error("repeat and partitions must be positive")
    os.environ["CHOWDER_TARGET_PARTITIONS"] = str(args.partitions)
    n = args.rows
    fmt = args.format
    print(
        f"DataFusion {df.__version__} {fmt} rows={n} files={args.files} partitions={args.partitions}"
    )
    with tempfile.TemporaryDirectory() as folder, chowder.Engine() as engine:
        prepare(Path(folder), fmt, args.files, n)
        pattern = f"{folder}/*.{fmt}"
        ctx = df.SessionContext(df.SessionConfig().with_target_partitions(args.partitions))
        start = time.perf_counter()
        getattr(ctx, f"register_{fmt}")("src", pattern)
        print(f"stock registration_ms={(time.perf_counter() - start) * 1000:.2f}")
        for expr, suffix, expected in [
            ("sum(id)", "", [n * (n - 1) // 2]),
            ("count(*)", "", [n]),
            ("sum(v)", "WHERE id >= 0", [n // 64 * 2016]),
            ("sum(v)", f"WHERE id >= {n - 64}", [2016]),
            ("count(*)", "GROUP BY v", [n // 64] * 64),
            ("id", "LIMIT 1", None),
            ("id", f"WHERE id >= {n - 1} LIMIT 1", [n - 1]),
        ]:
            with ExitStack() as stack:
                query = f"SELECT {expr} FROM {{}} {suffix}"
                start = time.perf_counter()
                ch = stack.enter_context(engine.sql(query.format(f"read_{fmt}('{pattern}')")))
                bound = (time.perf_counter() - start) * 1000
                stock = ctx.sql(query.format("src"))
                print(f"{expr} {suffix} chowder_bind_ms={bound:.2f}")
                cases = {"chowder": ch, "stock": stock}
                times = {key: [] for key in cases}
                for i in range(args.repeat + 1):
                    order = list(cases)
                    random.Random(i).shuffle(order)
                    for key in order:
                        start = time.perf_counter()
                        result = cases[key].to_arrow_table()
                        times[key].append(round((time.perf_counter() - start) * 1000, 2))
                        values = result.column(0).to_pylist()
                        if expected is None:
                            assert len(values) == 1 and 0 <= values[0] < n
                        else:
                            assert values == expected, (key, values, expected)
                for key, plan in (
                    ("chowder", ch.explain()),
                    ("stock", str(stock.execution_plan())),
                ):
                    groups = re.findall(r"file_groups=\{(\d+) group", plan)
                    v = times[key]
                    print(
                        key,
                        "groups",
                        groups,
                        "median_ms",
                        statistics.median(v[1:]),
                        "first_and_warm",
                        v,
                        flush=True,
                    )

        # Probe listing reuse separately, after all timed queries.
        with engine.sql(f"SELECT count(*) FROM read_{fmt}('{pattern}')") as saved:
            stock_count = ctx.sql("SELECT count(*) FROM src")
            assert saved.to_arrow_table()[0][0].as_py() == n
            assert stock_count.to_arrow_table()[0][0].as_py() == n
            shutil.copyfile(f"{folder}/00000.{fmt}", f"{folder}/added.{fmt}")
            fresh = saved.to_arrow_table()[0][0].as_py()
            assert fresh == n + n // args.files
            print(
                f"after addition chowder={fresh} stock={stock_count.to_arrow_table()[0][0].as_py()}"
            )


if __name__ == "__main__":
    main()
