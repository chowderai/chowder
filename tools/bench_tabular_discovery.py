"""Time warm discovery through count(*) and report process peak RSS.

Run each case in a fresh process on the same machine, e.g.
python tools/bench_tabular_discovery.py chowder 5000
python tools/bench_tabular_discovery.py datafusion 5000
python tools/bench_tabular_discovery.py chowder 5000 --references 2

Use the same thread count and DataFusion version for both builds. Hard links
isolate planning costs without creating thousands of independent data pages.
"""

import argparse
import os
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["chowder", "datafusion"])
    parser.add_argument("files", type=int, choices=[32, 5000, 20000])
    parser.add_argument("--references", type=int, choices=[1, 2], default=1)
    parser.add_argument("--runs", type=int, default=7)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        folder = Path(root)
        src = folder / "0.parquet"
        pq.write_table(pa.table({"v": [1]}), src)
        for i in range(1, args.files):
            os.link(src, folder / f"{i}.parquet")
        source = f"read_parquet('{folder}/')" if args.engine == "chowder" else "parts"
        if args.references == 2:
            source = f"(SELECT v FROM {source} UNION ALL SELECT v FROM {source})"
        sql = f"SELECT count(*) FROM {source}"
        if args.engine == "chowder":
            import chowder

            engine = chowder.Engine()

            def count() -> int:
                with engine.sql(sql) as relation:
                    return relation.to_arrow_table().column(0)[0].as_py()

        else:
            import datafusion

            ctx = datafusion.SessionContext()

            def count() -> int:
                ctx.register_parquet("parts", str(folder))
                try:
                    return ctx.sql(sql).to_arrow_table().column(0)[0].as_py()
                finally:
                    ctx.deregister_table("parts")

        samples = []
        for _ in range(args.runs + 1):
            start = time.perf_counter()
            result = count()
            samples.append(1000 * (time.perf_counter() - start))
            assert result == args.files * args.references, result
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mib = peak / (1024**2 if sys.platform == "darwin" else 1024)
        print(
            args.engine,
            args.files,
            f"{args.references}x",
            f"{statistics.median(samples[1:]):.2f} ms, {mib:.1f} MiB",
        )


if __name__ == "__main__":
    main()
