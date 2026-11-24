"""External file changes are visible between executions, as in DuckDB."""

import json
import math
import os
import struct
from collections.abc import Callable
from pathlib import Path

import chowder
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.mark.parametrize("selection", ["directory", "glob"])
@pytest.mark.parametrize("remote", [False, True], ids=["local", "s3"])
@pytest.mark.parametrize(
    "payload,remaining",
    [
        (b"", []),
        (b"\n\n", []),
        (b"\r\n\r\n", []),
        (b"\r\r", []),
        (b"\n\r\n\r\n\n", []),
        (b"\r\n" * 6000, []),
        (b"v\n", []),
        (b"\n\r\nv\r\n", []),
    ],
    ids=[
        "empty",
        "lf",
        "crlf",
        "cr",
        "mixed",
        "long-blank",
        "header-only",
        "blank-header",
    ],
)
def test_csv_no_record_files_do_not_break_saved_or_fresh_scans(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    selection: str,
    remote: bool,
    payload: bytes,
    remaining: list[int],
) -> None:
    client = request.getfixturevalue("moto_s3")[0] if remote else None

    def write(name: str, content: bytes) -> None:
        (tmp_path / name).write_bytes(content)
        if client is not None:
            client.put_object(Bucket="docs", Key=f"blank-csv/{name}", Body=content)

    write("a.csv", b"v\n1\n")
    write("b.csv", b"v\n2\n")
    source = "s3://docs/blank-csv/" if remote else f"{tmp_path}/"
    if selection == "glob":
        source += "*.csv"
    count_query = f"SELECT COUNT(*) AS n FROM read_csv('{source}')"
    rows_query = f"SELECT v FROM read_csv('{source}') ORDER BY v"
    with chowder.Engine() as engine:
        count = engine.sql(count_query)
        rows = engine.sql(rows_query)
        assert count.to_arrow_table().to_pylist() == [{"n": 2}]
        assert rows.to_arrow_table().to_pylist() == [{"v": 1}, {"v": 2}]
        for content, values in [(payload, [1, *remaining]), (b"v\n3\n", [1, 3])]:
            write("b.csv", content)
            expected_rows = [{"v": value} for value in values]
            assert count.to_arrow_table().to_pylist() == [{"n": len(values)}]
            assert rows.to_arrow_table().to_pylist() == expected_rows
            assert engine.sql(count_query).to_arrow_table().to_pylist() == [{"n": len(values)}]
            assert engine.sql(rows_query).to_arrow_table().to_pylist() == expected_rows


@pytest.mark.parametrize(
    "payload",
    [b"other\n2\n", b'""\n2\n', b",other\n,2\n", b" \n2\n"],
    ids=["other-header", "quoted-empty-header", "delimiter-header", "space-header"],
)
@pytest.mark.parametrize("selection", ["directory", "glob"])
def test_csv_real_records_are_not_mistaken_for_no_header(
    tmp_path: Path, payload: bytes, selection: str
) -> None:
    (tmp_path / "a.csv").write_bytes(b"v\n1\n")
    path = tmp_path / "b.csv"
    path.write_bytes(b"v\n2\n")
    source = f"{tmp_path}/" + ("*.csv" if selection == "glob" else "")
    query = f"SELECT COUNT(*) AS n FROM read_csv('{source}')"
    with chowder.Engine() as engine:
        rows = engine.sql(f"SELECT v FROM read_csv('{source}')")
        count = engine.sql(query)
        assert rows.to_arrow_table().num_rows == 2
        assert count.to_arrow_table().to_pylist() == [{"n": 2}]
        path.write_bytes(payload)
        assert count.to_arrow_table().to_pylist() == [{"n": 2}]
        assert engine.sql(query).to_arrow_table().to_pylist() == [{"n": 2}]
        with pytest.raises(Exception, match=r"missing bound column.*v"):
            rows.to_arrow_table()


@pytest.mark.parametrize(
    "payload", [b'v\n""\n', b"v\n\n2\n"], ids=["quoted-empty-record", "blank-then-record"]
)
def test_csv_records_with_the_bound_header_are_retained(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "data.csv"
    path.write_bytes(b"v\n2\n")
    with chowder.Engine() as engine:
        count = engine.sql(f"SELECT COUNT(*) AS n FROM read_csv('{path}')")
        assert count.to_arrow_table().to_pylist() == [{"n": 1}]
        path.write_bytes(payload)
        assert count.to_arrow_table().to_pylist() == [{"n": 1}]


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_saved_csv_header_discovery_reads_past_a_long_blank_prefix(
    tmp_path: Path, newline: bytes
) -> None:
    path = tmp_path / "data.csv"
    path.write_bytes(b"v\n2\n")
    with chowder.Engine() as engine:
        count = engine.sql(f"SELECT COUNT(*) AS n FROM read_csv('{path}')")
        rows = engine.read_csv(path)
        assert count.to_arrow_table().to_pylist() == [{"n": 1}]
        assert rows.to_arrow_table().to_pylist() == [{"v": 2}]
        path.write_bytes(newline * 12000 + b"v" + newline + b"3" + newline)
        assert count.to_arrow_table().to_pylist() == [{"n": 1}]
        assert rows.to_arrow_table().to_pylist() == [{"v": 3}]


@pytest.mark.parametrize("aggregate", ["MIN", "MAX"])
@pytest.mark.parametrize("consumer", ["table", "batches", "c_stream"])
def test_logical_schema_survives_existing_external_table_statistics(
    tmp_path: Path, aggregate: str, consumer: str
) -> None:
    path = tmp_path / "external.parquet"
    input_schema = pa.schema([pa.field("v", pa.int64(), nullable=True)])

    def write(values: list[int | None]) -> None:
        pq.write_table(pa.Table.from_pydict({"v": values}, schema=input_schema), path)

    write([1, 2])
    with chowder.Engine() as engine:
        engine.sql(
            f"CREATE EXTERNAL TABLE independent STORED AS PARQUET LOCATION '{path}'"
        ).to_arrow_table()
        relation = engine.sql(f"SELECT {aggregate}(v) AS m FROM independent")
        plan = relation.explain()
        assert "PlaceholderRowExec" in plan and "DataSourceExec" not in plan, plan
        declared = pa.schema([pa.field("m", pa.int64(), nullable=True)])
        for index, values in enumerate(([1, 2], [None, None], [], [5, 9])):
            if index:
                write(values)
            if consumer == "table":
                result = relation.to_arrow_table()
            elif consumer == "batches":
                batches = list(relation)
                assert all(batch.schema.equals(declared, check_metadata=True) for batch in batches)
                result = pa.Table.from_batches(batches, schema=declared)
            else:
                with pa.RecordBatchReader.from_stream(relation) as reader:
                    assert reader.schema.equals(declared, check_metadata=True)
                    result = reader.read_all()
            assert relation.schema.equals(declared, check_metadata=True)
            assert result.schema.equals(declared, check_metadata=True)
            expected = (
                (min(values) if aggregate == "MIN" else max(values))
                if values and values[0] is not None
                else None
            )
            assert result.to_pylist() == [{"m": expected}]


@pytest.mark.parametrize("data_type", [pa.float32(), pa.float64()], ids=["float32", "float64"])
@pytest.mark.parametrize("selection", ["file", "glob", "directory"])
@pytest.mark.parametrize(
    "case",
    [
        "finite",
        "positive_nan",
        "negative_nan",
        "equal_bounds_nan",
        "infinities",
        "signed_zero",
        "all_null",
        "empty",
    ],
)
def test_native_parquet_float_aggregates_match_row_scans(
    tmp_path: Path, data_type: pa.DataType, selection: str, case: str
) -> None:
    negative_nan = struct.unpack(">d", bytes.fromhex("fff8000000000000"))[0]
    values = {
        "finite": [3.0, 2.0, None],
        "positive_nan": [3.0, float("nan"), 2.0, None],
        "negative_nan": [3.0, negative_nan, 2.0, None],
        "equal_bounds_nan": [3.0, float("nan"), 3.0, None],
        "infinities": [float("inf"), float("-inf"), 2.0, None],
        "signed_zero": [0.0, -0.0, None],
        "all_null": [None, None],
        "empty": [],
    }[case]
    parts = [values[:2], values[2:]] if selection == "glob" else [values]
    for index, part in enumerate(parts):
        pq.write_table(
            pa.table({"v": pa.array(part, type=data_type)}),
            tmp_path / f"{index}.parquet",
            row_group_size=2 if selection == "directory" else None,
        )
    source = {
        "file": str(tmp_path / "0.parquet"),
        "glob": f"{tmp_path}/*.parquet",
        "directory": f"{tmp_path}/",
    }[selection]
    # An unoptimizable sum must not hide footer-based MIN/MAX folding in the test.
    projections = (
        "MIN(v) AS lo, MAX(v) AS hi, COUNT(*) AS n, COUNT(v) AS valid",
        "SUM(v) AS total, AVG(v) AS mean",
    )
    results = []
    with chowder.Engine() as engine:
        for enabled in (False, True):
            engine.sql(
                f"SET datafusion.execution.collect_statistics = {str(enabled).lower()}"
            ).to_arrow_table()
            row = {}
            for projection in projections:
                row.update(
                    engine.sql(f"SELECT {projection} FROM read_parquet('{source}')")
                    .to_arrow_table()
                    .to_pylist()[0]
                )
            results.append(row)

    def normalize(row: dict) -> dict:
        return {
            key: ("nan", math.copysign(1.0, value))
            if isinstance(value, float) and math.isnan(value)
            else value.hex()
            if isinstance(value, float)
            else value
            for key, value in row.items()
        }

    assert normalize(results[0]) == normalize(results[1])
    assert results[1]["n"] == len(values)
    assert results[1]["valid"] == sum(value is not None for value in values)
    if case in ("positive_nan", "equal_bounds_nan"):
        assert math.isnan(results[1]["hi"])
    elif case == "negative_nan":
        assert math.isnan(results[1]["lo"])


@pytest.mark.parametrize("aggregate", ["MIN", "MAX"])
@pytest.mark.parametrize("selection", ["file", "glob", "directory"])
@pytest.mark.parametrize("consumer", ["table", "batches", "c_stream"])
def test_saved_parquet_aggregate_schema_stays_logical_across_rewrites(
    tmp_path: Path, aggregate: str, selection: str, consumer: str
) -> None:
    path = tmp_path / "nullable.parquet"
    schema = pa.schema([pa.field("v", pa.int64(), nullable=True)])

    def write(values: list[int | None]) -> None:
        pq.write_table(pa.Table.from_pydict({"v": values}, schema=schema), path)

    write([1, 2])
    source = {"file": str(path), "glob": f"{tmp_path}/*.parquet", "directory": f"{tmp_path}/"}[
        selection
    ]
    with chowder.Engine() as engine:
        relation = engine.sql(f"SELECT {aggregate}(v) AS m FROM read_parquet('{source}')")
        declared = pa.schema([pa.field("m", pa.int64(), nullable=True)])
        assert relation.schema.equals(declared, check_metadata=True)
        for index, values in enumerate(([1, 2], [None, None], [], [5, 9])):
            if index:
                write(values)
            if consumer == "table":
                result = relation.to_arrow_table()
            elif consumer == "batches":
                batches = list(relation)
                assert all(batch.schema.equals(declared, check_metadata=True) for batch in batches)
                result = pa.Table.from_batches(batches, schema=declared)
            else:
                with pa.RecordBatchReader.from_stream(relation) as reader:
                    assert reader.schema.equals(declared, check_metadata=True)
                    result = reader.read_all()
            assert relation.schema.equals(declared, check_metadata=True)
            assert result.schema.equals(declared, check_metadata=True)
            non_null = [value for value in values if value is not None]
            expected = (
                (min(non_null) if aggregate == "MIN" else max(non_null)) if non_null else None
            )
            assert result.to_pylist() == [{"m": expected}]


def test_logical_schema_preserves_nullable_aggregates_and_non_nullable_expressions(
    tmp_path: Path,
) -> None:
    path = tmp_path / "nullable.parquet"
    schema = pa.schema([pa.field("v", pa.int64(), nullable=True)])

    def write(values: list[int | None]) -> None:
        pq.write_table(pa.Table.from_pydict({"v": values}, schema=schema), path)

    write([1, 2])
    expected_schema = pa.schema(
        [
            pa.field("lo", pa.int64(), nullable=True),
            pa.field("hi", pa.int64(), nullable=True),
            pa.field("n", pa.int64(), nullable=False),
            pa.field("marker", pa.int64(), nullable=False),
        ]
    )
    with chowder.Engine() as engine:
        relation = engine.sql(
            f"SELECT MIN(v) AS lo, MAX(v) AS hi, COUNT(*) AS n, 42 AS marker "
            f"FROM read_parquet('{path}')"
        )
        for index, values in enumerate(([1, 2], [None, None], [], [5, 9])):
            if index:
                write(values)
            result = relation.to_arrow_table()
            assert result.schema.equals(expected_schema, check_metadata=True)
            assert relation.schema.equals(expected_schema, check_metadata=True)
            assert result.to_pylist() == [
                {
                    "lo": min(values) if values and values[0] is not None else None,
                    "hi": max(values) if values and values[0] is not None else None,
                    "n": len(values),
                    "marker": 42,
                }
            ]


def _saved_parquet_runner(engine: chowder.Engine, query: str, mode: str) -> Callable[[], pa.Table]:
    if mode == "relation":
        return engine.sql(query).to_arrow_table
    if mode == "view":
        engine.sql(f"CREATE VIEW limited AS {query}").to_arrow_table()
        return lambda: engine.sql("SELECT * FROM limited").to_arrow_table()
    engine.sql(f"PREPARE limited AS {query}").to_arrow_table()
    return lambda: engine.sql("EXECUTE limited").to_arrow_table()


def test_registered_parquet_keeps_footers_while_native_sources_refresh(
    tmp_path: Path, moto_s3, caplog
) -> None:
    import logging

    import pyarrow.dataset as ds

    client, filesystem = moto_s3
    path = tmp_path / "file.parquet"
    _write(path, "parquet", [1, 2, 3])
    payload = path.read_bytes()
    for index in range(4):
        client.put_object(Bucket="docs", Key=f"shared/{index}.parquet", Body=payload)

    dataset = ds.dataset("docs/shared/", filesystem=filesystem, format="parquet")
    with chowder.Engine() as engine:
        engine._register_dataset("registered_data", dataset)
        registered_query = "SELECT SUM(v) AS total FROM registered_data"

        def check(run: Callable[[], pa.Table], total: int, gets: int, *, lists: int) -> None:
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="werkzeug"):
                assert run().to_pylist() == [{"total": total}]
            messages = [record.message for record in caplog.records]
            assert sum("GET /docs/shared/" in message for message in messages) == gets, messages
            assert sum("GET /docs?list-type=2" in message for message in messages) == lists

        def read_registered() -> pa.Table:
            return engine.sql(registered_query).to_arrow_table()

        check(read_registered, 24, 8, lists=0)
        check(read_registered, 24, 4, lists=0)

        def read_native() -> pa.Table:
            return engine.sql(
                "SELECT SUM(v) AS total FROM read_parquet('s3://docs/shared/')"
            ).to_arrow_table()

        check(read_native, 24, 8, lists=1)
        client.put_object(Bucket="docs", Key="shared/new.parquet", Body=payload)
        check(read_native, 30, 10, lists=1)
        check(read_registered, 24, 4, lists=0)


@pytest.mark.parametrize("mode", ["relation", "view", "prepared"])
@pytest.mark.parametrize("selection", ["directory", "glob"])
def test_parquet_limit_reruns_only_open_needed_files(
    tmp_path: Path, moto_s3, caplog, mode: str, selection: str
) -> None:
    import logging
    import re

    client, _ = moto_s3
    path = tmp_path / "file.parquet"

    def put_all(values: list[int]) -> None:
        _write(path, "parquet", values)
        for index in range(20):
            client.put_object(
                Bucket="docs", Key=f"limited/{index:02}.parquet", Body=path.read_bytes()
            )

    put_all([7, 8, 9])
    source = "s3://docs/limited/" + ("*.parquet" if selection == "glob" else "")
    with chowder.Engine() as engine:
        run = _saved_parquet_runner(engine, f"SELECT v FROM read_parquet('{source}') LIMIT 1", mode)
        assert run().to_pylist() == [{"v": 7}]

        def check(expected: int) -> None:
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="werkzeug"):
                assert run().to_pylist() == [{"v": expected}]
            messages = [record.message for record in caplog.records]
            gets = [
                match.group(1)
                for message in messages
                if (match := re.search(r"GET (/docs/limited/[^ ]+)", message))
            ]
            # Freshness needs a footer and data GET, but only for the file actually read.
            assert len(gets) == 2, messages
            assert len(set(gets)) == 1, messages
            assert sum("GET /docs?list-type=2" in message for message in messages) == 1
            assert not any("HEAD /docs/limited/" in message for message in messages)

        check(7)
        check(7)
        put_all([90, *range(1000)])
        check(90)


@pytest.mark.parametrize("mode", ["relation", "view", "prepared"])
def test_filtered_parquet_limit_does_not_fetch_footers_during_planning(
    tmp_path: Path, moto_s3, caplog, record_testsuite_property, mode: str
) -> None:
    import logging
    import re

    client, _ = moto_s3
    path = tmp_path / "file.parquet"
    _write(path, "parquet", [7, 8, 9])
    for index in range(20):
        client.put_object(Bucket="docs", Key=f"filtered/{index:02}.parquet", Body=path.read_bytes())
    query = "SELECT v FROM read_parquet('s3://docs/filtered/') WHERE v >= 7 LIMIT 1"
    with chowder.Engine() as engine:
        relation = engine.sql(query) if mode == "relation" else None
        if mode == "view":
            engine.sql(f"CREATE VIEW filtered AS {query}").to_arrow_table()
        elif mode == "prepared":
            engine.sql(f"PREPARE filtered AS {query}").to_arrow_table()

        def result():
            if relation is not None:
                return relation
            return engine.sql("SELECT * FROM filtered" if mode == "view" else "EXECUTE filtered")

        assert result().to_arrow_table().to_pylist() == [{"v": 7}]

        for attempt in range(2):
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="werkzeug"):
                reader = pa.RecordBatchReader.from_stream(result())
            planning = [record.message for record in caplog.records]
            assert sum("GET /docs?list-type=2" in message for message in planning) == 1
            assert not any("GET /docs/filtered/" in message for message in planning), planning
            assert not any("HEAD /docs/filtered/" in message for message in planning), planning
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="werkzeug"), reader:
                assert reader.read_all().to_pylist() == [{"v": 7}]
            gets = [
                match.group(1)
                for record in caplog.records
                if (match := re.search(r"GET (/docs/filtered/[^ ]+)", record.message))
            ]
            # Reader buffering may open more files; do not make eager planning a prerequisite.
            assert 0 < len(gets) <= 40, gets
            record_testsuite_property(f"filtered_limit_execution_gets_{mode}_{attempt}", len(gets))


@pytest.mark.parametrize("mode", ["relation", "view", "prepared"])
@pytest.mark.parametrize("selection", ["directory", "glob"])
@pytest.mark.parametrize(
    "projection,suffix",
    [
        ("v", "LIMIT 1"),
        ("v", "WHERE v = 42 LIMIT 1"),
        ("v", "ORDER BY v DESC LIMIT 3 OFFSET 1"),
        ("v", "LIMIT 0"),
        ("COUNT(*) AS n", "LIMIT 1"),
    ],
    ids=["plain", "filter", "ordered-offset", "zero", "aggregate"],
)
def test_parquet_limits_preserve_freshness_and_query_semantics(
    tmp_path: Path, moto_s3, mode: str, selection: str, projection: str, suffix: str
) -> None:
    client, _ = moto_s3

    def put(name: str, values: list[int]) -> None:
        path = tmp_path / name
        pq.write_table(pa.table({"v": pa.array(values, type=pa.int64())}), path)
        client.put_object(Bucket="docs", Key=f"changing/{name}", Body=path.read_bytes())

    put("a.parquet", [1, 2])
    put("empty.parquet", [])
    client.put_object(Bucket="docs", Key="changing/zero.parquet", Body=b"")
    source = "s3://docs/changing/" + ("*.parquet" if selection == "glob" else "")
    with chowder.Engine() as engine, duckdb.connect() as reference:
        run = _saved_parquet_runner(
            engine, f"SELECT {projection} FROM read_parquet('{source}') {suffix}", mode
        )

        def check() -> None:
            files = ",".join(f"'{path}'" for path in sorted(tmp_path.glob("*.parquet")))
            expected = reference.execute(
                f"SELECT {projection} FROM read_parquet([{files}]) {suffix}"
            ).fetchall()
            result = run().to_pylist()
            assert [tuple(row.values()) for row in result] == expected

        check()
        put("a.parquet", [42, *range(100, 1124)])
        check()
        put("new.parquet", [42, 5000])
        check()
        (tmp_path / "a.parquet").unlink()
        client.delete_object(Bucket="docs", Key="changing/a.parquet")
        check()
        put("new.parquet", [])
        check()


def test_prepared_statements_persist_across_executions(tmp_path: Path) -> None:
    path = tmp_path / "intervening.csv"
    _write(path, "csv", [7])
    with chowder.Engine() as engine:
        engine.sql("PREPARE constant AS SELECT 42 AS answer").to_arrow_table()
        engine.sql("PREPARE parameterized(INT) AS SELECT $1 + 1 AS answer").to_arrow_table()
        for value in (1, 41):
            assert engine.sql("EXECUTE constant").to_arrow_table().to_pylist() == [{"answer": 42}]
            assert engine.read_csv(path).to_arrow_table().to_pylist() == [{"v": 7}]
            assert engine.sql(f"EXECUTE parameterized({value})").to_arrow_table().to_pylist() == [
                {"answer": value + 1}
            ]
        engine.sql("DEALLOCATE constant").to_arrow_table()
        with pytest.raises(Exception, match="Prepared statement 'constant' does not exist"):
            engine.sql("EXECUTE constant")
        assert engine.sql("EXECUTE parameterized(9)").to_arrow_table().to_pylist() == [
            {"answer": 10}
        ]


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
def test_prepared_sources_refresh_without_losing_statement(tmp_path: Path, kind: str) -> None:
    _write(tmp_path / f"a.{kind}", kind, [1])
    with chowder.Engine() as engine:
        engine.sql(
            f"PREPARE files AS SELECT v FROM read_{kind}('{tmp_path}/') ORDER BY v"
        ).to_arrow_table()
        assert engine.sql("EXECUTE files").to_arrow_table().to_pylist() == [{"v": 1}]
        _write(tmp_path / f"b.{kind}", kind, [2])
        assert engine.sql("EXECUTE files").to_arrow_table().to_pylist() == [{"v": 1}, {"v": 2}]
        _write(tmp_path / f"a.{kind}", kind, list(range(1000)))
        assert engine.sql("EXECUTE files").to_arrow_table().num_rows == 1001


@pytest.mark.parametrize("mode", ["query", "relation", "ctas"])
def test_sql_runtime_memory_limit_persists_and_can_be_reset(mode: str) -> None:
    query = "SELECT i, count(*) FROM generate_series(1, 10000) AS t(i) GROUP BY i"
    with chowder.Engine() as engine:
        relation = engine.sql(query) if mode == "relation" else None
        if relation is not None:
            relation.to_arrow_table()
        engine.sql("SET datafusion.runtime.memory_limit = '1K'").to_arrow_table()
        with pytest.raises(Exception, match="pool_size: 1024"):
            result = (
                relation
                if relation is not None
                else engine.sql(f"CREATE TABLE bounded AS {query}" if mode == "ctas" else query)
            )
            result.to_arrow_table()
        engine.sql("RESET datafusion.runtime.memory_limit").to_arrow_table()
        result = relation if relation is not None else engine.sql(query)
        assert result.to_arrow_table().num_rows == 10000


@pytest.mark.parametrize("selection", ["file", "glob", "directory"])
@pytest.mark.parametrize("collect_statistics", [True, False])
def test_native_parquet_keeps_row_scan_planning_and_refreshes_counts(
    tmp_path: Path, selection: str, collect_statistics: bool
) -> None:
    path = tmp_path / "a.parquet"
    _write(path, "parquet", [1, 2, 3])
    source = {"file": str(path), "glob": f"{tmp_path}/*.parquet", "directory": f"{tmp_path}/"}[
        selection
    ]
    with chowder.Engine() as engine:
        engine.sql(
            f"SET datafusion.execution.collect_statistics = {str(collect_statistics).lower()}"
        ).to_arrow_table()
        relation = engine.sql(f"SELECT COUNT(*) AS n FROM read_parquet('{source}')")
        for values in ([1, 2, 3], list(range(1000)), [7]):
            _write(path, "parquet", values)
            plan = relation.explain()
            assert "DataSourceExec" in plan, plan
            assert relation.to_arrow_table().to_pylist() == [{"n": len(values)}]


def test_saved_and_fresh_parquet_schemas_remain_independent(tmp_path: Path) -> None:
    path = tmp_path / "changing.parquet"
    pq.write_table(pa.table({"v": [1, 2, 3]}), path)
    with chowder.Engine() as engine:
        saved = engine.read_parquet(path)
        assert saved.to_arrow_table().num_rows == 3
        pq.write_table(pa.table({"extra": [10, 20, 30], "v": [1, 2, 3]}), path)
        result = engine.sql(
            f"SELECT saved.v, fresh.extra FROM saved "
            f"JOIN read_parquet('{path}') fresh ON saved.v = fresh.v ORDER BY saved.v"
        )
        assert result.to_arrow_table().to_pylist() == [
            {"v": 1, "extra": 10},
            {"v": 2, "extra": 20},
            {"v": 3, "extra": 30},
        ]


def _write(path: Path, kind: str, values: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "csv":
        path.write_text("v\n" + "".join(f"{value}\n" for value in values))
    elif kind == "json":
        path.write_text("".join(json.dumps({"v": value}) + "\n" for value in values))
    else:
        pq.write_table(pa.table({"v": values}), path)


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("selection", ["directory", "glob", "file"])
@pytest.mark.parametrize("mode", ["query", "relation", "view"])
@pytest.mark.parametrize("remote", [False, True])
def test_file_changes_match_duckdb(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    kind: str,
    selection: str,
    mode: str,
    remote: bool,
) -> None:
    client = request.getfixturevalue("moto_s3")[0] if remote else None
    directory = tmp_path / "data"
    directory.mkdir()
    a = directory / f"a.{kind}"
    b = directory / f"b.{kind}"

    def write(path: Path, values: list[int]) -> None:
        _write(path, kind, values)
        if client is not None:
            client.put_object(Bucket="docs", Key=f"data/{path.name}", Body=path.read_bytes())

    def remove(path: Path) -> None:
        path.unlink()
        if client is not None:
            client.delete_object(Bucket="docs", Key=f"data/{path.name}")

    write(a, [1, 2, 3])
    suffix = {"directory": "", "glob": f"/*.{kind}", "file": f"/a.{kind}"}[selection]
    source = ("s3://docs/data" if remote else str(directory)) + suffix
    reference = str(a) if selection == "file" else f"{directory}/*.{kind}"
    sql = f"SELECT v FROM read_{kind}('{source}') ORDER BY v"
    reference_sql = f"SELECT v FROM read_{kind}('{reference}') ORDER BY v"

    with chowder.Engine() as engine, duckdb.connect() as reference_engine:
        relation = engine.sql(sql) if mode == "relation" else None
        reference_relation = reference_engine.sql(reference_sql) if mode == "relation" else None
        if mode == "view":
            engine.sql(f"CREATE VIEW changing_files AS {sql}").close()
            reference_engine.execute(f"CREATE VIEW changing_files AS {reference_sql}")

        def check(expected: list[int]) -> None:
            reference_rows = (
                reference_relation.fetchall()
                if reference_relation is not None
                else reference_engine.execute(
                    "SELECT * FROM changing_files ORDER BY v" if mode == "view" else reference_sql
                ).fetchall()
            )
            result = (
                relation
                if relation is not None
                else engine.sql(
                    "SELECT * FROM changing_files ORDER BY v" if mode == "view" else sql
                )
            )
            assert [row[0] for row in reference_rows] == expected
            assert result.to_arrow_table().to_pylist() == [{"v": value} for value in expected]

        check([1, 2, 3])
        write(b, [4, 5])
        extra = [] if selection == "file" else [4, 5]
        check(sorted([1, 2, 3, *extra]))
        write(a, list(range(1000)))
        check(sorted([*range(1000), *extra]))
        write(a, [100, 101])
        check(sorted([100, 101, *extra]))
        write(a, [200, 201])
        check(sorted([200, 201, *extra]))
        remove(b)
        check([200, 201])
        if selection != "file":
            remove(a)
            # DuckDB rejects an empty glob; Chowder preserves its empty-table convention.
            result = (
                relation
                if relation is not None
                else engine.sql(
                    "SELECT * FROM changing_files ORDER BY v"
                    if mode == "view"
                    else f"SELECT * FROM read_{kind}('{source}')"
                )
            )
            assert result.to_arrow_table().num_rows == 0
            write(a, [300])
            check([300])


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("suffix", ["/", "/*"])
def test_same_prefix_in_different_buckets_stays_independent(
    tmp_path: Path, moto_s3, kind: str, suffix: str
) -> None:
    client, _ = moto_s3
    client.create_bucket(Bucket="other")
    fixture = tmp_path / "fixture"

    def put(bucket: str, values: list[int]) -> None:
        _write(fixture, kind, values)
        client.put_object(Bucket=bucket, Key=f"data/part.{kind}", Body=fixture.read_bytes())

    put("docs", [1])
    put("other", [10, 20])
    query = (
        f"SELECT 'a' AS source, v FROM read_{kind}('s3://docs/data{suffix}') "
        "UNION ALL "
        f"SELECT 'b' AS source, v FROM read_{kind}('s3://other/data{suffix}') "
        "ORDER BY source, v"
    )
    with chowder.Engine() as engine:
        relation = engine.sql(query)
        assert relation.to_arrow_table().to_pylist() == [
            {"source": "a", "v": 1},
            {"source": "b", "v": 10},
            {"source": "b", "v": 20},
        ]
        put("other", [30])
        assert relation.to_arrow_table().to_pylist() == [
            {"source": "a", "v": 1},
            {"source": "b", "v": 30},
        ]


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
def test_executions_keep_independent_file_sets(tmp_path: Path, kind: str) -> None:
    _write(tmp_path / f"a.{kind}", kind, [1])
    with chowder.Engine() as engine:
        first = engine.sql(f"SELECT v FROM read_{kind}('{tmp_path}/') ORDER BY v")
        _write(tmp_path / f"b.{kind}", kind, [2])
        second = engine.sql(f"SELECT v FROM read_{kind}('{tmp_path}/') ORDER BY v")
        assert second.to_arrow_table().to_pylist() == [{"v": 1}, {"v": 2}]
        assert first.to_arrow_table().to_pylist() == [{"v": 1}]
        assert first.to_arrow_table().to_pylist() == [{"v": 1}, {"v": 2}]


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("remote", [False, True])
def test_file_rewrite_after_directory_read(
    tmp_path: Path, request: pytest.FixtureRequest, kind: str, remote: bool
) -> None:
    client = request.getfixturevalue("moto_s3")[0] if remote else None
    path = tmp_path / f"data.{kind}"
    directory = "s3://docs/data/" if remote else f"{tmp_path}/"
    source = f"{directory}{path.name}"

    def replace(values: list[int]) -> None:
        _write(path, kind, values)
        if client is not None:
            client.put_object(Bucket="docs", Key=f"data/{path.name}", Body=path.read_bytes())

    replace([1])
    with chowder.Engine() as engine:
        assert (
            engine.sql(f"SELECT * FROM read_{kind}('{directory}')").to_arrow_table().num_rows == 1
        )
        saved = engine.sql(f"SELECT v FROM read_{kind}('{source}') ORDER BY v")
        assert saved.to_arrow_table().to_pylist() == [{"v": 1}]
        for values in (list(range(1000)), [2]):
            replace(values)
            expected = [{"v": value} for value in values]
            assert saved.to_arrow_table().to_pylist() == expected
            assert (
                engine.sql(f"SELECT v FROM read_{kind}('{source}') ORDER BY v")
                .to_arrow_table()
                .to_pylist()
                == expected
            )


def test_new_queries_reinfer_schema_but_saved_relations_keep_bound_columns(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"v": [1]}), path)
    with chowder.Engine() as engine:
        relation = engine.sql(f"SELECT * FROM read_parquet('{tmp_path}/')")
        assert relation.to_arrow_table().to_pylist() == [{"v": 1}]
        pq.write_table(pa.table({"v": [2], "extra": [3]}), path)
        assert relation.schema.names == ["v"]
        assert relation.to_arrow_table().to_pylist() == [{"v": 2}]
        assert engine.sql(
            f"SELECT * FROM read_parquet('{tmp_path}/')"
        ).to_arrow_table().to_pylist() == [{"v": 2, "extra": 3}]


def test_same_size_and_mtime_rewrite_refreshes_parquet_pruning(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"

    def write(values: list[int]) -> None:
        pq.write_table(pa.table({"v": values}), path, compression="NONE", use_dictionary=False)

    write([1, 2])
    original = path.stat()
    sql = f"SELECT v FROM read_parquet('{tmp_path}/') WHERE v > 100 ORDER BY v"
    with chowder.Engine() as engine:
        relation = engine.sql(sql)
        assert relation.to_arrow_table().num_rows == 0
        write([101, 102])
        assert path.stat().st_size == original.st_size
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        assert relation.to_arrow_table().to_pylist() == [{"v": 101}, {"v": 102}]


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("selection", ["directory", "slash", "glob"])
def test_ctas_and_insert_refresh_in_the_same_engine(
    tmp_path: Path, request: pytest.FixtureRequest, kind: str, remote: bool, selection: str
) -> None:
    client = request.getfixturevalue("moto_s3")[0] if remote else None
    folder = tmp_path / "data"
    folder.mkdir()
    root = "s3://docs/data" if remote else str(folder)
    suffix = {"directory": "", "slash": "/", "glob": f"/*.{kind}"}[selection]
    source = f"read_{kind}('{root}{suffix}')"

    def put(name: str, values: list[int]) -> None:
        path = folder / f"{name}.{kind}"
        _write(path, kind, values)
        if client is not None:
            client.put_object(Bucket="docs", Key=f"data/{path.name}", Body=path.read_bytes())

    put("a", [1])
    with chowder.Engine() as engine:
        engine.sql(f"CREATE TABLE t1 AS SELECT * FROM {source}").close()
        put("b", [2])
        engine.sql(f"CREATE TABLE t2 AS SELECT * FROM {source}").close()
        assert engine.sql("SELECT * FROM t2 ORDER BY v").to_arrow_table().to_pylist() == [
            {"v": 1},
            {"v": 2},
        ]
        engine.sql(f"INSERT INTO t1 SELECT * FROM {source}").to_arrow_table()
        assert engine.sql("SELECT * FROM t1 ORDER BY v").to_arrow_table().to_pylist() == [
            {"v": 1},
            {"v": 1},
            {"v": 2},
        ]


@pytest.mark.parametrize("mode", ["select", "ctas", "insert"])
@pytest.mark.parametrize("aggregate", ["sum", "count"])
def test_parquet_binding_and_scan_share_listing_and_footers(
    tmp_path: Path, moto_s3, caplog, mode: str, aggregate: str
) -> None:
    import logging

    client, _ = moto_s3
    path = tmp_path / "file.parquet"
    for value in range(4):
        _write(path, "parquet", [value, value + 10, value + 30])
        client.put_object(Bucket="docs", Key=f"requests/{value}.parquet", Body=path.read_bytes())
    expression = "SUM(v)" if aggregate == "sum" else "COUNT(*)"
    total = 178 if aggregate == "sum" else 12
    query = f"SELECT {expression} AS total FROM read_parquet('s3://docs/requests/')"
    with chowder.Engine() as engine:
        if mode == "insert":
            engine.sql("CREATE TABLE totals(total BIGINT)").close()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="werkzeug"):
            if mode == "select":
                assert engine.sql(query).to_arrow_table().to_pylist() == [{"total": total}]
            else:
                statement = (
                    f"CREATE TABLE totals AS {query}"
                    if mode == "ctas"
                    else f"INSERT INTO totals {query}"
                )
                engine.sql(statement).to_arrow_table()
        messages = [record.message for record in caplog.records]
        assert sum("GET /docs?list-type=2" in message for message in messages) == 1
        assert not any("HEAD /docs/requests/" in message for message in messages)
        # The native reader can count rows from footers without decoding column data.
        assert sum("GET /docs/requests/" in message for message in messages) == (
            8 if aggregate == "sum" else 4
        )
        if mode != "select":
            assert engine.sql("SELECT * FROM totals").to_arrow_table().to_pylist() == [
                {"total": total}
            ]


@pytest.mark.parametrize("kind", ["csv", "json"])
@pytest.mark.parametrize("mode", ["relation", "view", "query"])
def test_reordered_columns_follow_names_like_duckdb(tmp_path: Path, kind: str, mode: str) -> None:
    first = tmp_path / f"a.{kind}"
    second = tmp_path / f"b.{kind}"
    first.write_text("a,b\n1,2\n" if kind == "csv" else '{"a":1,"b":2}\n')
    source = f"read_{kind}('{tmp_path}/*.{kind}')"
    with chowder.Engine() as engine, duckdb.connect() as reference:
        relation = engine.sql(f"SELECT a,b FROM {source} ORDER BY a")
        assert relation.to_arrow_table().to_pylist() == [{"a": 1, "b": 2}]
        reference.sql(f"SELECT a,b FROM {source} ORDER BY a").fetchall()
        if mode == "view":
            engine.sql(f"CREATE VIEW reordered AS SELECT a,b FROM {source}").close()
        second.write_text("b,a\n20,10\n" if kind == "csv" else '{"b":20,"a":10}\n')
        expected = [
            {"a": a, "b": b}
            for a, b in reference.sql(f"SELECT a,b FROM {source} ORDER BY a").fetchall()
        ]
        result = (
            relation
            if mode == "relation"
            else engine.sql(
                "SELECT * FROM reordered ORDER BY a"
                if mode == "view"
                else f"SELECT a,b FROM {source} ORDER BY a"
            )
        )
        assert (
            result.to_arrow_table().to_pylist()
            == expected
            == [{"a": 1, "b": 2}, {"a": 10, "b": 20}]
        )
        assert engine.sql(f"SELECT COUNT(*) AS n FROM {source}").to_arrow_table().to_pylist() == [
            {"n": 2}
        ]
        assert engine.sql(f"SELECT a FROM {source} WHERE b=20").to_arrow_table().to_pylist() == [
            {"a": 10}
        ]


@pytest.mark.parametrize("quoted", [False, True])
def test_csv_header_mapping_supports_large_and_multiline_headers(
    tmp_path: Path, quoted: bool
) -> None:
    import csv

    name = 'quoted,"\n日本' if quoted else "x" * 20000
    path = tmp_path / "file.csv"

    def write(names: list[str], values: list[int]) -> None:
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(names)
            writer.writerow(values)

    write([name, "b"], [1, 2])
    with chowder.Engine() as engine:
        relation = engine.read_csv(path)
        assert relation.to_arrow_table().to_pylist() == [{name: 1, "b": 2}]
        write(["b", name], [20, 10])
        assert relation.to_arrow_table().to_pylist() == [{name: 10, "b": 20}]


@pytest.mark.parametrize(
    "header", ["a", "x" * 20000, 'quoted,"\n日本'], ids=["short", "large", "multiline"]
)
def test_csv_http_without_range_support(tmp_path: Path, header: str) -> None:
    import csv
    import functools
    import http.server
    import threading

    path = tmp_path / "file.csv"

    def write(names: list[str], values: list[int]) -> None:
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(names)
            writer.writerow(values)

    requests: list[tuple[int, str | None]] = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def send_response(self, code: int, message: str | None = None) -> None:
            if self.command == "GET":
                requests.append((code, self.headers.get("Range")))
            super().send_response(code, message)

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(tmp_path))
    )
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        write([header, "b"], [1, 2])
        with chowder.Engine() as engine:
            relation = engine.read_csv(f"http://127.0.0.1:{server.server_port}/file.csv")
            assert relation.to_arrow_table().to_pylist() == [{header: 1, "b": 2}]
            write(["b", header], [20, 10])
            assert relation.to_arrow_table().to_pylist() == [{header: 10, "b": 20}]
        assert requests
        assert all(code == 200 and byte_range is None for code, byte_range in requests)
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


@pytest.mark.parametrize("remote", [False, True])
def test_naked_path_can_change_from_prefix_to_object(
    tmp_path: Path, request: pytest.FixtureRequest, remote: bool
) -> None:
    import shutil

    client = request.getfixturevalue("moto_s3")[0] if remote else None
    path = tmp_path / "data"
    path.mkdir()
    _write(path / "part.parquet", "parquet", [1])
    if client is not None:
        client.put_object(
            Bucket="docs", Key="data/part.parquet", Body=(path / "part.parquet").read_bytes()
        )
    source = "s3://docs/data" if remote else str(path)
    with chowder.Engine() as engine:
        relation = engine.sql(f"SELECT v FROM read_parquet('{source}')")
        assert relation.to_arrow_table().to_pylist() == [{"v": 1}]
        shutil.rmtree(path)
        _write(path, "parquet", [2, 3])
        if client is not None:
            client.delete_object(Bucket="docs", Key="data/part.parquet")
            client.put_object(Bucket="docs", Key="data", Body=path.read_bytes())
        assert relation.to_arrow_table().to_pylist() == [{"v": 2}, {"v": 3}]


def test_csv_missing_bound_column_fails_clearly_but_unused_columns_do_not(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2\n")
    with chowder.Engine() as engine:
        full = engine.read_csv(path)
        only_a = engine.sql(f"SELECT a FROM read_csv('{path}')")
        assert full.to_arrow_table().to_pylist() == [{"a": 1, "b": 2}]
        assert only_a.to_arrow_table().to_pylist() == [{"a": 1}]
        path.write_text("c,a\n30,10\n")
        assert only_a.to_arrow_table().to_pylist() == [{"a": 10}]
        with pytest.raises(Exception, match=r"missing bound column.*b"):
            full.to_arrow_table()


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
def test_copy_refreshes_source_files_between_executions(tmp_path: Path, kind: str) -> None:
    folder = tmp_path / "input"
    folder.mkdir()
    _write(folder / f"a.{kind}", kind, [1])
    with chowder.Engine() as engine:
        for index, expected in enumerate(([1], [1, 2])):
            if index:
                _write(folder / f"b.{kind}", kind, [2])
            output = tmp_path / f"output-{index}"
            engine.sql(
                f"COPY (SELECT v FROM read_{kind}('{folder}/')) TO '{output}' STORED AS PARQUET"
            ).to_arrow_table()
            assert sorted(pq.read_table(output).column("v").to_pylist()) == expected


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
def test_explicit_files_use_one_head_for_each_execution(
    tmp_path: Path, moto_s3, caplog, kind: str
) -> None:
    import logging

    client, _ = moto_s3
    path = tmp_path / "file"
    _write(path, kind, [1])
    client.put_object(Bucket="docs", Key="explicit", Body=path.read_bytes())
    with chowder.Engine() as engine, caplog.at_level(logging.INFO, logger="werkzeug"):
        caplog.clear()
        relation = engine.sql(f"SELECT v FROM read_{kind}('s3://docs/explicit')")
        for index in range(2):
            if index:
                caplog.clear()
            assert relation.to_arrow_table().to_pylist() == [{"v": 1}]
            assert sum("HEAD /docs/explicit " in record.message for record in caplog.records) == 1
