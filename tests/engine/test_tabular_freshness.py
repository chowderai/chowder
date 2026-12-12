"""Native tabular readers discover file changes between executions."""

import contextlib
import json
import subprocess
import sys
from pathlib import Path

import chowder
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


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

        def read_chowder(query: str = sql) -> pa.Table:
            result = (
                relation
                if relation is not None
                else engine.sql(
                    "SELECT * FROM changing_files ORDER BY v" if mode == "view" else query
                )
            )
            return result.to_arrow_table()

        def check(expected: list[int]) -> None:
            reference_rows = (
                reference_relation.fetchall()
                if reference_relation is not None
                else reference_engine.execute(
                    "SELECT * FROM changing_files ORDER BY v" if mode == "view" else reference_sql
                ).fetchall()
            )
            assert [row[0] for row in reference_rows] == expected
            assert read_chowder().to_pylist() == [{"v": value} for value in expected]

        check([1, 2, 3])
        write(b, [4, 5])
        extra = [] if selection == "file" else [4, 5]
        check(sorted([1, 2, 3, *extra]))
        write(a, list(range(1000)))
        check(sorted([*range(1000), *extra]))
        write(a, [100, 101])
        check(sorted([100, 101, *extra]))
        replacement = [200, 201, 202, 203, 204]
        write(a, replacement)
        check(sorted([*replacement, *extra]))
        remove(b)
        check(replacement)
        remove(a)
        if selection == "file":
            with pytest.raises(chowder.SQLPlanningError, match=rf"file not found: .*a\.{kind}"):
                read_chowder()
        elif selection == "directory" and mode == "query" and remote:
            # After the last object is removed, a new query needs a trailing slash to
            # identify this as a prefix. Saved queries already know it is a prefix.
            with pytest.raises(chowder.SQLPlanningError, match="file not found: data"):
                read_chowder()
            assert read_chowder(f"SELECT * FROM read_{kind}('{source}/')").num_rows == 0
        else:
            assert read_chowder(f"SELECT * FROM read_{kind}('{source}')").num_rows == 0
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
        put("other", [30, 40, 50])
        assert relation.to_arrow_table().to_pylist() == [
            {"source": "a", "v": 1},
            {"source": "b", "v": 30},
            {"source": "b", "v": 40},
            {"source": "b", "v": 50},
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


@pytest.mark.parametrize("source,gets", [("dataset", (8, 4)), ("sql", (8, 4))])
def test_parquet_footer_reads(tmp_path: Path, moto_s3, caplog, source, gets) -> None:
    import logging

    import pyarrow.dataset as ds

    client, filesystem = moto_s3
    path = tmp_path / "file.parquet"
    _write(path, "parquet", [1, 2, 3])
    payload = path.read_bytes()
    for index in range(4):
        client.put_object(Bucket="docs", Key=f"registered/{index}.parquet", Body=payload)

    dataset = ds.dataset("docs/registered/", filesystem=filesystem, format="parquet")
    with chowder.Engine() as engine:
        # Both producers can reuse their own metadata on stable input.
        if source == "dataset":
            engine._register_dataset("registered_data", dataset)
            sql = "SELECT SUM(v) AS total FROM registered_data"
        else:
            sql = "SELECT SUM(v) AS total FROM read_parquet('s3://docs/registered/')"
        for expected_gets in gets:
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="werkzeug"):
                result = engine.sql(sql).to_arrow_table()
            assert result.to_pylist() == [{"total": 24}]
            assert (
                sum("GET /docs/registered/" in record.message for record in caplog.records)
                == expected_gets
            )


def test_large_csv_directory_executes(tmp_path: Path) -> None:
    count = 4_000
    for index in range(count):
        (tmp_path / f"{index}.csv").write_text("v\n1\n")
    query = f"SELECT COUNT(*) AS n, SUM(v) AS total FROM read_csv('{tmp_path}/')"
    # Use a watchdog rather than a tight wall-clock benchmark on shared CI runners.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, chowder; "
            "actual = chowder.sql(sys.argv[1]).to_arrow_table().to_pylist(); "
            "assert actual == [{'n': 4000, 'total': 4000}], actual",
            query,
        ],
        check=True,
        timeout=90,
    )


@pytest.mark.parametrize("remote", [False, True])
def test_statistics_answers_follow_file_rewrites(
    tmp_path: Path, request: pytest.FixtureRequest, remote: bool
) -> None:
    """S3 size and mtime can survive a same-second rewrite, leaving ETag as the signal."""
    client = request.getfixturevalue("moto_s3")[0] if remote else None
    path = tmp_path / "data.parquet"
    source = "s3://docs/data/data.parquet" if remote else str(path)

    def replace(body: bytes) -> None:
        path.write_bytes(body)
        if client is not None:
            client.put_object(Bucket="docs", Key="data/data.parquet", Body=body)

    count = f"SELECT count(*) AS n FROM read_parquet('{source}')"
    sql = f"SELECT count(*) AS n, min(v) AS lo, max(v) AS hi FROM read_parquet('{source}')"
    first, second = _same_size_parquet([1, 2, 3], [4, 5, 6, 7])
    replace(first)
    with chowder.Engine() as engine:
        plan = engine.sql(f"EXPLAIN {count}").to_arrow_table().column("plan")[-1].as_py()
        assert "DataSourceExec" not in plan, plan
        saved = engine.sql(count)
        assert saved.to_arrow_table().to_pylist() == [{"n": 3}]
        assert engine.sql(sql).to_arrow_table().to_pylist() == [{"n": 3, "lo": 1, "hi": 3}]
        replace(second)
        assert saved.to_arrow_table().to_pylist() == [{"n": 4}]
        expected = [{"n": 4, "lo": 4, "hi": 7}]
        assert engine.sql(sql).to_arrow_table().to_pylist() == expected
        replace(_parquet_bytes([7]))
        assert engine.sql(sql).to_arrow_table().to_pylist() == [{"n": 1, "lo": 7, "hi": 7}]


def test_float_bounds_with_nan_are_not_answered_from_statistics(tmp_path: Path) -> None:
    """Parquet bounds can omit NaN even when DataFusion returns it for MAX."""
    pq.write_table(pa.table({"x": [1.0, float("nan"), -2.0]}), tmp_path / "data.parquet")
    with chowder.Engine() as engine:
        row = (
            engine.sql(f"SELECT max(x) AS hi, min(x) AS lo FROM read_parquet('{tmp_path}/')")
            .to_arrow_table()
            .to_pylist()[0]
        )
    assert row["lo"] == -2.0
    assert row["hi"] != row["hi"], row  # NaN


def test_float_columns_with_nan_keep_their_rows(tmp_path: Path) -> None:
    """Equal finite bounds can hide NaNs and make a varying column look constant."""
    pq.write_table(pa.table({"x": [1.0, float("nan"), 1.0, 1.0]}), tmp_path / "data.parquet")
    source = f"read_parquet('{tmp_path}/')"
    with chowder.Engine() as engine:
        values = engine.sql(f"SELECT x FROM {source}").to_arrow_table().column("x").to_pylist()
        row = engine.sql(f"SELECT max(x) AS hi, min(x) AS lo, count(*) AS n FROM {source}")
        row = row.to_arrow_table().to_pylist()[0]
    assert sum(value != value for value in values) == 1, values
    assert row["hi"] != row["hi"], row  # NaN
    assert (row["lo"], row["n"]) == (1.0, 4)


def test_statistics_do_not_change_results(tmp_path: Path) -> None:
    folder = tmp_path / "parts"
    folder.mkdir()
    nan = float("nan")
    pq.write_table(
        pa.table({"i": [1, 1, None], "f": [1.0, nan, 1.0], "s": ["a", "a", None]}),
        folder / "a.parquet",
    )
    pq.write_table(
        pa.table({"i": [2, 3, 3], "f": [nan, 2.0, None], "s": ["b", None, "c"]}),
        folder / "b.parquet",
        row_group_size=1,
    )
    source = f"read_parquet('{folder}/')"
    queries = [
        f"SELECT i, f, s FROM {source} ORDER BY i NULLS LAST, s NULLS LAST, f NULLS LAST",
        f"SELECT count(*), count(i), count(f), count(s) FROM {source}",
        f"SELECT min(i), max(i), min(f), max(f), min(s), max(s) FROM {source}",
        f"SELECT count(*) FROM {source} WHERE i = 1 OR f > 1.5 OR s IS NULL",
        f"SELECT i FROM {source} WHERE i > 2 ORDER BY i",
    ]

    def answers(collect: str) -> list:
        with chowder.Engine() as engine:
            engine.sql(f"SET datafusion.execution.collect_statistics = {collect}").close()
            return [repr(engine.sql(q).to_arrow_table().to_pylist()) for q in queries]

    assert answers("true") == answers("false")


def test_unfiltered_limit_reads_only_the_footers_it_needs(tmp_path: Path) -> None:
    for index in range(64):
        _write(tmp_path / f"part-{index:02}.parquet", "parquet", [index] * 10)
    with chowder.Engine() as engine:
        plan = (
            engine.sql(f"EXPLAIN SELECT v FROM read_parquet('{tmp_path}/') LIMIT 5")
            .to_arrow_table()
            .column("plan")[-1]
            .as_py()
        )
        assert plan.count(".parquet") == 1, plan
        rows = engine.sql(f"SELECT v FROM read_parquet('{tmp_path}/') LIMIT 5").to_arrow_table()
        assert rows.num_rows == 5
        total = engine.sql(f"SELECT count(*) AS n FROM read_parquet('{tmp_path}/')")
        assert total.to_arrow_table().to_pylist() == [{"n": 640}]


def _parquet_bytes(values: list[int], pad: int = 0, column: str = "v") -> bytes:
    """Each unit of pad adds one byte of footer metadata."""
    import io

    table = pa.table({column: pa.array(values, pa.int64())})
    buffer = io.BytesIO()
    with pq.ParquetWriter(buffer, table.schema, store_schema=False) as writer:
        writer.write_table(table)
        writer.add_key_value_metadata({"pad": "x" * pad})
    return buffer.getvalue()


def _same_size_parquet(first: list[int], second: list[int]) -> tuple[bytes, bytes]:
    a, b = _parquet_bytes(first), _parquet_bytes(second)
    a, b = (
        _parquet_bytes(first, max(0, len(b) - len(a))),
        _parquet_bytes(second, max(0, len(a) - len(b))),
    )
    assert len(a) == len(b)
    return a, b


@contextlib.contextmanager
def _http_origin(state: dict):
    """Serve byte ranges with a fixed Last-Modified and a test-controlled ETag."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _send(self, body: bytes, status: int = 200, extra: tuple = ()) -> None:
            self.send_response(status)
            self.send_header("Last-Modified", "Wed, 09 Dec 2026 10:00:00 GMT")
            if state.get("etag"):
                self.send_header("ETag", state["etag"])
            self.send_header("Accept-Ranges", "bytes")
            for name, value in extra:
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_HEAD(self) -> None:
            self._send(state["body"])

        def do_GET(self) -> None:
            body = state["body"]
            requested = self.headers.get("Range")
            if not requested:
                state.get("gets", []).append((0, len(body) - 1))
                self._send(body)
                self.wfile.write(body)
                return
            start, end = requested.split("=")[1].split("-")
            start, end = int(start), int(end) if end else len(body) - 1
            state.get("gets", []).append((start, end))
            part = body[start : end + 1]
            content_range = f"bytes {start}-{start + len(part) - 1}/{len(body)}"
            self._send(part, 206, (("Content-Range", content_range),))
            self.wfile.write(part)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()


_STATS = "SELECT count(*) AS n, min(v) AS lo, max(v) AS hi FROM read_parquet('{url}/data.parquet')"


def test_footer_statistics_stay_with_their_origin() -> None:
    """The two origins deliberately reuse the same path, ETag, size and mtime."""
    first, second = _same_size_parquet([1, 2, 3], [4, 5, 6, 7])
    with (
        _http_origin({"body": first, "etag": '"same"'}) as a,
        _http_origin({"body": second, "etag": '"same"'}) as b,
        chowder.Engine() as engine,
    ):
        assert engine.sql(_STATS.format(url=a)).to_arrow_table().to_pylist() == [
            {"n": 3, "lo": 1, "hi": 3}
        ]
        assert engine.sql(_STATS.format(url=b)).to_arrow_table().to_pylist() == [
            {"n": 4, "lo": 4, "hi": 7}
        ]


def test_a_cold_remote_scan_reads_each_footer_once() -> None:
    body = _parquet_bytes(list(range(1000)))
    state = {"body": body, "etag": '"v1"', "gets": []}
    with _http_origin(state) as url, chowder.Engine() as engine:
        rows = engine.sql(f"SELECT v FROM read_parquet('{url}/data.parquet') LIMIT 1")
        assert rows.to_arrow_table().num_rows == 1
    footer_reads = [get for get in state["gets"] if get[1] == len(body) - 1]
    assert len(footer_reads) == 1, state["gets"]


@pytest.mark.parametrize("etags", [('"v1"', '"v2"'), (None, None)])
def test_a_same_size_rewrite_with_another_schema_is_reinferred(etags) -> None:
    first = _parquet_bytes([1, 2], column="a")
    second = _parquet_bytes([1, 2], column="b")
    assert len(first) == len(second)
    state = {"body": first, "etag": etags[0]}
    with _http_origin(state) as url, chowder.Engine() as engine:
        sql = f"SELECT * FROM read_parquet('{url}/data.parquet')"
        for _ in range(2):
            assert engine.sql(sql).to_arrow_table().column_names == ["a"]
        state.update(body=second, etag=etags[1])
        assert engine.sql(sql).to_arrow_table().to_pylist() == [{"b": 1}, {"b": 2}]


def test_inferred_schemas_belong_to_one_engine() -> None:
    state = {"body": _parquet_bytes([1], column="a"), "etag": '"same"'}
    with _http_origin(state) as url:
        sql = f"SELECT * FROM read_parquet('{url}/data.parquet')"
        with chowder.Engine() as engine:
            assert engine.sql(sql).to_arrow_table().column_names == ["a"]
        state["body"] = _parquet_bytes([1], column="b")
        with chowder.Engine() as engine:
            assert engine.sql(sql).to_arrow_table().column_names == ["b"]


def test_objects_without_a_strong_validator_never_answer_from_a_cached_footer() -> None:
    first, second = _same_size_parquet([1, 2, 3], [4, 5, 6, 7])
    state = {"body": first, "etag": None}
    with _http_origin(state) as url, chowder.Engine() as engine:
        sql = _STATS.format(url=url)
        assert engine.sql(sql).to_arrow_table().to_pylist() == [{"n": 3, "lo": 1, "hi": 3}]
        state["body"] = second
        assert engine.sql(sql).to_arrow_table().to_pylist() == [{"n": 4, "lo": 4, "hi": 7}]


def test_fresh_pyarrow_dataset_after_same_size_replace(tmp_path: Path) -> None:
    import os

    import pyarrow.dataset as ds

    folder = tmp_path / "parts"
    folder.mkdir()
    path = folder / "part.parquet"
    path.write_bytes(_parquet_bytes([1, 2, 3]))
    before = path.stat()
    parts = ds.dataset(str(folder))
    sql = "SELECT count(*) AS n, min(v) AS lo, max(v) AS hi FROM parts"
    with chowder.Engine() as engine:
        assert engine.sql(sql).to_arrow_table().to_pylist() == [{"n": 3, "lo": 1, "hi": 3}]
        replacement = folder / "part.tmp"
        replacement.write_bytes(_parquet_bytes([4, 5, 6]))
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        os.replace(replacement, path)
        parts = ds.dataset(str(folder))  # noqa: F841
        assert engine.sql(sql).to_arrow_table().to_pylist() == [{"n": 3, "lo": 4, "hi": 6}]


@pytest.mark.parametrize("collect", ["true", "false"])
@pytest.mark.parametrize("offset_ns", [0, 1])
def test_parquet_in_place_rewrite_invalidates_local_metadata(
    tmp_path: Path, offset_ns: int, collect: str
) -> None:
    """Rewriting the same inode can preserve both size and the local store's microsecond ETag."""
    import os

    path = tmp_path / "data.parquet"
    original, replacement = _same_size_parquet([1, 2, 3], [4, 5, 6, 7])
    stamp = 1_700_000_000_000_000_000

    def write(body: bytes, offset: int) -> None:
        path.write_bytes(body)
        os.utime(path, ns=(stamp, stamp + offset))

    write(original, 0)
    inode = path.stat().st_ino
    source = f"read_parquet('{path}')"
    with chowder.Engine() as engine:
        engine.sql(f"SET datafusion.execution.collect_statistics = {collect}").close()
        count = engine.sql(f"SELECT count(*) AS n FROM {source}")
        assert count.to_arrow_table().to_pylist() == [{"n": 3}]
        write(replacement, offset_ns)
        assert path.stat().st_ino == inode
        assert count.to_arrow_table().to_pylist() == [{"n": 4}]
        assert engine.sql(f"SELECT * FROM {source}").to_arrow_table().column(0).to_pylist() == [
            4,
            5,
            6,
            7,
        ]

        first, second = (_parquet_bytes([1], column=name) for name in ("a", "b"))
        assert len(first) == len(second)
        write(first, 0)
        assert engine.sql(f"SELECT * FROM {source}").to_arrow_table().to_pylist() == [{"a": 1}]
        write(second, offset_ns)
        assert engine.sql(f"SELECT * FROM {source}").to_arrow_table().to_pylist() == [{"b": 1}]


def test_remote_count_reuses_a_single_footer_range() -> None:
    body = _parquet_bytes(list(range(100_000)))
    state = {"body": body, "etag": '"v1"', "gets": []}
    with _http_origin(state) as url, chowder.Engine() as engine:
        query = f"SELECT count(*) AS n FROM read_parquet('{url}/data.parquet')"
        assert engine.sql(query).to_arrow_table().to_pylist() == [{"n": 100_000}]
        # Footer prefetch may overlap column data, so check the range ends at EOF.
        [(start, end)] = state["gets"]
        assert 0 < start <= end == len(body) - 1
        state["gets"].clear()
        assert engine.sql(query).to_arrow_table().to_pylist() == [{"n": 100_000}]
        assert state["gets"] == []


@pytest.mark.parametrize("limit, offset, expected", [(4, 0, 4), (5, 3, 5), (9, 7, 5)])
def test_count_over_limited_parquet(tmp_path: Path, limit: int, offset: int, expected: int) -> None:
    """A truncated scan's footer total cannot replace the count after LIMIT and OFFSET."""
    for index in range(3):
        _write(tmp_path / f"{index}.parquet", "parquet", [index] * 4)
    with chowder.Engine() as engine:
        sql = f"SELECT * FROM read_parquet('{tmp_path}/') LIMIT {limit} OFFSET {offset}"
        count = engine.sql(f"SELECT count(*) AS n FROM ({sql})")
        assert count.to_arrow_table().to_pylist() == [{"n": expected}]


@pytest.mark.parametrize("case", ["scan", "filter", "count"])
def test_parquet_replaced_between_bind_and_scan(tmp_path: Path, case: str) -> None:
    path = tmp_path / "data.parquet"

    def write(values: list[int]) -> None:
        replacement = path.with_suffix(".tmp")
        pq.write_table(
            pa.table({"v": values}),
            replacement,
            row_group_size=2,
            compression=None,
            use_dictionary=False,
        )
        replacement.replace(path)

    write([1, 2, 3, 4])
    values = [5, 6, 7, 8] if case == "filter" else [5, 6, 7, 8, 9, 10]
    projection = "count(*) AS v" if case == "count" else "v"
    predicate = " WHERE v <= 2 OR v >= 7" if case == "filter" else ""
    source = path if case == "scan" else tmp_path
    sql = f"CREATE TABLE t AS SELECT {projection} FROM read_parquet('{source}'){predicate}"
    with chowder.Engine() as engine:
        engine._session.sql(sql, None, lambda: write(values))
        actual = engine.sql("SELECT v FROM t ORDER BY v").to_arrow_table().column("v").to_pylist()
    assert actual == {"scan": values, "filter": [7, 8], "count": [6]}[case]


@pytest.mark.parametrize("kind", ["csv", "json"])
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("directory", [False, True])
def test_text_replaced_between_bind_and_scan(
    tmp_path: Path, request: pytest.FixtureRequest, kind: str, remote: bool, directory: bool
) -> None:
    client = request.getfixturevalue("moto_s3")[0] if remote else None
    path = tmp_path / f"data.{kind}"

    def write(value: int) -> None:
        replacement = path.with_suffix(".tmp")
        _write(replacement, kind, [value] * (10_000 * value))
        replacement.replace(path)
        if client is not None:
            client.put_object(Bucket="docs", Key=f"parts/{path.name}", Body=path.read_bytes())

    write(1)
    prefix = "s3://docs/parts/" if remote else f"{tmp_path}/"
    source = prefix if directory else prefix + path.name
    select = f"SELECT v FROM read_{kind}('{source}')"
    with chowder.Engine() as engine:
        engine.sql("SET datafusion.optimizer.repartition_file_min_size = 1").close()
        if remote:
            engine.sql(f"{select} LIMIT 1").close()
        engine._session.sql(f"CREATE TABLE t AS {select}", None, lambda: write(2))
        rows = engine.sql("SELECT v, count(*) AS n FROM t GROUP BY v").to_arrow_table()
    assert rows.to_pylist() == [{"v": 2, "n": 20_000}]


def test_parquet_in_place_rewrite_between_bind_and_scan(tmp_path: Path) -> None:
    import os

    path = tmp_path / "data.parquet"
    original, replacement = _same_size_parquet([1, 2, 3], [4, 5, 6, 7])
    path.write_bytes(original)
    before = path.stat()

    def rewrite() -> None:
        path.write_bytes(replacement)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

    with chowder.Engine() as engine:
        sql = f"CREATE TABLE t AS SELECT count(*) AS n FROM read_parquet('{path}')"
        engine._session.sql(sql, None, rewrite)
        assert engine.sql("SELECT n FROM t").to_arrow_table().to_pylist() == [{"n": 4}]


@pytest.mark.parametrize("remote", [False, True], ids=["local", "s3"])
@pytest.mark.parametrize("direct_glob", [False, True], ids=["directory", "glob"])
@pytest.mark.parametrize("placeholder", [False, True], ids=["new", "empty"])
def test_parquet_published_between_bind_and_scan(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    remote: bool,
    direct_glob: bool,
    placeholder: bool,
) -> None:
    client = request.getfixturevalue("moto_s3")[0] if remote else None

    def publish(name: str, body: bytes) -> None:
        if client is not None:
            client.put_object(Bucket="docs", Key=f"parts/{name}", Body=body)
        else:
            staging = tmp_path / "staging.tmp"
            staging.write_bytes(body)
            staging.replace(tmp_path / name)

    publish("a.parquet", _parquet_bytes([1]))
    if placeholder:
        publish("b.parquet", b"")
    second = _parquet_bytes([2])
    directory = "s3://docs/parts/" if remote else f"{tmp_path}/"
    glob = f"{directory}*.parquet"
    direct, saved = (glob, directory) if direct_glob else (directory, glob)
    with chowder.Engine() as engine:
        engine.sql(f"CREATE VIEW parts AS SELECT v FROM read_parquet('{saved}')").close()
        sql = f"""
            CREATE TABLE t AS
            SELECT 'direct' AS src, v FROM read_parquet('{direct}')
            UNION ALL SELECT 'view' AS src, v FROM parts
        """
        engine._session.sql(sql, None, lambda: publish("b.parquet", second))
        rows = engine.sql("SELECT src, v FROM t ORDER BY src, v").to_arrow_table()
    assert rows.to_pylist() == [{"src": src, "v": v} for src in ("direct", "view") for v in (1, 2)]


@pytest.mark.parametrize("literal_first", [False, True], ids=["directory-first", "literal-first"])
def test_remote_parquet_counts_refresh_after_binding(moto_s3, literal_first: bool) -> None:
    client, _ = moto_s3
    original, replacement = _same_size_parquet([1, 2], [3, 4, 5])

    def put(body: bytes) -> None:
        client.put_object(Bucket="docs", Key="parts/a.parquet", Body=body)

    put(original)
    root = "s3://docs/parts/"
    directory = f"SELECT count(*) AS n FROM read_parquet('{root}')"
    literal = f"SELECT count(*) AS n FROM read_parquet('{root}a.parquet')"
    first, second = (literal, directory) if literal_first else (directory, literal)
    with chowder.Engine() as engine:
        engine.sql(directory).close()
        sql = f"CREATE TABLE t AS {first} UNION ALL {second}"
        engine._session.sql(sql, None, lambda: put(replacement))
        assert engine.sql("SELECT n FROM t").to_arrow_table().column("n").to_pylist() == [3, 3]


@pytest.mark.parametrize("kind", ["parquet", "csv", "json"])
@pytest.mark.parametrize("partitions", [1, 3])
def test_native_file_groups_follow_execution_session(tmp_path, monkeypatch, kind, partitions):
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", str(partitions))
    for i in range(6):
        _write(tmp_path / f"{i}.{kind}", kind, [i, i + 1])
    source = f"read_{kind}('{tmp_path}/*.{kind}')"
    with chowder.Engine() as engine:
        with engine.sql(f"SELECT sum(v) FROM {source}") as query:
            assert f"file_groups={{{partitions} group" in query.explain()
            assert query.to_arrow_table()[0][0].as_py() == 36
            _write(tmp_path / f"new.{kind}", kind, [7])
            assert query.to_arrow_table()[0][0].as_py() == 43
        with engine.sql(f"SELECT v FROM {source} LIMIT 1") as limited:
            assert "file_groups={1 group" in limited.explain()
            assert limited.to_arrow_table().num_rows == 1
