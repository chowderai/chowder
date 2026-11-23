"""External file changes are visible between executions, as in DuckDB."""

import json
import os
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
def test_parquet_binding_and_scan_share_listing_and_footers(
    tmp_path: Path, moto_s3, caplog, mode: str
) -> None:
    import logging

    client, _ = moto_s3
    path = tmp_path / "file.parquet"
    for value in range(4):
        _write(path, "parquet", [value])
        client.put_object(Bucket="docs", Key=f"requests/{value}.parquet", Body=path.read_bytes())
    query = "SELECT SUM(v) AS total FROM read_parquet('s3://docs/requests/')"
    with chowder.Engine() as engine:
        if mode == "insert":
            engine.sql("CREATE TABLE totals(total BIGINT)").close()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="werkzeug"):
            if mode == "select":
                assert engine.sql(query).to_arrow_table().to_pylist() == [{"total": 6}]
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
        # One footer request and one column-data request per small file.
        assert sum("GET /docs/requests/" in message for message in messages) == 8
        if mode != "select":
            assert engine.sql("SELECT * FROM totals").to_arrow_table().to_pylist() == [{"total": 6}]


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
