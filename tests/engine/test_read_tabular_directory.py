"""Native tabular directory, glob, and file selection."""

import logging
from pathlib import Path

import chowder
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def _write(path: Path, kind: str, value: int) -> None:
    if kind == "csv":
        path.write_text(f"v\n{value}\n")
    elif kind == "json":
        path.write_text(f'{{"v": {value}}}\n')
    else:
        pq.write_table(pa.table({"v": [value]}), path)


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("nonstandard_extension", [False, True])
@pytest.mark.parametrize("remote", [False, True])
def test_saved_single_file_relation_reads_replacement(
    tmp_path: Path, moto_s3, kind: str, nonstandard_extension: bool, remote: bool
) -> None:
    client, _ = moto_s3
    extension = "unusual" if nonstandard_extension else kind
    path = tmp_path / f"data.{extension}"
    key = f"replacement/data.{extension}"
    source = f"s3://docs/{key}" if remote else str(path)

    def replace(values: list[int]) -> None:
        if kind == "csv":
            path.write_text("v\n" + "".join(f"{value}\n" for value in values))
        elif kind == "json":
            path.write_text("".join(f'{{"v": {value}}}\n' for value in values))
        else:
            pq.write_table(pa.table({"v": values}), path)
        if remote:
            client.put_object(Bucket="docs", Key=key, Body=path.read_bytes())

    replace([1, 2, 3])
    with chowder.Engine() as engine:
        relation = engine.sql(f"SELECT v FROM read_{kind}('{source}') ORDER BY v")
        for values in ([1, 2, 3], list(range(1000)), [90, 91]):
            replace(values)
            assert relation.to_arrow_table().to_pylist() == [{"v": value} for value in values]


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("remote", [False, True], ids=["local", "s3"])
def test_saved_single_file_relation_errors_when_file_disappears(
    tmp_path: Path, request: pytest.FixtureRequest, kind: str, remote: bool
) -> None:
    root = tmp_path / "data"
    filename = f"data.{kind}"
    client = request.getfixturevalue("moto_s3")[0] if remote else None
    _write_glob_files(root, kind, [(filename, 7)], client)
    base = "s3://docs/data" if remote else str(root)
    explicit_source = f"{base}/{filename}"

    with chowder.Engine() as engine:
        explicit = engine.sql(f"SELECT v FROM read_{kind}('{explicit_source}')")
        glob = engine.sql(f"SELECT v FROM read_{kind}('{base}/*.{kind}')")
        assert explicit.to_arrow_table().to_pylist() == [{"v": 7}]
        assert glob.to_arrow_table().to_pylist() == [{"v": 7}]

        if client is None:
            (root / filename).unlink()
        else:
            client.delete_object(Bucket="docs", Key=f"data/{filename}")

        with pytest.raises(
            chowder.SQLPlanningError, match=rf"file not found: .*data\.{kind}"
        ) as error:
            explicit.to_arrow_table()
        assert f"read_{kind}('{explicit_source}')" in str(error.value)
        assert glob.to_arrow_table().num_rows == 0


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("remote", [False, True], ids=["local", "s3"])
def test_initial_missing_file_is_distinct_from_prefix_and_glob(
    tmp_path: Path, request: pytest.FixtureRequest, kind: str, remote: bool
) -> None:
    root = tmp_path / "data"
    client = request.getfixturevalue("moto_s3")[0] if remote else None
    _write_glob_files(
        root,
        kind,
        [
            (f"missing.{kind}.bak", 1),
            (f"folders.{kind}/part.{kind}", 7),
            ("other-format/notes.txt", 9),
        ],
        client,
    )
    base = "s3://docs/data" if remote else str(root)
    missing = f"{base}/missing.{kind}"
    with chowder.Engine() as engine:
        with pytest.raises(chowder.SQLPlanningError, match="file not found") as error:
            engine.sql(f"SELECT * FROM read_{kind}('{missing}')")
        assert missing in str(error.value)

        folder = f"{base}/folders.{kind}"
        rows = engine.sql(f"SELECT v FROM read_{kind}('{folder}')").to_arrow_table()
        assert rows.to_pylist() == [{"v": 7}]
        for selector in [f"missing-*.{kind}", "other-format"]:
            rows = engine.sql(f"SELECT * FROM read_{kind}('{base}/{selector}')").to_arrow_table()
            assert rows.num_rows == 0


def test_initial_empty_directory_file_uri_without_trailing_slash(tmp_path: Path) -> None:
    with chowder.Engine() as engine:
        rows = engine.sql(f"SELECT * FROM read_csv('{tmp_path.as_uri()}')").to_arrow_table()
    assert rows.num_rows == 0


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
def test_saved_glob_listing_error_names_reader_and_full_glob(tmp_path: Path, moto_s3, kind: str):
    client, _ = moto_s3
    filename = f"nested/part.{kind}"
    _write_glob_files(tmp_path / "data", kind, [(filename, 7)], client)
    source = f"s3://docs/data/*/part.{kind}"

    with chowder.Engine() as engine:
        relation = engine.sql(f"SELECT v FROM read_{kind}('{source}')")
        assert relation.to_arrow_table().to_pylist() == [{"v": 7}]
        client.delete_object(Bucket="docs", Key=f"data/{filename}")
        client.delete_bucket(Bucket="docs")

        with pytest.raises(chowder.SQLPlanningError, match="NoSuchBucket") as error:
            relation.to_arrow_table()
        assert f"read_{kind}('{source}')" in str(error.value)


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("spelling", ["path", "path_slash", "uri", "uri_slash"])
def test_mixed_directory_filters_by_format(tmp_path: Path, kind: str, spelling: str) -> None:
    tmp_path = tmp_path / "mixed files % 日本"
    tmp_path.mkdir()
    _write(tmp_path / f"a.{kind}", kind, 1)
    _write(tmp_path / f"report%20v1.{kind}", kind, 5)
    nested = tmp_path / "nested"
    nested.mkdir()
    _write(nested / f"b.{kind.upper()}", kind, 2)
    if kind == "json":
        _write(tmp_path / "c.jsonl", kind, 3)
        _write(nested / "d.JSONL", kind, 4)
    (tmp_path / "notes.txt").write_text("not tabular data\nwrong,number,of,fields\n")
    (nested / "wrong.csv.json.bak").write_text("invalid data\n")
    (tmp_path / f".hidden.{kind}").write_text("invalid data\n")
    hidden = nested / ".hidden"
    hidden.mkdir()
    (hidden / f"data.{kind}").write_text("invalid data\n")
    for name in [
        f"_metadata.{kind}",
        f"_delta_log/checkpoint.{kind}",
        f"_temporary/part.{kind}",
        f"nested/_temporary/part.{kind}",
    ]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        _write(path, kind, 99)
    source = tmp_path.as_uri() if spelling.startswith("uri") else str(tmp_path)
    if spelling.endswith("slash"):
        source += "/"
    with chowder.Engine() as engine:
        rows = engine.sql(f"SELECT v FROM read_{kind}('{source}') ORDER BY v").to_arrow_table()
    assert rows.to_pylist() == [
        {"v": v} for v in ([1, 2, 3, 4, 5, 99] if kind == "json" else [1, 2, 5, 99])
    ]


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
def test_directory_without_matching_files_is_empty(tmp_path: Path, kind: str) -> None:
    (tmp_path / "notes.txt").write_text("not tabular data\n")
    with chowder.Engine() as engine:
        table = engine.sql(f"SELECT * FROM read_{kind}('{tmp_path}/')").to_arrow_table()
    assert table.num_rows == 0
    assert table.num_columns == 0


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
def test_directory_with_only_empty_matching_files_is_empty(tmp_path: Path, kind: str) -> None:
    (tmp_path / f"empty.{kind}").touch()
    with chowder.Engine() as engine:
        table = engine.sql(f"SELECT * FROM read_{kind}('{tmp_path}/')").to_arrow_table()
    assert table.num_rows == 0
    assert table.num_columns == 0


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("suffix", ["", "/"])
def test_object_store_mixed_directory(
    tmp_path: Path, moto_s3, kind: str, suffix: str, caplog
) -> None:
    client, _ = moto_s3
    for name, value in [
        (f"a.{kind}", 1),
        (f"nested/b.{kind.upper()}", 2),
        (f"nested/a space % 日本.{kind}", 3),
        (f"_b.{kind}", 4),
        (f"nested/_c.{kind}", 5),
        (f"_partition=one/_d.{kind}", 6),
        (f"_delta_log/checkpoint.{kind}", 99),
        (f"_temporary/part.{kind}", 99),
        (f"nested/_temporary/part.{kind}", 99),
    ]:
        path = tmp_path / "fixture"
        _write(path, kind, value)
        client.put_object(Bucket="docs", Key=f"folder/{name}", Body=path.read_bytes())
    client.put_object(Bucket="docs", Key="folder/notes.txt", Body=b"invalid data\n")
    with caplog.at_level(logging.INFO, logger="werkzeug"), chowder.Engine() as engine:
        rows = engine.sql(
            f"SELECT v FROM read_{kind}('s3://docs/folder{suffix}') ORDER BY v"
        ).to_arrow_table()
    assert rows.to_pylist() == [{"v": value} for value in range(1, 7)]
    assert not any("HEAD /docs/folder/" in record.message for record in caplog.records)
    assert sum("HEAD /docs/folder" in record.message for record in caplog.records) == (
        0 if suffix else 1
    )


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("suffix", ["", "/"])
def test_directory_keeps_underscore_files_and_hive_partitions(
    tmp_path: Path, kind: str, suffix: str
) -> None:
    for name, value in [
        (f"a.{kind}", 1),
        (f"_b.{kind}", 2),
        (f"nested/_c.{kind}", 3),
        (f"_partition=one/_d.{kind}", 4),
        (f"_archive/c.{kind}", 99),
        (f"nested/_temporary/part.{kind}", 99),
    ]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        _write(path, kind, value)
    with chowder.Engine() as engine:
        rows = engine.sql(
            f"SELECT v FROM read_{kind}('{tmp_path}{suffix}') ORDER BY v"
        ).to_arrow_table()
    assert rows.to_pylist() == [{"v": value} for value in range(1, 5)]


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
def test_directory_without_slash_probes_only_once(
    tmp_path: Path, moto_s3, kind: str, caplog
) -> None:
    client, _ = moto_s3
    path = tmp_path / "fixture"
    _write(path, kind, 1)
    client.put_object(Bucket="docs", Key=f"probe/data.{kind}", Body=path.read_bytes())
    with caplog.at_level(logging.INFO, logger="werkzeug"), chowder.Engine() as engine:
        rows = engine.sql(f"SELECT v FROM read_{kind}('s3://docs/probe')").to_arrow_table()
    assert rows.to_pylist() == [{"v": 1}]
    assert sum("HEAD /docs/probe" in record.message for record in caplog.records) == 1


def test_json_directory_with_only_jsonl(tmp_path: Path) -> None:
    """An empty .json match must not hide the .jsonl files."""
    _write(tmp_path / "data.jsonl", "json", 7)
    (tmp_path / "notes.txt").write_text("invalid JSON\n")
    with chowder.Engine() as engine:
        rows = engine.sql(f"SELECT v FROM read_json('{tmp_path}/')").to_arrow_table()
    assert rows.to_pylist() == [{"v": 7}]


def test_json_directory_infers_schema_across_both_extensions(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text('{"a": 1}\n')
    (tmp_path / "b.jsonl").write_text('{"b": "two"}\n')
    with chowder.Engine() as engine:
        rows = engine.sql(f"SELECT a, b FROM read_json('{tmp_path}/') ORDER BY a").to_arrow_table()
    assert rows.to_pylist() == [{"a": 1, "b": None}, {"a": None, "b": "two"}]


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("selection", ["data.txt", "*.txt", "*"])
@pytest.mark.parametrize("uri", [False, True])
def test_explicit_selection_preserves_nonstandard_extensions(
    tmp_path: Path, kind: str, selection: str, uri: bool
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    _write(inputs / "data.txt", kind, 9)
    base = inputs.as_uri() if uri else str(inputs)
    with chowder.Engine() as engine:
        rows = engine.sql(f"SELECT v FROM read_{kind}('{base}/{selection}')").to_arrow_table()
    assert rows.to_pylist() == [{"v": 9}]


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
def test_explicit_glob_still_reads_invalid_matching_files(tmp_path: Path, kind: str) -> None:
    _write(tmp_path / f"data.{kind}", kind, 1)
    (tmp_path / "notes.txt").write_text("invalid data\nwrong,number,of,fields\n")
    with chowder.Engine() as engine, pytest.raises(Exception, match=f"read_{kind}.*failed"):
        engine.sql(f"SELECT * FROM read_{kind}('{tmp_path}/*')").to_arrow_table()


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize(
    "selection", ["_metadata", "_temporary/data", "_temporary/*", ".hidden/data", ".hidden/*"]
)
def test_explicit_selection_can_read_hidden_and_tool_files(
    tmp_path: Path, kind: str, selection: str
) -> None:
    for name in ["_metadata", "_temporary/data", ".hidden/data"]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        _write(path, kind, 7)
    with chowder.Engine() as engine:
        rows = engine.sql(f"SELECT v FROM read_{kind}('{tmp_path}/{selection}')").to_arrow_table()
    assert rows.to_pylist() == [{"v": 7}]


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
def test_directory_scan_keeps_projection_filter_limit_and_hive_paths(
    tmp_path: Path, kind: str
) -> None:
    for index in range(4):
        folder = tmp_path / f"year=202{index}"
        folder.mkdir()
        _write(folder / f"part.{kind}", kind, index)
    with chowder.Engine() as engine:
        rows = engine.sql(
            f"SELECT v + 10 AS answer FROM read_{kind}('{tmp_path}/') "
            "WHERE v > 1 ORDER BY v LIMIT 1"
        ).to_arrow_table()
        plan = engine.sql(f"SELECT v FROM read_{kind}('{tmp_path}/') WHERE v > 1").explain()
    assert rows.to_pylist() == [{"answer": 12}]
    if kind == "parquet":
        assert "predicate=" in plan


def _write_glob_files(root: Path, kind: str, files: list[tuple[str, int]], client=None) -> None:
    for name, value in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        _write(path, kind, value)
        if client is not None:
            client.put_object(Bucket="docs", Key=f"{root.name}/{name}", Body=path.read_bytes())


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("remote", [False, True], ids=["local", "s3"])
def test_tabular_glob_skips_hidden_files_and_staging_folders(
    tmp_path: Path, request: pytest.FixtureRequest, kind: str, remote: bool
) -> None:
    root = tmp_path / "data"
    client = request.getfixturevalue("moto_s3")[0] if remote else None
    _write_glob_files(
        root,
        kind,
        [
            (f"part.{kind}", 1),
            (f"nested/_kept.{kind}", 2),
            (f"_partition=one/part.{kind}", 3),
            (f".hidden.{kind}", 4),
            (f".hidden/part.{kind}", 5),
            (f"nested/_temporary/part.{kind}", 6),
        ],
        client,
    )
    base = "s3://docs/data" if remote else str(root)
    with chowder.Engine() as engine:
        recursive = engine.sql(
            f"SELECT v FROM read_{kind}('{base}/**/*.{kind}') ORDER BY v"
        ).to_arrow_table()
        assert recursive.to_pylist() == [{"v": 1}, {"v": 2}, {"v": 3}]
        hive = engine.sql(
            f"SELECT v FROM read_{kind}('{base}/part*.{kind}') ORDER BY v"
        ).to_arrow_table()
        assert hive.to_pylist() == [{"v": 1}, {"v": 3}]
        staging = engine.sql(
            f"SELECT v FROM read_{kind}('{base}/nested/_temporary/*.{kind}')"
        ).to_arrow_table()
        assert staging.to_pylist() == [{"v": 6}]


@pytest.mark.parametrize(
    ("pattern", "ignore_subdirectories", "expected"),
    [
        ("*/part.csv", True, [1]),
        ("*", True, [0]),
        ("*.csv", False, [0]),
    ],
)
@pytest.mark.parametrize("remote", [False, True])
def test_csv_glob_respects_directory_boundaries(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    pattern: str,
    ignore_subdirectories: bool,
    expected: list[int],
    remote: bool,
) -> None:
    import duckdb

    root = tmp_path / "data"
    client = request.getfixturevalue("moto_s3")[0] if remote else None
    _write_glob_files(
        root, "csv", [("part.csv", 0), ("a/part.csv", 1), ("a/b/part.csv", 2)], client
    )
    base = "s3://docs/data" if remote else str(root)
    with chowder.Engine() as engine, duckdb.connect() as reference:
        if not ignore_subdirectories:
            engine.sql("SET datafusion.execution.listing_table_ignore_subdirectory = false").close()
        rows = engine.sql(f"SELECT * FROM read_csv('{base}/{pattern}')").to_arrow_table()
        expected_rows = [{"v": value} for value in expected]
        assert reference.execute(
            "SELECT v FROM read_csv(?) ORDER BY v", [f"{root}/{pattern}"]
        ).fetchall() == [(value,) for value in expected]
        assert sorted(rows.to_pylist(), key=lambda row: row["v"]) == expected_rows


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("remote", [False, True])
def test_tabular_recursive_and_single_segment_globs(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    kind: str,
    remote: bool,
) -> None:
    import duckdb

    root = tmp_path / "data files"
    extension = "jsonl" if kind == "json" else kind
    client = request.getfixturevalue("moto_s3")[0] if remote else None
    _write_glob_files(
        root,
        kind,
        [(f"{name}.{extension}", value) for name, value in [("root", 0), ("a/x", 1), ("a/b/y", 2)]],
        client,
    )
    base = "s3://docs/data%20files" if remote else str(root)
    cases = [
        (f"**/*.{extension}", [0, 1, 2]),
        (f"[a]/*.{extension}", [1]),
        (f"**/missing.{extension}", []),
    ]
    if not remote:
        cases.append((f"?/*.{extension}", [1]))
    with chowder.Engine() as engine, duckdb.connect() as reference:
        for pattern, values in cases:
            rows = engine.sql(f"SELECT * FROM read_{kind}('{base}/{pattern}')").to_arrow_table()
            assert sorted(row["v"] for row in rows.to_pylist()) == values
            if values:
                reference_rows = reference.execute(
                    f"SELECT v FROM read_{kind}(?) ORDER BY v", [f"{root}/{pattern}"]
                ).fetchall()
                assert reference_rows == [(value,) for value in values]


@pytest.mark.parametrize("remote", [False, True])
def test_parquet_glob_traverses_hive_partition_folders(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    remote: bool,
) -> None:
    import duckdb

    root = tmp_path / "data"
    client = request.getfixturevalue("moto_s3")[0] if remote else None
    _write_glob_files(
        root,
        "parquet",
        [("year=2024/x.parquet", 1), ("year=2024/month=01/x.parquet", 2), ("regular/x.parquet", 3)],
        client,
    )
    base = "s3://docs/data" if remote else str(root)
    with chowder.Engine() as engine, duckdb.connect() as reference:
        for pattern, expected in [
            ("year=*/*.parquet", [1]),
            ("year=*/month=*/*.parquet", [2]),
            ("*/*.parquet", [1, 3]),
        ]:
            assert reference.execute(
                "SELECT v FROM read_parquet(?, hive_partitioning = false) ORDER BY v",
                [f"{root}/{pattern}"],
            ).fetchall() == [(value,) for value in expected]
            rows = engine.sql(
                f"SELECT v FROM read_parquet('{base}/{pattern}') ORDER BY v"
            ).to_arrow_table()
            assert rows.to_pylist() == [{"v": value} for value in expected]

        rows = engine.sql(
            f"SELECT v FROM read_parquet('{base}/*.parquet') ORDER BY v"
        ).to_arrow_table()
        assert rows.to_pylist() == [{"v": 1}, {"v": 2}]
