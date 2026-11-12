"""Exercise the CLI as a subprocess, through the real engine and result adapters."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def cli(*args: str, input: str | None = None, cwd: Path | None = None):
    return subprocess.run(
        [sys.executable, "-m", "chowder", *args],
        input=input,
        text=True,
        capture_output=True,
        cwd=cwd,
        timeout=60,
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1", "HF_HUB_OFFLINE": "1"},
    )


def table_rows(text):
    from rich.text import Text

    rows = []
    for line in Text.from_ansi(text).plain.splitlines():
        if line.startswith(("┃", "│")):
            separator = line[0]
            rows.append([cell.strip() for cell in line[1:-1].split(separator)])
    return rows


@pytest.mark.parametrize(
    "args", [("--help",), ("sql", "--help"), ("mcp", "--help"), ("--version",)]
)
def test_help_and_version(args):
    result = cli(*args)
    assert result.returncode == 0, result.stderr
    assert "chowder" in result.stdout.lower()
    assert result.stderr == ""


def test_json_sql_and_module_entrypoint():
    result = cli("sql", "SELECT 42 AS answer, NULL AS missing", "--format", "json")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [{"answer": 42, "missing": None}]
    assert result.stderr == ""


def test_table_output():
    result = cli("sql", "SELECT 42 AS answer", "--format", "table")
    assert result.returncode == 0, result.stderr
    assert "answer" in result.stdout and "42" in result.stdout


@pytest.mark.parametrize(
    "value,type",
    [
        ("9007199254740993", "BIGINT"),
        ("-9007199254740993", "BIGINT"),
        ("18446744073709551615", "BIGINT UNSIGNED"),
    ],
)
def test_table_preserves_large_nullable_integers(value, type):
    result = cli(
        "sql",
        f"SELECT * FROM (VALUES (CAST({value} AS {type})), (NULL)) t(value)",
        "--format",
        "table",
    )
    assert result.returncode == 0, result.stderr
    assert table_rows(result.stdout) == [["value"], [value], ["NULL"]]


def test_table_interval():
    result = cli("sql", "SELECT INTERVAL '1 month 2 days' AS duration", "--format", "table")
    assert result.returncode == 0, result.stderr
    assert "duration" in result.stdout
    assert "months=1" in result.stdout and "days=2" in result.stdout
    assert result.stderr == ""


def test_table_null_interval():
    result = cli("sql", "SELECT CAST(NULL AS INTERVAL) AS duration", "--format", "table")
    assert result.returncode == 0, result.stderr
    assert table_rows(result.stdout) == [["duration"], ["NULL"]]
    assert result.stderr == ""


@pytest.mark.parametrize(
    "value,type",
    [
        ("9007199254740993", "BIGINT"),
        ("-9007199254740993", "BIGINT"),
        ("18446744073709551615", "BIGINT UNSIGNED"),
    ],
)
def test_table_intervals_with_large_nullable_integers(value, type):
    result = cli(
        "sql",
        "SELECT * FROM (VALUES "
        f"(INTERVAL '1 month 2 days', CAST({value} AS {type})), "
        "(CAST(NULL AS INTERVAL), NULL)) t(duration,value)",
        "--format",
        "table",
    )
    assert result.returncode == 0, result.stderr
    rows = table_rows(result.stdout)
    assert rows[0] == ["duration", "value"]
    assert "months=1" in rows[1][0] and "days=2" in rows[1][0]
    assert rows[1][1] == value
    assert rows[2] == ["NULL", "NULL"]
    assert result.stderr == ""


@pytest.mark.parametrize("source", ["file", "dash", "pipe"])
def test_sql_input_sources_and_explicit_directory(tmp_path, source):
    (tmp_path / "data.csv").write_text("name,value\nalice,7\n")
    sql = "SELECT name, value FROM read_csv('data.csv')"
    args = ["sql", "-C", str(tmp_path), "--format", "jsonl"]
    if source == "file":
        (tmp_path / "query.sql").write_text(sql)
        args += ["--file", "query.sql"]
    elif source == "dash":
        args += ["--file", "-"]
    result = cli(*args, input=None if source == "file" else sql)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"name": "alice", "value": 7}


def test_csv_quotes_null_and_unicode():
    result = cli("sql", "SELECT 'a,b' AS label, NULL AS missing, 'café' AS text", "--format", "csv")
    assert result.returncode == 0, result.stderr
    assert list(csv.reader(io.StringIO(result.stdout))) == [
        ["label", "missing", "text"],
        ["a,b", "", "café"],
    ]


@pytest.mark.parametrize("format", ["json", "jsonl", "csv"])
def test_empty_result(format):
    result = cli("sql", "SELECT 42 AS x WHERE false", "--format", format)
    assert result.returncode == 0, result.stderr
    assert result.stdout == {"json": "[]\n", "jsonl": "", "csv": "x\n"}[format]


def test_nested_and_typed_values():
    result = cli(
        "sql",
        "SELECT DATE '2026-11-17' AS day, CAST(1.25 AS DECIMAL(8,2)) AS price, "
        "[1,2] AS items, named_struct('flag', true) AS info",
        "--format",
        "json",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [
        {
            "day": "2026-11-17",
            "price": "1.25",
            "items": [1, 2],
            "info": {"flag": True},
        }
    ]


@pytest.mark.parametrize(
    "args,code",
    [
        (("sql", "SELECT FROM", "--format", "json"), 1),
        (("sql", " "), 2),
        (("sql", "SELECT 1", "--file", "query.sql"), 2),
        (("sql", "--file", "/nonexistent/chowder-query.sql"), 1),
        (("sql", "SELECT 1", "--format", "yaml"), 2),
    ],
)
def test_errors_are_nonzero_and_on_stderr(args, code):
    result = cli(*args)
    assert result.returncode == code
    assert result.stderr and "Traceback" not in result.stderr
    assert result.stdout == ""


def test_json_scalar_encoding():
    import datetime as dt
    from decimal import Decimal

    from chowder._cli_output import json_text

    assert json.loads(
        json_text(
            {
                "blob": b"abc",
                "amount": Decimal("1.25"),
                "date": dt.date(2026, 11, 17),
                "inf": float("inf"),
            }
        )
    ) == {
        "blob": "YWJj",
        "amount": "1.25",
        "date": "2026-11-17",
        "inf": "inf",
    }


def test_closed_pipe_does_not_print_a_traceback():
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "chowder",
            "sql",
            "SELECT repeat('x', 1000000) AS payload",
            "--format",
            "jsonl",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None and process.stderr is not None
    process.stdout.close()
    stderr = process.stderr.read().decode()
    assert process.wait(timeout=30) == 0, stderr
    assert "Traceback" not in stderr


def test_pipe_defaults_to_complete_jsonl():
    sql = "SELECT * FROM (VALUES " + ",".join(f"({i})" for i in range(105)) + ") t(value)"
    result = cli("sql", sql)
    assert result.returncode == 0, result.stderr
    assert [json.loads(line) for line in result.stdout.splitlines()] == [
        {"value": i} for i in range(105)
    ]
    assert result.stderr == ""


def terminal_cli(*args):
    import errno
    import pty

    master, slave = pty.openpty()
    try:
        result = subprocess.run(
            [sys.executable, "-m", "chowder", *args],
            stdout=slave,
            stderr=subprocess.PIPE,
            timeout=60,
            env={**os.environ, "PYTHON_DOTENV_DISABLED": "1", "HF_HUB_OFFLINE": "1"},
        )
        os.set_blocking(master, False)
        chunks = []
        while True:
            try:
                chunk = os.read(master, 4096)
            except BlockingIOError:
                break
            except OSError as error:
                if error.errno != errno.EIO:
                    raise
                break
            if not chunk:
                break
            chunks.append(chunk)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stderr == b""
        return b"".join(chunks).decode().replace("\r\n", "\n")
    finally:
        os.close(master)
        if slave != -1:
            os.close(slave)


@pytest.mark.skipif(os.name != "posix", reason="PTY terminal checks require POSIX")
@pytest.mark.parametrize("format", [None, "table", "jsonl", "json", "csv"])
def test_terminal_default_and_explicit_formats(format):
    args = ["sql", "SELECT 42 AS answer"]
    if format is not None:
        args += ["--format", format]
    output = terminal_cli(*args)
    if format in {None, "table"}:
        assert table_rows(output) == [["answer"], ["42"]]
        assert output.startswith("┏")
    elif format == "jsonl":
        assert json.loads(output) == {"answer": 42}
    elif format == "json":
        assert json.loads(output) == [{"answer": 42}]
    else:
        assert list(csv.reader(io.StringIO(output))) == [["answer"], ["42"]]


@pytest.mark.parametrize("count", [0, 100, 101])
def test_table_preview_limit_and_empty_results(count):
    values = ",".join(f"({i})" for i in range(max(1, count)))
    sql = f"SELECT * FROM (VALUES {values}) t(value)" + (" WHERE false" if count == 0 else "")
    result = cli("sql", sql, "--format", "table")
    assert result.returncode == 0, result.stderr
    rows = table_rows(result.stdout)
    assert rows[0] == ["value"]
    assert [int(row[0]) for row in rows[1:]] == list(range(min(count, 100)))
    assert len(rows) == 1 + min(count, 100)
    assert ("Showing first 100 rows; more rows exist" in result.stdout) == (count > 100)
    assert ("(0 rows)" in result.stdout) == (count == 0)


def test_table_escapes_multiline_values_and_reports_truncated_cells(monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    result = cli(
        "sql",
        "SELECT repeat('x',100) AS long_value, 'a' || chr(10) || 'b' AS text",
        "--format",
        "table",
    )
    assert result.returncode == 0, result.stderr
    rows = table_rows(result.stdout)
    assert rows[1] == ["x" * 79 + "…", r"a\nb"]
    assert "Cells longer than 80 characters are truncated" in result.stdout


def test_table_reads_bounded_batches_and_closes_stream():
    import pyarrow as pa
    from chowder._cli_output import write_table

    closed = []

    class Result:
        schema = pa.schema([("value", pa.int64())])

        def __iter__(self):
            try:
                yield pa.record_batch([pa.array(range(100))], schema=self.schema)
                yield pa.record_batch([pa.array([100])], schema=self.schema)
                pytest.fail("Preview consumed later batches")
            finally:
                closed.append(True)

    output = io.StringIO()
    write_table(Result(), output)
    assert closed == [True]
    assert "Showing first 100 rows" in output.getvalue()


@pytest.mark.parametrize("format", ["jsonl", "json", "csv"])
def test_machine_formats_flush_before_requesting_next_batch(format):
    import pyarrow as pa
    from chowder.cli import _write_result

    class Output(io.StringIO):
        flushed = False

        def flush(self):
            self.flushed = True

    output = Output()

    class Result:
        schema = pa.schema([("value", pa.int64())])

        def __iter__(self):
            yield pa.record_batch([pa.array([1])], schema=self.schema)
            assert output.flushed
            assert "1" in output.getvalue()
            yield pa.record_batch([pa.array([2])], schema=self.schema)

    _write_result(Result(), output, format)
    if format == "json":
        assert json.loads(output.getvalue()) == [{"value": 1}, {"value": 2}]
    elif format == "jsonl":
        assert [json.loads(line) for line in output.getvalue().splitlines()] == [
            {"value": 1},
            {"value": 2},
        ]
    else:
        assert list(csv.reader(io.StringIO(output.getvalue()))) == [["value"], ["1"], ["2"]]


def test_table_preserves_nanosecond_times_without_pandas(monkeypatch):
    monkeypatch.setenv("COLUMNS", "500")
    code = r"""
import importlib.abc, sys
class NoPandas(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pandas" or fullname.startswith("pandas."):
            raise AssertionError("CLI table imported pandas")
sys.meta_path.insert(0, NoPandas())
from chowder.cli import main
tztype = 'Timestamp(Nanosecond, Some("UTC"))'
sql = (
    "SELECT TIME '12:34:56.123456789' AS t, "
    "TIMESTAMP '2026-11-17 12:34:56.123456789' AS ts, "
    "INTERVAL '1 month 2 days' AS duration, CAST(9007199254740993 AS BIGINT) AS value, "
    "named_struct('times', [TIME '12:34:56.123456789']) AS nested, "
    f"arrow_cast(TIMESTAMP '2026-11-17 12:34:56.123456789', '{tztype}') AS zoned"
)
raise SystemExit(main(["sql", sql, "--format", "table"]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        timeout=60,
        env={**os.environ, "PYTHON_DOTENV_DISABLED": "1", "HF_HUB_OFFLINE": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert "12:34:56.123456789" in result.stdout
    assert "2026-11-17 12:34:56.123456789" in result.stdout
    assert "9007199254740993" in result.stdout
    assert "months=1" in result.stdout and "days=2" in result.stdout


@pytest.mark.parametrize("signed", [True, False])
@pytest.mark.parametrize("bits", [8, 16, 32, 64])
def test_table_arrow_integer_extremes(signed, bits):
    import pyarrow as pa
    from chowder._cli_output import write_table

    dtype = getattr(pa, ("int" if signed else "uint") + str(bits))()
    values = [-(2 ** (bits - 1)), 2 ** (bits - 1) - 1, None] if signed else [0, 2**bits - 1, None]
    table = pa.table({"value": pa.array(values, type=dtype)})

    class Result:
        schema = table.schema

        def __iter__(self):
            yield from table.to_batches(max_chunksize=1)

    output = io.StringIO()
    write_table(Result(), output)
    assert table_rows(output.getvalue()) == [
        ["value"],
        [str(values[0])],
        [str(values[1])],
        ["NULL"],
    ]


def test_table_mixed_noninteger_values():
    result = cli(
        "sql",
        "SELECT DATE '2026-11-17' AS day, CAST(1.25 AS DECIMAL(8,2)) AS price, "
        "[1,2] AS items, named_struct('flag', true) AS info",
        "--format",
        "table",
    )
    assert result.returncode == 0, result.stderr
    assert "2026-11-17" in result.stdout and "1.25" in result.stdout
    assert "[1, 2]" in result.stdout and "flag" in result.stdout
    assert result.stderr == ""


def test_table_renders_query_text_literally():
    result = cli(
        "sql",
        "SELECT '[red]Alice[/red] :smile:' AS \"[bold]name[/bold]\"",
        "--format",
        "table",
    )
    assert result.returncode == 0, result.stderr
    assert "[bold]name[/bold]" in result.stdout
    assert "[red]Alice[/red] :smile:" in result.stdout
    assert "\x1b[" not in result.stdout


@pytest.mark.parametrize("text", ["abcdefghij" * 4, "東京" * 12])
def test_table_rich_wraps_to_terminal_width_without_losing_text(monkeypatch, text):
    import pyarrow as pa
    from chowder._cli_output import write_table
    from rich.cells import cell_len

    monkeypatch.setenv("COLUMNS", "20")
    table = pa.table({"value": [text]})

    class Result:
        schema = table.schema

        def __iter__(self):
            yield from table.to_batches()

    output = io.StringIO()
    write_table(Result(), output)
    lines = output.getvalue().splitlines()
    rows = table_rows(output.getvalue())
    assert rows[0] == ["value"]
    assert len(rows) > 2
    assert all(cell_len(line) <= 20 for line in lines)
    assert "".join(row[0] for row in rows[1:]) == text


@pytest.mark.skipif(os.name != "posix", reason="PTY terminal checks require POSIX")
def test_table_default_styling_keeps_data_literal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("FORCE_COLOR", "1")
    output = terminal_cli("sql", "SELECT '[red]Alice[/red] :smile:' AS name")
    assert output.startswith("┏")
    assert "\x1b[1m" in output
    assert table_rows(output) == [["name"], ["[red]Alice[/red] :smile:"]]


def test_top_level_help_is_identical():
    results = [cli(*args) for args in [(), ("-h",), ("--help",)]]
    for result in results:
        assert result.returncode == 0, result.stderr
        assert result.stderr == ""
    assert results[0].stdout == results[1].stdout == results[2].stdout
    help_text = results[0].stdout
    assert "Chowder is an AI-native SQL engine for multimodal data analytics." in help_text
    assert "Run SQL on documents, text, images, video, audio, and more." in help_text
    assert "commands:" in help_text and "positional arguments:" not in help_text
    assert "examples:" in help_text and "Examples:" not in help_text
    assert 'chowder sql "SELECT 42 AS answer"' in help_text
    assert "  chowder mcp" in help_text
    assert "Run chowder <command> --help for options." in help_text
    assert "claude mcp add" not in help_text


def test_bare_command_shows_help_with_piped_input():
    result = cli(input="SELECT 42 AS answer")
    assert result.returncode == 0, result.stderr
    assert result.stdout == cli("--help").stdout
    assert result.stderr == ""


def test_explicit_empty_argv_shows_help(monkeypatch, capsys):
    from chowder.cli import main

    monkeypatch.setattr(sys, "argv", ["chowder", "invalid"])
    assert main([]) == 0
    captured = capsys.readouterr()
    assert "commands:" in captured.out and "examples:" in captured.out
    assert captured.err == ""


@pytest.mark.parametrize(
    "args", [("invalid",), ("--invalid",), ("sql", "--invalid"), ("mcp", "--invalid")]
)
def test_invalid_commands_and_options_still_fail(args):
    result = cli(*args)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "error:" in result.stderr


@pytest.mark.parametrize("command", ["sql", "mcp"])
def test_command_help_stays_specific(command):
    result = cli(command, "--help")
    assert result.returncode == 0, result.stderr
    assert f"usage: chowder {command}" in result.stdout
    assert "--cache-dir" in result.stdout
    if command == "sql":
        assert "examples:" not in result.stdout
        assert "claude mcp add" not in result.stdout
    assert result.stderr == ""


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_mcp_help_includes_claude_code_setup(flag):
    result = cli("mcp", flag)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert "examples:\n" in result.stdout
    assert (
        "  claude mcp add --transport stdio --scope user chowder -- chowder mcp\n"
    ) in result.stdout
    assert result.stdout == cli("mcp", "--help").stdout


@pytest.mark.parametrize("format", ["table", "json", "jsonl", "csv"])
def test_temporal_precision_across_cli_formats(monkeypatch, format):
    monkeypatch.setenv("COLUMNS", "500")
    time = "12:34:56.123456789"
    sql = (
        f"SELECT TIME '{time}' AS t, "
        "TIMESTAMP '1969-12-31 23:59:59.999999999' AS ts, "
        f"[TIME '{time}', NULL] AS times, "
        f"named_struct('items', [named_struct('t', TIME '{time}')]) AS info, "
        f"map(['t'], [TIME '{time}']) AS mapped, CAST(NULL AS TIME) AS missing"
    )
    expected = {
        "t": time,
        "ts": "1969-12-31T23:59:59.999999999",
        "times": [time, None],
        "info": {"items": [{"t": time}]},
        "mapped": [["t", time]],
        "missing": None,
    }
    result = cli("sql", sql, "--format", format)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    if format == "json":
        assert json.loads(result.stdout) == [expected]
    elif format == "jsonl":
        assert json.loads(result.stdout) == expected
    elif format == "csv":
        rows = list(csv.reader(io.StringIO(result.stdout)))
        assert rows[0] == list(expected)
        assert rows[1][:2] == [time, expected["ts"]]
        for index, name in enumerate(["times", "info", "mapped"], 2):
            assert json.loads(rows[1][index]) == expected[name]
        assert rows[1][-1] == ""
    else:
        rows = table_rows(result.stdout)
        assert rows[0] == list(expected)
        assert rows[1][:2] == [time, expected["ts"].replace("T", " ")]
        for index, name in enumerate(["times", "info", "mapped"], 2):
            unescaped = json.loads('"' + rows[1][index] + '"')
            assert json.loads(unescaped) == expected[name]
        assert rows[1][-1] == "NULL"


@pytest.mark.parametrize(
    "unit,ticks,expected",
    [
        ("s", 1, "00:00:01"),
        ("ms", 12345, "00:00:12.345"),
        ("us", 12345678, "00:00:12.345678"),
        ("ns", 86399999999999, "23:59:59.999999999"),
    ],
)
def test_arrow_time_precision_by_unit(unit, ticks, expected):
    import pyarrow as pa
    from chowder._cli_output import arrow_value

    dtype = pa.time32(unit) if unit in {"s", "ms"} else pa.time64(unit)
    assert arrow_value(pa.scalar(ticks, type=dtype)) == expected
    assert arrow_value(pa.scalar(None, type=dtype)) is None


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("ticks", [-1, 123456789])
def test_arrow_timestamp_round_trip(unit, ticks):
    import pyarrow as pa
    from chowder._cli_output import arrow_value

    dtype = pa.timestamp(unit)
    text = arrow_value(pa.scalar(ticks, type=dtype))
    assert "T" in text
    assert pa.scalar(text).cast(dtype).value == ticks


@pytest.mark.parametrize(
    "zone,expected",
    [
        ("UTC", "1969-12-31T23:59:59.999999999+00:00"),
        ("America/Los_Angeles", "1969-12-31T15:59:59.999999999-08:00"),
        ("+05:30", "1970-01-01T05:29:59.999999999+05:30"),
    ],
)
def test_arrow_zoned_timestamps_preserve_instant_and_fraction(zone, expected):
    import pyarrow as pa
    from chowder._cli_output import arrow_value

    dtype = pa.timestamp("ns", tz=zone)
    text = arrow_value(pa.scalar(-1, type=dtype))
    assert text == expected
    assert pa.scalar(text).cast(dtype).value == -1


def test_arrow_timestamp_preserves_historical_offset_seconds():
    import pyarrow as pa
    from chowder._cli_output import arrow_value

    scalar = pa.scalar(-2208988800123456789, type=pa.timestamp("ns", tz="Asia/Kolkata"))
    assert arrow_value(scalar) == "1900-01-01T05:21:09.876543211+05:21:10"


@pytest.mark.parametrize(
    "unit,ticks,expected",
    [
        ("s", 1, "PT1S"),
        ("ms", -1, "-PT0.001S"),
        ("us", 1, "PT0.000001S"),
        ("ns", -1, "-PT0.000000001S"),
        ("ns", 123456789, "PT0.123456789S"),
        ("ns", -(2**63), "-PT9223372036.854775808S"),
        ("ns", 2**63 - 1, "PT9223372036.854775807S"),
    ],
)
def test_arrow_duration_precision(unit, ticks, expected):
    import pyarrow as pa
    from chowder._cli_output import arrow_value

    assert arrow_value(pa.scalar(ticks, type=pa.duration(unit))) == expected


@pytest.mark.parametrize(
    "kind",
    [
        "list",
        "large-list",
        "fixed-list",
        "struct",
        "map",
        "dictionary",
        "union",
        "run-end",
    ],
)
def test_arrow_nested_and_encoded_temporal_values(kind):
    import pyarrow as pa
    from chowder._cli_output import arrow_value

    dtype = pa.time64("ns")
    time = "00:00:00.000000001"
    if kind in {"list", "large-list", "fixed-list"}:
        types = {
            "list": pa.list_(dtype),
            "large-list": pa.large_list(dtype),
            "fixed-list": pa.list_(dtype, 2),
        }
        scalar = pa.scalar([1, None], type=types[kind])
        expected = [time, None]
    elif kind == "struct":
        scalar = pa.scalar({"value": [1, None]}, type=pa.struct([("value", pa.list_(dtype))]))
        expected = {"value": [time, None]}
    elif kind == "map":
        scalar = pa.scalar([("t", 1), ("t", None)], type=pa.map_(pa.string(), dtype))
        expected = [["t", time], ["t", None]]
    elif kind == "dictionary":
        scalar = pa.DictionaryArray.from_arrays(pa.array([0]), pa.array([1], type=dtype))[0]
        expected = time
    elif kind == "union":
        scalar = pa.UnionArray.from_dense(
            pa.array([0], type=pa.int8()),
            pa.array([0], type=pa.int32()),
            [pa.array([1], type=dtype)],
        )[0]
        expected = time
    else:
        scalar = pa.RunEndEncodedArray.from_arrays(
            pa.array([1], type=pa.int16()), pa.array([1], type=dtype)
        )[0]
        expected = time
    assert arrow_value(scalar) == expected


def test_arrow_struct_rejects_duplicate_names():
    import pyarrow as pa
    from chowder._cli_output import arrow_value

    scalar = pa.StructArray.from_arrays([pa.array([1]), pa.array([2])], names=["x", "x"])[0]
    with pytest.raises(ValueError, match="unique field names"):
        arrow_value(scalar)


@pytest.mark.parametrize("format", ["table", "json", "jsonl", "csv", "mcp"])
def test_duration_precision_across_outputs(format):
    import pyarrow as pa
    from chowder.cli import _write_result
    from chowder.mcp_server import query_result

    duration = pa.duration("ns")
    table = pa.table(
        {
            "duration": pa.array([-1], type=duration),
            "nested": pa.StructArray.from_arrays([pa.array([1], type=duration)], names=["d"]),
        }
    )

    class Result:
        schema = table.schema

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def __iter__(self):
            yield from table.to_batches()

    expected = {"duration": "-PT0.000000001S", "nested": {"d": "PT0.000000001S"}}
    if format == "mcp":

        class Engine:
            def sql(self, _):
                return Result()

        assert query_result(Engine(), "fixture", 100)["rows"] == [list(expected.values())]
        return
    output = io.StringIO()
    _write_result(Result(), output, format)
    if format == "json":
        assert json.loads(output.getvalue()) == [expected]
    elif format == "jsonl":
        assert json.loads(output.getvalue()) == expected
    elif format == "csv":
        rows = list(csv.reader(io.StringIO(output.getvalue())))
        assert rows[1][0] == expected["duration"]
        assert json.loads(rows[1][1]) == expected["nested"]
    else:
        rows = table_rows(output.getvalue())
        assert rows[1][0] == expected["duration"]
        assert json.loads(json.loads('"' + rows[1][1] + '"')) == expected["nested"]


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("ticks", [-(2**63), 2**63 - 1])
@pytest.mark.parametrize("zone", [None, "UTC", "+05:30"])
def test_arrow_timestamp_int64_endpoints(unit, ticks, zone):
    import numpy as np
    import pyarrow as pa
    from chowder._cli_output import arrow_value

    text = arrow_value(pa.scalar(ticks, type=pa.timestamp(unit, tz=zone)))
    assert "NaT" not in text
    if zone:
        suffix = "+00:00" if zone == "UTC" else "+05:30"
        assert text.endswith(suffix)
        text = text.removesuffix(suffix)
    local_ticks = int(np.datetime64(text, unit).view("i8"))
    scale = {"s": 1, "ms": 1000, "us": 1_000_000, "ns": 1_000_000_000}[unit]
    offset = 19800 if zone == "+05:30" else 0
    recovered = (local_ticks - offset * scale + 2**63) % 2**64 - 2**63
    assert recovered == ticks


@pytest.mark.parametrize(
    "ticks,zone,expected",
    [
        (2**63 - 1, "Pacific/Kiritimati", "2262-04-12T13:47:16.854775807+14:00"),
        (-(2**63), "America/Los_Angeles", "1677-09-20T16:19:45.145224192-07:52:58"),
    ],
)
def test_arrow_timestamp_timezone_overflow_keeps_calendar(ticks, zone, expected):
    import pyarrow as pa
    from chowder._cli_output import arrow_value

    assert arrow_value(pa.scalar(ticks, type=pa.timestamp("ns", tz=zone))) == expected


@pytest.mark.parametrize("format", ["table", "json", "jsonl", "csv"])
@pytest.mark.parametrize(
    "zone,expected",
    [
        (None, ["10000-01-01T00:00:00.123", "0000-01-01T00:00:00.123"]),
        ("UTC", ["10000-01-01T00:00:00.123+00:00", "0000-01-01T00:00:00.123+00:00"]),
        ("+05:30", ["10000-01-01T05:30:00.123+05:30", "0000-01-01T05:30:00.123+05:30"]),
        (
            "America/Los_Angeles",
            ["9999-12-31T16:00:00.123-08:00", "-001-12-31T16:07:02.123-07:52:58"],
        ),
    ],
)
def test_extended_timestamp_range_across_cli_formats(tmp_path, monkeypatch, format, zone, expected):
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setenv("COLUMNS", "400")
    values = pa.array([253402300800123, -62167219199877], type=pa.timestamp("ms", tz=zone))
    table = pa.table(
        {
            "ts": values,
            "nested": pa.StructArray.from_arrays([values], names=["ts"]),
            "items": pa.ListArray.from_arrays(pa.array([0, 1, 2], type=pa.int32()), values),
        }
    )
    path = tmp_path / "timestamps.parquet"
    pq.write_table(table, path)
    result = cli(
        "sql", "SELECT * FROM read_parquet('timestamps.parquet')", "--format", format, cwd=tmp_path
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    rows = [{"ts": text, "nested": {"ts": text}, "items": [text]} for text in expected]
    if format == "json":
        assert json.loads(result.stdout) == rows
    elif format == "jsonl":
        assert [json.loads(line) for line in result.stdout.splitlines()] == rows
    elif format == "csv":
        parsed = list(csv.reader(io.StringIO(result.stdout)))
        assert parsed[0] == ["ts", "nested", "items"]
        for actual, wanted in zip(parsed[1:], rows, strict=True):
            assert actual[0] == wanted["ts"]
            assert json.loads(actual[1]) == wanted["nested"]
            assert json.loads(actual[2]) == wanted["items"]
    else:
        parsed = table_rows(result.stdout)
        assert parsed[0] == ["ts", "nested", "items"]
        for actual, wanted in zip(parsed[1:], rows, strict=True):
            assert actual[0] == wanted["ts"].replace("T", " ")
            assert json.loads(json.loads('"' + actual[1] + '"')) == wanted["nested"]
            assert json.loads(json.loads('"' + actual[2] + '"')) == wanted["items"]
