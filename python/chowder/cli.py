"""Command-line SQL execution and local MCP serving."""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any, TextIO

from chowder import QueryCancelledError
from chowder._cli_output import arrow_value, json_text, json_value, write_table


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chowder",
        description=(
            "Chowder is an AI-native SQL engine for multimodal data analytics.\n"
            "Run SQL on documents, text, images, video, audio, and more."
        ),
        epilog=(
            'examples:\n  chowder sql "SELECT 42 AS answer"\n  chowder mcp\n\n'
            "Run chowder <command> --help for options."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"chowder {version('chowder')}")
    commands = parser.add_subparsers(dest="command", required=True, title="commands")
    sql = commands.add_parser("sql", help="Execute SQL and write results to stdout")
    source = sql.add_mutually_exclusive_group()
    source.add_argument("query", nargs="?", help="SQL text (or pipe SQL on stdin)")
    source.add_argument(
        "-f", "--file", type=Path, help="Read SQL from a UTF-8 file; '-' reads stdin"
    )
    sql.add_argument(
        "--format",
        choices=("table", "json", "jsonl", "csv"),
        help="Output format (default: table in terminals, JSONL otherwise). "
        "Tables preview up to 100 rows and 80 characters per cell; "
        "JSON, JSONL and CSV emit all rows.",
    )
    mcp = commands.add_parser(
        "mcp",
        help="Start the local MCP server over stdio",
        epilog=(
            "examples:\n  claude mcp add --transport stdio --scope user chowder -- chowder mcp"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    for command in (sql, mcp):
        command.add_argument(
            "-C", "--directory", type=Path, help="Working directory for relative data paths"
        )
        command.add_argument("--cache-dir", type=Path, help="Chowder result cache directory")
    return parser


def _read_sql(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    if args.file is not None and str(args.file) != "-":
        query = Path(args.file).read_text(encoding="utf-8")
    elif args.file is not None or (args.query is None and not sys.stdin.isatty()):
        query = sys.stdin.read()
    elif args.query is not None:
        query = str(args.query)
    else:
        parser.error("provide SQL, --file, or piped stdin")
    if not query.strip():
        parser.error("SQL input must not be empty")
    return query


def _write_result(result: Any, output: TextIO, format: str) -> None:
    if format == "table":
        write_table(result, output)
        return
    names = result.schema.names
    if format in {"json", "jsonl"} and len(set(names)) != len(names):
        raise ValueError(
            "JSON output requires unique column names; use SQL aliases or --format csv"
        )
    writer = csv.writer(output) if format == "csv" else None
    if writer is not None:
        writer.writerow(names)
    if format == "json":
        output.write("[")
    first = True
    for batch in result:
        for index in range(batch.num_rows):
            values = [arrow_value(column[index]) for column in batch.columns]
            if writer is not None:
                writer.writerow(
                    ""
                    if v is None
                    else json_text(v)
                    if isinstance(v, (dict, list))
                    else json_value(v)
                    for v in values
                )
            else:
                if format == "json" and not first:
                    output.write(", ")
                output.write(json_text(dict(zip(names, values, strict=True))))
                if format == "jsonl":
                    output.write("\n")
                first = False
        output.flush()
    if format == "json":
        output.write("]\n")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    try:
        if args.directory is not None:
            os.chdir(args.directory)
        cache_dir = str(args.cache_dir) if args.cache_dir is not None else None
        if args.command == "mcp":
            from chowder.mcp_server import serve

            serve(cache_dir=cache_dir)
        else:
            from chowder import Engine

            query = _read_sql(args, parser)
            with Engine(cache_dir=cache_dir, progress=False) as engine, engine.sql(query) as result:
                format = args.format or ("table" if sys.stdout.isatty() else "jsonl")
                _write_result(result, sys.stdout, format)
            sys.stdout.flush()
    except BrokenPipeError:
        # Avoid another broken-pipe error when Python flushes stdout at shutdown.
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        return 0
    except (KeyboardInterrupt, QueryCancelledError):
        print("chowder: interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"chowder: {error}", file=sys.stderr)
        return 1
    return 0
