"""``read_json('glob')`` — DataFusion's NATIVE NDJSON reader as a table function.

Each JSON object is a row and each key becomes a TYPED column (types inferred; nested objects →
struct columns, arrays → list columns), with native projection / eligible LIMIT pushdown, with WHERE
above the JSON scan.
``.json`` and ``.jsonl`` are both read as NDJSON (one per line). Built as a native ``ListingTable``
(``JsonFormat``) in Rust — no custom Python parsing. These tests pin the end-to-end SQL behavior:
key→column inference, the union of keys across records, nested types, both extensions, bare-path
routing, an empty result on no match, and a clear error on malformed JSON."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import chowder
import pytest


def _types(tbl) -> dict[str, str]:
    return {f.name: str(f.type) for f in tbl.schema}


def test_read_json_keys_become_typed_columns(tmp_path: Path) -> None:
    """The core behavior: each JSON key is a column, with an INFERRED type. Two lines of
    ``{"a": .., "b": ..}`` produce an ``a`` and a ``b`` column (int64)."""
    (tmp_path / "recs.jsonl").write_text('{"a": 1, "b": 20}\n{"a": 20, "b": 31}\n')
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT * FROM read_json('{tmp_path}/recs.jsonl')").to_arrow_table()
    assert _types(tbl) == {"a": "int64", "b": "int64"}
    assert tbl.to_pylist() == [{"a": 1, "b": 20}, {"a": 20, "b": 31}]


def test_read_json_infers_mixed_scalar_types(tmp_path: Path) -> None:
    """Type inference across scalar kinds — string / float / bool / int columns."""
    (tmp_path / "t.jsonl").write_text(
        '{"name": "alice", "score": 9.5, "ok": true, "n": 3}\n'
        '{"name": "bob", "score": 8.0, "ok": false, "n": 7}\n'
    )
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT * FROM read_json('{tmp_path}/t.jsonl')").to_arrow_table()
    t = _types(tbl)
    assert t["name"] == "string"
    assert t["score"] == "double"
    assert t["ok"] == "bool"
    assert t["n"] == "int64"


def test_read_json_union_of_keys_missing_is_null(tmp_path: Path) -> None:
    """The column set is the UNION of keys across records; a missing key is null in that row."""
    (tmp_path / "u.jsonl").write_text('{"a": 1}\n{"a": 2, "b": "x"}\n{"b": "y"}\n')
    with chowder.Engine() as engine:
        rows = (
            engine.sql(f"SELECT a, b FROM read_json('{tmp_path}/u.jsonl')")
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"a": 1, "b": None}, {"a": 2, "b": "x"}, {"a": None, "b": "y"}]


def test_read_json_nested_object_and_array_columns(tmp_path: Path) -> None:
    """Nested objects → struct columns (query via ``col['field']``), arrays → list columns."""
    (tmp_path / "n.jsonl").write_text(
        '{"id": 1, "meta": {"k": 9}, "tags": [1, 2]}\n{"id": 2, "meta": {"k": 4}, "tags": [3]}\n'
    )
    with chowder.Engine() as engine:
        t = _types(engine.sql(f"SELECT * FROM read_json('{tmp_path}/n.jsonl')").to_arrow_table())
        ks = (
            engine.sql(
                f"SELECT id, meta['k'] AS k FROM read_json('{tmp_path}/n.jsonl') ORDER BY id"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert t["meta"].startswith("struct")
    assert t["tags"].startswith("list")
    assert ks == [{"id": 1, "k": 9}, {"id": 2, "k": 4}]


def test_read_json_projection_and_predicate_pushdown(tmp_path: Path) -> None:
    """The native reader composes with WHERE + a column projection (pushed into the scan)."""
    (tmp_path / "p.jsonl").write_text('{"a": 1, "b": 20}\n{"a": 20, "b": 31}\n{"a": 5, "b": 5}\n')
    with chowder.Engine() as engine:
        rows = (
            engine.sql(f"SELECT a FROM read_json('{tmp_path}/p.jsonl') WHERE b > 25")
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"a": 20}]


@pytest.mark.parametrize("ext", ["json", "jsonl"])
def test_read_json_both_extensions_read_as_ndjson(tmp_path: Path, ext: str) -> None:
    """``.json`` and ``.jsonl`` are both NDJSON: one JSON object per line → typed columns."""
    (tmp_path / f"data.{ext}").write_text('{"x": 1}\n{"x": 2}\n')
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT x FROM read_json('{tmp_path}/data.{ext}')").to_arrow_table()
    assert _types(tbl) == {"x": "int64"}
    assert [r["x"] for r in tbl.to_pylist()] == [1, 2]


def test_read_json_glob_over_multiple_files(tmp_path: Path) -> None:
    """A glob reads every matching file into one table (union schema); aggregates span all files."""
    (tmp_path / "f1.jsonl").write_text('{"v": 1}\n')
    (tmp_path / "f2.jsonl").write_text('{"v": 2}\n{"v": 3}\n')
    with chowder.Engine() as engine:
        row = (
            engine.sql(f"SELECT count(*) AS n, sum(v) AS s FROM read_json('{tmp_path}/f*.jsonl')")
            .to_arrow_table()
            .to_pylist()[0]
        )
    assert row == {"n": 3, "s": 6}


def test_read_json_bare_path_matches_function(tmp_path: Path) -> None:
    """`SELECT * FROM '.../*.jsonl'` routes to read_json by extension — same rows as the fn."""
    (tmp_path / "b.jsonl").write_text('{"a": 1, "b": 2}\n{"a": 3, "b": 4}\n')
    with chowder.Engine() as engine:
        via_fn = engine.sql(
            f"SELECT * FROM read_json('{tmp_path}/b.jsonl') ORDER BY a"
        ).to_arrow_table()
        via_bare = engine.sql(f"SELECT * FROM '{tmp_path}/b.jsonl' ORDER BY a").to_arrow_table()
    assert via_fn.to_pylist() == via_bare.to_pylist()
    assert via_fn.to_pylist() == [{"a": 1, "b": 2}, {"a": 3, "b": 4}]


def test_read_json_count_star(tmp_path: Path) -> None:
    (tmp_path / "c.jsonl").write_text("".join(f'{{"i": {i}}}\n' for i in range(5)))
    with chowder.Engine() as engine:
        n = (
            engine.sql(f"SELECT count(*) AS n FROM read_json('{tmp_path}/c.jsonl')")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
    assert n == 5


def test_read_json_limit(tmp_path: Path) -> None:
    (tmp_path / "l.jsonl").write_text("".join(f'{{"i": {i}}}\n' for i in range(50)))
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT i FROM read_json('{tmp_path}/l.jsonl') LIMIT 3").to_arrow_table()
    assert tbl.num_rows == 3


def test_read_json_composes_with_group_by(tmp_path: Path) -> None:
    """The native source is an ordinary table — composes in GROUP BY / aggregate positions."""
    (tmp_path / "g.jsonl").write_text(
        '{"level": "ERROR", "n": 1}\n{"level": "INFO", "n": 2}\n{"level": "ERROR", "n": 4}\n'
    )
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                f"SELECT level, sum(n) AS total FROM read_json('{tmp_path}/g.jsonl') "
                "GROUP BY level ORDER BY level"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"level": "ERROR", "total": 5}, {"level": "INFO", "total": 2}]


def test_engine_read_json_method(tmp_path: Path) -> None:
    (tmp_path / "m.jsonl").write_text('{"a": 1}\n{"a": 2}\n')
    with chowder.Engine() as engine:
        tbl = engine.read_json(f"{tmp_path}/m.jsonl").to_arrow_table()
    assert _types(tbl) == {"a": "int64"}
    assert tbl.num_rows == 2


def test_read_json_no_match_is_empty(tmp_path: Path) -> None:
    """A glob matching no files is an empty result (0 rows) — the Chowder reader contract. The
    schema is empty (a schemaless source has no columns to advertise without data)."""
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT * FROM read_json('{tmp_path}/nope*.jsonl')").to_arrow_table()
        n = (
            engine.sql(f"SELECT count(*) AS n FROM read_json('{tmp_path}/nope*.jsonl')")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
    assert tbl.num_rows == 0
    assert n == 0


def test_read_json_invalid_json_raises(tmp_path: Path) -> None:
    """read_json reads VALID JSON — a malformed record raises a clear error (not silent/empty)."""
    (tmp_path / "bad.jsonl").write_text('{"a": 1}\n{"a": 20, "b" 31}\n')  # missing colon
    with chowder.Engine() as engine, pytest.raises(Exception, match=r"(?i)json"):
        engine.sql(f"SELECT * FROM read_json('{tmp_path}/bad.jsonl')").to_arrow_table()


def test_read_json_single_file_no_glob(tmp_path: Path) -> None:
    """A bare single-file path (no glob metacharacter) reads that one file."""
    (tmp_path / "single.jsonl").write_text('{"a": 42}\n')
    with chowder.Engine() as engine:
        rows = (
            engine.sql(f"SELECT a FROM read_json('{tmp_path}/single.jsonl')")
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"a": 42}]


def test_read_json_content_roundtrips_through_json_loads(tmp_path: Path) -> None:
    """A sanity check that the inferred columns reconstruct the original records (native parse)."""
    records = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}, {"a": 3, "b": "z"}]
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    with chowder.Engine() as engine:
        rows = (
            engine.sql(f"SELECT a, b FROM read_json('{tmp_path}/r.jsonl') ORDER BY a")
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == records


def test_read_json_hf_resolves_to_native_listing(tmp_path: Path, monkeypatch) -> None:
    """`read_json('hf://…')` resolves the hf glob to https resolve URLs via HfFileSystem, then reads
    them through the native `ListingTable` — the hf peer of the s3 path. `resolve_hf_source` is
    mocked to local ``file://`` URLs (no HF network), exercising the full Rust hf-branch: resolve →
    build ListingTable over the resolved URLs → typed columns. Real HF needs a live run."""
    from chowder.engine._backends import SourceRegistry

    (tmp_path / "a.jsonl").write_text('{"a": 1, "b": "x"}\n{"a": 2, "b": "y"}\n')
    urls = [f"file://{tmp_path}/a.jsonl"]
    monkeypatch.setattr(SourceRegistry, "resolve_hf_source", lambda self, kind, glob: urls)

    with chowder.Engine() as engine:
        tbl = engine.sql(
            "SELECT * FROM read_json('hf://datasets/org/repo/a.jsonl')"
        ).to_arrow_table()
    assert {f.name: str(f.type) for f in tbl.schema} == {"a": "int64", "b": "string"}
    assert tbl.to_pylist() == [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]


def test_read_json_hf_empty_resolution_is_empty(tmp_path: Path, monkeypatch) -> None:
    """An hf:// glob that resolves to no files is an empty result (0 rows), not an error — same
    no-match convention as a local/s3 glob."""
    from chowder.engine._backends import SourceRegistry

    monkeypatch.setattr(SourceRegistry, "resolve_hf_source", lambda self, kind, glob: [])
    with chowder.Engine() as engine:
        tbl = engine.sql(
            "SELECT * FROM read_json('hf://buckets/ns/name/nope/*.jsonl')"
        ).to_arrow_table()
    assert tbl.num_rows == 0


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"route": "infer"}, {"start": "build"}),
        ({"route": "infer", "start": "restore"}, {"route": "embed", "start": "build"}),
    ],
    ids=["disjoint-struct-keys", "same-struct-keys"],
)
@pytest.mark.parametrize("directory", [False, True])
def test_read_json_orders_multi_file_struct_projection_by_an_unselected_column(
    tmp_path: Path, first: dict[str, str], second: dict[str, str], directory: bool
) -> None:
    """Two files, two struct fields projected, ordered by a column that isn't selected. The scan
    then projects non-column expressions (``get_field``) while sort pushdown reads per-file
    statistics, and DataFusion 54.0 indexed past them and panicked (fixed in 54.1, #23277).
    The query must plan and return the rows in ``message`` order."""
    (tmp_path / "1.jsonl").write_text(json.dumps({"message": "b", "fields": first}) + "\n")
    (tmp_path / "2.jsonl").write_text(json.dumps({"message": "a", "fields": second}) + "\n")
    glob = f"{tmp_path}/" if directory else f"{tmp_path}/*.jsonl"
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                "SELECT fields.route AS r, fields.start AS s "
                f"FROM read_json('{glob}') ORDER BY message"
            )
            .to_arrow_table()
            .to_pylist()
        )
        descending = (
            engine.sql(
                f"SELECT fields.start AS s, fields.route AS r FROM read_json('{glob}') "
                "ORDER BY message DESC LIMIT 1"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [
        {"r": second.get("route"), "s": second.get("start")},
        {"r": first.get("route"), "s": first.get("start")},
    ]
    assert descending == [{"s": first.get("start"), "r": first.get("route")}]


def test_read_json_gzip_single_file(tmp_path: Path) -> None:
    """SQL read_json infers types and returns rows from one gzip file."""
    path = tmp_path / "events.jsonl.gz"
    rows = [
        {"id": 1, "event": "click"},
        {"id": 2, "event": "view"},
    ]

    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    with chowder.Engine() as engine:
        tbl = engine.sql(
            f"SELECT * FROM read_json('{tmp_path}/events.jsonl.gz') ORDER BY id"
        ).to_arrow_table()
    assert tbl.to_pylist() == rows
    assert _types(tbl) == {"id": "int64", "event": "string"}


def test_read_json_invalid_gzip_raises(tmp_path: Path) -> None:
    """SQL read_json raises an error for an invalid gzip header."""
    path = tmp_path / "bad.jsonl.gz"
    path.write_bytes(b"not gzip data")
    with (
        chowder.Engine() as engine,
        pytest.raises(chowder.SQLPlanningError, match="invalid gzip header"),
    ):
        engine.sql(f"SELECT * FROM read_json('{tmp_path}/bad.jsonl.gz')").to_arrow_table()


def test_engine_read_json_gzip_single_file(tmp_path: Path) -> None:
    """Engine.read_json infers types and returns rows from one gzip file."""
    path = tmp_path / "events.jsonl.gz"
    rows = [
        {"id": 1, "event": "click"},
        {"id": 2, "event": "view"},
    ]

    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    with chowder.Engine() as engine:
        tbl = engine.read_json(f"{tmp_path}/events.jsonl.gz").to_arrow_table()

    assert sorted(tbl.to_pylist(), key=lambda row: row["id"]) == rows
    assert _types(tbl) == {"id": "int64", "event": "string"}


def test_engine_read_json_invalid_gzip_raises(tmp_path: Path) -> None:
    """Engine.read_json raises an error for an invalid gzip header."""
    path = tmp_path / "bad.jsonl.gz"
    path.write_bytes(b"not gzip data")
    with (
        chowder.Engine() as engine,
        pytest.raises(chowder.SQLPlanningError, match="invalid gzip header"),
    ):
        engine.read_json(f"{tmp_path}/bad.jsonl.gz").to_arrow_table()


@pytest.mark.parametrize("entry_point", ["sql", "python"])
@pytest.mark.parametrize("suffix", ["gz", "g[z]"])
def test_read_json_gzip_glob(tmp_path: Path, entry_point: str, suffix: str) -> None:
    """A gzip glob returns typed rows from every matching file."""
    rows = [
        {"id": 1, "event": "click"},
        {"id": 2, "event": "view"},
    ]
    for row in rows:
        path = tmp_path / f"events-{row['id']}.jsonl.gz"
        record = json.dumps(row) + "\n"
        path.write_bytes(gzip.compress(record.encode("utf-8")))

    pattern = f"{tmp_path}/*.jsonl.{suffix}"
    with chowder.Engine() as engine:
        if entry_point == "sql":
            tbl = engine.sql(f"SELECT * FROM read_json('{pattern}')").to_arrow_table()
        else:
            tbl = engine.read_json(pattern).to_arrow_table()

    assert sorted(tbl.to_pylist(), key=lambda row: row["id"]) == rows
    assert _types(tbl) == {"id": "int64", "event": "string"}


@pytest.mark.parametrize("use_glob", [False, True], ids=["file", "glob"])
def test_read_json_zero_byte_gzip_raises(tmp_path: Path, use_glob: bool) -> None:
    """A zero-byte gzip input raises even when a glob also matches valid data."""
    (tmp_path / "bad.jsonl.gz").write_bytes(b"")
    (tmp_path / "valid.jsonl.gz").write_bytes(gzip.compress(b'{"id": 1}\n'))
    pattern = f"{tmp_path}/*.jsonl.gz" if use_glob else f"{tmp_path}/bad.jsonl.gz"

    with (
        chowder.Engine() as engine,
        pytest.raises(chowder.SQLPlanningError, match="invalid gzip header: zero-byte file"),
    ):
        engine.read_json(pattern).to_arrow_table()


def test_read_json_empty_gzip_archive(tmp_path: Path) -> None:
    """A valid gzip archive containing zero records returns an empty result."""
    (tmp_path / "empty.jsonl.gz").write_bytes(gzip.compress(b""))

    with chowder.Engine() as engine:
        tbl = engine.read_json(f"{tmp_path}/empty.jsonl.gz").to_arrow_table()

    assert tbl.num_rows == 0


def test_read_json_directory_with_gzip_suffix(tmp_path: Path) -> None:
    """A directory named like a gzip file can contain plain NDJSON."""
    directory = tmp_path / "archive.jsonl.gz"
    directory.mkdir()
    (directory / "events.jsonl").write_text('{"id": 1}\n', encoding="utf-8")

    with chowder.Engine() as engine:
        tbl = engine.read_json(str(directory)).to_arrow_table()

    assert tbl.to_pylist() == [{"id": 1}]
    assert _types(tbl) == {"id": "int64"}
