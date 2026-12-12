"""``read_csv('glob')`` — DataFusion's NATIVE CSV reader as a table function.

The first row is the header (column names), each column TYPED by inference, with native projection /
LIMIT pushdown and row predicates evaluated above the CSV scan — the tabular sibling of
``read_json`` (same native ``ListingTable``
builder in Rust, a ``CsvFormat`` instead of ``JsonFormat``; no custom Python parsing). These tests
pin the end-to-end SQL behavior: header→column inference, types, a glob over multiple files,
bare-path routing, count(*)/LIMIT/GROUP BY composition, an empty result on no match, and the
``hf://`` resolve path.
"""

from __future__ import annotations

import threading
from pathlib import Path

import chowder


def _types(tbl) -> dict[str, str]:
    return {f.name: str(f.type) for f in tbl.schema}


def test_read_csv_header_becomes_typed_columns(tmp_path: Path) -> None:
    """The core behavior: the first row is the header (column names), each column typed by
    inference. ``a,b`` header with integer/string values → an ``a`` (int64) and ``b`` (string)
    column."""
    (tmp_path / "t.csv").write_text("a,b\n1,x\n2,y\n")
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT * FROM read_csv('{tmp_path}/t.csv')").to_arrow_table()
    assert _types(tbl) == {"a": "int64", "b": "string"}
    assert tbl.to_pylist() == [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]


def test_read_csv_infers_mixed_scalar_types(tmp_path: Path) -> None:
    """Type inference across scalar kinds — string / float / bool / int columns."""
    (tmp_path / "m.csv").write_text("name,score,ok,n\nalice,9.5,true,3\nbob,8.0,false,7\n")
    with chowder.Engine() as engine:
        t = _types(engine.sql(f"SELECT * FROM read_csv('{tmp_path}/m.csv')").to_arrow_table())
    assert t["name"] == "string"
    assert t["score"] == "double"
    assert t["ok"] == "bool"
    assert t["n"] == "int64"


def test_read_csv_projection_and_predicate_pushdown(tmp_path: Path) -> None:
    """The native reader composes with WHERE + a column projection (pushed into the scan)."""
    (tmp_path / "p.csv").write_text("a,b\n1,20\n20,31\n5,5\n")
    with chowder.Engine() as engine:
        rows = (
            engine.sql(f"SELECT a FROM read_csv('{tmp_path}/p.csv') WHERE b > 25")
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"a": 20}]


def test_read_csv_quoted_field_with_comma(tmp_path: Path) -> None:
    """A quoted field containing the delimiter is one value (RFC-4180 quoting handled natively)."""
    (tmp_path / "q.csv").write_text('id,label\n1,"a, b"\n2,plain\n')
    with chowder.Engine() as engine:
        rows = (
            engine.sql(f"SELECT id, label FROM read_csv('{tmp_path}/q.csv') ORDER BY id")
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"id": 1, "label": "a, b"}, {"id": 2, "label": "plain"}]


def test_read_csv_glob_over_multiple_files(tmp_path: Path) -> None:
    """A glob reads every matching file into one table; aggregates span all files."""
    (tmp_path / "f1.csv").write_text("v\n1\n")
    (tmp_path / "f2.csv").write_text("v\n2\n3\n")
    with chowder.Engine() as engine:
        row = (
            engine.sql(f"SELECT count(*) AS n, sum(v) AS s FROM read_csv('{tmp_path}/f*.csv')")
            .to_arrow_table()
            .to_pylist()[0]
        )
    assert row == {"n": 3, "s": 6}


def test_read_csv_bare_path_matches_function(tmp_path: Path) -> None:
    """`SELECT * FROM '.../*.csv'` routes to read_csv by extension — same rows as the function."""
    (tmp_path / "b.csv").write_text("a,b\n1,2\n3,4\n")
    with chowder.Engine() as engine:
        fn_sql = f"SELECT * FROM read_csv('{tmp_path}/b.csv') ORDER BY a"
        via_fn = engine.sql(fn_sql).to_arrow_table()
        via_bare = engine.sql(f"SELECT * FROM '{tmp_path}/b.csv' ORDER BY a").to_arrow_table()
    assert via_fn.to_pylist() == via_bare.to_pylist()
    assert via_fn.to_pylist() == [{"a": 1, "b": 2}, {"a": 3, "b": 4}]


def test_read_csv_count_star(tmp_path: Path) -> None:
    (tmp_path / "c.csv").write_text("i\n" + "".join(f"{i}\n" for i in range(5)))
    with chowder.Engine() as engine:
        n = (
            engine.sql(f"SELECT count(*) AS n FROM read_csv('{tmp_path}/c.csv')")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
    assert n == 5


def test_read_csv_limit(tmp_path: Path) -> None:
    (tmp_path / "l.csv").write_text("i\n" + "".join(f"{i}\n" for i in range(50)))
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT i FROM read_csv('{tmp_path}/l.csv') LIMIT 3").to_arrow_table()
    assert tbl.num_rows == 3


def test_read_csv_composes_with_group_by(tmp_path: Path) -> None:
    """The native source is an ordinary table — composes in GROUP BY / aggregate positions."""
    (tmp_path / "g.csv").write_text("level,n\nERROR,1\nINFO,2\nERROR,4\n")
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                f"SELECT level, sum(n) AS total FROM read_csv('{tmp_path}/g.csv') "
                "GROUP BY level ORDER BY level"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"level": "ERROR", "total": 5}, {"level": "INFO", "total": 2}]


def test_engine_read_csv_method(tmp_path: Path) -> None:
    (tmp_path / "e.csv").write_text("a\n1\n2\n")
    with chowder.Engine() as engine:
        tbl = engine.read_csv(f"{tmp_path}/e.csv").to_arrow_table()
    assert _types(tbl) == {"a": "int64"}
    assert tbl.num_rows == 2


def test_read_csv_no_match_is_empty(tmp_path: Path) -> None:
    """A glob matching no files is an empty result (0 rows) — the Chowder reader contract."""
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT * FROM read_csv('{tmp_path}/nope*.csv')").to_arrow_table()
        n = (
            engine.sql(f"SELECT count(*) AS n FROM read_csv('{tmp_path}/nope*.csv')")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
    assert tbl.num_rows == 0
    assert n == 0


def test_read_csv_single_file_no_glob(tmp_path: Path) -> None:
    """A bare single-file path (no glob metacharacter) reads that one file."""
    (tmp_path / "single.csv").write_text("a\n42\n")
    with chowder.Engine() as engine:
        rows = (
            engine.sql(f"SELECT a FROM read_csv('{tmp_path}/single.csv')")
            .to_arrow_table()
            .to_pylist()
        )
    assert rows == [{"a": 42}]


def test_read_csv_hf_resolves_to_native_listing(tmp_path: Path, monkeypatch) -> None:
    """`read_csv('hf://…')` resolves the hf glob to https resolve URLs via HfFileSystem, then reads
    them through the native `ListingTable` — the hf peer of the s3 path. `resolve_hf_source` is
    mocked to local ``file://`` URLs (no HF network), exercising the full Rust hf-branch: resolve →
    build ListingTable over the resolved URLs → typed columns."""
    from chowder.engine._backends import SourceRegistry

    (tmp_path / "a.csv").write_text("a,b\n1,x\n2,y\n")
    urls = [f"file://{tmp_path}/a.csv"]
    monkeypatch.setattr(SourceRegistry, "resolve_hf_source", lambda self, kind, glob: urls)

    with chowder.Engine() as engine:
        tbl = engine.sql("SELECT * FROM read_csv('hf://datasets/org/repo/a.csv')").to_arrow_table()
    assert _types(tbl) == {"a": "int64", "b": "string"}
    assert tbl.to_pylist() == [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]


def test_read_csv_hf_empty_resolution_is_empty(tmp_path: Path, monkeypatch) -> None:
    """An hf:// glob that resolves to no files is an empty result (0 rows), not an error — same
    no-match convention as a local/s3 glob."""
    from chowder.engine._backends import SourceRegistry

    monkeypatch.setattr(SourceRegistry, "resolve_hf_source", lambda self, kind, glob: [])
    with chowder.Engine() as engine:
        tbl = engine.sql(
            "SELECT * FROM read_csv('hf://buckets/ns/name/nope/*.csv')"
        ).to_arrow_table()
    assert tbl.num_rows == 0


def test_read_csv_method_over_s3_registers_the_store(moto_s3) -> None:
    """`engine.read_csv('s3://…')` must work like the
    byte-identical SQL form. Store registration used to hang off `_sql` only — one layer ABOVE the
    documented `_run` choke point — so the method path skipped it and failed at plan time with
    DataFusion's misleading "No suitable object store found". Registration now lives in `_run`,
    which every entry path shares."""
    s3, _s3fs = moto_s3
    s3.put_object(Bucket="docs", Key="tab/data.csv", Body=b"name,qty\nalpha,1\nbeta,2\n")
    with chowder.Engine() as engine:
        tbl = engine.read_csv("s3://docs/tab/data.csv").to_arrow_table()
        assert engine._native_stores_registered, "the s3 store was registered via the method path"
    assert tbl.num_rows == 2
    assert set(tbl.schema.names) == {"name", "qty"}
    assert tbl.column("name").to_pylist() == ["alpha", "beta"]


def test_read_csv_s3_glob_matches_remote_objects(moto_s3) -> None:
    """Scheme-bearing native globs split the literal listing prefix from the glob pattern."""
    s3, _s3fs = moto_s3
    s3.put_object(Bucket="docs", Key="tab/a.csv", Body=b"name,qty\nalpha,1\n")
    s3.put_object(Bucket="docs", Key="tab/b.csv", Body=b"name,qty\nbeta,2\n")
    s3.put_object(Bucket="docs", Key="tab/ignored.json", Body=b'{"name":"ignored"}\n')
    s3.put_object(Bucket="docs", Key="tab/daily files/c 01.csv", Body=b"name,qty\ngamma,3\n")

    with chowder.Engine() as engine:
        table = engine.sql(
            "SELECT name, qty FROM read_csv('s3://docs/tab/*.csv') ORDER BY name"
        ).to_arrow_table()
        encoded_path = engine.sql(
            "SELECT name, qty FROM read_csv('s3://docs/tab/daily files/c *.csv')"
        ).to_arrow_table()

    assert table.to_pydict() == {"name": ["alpha", "beta"], "qty": [1, 2]}
    assert encoded_path.to_pydict() == {"name": ["gamma"], "qty": [3]}


def test_native_store_reregisters_on_rotated_credentials(moto_s3, monkeypatch) -> None:
    """Native-store registration is keyed on (authority, resolved-credential
    FINGERPRINT), not the authority alone — a rotated token re-registers with fresh creds (the
    session-lifetime authority cache froze the first credentials, so an expired STS token kept
    failing on the native path while the blob path, which re-resolves per build, worked). An
    unchanged chain still skips the rebuild."""
    s3, _s3fs = moto_s3
    s3.put_object(Bucket="docs", Key="tab/rot.csv", Body=b"a,b\n1,2\n")
    q = "SELECT * FROM read_csv('s3://docs/tab/rot.csv')"
    with chowder.Engine() as engine:
        assert engine.sql(q).to_arrow_table().num_rows == 1
        fp1 = engine._native_stores_registered["s3://docs"]
        engine.sql(q).to_arrow_table()
        assert engine._native_stores_registered["s3://docs"] == fp1
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "rotated-key-id")
        assert engine.sql(q).to_arrow_table().num_rows == 1
        fp2 = engine._native_stores_registered["s3://docs"]
        assert fp2 != fp1, "a changed credential chain must re-register the store"


def test_native_store_resolves_credentials_once_per_authority(monkeypatch) -> None:
    """Multiple native sources in one bucket share one credential resolution and registration."""
    from chowder.engine import _backends
    from chowder.engine._engine import Engine

    class RecordingSession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, str]]] = []

        def register_object_store(self, uri: str, config: dict[str, str]) -> None:
            self.calls.append((uri, config))

        def interrupt(self) -> int:
            return 0

    resolved: list[str] = []

    def resolve(uri: str) -> dict[str, str]:
        resolved.append(uri)
        return {}

    engine = object.__new__(Engine)
    from chowder.engine._s3 import S3Access

    engine._s3_access = S3Access()
    engine._store_lock = threading.Lock()
    engine._native_stores_registered = {}
    engine._session = RecordingSession()
    monkeypatch.setattr(_backends, "_resolve_remote_config", resolve)

    engine._register_native_source_stores(
        "SELECT * FROM read_csv('s3://bucket/a.csv') "
        "UNION ALL SELECT * FROM read_csv('s3://bucket/b.csv')"
    )

    assert resolved == ["s3://bucket/a.csv"]
    assert engine._session.calls == [("s3://bucket/a.csv", {})]


def test_hf_native_store_reregisters_on_new_token(monkeypatch) -> None:
    """A mid-session `hf auth login` re-registers the
    huggingface store — the old scheme-only cache key meant the first (possibly anonymous)
    registration 401'd private reads for the rest of the session. Unit-level: drives the
    registration hook directly (no network — registering a store is config-only)."""
    import huggingface_hub
    from chowder.engine._backends import _HF_SCHEME

    q = "SELECT * FROM read_json('hf://datasets/org/repo/x.jsonl')"
    with chowder.Engine() as engine:
        monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
        engine._register_native_source_stores(q)
        fp_anon = engine._native_stores_registered[_HF_SCHEME]
        monkeypatch.setattr(huggingface_hub, "get_token", lambda: "hf_new_token")
        engine._register_native_source_stores(q)
        fp_auth = engine._native_stores_registered[_HF_SCHEME]
    assert fp_auth != fp_anon, "a new hf token must re-register the huggingface.co store"
