"""``read_text('glob')`` — the native line-grain source over ``.txt``/``.log`` files.

DataFusion opens files incrementally and splits newline-aligned byte ranges when ``line_number`` is
not needed. Selecting the exact ordinal keeps the file whole."""

from __future__ import annotations

import gc
import threading
from pathlib import Path

import chowder
import pyarrow as pa
import pytest
from chowder.arrow._producer import shared as shared_producer
from chowder.arrow._producer import text as producer
from chowder.arrow.text_schema import TEXT_SCHEMA

from tests._progress_stubs import recording_reporter


@pytest.mark.parametrize("cooperative", [False, True])
def test_text_discovery_cancellation_does_not_wait_for_callback(monkeypatch, tmp_path, cooperative):

    from chowder._cancel import is_cancelled
    from chowder.engine._backends import SourceRegistry

    entered, release, retired = threading.Event(), threading.Event(), threading.Event()
    errors = []

    def discover(self, glob):
        entered.set()
        try:
            while not release.wait(0.01):
                if cooperative and is_cancelled():
                    break
            return []
        finally:
            retired.set()

    monkeypatch.setattr(SourceRegistry, "resolve_text_source", discover)
    with chowder.Engine(cache_dir=str(tmp_path / "cache")) as engine:

        def query():
            try:
                engine.sql("SELECT * FROM read_text('blocked.txt')").to_arrow_table()
            except BaseException as error:
                errors.append(error)

        worker = threading.Thread(target=query)
        worker.start()
        try:
            assert entered.wait(3)
            engine.interrupt()
            worker.join(2)
            assert not worker.is_alive(), "planning waited for blocked discovery"
            assert len(errors) == 1 and isinstance(errors[0], chowder.QueryCancelledError)
            if cooperative:
                assert retired.wait(2), "discovery did not inherit cancellation"
            assert engine.sql("SELECT 1 AS value").to_arrow_table().to_pylist() == [{"value": 1}]
        finally:
            release.set()
            worker.join(5)
            assert retired.wait(3)


@pytest.mark.parametrize("custom", [False, True])
def test_text_discovery_sigint_does_not_wait_for_callback(tmp_path, custom):
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent("""
        import os, signal, threading
        import chowder
        from chowder.engine._backends import SourceRegistry
        class SignalFailure(BaseException):
            pass
        def handler(signum, frame):
            raise SignalFailure('custom signal')
        if CUSTOM:
            signal.signal(signal.SIGINT, handler)
        expected = SignalFailure if CUSTOM else KeyboardInterrupt
        entered, release = threading.Event(), threading.Event()
        def discover(self, glob):
            entered.set()
            release.wait(5)
            return []
        SourceRegistry.resolve_text_source = discover
        def interrupt():
            if entered.wait(5):
                os.kill(os.getpid(), signal.SIGINT)
        sender = threading.Thread(target=interrupt)
        sender.start()
        escape = threading.Timer(3, release.set)
        escape.start()
        try:
            with chowder.Engine(cache_dir='cache') as engine:
                try:
                    engine.sql("SELECT * FROM read_text('blocked.txt')")
                except expected:
                    assert not release.is_set(), 'SIGINT waited for discovery callback'
                else:
                    raise AssertionError('SIGINT was not propagated')
                assert engine.sql('SELECT 1 AS value').to_arrow_table().num_rows == 1
        finally:
            release.set()
            escape.cancel()
            sender.join(5)
    """)
    import os

    # Exercise the same installation as this test, including wheel qualification;
    # do not silently switch the child back to a development checkout.
    env = dict(os.environ, PYTHONPATH=str(Path(chowder.__file__).resolve().parent.parent))
    result = subprocess.run(
        [sys.executable, "-c", f"CUSTOM = {custom!r}\n" + script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_read_text_streams_lines_with_lean_schema(tmp_path: Path, schema_types) -> None:
    """The core: one row per line, with source provenance, ordinal, and content.

    Also checks the non-zero-count assertion (the repository engineering invariants) on rich input.
    """
    (tmp_path / "a.txt").write_text("alpha\nbeta\ngamma\n")
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT * FROM read_text('{tmp_path}/*.txt')").to_arrow_table()

    assert tbl.num_rows == 3
    assert tbl.schema.names == ["source", "line_number", "content"]
    assert schema_types(tbl.schema) == schema_types(TEXT_SCHEMA)
    rows = tbl.to_pylist()
    assert [r["content"] for r in rows] == ["alpha", "beta", "gamma"]
    assert [r["line_number"] for r in rows] == [1, 2, 3]
    assert all(r["source"] == str(tmp_path / "a.txt") for r in rows)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (b"", []),
        (b"\n\n", ["", ""]),
        (b"a\r\nb\r", ["a", "b"]),
        (b"\xef\xbb\xbfa\n\xef\xbb\xbfb", ["a", "b"]),
        (b"a\xff\nb\xe2\x82", ["a\ufffd", "b\ufffd"]),
        ("a\u20ac\nb\U0001f600".encode(), ["a\u20ac", "b\U0001f600"]),
    ],
)
@pytest.mark.parametrize("chunk_size", [1, 2, 7])
def test_current_text_paths_follow_fixed_decoding_contract(
    tmp_path: Path, monkeypatch, payload: bytes, expected: list[str], chunk_size: int
) -> None:
    """Both current adapters satisfy fixed fixtures; neither decoder is the other's oracle."""
    import io

    path = tmp_path / "fixture.txt"
    path.write_bytes(payload)
    expected_rows = [
        {"source": str(path), "line_number": index, "content": content}
        for index, content in enumerate(expected, 1)
    ]
    monkeypatch.setattr(producer, "_TEXT_CHUNK", chunk_size)
    streams: list[io.BytesIO] = []

    def open_stream() -> io.BytesIO:
        stream = io.BytesIO(payload)
        streams.append(stream)
        return stream

    uploaded = list(producer.iter_text_batches([(str(path), open_stream)], max_batch_rows=1))
    assert [row for batch in uploaded for row in batch.to_pylist()] == expected_rows
    assert streams and all(stream.closed for stream in streams)
    with chowder.Engine() as engine:
        native = engine.sql(
            f"SELECT * FROM read_text('{path}') ORDER BY line_number"
        ).to_arrow_table()
    assert native.to_pylist() == expected_rows


def test_uploaded_text_producer_reports_files_as_primary_and_lines_as_work() -> None:
    import io

    sources = [
        ("a.txt", lambda: io.BytesIO(b"one\ntwo\n")),
        ("b.txt", lambda: io.BytesIO(b"three\n")),
    ]
    reporter, events = recording_reporter()
    batches = list(producer.iter_text_batches(sources, progress=reporter))
    reporter.close()

    updates = [e for e in events if e.kind == "read" and e.event == "updated"]
    final = updates[-1]
    assert sum(batch.num_rows for batch in batches) == 3
    assert final.label == "Read text"
    assert final.phase_id == "source.read.text"
    assert final.unit == "text file"
    assert final.completed == final.total == 2
    assert final.metrics["lines"] == final.metrics["rows_read"] == 3


def test_read_text_log_extension(tmp_path: Path) -> None:
    (tmp_path / "svc.log").write_text("INFO start\nERROR boom\n")
    with chowder.Engine() as engine:
        tbl = engine.sql(
            f"SELECT content FROM read_text('{tmp_path}/*.log') ORDER BY content"
        ).to_arrow_table()
    assert tbl.to_pylist() == [{"content": "ERROR boom"}, {"content": "INFO start"}]


def test_read_text_folder_reads_recursively_and_filters(tmp_path: Path) -> None:
    """``read_text('/folder/')`` reads ``.txt``/``.log`` under it recursively, skipping other kinds
    and hidden files — the shared bare-directory expansion; ``line_number`` resets per file."""
    (tmp_path / "a.txt").write_text("one\ntwo\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.log").write_text("three\n")
    (tmp_path / "notes.pdf").write_bytes(b"%PDF- not text")
    (tmp_path / ".hidden.txt").write_text("never\n")
    with chowder.Engine() as engine:
        tbl = engine.sql(
            f"SELECT content FROM read_text('{tmp_path}/') ORDER BY content"
        ).to_arrow_table()
    assert tbl.to_pylist() == [{"content": "one"}, {"content": "three"}, {"content": "two"}]


@pytest.mark.parametrize("ext", ["txt", "log"])
def test_read_text_bare_path_matches_function(tmp_path: Path, ext: str) -> None:
    """`SELECT * FROM '.../*.txt'` (and `*.log`) routes to read_text by extension — same rows."""
    (tmp_path / f"a.{ext}").write_text("x\ny\n")
    with chowder.Engine() as engine:
        q = "SELECT source, line_number, content FROM {src} ORDER BY line_number"
        via_fn = engine.sql(q.format(src=f"read_text('{tmp_path}/*.{ext}')")).to_arrow_table()
        via_bare = engine.sql(q.format(src=f"'{tmp_path}/*.{ext}'")).to_arrow_table()
    assert via_fn.to_pylist() == via_bare.to_pylist()
    assert via_fn.num_rows == 2


def test_read_text_line_semantics(tmp_path: Path) -> None:
    """A trailing newline adds no phantom line, an unterminated final line still counts, ``\\r\\n``
    strips the ``\\r``, blank lines are real (empty) lines, and an empty file emits no rows."""
    (tmp_path / "terminated.txt").write_text("a\nb\n")
    (tmp_path / "unterminated.txt").write_text("a\nb")
    (tmp_path / "windows.txt").write_bytes(b"one\r\ntwo\r\n")
    (tmp_path / "blanks.txt").write_text("\n\n")
    (tmp_path / "empty.txt").write_text("")
    with chowder.Engine() as engine:
        rows = (
            engine.sql(f"SELECT source, content FROM read_text('{tmp_path}/*.txt')")
            .to_arrow_table()
            .to_pylist()
        )
    by_file: dict[str, list[str]] = {}
    for r in rows:
        by_file.setdefault(Path(r["source"]).name, []).append(r["content"])
    assert by_file["terminated.txt"] == ["a", "b"]
    assert by_file["unterminated.txt"] == ["a", "b"]
    assert by_file["windows.txt"] == ["one", "two"]
    assert by_file["blanks.txt"] == ["", ""]
    assert "empty.txt" not in by_file


def test_read_text_junk_bytes_and_bom(tmp_path: Path) -> None:
    """Undecodable bytes stream with U+FFFD (never a crash); a UTF-8 BOM is stripped from the first
    line (SQL line_number 1)."""
    (tmp_path / "junk.log").write_bytes(b"ok\n\xff\xfe broken\n")
    (tmp_path / "bom.log").write_bytes(b"\xef\xbb\xbffirst\nsecond\n")
    with chowder.Engine() as engine:
        rows = {
            (Path(r["source"]).name, r["line_number"]): r["content"]
            for r in engine.sql(
                f"SELECT source, line_number, content FROM read_text('{tmp_path}/*.log')"
            )
            .to_arrow_table()
            .to_pylist()
        }
    assert rows[("junk.log", 2)] == "�� broken"
    assert rows[("bom.log", 1)] == "first"
    assert rows[("bom.log", 2)] == "second"


def test_read_text_limit_short_circuits(tmp_path: Path) -> None:
    for i in range(4):
        (tmp_path / f"f{i}.txt").write_text("".join(f"line {j}\n" for j in range(10)))
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT content FROM read_text('{tmp_path}/*.txt') LIMIT 7")
        assert tbl.to_arrow_table().num_rows == 7


def test_read_text_limit_pushes_into_native_scan(tmp_path: Path) -> None:
    """LIMIT is a source fetch, so dropping the result stream cancels native I/O promptly."""
    path = tmp_path / "lines.txt"
    path.write_text("".join(f"line {j}\n" for j in range(40)))
    with chowder.Engine() as engine:
        result = engine.sql(f"SELECT content FROM read_text('{path}') LIMIT 7")
        plan = result.explain()
        rows = result.to_arrow_table().num_rows
    assert rows == 7
    assert "DataSourceExec" in plan and "file_type=text" in plan, plan
    assert "limit=7" in plan, plan
    assert "PyGenExec" not in plan, plan


def test_read_text_native_repartition_is_projection_aware(tmp_path: Path, monkeypatch) -> None:
    """One large file splits by newline ranges unless exact ``line_number`` is required.

    A fixed target makes this deterministic on every CI host. The aggregate also proves the four
    aligned ranges collectively emit every line exactly once.
    """
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")
    path = tmp_path / "large.txt"
    rows = 1_100_000  # 12.1 MB: above DataFusion's 10 MiB file-repartition floor
    path.write_bytes(b"0000000000\n" * rows)

    with chowder.Engine() as engine:
        content_plan = engine.sql(f"SELECT content FROM read_text('{path}')").explain()
        count = engine.sql(f"SELECT count(*) AS n FROM read_text('{path}')").to_arrow_table()
        index_result = engine.sql(
            f"SELECT line_number FROM read_text('{path}') WHERE line_number < 3"
        )
        index_plan = index_result.explain()
        indices = sorted(index_result.to_arrow_table()["line_number"].to_pylist())

    assert "file_groups={4 groups:" in content_plan, content_plan
    assert ":0.." in content_plan and "file_type=text" in content_plan, content_plan
    assert count.to_pylist() == [{"n": rows}]

    assert "file_groups={1 group:" in index_plan, index_plan
    assert "RepartitionExec: partitioning=RoundRobinBatch(4)" in index_plan, index_plan
    assert "line_ceiling=2" in index_plan, index_plan
    assert ":0.." not in index_plan, index_plan
    assert indices == [1, 2]


def test_read_text_native_open_failure_is_a_query_error(tmp_path: Path) -> None:
    """A file disappearing after planning fails loudly instead of silently dropping rows."""
    path = tmp_path / "gone.txt"
    path.write_text("one\ntwo\n")
    with chowder.Engine() as engine:
        result = engine.sql(f"SELECT content FROM read_text('{path}')")
        path.unlink()
        with pytest.raises(chowder.SQLExecutionError, match="read_text: opening"):
            result.to_arrow_table()


def test_read_text_count_star_uses_native_zero_projection(tmp_path: Path, monkeypatch) -> None:
    """The native source counts rows without invoking the retired Python line producer."""
    (tmp_path / "a.txt").write_text("x\ny\n")
    (tmp_path / "b.log").write_bytes(b"one\r\ntwo\r\nthree")  # \r\n + unterminated final line
    from chowder.arrow._producer import text as producer

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("count(*) executed the scan instead of using the probe")

    monkeypatch.setattr(producer, "iter_text_batches", _boom)
    with chowder.Engine() as engine:
        result = engine.sql(f"SELECT count(*) AS n FROM read_text('{tmp_path}/')")
        plan = result.explain()
        tbl = result.to_arrow_table()
    assert tbl.to_pylist() == [{"n": 5}]
    assert "DataSourceExec" in plan and "file_type=text" in plan, plan
    assert "projection=[" not in plan, plan
    assert "PyGenExec" not in plan, plan


def test_read_text_count_star_matches_scan(tmp_path: Path) -> None:
    """The native-scan count(*) equals the real emitted row count over every line-ending shape.
    (``\\n\\nx`` is 3 lines: two empty + an unterminated ``x``.)"""
    (tmp_path / "a.txt").write_text("a\nb\n")
    (tmp_path / "b.txt").write_text("tail no newline")
    (tmp_path / "c.log").write_bytes(b"\n\nx")
    with chowder.Engine() as engine:
        n = (
            engine.sql(f"SELECT count(*) AS n FROM read_text('{tmp_path}/')")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
        scanned = (
            engine.sql(f"SELECT content FROM read_text('{tmp_path}/')").to_arrow_table().num_rows
        )
    assert n == scanned == 6


def test_read_text_composes_with_where_and_group_by(tmp_path: Path) -> None:
    """The line source is an ordinary table — composes in WHERE / GROUP BY source."""
    (tmp_path / "a.log").write_text("ERROR one\nINFO two\nERROR three\n")
    (tmp_path / "b.log").write_text("ERROR four\n")
    with chowder.Engine() as engine:
        tbl = engine.sql(
            f"SELECT source, count(*) AS errors FROM read_text('{tmp_path}/*.log') "
            "WHERE content LIKE 'ERROR%' GROUP BY source ORDER BY source"
        ).to_arrow_table()
    assert [r["errors"] for r in tbl.to_pylist()] == [2, 1]


def test_engine_read_text_method(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello\nworld\n")
    with chowder.Engine() as engine:
        tbl = engine.read_text(f"{tmp_path}/*.txt").to_arrow_table()
    assert tbl.num_rows == 2
    assert tbl.schema.names == ["source", "line_number", "content"]


def test_read_text_registers_normalized_fully_qualified_azure_store(monkeypatch) -> None:
    """The registered store authority must match the normalized URL the native text scan uses."""
    from chowder.engine import _backends
    from chowder.engine._engine import Engine

    class RecordingSession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, str]]] = []

        def register_object_store(self, uri: str, config: dict[str, str]) -> None:
            self.calls.append((uri, config))

        def interrupt(self) -> int:
            return 0

    engine = object.__new__(Engine)
    engine._store_lock = threading.Lock()
    engine._native_stores_registered = {}
    engine._session = RecordingSession()
    monkeypatch.setattr(_backends, "_resolve_remote_config", lambda _uri: {})

    original = "az://acct.blob.core.windows.net/container/logs/app.txt"
    normalized = "abfss://container@acct.blob.core.windows.net/logs/app.txt"
    engine._register_native_source_stores(f"SELECT * FROM read_text('{original}')")

    assert engine._session.calls == [(normalized, {})]
    assert "abfss://container@acct.blob.core.windows.net" in engine._native_stores_registered


def test_read_text_no_match_is_empty(tmp_path: Path) -> None:
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT * FROM read_text('{tmp_path}/*.txt')").to_arrow_table()
    assert tbl.num_rows == 0
    assert tbl.schema.names == ["source", "line_number", "content"]


def test_read_text_abandoned_reader_survives_gc(tmp_path: Path) -> None:
    """An abandoned native object-store stream cancels safely and leaves the engine reusable."""
    n_lines = 300_000  # a multi-MiB file → the native source suspends mid-read
    (tmp_path / "big.txt").write_text("".join(f"line {i}\n" for i in range(n_lines)))
    with chowder.Engine() as engine:
        res = engine.sql(f"SELECT * FROM read_text('{tmp_path}/*.txt')")
        reader = pa.RecordBatchReader.from_stream(res)
        reader.read_next_batch()
        del reader, res
        gc.collect()
        again = engine.sql(f"SELECT count(*) AS n FROM read_text('{tmp_path}/*.txt')")
        assert again.to_arrow_table().to_pylist() == [{"n": n_lines}]


def test_stream_lines_bounded_memory() -> None:
    """A LIMIT reads only enough of a huge file to serve it — the producer is a lazy generator, so
    consuming 3 lines of a 50 MB source pulls ~one chunk, not the whole file."""
    import io
    import tracemalloc

    from chowder._native import TextLines

    payload = ("x" * 100 + "\n").encode() * 500_000  # ~50 MB
    tracemalloc.start()
    src = io.BytesIO(payload)
    gen = TextLines(src, producer._TEXT_CHUNK, True)
    first_three = [next(gen) for _ in range(3)]
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del gen
    src.close()
    assert first_three == ["x" * 100] * 3
    # BytesIO holds the payload, but the generator itself buffers ~one 1 MiB chunk, not 50 MB.
    assert peak < 5_000_000, f"expected ~one chunk buffered, saw {peak / 1e6:.0f} MB"


class _FakeRemote:
    """A no-network stand-in for the Rust ``RemoteSource``: serves ``body`` and records the byte
    ranges requested through the retained native source interface."""

    def __init__(self, body: bytes) -> None:
        self._body = body
        self.ranges: list[tuple[int, int]] = []

    def read_at(self, offset: int, length: int) -> bytes:
        self.ranges.append((offset, length))
        return self._body[offset : offset + length]

    def open_byte_source(self, listed):
        from types import SimpleNamespace

        return SimpleNamespace(read_at=self.read_at)


def test_native_text_iterator_releases_source_cycles() -> None:
    import io
    import weakref

    from chowder._native import TextLines

    source = io.BytesIO(b"one\ntwo\n")
    iterator = TextLines(source, 4, True)
    source.iterator = iterator
    ref = weakref.ref(source)
    assert next(iterator) == "one"
    del source, iterator
    gc.collect()
    assert ref() is None


def test_object_store_reader_streams_ranges() -> None:
    """The object-store file object streams ranges through its retained native source."""
    from chowder._native import TextLines
    from chowder.arrow._producer.shared import _ObjectStoreReader

    body = b"line1\nline2\nline3\n"
    fake = _FakeRemote(body)
    lines = list(TextLines(_ObjectStoreReader(fake, "s3://b/x.log", len(body)), 1 << 20, True))
    assert lines == ["line1", "line2", "line3"]
    assert fake.ranges, "read ranges, not a whole-file get"
    assert sum(length for _off, length in fake.ranges) == len(body)


def test_object_store_reader_with_listed_size_never_heads() -> None:
    """Supplying listed size avoids a redundant HEAD in this reader's constructor.
    Literal-source discovery can still issue HEAD, and native consumers can use pinned sources
    directly rather than this retained Python range-reader wrapper."""
    from chowder._native import TextLines
    from chowder.arrow._producer.shared import _ObjectStoreReader

    class _NoHeadRemote(_FakeRemote):
        def head(self, uri: str):
            raise AssertionError("HEAD must not be called when listed metadata is supplied")

    body = b"line1\nline2\n"
    fake = _NoHeadRemote(body)
    lines = list(TextLines(_ObjectStoreReader(fake, "s3://b/x.log", len(body)), 1 << 20, True))
    assert lines == ["line1", "line2"]
    assert sum(length for _off, length in fake.ranges) == len(body)


def test_object_store_reader_is_seekable() -> None:
    """The reader is SEEKABLE (production native media uses the shared pinned source) — seek/tell
    move
    the position and a subsequent read fetches only when the requested offset falls outside retained
    readahead. A reader can
    jump to a keyframe and read only near it. A seek past EOF clamps reads to 0 bytes."""
    import io

    from chowder.arrow._producer.shared import _ObjectStoreReader

    fake = _FakeRemote(b"0123456789abcdef")
    r = _ObjectStoreReader(fake, "s3://b/x.bin", 16)
    assert r.seekable()
    assert r.seek(10) == 10 and r.tell() == 10  # SEEK_SET
    assert r.read(4) == b"abcd"
    assert fake.ranges[-1][0] == 10, "the range GET starts at the seeked offset"
    n_ranges = len(fake.ranges)
    assert r.seek(-6, io.SEEK_END) == 10  # SEEK_END: len-6
    assert r.seek(2, io.SEEK_CUR) == 12  # SEEK_CUR from 10
    assert r.read(2) == b"cd"
    assert len(fake.ranges) == n_ranges, "a read within the read-ahead block issues no new GET"
    assert r.seek(999) == 999 and r.read(1) == b""  # past EOF → empty, no error


@pytest.mark.parametrize("mask", range(8))
def test_uploaded_text_native_batch_projection(mask: int) -> None:
    """Native assembly keeps projected schema and row count, including zero columns."""
    import io

    columns = [name for index, name in enumerate(TEXT_SCHEMA.names) if mask & (1 << index)]
    batches = list(
        producer.iter_text_batches(
            [("a.txt", lambda: io.BytesIO(b"one\ntwo\n")), ("b.txt", lambda: io.BytesIO(b"three"))],
            columns=columns,
            max_batch_rows=2,
        )
    )
    assert [batch.num_rows for batch in batches] == [2, 1]
    assert all(
        batch.schema == pa.schema([TEXT_SCHEMA.field(c) for c in columns]) for batch in batches
    )
    expected = [
        {"source": "a.txt", "line_number": 1, "content": "one"},
        {"source": "a.txt", "line_number": 2, "content": "two"},
        {"source": "b.txt", "line_number": 1, "content": "three"},
    ]
    if columns:
        assert [row for batch in batches for row in batch.to_pylist()] == [
            {key: row[key] for key in columns} for row in expected
        ]


@pytest.mark.parametrize("names", [["unknown"], ["content", "content"]])
def test_uploaded_text_rejects_invalid_native_projection(names: list[str]) -> None:
    from chowder._native import QuotaFlusher, TextLineScan

    with pytest.raises(ValueError, match="unique"):
        TextLineScan(
            pa.schema([(name, pa.string()) for name in names]),
            QuotaFlusher(lambda: None, lambda n: None, max_batch_rows=2),
        )


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 64])
@pytest.mark.parametrize("ceiling", [None, 2, 5])
def test_uploaded_and_native_text_share_line_contract(tmp_path, monkeypatch, chunk_size, ceiling):
    """Pin semantics across transport adapters before sharing the byte decoder.

    Tiny upload reads cut through UTF-8, CRLF and BOM bytes. The native source
    must return the same rows, including empty lines and the unterminated tail.
    """
    import io

    path = tmp_path / "boundaries.txt"
    body = b"\xef\xbb\xbffirst\r\n\n\xef\xbb\xbf" + "தமிழ்\n".encode() + b"\xffbad\nlast\r"
    path.write_bytes(body)
    monkeypatch.setattr(producer, "_TEXT_CHUNK", chunk_size)
    filters = None if ceiling is None else [("line_number", "<=", ceiling)]
    uploaded = [
        row
        for batch in producer.iter_text_batches(
            [(str(path), lambda: io.BytesIO(body))],
            filters=filters,
            max_batch_rows=2,
        )
        for row in batch.to_pylist()
    ]
    suffix = "" if ceiling is None else f" WHERE line_number <= {ceiling}"
    with chowder.Engine(cache_dir=str(tmp_path / "cache")) as engine:
        native = (
            engine.sql(f"SELECT * FROM read_text('{path}'){suffix}").to_arrow_table().to_pylist()
        )
    expected = [
        {"source": str(path), "line_number": index, "content": content}
        for index, content in enumerate(["first", "", "தமிழ்", "\ufffdbad", "last"], 1)
        if ceiling is None or index <= ceiling
    ]
    assert uploaded == native == expected


def test_uploaded_text_stream_opens_source_once() -> None:
    """The uploaded-text producer streams a source through one open handle."""
    import io

    payloads = iter((b"first\n", b"second\n"))
    opens = 0

    def open_stream() -> io.BytesIO:
        nonlocal opens
        opens += 1
        return io.BytesIO(next(payloads))

    batches = list(
        producer.iter_text_batches([("mutable.log", open_stream)], columns=["source", "content"])
    )
    rows = [row for batch in batches for row in batch.to_pylist()]
    assert opens == 1
    assert rows == [{"source": "mutable.log", "content": "first"}]


def test_read_text_line_number_pushdown_first_k_lines_per_file(tmp_path: Path) -> None:
    """Return the first k-1 lines of EVERY file for ``WHERE line_number < k``.

    This is a per-file cap pushed to the producer (mechanism #3). It checks correctness across two
    files with different lengths.
    """
    (tmp_path / "a.txt").write_text("a0\na1\na2\na3\na4\n")
    (tmp_path / "b.txt").write_text("b0\nb1\nb2\n")
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                f"SELECT source, line_number, content FROM read_text('{tmp_path}/*.txt') "
                "WHERE line_number < 3 ORDER BY source, line_number"
            )
            .to_arrow_table()
            .to_pylist()
        )
    got = [(Path(r["source"]).name, r["line_number"], r["content"]) for r in rows]
    assert got == [("a.txt", 1, "a0"), ("a.txt", 2, "a1"), ("b.txt", 1, "b0"), ("b.txt", 2, "b1")]


class _ReadOnceThenRaise:
    """A binary file-like whose first ``read`` returns all its data and whose SECOND ``read`` raises
    — a tripwire proving a consumer stopped after the first chunk."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._served = False

    def read(self, _size: int = -1) -> bytes:
        if self._served:
            raise AssertionError("read past the first chunk — the line ceiling didn't stop it")
        self._served = True
        return self._data

    def close(self) -> None:
        pass


def test_read_text_line_number_ceiling_stops_reading_early() -> None:
    """A pushed `line_number < k` stops each file's incremental read after line k-1 — proven by a
    source that RAISES if read past its first chunk (50 lines fit in it; the ceiling breaks well
    before the generator asks for a second chunk)."""
    from chowder.arrow._producer import text as producer

    data = b"".join(f"line{i}\n".encode() for i in range(50))
    source = ("mem://x", lambda: _ReadOnceThenRaise(data))
    batches = list(
        producer.iter_text_batches(
            [source],
            columns=["source", "line_number", "content"],
            filters=[("line_number", "<", 4)],
        )
    )
    rows = [r for b in batches for r in b.to_pylist()]
    assert [r["line_number"] for r in rows] == [1, 2, 3]
    assert [r["content"] for r in rows] == ["line0", "line1", "line2"]


@pytest.mark.parametrize("batch_rows", [1, 2, 3])
def test_uploaded_text_line_ceiling_at_batch_boundary(batch_rows) -> None:
    import io

    rows = [
        row
        for batch in producer.iter_text_batches(
            [(name, lambda: io.BytesIO(b"a\nb\nc\nd\n")) for name in ("one", "two")],
            filters=[("line_number", "<=", 2)],
            max_batch_rows=batch_rows,
        )
        for row in batch.to_pylist()
    ]
    assert [(row["source"], row["line_number"]) for row in rows] == [
        ("one", 1),
        ("one", 2),
        ("two", 1),
        ("two", 2),
    ]


def test_uploaded_text_zero_line_ceiling_does_not_pull_input() -> None:
    """A one-based predicate below line 1 excludes the source before its iterator is touched."""
    opened = False

    class _NeverRead:
        def read(self, _size: int = -1) -> bytes:
            raise AssertionError("zero line ceiling pulled source bytes")

        def close(self) -> None:
            pass

    def open_stream() -> _NeverRead:
        nonlocal opened
        opened = True
        return _NeverRead()

    batches = list(
        producer.iter_text_batches(
            [("mem://x", open_stream)],
            columns=["source", "line_number", "content"],
            filters=[("line_number", "<", 1)],
        )
    )

    assert not opened
    assert batches == []


def test_remote_source_errors_are_oserror(moto_s3) -> None:
    """The Rust seam's exception-class contract: every object-store failure
    crosses the FFI as ``OSError``, the FFI class for source I/O failures. Current text scans abort
    on source failure
    rather than silently skipping a bad file. Pinned at the real wire (moto)."""
    from chowder._native import RemoteSource
    from chowder.engine._backends import _resolve_remote_config

    uri = "s3://docs/definitely-missing/nope.log"
    source = RemoteSource(uri, _resolve_remote_config(uri))
    with pytest.raises(OSError, match=r"definitely-missing/nope\.log"):
        source.get_pinned((uri, 4, None, None, None))
    with pytest.raises(OSError, match=r"definitely-missing/nope\.log"):
        source.open_byte_source((uri, 4, None, None, None)).read_at(0, 4)


def test_uploaded_text_remote_bad_object_is_a_query_error(moto_s3) -> None:
    """The retained Flight producer matches native ``read_text``: an object deleted between
    listing and its first range GET aborts rather than returning a silently incomplete row set."""
    import functools

    from chowder._native import RemoteSource
    from chowder.engine._backends import _resolve_remote_config

    s3, _s3fs = moto_s3
    s3.put_object(Bucket="docs", Key="logs/a.log", Body=b"a0\na1\n")
    s3.put_object(Bucket="docs", Key="logs/b.log", Body=b"b0\n")
    glob = "s3://docs/logs/*.log"
    source = RemoteSource(glob, _resolve_remote_config(glob))
    # A listed size avoids HEAD; "gone.log" was deleted before the read, so its first GET fails.
    sources = [
        (
            "s3://docs/logs/a.log",
            functools.partial(
                shared_producer._ObjectStoreReader, source, "s3://docs/logs/a.log", 6
            ),
        ),
        (
            "s3://docs/logs/gone.log",
            functools.partial(
                shared_producer._ObjectStoreReader, source, "s3://docs/logs/gone.log", 99
            ),
        ),
        (
            "s3://docs/logs/b.log",
            functools.partial(
                shared_producer._ObjectStoreReader, source, "s3://docs/logs/b.log", 3
            ),
        ),
    ]
    with pytest.raises(OSError, match=r"read_text: reading .*gone\.log.*failed"):
        list(producer.iter_text_batches(sources))


def test_uploaded_text_open_failure_is_a_query_error() -> None:
    """The retained producer also matches native semantics before a stream is opened."""

    def fail_open() -> None:
        raise OSError("disappeared after listing")

    with pytest.raises(OSError, match=r"read_text: opening 'gone\.log' failed"):
        list(producer.iter_text_batches([("gone.log", fail_open)]))


def test_uploaded_text_scan_fails_on_mid_read_error() -> None:
    """The retained row scan fails on a torn read instead of reporting partial data."""
    from chowder._native import TextLines

    class FailingReader:
        """Serves the given chunks, then raises OSError (an NFS drop / concurrent truncate)."""

        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = list(chunks)

        def read(self, n: int = -1) -> bytes:
            if not self._chunks:
                raise OSError("mid-read failure")
            return self._chunks.pop(0)

    chunks = [b"l1\nl2\npart", b"ial\nl3\nunfinished"]
    scanned: list[str] = []
    with pytest.raises(OSError):
        for line in TextLines(FailingReader(chunks), 1 << 20, True):
            scanned.append(line)
    assert scanned == ["l1", "l2", "partial", "l3"], "the scan keeps complete pre-error lines"
