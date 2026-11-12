"""Unopened documents stay visible across parsing, projections, counts and Flight."""

from pathlib import Path

import chowder
import pytest
from chowder.arrow._producer import document
from chowder.engine._flight import build_flight_server
from chowder.reader_config import ReaderConfig
from chowder.serving import SecurityConfig

from tests.engine.test_engine_df import _PDF_10P, _mini_parse_pipeline, _page_count


@pytest.mark.parametrize("remote", [False, True])
def test_unopened_document_is_visible_in_every_projection(
    tmp_path, monkeypatch, serve_flight, remote
):
    monkeypatch.setattr(document, "get_pipeline", lambda **kwargs: _mini_parse_pipeline({}))
    bad = tmp_path / "bad.pdf"
    good = tmp_path / "good.pdf"
    bad.write_bytes(b"not a pdf")
    good.write_bytes(Path(_PDF_10P).read_bytes())
    location = None
    if remote:
        location = serve_flight(
            build_flight_server("grpc://127.0.0.1:0", security=SecurityConfig())
        )
    expected = _page_count(_PDF_10P) + 1
    with chowder.Engine(
        location=location,
        cache_dir=str(tmp_path / "cache"),
        reader_config=ReaderConfig(source_concurrency=1),
    ) as engine:
        source = f"read_documents('{tmp_path}/*.pdf')"
        for _ in range(2):  # A warm valid document must not hide or cache the failed one.
            rows = engine.sql(f"SELECT * FROM {source}").to_arrow_table().to_pylist()
            assert len(rows) == expected
            failed = [row for row in rows if row["source"] == str(bad)]
            assert len(failed) == 1
            row = failed[0]
            assert row["page_number"] is None and row["page_count"] is None
            assert row["content"] == "" and row["blocks"] == []
            assert row["incomplete"] is True
            assert row["metadata"]["routing"] == "FAILED"
            assert "could not open the document" in row["metadata"]["error"]
            assert row["metadata"]["cached"] is False
            assert len([row for row in rows if row["source"] == str(good)]) == expected - 1
        for projection in ("content", "source, page_number, page_count", "source"):
            assert (
                engine.sql(f"SELECT {projection} FROM {source}").to_arrow_table().num_rows
                == expected
            )
        assert engine.sql(f"SELECT count(*) AS n FROM {source}").to_arrow_table().to_pylist() == [
            {"n": expected}
        ]
        assert engine.sql(
            f"SELECT source FROM {source} WHERE page_number IS NULL"
        ).to_arrow_table().to_pylist() == [{"source": str(bad)}]
        assert engine.sql(
            f"SELECT source, content FROM {source} WHERE page_number <= 1"
        ).to_arrow_table().column("source").to_pylist() == [str(good)]
        for projection in ("source, content", "source, page_number"):
            limited = engine.sql(f"SELECT {projection} FROM {source} LIMIT 1").to_arrow_table()
            assert limited.num_rows == 1
            assert limited.column("source").to_pylist()[0] in {str(bad), str(good)}
        assert engine.sql(
            f"SELECT source, content FROM read_documents('{bad}') LIMIT 1"
        ).to_arrow_table().column("source").to_pylist() == [str(bad)]


@pytest.mark.parametrize(
    "columns", [None, ["content"], ["source", "page_number", "page_count"], []]
)
@pytest.mark.parametrize("payload", [b"not a pdf", b""])
def test_blob_document_failure_projection_and_limit(monkeypatch, tmp_path, columns, payload):
    monkeypatch.setattr(document, "get_pipeline", lambda **kwargs: _mini_parse_pipeline({}))
    batches = list(
        document.iter_document_batches_from_blobs(
            [("bad.pdf", payload), ("good.pdf", Path(_PDF_10P).read_bytes())],
            columns=columns,
            limit=1,
            cache_dir=tmp_path,
            _reader_config=ReaderConfig(source_concurrency=1),
        )
    )
    assert sum(batch.num_rows for batch in batches) == 1
    if columns is None:
        row = batches[0].to_pylist()[0]
        assert row["source"] == "bad.pdf" and row["incomplete"] is True
        assert row["page_number"] is None and row["page_count"] is None


@pytest.mark.parametrize(
    "exception", [KeyboardInterrupt(), SystemExit(), chowder.QueryCancelledError("cancelled")]
)
def test_document_failure_handler_preserves_control_flow(exception):
    from chowder._native import DrivePipeline
    from chowder.arrow.schema import PAGE_SCHEMA
    from chowder.pipeline import ErrorEnvelope, WorkUnit

    unit = WorkUnit(payload=b"bad PDF", parent_id="bad")
    driver = DrivePipeline(
        iter([ErrorEnvelope(item=unit, exception=exception, stage_name="decompose")]),
        {unit.unit_id: ("bad.pdf", "")},
        None,
        PAGE_SCHEMA.names,
        None,
        100,
        None,
        False,
    )
    with pytest.raises(type(exception)):
        list(driver)


@pytest.mark.parametrize("projection", ["source, content", "source, page_number"])
def test_document_failure_settles_progress_once(tmp_path, monkeypatch, capsys, projection):
    import json

    monkeypatch.setattr(document, "get_pipeline", lambda **kwargs: _mini_parse_pipeline({}))
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    (tmp_path / "good.pdf").write_bytes(Path(_PDF_10P).read_bytes())
    with chowder.Engine(progress="json") as engine:
        table = engine.sql(
            f"SELECT {projection} FROM read_documents('{tmp_path}/*.pdf')"
        ).to_arrow_table()
        assert table.num_rows == _page_count(_PDF_10P) + 1
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    finished = [
        event
        for event in events
        if event["phase_id"] == "source.documents" and event["event"] == "finished"
    ]
    assert len(finished) == 1
    assert finished[0]["completed"] == finished[0]["total"] == 2


def test_unreadable_document_is_skipped_in_every_projection(tmp_path):
    import os

    if os.name != "posix":
        pytest.skip("requires POSIX permission bits")
    if os.geteuid() == 0:
        pytest.skip("root can read mode-000 files")
    unreadable = tmp_path / "unreadable.pdf"
    unreadable.write_bytes(b"not a pdf")
    unreadable.chmod(0)
    try:
        with chowder.Engine(cache_dir=str(tmp_path / "cache")) as engine:
            source = f"read_documents('{unreadable}')"
            for projection in ("content", "source, page_number", "*"):
                assert (
                    engine.sql(f"SELECT {projection} FROM {source}").to_arrow_table().num_rows == 0
                )
            assert engine.sql(
                f"SELECT count(*) AS n FROM {source}"
            ).to_arrow_table().to_pylist() == [{"n": 0}]
    finally:
        unreadable.chmod(0o600)


def test_deleted_document_is_skipped_by_metadata_probes(tmp_path, monkeypatch):
    from chowder._native import SkeletonBatches
    from chowder.pdf import _pdfium

    path = tmp_path / "deleted.pdf"
    original = _pdfium.page_count_path

    def delete_before_open(name):
        Path(name).unlink()
        return original(name)

    monkeypatch.setattr(_pdfium, "page_count_path", delete_before_open)
    path.write_bytes(b"bad PDF")
    assert document.count_document_pages(str(path)) == 0
    path.write_bytes(b"bad PDF")
    assert list(SkeletonBatches([str(path)], ["source", "page_number"], None, 100, 1024)) == []
