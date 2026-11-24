"""HTTP source URI validation and literal filename resolution."""

from pathlib import Path

import chowder
import pytest
from PIL import Image

from tests.engine.test_read_audio import _write_tone_wav
from tests.engine.test_read_mcap import write_mcap
from tests.engine.test_read_tabular_directory import _write
from tests.engine.test_read_videos import _serve_range_file

_DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.parametrize(
    "reader", ["images", "documents", "videos", "audio", "text", "csv", "json", "parquet", "mcap"]
)
@pytest.mark.parametrize("path", ["/*/file.ext?signature=abc", "/folder*/", ""])
def test_http_sources_reject_globs_and_missing_paths_in_planning(reader, path):
    with (
        chowder.Engine() as engine,
        pytest.raises(Exception, match="HTTP sources must be a URL to a single file"),
    ):
        engine.sql(f"SELECT * FROM read_{reader}('https://example.invalid{path}')")


@pytest.mark.parametrize("path", ["/*/file.jpg", "/folder*/", ""])
def test_bare_http_sources_reject_globs_and_missing_paths_in_planning(path):
    with (
        chowder.Engine() as engine,
        pytest.raises(Exception, match="HTTP sources must be a URL to a single file"),
    ):
        engine.sql(f"SELECT * FROM 'http://example.invalid{path}'")


@pytest.mark.parametrize(
    ("reader", "extension", "projection"),
    [
        ("images", "jpg", "image"),
        ("documents", "pdf", "content"),
        ("videos", "mp4", "image"),
        ("audio", "wav", "end_s"),
        ("text", "txt", "content"),
        ("csv", "csv", "v"),
        ("json", "json", "v"),
        ("parquet", "parquet", "v"),
        ("mcap", "mcap", "sequence"),
    ],
)
@pytest.mark.parametrize(
    ("suffix", "target"),
    [
        ("[1]", None),
        ("{1,2}", None),
        pytest.param("", "/download/", id="trailing-slash"),
        pytest.param("", "/download/?signature=abc*%5B1%5D#fragment", id="signed-trailing-slash"),
    ],
)
def test_http_sources_fetch_literal_filenames(
    tmp_path, reader, extension, projection, suffix, target
):
    path = tmp_path / f"file{suffix}.{extension}"
    if reader == "images":
        Image.new("RGB", (8, 8), "blue").save(path)
    elif reader == "documents":
        path.write_bytes((_DATA / "synthetic-text-one-page.pdf").read_bytes())
    elif reader == "videos":
        path.write_bytes((_DATA / "gops_h264_96x64.mp4").read_bytes())
    elif reader == "audio":
        _write_tone_wav(path, seconds=1)
    elif reader == "text":
        path.write_text("hello\n")
    elif reader == "mcap":
        write_mcap(path)
    else:
        _write(path, reader, 7)

    requests = []
    columns = f"{projection}, source" if target and reader in {"text", "mcap"} else projection
    with _serve_range_file(path, requests, target=target) as url, chowder.Engine() as engine:
        result = engine.sql(f"SELECT {columns} FROM read_{reader}('{url}') LIMIT 1")
        (row,) = result.to_arrow_table().to_pylist()

    assert {method for method, _ in requests} == {"HEAD", "GET"}
    assert {requested for _, requested in requests} == {"/download/" if target else f"/{path.name}"}
    if columns != projection:
        assert row["source"] == url
    value = row[projection]
    if reader in {"csv", "json", "parquet"}:
        assert value == 7
    elif reader == "mcap":
        assert value in {1, 2, 3, 4}
    elif reader == "text":
        assert value == "hello"
    elif reader == "images":
        assert value == path.read_bytes()
    elif reader == "videos":
        assert value.startswith(b"\xff\xd8")
    else:
        assert value


@pytest.mark.parametrize("extension", ["txt", "csv"])
def test_bare_http_source_fetches_bracketed_filename(tmp_path, extension):
    path = tmp_path / f"file[1].{extension}"
    path.write_text("v\n7\n" if extension == "csv" else "hello\n")
    requests = []
    with _serve_range_file(path, requests) as url, chowder.Engine() as engine:
        rows = engine.sql(f"SELECT * FROM '{url}'").to_arrow_table().to_pylist()

    assert {method for method, _ in requests} == {"HEAD", "GET"}
    assert {requested for _, requested in requests} == {f"/{path.name}"}
    column, value = ("v", 7) if extension == "csv" else ("content", "hello")
    assert [row[column] for row in rows] == [value]


@pytest.mark.parametrize("extension", ["txt", "csv"])
def test_bare_http_source_fetches_trailing_slash_path(tmp_path, extension):
    path = tmp_path / f"file.{extension}"
    path.write_text("v\n7\n" if extension == "csv" else "hello\n")
    target = f"/{path.name}/"
    requests = []
    with _serve_range_file(path, requests, target=target) as url, chowder.Engine() as engine:
        rows = engine.sql(f"SELECT * FROM '{url}'").to_arrow_table().to_pylist()

    assert set(requests) == {("HEAD", target), ("GET", target)}
    column, value = ("v", 7) if extension == "csv" else ("content", "hello")
    assert [row[column] for row in rows] == [value]
