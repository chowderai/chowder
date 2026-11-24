"""HTTP source URI validation during planning."""

import chowder
import pytest


@pytest.mark.parametrize(
    "reader", ["images", "documents", "videos", "audio", "text", "csv", "json", "parquet", "mcap"]
)
@pytest.mark.parametrize("path", ["/*/file.ext?signature=abc", "/folder/"])
def test_http_sources_reject_globs_and_directories_in_planning(reader, path):
    with (
        chowder.Engine() as engine,
        pytest.raises(Exception, match="HTTP sources must be a URL to a single file"),
    ):
        engine.sql(f"SELECT * FROM read_{reader}('https://example.invalid{path}')")


@pytest.mark.parametrize("path", ["/*/file.jpg", "/folder/"])
def test_bare_http_sources_reject_globs_and_directories_in_planning(path):
    with (
        chowder.Engine() as engine,
        pytest.raises(Exception, match="HTTP sources must be a URL to a single file"),
    ):
        engine.sql(f"SELECT * FROM 'http://example.invalid{path}'")
