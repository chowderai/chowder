"""Materialized SQL document rows keep their remote preview capability."""

from __future__ import annotations

import chowder
import pytest
from chowder._display._api import _render_table_html

from tests.engine.test_engine_df import _stub_doc_parse
from tests.test_display_documents import _ONE_PAGE_PDF


@pytest.mark.parametrize("profile_credentials", [False, True])
def test_s3_read_documents_then_display(moto_s3, monkeypatch, profile_credentials):
    from chowder.engine import _backends

    s3, _ = moto_s3
    key = "report %20#?[1].pdf"
    s3.put_object(Bucket="docs", Key=key, Body=_ONE_PAGE_PDF.read_bytes())
    _stub_doc_parse(monkeypatch, pages_per_doc=1)
    with chowder.Engine(progress=False) as engine:
        table = engine.sql("SELECT * FROM read_documents('s3://docs/*.pdf')").to_arrow_table()
    assert table.num_rows == 1
    assert table["source"][0].as_py() == f"s3://docs/{key}"
    assert len(table["blocks"][0].as_py()) > 0
    if profile_credentials:
        monkeypatch.delenv("AWS_ACCESS_KEY_ID")
        monkeypatch.delenv("AWS_SECRET_ACCESS_KEY")
        monkeypatch.setattr(
            _backends,
            "_aws_creds_from_botocore",
            lambda: {"aws_access_key_id": "testing", "aws_secret_access_key": "testing"},
        )
    # The engine is closed before display: neither a live query nor hidden engine state is needed.
    rendered = _render_table_html(table)
    assert '<img class="chowder-image"' in rendered
    assert "Annotated PDF page" in rendered
    assert "image omitted" not in rendered
