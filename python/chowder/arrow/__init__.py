"""``chowder.arrow`` — the arrow-first streaming surface for ``read_documents``.

The public exports are the page-grain document API: ``iter_document_batches`` (the reusable Arrow
producer every ``read_documents`` surface composes directly — the local scan and the Flight server
both call it / its ``…_from_blobs`` peer, so they can't diverge; parse + cache + pipeline
parallelism), ``PAGE_SCHEMA``, and content hashing. The engine-owned multimodal producer
implementations live in the private ``chowder.arrow._producer`` package.

    from chowder.arrow import iter_document_batches, PAGE_SCHEMA

    for batch in iter_document_batches('contracts/*.pdf', columns=['source', 'page_number']):
        ...  # pa.RecordBatch, streamed document-by-document
"""

from __future__ import annotations

from chowder._cache._results import sha256_of_file
from chowder.arrow._producer.document import iter_document_batches
from chowder.arrow._producer.shared import expand_glob
from chowder.arrow.schema import (
    PAGE_COLUMN_NAMES,
    PAGE_SCHEMA,
    project_schema,
    validate_page_columns,
)

__all__ = [
    "PAGE_COLUMN_NAMES",
    "PAGE_SCHEMA",
    "expand_glob",
    "iter_document_batches",
    "project_schema",
    "sha256_of_file",
    "validate_page_columns",
]
