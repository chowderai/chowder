"""Streaming producer tests — no ML pipeline (``_run_documents`` is stubbed)."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import chowder
import pyarrow as pa
import pytest
from chowder.arrow._producer import document as producer
from chowder.arrow._producer import shared as shared_producer
from chowder.arrow._producer.media import _transcript as media_transcript
from chowder.arrow._producer.media._scan import _quota_flusher
from chowder.pipeline import WorkUnit
from chowder.reader_config import ReaderConfig

from tests._progress_stubs import model_loads, recording_reporter
from tests.arrow import _factory as f


@pytest.fixture()
def cache_dir(tmp_path: Path) -> Path:
    return tmp_path / "cache"


def _make_pdfs(dir_: Path, n: int) -> list[Path]:
    dir_.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        p = dir_ / f"doc{i}.pdf"
        p.write_bytes(f"%PDF-1.4\ncontent-{i}\n".encode())
        paths.append(p)
    return paths


def _stub_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    env_factory,
    counter: dict[str, int],
) -> None:
    """Stub the parallel pipeline seam: consume each unit (so the
    producer's ``index`` is populated), and yield one
    ``WorkUnit[DocumentEnvelope]`` per unit with ``doc_id == unit.unit_id``
    (mirroring how the real reducer sets ``doc_id``). Lazy — one envelope
    per consumed unit — so LIMIT/early-exit behavior is preserved."""

    def _fake(units: Iterator[WorkUnit[bytes]], **_kw: object) -> Iterator[object]:
        for unit in units:
            counter[unit.unit_id] = counter.get(unit.unit_id, 0) + 1
            env = env_factory().replace(doc_id=unit.unit_id)
            yield WorkUnit(payload=env, parent_id=unit.unit_id)
            # The real native reducer releases input ownership before requesting another source.
            # Retaining this completed source across next(units) would deadlock a W=1 stub.
            del unit

    monkeypatch.setattr(producer, "_run_documents", _fake)


def test_streams_per_document_lazily(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publish the first document while later processing is still blocked.

    A consumer taking one batch is not a pushed-down LIMIT: bounded prefetch may
    already be processing another document. Gate that work rather than depending
    on which thread wins the race after the first output is queued.
    """
    calls: dict[str, int] = {}
    later_started = threading.Event()
    release_later = threading.Event()

    def envelope():
        if sum(calls.values()) == 2:
            later_started.set()
            assert release_later.wait(30), "test did not release the later document"
        return f.envelope(f.fast_page())

    _stub_pipeline(monkeypatch, envelope, calls)
    _make_pdfs(tmp_path / "pdfs", 5)

    gen = producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(next, gen)
            try:
                assert later_started.wait(10), "producer did not replenish after its first output"
                assert first.result(timeout=10).num_rows == 1
                assert sum(calls.values()) == 2, "later work remains gated, not fully materialized"
            finally:
                release_later.set()
    finally:
        gen.close()


def test_full_consume_parses_every_file(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page(), f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 3)

    batches = list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    total_rows = sum(b.num_rows for b in batches)
    assert total_rows == 6
    assert sum(calls.values()) == 3


def test_projection_limits_columns(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ``content`` keeps this on the PARSE path (a metadata-only projection would take the
    # page-skeleton path instead — covered by the mechanism-#2 tests below).
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 1)

    batches = list(
        producer.iter_document_batches(
            f"{tmp_path}/pdfs/*.pdf",
            columns=["source", "page_number", "content"],
            cache_dir=cache_dir,
        )
    )
    assert batches[0].schema.names == ["source", "page_number", "content"]


_DATA_DIR = Path(__file__).parent.parent / "data"
_REAL_PDF = _DATA_DIR / "synthetic-cropbox-7-pages.pdf"
_REAL_PDF_2 = _DATA_DIR / "synthetic-text-10-pages.pdf"


def _real_page_count(path: Path) -> int:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        return len(pdf)
    finally:
        pdf.close()


def _explode_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the parse seam fail loudly — proves a code path never reached it."""

    def _boom(units: Iterator[WorkUnit[bytes]], **_kw: object) -> Iterator[object]:
        raise AssertionError("metadata-only projection ran the parse pipeline")

    monkeypatch.setattr(producer, "_run_documents", _boom)


def test_metadata_only_projection_skips_parse(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every projected column ∈ ``_DOCUMENT_METADATA_COLUMNS`` → page-skeleton rows from the
    pdfium page-tree probe alone; the pipeline NEVER runs (mechanism #2 of
    lazy-to-query-granularity). Exact page numbering + totals, non-zero row count."""
    import shutil

    _explode_parse(monkeypatch)
    (tmp_path / "pdfs").mkdir()
    shutil.copy(_REAL_PDF, tmp_path / "pdfs" / "a.pdf")
    n = _real_page_count(_REAL_PDF)

    tbl = pa.Table.from_batches(
        list(
            producer.iter_document_batches(
                f"{tmp_path}/pdfs/*.pdf",
                columns=["source", "page_number", "page_count"],
                cache_dir=cache_dir,
            )
        )
    )
    assert tbl.num_rows == n > 0
    assert tbl.column("page_number").to_pylist() == list(range(1, n + 1))
    assert set(tbl.column("page_count").to_pylist()) == {n}
    assert set(tbl.column("source").to_pylist()) == {str(tmp_path / "pdfs" / "a.pdf")}


def test_metadata_only_projection_respects_fetch(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``limit`` bounds the skeleton rows like the parse path's static budget: the boundary doc
    emits fewer rows (in page order) and later files aren't probed."""
    import shutil

    _explode_parse(monkeypatch)
    (tmp_path / "pdfs").mkdir()
    shutil.copy(_REAL_PDF, tmp_path / "pdfs" / "a.pdf")  # glob-sorts first
    shutil.copy(_REAL_PDF_2, tmp_path / "pdfs" / "b.pdf")
    n_a = _real_page_count(_REAL_PDF)

    tbl = pa.Table.from_batches(
        list(
            producer.iter_document_batches(
                f"{tmp_path}/pdfs/*.pdf",
                columns=["source", "page_number"],
                cache_dir=cache_dir,
                limit=n_a + 2,
            )
        )
    )
    assert tbl.num_rows == n_a + 2
    assert tbl.column("page_number").to_pylist() == [*range(1, n_a + 1), 1, 2]


def test_metadata_only_projection_does_not_probe_past_the_limit(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The LIMIT must stop the producer from OPENING later files, not merely from emitting their
    rows.

    The row-count assertion above passes just as well on an implementation that probes every file
    in the glob and then truncates — which is the cold-cache ``LIMIT 1`` pathology the caching
    design exists to avoid. Only counting the page-tree probes can tell the two apart."""
    import shutil

    import chowder.pdf._pdfium as pdfium_mod

    _explode_parse(monkeypatch)
    (tmp_path / "pdfs").mkdir()
    shutil.copy(_REAL_PDF, tmp_path / "pdfs" / "a.pdf")  # glob-sorts first
    shutil.copy(_REAL_PDF_2, tmp_path / "pdfs" / "b.pdf")

    probed: list[str] = []
    real = pdfium_mod.page_count_path

    def counting(path: Any) -> int:
        probed.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(pdfium_mod, "page_count_path", counting)

    batches = list(
        producer.iter_document_batches(
            f"{tmp_path}/pdfs/*.pdf", columns=["page_number"], cache_dir=cache_dir, limit=1
        )
    )

    assert sum(b.num_rows for b in batches) == 1
    assert probed == ["a.pdf"], f"a LIMIT must not probe past the quota, probed {probed}"


def test_metadata_only_zero_page_document_still_counts_as_parsed(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document that yields ZERO rows must still tick the per-document progress.

    Easy to lose: the producer reports documents through the batches it emits, and a zero-row
    document emits none — so it has to be announced separately (``src/pdf/parse/skeleton.rs``
    returns a ``(source, None)`` marker for it). Without that the Parse bar silently under-counts on
    a corrupt-but-loadable PDF."""
    import shutil

    import chowder.pdf._pdfium as pdfium_mod

    _explode_parse(monkeypatch)
    (tmp_path / "pdfs").mkdir()
    shutil.copy(_REAL_PDF, tmp_path / "pdfs" / "a.pdf")
    shutil.copy(_REAL_PDF_2, tmp_path / "pdfs" / "b.pdf")
    # b.pdf loads but reports no pages — the case a stream of batches alone cannot express.
    real = pdfium_mod.page_count_path
    monkeypatch.setattr(
        pdfium_mod,
        "page_count_path",
        lambda path: 0 if Path(path).name == "b.pdf" else real(path),
    )

    ticked: list[tuple[str, int]] = []
    list(
        producer._page_skeleton_batches(
            sorted((tmp_path / "pdfs").glob("*.pdf")),
            proj=["page_number"],
            limit=None,
            max_batch_rows=8,
            on_doc=lambda source, pages: ticked.append((Path(source).name, pages)),
        )
    )

    assert ("b.pdf", 0) in ticked, f"a zero-row document must still be counted: {ticked}"
    assert [name for name, _ in ticked] == ["a.pdf", "b.pdf"]


def test_metadata_only_projection_counts_malformed_failure_row_and_empty_projection(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A malformed PDF (readable bytes, not a PDF) is one failure row, as on the parse path and
    in count(*); an EMPTY projection still carries the row count (0 columns, n + 1 rows)."""
    import shutil

    _explode_parse(monkeypatch)
    (tmp_path / "pdfs").mkdir()
    (tmp_path / "pdfs" / "junk.pdf").write_bytes(b"not a pdf")
    shutil.copy(_REAL_PDF, tmp_path / "pdfs" / "real.pdf")
    n = _real_page_count(_REAL_PDF)

    batches = list(
        producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", columns=[], cache_dir=cache_dir)
    )
    assert sum(b.num_rows for b in batches) == n + 1
    assert all(b.num_columns == 0 for b in batches)


def test_derived_columns_are_correct(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, int] = {}
    _stub_pipeline(
        monkeypatch,
        lambda: f.envelope(
            f.fast_page(),
            f.hybrid_page(has_table=True, has_ocr=True, has_image=True),
            f.empty_page(),
        ),
        calls,
    )
    _make_pdfs(tmp_path / "pdfs", 1)

    tbl = _read_all(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    assert tbl["page_number"] == [1, 2, 3]
    assert tbl["has_table"] == [False, True, False]
    assert tbl["has_image"] == [False, True, False]
    assert [m["routing"] for m in tbl["metadata"]] == ["FAST", "HYBRID", "EMPTY"]
    assert [m["n_chars"] for m in tbl["metadata"]] == [12, 120, 0]
    assert tbl["has_ocr"] == [False, True, False]
    # The page flag is the OR of the block flags: exactly the OCR-recovered block is flagged.
    assert [[blk["has_ocr"] for blk in page] for page in tbl["blocks"]] == [
        [False],
        [False, False, True, False],
        [],
    ]
    assert all(m["error"] is None for m in tbl["metadata"])
    assert all(m["cached"] is False for m in tbl["metadata"])
    assert [len(b) for b in tbl["blocks"]] == [1, 4, 0]
    hybrid_kinds = [blk["kind"] for blk in tbl["blocks"][1]]
    assert hybrid_kinds == ["text", "table", "text", "picture"]
    # content = the RENDERED fragment (same materialization as the page
    # content): a bare picture is the placeholder, not raw empty text; a
    # grid-less synthetic table stays "" (real tables render from the grid —
    # covered by test_markdown_export's pipe-table tests via render_page_blocks).
    hybrid_contents = [blk["content"] for blk in tbl["blocks"][1]]
    assert hybrid_contents == ["hybrid body", "", "ocr recovered", "<!-- image -->"]
    assert tbl["blocks"][0][0]["content"] == "fast page text"
    assert len(tbl["blocks"][0][0]["bbox"]) == 4


def test_backfilled_failed_page_renders_as_flagged_row() -> None:
    """A backfilled placeholder page (the reducer's stand-in for a page that errored or was dropped,
    ``worker_id='failed-…'``) renders to a FLAGGED row: ``routing='FAILED'``, empty content, and the
    doc's ``incomplete`` — visible, never silently lost. This is what keeps read_documents total
    over pages for a complete, unfiltered, uncapped source scan
    (``count(*) == pages_total``); LIMIT/page selection may intentionally omit pages. See
    src/count_star.rs."""
    env = f.envelope(f.fast_page(), f.failed_page(), incomplete=True)
    batches = list(producer._full_batches(env, source="x.pdf", max_batch_rows=64))
    tbl = pa.Table.from_batches(batches)
    assert tbl.num_rows == 2
    metadata = tbl["metadata"].to_pylist()
    assert [m["routing"] for m in metadata] == ["FAST", "FAILED"]
    # ``metadata['error']`` names the exact failed page; NULL on the page that was produced.
    assert [m["error"] for m in metadata] == [None, "layout: RuntimeError: boom"]
    assert tbl["incomplete"].to_pylist() == [True, True]
    assert tbl["content"].to_pylist()[1] == ""


def test_routing_is_the_route_the_producer_named() -> None:
    """DPI and worker IDs are diagnostics, not route discriminators."""
    from chowder.pdf.types import PageResult

    def routing_of(route: str, *, worker_id: str = "worker", dpi: float = 0.0) -> str:
        # The publication contract pairs FAILED with an error and flags its envelope incomplete.
        failed = route == "FAILED"
        env = f.envelope(
            PageResult(
                content=[f.text_block("x")],
                route=route,
                worker_id=worker_id,
                render_dpi=dpi,
                error="render: RuntimeError: boom" if failed else None,
            ),
            incomplete=failed,
        )
        batches = list(producer._full_batches(env, source="x.pdf", max_batch_rows=64))
        return pa.Table.from_batches(batches)["metadata"].to_pylist()[0]["routing"]

    for dpi in (0.0, 144.0, 288.0):
        assert [routing_of(route, dpi=dpi) for route in ("FAST", "HYBRID", "EMPTY", "FAILED")] == [
            "FAST",
            "HYBRID",
            "EMPTY",
            "FAILED",
        ]

    assert routing_of("HYBRID", worker_id="fast-misleading") == "HYBRID"
    assert routing_of("FAST", worker_id="failed-misleading") == "FAST"


def test_cache_hit_skips_reparse(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page(), f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 2)

    list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    assert sum(calls.values()) == 2

    tbl = _read_all(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    assert sum(calls.values()) == 2, "second pass must be served from the Arrow cache"
    assert all(m["cached"] is True for m in tbl["metadata"]), "replayed rows must be cached=True"


def test_oversize_skip_is_independent_of_cache_state(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CHOWDER_MAX_FILE_MB must skip an oversize file whether or not it is cached. Before the fix,
    the cache-replay path ran before the size check, so a cached oversize
    file replayed (rows appeared) while an uncached one was skipped by the parse feed — the same
    query returning different rows purely by cache state."""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 1)
    glob = f"{tmp_path}/pdfs/*.pdf"

    monkeypatch.delenv("CHOWDER_MAX_FILE_MB", raising=False)
    assert len(list(producer.iter_document_batches(glob, cache_dir=cache_dir))) > 0
    assert sum(calls.values()) == 1

    # 2. Set the cap below the file size → the CACHED file must now be skipped, not replayed.
    monkeypatch.setenv("CHOWDER_MAX_FILE_MB", "0.0000001")  # Cap smaller than the tiny PDF.
    with pytest.warns(RuntimeWarning, match="raise CHOWDER_MAX_FILE_MB"):
        batches = list(producer.iter_document_batches(glob, cache_dir=cache_dir))
    assert batches == [], "an oversize file must be skipped even when cached (deterministic)"


def test_doc_level_render_failure_emits_one_placeholder_per_page(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A doc-level batch-build failure (one that escapes _full_batches' per-page handling) must
    neither silently drop the document nor shrink it to a single row.

    For a complete unfiltered scan, `read_documents` is total over pages, and three surfaces
    enumerate those pages independently:
    the scan, `count_document_pages` (the count(*) probe), and `_page_skeleton_batches` (the
    metadata-only projection). A one-row placeholder made a 2-page document return 2 rows for
    `SELECT source, page_number` and 1 row for `SELECT content` — the projection changing the row
    count."""
    n_pages = 2
    _stub_pipeline(monkeypatch, lambda: f.envelope(*[f.fast_page()] * n_pages), {})
    _make_pdfs(tmp_path / "pdfs", 1)

    def _boom(*_a: object, **_k: object) -> object:
        raise RuntimeError("simulated doc-level render failure")

    monkeypatch.setattr(producer, "_full_batches", _boom)

    tbl = pa.Table.from_batches(
        list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    )
    assert tbl.num_rows == n_pages, "one flagged placeholder row PER PAGE, not one per document"
    assert all(v.as_py() is True for v in tbl.column("incomplete"))
    # Every placeholder row says why: the render failure, prefixed with the failing step.
    assert [m["error"] for m in tbl.column("metadata").to_pylist()] == [
        "render: RuntimeError: simulated doc-level render failure"
    ] * n_pages
    # The page numbers are the real 1-based sequence, so the rows line up with what the skeleton
    # path and the page-tree probe enumerate — that alignment IS the contract.
    assert tbl.column("page_number").to_pylist() == list(range(1, n_pages + 1))

    # This fixture’s synthetic bytes cannot be loaded by pdfium, so do not compare
    # the real skeleton probe with the stubbed parse here. Envelope page-count parity
    # is the invariant that makes real-document projections agree.


def test_glob_cache_keys_on_parsed_bytes_not_stale_probe_digest(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (TOCTOU): the cache must be keyed by the bytes actually PARSED, not the
    digest hashed at glob-enumeration time. A file changed in that window would otherwise
    be cached under the stale digest — then replayed as wrong content for a file that
    hashes to it."""
    import hashlib

    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    pdf = tmp_path / "doc.pdf"
    real = b"%PDF-1.4\nreal-parsed-content\n"
    pdf.write_bytes(real)
    # Simulate the file differing at probe time: the up-front hash returns a stale digest.
    monkeypatch.setattr(producer._cache, "sha256_of_file", lambda p: "0" * 64)

    list(producer.iter_document_batches(str(pdf), cache_dir=cache_dir))

    assert producer._cache.open_reader(hashlib.sha256(real).hexdigest(), cache_dir=cache_dir)
    assert producer._cache.open_reader("0" * 64, cache_dir=cache_dir) is None


def test_glob_corrupt_cache_reparses_instead_of_crashing(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache file whose header opens but whose BODY is truncated raises during
    iteration (not at open). That must not crash the stream — close the reader and re-parse, per
    cache.open_reader's 'corrupt → miss, not crash' contract. The validated reader itself is the
    sole owner of catalog retirement."""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 1)

    class _BadBodyReader:
        schema = producer.PAGE_SCHEMA  # header validates; the BODY is what's corrupt

        def __init__(self) -> None:
            self.closed = False

        def __iter__(self) -> Any:
            return self

        def __next__(self) -> Any:
            raise pa.ArrowInvalid("truncated cache body")

        def close(self) -> None:
            self.closed = True

    bad_reader = _BadBodyReader()
    monkeypatch.setattr(producer._cache, "open_reader", lambda digest, *, cache_dir: bad_reader)

    out = list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    assert sum(b.num_rows for b in out) == 1
    assert sum(calls.values()) == 1
    assert bad_reader.closed


def test_incomplete_not_cached(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page(), incomplete=True), calls)
    _make_pdfs(tmp_path / "pdfs", 1)

    list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    assert sum(calls.values()) == 2, "incomplete parse must not be cached → re-parsed"


def test_cache_write_failure_still_yields(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 1)

    def _boom(*a, **k):
        raise OSError("read-only cache")

    monkeypatch.setattr(producer._cache, "write", _boom)
    batches = list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    assert sum(b.num_rows for b in batches) == 1, "parsed rows must survive a cache-write failure"


def test_renamed_file_hits_cache_and_restamps_source(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    paths = _make_pdfs(tmp_path / "pdfs", 1)

    list(producer.iter_document_batches(str(paths[0]), cache_dir=cache_dir))
    assert sum(calls.values()) == 1

    renamed = tmp_path / "pdfs" / "renamed.pdf"
    paths[0].rename(renamed)
    tbl = _read_all(producer.iter_document_batches(str(renamed), cache_dir=cache_dir))
    assert sum(calls.values()) == 1, "identical bytes under a new name must hit the cache"
    assert tbl["source"] == [str(renamed)], "source must reflect the live path, not the cached one"


def test_empty_glob_warning_repeats_without_growing_a_module_registry(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(producer, "__warningregistry__", raising=False)
    repeated = f"{cache_dir}/none_*.pdf"
    patterns = [repeated, repeated, repeated, *(f"{cache_dir}/none_{i}.pdf" for i in range(25))]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default", RuntimeWarning)
        for pattern in patterns:
            assert list(producer.iter_document_batches(pattern, cache_dir=cache_dir)) == []

    assert len(caught) == len(patterns)
    assert all("matched no files" in str(item.message) for item in caught)
    assert not getattr(producer, "__warningregistry__", None)


def test_empty_glob_warning_honors_host_filters(cache_dir: Path) -> None:
    pattern = f"{cache_dir}/none_once_*.pdf"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("once", RuntimeWarning)
        for _ in range(3):
            assert list(producer.iter_document_batches(pattern, cache_dir=cache_dir)) == []

    assert len(caught) == 1

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="matched no files"):
            list(producer.iter_document_batches(pattern, cache_dir=cache_dir))


def test_chunking_respects_max_batch_rows(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(*[f.fast_page() for _ in range(5)]), calls)
    _make_pdfs(tmp_path / "pdfs", 1)

    batches = list(
        producer.iter_document_batches(
            f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir, max_batch_rows=2
        )
    )
    assert [b.num_rows for b in batches] == [2, 2, 1]


def test_render_failure_flags_one_document_without_aborting(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A render/batch-build error on one document must not abort the whole glob, and
    must not silently DROP that document either: it appears as a flagged incomplete placeholder,
    while the rest stream normally."""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 3)

    orig = producer._full_batches

    def _boom(envelope, *, source: str, max_batch_rows: int):
        if source.endswith("doc0.pdf"):
            raise ValueError("render boom")
        return orig(envelope, source=source, max_batch_rows=max_batch_rows)

    monkeypatch.setattr(producer, "_full_batches", _boom)

    tbl = _read_all(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    pairs = zip(tbl["source"], tbl["incomplete"], strict=True)
    flagged = {s.split("/")[-1]: inc for s, inc in pairs}
    assert set(flagged) == {"doc0.pdf", "doc1.pdf", "doc2.pdf"}, "no document vanishes"
    assert flagged["doc0.pdf"] is True, "the failed doc is a flagged placeholder, not dropped"
    assert flagged["doc1.pdf"] is False and flagged["doc2.pdf"] is False, "the rest are complete"


def test_str_cache_dir_does_not_silently_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a ``str`` cache_dir (e.g. ``tempfile.mkdtemp()``) once
    raised ``Path / str`` deep in the cache and was swallowed by the
    batch-boundary guard, yielding zero rows. It must work and cache."""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 1)
    str_cache = str(tmp_path / "cache")

    batches = producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=str_cache)
    rows1 = sum(b.num_rows for b in batches)
    assert rows1 == 1, "str cache_dir must not silently drop the document"
    list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=str_cache))
    assert sum(calls.values()) == 1, "str cache_dir must still cache (second pass is a hit)"


def test_parse_semaphore_caps_concurrent_pipelines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parse admission (parallelism-model.md): the semaphore bounds pipelines, so N
    ``read_documents`` requests can't each fork a full thread-DAG at once."""
    cap = 2
    monkeypatch.setattr(producer, "_parse_sem", producer.PipelineAdmission(cap))

    live = 0
    peak = 0
    lock = threading.Lock()
    start = threading.Barrier(5)
    at_capacity = threading.Event()
    release = threading.Event()

    def _slow_run(units: Iterator[WorkUnit[bytes]], **_kw: object) -> Iterator[object]:
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
            if live == cap:
                at_capacity.set()
        try:
            assert release.wait(timeout=5), "test did not release the occupied parse slots"
            for unit in units:
                env = f.envelope(f.fast_page()).replace(doc_id=unit.unit_id)
                yield WorkUnit(payload=env, parent_id=unit.unit_id)
        finally:
            with lock:
                live -= 1

    monkeypatch.setattr(producer, "_run_documents", _slow_run)

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    files = []
    for i in range(5):  # distinct bytes → distinct sha → a cache miss each
        p = pdf_dir / f"doc{i}.pdf"
        p.write_bytes(f"%PDF-1.4\nrun-{i}\n".encode())
        files.append(p)

    def _drain(path: Path) -> None:
        start.wait()
        list(producer.iter_document_batches(str(path), cache_dir=tmp_path / "cache"))

    threads = [threading.Thread(target=_drain, args=(p,)) for p in files]
    for t in threads:
        t.start()
    try:
        assert at_capacity.wait(timeout=5), "parse pipelines never filled the configured capacity"
    finally:
        release.set()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()

    assert peak <= cap, f"semaphore must cap concurrent pipelines at {cap}; saw peak={peak}"
    assert peak >= 2, f"test must actually exercise concurrency; saw peak={peak}"


def test_closing_stream_propagates_cancel_to_native_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same end-to-end cancellation proof for the DEFAULT driver — the native flume runtime.

    Its workers are Rust threads, so "no leaked ``chowder-stage-`` threads" proves nothing here.
    What must hold is the property that actually matters: after ``close()``, the stage stops
    being handed work. The stage counts the units it starts; the count must stop advancing.
    """
    from chowder._cancel import is_cancelled
    from chowder.pipeline import Pipeline, Stage
    from chowder.pipeline import WorkUnit as WU

    started: list[str] = []
    in_flight = threading.Event()
    saw_cancel = threading.Event()
    abort = threading.Event()

    class _CancelAwareDocStage(Stage):  # WorkUnit[bytes] -> WorkUnit[DocumentEnvelope]
        def __init__(self) -> None:
            self.seen = 0

        def run(self, stream):
            for unit in stream:
                self.seen += 1
                started.append(unit.unit_id)
                if self.seen > 1:
                    in_flight.set()
                    while not is_cancelled():
                        if abort.wait(timeout=0.01):
                            return
                    saw_cancel.set()
                    return
                env = f.envelope(f.fast_page()).replace(doc_id=unit.unit_id)
                yield WU(payload=env, parent_id=unit.unit_id)

    monkeypatch.setattr(
        producer, "get_pipeline", lambda **_kw: Pipeline.linear([_CancelAwareDocStage()])
    )

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    for i in range(50):  # enough in-flight work that close() lands mid-stream
        (pdf_dir / f"doc{i}.pdf").write_bytes(f"%PDF-1.4\nc-{i}\n".encode())

    gen = producer.iter_document_batches(f"{pdf_dir}/*.pdf", cache_dir=tmp_path / "cache")
    assert next(gen).num_rows >= 1
    assert in_flight.wait(timeout=5), "stage never received in-flight work after the first output"

    closed = threading.Event()
    close_errors: list[BaseException] = []

    def close() -> None:
        try:
            gen.close()  # GeneratorExit -> threaded producer close -> native runtime cancel
        except BaseException as error:
            close_errors.append(error)
        finally:
            closed.set()

    closer = threading.Thread(target=close, name="close-document-stream", daemon=True)
    closer.start()
    assert closed.wait(timeout=5), "close() did not unwind the cancelled native runtime"
    closer.join(timeout=5)
    assert not closer.is_alive()
    assert close_errors == []
    observed = saw_cancel.wait(timeout=5)
    abort.set()  # unblock the stage on failure so the detached worker cannot leak into later tests
    assert observed, "the in-flight native stage never observed cancellation"

    at_close = len(started)
    assert at_close < 50, "the test must actually close mid-stream"
    assert len(started) == at_close, (
        f"the native runtime kept feeding the stage after close: {at_close} -> {len(started)}"
    )

    # The parse semaphore must be released on close (a fresh stream still works).
    again = list(
        producer.iter_document_batches(f"{pdf_dir}/doc0.pdf", cache_dir=tmp_path / "cache2")
    )
    assert sum(b.num_rows for b in again) >= 1


def test_file_size_guard_skips_oversized(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resource rails: a file over the size cap is skipped before it enters the pipeline."""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    monkeypatch.setattr(producer, "_max_file_bytes", lambda: 10)
    _make_pdfs(tmp_path / "pdfs", 1)

    with pytest.warns(RuntimeWarning, match="raise CHOWDER_MAX_FILE_MB"):
        batches = list(
            producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir)
        )
    assert batches == []
    assert sum(calls.values()) == 0, "oversized file must be skipped before parsing"


def test_stale_schema_cache_entry_dropped_and_reparsed(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache entry written under an older PAGE_SCHEMA (e.g. before the
    ``pages_total`` column) must be treated as a miss — dropped and re-parsed
    — not crash the projection mid-replay."""
    import hashlib

    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    paths = _make_pdfs(tmp_path / "pdfs", 1)
    digest = hashlib.sha256(paths[0].read_bytes()).hexdigest()

    # Inject incompatible document payload bytes as raw IPC; cache.write can also accept
    # an explicit schema, so an old-schema payload does not require an older Chowder writer.
    old_schema = pa.schema([("source", pa.string()), ("page_number", pa.int32())])
    stale = pa.RecordBatch.from_pylist([{"source": "x", "page_number": 1}], schema=old_schema)
    path = producer._cache._cache_path(digest, cache_dir=cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pa.ipc.new_stream(path, old_schema) as writer:
        writer.write_batch(stale)

    tbl = _read_all(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    assert sum(calls.values()) == 1, "stale-schema entry must fall through to a real parse"
    assert [m["cached"] for m in tbl["metadata"]] == [False]


def _shard_env(unit, shard: int, offset: int, *pages, incomplete: bool = False):
    """One shard envelope with the TYPED shard identity fields the producer
    consumes (``source_unit_id`` / ``shard_index``) — ``doc_id`` is the
    reducer's internal fence key and deliberately opaque here."""
    return f.envelope(*pages, incomplete=incomplete).replace(
        doc_id=f"{unit.unit_id}-fence-{shard}",
        page_offset=offset,
        pages_total=4,
        source_unit_id=unit.unit_id,
        shard_index=shard,
    )


def _sharded_stub(monkeypatch: pytest.MonkeyPatch, calls: dict[str, int]) -> None:
    """Stub pipeline emitting TWO complete shard envelopes per unit, the
    LATER shard first — proving spool assembly is completion-order-agnostic
    and the merged cache entry comes out in page order."""

    def _sharded(units, **_kw):
        for unit in units:
            calls[unit.unit_id] = calls.get(unit.unit_id, 0) + 1
            for shard, offset in ((1, 2), (0, 0)):
                env = _shard_env(unit, shard, offset, f.fast_page(), f.fast_page())
                yield WorkUnit(payload=env, parent_id=env.doc_id)
            # Match reducer retirement before requesting another W=1 source.
            del unit

    monkeypatch.setattr(producer, "_run_documents", _sharded)


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize(
    "cancellation", [KeyboardInterrupt, chowder.QueryCancelledError, SystemExit]
)
def test_cache_publication_preserves_cancellation(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch, sharded, cancellation
) -> None:
    if sharded:
        _sharded_stub(monkeypatch, {})
    else:
        _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), {})
    _make_pdfs(tmp_path / "pdfs", 1)
    spools = []
    mkstemp = tempfile.mkstemp

    def temporary_part(**kwargs):
        fd, path = mkstemp(**kwargs)
        spools.append(Path(path))
        return fd, path

    def interrupted(*args, **kwargs):
        raise cancellation("publication interrupted")

    monkeypatch.setattr(producer.tempfile, "mkstemp", temporary_part)
    monkeypatch.setattr(producer._cache, "write", interrupted)
    with pytest.raises(cancellation, match="publication interrupted"):
        list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    assert all(not path.exists() for path in spools)


@pytest.mark.parametrize(
    "cancellation", [KeyboardInterrupt, chowder.QueryCancelledError, SystemExit]
)
def test_cache_replay_preserves_cancellation_and_closes_reader(monkeypatch, cancellation):
    closed = []

    class Reader:
        def __iter__(self):
            raise cancellation("replay interrupted")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(producer._cache, "open_reader", lambda *a, **k: Reader())
    with pytest.raises(cancellation, match="replay interrupted"):
        producer._replay_cached_doc("digest", source="source", proj=["content"], cache_dir=None)
    assert closed == [True]


@pytest.mark.parametrize(
    "cancellation", [KeyboardInterrupt, chowder.QueryCancelledError, SystemExit]
)
def test_shard_spool_cancellation_removes_unregistered_temporary_file(
    tmp_path, monkeypatch, cancellation
):
    mkstemp = tempfile.mkstemp

    def temporary_part(**kwargs):
        return mkstemp(dir=tmp_path, **kwargs)

    def interrupted(*args, **kwargs):
        raise cancellation("spool interrupted")

    monkeypatch.setattr(producer.tempfile, "mkstemp", temporary_part)
    monkeypatch.setattr(producer.ipc, "new_stream", interrupted)
    spool = producer._ShardSpool(cache_dir=tmp_path / "cache")
    envelope = f.envelope(f.fast_page()).replace(pages_total=1)
    try:
        with pytest.raises(cancellation, match="spool interrupted"):
            spool.add("digest", "source", envelope, [object()])
    finally:
        spool.close()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("outcome", ["complete", "incomplete", "render_failure"])
def test_server_document_compute_never_reads_or_publishes_result_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sharded: bool, outcome: str
) -> None:
    from chowder.engine._flight import ChowderFlightServer

    if outcome == "incomplete":
        make_envelope = f.envelope

        def incomplete(*args: Any, **kwargs: Any) -> Any:
            return make_envelope(*args, **{**kwargs, "incomplete": True})

        monkeypatch.setattr(f, "envelope", incomplete)
    elif outcome == "render_failure":

        def fail_render(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("synthetic render failure")

        monkeypatch.setattr(producer, "_full_batches", fail_render)

    calls: dict[str, int] = {}
    if sharded:
        _sharded_stub(monkeypatch, calls)
    else:
        _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("server touched client-owned result cache")

    for name in ("uri_index_get", "uri_index_put", "sha256_of_bytes", "open_reader", "write"):
        monkeypatch.setattr(producer._cache, name, forbidden)
    monkeypatch.setattr(producer, "_ShardSpool", forbidden)
    # Exercise real reference-server dispatch without opening a socket or loading models.
    server = object.__new__(ChowderFlightServer)
    server._reader_config = ReaderConfig(source_concurrency=1)
    monkeypatch.setenv("CHOWDER_CACHE_DIR", str(tmp_path / "server-cache"))
    server._onnx_runtime = None
    for _ in range(2):
        from chowder.arrow._producer.shared import SourceDone

        items = list(
            server._parse_pages(
                "document",
                iter([("test.pdf", b"synthetic pdf")]),
                columns=None,
                limit=None,
            )
        )
        batches = [item for item in items if not isinstance(item, SourceDone)]
        expected_rows = 0 if sharded and outcome == "render_failure" else (4 if sharded else 1)
        assert sum(batch.num_rows for batch in batches) == expected_rows
        # The served stream confirms each document it finished, after its last page.
        if expected_rows:
            assert items[-1] == SourceDone("test.pdf")
    assert sum(calls.values()) == 2
    assert not (tmp_path / "server-cache").exists()


def test_demanded_sources_are_received_concurrently_up_to_the_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every admitted slot receives its own demanded source: the window's first sources are
    all in flight at once (a serial receive would never fill the barrier), and never more."""
    from chowder.arrow._producer.shared import BlobSource, DemandedSource

    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), {})
    window, total = 3, 7
    barrier = threading.Barrier(window, timeout=5)
    lock = threading.Lock()
    received = waiting = peak = 0
    ended = False

    def receive() -> BlobSource | None:
        nonlocal received, waiting, peak, ended
        with lock:
            if received == total:
                ended = True
                return None
            received += 1
            index, waiting = received, waiting + 1
            peak = max(peak, waiting)
        try:
            if index <= window:
                barrier.wait()  # the window's sources arrive together
            return BlobSource.eager(f"{index}.pdf", b"pdf")
        finally:
            with lock:
                waiting -= 1

    def sources():
        while not ended:
            yield DemandedSource(receive)

    batches = list(
        producer.iter_document_batches_from_blobs(
            sources(),
            _cache_results=False,
            _reader_config=ReaderConfig(source_concurrency=window),
        )
    )
    assert sorted(name for b in batches for name in b.column("source").to_pylist()) == sorted(
        f"{index}.pdf" for index in range(1, total + 1)
    )
    assert peak == window


def test_interleaved_shards_confirm_each_document_after_its_last_shard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The driver reports a shard per envelope, and shards of different documents interleave:
    this complete unfiltered fixture retires a source after all its pages are handed out.
    A SourceDone event alone does not promise full original-page coverage for limited/selected
    scans."""
    from chowder.arrow._producer.shared import SourceDone

    def _interleaved(units, **_kw):
        first, second = next(units), next(units)
        for unit, shard, offset in ((first, 1, 2), (second, 1, 2), (first, 0, 0), (second, 0, 0)):
            env = _shard_env(unit, shard, offset, f.fast_page(), f.fast_page())
            yield WorkUnit(payload=env, parent_id=env.doc_id)
        del first, second

    monkeypatch.setattr(producer, "_run_documents", _interleaved)
    items = list(
        producer.iter_document_batches_from_blobs(
            iter([("a.pdf", b"a"), ("b.pdf", b"b")]),
            _cache_results=False,
            _reader_config=ReaderConfig(source_concurrency=2),
            _source_done=True,
        )
    )
    seen: dict[str, int] = {}
    confirmed = []
    for item in items:
        if isinstance(item, SourceDone):
            assert seen[item.source] == 4, "confirmed before its last shard"
            confirmed.append(item.source)
        else:
            for source in item.column("source").to_pylist():
                assert source not in confirmed, "pages after the confirmation"
                seen[source] = seen.get(source, 0) + 1
    assert sorted(confirmed) == ["a.pdf", "b.pdf"]


def test_multishard_doc_emits_global_pages_and_caches_in_page_order(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shard envelopes emit rows with GLOBAL page numbers + the doc-total
    manifest column, map back to their source file, and the doc IS cached:
    shards spool to disk and merge into one ordinary page-ordered entry, so
    the second pass replays from cache without re-parsing."""
    calls: dict[str, int] = {}
    _sharded_stub(monkeypatch, calls)
    paths = _make_pdfs(tmp_path / "pdfs", 1)

    tbl = _read_all(producer.iter_document_batches(str(paths[0]), cache_dir=cache_dir))
    assert sorted(tbl["page_number"]) == [1, 2, 3, 4]
    assert tbl["page_count"] == [4, 4, 4, 4]
    assert set(tbl["source"]) == {str(paths[0])}
    assert sum(calls.values()) == 1

    again = _read_all(producer.iter_document_batches(str(paths[0]), cache_dir=cache_dir))
    assert sum(calls.values()) == 1, "second pass must replay the merged cache entry"
    assert all(m["cached"] is True for m in again["metadata"])
    assert again["page_number"] == [1, 2, 3, 4], (
        "merged entry must be page-ordered (shards completed 1,0)"
    )


def _record_spool_paths(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    made: list[str] = []
    real_mkstemp = tempfile.mkstemp

    def recording(*args, **kwargs):  # type: ignore[no-untyped-def]
        fd, path = real_mkstemp(*args, **kwargs)
        if "chowder-shard-spool-" in path:
            made.append(path)
        return fd, path

    monkeypatch.setattr(producer.tempfile, "mkstemp", recording)
    return made


def test_failed_shard_spool_write_removes_unregistered_temp_file(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made = _record_spool_paths(monkeypatch)
    unit = WorkUnit(payload=b"pdf", parent_id="doc")
    envelope = _shard_env(unit, 0, 0, f.fast_page())
    batches = list(producer._full_batches(envelope, source="doc.pdf", max_batch_rows=64))

    def fail_writer(*args: Any, **kwargs: Any) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(producer.ipc, "new_stream", fail_writer)
    spool = producer._ShardSpool(cache_dir=cache_dir)
    try:
        spool.add("digest", "doc.pdf", envelope, batches)
        assert len(made) == 1
        assert not Path(made[0]).exists()
        # A failed shard must also prevent later siblings from publishing this document.
        spool.add("digest", "doc.pdf", envelope, batches)
        assert len(made) == 1
        assert not spool._parts
    finally:
        spool.close()


def test_truncated_sharded_doc_not_cached_and_spool_cleaned(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An incomplete shard poisons the doc: no cache entry (the doc can never
    be complete this stream), the complete sibling shard's spool file is
    deleted, and the next pass re-parses."""
    calls: dict[str, int] = {}

    def _half_truncated(units, **_kw):
        for unit in units:
            calls[unit.unit_id] = calls.get(unit.unit_id, 0) + 1
            good = _shard_env(unit, 0, 0, f.fast_page(), f.fast_page())
            bad = _shard_env(unit, 1, 2, f.fast_page(), incomplete=True)
            yield WorkUnit(payload=good, parent_id=good.doc_id)
            yield WorkUnit(payload=bad, parent_id=bad.doc_id)

    monkeypatch.setattr(producer, "_run_documents", _half_truncated)
    made = _record_spool_paths(monkeypatch)
    paths = _make_pdfs(tmp_path / "pdfs", 1)

    list(producer.iter_document_batches(str(paths[0]), cache_dir=cache_dir))
    list(producer.iter_document_batches(str(paths[0]), cache_dir=cache_dir))
    assert sum(calls.values()) == 2, "poisoned doc must not be cached → re-parsed"
    assert made, "the complete shard must have been spooled"
    assert not any(os.path.exists(p) for p in made), "poisoning must delete spool files"


def test_spool_cleaned_on_early_stream_close(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing the stream mid-doc (LIMIT / disconnect) deletes any unmerged
    spool parts — an abandoned multi-shard doc leaks nothing."""

    def _one_shard_then_more(units, **_kw):
        for unit in units:
            env = _shard_env(unit, 0, 0, f.fast_page(), f.fast_page())  # shard 1 never arrives
            yield WorkUnit(payload=env, parent_id=env.doc_id)

    monkeypatch.setattr(producer, "_run_documents", _one_shard_then_more)
    made = _record_spool_paths(monkeypatch)
    paths = _make_pdfs(tmp_path / "pdfs", 1)

    gen = producer.iter_document_batches(str(paths[0]), cache_dir=cache_dir)
    assert next(gen).num_rows >= 1
    gen.close()

    assert made, "the shard must have been spooled before the close"
    assert not any(os.path.exists(p) for p in made), "close() must delete unmerged spool parts"
    assert (
        producer._cache.open_reader(producer._cache.sha256_of_file(paths[0]), cache_dir=cache_dir)
        is None
    ), "an unfinished doc must not appear in the cache"


def _read_all(batches) -> dict[str, list]:
    import pyarrow as pa

    batch_list = list(batches)
    tbl = pa.Table.from_batches(batch_list)
    return tbl.to_pydict()


def test_fetch_zero_yields_nothing_and_never_parses(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 3)

    out = list(
        producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir, limit=0)
    )
    assert out == []
    assert sum(calls.values()) == 0


def test_fetch_satisfied_by_cache_skips_parse_and_further_probes(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A quota fully served by the first cached doc must not re-parse anything
    — and must not even hash/probe the files after it."""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page(), f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 2)

    list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    assert sum(calls.values()) == 2

    hashed: list[Path] = []
    orig_hash = producer._cache.sha256_of_file
    monkeypatch.setattr(
        producer._cache, "sha256_of_file", lambda p: (hashed.append(p), orig_hash(p))[1]
    )
    rows = sum(
        b.num_rows
        for b in producer.iter_document_batches(
            f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir, limit=2
        )
    )
    assert rows == 2
    assert sum(calls.values()) == 2, "quota served from cache must not start the parse"
    assert len(hashed) == 1, "files past the satisfied quota must not even be probed"


def test_limit_budget_carries_remaining_after_cache_hits(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """limit=5 with 2 rows already served from cache primes the parse units
    with ONE shared RowBudget of 3 — and without limit, units carry none."""
    from chowder.pipeline import RowBudget

    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page(), f.fast_page()), calls)
    paths = _make_pdfs(tmp_path / "pdfs", 3)
    list(producer.iter_document_batches(str(paths[0]), cache_dir=cache_dir))  # warm file 0 only

    budgets: list[object] = []

    def _recording(units, **_kw):
        for unit in units:
            budgets.append(unit.metadata.get(producer.ROW_BUDGET_KEY))
            # incomplete=True keeps these parses OUT of the cache, so the
            # second run below still sees the same two misses.
            env = f.envelope(f.fast_page(), f.fast_page(), incomplete=True).replace(
                doc_id=unit.unit_id
            )
            yield WorkUnit(payload=env, parent_id=unit.unit_id)

    monkeypatch.setattr(producer, "_run_documents", _recording)

    list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir, limit=5))
    assert len(budgets) == 2
    assert isinstance(budgets[0], RowBudget)
    assert budgets[0] is budgets[1], "one budget per stream, shared by every unit"
    assert budgets[0].remaining == 3  # 5 minus the 2 cache-served rows

    budgets.clear()
    list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
    assert budgets and all(b is None for b in budgets), "no fetch → no budget on units"


def test_feeder_stops_reading_files_once_budget_exhausted(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once the budget is spent (here by a claiming consumer standing in for
    DecomposeStage), the feeder must stop reading further files entirely."""

    fed: list[str] = []

    def _claiming(units, **_kw):
        for unit in units:
            fed.append(unit.unit_id)
            unit.metadata[producer.ROW_BUDGET_KEY].take(1)
            env = f.envelope(f.fast_page()).replace(doc_id=unit.unit_id)
            yield WorkUnit(payload=env, parent_id=unit.unit_id)

    monkeypatch.setattr(producer, "_run_documents", _claiming)
    _make_pdfs(tmp_path / "pdfs", 5)

    rows = sum(
        b.num_rows
        for b in producer.iter_document_batches(
            f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir, limit=1
        )
    )
    assert rows == 1
    assert len(fed) == 1, f"feeder kept reading past an exhausted budget ({len(fed)} files fed)"


def test_feeder_does_not_even_read_the_next_file_once_budget_exhausted(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The budget check must gate the READ, not merely the emission.

    The test above counts units the consumer RECEIVED, so it passes just as well on a feeder that
    reads file 2's bytes and only then notices the quota is spent — which is precisely the work a
    pushed-down LIMIT exists to avoid. In this cache-enabled nonmetadata fixture, hashing observes
    successful
    content reads, so its count distinguishes the two; other paths can read without hashing."""
    hashed: list[int] = []
    orig = producer._cache.sha256_of_bytes
    monkeypatch.setattr(
        producer._cache, "sha256_of_bytes", lambda b: (hashed.append(len(b)), orig(b))[1]
    )

    def _claiming(units: Any, **_kw: object) -> Iterator[Any]:
        for unit in units:
            unit.metadata[producer.ROW_BUDGET_KEY].take(1)
            env = f.envelope(f.fast_page()).replace(doc_id=unit.unit_id)
            yield WorkUnit(payload=env, parent_id=unit.unit_id)

    monkeypatch.setattr(producer, "_run_documents", _claiming)
    _make_pdfs(tmp_path / "pdfs", 5)

    rows = sum(
        b.num_rows
        for b in producer.iter_document_batches(
            f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir, limit=1
        )
    )

    assert rows == 1
    assert len(hashed) == 1, f"feeder read {len(hashed)} files past an exhausted budget"


@pytest.mark.parametrize("source_local", [False, True])
def test_local_document_acquisition_observes_native_stop_without_hashing_partial_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_local: bool
) -> None:
    from chowder._cancel import (
        QueryCancelledError,
        QueryCancelToken,
        bind_cancel_token,
        reset_cancel_token,
    )
    from chowder._native import ParseUnitFeed, _SourceStopToken

    path = _make_pdfs(tmp_path / "pdfs", 1)[0]
    query = QueryCancelToken()
    stop = _SourceStopToken(query) if source_local else query
    hashed = []
    original_hash = producer._cache.sha256_of_bytes
    monkeypatch.setattr(
        producer._cache, "sha256_of_bytes", lambda b: (hashed.append(len(b)), original_hash(b))[1]
    )

    def cancel_after_stat(*_args):
        if source_local:
            stop.set()
        else:
            stop.cancel()
        return False

    with monkeypatch.context() as patch:
        patch.setattr(shared_producer, "_skip_oversize", cancel_after_stat)
        binding = bind_cancel_token(stop)
        try:
            feed = ParseUnitFeed([str(path)], {}, None, None, 1024)
            with pytest.raises(QueryCancelledError):
                next(feed)
        finally:
            reset_cancel_token(binding)
    assert not hashed, "a cancelled source must not reach hashing or publication"
    assert query.is_set() is (not source_local)
    # The stop belongs to this execution, not the reusable source pathname.
    recovered = next(ParseUnitFeed([str(path)], {}, None, None, 1024))
    assert recovered.payload == path.read_bytes()
    assert hashed == [path.stat().st_size]


def test_blobs_full_consume_parses_every_doc(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page(), f.fast_page()), calls)
    blobs = [(f"doc{i}.pdf", f"%PDF-1.4\nc-{i}\n".encode()) for i in range(3)]

    batches = list(producer.iter_document_batches_from_blobs(iter(blobs), cache_dir=cache_dir))
    assert sum(b.num_rows for b in batches) == 6
    assert sum(calls.values()) == 3


def test_blobs_slow_consumer_still_receives_terminal_sentinel(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the worker's terminal sentinel must ride the same
    backpressure-aware path (``_emit``) as data. Previously it was a one-shot
    ``put(done, timeout=1.0)``: with the out-queue full and a consumer slower
    than 1 s — the normal case, where each batch feeds downstream inference —
    the put timed out, the sentinel was silently dropped, and the consumer
    blocked on ``get()`` forever (the worker had already exited, so nothing
    closed the stream). A 1-slot queue makes it full right when the worker
    posts the sentinel; a deliberate stall past the old timeout reproduces the
    drop. The stream must still terminate with every row."""
    monkeypatch.setattr(shared_producer, "_BLOB_OUT_QUEUE_MAX", 1)
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    blobs = [(f"doc{i}.pdf", f"%PDF-1.4\nc-{i}\n".encode()) for i in range(2)]

    rows: list[int] = []
    finished = threading.Event()

    def _consume() -> None:
        gen = producer.iter_document_batches_from_blobs(iter(blobs), cache_dir=cache_dir)
        rows.append(next(gen).num_rows)  # pull one → worker refills the slot + posts sentinel
        time.sleep(1.3)  # stall past the old 1.0 s sentinel-put timeout (would drop it)
        rows.extend(b.num_rows for b in gen)
        finished.set()

    threading.Thread(target=_consume, name="slow-blob-consumer", daemon=True).start()
    assert finished.wait(timeout=8.0), "stream wedged: terminal sentinel dropped under backpressure"
    assert sum(rows) == 2


def test_blobs_source_column_carries_client_filename(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shipped filename (a client-side path / URL) flows to PAGE_SCHEMA.source —
    the server has no path of its own under the blob source."""
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), {})
    batches = list(
        producer.iter_document_batches_from_blobs(
            [("s3://bucket/report.pdf", b"%PDF-1.4\nx\n")],
            columns=["source", "content"],
            cache_dir=cache_dir,
        )
    )
    assert batches[0].column("source")[0].as_py() == "s3://bucket/report.pdf"


def test_blobs_cache_hit_replays_without_reparse(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Content-addressed by the received bytes: identical bytes hit the cache (no
    re-parse) and replay flagged cached=True — the digest matches an on-disk read,
    so a hit survives the client→server move."""
    import pyarrow as pa

    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    payload = b"%PDF-1.4\ncached-doc\n"

    list(producer.iter_document_batches_from_blobs([("d.pdf", payload)], cache_dir=cache_dir))
    assert sum(calls.values()) == 1
    calls.clear()

    tbl = pa.Table.from_batches(
        list(producer.iter_document_batches_from_blobs([("d.pdf", payload)], cache_dir=cache_dir))
    )
    assert sum(calls.values()) == 0, "identical bytes must hit the cache, not re-parse"
    assert all(m["cached"] is True for m in tbl["metadata"].to_pylist()), "rows must be cached=True"


def test_blobs_projection_limits_columns(cache_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chowder.pdf import _pdfium

    monkeypatch.setattr(_pdfium, "page_count", lambda data: 1)
    batches = list(
        producer.iter_document_batches_from_blobs(
            [("d.pdf", b"%PDF-1.4\nx\n")], columns=["source", "page_number"], cache_dir=cache_dir
        )
    )
    assert batches[0].schema.names == ["source", "page_number"]


def test_blobs_fatal_feed_error_propagates(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FATAL feed error — the source can't be read (e.g. the remote object store can't
    authenticate) — surfaces to the consumer, not swallowed into a silently-empty stream.
    (Regression: the worker logged + dropped it, so the caller saw zero rows + a baffling error.)"""
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), {})

    def _boom() -> bytes:
        raise RuntimeError("object-store: no credentials")

    blob = shared_producer.BlobSource("s3://b/x.pdf", read=_boom)
    with pytest.raises(RuntimeError, match="no credentials"):
        list(producer.iter_document_batches_from_blobs([blob], cache_dir=cache_dir))


def test_blobs_limit_early_exit_is_not_reported_as_error(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A LIMIT early-exit (consumer closes the iterator) unwinds via GeneratorExit and must NOT be
    re-raised as a worker error — only a genuine fatal feed/parse error is."""
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), {})
    blobs = [(f"doc{i}.pdf", f"%PDF-1.4\n{i}\n".encode()) for i in range(5)]

    gen = producer.iter_document_batches_from_blobs(iter(blobs), cache_dir=cache_dir)
    assert next(gen).num_rows == 1
    gen.close()  # LIMIT-style early exit — must not raise


def test_blobs_oversized_skipped(cache_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    monkeypatch.setattr(producer, "_max_file_bytes", lambda: 10)
    with pytest.warns(RuntimeWarning, match="raise CHOWDER_MAX_FILE_MB"):
        batches = list(
            producer.iter_document_batches_from_blobs(
                [("big.pdf", b"x" * 100)], cache_dir=cache_dir
            )
        )
    assert batches == []
    assert sum(calls.values()) == 0, "oversized blob must be skipped before parsing"


def test_blobs_uri_cache_skips_read_on_version_hit(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A versioned ``BlobSource`` whose ``(name, version)`` was already parsed replays from the
    content cache WITHOUT calling ``read`` — the GET-skip. The first run reads + parses + records
    the index; the second reads nothing."""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    payload = b"%PDF-1.4\nversioned\n"
    reads = {"n": 0}

    def _read() -> bytes:
        reads["n"] += 1
        return payload

    def blob() -> shared_producer.BlobSource:  # a fresh source each run (read is one-shot per run)
        return shared_producer.BlobSource("s3://b/x.pdf", read=_read, version="etag-1")

    list(producer.iter_document_batches_from_blobs([blob()], cache_dir=cache_dir))
    assert reads["n"] == 1 and sum(calls.values()) == 1

    calls.clear()
    out = list(producer.iter_document_batches_from_blobs([blob()], cache_dir=cache_dir))
    assert reads["n"] == 1, "an unchanged (name, version) must skip read() — no GET"
    assert sum(calls.values()) == 0, "and skip the parse (replay from cache)"
    assert sum(b.num_rows for b in out) == 1


def test_blobs_uri_cache_refetches_on_version_change(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed object (new ``version``) is a URI-cache miss → ``read`` is called again and the new
    content parsed. The version is a change token: a new etag ⇒ a new key ⇒ a re-fetch."""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    reads: list[str] = []

    def source(version: str, data: bytes) -> shared_producer.BlobSource:
        def _read() -> bytes:
            reads.append(version)
            return data

        return shared_producer.BlobSource("s3://b/x.pdf", read=_read, version=version)

    list(
        producer.iter_document_batches_from_blobs(
            [source("etag-1", b"%PDF\nA\n")], cache_dir=cache_dir
        )
    )
    list(
        producer.iter_document_batches_from_blobs(
            [source("etag-2", b"%PDF\nB\n")], cache_dir=cache_dir
        )
    )
    assert reads == ["etag-1", "etag-2"], "a new version must re-fetch, not replay the old content"
    assert sum(calls.values()) == 2


def _recording_progress():
    from chowder._progress import ProgressReporter

    class Recorder:
        def __init__(self) -> None:
            self.events: list[Any] = []

        def emit(self, event: Any) -> None:
            self.events.append(event)

        def close(self) -> None:
            return

    recorder = Recorder()
    reporter = ProgressReporter(mode="off")
    reporter._renderer = recorder  # type: ignore[assignment]
    return reporter, recorder.events


def test_progress_one_event_per_parsed_document(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh (all-miss) parse reports one ``parse`` event per document, with ``total`` = the
    glob's file count and the unit ``"doc"`` — counted as docs complete, not pre-walked."""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 4)
    reporter, events = _recording_progress()

    list(
        producer.iter_document_batches(
            f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir, progress=reporter
        )
    )
    reporter.close()

    parse = [e for e in events if e.kind == "parse" and e.event == "updated"]
    assert len(parse) == 4, "one progress event per document"
    assert parse[-1].completed == 4
    assert parse[-1].total == 4, "total is the glob's file count"
    assert all(e.unit == "document" for e in parse)


def test_progress_blob_source_counts_up_no_total(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The blob (remote) doc-source reports one Parse event per document — a COUNT-UP with
    ``total=None``: the blob stream is lazy and never pre-walked for a count, unlike the glob path
    (which knows the file count). This is the parse bar for hf:// / s3:// / … remote sources."""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    blobs = [(f"doc{i}.pdf", f"%PDF-1.4\nc-{i}\n".encode()) for i in range(3)]
    reporter, events = _recording_progress()

    list(
        producer.iter_document_batches_from_blobs(
            iter(blobs), cache_dir=cache_dir, progress=reporter
        )
    )
    reporter.close()

    parse = [e for e in events if e.kind == "parse" and e.event == "updated"]
    assert len(parse) == 3, "one progress event per document"
    assert parse[-1].completed == 3
    assert all(e.total is None for e in parse), "lazy blob stream → count-up, no pre-walked total"
    assert all(e.unit == "document" for e in parse)


def test_progress_counts_cache_hits(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 3)
    list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))

    reporter, events = _recording_progress()
    list(
        producer.iter_document_batches(
            f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir, progress=reporter
        )
    )
    reporter.close()

    parse = [e for e in events if e.kind == "parse" and e.event == "updated"]
    assert len(parse) == 3 and parse[-1].completed == 3
    assert sum(calls.values()) == 3, "second run hit the cache (no reparse), yet progress fired"


def test_progress_under_limit_stays_doc_grained(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pushed-down LIMIT does NOT change the unit: the bar stays DOC-grained, ``total`` = the glob
    file count (free, no look-ahead) — the LIMIT short-circuits the work, it doesn't re-denominate
    the bar. (The exact doc count where it stops is budget-driven; asserted in the fetch tests.)"""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    _make_pdfs(tmp_path / "pdfs", 5)
    reporter, events = _recording_progress()

    list(
        producer.iter_document_batches(
            f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir, limit=3, progress=reporter
        )
    )
    reporter.close()

    parse = [e for e in events if e.kind == "parse" and e.event == "updated"]
    assert parse, "documents are reported"
    assert all(e.unit == "document" and e.total == 5 for e in parse), "doc-grained, total = files"
    assert 1 <= parse[-1].completed <= 5, "never counts more than the files that exist"


def test_progress_boundary_doc_ticks_when_limit_consumer_closes_early(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reported bug: ``SELECT * … LIMIT k`` where the FIRST doc alone fills the k-page budget.
    The SQL LIMIT operator closes the generator after k rows (``GeneratorExit``), which fired BEFORE
    the old per-doc tick (placed after the yields) — so the lone boundary doc never advanced and the
    bar sat at ``0/<file count>``. The tick now fires when the doc finishes PARSING (before the
    yields), so the boundary doc counts (``1/N``) even when the consumer closes mid-document."""
    calls: dict[str, int] = {}
    # The first doc is long (10 pages) — one doc alone fills the budget (the 45-page-first-doc).
    _stub_pipeline(
        monkeypatch,
        lambda: f.envelope(*[f.fast_page() for _ in range(10)], incomplete=True),
        calls,
    )
    _make_pdfs(tmp_path / "pdfs", 3)
    reporter, events = _recording_progress()

    # max_batch_rows=1 → one page per batch, so the consumer can stop mid-doc like the SQL LIMIT.
    gen = producer.iter_document_batches(
        f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir, limit=4, max_batch_rows=1, progress=reporter
    )
    rows = 0
    for batch in gen:
        rows += batch.num_rows
        if rows >= 4:
            break  # the LIMIT operator's behavior: take the quota, then close
    gen.close()  # GeneratorExit — the old after-yields per-doc tick was skipped here
    reporter.close()

    parse = [e for e in events if e.kind == "parse" and e.event == "updated"]
    assert parse, "the boundary doc must tick (regression: it showed 0/N and never moved)"
    assert parse[0].unit == "document" and parse[0].total == 3, "still doc-grained, total = files"
    assert parse[-1].completed == 1, "the one parsed (boundary) document is counted"


def test_parse_tick_dedups_repeat_sources_but_sums_their_pages() -> None:
    """The per-document tick is DEDUPED by ``source``, because it is really per-ENVELOPE.

    ``DrivePipeline`` fires ``on_doc`` once per shard envelope, so a document over
    ``CHOWDER_SHARD_PAGES`` calls this tick several times with the same ``source``. Only the first
    may advance the DOCUMENT counter (a sharded doc otherwise reported ``3/1``), while ``pages``
    accumulates from every shard. Shards complete out of order and interleave with other documents,
    so the repeats are not adjacent — this test interleaves them for exactly that reason. The
    end-to-end guard over a really-sharded PDF is
    ``tests/engine/test_engine_df.py::test_sharded_doc_counts_once_in_progress``."""
    reporter, events = _recording_progress()
    tick = producer._parse_progress(reporter, total=2)

    tick("big.pdf", 4)
    tick("other.pdf", 3)
    tick("big.pdf", 4)
    tick("big.pdf", 2)
    reporter.close()

    parse = [e for e in events if e.kind == "parse"]
    assert parse[-1].completed == 2, "two distinct sources — not one tick per shard envelope"
    assert parse[-1].metrics["pages"] == 13, "pages must sum over EVERY shard (4+3+4+2)"
    assert parse[-1].metrics["parsed_documents"] == 2
    assert parse[-1].total == 2


def test_parse_tick_attributes_cached_and_metadata_documents_once() -> None:
    """The per-document metrics are counted on FIRST sight too — a repeat source contributes its
    pages and nothing else, so the three document classes still partition the document count."""
    reporter, events = _recording_progress()
    tick = producer._parse_progress(reporter, total=3)

    tick("hit.pdf", 5, cached=True)
    tick("hit.pdf", 1, cached=True)  # a repeat must not double-count the cache hit
    tick("meta.pdf", 2, metadata_only=True)
    tick("fresh.pdf", 7)
    reporter.close()

    metrics = [e for e in events if e.kind == "parse"][-1].metrics
    assert metrics["cached_documents"] == 1
    assert metrics["metadata_documents"] == 1
    assert metrics["parsed_documents"] == 1
    assert metrics["pages"] == 15


def _sleeping_blobs(n: int, delay: float, live_peak: list[int]) -> list[Any]:
    """`n` BlobSources whose deferred ``read`` sleeps ``delay`` (mocking network latency) and
    records the peak reads running at once, so a test can prove the fetches overlapped."""
    lock = threading.Lock()
    state = {"live": 0}

    def _make(i: int):
        def _read() -> bytes:
            with lock:
                state["live"] += 1
                live_peak[0] = max(live_peak[0], state["live"])
            time.sleep(delay)
            with lock:
                state["live"] -= 1
            return f"%PDF-1.4\nblob-{i}\n".encode()

        return _read

    return [shared_producer.BlobSource(name=f"doc-{i}.pdf", read=_make(i)) for i in range(n)]


def test_blob_prefetch_fetches_concurrently(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bounded prefetch window fetches multiple blobs' bytes CONCURRENTLY, so a slow feed isn't
    serialized: with 8 blobs and window=4, the peak in-flight fetches reach the full window (a
    serial feed would peak at 1). We assert peak-in-flight DIRECTLY, not wall-clock — the
    concurrency is real, but the same work just takes longer on a loaded / CPU-starved CI runner, so
    a time bound would flake there while the peak stays robust."""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    n, window, delay = 8, 4, 0.1
    peak = [0]
    blobs = _sleeping_blobs(n, delay, peak)

    batches = list(
        producer.iter_document_batches_from_blobs(
            blobs, cache_dir=cache_dir, _reader_config=ReaderConfig(source_concurrency=window)
        )
    )

    assert len(batches) == n, "every document is produced"
    assert peak[0] == window, (
        f"expected {window} concurrent fetches, saw {peak[0]} (a serial feed peaks at 1)"
    )


def test_blob_prefetch_window_one_is_serial(
    cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`prefetch=1` keeps at most one fetch in flight (the opt-out / degenerate window)."""
    calls: dict[str, int] = {}
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), calls)
    peak = [0]
    blobs = _sleeping_blobs(4, 0.05, peak)

    list(
        producer.iter_document_batches_from_blobs(
            blobs, cache_dir=cache_dir, _reader_config=ReaderConfig(source_concurrency=1)
        )
    )
    assert peak[0] == 1, f"window=1 must not overlap fetches, saw {peak[0]}"


# Pin shared accumulator flush/quota arithmetic across frame, window and line producers.


def _collect_flusher(rows: int, *, max_batch_rows: int, limit: int | None) -> dict[str, Any]:
    """Drive `_quota_flusher` over `rows` single-row appends with a plain list buffer, recording
    what each boundary produced. Returns the flushed batch sizes, the row index `done` first fired
    at (or None), and the `remaining()` reading after every append."""
    buf: list[int] = []
    advanced: list[int] = []

    def _render() -> pa.RecordBatch:
        batch = pa.RecordBatch.from_arrays([pa.array(buf)], names=["v"])
        buf.clear()
        return batch

    note, flush, remaining = _quota_flusher(
        _render,
        lambda: len(buf),
        max_batch_rows=max_batch_rows,
        limit=limit,
        advance=advanced.append,
    )
    flushed: list[int] = []
    remainings: list[int | None] = []
    done_at: int | None = None
    for i in range(rows):
        buf.append(i)
        batch, done = note()
        remainings.append(remaining())
        if batch is not None:
            flushed.append(batch.num_rows)
        if done:
            done_at = i
            break
    else:
        tail = flush()
        if tail is not None:
            flushed.append(tail.num_rows)
    return {"flushed": flushed, "done_at": done_at, "advanced": advanced, "remaining": remainings}


def test_quota_flusher_flushes_at_max_batch_rows() -> None:
    """No fetch: batches flush every `max_batch_rows`, the trailing partial flushes on `flush()`,
    and `advance` sees each batch's row count. `remaining()` stays None (unbounded)."""
    r = _collect_flusher(7, max_batch_rows=3, limit=None)
    assert r["flushed"] == [3, 3, 1]
    assert r["done_at"] is None
    assert r["advanced"] == [3, 3, 1]
    assert all(x is None for x in r["remaining"])


def test_quota_flusher_stops_exactly_at_fetch() -> None:
    """A fetch quota SMALLER than a batch flushes exactly `fetch` rows and reports `done` at that
    row — the LIMIT boundary. `remaining()` counts down to 0 and never goes negative."""
    r = _collect_flusher(100, max_batch_rows=32, limit=5)
    assert sum(r["flushed"]) == 5
    assert r["done_at"] == 4  # 0-indexed: the 5th appended row
    assert r["remaining"] == [4, 3, 2, 1, 0]


def test_quota_flusher_fetch_on_batch_boundary() -> None:
    """A fetch landing exactly on a `max_batch_rows` multiple flushes full batches and is done at
    the quota — no phantom trailing empty batch, no over-serve."""
    r = _collect_flusher(100, max_batch_rows=4, limit=8)
    assert r["flushed"] == [4, 4]
    assert r["done_at"] == 7
    assert sum(r["flushed"]) == 8


def test_quota_flusher_fewer_rows_than_fetch() -> None:
    """Fewer rows available than the quota: everything flushes (via the trailing `flush()`), never
    `done`, `remaining()` bottoms out above 0."""
    r = _collect_flusher(3, max_batch_rows=32, limit=10)
    assert sum(r["flushed"]) == 3
    assert r["done_at"] is None
    assert r["remaining"] == [9, 8, 7]


def test_zero_column_batch_preserves_row_count() -> None:
    batch = shared_producer._zero_column_batch(["a", "b", "c"])
    assert batch.num_rows == 3
    assert batch.num_columns == 0


# Use watchdog consumers to test shared stream teardown: worker/listing errors
# must reach the caller without dropping completion or returning truncated success.

_WATCHDOG_S = 15.0


def _consume_with_watchdog(gen: Iterator[pa.RecordBatch]) -> tuple[str, int, BaseException | None]:
    """Drain ``gen`` on a daemon thread with a deadline. Returns (outcome, rows, error) where
    outcome is 'completed' | 'raised' | 'hung' — 'hung' means the consumer never finished: the
    exact wedge a dropped done-sentinel produces."""
    state: dict[str, Any] = {"rows": 0, "error": None, "finished": False}

    def _run() -> None:
        try:
            for batch in gen:
                state["rows"] += batch.num_rows
        except Exception as exc:
            state["error"] = exc
        state["finished"] = True

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(_WATCHDOG_S)
    if not state["finished"]:
        return "hung", state["rows"], None
    return ("raised" if state["error"] is not None else "completed"), state["rows"], state["error"]


def _one_row_batch(tag: int) -> pa.RecordBatch:
    return pa.RecordBatch.from_pydict({"x": [tag]})


def test_parallel_source_stream_per_source_error_raises_not_hangs() -> None:
    """A per_source exception under a CONCURRENT window (>1) raises to the consumer. Regression:
    the failing worker set the skeleton's consumer-owned ``stop``, which swallowed the error AND
    dropped the done sentinel — the consumer blocked forever in out_q.get()."""

    def per_source(src: int) -> Iterator[pa.RecordBatch]:
        if src == 1:
            raise RuntimeError("boom: transient object-store failure")
        yield _one_row_batch(src)

    outcome, _rows, error = _consume_with_watchdog(
        shared_producer._parallel_source_stream([0, 1, 2], per_source, window=4)
    )
    assert outcome != "hung", "consumer wedged — the done sentinel was dropped"
    assert outcome == "raised" and "boom" in str(error)


def test_parallel_source_stream_lister_error_raises_not_truncates() -> None:
    """An exception from the shared SOURCES iterator (the lister) raises to the consumer.
    Regression: the ``next()`` pull sat outside the worker's try — the thread died unhandled,
    siblings saw the broken generator as exhausted, and the query completed 'successfully' with
    silently-missing rows."""

    def sources() -> Iterator[int]:
        yield 0
        yield 2
        raise RuntimeError("boom: listing failed mid-page")

    def per_source(src: int) -> Iterator[pa.RecordBatch]:
        yield _one_row_batch(src)

    outcome, _rows, error = _consume_with_watchdog(
        shared_producer._parallel_source_stream(sources(), per_source, window=3)
    )
    assert outcome == "raised", f"lister failure must be loud, got {outcome!r}"
    assert "listing failed" in str(error)


def test_parallel_source_stream_serial_and_windowed_error_parity() -> None:
    """The serial (window<=1) and windowed paths surface the SAME per-source failure — they had
    opposite semantics (serial raised; windowed hung)."""

    def per_source(src: int) -> Iterator[pa.RecordBatch]:
        if src == 1:
            raise RuntimeError("boom")
        yield _one_row_batch(src)

    for window in (1, 4):
        outcome, _rows, error = _consume_with_watchdog(
            shared_producer._parallel_source_stream([0, 1, 2], per_source, window=window)
        )
        assert outcome == "raised" and "boom" in str(error), f"window={window}: {outcome!r}"


def test_parallel_source_stream_delivers_all_batches_across_workers() -> None:
    """Completeness: every source's batches arrive exactly once across the worker pool (unordered
    across sources is fine; loss or duplication is not)."""

    def per_source(src: int) -> Iterator[pa.RecordBatch]:
        yield _one_row_batch(src)

    outcome, rows, _error = _consume_with_watchdog(
        shared_producer._parallel_source_stream(list(range(7)), per_source, window=3)
    )
    assert outcome == "completed" and rows == 7


def test_parallel_source_stream_close_mid_stream_returns_promptly() -> None:
    """A LIMIT-style early close (consumer closes the generator after one batch) tears down the
    worker pool without raising and without wedging the closing thread."""

    def per_source(src: int) -> Iterator[pa.RecordBatch]:
        yield _one_row_batch(src)

    gen = shared_producer._parallel_source_stream(list(range(8)), per_source, window=2)
    state = {"closed": False}

    def _pull_and_close() -> None:
        assert next(gen).num_rows == 1
        gen.close()  # must not raise, must not hang
        state["closed"] = True

    t = threading.Thread(target=_pull_and_close, daemon=True)
    t.start()
    t.join(_WATCHDOG_S)
    assert state["closed"], "early close hung tearing down the worker pool"


def test_threaded_batch_stream_producer_set_stop_still_surfaces_error() -> None:
    """Defense-in-depth on the skeleton itself: even a producer that (buggily) sets the
    consumer-owned ``stop`` before raising cannot suppress its error or drop the done sentinel —
    delivery is keyed on consumer-close, not on ``stop``."""

    def produce(emit: Any, stop: threading.Event) -> None:
        emit(_one_row_batch(0))
        stop.set()  # the forbidden move the ownership contract guards against
        raise RuntimeError("boom after setting stop")

    outcome, _rows, error = _consume_with_watchdog(shared_producer._threaded_batch_stream(produce))
    assert outcome != "hung", "consumer wedged — sentinel delivery still keyed on stop"
    assert outcome == "raised" and "boom" in str(error)


def test_direct_parse_models_retain_the_current_progress_sink(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A direct scan graph must never retain an earlier query's dead progress sink."""
    built: list[object] = []

    def _fake_build(*, progress: object = None, onnx_runtime: object = None) -> object:
        del onnx_runtime
        built.append(progress)
        return "pipeline"

    monkeypatch.setattr(producer, "build_pdf_pipeline", _fake_build)
    monkeypatch.setattr(producer, "_default_pipeline", None)
    reporter = object()  # only its identity matters: does the build get to announce onto it?

    assert producer.get_pipeline(progress=reporter) == "pipeline"
    assert built == [reporter], "the cold build must be able to announce its loads"

    next_reporter = object()
    assert producer.get_pipeline(progress=next_reporter) == "pipeline"
    assert built == [reporter, next_reporter]


def test_whisper_load_is_hoisted_out_of_the_first_transcription(monkeypatch) -> None:
    """The load is announced only when it happens: a resident model is not re-announced, and the
    residency answer comes from the cache that owns it rather than a Python-side mirror."""
    from types import SimpleNamespace

    from chowder.runtime.artifact_reference import LocalArtifactReference
    from chowder.whisper.planning import WhisperOperation

    loaded: list[str] = []
    resident_plans: set[str] = set()

    def preload(path: str, plan: str) -> None:
        loaded.append(path)
        resident_plans.add(plan)

    whisper = media_transcript._Whisper(
        resident=lambda plan: plan in resident_plans,
        preload=preload,
    )
    reporter, events = recording_reporter()
    plan = SimpleNamespace(
        model_path="/models/ggml-base.en.bin",
        native_json="plan",
        resident=SimpleNamespace(fingerprint="resident"),
        artifact_reference=LocalArtifactReference.from_path("/models/ggml-base.en.bin"),
        operation=WhisperOperation.READ_AUDIO,
    )
    monkeypatch.setattr(media_transcript, "_local_whisper_plan", lambda current: current)

    assert media_transcript._preload_whisper(whisper, plan, reporter) == plan.native_json
    assert loaded == ["/models/ggml-base.en.bin"]
    assert model_loads(events) == [("Load ggml-base.en.bin", "read_audio")]

    media_transcript._preload_whisper(whisper, plan, reporter)
    assert loaded == ["/models/ggml-base.en.bin"], "a resident model must not reload"
    assert len(model_loads(events)) == 1, "a resident model must not announce"


@pytest.mark.parametrize(
    "cancellation", [KeyboardInterrupt, chowder.QueryCancelledError, SystemExit]
)
def test_cancellation_inside_render_is_reraised_not_flagged(
    tmp_path: Path,
    cache_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancellation: type[BaseException],
) -> None:
    """The test injects control-flow exceptions at the ``_full_batches`` seam after parsing.
    Progress callbacks and other orchestration can also run Python before this point. That is the
    user's stop,
    not a render failure: it must propagate, never become FAILED placeholder rows on a query that
    then reports success. ``SystemExit`` stands for any control-flow ``BaseException`` a custom
    signal handler may raise — the cancellation contract preserves those unchanged."""
    _stub_pipeline(monkeypatch, lambda: f.envelope(f.fast_page()), {})
    _make_pdfs(tmp_path / "pdfs", 2)

    def _interrupted(*_a: object, **_k: object) -> object:
        raise cancellation()

    monkeypatch.setattr(producer, "_full_batches", _interrupted)
    with pytest.raises(cancellation):
        list(producer.iter_document_batches(f"{tmp_path}/pdfs/*.pdf", cache_dir=cache_dir))
