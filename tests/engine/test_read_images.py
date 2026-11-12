"""``read_images('glob')`` — the encoded-image-grain (IMAGE_SCHEMA) source.

End-to-end over the local engine: the source streams one row per image with the ENCODED bytes +
probed format/dimensions, composes in SQL like any table, projects + LIMIT-short-circuits,
routes from a bare `FROM '.../*.jpg'` path, and never silently drops an unreadable file. Plus the
mandatory unconsumed→abandoned→GC lifecycle guard for the new source generator (see
``test_generator_teardown.py`` for the mechanism it protects)."""

from __future__ import annotations

import gc
import io
import itertools
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

import chowder
import pyarrow as pa
import pytest
from chowder.arrow._producer import image as producer
from chowder.arrow.image_schema import IMAGE_SCHEMA
from chowder.reader_config import ReaderConfig
from PIL import Image

from tests._media_guards import forbid_pyav
from tests._progress_stubs import recording_reporter


def _write_png(path: Path, w: int, h: int) -> None:
    Image.new("RGB", (w, h), (200, 30, 30)).save(path, "PNG")


def _write_jpeg(path: Path, w: int, h: int) -> None:
    Image.new("RGB", (w, h), (30, 200, 30)).save(path, "JPEG")


@pytest.mark.parametrize("format", ["PNG", "JPEG", "GIF", "BMP", "TIFF", "WEBP", "ICO"])
@pytest.mark.parametrize("source_kind", ["local", "blob"])
def test_encoded_image_readers_need_no_python_pixel_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, format: str, source_kind: str
) -> None:
    """Reuse native header probing; never decode/re-encode still-image payloads.

    Fixtures are created before blocking Python image decoding. The blob case
    qualifies the shared assembler, not object-store transport or Cloud serving.
    """
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (40, 80, 120)).save(buffer, format=format)
    payload = buffer.getvalue()
    path = tmp_path / f"image.{format.lower()}"
    path.write_bytes(payload)
    monkeypatch.setattr(Image, "open", lambda *_a, **_k: pytest.fail("Pillow pixel decode"))
    forbid_pyav(monkeypatch)
    if source_kind == "local":
        with chowder.Engine(progress=False) as engine:
            rows = engine.sql(f"SELECT * FROM read_images('{path}')").to_arrow_table().to_pylist()
    else:
        batches = producer.iter_image_batches_from_blobs([(str(path), payload)])
        with closing(batches):
            rows = [row for batch in batches for row in batch.to_pylist()]
    assert len(rows) == 1
    row = rows[0]
    assert row["image"] == payload
    assert (row["width"], row["height"]) == (32, 32)
    assert row["format"] == format.lower()
    assert row["metadata"]["error"] is None


@pytest.mark.parametrize("window", [1, 2, 4])
@pytest.mark.parametrize("max_batch_rows", [1, 32])
def test_ready_image_is_not_held_by_blocked_source_input(window: int, max_batch_rows: int) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 3), "red").save(buffer, format="PNG")
    payload = buffer.getvalue()
    second_requested = threading.Event()
    release_second = threading.Event()

    def sources():
        yield "ready.png", payload
        second_requested.set()
        assert release_second.wait(5), "test cleanup did not release input"
        yield "later.png", payload

    stream = producer.iter_image_batches_from_blobs(
        sources(),
        columns=["source", "image"],
        max_batch_rows=max_batch_rows,
        _reader_config=ReaderConfig(source_concurrency=window),
    )
    with ThreadPoolExecutor(max_workers=1) as consumer:
        first = consumer.submit(next, stream)
        try:
            assert second_requested.wait(2)
            batch = first.result(timeout=1)
            assert batch.column("source").to_pylist() == ["ready.png"]
            assert batch.column("image").to_pylist() == [payload]
        finally:
            release_second.set()
            first.result(timeout=2)
            stream.close()


def test_read_images_local_nonzero_and_metadata(tmp_path: Path, schema_types) -> None:
    """Assert non-zero extraction on rich input and every column's value on a known image."""
    _write_png(tmp_path / "a.png", 3, 4)
    _write_png(tmp_path / "b.png", 7, 5)
    with chowder.Engine() as engine:
        tbl = engine.sql(f"SELECT * FROM read_images('{tmp_path}/*.png')").to_arrow_table()

    assert tbl.num_rows == 2, "both images produced a frame row"
    assert tbl.schema.names == list(IMAGE_SCHEMA.names)
    assert schema_types(tbl.schema) == schema_types(IMAGE_SCHEMA)

    rows = {r["source"]: r for r in tbl.to_pylist()}
    a = rows[str(tmp_path / "a.png")]
    assert a["format"] == "png"
    assert (a["width"], a["height"]) == (3, 4)
    assert "window_number" not in a, "still images do not pretend to be temporal windows"
    raw = (tmp_path / "a.png").read_bytes()
    assert a["image"] == raw
    assert a["size_bytes"] == len(raw)
    assert a["metadata"]["error"] is None


def test_read_images_progress_counts_sources_and_settles_filtered_files(tmp_path: Path) -> None:
    _write_png(tmp_path / "a.png", 3, 4)
    _write_png(tmp_path / "b.png", 7, 5)
    reporter, events = recording_reporter()

    batches = list(
        producer.iter_image_batches(
            f"{tmp_path}/*.png",
            columns=["source"],
            filters=[("size_bytes", ">", 10_000_000)],
            progress=reporter,
        )
    )
    reporter.close()

    assert batches == []
    updates = [e for e in events if e.kind == "read" and e.event == "updated"]
    assert updates[-1].label == "Read images"
    assert updates[-1].phase_id == "source.read.image"
    assert updates[-1].unit == "image"
    assert updates[-1].completed == updates[-1].total == 2
    assert updates[-1].metrics["filtered_sources"] == 2
    assert updates[-1].metrics.get("rows_read", 0) == 0
    finished = [e for e in events if e.kind == "read" and e.event == "finished"]
    assert finished and finished[-1].completed == finished[-1].total == 2


@pytest.mark.parametrize(
    ("columns", "expected_policy"),
    [
        (["source"], (False, False)),
        (["image"], (True, False)),
        (["width"], (True, True)),
    ],
    ids=["metadata", "payload", "probe"],
)
def test_read_images_passes_canonical_policy_and_omits_disabled_progress_callback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    columns: list[str],
    expected_policy: tuple[bool, bool],
) -> None:
    """The default/off path must not cross Rust→Python once per inspected source."""
    from chowder.arrow._producer import image as image_producer

    _write_png(tmp_path / "a.png", 3, 4)
    native_scan = image_producer.ImageFileScan
    calls: list[tuple[Any, ...]] = []

    def _capturing_scan(*args: Any) -> Any:
        calls.append(args)
        return native_scan(*args)

    monkeypatch.setattr(image_producer, "ImageFileScan", _capturing_scan)
    batches = list(
        image_producer.iter_image_batches(
            f"{tmp_path}/*.png",
            columns=columns,
        )
    )

    assert sum(batch.num_rows for batch in batches) == 1
    assert len(calls) == 1
    assert calls[0][2:4] == expected_policy, "Python owns the canonical projection policy"
    assert calls[0][-2] is None
    assert calls[0][-1] == ReaderConfig().source_concurrency


@pytest.mark.parametrize("columns", [["source"], ["image"]], ids=["metadata", "content"])
def test_read_images_remote_progress_uses_the_same_source_contract(
    tmp_path: Path, columns: list[str]
) -> None:
    path = tmp_path / "a.png"
    _write_png(path, 3, 4)
    reporter, events = recording_reporter()

    batches = producer.iter_image_batches_from_blobs(
        [producer.BlobSource.eager("s3://bucket/a.png", path.read_bytes())],
        columns=columns,
        progress=reporter,
        _reader_config=ReaderConfig(source_concurrency=1),
    )
    first = next(batches)
    # The producer knows the lazy feed is exhausted before handing off its terminal batch. Source
    # elapsed time therefore cannot absorb whatever downstream work happens to that batch.
    finished_before_downstream = [e for e in events if e.kind == "read" and e.event == "finished"]
    assert finished_before_downstream and finished_before_downstream[-1].completed == 1
    materialized = [first, *batches]
    reporter.close()

    assert sum(batch.num_rows for batch in materialized) == 1
    final = [e for e in events if e.kind == "read" and e.event == "finished"][-1]
    assert final.label == "Read images" and final.unit == "image"
    assert final.phase_id == "source.read.image"
    assert final.completed == 1 and final.total is None
    assert final.metrics["rows_read"] == 1


def test_read_images_local_finishes_source_before_terminal_batch_is_consumed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.png"
    _write_png(path, 3, 4)
    reporter, events = recording_reporter()
    batches = producer.iter_image_batches(str(path), progress=reporter)

    batch = next(batches)
    assert batch.num_rows == 1
    finished = [e for e in events if e.kind == "read" and e.event == "finished"]
    assert finished and finished[-1].completed == finished[-1].total == 1
    assert list(batches) == []
    reporter.close()


def test_read_images_limit_keeps_source_phase_partial_until_query_close(tmp_path: Path) -> None:
    _write_png(tmp_path / "a.png", 3, 4)
    _write_png(tmp_path / "b.png", 3, 4)
    reporter, events = recording_reporter()

    batches = list(
        producer.iter_image_batches(
            f"{tmp_path}/*.png",
            columns=["source"],
            limit=1,
            progress=reporter,
        )
    )
    assert sum(batch.num_rows for batch in batches) == 1
    assert not [e for e in events if e.kind == "read" and e.event == "finished"]

    reporter.close()
    finished = [e for e in events if e.kind == "read" and e.event == "finished"][-1]
    assert finished.completed == 1 and finished.total == 2


def test_read_images_sql_limit_uses_native_termination_state(tmp_path: Path, capsys) -> None:
    _write_png(tmp_path / "a.png", 3, 4)
    _write_png(tmp_path / "b.png", 3, 4)

    with chowder.Engine(progress="json") as engine:
        table = engine.sql(
            f"SELECT source FROM read_images('{tmp_path}/*.png') LIMIT 1"
        ).to_arrow_table()
        assert table.num_rows == 1

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    finished = next(
        event
        for event in events
        if event.get("phase_id") == "source.read.image" and event["event"] == "finished"
    )
    assert finished["completed"] == 1 and finished["total"] == 2
    assert finished["termination_reason"] == "limit_reached"


def test_read_images_explicit_sql_content_hash(tmp_path: Path) -> None:
    """Content hashing is available as an explicit SQL cost, not an implicit reader column."""
    import hashlib

    image = tmp_path / "a.png"
    _write_png(image, 3, 4)
    with chowder.Engine() as engine:
        row = (
            engine.sql(
                "SELECT encode(sha256(image), 'hex') AS image_content_id "
                f"FROM read_images('{image}')"
            )
            .to_arrow_table()
            .to_pylist()[0]
        )

    assert row["image_content_id"] == hashlib.sha256(image.read_bytes()).hexdigest()


def test_read_images_mixed_extensions_and_dimensions(tmp_path: Path) -> None:
    _write_png(tmp_path / "one.png", 10, 20)
    _write_jpeg(tmp_path / "two.jpg", 30, 40)
    with chowder.Engine() as engine:
        tbl = engine.sql(
            f"SELECT format, width, height FROM read_images('{tmp_path}/*') ORDER BY width"
        ).to_arrow_table()
    assert tbl.to_pylist() == [
        {"format": "png", "width": 10, "height": 20},
        {"format": "jpeg", "width": 30, "height": 40},
    ]


def test_read_images_projection_omits_image_column(tmp_path: Path) -> None:
    """A metadata-only projection yields exactly the requested columns (the binary output column is
    omitted; dimension probes can still read encoded input bytes) — proving the projected-column
    build path."""
    _write_png(tmp_path / "a.png", 8, 8)
    with chowder.Engine() as engine:
        q = f"SELECT width, height FROM read_images('{tmp_path}/*.png')"
        tbl = engine.sql(q).to_arrow_table()
    assert tbl.schema.names == ["width", "height"]
    assert tbl.to_pylist() == [{"width": 8, "height": 8}]


def test_read_images_bare_path_matches_function(tmp_path: Path) -> None:
    """`SELECT * FROM '.../*.png'` routes to read_images by extension — same rows as the fn."""
    _write_png(tmp_path / "a.png", 5, 6)
    _write_png(tmp_path / "b.png", 6, 5)
    with chowder.Engine() as engine:
        via_fn = engine.sql(
            f"SELECT source, width, height FROM read_images('{tmp_path}/*.png') ORDER BY width"
        ).to_arrow_table()
        via_bare = engine.sql(
            f"SELECT source, width, height FROM '{tmp_path}/*.png' ORDER BY width"
        ).to_arrow_table()
    assert via_fn.to_pylist() == via_bare.to_pylist()
    assert via_fn.num_rows == 2


def test_read_images_limit_short_circuits(tmp_path: Path) -> None:
    for i in range(10):
        _write_png(tmp_path / f"img_{i:02d}.png", 2, 2)
    with chowder.Engine() as engine:
        q = f"SELECT source FROM read_images('{tmp_path}/*.png') LIMIT 3"
        tbl = engine.sql(q).to_arrow_table()
    assert tbl.num_rows == 3


def test_read_images_unreadable_file_is_emitted_with_error(tmp_path: Path) -> None:
    """A non-image file (or corrupt bytes) with an image extension is NOT dropped: the row carries
    its bytes + size, width/height are null, and metadata.error holds the failure message."""
    (tmp_path / "bad.png").write_bytes(b"this is not a png")
    _write_png(tmp_path / "good.png", 4, 4)
    with chowder.Engine() as engine:
        rows = {
            r["source"]: r
            for r in engine.sql(f"SELECT * FROM read_images('{tmp_path}/*.png')")
            .to_arrow_table()
            .to_pylist()
        }
    bad = rows[str(tmp_path / "bad.png")]
    assert bad["width"] is None and bad["height"] is None
    assert bad["metadata"]["error"] is not None
    assert bad["image"] == b"this is not a png"
    assert bad["size_bytes"] == len(b"this is not a png")
    assert rows[str(tmp_path / "good.png")]["width"] == 4


def test_read_images_composes_with_aggregation(tmp_path: Path) -> None:
    """The frame source is an ordinary table — it composes in GROUP BY / aggregate positions."""
    _write_png(tmp_path / "a.png", 1, 1)
    _write_jpeg(tmp_path / "b.jpg", 1, 1)
    _write_jpeg(tmp_path / "c.jpg", 1, 1)
    with chowder.Engine() as engine:
        tbl = engine.sql(
            f"SELECT format, count(*) AS n FROM read_images('{tmp_path}/*') "
            f"GROUP BY format ORDER BY format"
        ).to_arrow_table()
    assert tbl.to_pylist() == [{"format": "jpeg", "n": 2}, {"format": "png", "n": 1}]


def test_engine_read_images_method(tmp_path: Path) -> None:
    _write_png(tmp_path / "a.png", 9, 9)
    with chowder.Engine() as engine:
        tbl = engine.read_images(f"{tmp_path}/*.png").to_arrow_table()
    assert tbl.num_rows == 1
    assert tbl.schema.names == list(IMAGE_SCHEMA.names)


def test_read_images_no_match_is_empty(tmp_path: Path) -> None:
    with chowder.Engine() as engine, pytest.warns(RuntimeWarning, match="matched no files"):
        tbl = engine.sql(f"SELECT * FROM read_images('{tmp_path}/*.png')").to_arrow_table()
    assert tbl.num_rows == 0
    assert tbl.schema.names == list(IMAGE_SCHEMA.names)


def test_read_images_abandoned_reader_survives_gc(tmp_path: Path) -> None:
    """Mandatory lifecycle guard: a partially consumed read_images scan abandoned to cyclic GC must
    tear
    down its source generator safely (the DeferredPy deferral) — no crash, and the engine keeps
    working. Uses > IMAGE_MAX_BATCH_ROWS files so the generator is suspended mid-stream."""
    for i in range(40):  # > 32 (IMAGE_MAX_BATCH_ROWS) → multiple batches, generator suspends
        _write_png(tmp_path / f"img_{i:02d}.png", 1, 1)
    with chowder.Engine() as engine:
        res = engine.sql(f"SELECT * FROM read_images('{tmp_path}/*.png')")
        reader = pa.RecordBatchReader.from_stream(res)  # C-stream: no drain wrapper
        reader.read_next_batch()
        del reader, res
        gc.collect()
        q = f"SELECT count(*) AS n FROM read_images('{tmp_path}/*.png')"
        again = engine.sql(q).to_arrow_table()
    assert again.to_pylist() == [{"n": 40}]


def test_read_images_count_star_uses_statistics_not_a_scan(tmp_path: Path, monkeypatch) -> None:
    """count(*) is answered by the native ``CountStarProbeRule`` rewriting it to a one-row literal
    from the cheap count probe (``count_image_frames``) — the scan (iter_image_batches, which reads
    + probes file bytes) never runs. Proven by making the scan explode if it executes. See
    src/count_star.rs."""
    for i in range(6):
        _write_png(tmp_path / f"img_{i}.png", 2, 2)
    from chowder.arrow._producer import image as producer

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("count(*) executed the scan instead of the count-probe rewrite")

    monkeypatch.setattr(producer, "iter_image_batches", _boom)
    with chowder.Engine() as engine:
        q = f"SELECT count(*) AS n FROM read_images('{tmp_path}/*.png')"
        tbl = engine.sql(q).to_arrow_table()
    assert tbl.to_pylist() == [{"n": 6}]


def test_read_images_count_star_matches_scan(tmp_path: Path) -> None:
    """The count-probe-answered count(*) equals the real emitted row count (correctness), and both
    equal the file count."""
    for i in range(5):
        _write_png(tmp_path / f"{i}.png", 2, 2)
    with chowder.Engine() as engine:
        n = (
            engine.sql(f"SELECT count(*) AS n FROM read_images('{tmp_path}/*.png')")
            .to_arrow_table()
            .to_pylist()[0]["n"]
        )
        scanned = (
            engine.sql(f"SELECT source FROM read_images('{tmp_path}/*.png')")
            .to_arrow_table()
            .num_rows
        )
    assert n == scanned == 5


def test_read_images_remote_s3_count_star_lists_not_fetches(moto_s3, monkeypatch) -> None:
    """count(*) over a REMOTE image glob is answered from the LISTING count (the remote count probe,
    internal remote count probe → ``CountStarProbeRule``) — never a GET of
    the
    image bytes. Proven by exploding the remote scan (``iter_image_batches_from_blobs``) so any byte
    fetch fails, and matching the object count. This is the remote peer of the local targeted count
    probe: a still image = 1 row, so the count is the object count, no content read."""
    s3, _s3fs = moto_s3
    for i in range(4):
        buf = io.BytesIO()
        Image.new("RGB", (2, 2), (10, 20, 30)).save(buf, "PNG")
        s3.put_object(Bucket="docs", Key=f"imgs/a{i}.png", Body=buf.getvalue())
    from chowder.arrow._producer import image as producer

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("count(*) fetched image bytes instead of counting the s3 listing")

    monkeypatch.setattr(producer, "iter_image_batches_from_blobs", _boom)
    with chowder.Engine() as engine:
        tbl = engine.sql(
            "SELECT count(*) AS n FROM read_images('s3://docs/imgs/*.png')"
        ).to_arrow_table()
    assert tbl.to_pylist() == [{"n": 4}]


def test_read_images_remote_s3_metadata_only_skips_get(moto_s3, monkeypatch) -> None:
    """A metadata-only projection (``source`` / ``size_bytes``) over a REMOTE image glob is served
    from the LISTING — ``size_bytes`` from the listed ``BlobSource.size`` — NEVER GETting an image
    body (mechanism #2, the remote peer of the local skip). Proven by exploding the byte-fetch
    machinery; the returned sizes still equal the real object lengths."""
    s3, _s3fs = moto_s3
    payloads: dict[str, bytes] = {}
    for i in range(3):
        buf = io.BytesIO()
        Image.new("RGB", (2 + i, 2 + i), (10, 20, 30)).save(buf, "PNG")
        body = buf.getvalue()
        payloads[f"s3://docs/imgs/a{i}.png"] = body
        s3.put_object(Bucket="docs", Key=f"imgs/a{i}.png", Body=body)
    from chowder.arrow._producer import image as producer

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("a metadata-only read must not GET image bytes")

    monkeypatch.setattr(producer, "_concurrent_map", _boom)
    with chowder.Engine() as engine:
        rows = (
            engine.sql("SELECT source, size_bytes FROM read_images('s3://docs/imgs/*.png')")
            .to_arrow_table()
            .to_pylist()
        )
    assert {r["source"]: r["size_bytes"] for r in rows} == {k: len(v) for k, v in payloads.items()}


def test_read_images_remote_s3_content_read_returns_bytes(moto_s3) -> None:
    """A content projection (``image``/``format``/dimensions) over a REMOTE image glob GETs the
    bytes and probes them off the wire — the content path stays intact next to the metadata skip."""
    s3, _s3fs = moto_s3
    buf = io.BytesIO()
    Image.new("RGB", (5, 7), (10, 20, 30)).save(buf, "PNG")
    body = buf.getvalue()
    s3.put_object(Bucket="docs", Key="imgs/one.png", Body=body)
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                "SELECT image, format, width, height FROM read_images('s3://docs/imgs/*.png')"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert len(rows) == 1
    assert rows[0]["image"] == body
    assert rows[0]["format"] == "png"
    assert (rows[0]["width"], rows[0]["height"]) == (5, 7)


# Metadata projections use listing/stat facts without encoded image bytes.


def test_read_images_metadata_only_projection_never_reads_bytes(tmp_path: Path) -> None:
    """`SELECT source` (no content column) reads the LISTING only — the file body is never opened.

    Asserted BOTH WAYS on a counter inside the native scan, because the property needs an
    observable of its own. It used to be proven by exploding ``Path.read_bytes``; the scan is now
    ``src/image_scan.rs`` and reads through ``std::fs``, so that monkeypatch stopped being reachable
    and the test would have passed whether or not the bytes were read. The content half is what
    keeps the counter honest — a counter wired to nothing also reports zero."""
    from chowder._native import _test_image_files_read

    for i in range(4):
        _write_png(tmp_path / f"img_{i}.png", 3, 3)

    with chowder.Engine() as engine:
        _test_image_files_read(True)
        rows = (
            engine.sql(f"SELECT source FROM read_images('{tmp_path}/*.png') ORDER BY source")
            .to_arrow_table()
            .to_pylist()
        )
        assert len(rows) == 4
        assert all(r["source"].endswith(".png") for r in rows)
        assert _test_image_files_read(False) == 0, "a metadata-only scan must not read file bytes"

        _test_image_files_read(True)
        got = (
            engine.sql(f"SELECT image FROM read_images('{tmp_path}/*.png')")
            .to_arrow_table()
            .num_rows
        )
        assert got == 4
        assert _test_image_files_read(False) == 4, "a content scan must read every file"


def test_read_images_size_bytes_is_stat_and_projection_independent(tmp_path: Path) -> None:
    """`size_bytes` on a metadata-only scan comes from `stat` and equals both the on-disk size AND
    `len(image)` from a content scan — the value must not depend on what else is projected."""
    for i in range(3):
        _write_png(tmp_path / f"img_{i}.png", 4 + i, 6)
    glob = f"{tmp_path}/*.png"
    with chowder.Engine() as engine:
        meta = (
            engine.sql(f"SELECT source, size_bytes FROM read_images('{glob}') ORDER BY source")
            .to_arrow_table()
            .to_pylist()
        )
        withimg = (
            engine.sql(
                f"SELECT source, size_bytes, image FROM read_images('{glob}') ORDER BY source"
            )
            .to_arrow_table()
            .to_pylist()
        )
    for m, wi in zip(meta, withimg, strict=True):
        assert m["size_bytes"] == Path(m["source"]).stat().st_size
        assert m["size_bytes"] == wi["size_bytes"] == len(wi["image"])


def test_build_image_batch_guards_the_content_metadata_split() -> None:
    """Defensive: the assembler makes the content/metadata split explicit — projecting a content
    column without its bytes (or size_bytes without sizes) is a caller bug, caught loudly rather
    than silently producing wrong data. The producers themselves always satisfy this."""
    from chowder.arrow._producer import image as producer

    with pytest.raises(AssertionError, match="content column"):
        producer._build_image_batch(["a.png"], ["image"], data=None, sizes=[10])
    with pytest.raises(AssertionError, match="content column"):
        producer._build_image_batch(["a.png"], ["width"], data=None)  # probe needs bytes
    with pytest.raises(AssertionError, match="size_bytes"):
        producer._build_image_batch(["a.png"], ["size_bytes"], sizes=None)
    # metadata-only columns need neither: source from the name, frame fields are still constants
    batch = producer._build_image_batch(["a.png"], ["source"])
    assert batch.num_rows == 1
    assert batch.to_pylist() == [{"source": "a.png"}]


def _png_bytes(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 20, 30)).save(buf, "PNG")
    return buf.getvalue()


@pytest.mark.parametrize("max_batch_rows", [1, 32], ids=["full-batch", "tail-batch"])
def test_remote_image_limit_does_not_wait_for_slow_first_download(
    monkeypatch: pytest.MonkeyPatch, max_batch_rows: int
) -> None:
    """Ready rows satisfy LIMIT even with an earlier GET blocked; close owns pool cleanup."""
    release = threading.Event()
    payload = _png_bytes(2, 3)
    pulled: list[int] = []
    retained = []
    prefetch = producer._concurrent_map
    reporter, events = recording_reporter()

    def retain_prefetch(*args, **kwargs):
        gen = prefetch(*args, **kwargs)
        retained.append(gen)  # cleanup must work even when refcounting cannot close the generator
        return gen

    monkeypatch.setattr(producer, "_concurrent_map", retain_prefetch)

    def read_slow() -> bytes:
        assert release.wait(timeout=5), "LIMIT waited for an unrelated download"
        return payload

    def blobs():
        for i in range(100):
            pulled.append(i)
            yield producer.BlobSource(
                name=f"{i}.png", read=read_slow if i == 0 else lambda: payload, size=len(payload)
            )

    try:
        batches = list(
            producer.iter_image_batches_from_blobs(
                blobs(),
                limit=1,
                _reader_config=ReaderConfig(source_concurrency=2),
                max_batch_rows=max_batch_rows,
                progress=reporter,
            )
        )
        rows = pa.Table.from_batches(batches).to_pylist()
        assert len(rows) == 1 and rows[0]["source"] != "0.png"
        assert rows[0]["image"] == payload
        assert (rows[0]["width"], rows[0]["height"]) == (2, 3)
        assert len(pulled) <= 3, "LIMIT over-fetch must be bounded by the prefetch window"
        assert retained[0].gi_frame is None, "early exit did not explicitly close the prefetch"
        updates = [e for e in events if e.kind == "read" and e.event == "updated"]
        assert updates[-1].completed == 1
        assert updates[-1].metrics["rows_read"] == 1
        assert not [e for e in events if e.kind == "read" and e.event == "finished"]
    finally:
        release.set()
        reporter.close()


@pytest.mark.parametrize("max_batch_rows", [1, 32])
def test_remote_images_out_of_order_completion_preserves_row_set(max_batch_rows: int) -> None:
    """The first-submitted download finishing LAST must not drop, duplicate, or misattribute rows.

    Keep blob 0 blocked until the consumer has received blobs 1-3 in single-row batches. Releasing
    it from another download worker would not guarantee delivery order: the futures might all be
    ready before the producer polls them. This handshake must fail if FIFO consumption returns."""
    payloads = {f"{i}.png": _png_bytes(i + 2, i + 3) for i in range(4)}
    first_may_finish = threading.Event()

    def make_read(name: str):
        def read() -> bytes:
            if name == "0.png":
                assert first_may_finish.wait(timeout=5), "later images never reached the consumer"
            return payloads[name]

        return read

    reporter, events = recording_reporter()
    stream = producer.iter_image_batches_from_blobs(
        [producer.BlobSource(name=name, read=make_read(name)) for name in payloads],
        _reader_config=ReaderConfig(source_concurrency=4),
        max_batch_rows=max_batch_rows,
        progress=reporter,
    )
    try:
        batches = []
        while sum(batch.num_rows for batch in batches) < 3:
            batches.append(next(stream))
        assert all(0 < batch.num_rows <= max_batch_rows for batch in batches)
        assert set(pa.Table.from_batches(batches).column("source").to_pylist()) == {
            "1.png",
            "2.png",
            "3.png",
        }
        first_may_finish.set()
        batches.extend(stream)
        assert batches[-1].column("source").to_pylist() == ["0.png"]
        finished = [e for e in events if e.kind == "read" and e.event == "finished"]
        assert finished and finished[-1].completed == 4
        assert finished[-1].metrics["rows_read"] == 4
    finally:
        first_may_finish.set()
        stream.close()
        reporter.close()
    rows = sorted(pa.Table.from_batches(batches).to_pylist(), key=lambda row: row["source"])
    assert [row["source"] for row in rows] == sorted(payloads)
    assert all(row["image"] == payloads[row["source"]] for row in rows)
    assert [(row["width"], row["height"]) for row in rows] == [(i + 2, i + 3) for i in range(4)]


@pytest.mark.parametrize("max_batch_rows", [2, 32], ids=["at-batch-boundary", "in-tail"])
def test_remote_image_limit_equal_to_corpus_still_reports_completion(max_batch_rows: int) -> None:
    """LIMIT == the exact row count is natural exhaustion: the listing is drained and nothing is in
    flight past the quota, so the read phase must report completed — matching the metadata-only
    branch and the unlimited scan — rather than looking truncated."""
    payload = _png_bytes(2, 3)
    reporter, events = recording_reporter()
    batches = list(
        producer.iter_image_batches_from_blobs(
            [producer.BlobSource.eager(f"{i}.png", payload) for i in range(2)],
            limit=2,
            _reader_config=ReaderConfig(source_concurrency=4),
            max_batch_rows=max_batch_rows,
            progress=reporter,
        )
    )
    # Snapshot BEFORE close: the reporter's own close also finishes still-open phases, which
    # would mask a producer that broke out of the loop without recording natural exhaustion.
    finished = [e for e in events if e.kind == "read" and e.event == "finished"]
    reporter.close()
    assert pa.Table.from_batches(batches).num_rows == 2
    assert finished and finished[-1].completed == 2


def test_exact_limit_reports_completion_when_the_listing_end_is_pulled_late() -> None:
    """The listing's end can be pulled after the consumer has received the quota's last row (a
    worker thread runs that pull, and it may simply not have been scheduled yet). The read must
    still report completed: force that interleaving by holding the end-of-listing pull until both
    rows are settled."""
    payload = _png_bytes(2, 3)
    reporter, events = recording_reporter()

    def settled(count: int) -> bool:
        return any(e.kind == "read" and (e.completed or 0) >= count for e in list(events))

    def listing() -> Iterator[producer.BlobSource]:
        for i in range(2):
            yield producer.BlobSource.eager(f"{i}.png", payload)
        deadline = time.monotonic() + 10
        while not settled(2):
            assert time.monotonic() < deadline, "the consumer never settled both rows"
            time.sleep(0.001)

    batches = list(
        producer.iter_image_batches_from_blobs(
            listing(),
            limit=2,
            _reader_config=ReaderConfig(source_concurrency=4),
            max_batch_rows=32,
            progress=reporter,
        )
    )
    finished = [e for e in events if e.kind == "read" and e.event == "finished"]
    reporter.close()
    assert pa.Table.from_batches(batches).num_rows == 2
    assert finished and finished[-1].completed == 2


def test_exact_limit_does_not_hang_when_the_listing_fails_after_the_last_row() -> None:
    """Review of #350: the wait for the listing's end must also end when the listing raises after
    the quota's last row arrives. The rows are returned, and with the end unknowable the read is
    reported truncated, never completed, and never hangs."""
    payload = _png_bytes(2, 3)
    reporter, events = recording_reporter()

    def settled(count: int) -> bool:
        return any(e.kind == "read" and (e.completed or 0) >= count for e in list(events))

    def listing() -> Iterator[producer.BlobSource]:
        for i in range(2):
            yield producer.BlobSource.eager(f"{i}.png", payload)
        deadline = time.monotonic() + 10
        while not settled(2):
            assert time.monotonic() < deadline, "the consumer never settled both rows"
            time.sleep(0.001)
        raise OSError("listing page fetch failed")

    result: list[pa.RecordBatch] = []
    worker = threading.Thread(
        target=lambda: result.extend(
            producer.iter_image_batches_from_blobs(
                listing(),
                limit=2,
                _reader_config=ReaderConfig(source_concurrency=4),
                max_batch_rows=32,
                progress=reporter,
            )
        ),
        daemon=True,
    )
    worker.start()
    worker.join(timeout=20)
    assert not worker.is_alive(), "an exactly met LIMIT hung on a failed listing pull"
    finished = [e for e in events if e.kind == "read" and e.event == "finished"]
    reporter.close()
    assert pa.Table.from_batches(result).num_rows == 2
    assert not finished


def test_remote_images_ready_first_matches_serial_rows_and_settlement() -> None:
    """Ordering is free, but encoded bytes, metadata, batching, and per-source accounting aren't."""
    payloads = [_png_bytes(2, 3), b"not an image", _png_bytes(4, 5), _png_bytes(6, 7)]

    def read(prefetch: int):
        reporter, events = recording_reporter()
        batches = list(
            producer.iter_image_batches_from_blobs(
                [producer.BlobSource.eager(f"{i}.png", data) for i, data in enumerate(payloads)],
                _reader_config=ReaderConfig(source_concurrency=prefetch),
                max_batch_rows=3,
                progress=reporter,
            )
        )
        reporter.close()
        assert all(0 < batch.num_rows <= 3 for batch in batches)
        assert sum(batch.num_rows for batch in batches) == 4
        finished = [e for e in events if e.kind == "read" and e.event == "finished"][-1]
        assert finished.completed == 4 and finished.metrics["rows_read"] == 4
        return sorted(pa.Table.from_batches(batches).to_pylist(), key=lambda row: row["source"])

    serial = read(1)
    assert serial == read(4)
    assert serial[1]["metadata"]["error"], "corrupt images must keep their diagnostic row"


@pytest.mark.parametrize("window", [1, 2, 4])
def test_remote_image_source_window_covers_probe_and_replenishes(
    monkeypatch: pytest.MonkeyPatch, window: int
) -> None:
    """A finished GET does not free a source slot while its header probe still runs."""
    from concurrent.futures import ThreadPoolExecutor

    import chowder._native as native

    payloads = [_png_bytes(i + 2, i + 3) for i in range(window + 2)]
    indexes = {payload: i for i, payload in enumerate(payloads)}
    entered = [threading.Event() for _ in range(window)]
    release = [threading.Event() for _ in range(window)]
    retired = [threading.Event() for _ in range(window)]
    replacement = threading.Event()
    reads: list[int] = []
    real_probe = native.probe_images

    def probe(data, want_id):
        assert len(data) == 1, "each source owns its probe before result grouping"
        i = indexes[data[0]]
        if i < window:
            entered[i].set()
            try:
                assert release[i].wait(5), "source probe never released"
            finally:
                retired[i].set()
        return real_probe(data, want_id)

    monkeypatch.setattr(native, "probe_images", probe)

    def blobs():
        for i, payload in enumerate(payloads):

            def read(i=i, payload=payload):
                reads.append(i)
                if i == window:
                    replacement.set()
                return payload

            yield producer.BlobSource(f"{i}.png", read=read, size=len(payload))

    stream = producer.iter_image_batches_from_blobs(
        blobs(), _reader_config=ReaderConfig(source_concurrency=window)
    )
    pool = ThreadPoolExecutor(max_workers=1)
    first = pool.submit(next, stream)
    try:
        assert all(event.wait(3) for event in entered)
        assert sorted(reads) == list(range(window)), "GET completion released a probe-owned slot"
        release[-1].set()
        assert replacement.wait(3), "one retired source did not admit its replacement"
        batch = first.result(timeout=3)
        assert f"{window - 1}.png" in batch.column("source").to_pylist()
        assert all(not release[i].is_set() for i in range(window - 1))
    finally:
        for event in release:
            event.set()
        pool.shutdown(wait=True)
        stream.close()
    assert all(event.wait(3) for event in retired)


@pytest.mark.parametrize(
    "columns",
    [
        list(c)
        for n in range(len(IMAGE_SCHEMA.names) + 1)
        for c in itertools.combinations(IMAGE_SCHEMA.names, n)
    ],
)
@pytest.mark.parametrize("window", [1, 4])
def test_native_image_batches_match_shared_assembler_for_every_projection(
    tmp_path: Path, columns: list[str], window: int
) -> None:
    """Native local assembly and remote/media assembly share one schema and row contract.

    Exercise all column subsets, including zero columns and an invalid image, at serial and
    concurrent source windows. Independent source order and ready-batch boundaries may vary;
    every schema, row value, diagnostic and occurrence must remain identical.
    """
    payloads = [_png_bytes(3, 5), b"invalid image", _png_bytes(7, 2)]
    names = []
    for i, data in enumerate(payloads):
        path = tmp_path / f"{i}.png"
        path.write_bytes(data)
        names.append(str(path))
    expected = producer._build_image_batch(
        names, columns, data=payloads, sizes=[len(data) for data in payloads]
    )
    batches = list(
        producer.iter_image_batches(
            str(tmp_path),
            columns=columns,
            max_batch_rows=2,
            _reader_config=ReaderConfig(source_concurrency=window),
        )
    )
    assert sum(batch.num_rows for batch in batches) == len(payloads)
    for batch in batches:
        assert 1 <= batch.num_rows <= 2
        assert batch.schema == expected.schema
    actual_rows = [row for batch in batches for row in batch.to_pylist()]
    assert sorted(actual_rows, key=repr) == sorted(expected.to_pylist(), key=repr)


@pytest.mark.parametrize("limit", [0, 1, 3, 5, 20])
def test_local_parallel_reads_respect_filtered_limit_exactly(tmp_path: Path, limit: int) -> None:
    from chowder._native import _test_image_files_read

    payload = _png_bytes(2, 3)
    (tmp_path / "00-large.png").write_bytes(payload + b"x" * 1000)
    for i in range(7):
        (tmp_path / f"{i + 1:02}.png").write_bytes(payload)
    _test_image_files_read(True)
    batches = list(
        producer.iter_image_batches(
            str(tmp_path),
            limit=limit,
            filters=[("size_bytes", "<=", len(payload))],
            max_batch_rows=4,
        )
    )
    assert sum(batch.num_rows for batch in batches) == min(limit, 7)
    assert _test_image_files_read(False) == min(limit, 7)
    assert all("00-large" not in row["source"] for batch in batches for row in batch.to_pylist())


def test_local_batches_do_not_round_trip_payloads_through_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chowder._native import _test_image_files_read

    payload = _png_bytes(2, 3)
    for i in range(5):
        (tmp_path / f"{i}.png").write_bytes(payload)

    def unexpected_assembly(*args, **kwargs):
        raise AssertionError("local payloads must not return to the Python assembler")

    monkeypatch.setattr(producer, "_build_image_batch", unexpected_assembly)
    _test_image_files_read(True)
    stream = producer.iter_image_batches(str(tmp_path), max_batch_rows=2)
    batch = next(stream)
    stream.close()
    del stream
    gc.collect()
    # Source admission is independent of output batching. Closing can leave only
    # the bounded source window already admitted, never the rest of the corpus.
    assert _test_image_files_read(False) <= batch.num_rows + 4
    assert 1 <= batch.num_rows <= 2
    assert batch.column("image").to_pylist() == [payload] * batch.num_rows


@pytest.mark.parametrize("window", [1, 4])
@pytest.mark.parametrize("limit", [None, 1])
def test_local_image_growth_after_stat_respects_byte_cap_and_refills(
    tmp_path: Path, monkeypatch, window: int, limit: int | None
) -> None:
    """A size check cannot authorize an unbounded read of a subsequently grown file."""
    from chowder.arrow._producer import shared

    growing = tmp_path / "a.png"
    following = tmp_path / "b.png"
    _write_png(growing, 2, 3)
    _write_png(following, 4, 5)
    payload = following.read_bytes()
    cap = max(growing.stat().st_size, len(payload)) + 8
    original = shared._skip_oversize
    grew = False

    def grow_after_check(name, size, maximum):
        nonlocal grew
        skipped = original(name, size, maximum)
        if Path(name) == growing and not grew:
            grew = True
            with growing.open("ab") as output:
                output.write(b"x" * (cap + 100))
        return skipped

    monkeypatch.setattr(shared, "_skip_oversize", grow_after_check)
    monkeypatch.setattr(producer, "_max_file_bytes", lambda: cap)
    with pytest.warns(RuntimeWarning, match="byte cap"):
        batches = list(
            producer.iter_image_batches(
                str(tmp_path),
                limit=limit,
                _reader_config=ReaderConfig(source_concurrency=window),
            )
        )
    rows = pa.Table.from_batches(batches).to_pylist()
    assert grew
    assert len(rows) == 1, "oversize retirement must permit the following valid source"
    assert rows[0]["source"] == str(following)
    assert rows[0]["image"] == payload
    assert (rows[0]["width"], rows[0]["height"]) == (4, 5)


@pytest.mark.parametrize("spare_bytes", [0, 1])
def test_local_image_payload_at_or_below_byte_cap_is_preserved(
    tmp_path: Path, monkeypatch, spare_bytes: int
) -> None:
    image = tmp_path / "image.png"
    _write_png(image, 2, 3)
    payload = image.read_bytes()
    monkeypatch.setattr(producer, "_max_file_bytes", lambda: len(payload) + spare_bytes)
    batches = list(producer.iter_image_batches(str(image)))
    rows = pa.Table.from_batches(batches).to_pylist()
    assert len(rows) == 1
    assert rows[0]["image"] == payload
    assert rows[0]["size_bytes"] == len(payload)
    assert (rows[0]["width"], rows[0]["height"]) == (2, 3)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX named pipes")
def test_local_image_reads_are_parallel_and_release_the_gil(tmp_path: Path) -> None:
    """A deterministic dependency cycle, not a wall-clock speed assertion.

    The Python writer services B before A, whereas the scan selects A before B. Serial reads
    deadlock on A; holding the GIL prevents the writer from feeding either pipe. A third pipe
    must never be opened because LIMIT=2. Isolate the Rayon pool size and bound failure time.
    """
    code = textwrap.dedent(
        """
        import io, os, sys, threading
        from pathlib import Path
        from PIL import Image
        from chowder._native import ImageFileScan
        from chowder.arrow.image_schema import IMAGE_SCHEMA

        root = Path(sys.argv[1])
        paths = [root / name for name in ('a.png', 'b.png', 'never.png')]
        for path in paths:
            os.mkfifo(path)
        buf = io.BytesIO()
        Image.new('RGB', (2, 3)).save(buf, 'PNG')
        payload = buf.getvalue()
        def write():
            for path in (paths[1], paths[0]):
                with path.open('wb') as out:
                    out.write(payload)
        writer = threading.Thread(target=write, daemon=True)
        writer.start()
        scan = ImageFileScan(
            [str(p) for p in paths], IMAGE_SCHEMA, True, True, 2, 32, 1000000, 0, None, None
        )
        batches = list(scan)
        writer.join(timeout=1)
        assert not writer.is_alive()
        import pyarrow as pa
        batch = pa.Table.from_batches(batches).sort_by('source')
        assert batch.num_rows == 2
        assert batch.column('source').to_pylist() == [str(p) for p in paths[:2]]
        assert batch.column('image').to_pylist() == [payload, payload]
        assert batch.column('width').to_pylist() == [2, 2]
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        env={**os.environ, "RAYON_NUM_THREADS": "2"},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX named pipes")
def test_native_image_window_replenishes_around_a_straggler(tmp_path: Path) -> None:
    """B's completion admits C while A remains blocked; LIMIT never opens D."""
    code = textwrap.dedent(
        """
        import io, os, sys, threading
        from pathlib import Path
        import pyarrow as pa
        from PIL import Image
        from chowder._native import ImageFileScan, _test_image_files_read
        from chowder.arrow.image_schema import IMAGE_SCHEMA

        root = Path(sys.argv[1])
        paths = [root / f'{letter}.png' for letter in 'abcd']
        for path in paths:
            os.mkfifo(path)
        buf = io.BytesIO()
        Image.new('RGB', (2, 3)).save(buf, 'PNG')
        payload = buf.getvalue()
        release_a = threading.Event()
        errors = []
        def write():
            try:
                for path in paths[1:3]:
                    with path.open('wb') as out:
                        out.write(payload)
                assert release_a.wait(5), 'C was held behind A or a batch barrier'
                with paths[0].open('wb') as out:
                    out.write(payload)
            except BaseException as error:
                errors.append(error)

        writer = threading.Thread(target=write, daemon=True)
        writer.start()
        _test_image_files_read(True)
        scan = ImageFileScan(
            [str(p) for p in paths], IMAGE_SCHEMA, True, True, 3, 32,
            1000000, 0, None, None, source_concurrency=2
        )
        batches = []
        try:
            for batch in scan:
                batches.append(batch)
                if str(paths[2]) in batch.column('source').to_pylist():
                    release_a.set()
        finally:
            scan.close()
            release_a.set()
        writer.join(1)
        assert not writer.is_alive()
        assert not errors, errors
        table = pa.Table.from_batches(batches).sort_by('source')
        assert table.column('source').to_pylist() == [str(p) for p in paths[:3]]
        assert table.column('image').to_pylist() == [payload] * 3
        assert _test_image_files_read(False) == 3
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX named pipes")
@pytest.mark.parametrize("window", [1, 2, 4])
def test_native_image_window_bounds_active_reads(tmp_path: Path, window: int) -> None:
    code = textwrap.dedent(
        """
        import io, os, sys, threading
        from pathlib import Path
        from PIL import Image
        from chowder._native import ImageFileScan
        from chowder.arrow.image_schema import IMAGE_SCHEMA

        root, window = Path(sys.argv[1]), int(sys.argv[2])
        paths = [root / f'{i}.png' for i in range(window + 1)]
        for path in paths:
            os.mkfifo(path)
        buf = io.BytesIO()
        Image.new('RGB', (2, 3)).save(buf, 'PNG')
        payload = buf.getvalue()
        connected = [threading.Event() for p in paths]
        release = threading.Event()
        errors, batches = [], []
        def write(i):
            try:
                with paths[i].open('wb') as out:
                    connected[i].set()
                    out.write(payload)
                    out.flush()
                    assert release.wait(5), 'test did not release open source'
            except BaseException as error:
                errors.append(error)
        def read():
            try:
                scan = ImageFileScan(
                    [str(p) for p in paths], IMAGE_SCHEMA, True, True, None,
                    32, 1000000, 0, None, None, source_concurrency=window
                )
                try:
                    batches.extend(scan)
                finally:
                    scan.close()
            except BaseException as error:
                errors.append(error)
        writers = [threading.Thread(target=write, args=(i,), daemon=True)
                   for i in range(window + 1)]
        for writer in writers:
            writer.start()
        consumer = threading.Thread(target=read, daemon=True)
        consumer.start()
        try:
            # The existing native pool has at least two workers, but its CPU/
            # container ceiling may be below W. Exact min(W, pool) capacity is
            # checked in Rust, without duplicating its topology probe in Python.
            for event in connected[:min(window, 2)]:
                assert event.wait(3), 'available source capacity was not admitted'
            assert not connected[-1].wait(0.1), 'admitted more than W unfinished sources'
            assert not batches, 'read returned before source EOF'
        finally:
            release.set()
            # Also retire readers/writers when an assertion fails, before the
            # child interpreter tears down native code or Python callbacks.
            consumer.join(3)
            for writer in writers:
                writer.join(1)
        assert not consumer.is_alive()
        assert not any(writer.is_alive() for writer in writers)
        assert not errors, errors
        assert sum(batch.num_rows for batch in batches) == window + 1
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), str(window)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX named pipes")
def test_native_image_close_stops_admission_and_observes_actual_retirement(tmp_path: Path) -> None:
    """A pending OS read stays owned after close; it retires when that read returns."""
    code = textwrap.dedent(
        """
        import io, os, sys, threading, time
        from pathlib import Path
        import chowder
        from PIL import Image
        from chowder._native import (
            ImageFileScan, _test_image_files_read, _test_image_tasks_in_flight,
        )
        from chowder.arrow.image_schema import IMAGE_SCHEMA

        root = Path(sys.argv[1])
        a, b, never = [root / f'{name}.png' for name in ('a', 'b', 'never')]
        for path in (a, b, never):
            os.mkfifo(path)
        buf = io.BytesIO()
        Image.new('RGB', (2, 3)).save(buf, 'PNG')
        payload = buf.getvalue()
        release, connected = threading.Event(), threading.Event()
        errors = []
        def write_a():
            try:
                with a.open('wb') as out:
                    out.write(payload)
                    out.flush()
                    connected.set()
                    assert release.wait(5)
            except BaseException as error:
                errors.append(error)
        def write_b():
            with b.open('wb') as out:
                out.write(payload)

        assert _test_image_tasks_in_flight() == 0
        _test_image_files_read(True)
        writers = [threading.Thread(target=fn, daemon=True) for fn in (write_a, write_b)]
        for writer in writers:
            writer.start()
        scan = ImageFileScan([str(a), str(b), str(never)], IMAGE_SCHEMA, True, True,
                             2, 32, 1000000, 0, None, None, source_concurrency=2)
        try:
            first = next(scan)
            assert first.column('source').to_pylist() == [str(b)]
            assert connected.wait(1)
            scan.close()
            assert list(scan) == []
            assert _test_image_tasks_in_flight() == 1, 'close falsely acknowledged a live read'
        finally:
            scan.close()
            release.set()
        for writer in writers:
            writer.join(1)
        deadline = time.monotonic() + 2
        while _test_image_tasks_in_flight() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not errors, errors
        assert not any(writer.is_alive() for writer in writers)
        assert _test_image_tasks_in_flight() == 0
        assert _test_image_files_read(False) == 2, 'close admitted another source'
        recovered = root / 'recovered.png'
        recovered.write_bytes(payload)
        with chowder.Engine(cache_dir=str(root / 'cache'), progress=False) as engine:
            assert engine.sql(f"SELECT * FROM '{recovered}'").to_arrow_table().num_rows == 1
        assert _test_image_tasks_in_flight() == 0
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_read_images_size_bytes_pushdown_local(tmp_path: Path) -> None:
    """`WHERE size_bytes < k` filters images by their ``stat`` size (mechanism #3, local). A big
    image is excluded; a small one survives."""
    _write_png(tmp_path / "small.png", 1, 1)
    Image.new("RGB", (200, 200), (9, 9, 9)).save(tmp_path / "big.png", "PNG")
    cutoff = ((tmp_path / "small.png").stat().st_size + (tmp_path / "big.png").stat().st_size) // 2
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                f"SELECT source FROM read_images('{tmp_path}/*.png') WHERE size_bytes < {cutoff}"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert [Path(r["source"]).name for r in rows] == ["small.png"]


def test_read_images_remote_s3_size_bytes_pushdown_skips_get(moto_s3, monkeypatch) -> None:
    """`WHERE size_bytes < k` over a REMOTE image glob skips GETting the out-of-range body: the size
    is read from the LISTING, so an excluded image is never fetched — even under a CONTENT
    projection that would otherwise download it (mechanism #3 + the listed size)."""
    s3, _s3fs = moto_s3
    small, big = _png_bytes(2, 2), _png_bytes(200, 200)
    s3.put_object(Bucket="docs", Key="imgs/small.png", Body=small)
    s3.put_object(Bucket="docs", Key="imgs/big.png", Body=big)
    cutoff = (len(small) + len(big)) // 2
    from chowder.arrow._producer import image as producer

    real = producer._concurrent_map
    fetched: list[str] = []

    def _spy(blobs, fn, **kwargs):
        def read(blob):
            fetched.append(blob.name)
            return fn(blob)

        yield from real(blobs, read, **kwargs)

    monkeypatch.setattr(producer, "_concurrent_map", _spy)
    with chowder.Engine() as engine:
        rows = (
            engine.sql(
                f"SELECT source, image FROM read_images('s3://docs/imgs/*.png') "
                f"WHERE size_bytes < {cutoff}"
            )
            .to_arrow_table()
            .to_pylist()
        )
    assert [Path(r["source"]).name for r in rows] == ["small.png"]
    assert all("big.png" not in name for name in fetched), "the oversize image was never GETted"


def test_read_images_row_count_is_projection_invariant_with_unreadable_file(
    tmp_path: Path,
) -> None:
    """The row count must never depend on the projection.
    A stats-ok file whose READ fails (permission denied — a stable state on shared corpora, not
    a race) previously vanished from content projections only: count(*) and SELECT source said
    3 while SELECT image said 2. It now emits an ERROR ROW (empty payload, probe error, STAT
    size), so all four spellings agree."""
    import os

    if os.geteuid() == 0:
        pytest.skip("chmod 000 does not block reads for root")
    _write_png(tmp_path / "ok.png", 2, 2)
    (tmp_path / "empty.png").write_bytes(b"")
    noperm = tmp_path / "noperm.png"
    _write_png(noperm, 3, 3)
    stat_size = noperm.stat().st_size
    noperm.chmod(0)
    try:
        with chowder.Engine() as engine:
            n = (
                engine.sql(f"SELECT count(*) AS n FROM read_images('{tmp_path}/*.png')")
                .to_arrow_table()
                .to_pylist()[0]["n"]
            )
            source_rows = (
                engine.sql(f"SELECT source FROM read_images('{tmp_path}/*.png')")
                .to_arrow_table()
                .num_rows
            )
            content = (
                engine.sql(
                    f"SELECT source, image, size_bytes, metadata "
                    f"FROM read_images('{tmp_path}/*.png')"
                )
                .to_arrow_table()
                .to_pylist()
            )
        assert n == source_rows == len(content) == 3, (
            "count(*), SELECT source, and SELECT image must agree over an unreadable file"
        )
        bad = {r["source"]: r for r in content}[str(noperm)]
        assert bad["image"] == b"", "the unreadable file's row carries an empty payload"
        assert bad["metadata"]["error"] is not None, "…and a visible probe error"
        assert bad["size_bytes"] == stat_size, (
            "size_bytes stays the STAT size (projection-invariant)"
        )
    finally:
        noperm.chmod(0o644)  # tmp_path cleanup must be able to unlink it
