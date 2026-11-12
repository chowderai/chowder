"""Unit tests for the content-addressed Arrow IPC cache.

The headline guard is the concurrency regression: a deterministic tmp
filename let two writers racing on the same digest interleave their IPC
bytes into a corrupt stream, which ``open_reader`` then silently treats
as a permanent miss. Each writer must use a unique tmp path so the last
catalog commit selects one coherent immutable stream.
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import closing

import pyarrow as pa
import pytest
from chowder._cache import _results as cache
from chowder._config import env_gib_bytes, env_gib_bytes_with_intent
from chowder._native import ResultCache
from chowder.arrow.schema import PAGE_SCHEMA

_DIGEST = "a" * 64


def test_rows_parsed_under_the_previous_pdfium_do_not_replay(tmp_path):
    """A PDFium upgrade changes returned values, so v18 rows (pypdfium2 5.9.0) are misses."""
    schema = pa.schema([("content", pa.string())])
    old = pa.record_batch([["parsed with pypdfium2 5.9.0"]], schema=schema)
    cache.write(_DIGEST, [old], cache_dir=tmp_path, schema=schema, version=18)
    assert cache.SCHEMA_VERSION >= 19
    assert cache.open_reader(_DIGEST, cache_dir=tmp_path, schema=schema) is None


def test_rows_parsed_before_ranked_font_weight_do_not_replay(tmp_path):
    """Ranked font weight changes heading labels and block boundaries, so v19 rows are misses."""
    schema = pa.schema([("content", pa.string())])
    old = pa.record_batch([["parsed with the declared font weight only"]], schema=schema)
    cache.write(_DIGEST, [old], cache_dir=tmp_path, schema=schema, version=19)
    assert cache.SCHEMA_VERSION >= 20
    assert cache.open_reader(_DIGEST, cache_dir=tmp_path, schema=schema) is None


def test_rows_parsed_before_the_side_label_rule_do_not_replay(tmp_path):
    """Side labels are no longer headings, so v20 rows are misses."""
    schema = pa.schema([("content", pa.string())])
    old = pa.record_batch([["## Seed"]], schema=schema)
    cache.write(_DIGEST, [old], cache_dir=tmp_path, schema=schema, version=20)
    assert cache.SCHEMA_VERSION >= 21
    assert cache.open_reader(_DIGEST, cache_dir=tmp_path, schema=schema) is None


def test_corrected_ocr_geometry_does_not_replay_prior_document_results(tmp_path):
    schema = pa.schema([("content", pa.string())])
    old = pa.record_batch([["prior geometry output"]], schema=schema)
    cache.write(_DIGEST, [old], cache_dir=tmp_path, schema=schema, version=13)
    assert cache.SCHEMA_VERSION >= 14
    assert cache.open_reader(_DIGEST, cache_dir=tmp_path, schema=schema) is None
    current = pa.record_batch([["corrected geometry output"]], schema=schema)
    cache.write(_DIGEST, [current], cache_dir=tmp_path, schema=schema)
    reader = cache.open_reader(_DIGEST, cache_dir=tmp_path, schema=schema)
    assert reader is not None
    with closing(reader):
        assert reader.read_all().column("content").to_pylist() == ["corrected geometry output"]


def test_incremental_sink_enforces_limit_before_writing(tmp_path):
    path = tmp_path / "bounded.payload"
    with cache._ChecksummedOutput(path, max_bytes=5) as sink:
        assert sink.write(b"1234") == 4
        with pytest.raises(OSError, match="staging limit"):
            sink.write(b"56")
        assert sink.payload_bytes == 4
    assert path.read_bytes() == b"1234"


@pytest.mark.parametrize("failure", ["exists", "missing_directory"])
def test_a_sink_whose_open_fails_is_finalized_silently(tmp_path, monkeypatch, failure):
    import gc
    import sys

    path = tmp_path / "staged.payload"
    if failure == "exists":
        path.write_bytes(b"")
    else:
        path = tmp_path / "vanished" / "staged.payload"
    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    # The open error reaches the caller (a cache miss) ...
    with pytest.raises(OSError):
        cache._ChecksummedOutput(path)
    # ... and finalizing the half-built sink reports nothing.
    gc.collect()
    assert unraisable == [], [str(u.exc_value) for u in unraisable]


def test_incremental_writer_abandonment_never_publishes(tmp_path):
    schema = pa.schema([("text", pa.string())])
    with cache.ExternalStreamWriter(cache_dir=tmp_path, schema=schema) as writer:
        writer.write_batch(pa.record_batch([["complete batch, incomplete source"]], schema=schema))
        staging = writer.path
        assert staging is not None and staging.exists()
        assert cache.open_reader(_DIGEST, cache_dir=tmp_path, schema=schema) is None
    assert not staging.exists()
    assert cache.open_reader(_DIGEST, cache_dir=tmp_path, schema=schema) is None


@pytest.mark.parametrize("ceiling", [None, 8192, 1024])
def test_incremental_writer_adopts_smaller_persisted_budget(tmp_path, monkeypatch, ceiling):
    monkeypatch.delenv("CHOWDER_CACHE_GB", raising=False)
    _owner = ResultCache(tmp_path, 4096)  # Retain the owner while testing policy adoption.
    schema = pa.schema([("text", pa.string())])
    with cache.ExternalStreamWriter(cache_dir=tmp_path, schema=schema, max_bytes=ceiling) as writer:
        assert writer.max_bytes == min(ceiling or 4096, 4096)
        with pytest.raises(OSError, match="staging limit"):
            writer.write_batch(pa.record_batch([["x" * 8192]], schema=schema))
        assert writer.sink.payload_bytes < 1024


def test_open_file_hash_and_later_consumer_share_the_pinned_file(tmp_path) -> None:
    import hashlib

    from chowder._native import _ByteSource

    source = tmp_path / "mutable.mp4"
    replacement = tmp_path / "replacement.mp4"
    source.write_bytes(b"first version")
    replacement.write_bytes(b"replacement")

    with open(source, "rb") as pinned:
        pinned.read(5)  # a prior probe may leave the shared descriptor at any offset
        digest = cache.sha256_of_open_file(pinned)
        assert pinned.tell() == 0
        os.replace(replacement, source)
        with (
            closing(_ByteSource.from_fd(pinned.fileno(), strict_identity=False)) as native,
            closing(native.open_reader(4096)) as consumer,
        ):
            payload = consumer.read(native.size)

    assert payload == b"first version"
    assert digest == hashlib.sha256(payload).hexdigest()


def test_range_cursors_are_independent_over_one_pinned_file(tmp_path) -> None:
    """Independent media cursors cannot inherit a sibling's position or close its source."""
    from chowder._native import _ByteSource

    source = tmp_path / "media.bin"
    source.write_bytes(b"complete payload")

    with open(source, "rb") as pinned, closing(_ByteSource.from_fd(pinned.fileno())) as native:
        with (
            closing(native.open_reader(4096)) as first,
            closing(native.open_reader(4096)) as second,
        ):
            assert first.read(9) == b"complete "
            assert second.read(native.size) == b"complete payload"
            assert first.read(native.size) == b"payload"
        assert not pinned.closed


def _batch(n_rows: int, *, content: str) -> pa.RecordBatch:
    """A valid ``PAGE_SCHEMA`` batch; ``content`` is padded so the stream
    spans several write() syscalls and a racing writer can interleave."""
    meta = {"routing": "FAST", "error": None, "n_chars": 10, "elapsed_s": 0.1, "cached": False}
    return pa.RecordBatch.from_pydict(
        {
            "source": ["/doc.pdf"] * n_rows,
            "page_number": list(range(1, n_rows + 1)),
            "page_count": [n_rows] * n_rows,
            "content": [content] * n_rows,
            "blocks": [[]] * n_rows,
            "has_table": [False] * n_rows,
            "has_image": [False] * n_rows,
            "has_ocr": [False] * n_rows,
            "incomplete": [False] * n_rows,
            "metadata": [meta] * n_rows,
        },
        schema=PAGE_SCHEMA,
    )


def _row_count(digest: str, *, cache_dir) -> int:
    reader = cache.open_reader(digest, cache_dir=cache_dir)
    assert reader is not None, "expected a cache hit"
    return sum(b.num_rows for b in reader)


def test_round_trip_and_no_stray_tmp(tmp_path) -> None:
    batches = [_batch(50, content="payload") for _ in range(4)]
    cache.write(_DIGEST, batches, cache_dir=tmp_path)

    assert _row_count(_DIGEST, cache_dir=tmp_path) == 200
    assert list(tmp_path.rglob("*.tmp")) == []


def test_concurrent_writes_same_digest_no_corruption(tmp_path) -> None:
    """Eight threads write the same digest at once. With a per-writer tmp
    path the final file is always a complete, single-writer stream; the
    old deterministic ``{digest}.arrow.tmp`` truncated under this race."""
    payloads = [[_batch(100, content=str(writer) * 2000) for _ in range(8)] for writer in range(8)]
    expected_rows = sum(b.num_rows for b in payloads[0])

    start = threading.Barrier(8)
    errors: list[BaseException] = []

    def _writer(writer: int) -> None:
        start.wait()
        try:
            cache.write(_DIGEST, payloads[writer], cache_dir=tmp_path)
        except BaseException as exc:  # test records the failure, never swallows it silently
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(writer,)) for writer in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    # Last writer wins cleanly: exactly one writer's rows, not an
    # interleaved/concatenated/truncated stream.
    reader = cache.open_reader(_DIGEST, cache_dir=tmp_path)
    assert reader is not None
    table = reader.read_all()
    assert table.num_rows == expected_rows
    contents = set(table.column("content").to_pylist())
    assert len(contents) == 1, "one complete publication must win; writer payloads cannot mix"
    assert len(list(tmp_path.rglob("*.arrow"))) == 1
    assert list(tmp_path.rglob("*.tmp")) == []


def test_cache_budget_parsing(monkeypatch) -> None:
    monkeypatch.delenv("CHOWDER_CACHE_GB", raising=False)
    assert env_gib_bytes("CHOWDER_CACHE_GB", 8.0) == 8 * (1 << 30)
    assert env_gib_bytes_with_intent("CHOWDER_CACHE_GB", 8.0) == (8 * (1 << 30), False)
    monkeypatch.setenv("CHOWDER_CACHE_GB", "0")
    assert env_gib_bytes("CHOWDER_CACHE_GB", 8.0) is None
    assert env_gib_bytes_with_intent("CHOWDER_CACHE_GB", 8.0) == (None, True)
    monkeypatch.setenv("CHOWDER_CACHE_GB", "2")
    assert env_gib_bytes("CHOWDER_CACHE_GB", 8.0) == 2 * (1 << 30)
    monkeypatch.setenv("CHOWDER_CACHE_GB", "junk")
    with pytest.warns(RuntimeWarning, match="CHOWDER_CACHE_GB='junk'"):
        assert env_gib_bytes("CHOWDER_CACHE_GB", 8.0) == 8 * (1 << 30)
        assert env_gib_bytes_with_intent("CHOWDER_CACHE_GB", 8.0) == (8 * (1 << 30), False)


def test_write_evicts_oldest_when_over_cap(tmp_path, monkeypatch) -> None:
    """With CHOWDER_CACHE_GB set, writing a new entry evicts under the shared catalog cap — so a
    client streaming unique blobs can't grow the cache without bound."""
    batches = [_batch(50, content="x" * 4000)]
    cache.write("a" * 64, batches, cache_dir=tmp_path)
    a_path = cache._cache_path("a" * 64, cache_dir=tmp_path)
    entry_size = a_path.stat().st_size
    time.sleep(0.002)  # make the catalog access epoch unambiguously older
    # Cap holds ~1.5 entries: writing B (newer) must evict A.
    monkeypatch.setenv("CHOWDER_CACHE_GB", str(entry_size * 1.5 / (1 << 30)))
    owner = ResultCache(tmp_path, env_gib_bytes("CHOWDER_CACHE_GB", 8.0))

    cache.write("b" * 64, batches, cache_dir=tmp_path, _result_cache=owner)
    assert not a_path.exists()
    assert cache.open_reader("a" * 64, cache_dir=tmp_path) is None
    assert cache.open_reader("b" * 64, cache_dir=tmp_path) is not None


def test_streaming_many_entries_stays_bounded(tmp_path, monkeypatch) -> None:
    """Catalog enforcement keeps many unique entries bounded near the shared low-water target
    without scanning the payload tree on each write."""
    batches = [_batch(50, content="x" * 4000)]
    cache.write("0" * 64, batches, cache_dir=tmp_path)
    entry_size = cache._cache_path("0" * 64, cache_dir=tmp_path).stat().st_size
    monkeypatch.setenv("CHOWDER_CACHE_GB", str(entry_size * 5 / (1 << 30)))  # cap ≈ 5 entries
    owner = ResultCache(tmp_path, env_gib_bytes("CHOWDER_CACHE_GB", 8.0))

    for i in range(1, 31):
        cache.write(f"{i:064d}", batches, cache_dir=tmp_path, _result_cache=owner)

    entries = list(tmp_path.rglob("*.arrow"))
    total = sum(p.stat().st_size for p in entries)
    assert total <= entry_size * 6, f"cache blew past the cap: {total} > {entry_size * 6}"
    assert len(entries) < 10, f"cache grew unbounded ({len(entries)} entries) — enforcement failed"
    assert len(entries) >= 3, "the cap holds several entries; it shouldn't collapse to ~0"


def test_uri_index_roundtrip(tmp_path) -> None:
    """A recorded (uri, version) maps back to its content digest; a different version misses."""
    digest = "c" * 64
    cache.uri_index_put("s3://b/x.pdf", "etag-1", digest, cache_dir=tmp_path)
    assert cache.uri_index_get("s3://b/x.pdf", "etag-1", cache_dir=tmp_path) == digest
    assert cache.uri_index_get("s3://b/x.pdf", "etag-2", cache_dir=tmp_path) is None
    assert cache.uri_index_get("s3://b/other.pdf", "etag-1", cache_dir=tmp_path) is None


def test_uri_index_miss_on_absent(tmp_path) -> None:
    assert cache.uri_index_get("s3://b/never.pdf", "v", cache_dir=tmp_path) is None


def test_uri_index_malformed_entry_is_miss(tmp_path) -> None:
    """A corrupt catalog hint (not a 64-hex digest) reads as a miss, not a crash."""
    catalog = ResultCache(tmp_path, None)
    catalog.hint_put(
        cache._URI_INDEX_NAMESPACE,
        cache._uri_identity("s3://b/x.pdf", "v"),
        "not-a-digest",
    )
    assert cache.uri_index_get("s3://b/x.pdf", "v", cache_dir=tmp_path) is None


def test_external_file_without_catalog_membership_is_not_a_hit(tmp_path) -> None:
    """Blob-directory presence never defines live cache membership."""
    path = cache._cache_path(_DIGEST, cache_dir=tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not even Arrow")
    assert cache.open_reader(_DIGEST, cache_dir=tmp_path) is None


def test_same_size_payload_corruption_retires_catalog_entry(tmp_path) -> None:
    batches = [_batch(5, content="payload")]
    cache.write(_DIGEST, batches, cache_dir=tmp_path)
    path = cache._cache_path(_DIGEST, cache_dir=tmp_path)
    payload = bytearray(path.read_bytes())
    payload[len(payload) // 2] ^= 1
    path.write_bytes(payload)  # preserve registered length; only the checksum can catch this seam

    reader = cache.open_reader(_DIGEST, cache_dir=tmp_path)
    if reader is not None:
        with pytest.raises((OSError, pa.ArrowInvalid)):
            reader.read_all()
    assert cache.open_reader(_DIGEST, cache_dir=tmp_path) is None


def test_open_time_corruption_retires_catalog_entry_once(tmp_path, monkeypatch) -> None:
    """Checksum failure during Arrow's header probe and its resulting open error share one
    idempotent retirement owner rather than committing two catalog removals."""
    payload = b"corrupt Arrow header"
    path = tmp_path / "payload.arrow"
    path.write_bytes(payload)

    class _Catalog:
        def __init__(self) -> None:
            self.removals = 0

        def lookup_external(self, namespace, version, digest):
            return path, len(payload), "0" * 64, "blobs/corrupt.arrow"

        def retire_external_if_locator(self, namespace, version, digest, locator) -> None:
            self.removals += 1

    catalog = _Catalog()
    monkeypatch.setattr(cache, "_catalog", lambda *_args, **_kwargs: catalog)

    def _read_header_then_fail(source):
        source.read()  # checksum mismatch retires here before Arrow surfaces its open failure
        raise AssertionError("the checksum mismatch must abort the read")

    monkeypatch.setattr(cache.ipc, "open_stream", _read_header_then_fail)

    assert cache.open_reader(_DIGEST, cache_dir=tmp_path) is None
    assert catalog.removals == 1


def test_transient_open_error_is_a_miss_without_retirement(tmp_path, monkeypatch) -> None:
    payload = b"valid bytes temporarily unavailable"
    path = tmp_path / "payload.arrow"
    path.write_bytes(payload)

    class _Catalog:
        def __init__(self) -> None:
            self.removals = 0

        def lookup_external(self, namespace, version, digest):
            return path, len(payload), "0" * 64, "blobs/valid.arrow"

        def retire_external_if_locator(self, namespace, version, digest, locator) -> None:
            self.removals += 1

    catalog = _Catalog()
    monkeypatch.setattr(cache, "_catalog", lambda *_args, **_kwargs: catalog)

    class _UnavailableInput:
        def __init__(self, *_args, **_kwargs) -> None:
            raise PermissionError("temporary cache mount failure")

    monkeypatch.setattr(cache, "_ChecksummedInput", _UnavailableInput)
    assert cache.open_reader(_DIGEST, cache_dir=tmp_path) is None
    assert catalog.removals == 0


def test_clear_removes_uri_index(tmp_path) -> None:
    cache.uri_index_put("s3://b/x.pdf", "v", "d" * 64, cache_dir=tmp_path)
    assert cache.uri_index_get("s3://b/x.pdf", "v", cache_dir=tmp_path) is not None
    cache.clear(cache_dir=tmp_path)
    assert cache.uri_index_get("s3://b/x.pdf", "v", cache_dir=tmp_path) is None


def test_custom_schema_namespace_version_round_trips_and_isolates(tmp_path) -> None:
    """The cache generalizes past documents: a caller supplying an explicit schema + namespace +
    version (the read_videos/read_audio transcript cache) round-trips, and its keyspace is ISOLATED
    from the document cache and from other versions of the same namespace."""
    seg_schema = pa.schema(
        [("start_s", pa.float64()), ("end_s", pa.float64()), ("text", pa.string())]
    )
    batch = pa.RecordBatch.from_arrays(
        [pa.array([0.0, 2.0]), pa.array([2.0, 4.0]), pa.array(["a", "b"])], schema=seg_schema
    )
    cache.write(
        _DIGEST, [batch], cache_dir=tmp_path, schema=seg_schema, namespace="transcript", version=1
    )

    reader = cache.open_reader(
        _DIGEST, cache_dir=tmp_path, schema=seg_schema, namespace="transcript", version=1
    )
    assert reader is not None
    assert reader.read_all().column("text").to_pylist() == ["a", "b"]

    # Same digest under the DOCUMENT keyspace (default namespace/schema) must miss — the transcript
    # entry lives at a different path and its schema wouldn't match PAGE_SCHEMA anyway.
    assert cache.open_reader(_DIGEST, cache_dir=tmp_path) is None
    # A version bump for the SAME namespace is a clean miss (independent invalidation).
    assert (
        cache.open_reader(
            _DIGEST, cache_dir=tmp_path, schema=seg_schema, namespace="transcript", version=2
        )
        is None
    )
    # Logical catalog clear removes every namespace and its registered external payloads.
    cache.clear(cache_dir=tmp_path)
    assert (
        cache.open_reader(
            _DIGEST, cache_dir=tmp_path, schema=seg_schema, namespace="transcript", version=1
        )
        is None
    )
