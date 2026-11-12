"""Complete-result replay validates before publishing rows without retaining a source."""

from __future__ import annotations

import json
import os
import weakref

import pyarrow as pa
import pytest
from chowder._cache import _results as cache

SCHEMA = pa.schema([("image", pa.binary())])
DIGEST = "d" * 64


def write(root, payloads):
    cache.write(
        DIGEST,
        (pa.record_batch([[payload]], schema=SCHEMA) for payload in payloads),
        cache_dir=root,
        schema=SCHEMA,
    )


def test_verified_replay_releases_each_validation_batch(tmp_path, monkeypatch):
    write(tmp_path, [b"x" * 100_000] * 40)
    original = cache._ValidatedReader.__next__
    previous = None
    calls = 0

    def observe(reader):
        nonlocal previous, calls
        assert previous is None or previous() is None
        batch = original(reader)
        previous = weakref.ref(batch)
        calls += 1
        return batch

    with monkeypatch.context() as patch:
        patch.setattr(cache._ValidatedReader, "__next__", observe)
        reader = cache.open_verified_reader(DIGEST, cache_dir=tmp_path, schema=SCHEMA)
    assert calls == 40
    assert reader is not None
    with reader:
        assert sum(batch.num_rows for batch in reader) == 40


def test_corrupt_late_payload_never_exposes_a_prefix(tmp_path):
    write(tmp_path, [b"first", b"z" * 100_000])
    path = cache._cache_path(DIGEST, cache_dir=tmp_path)
    with path.open("r+b") as stream:
        stream.seek(-32, os.SEEK_END)
        value = stream.read(1)
        stream.seek(-1, os.SEEK_CUR)
        stream.write(bytes([value[0] ^ 1]))
    assert cache.open_verified_reader(DIGEST, cache_dir=tmp_path, schema=SCHEMA) is None


def test_validated_reader_pins_generation_across_path_replacement(tmp_path):
    write(tmp_path, [b"original"])
    path = cache._cache_path(DIGEST, cache_dir=tmp_path)
    reader = cache.open_verified_reader(DIGEST, cache_dir=tmp_path, schema=SCHEMA)
    assert reader is not None
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"not the validated generation")
    os.replace(replacement, path)
    with reader:
        assert reader.read_all().column("image").to_pylist() == [b"original"]


def test_validated_reader_survives_catalog_clear_without_resurrecting_entry(tmp_path):
    write(tmp_path, [b"original"])
    reader = cache.open_verified_reader(DIGEST, cache_dir=tmp_path, schema=SCHEMA)
    assert reader is not None
    cache._catalog(tmp_path).clear_json()
    assert cache.open_reader(DIGEST, cache_dir=tmp_path, schema=SCHEMA) is None
    with reader:
        assert reader.read_all().column("image").to_pylist() == [b"original"]
    assert json.loads(cache._catalog(tmp_path).status_json())["entries"] == 0


def test_validation_cancellation_closes_pinned_reader(tmp_path, monkeypatch):
    write(tmp_path, [b"a"] * 20)
    closed = []
    original = cache._ValidatedReader.close
    calls = 0

    def close(reader):
        original(reader)
        closed.append(reader._source.closed)

    def cancel():
        nonlocal calls
        calls += 1
        if calls == 5:
            raise InterruptedError("cancelled")

    # Cancellation deliberately uses a non-I/O exception: engine cancellation
    # must escape rather than being converted into a cache miss.
    def engine_cancel():
        try:
            cancel()
        except InterruptedError as error:
            raise RuntimeError("query cancelled") from error

    monkeypatch.setattr(cache._ValidatedReader, "close", close)
    with pytest.raises(RuntimeError, match="query cancelled"):
        cache.open_verified_reader(
            DIGEST, cache_dir=tmp_path, schema=SCHEMA, check_cancelled=engine_cancel
        )
    assert closed == [True]
    assert cache.open_reader(DIGEST, cache_dir=tmp_path, schema=SCHEMA) is not None


def test_verified_replay_empty_and_admission(tmp_path):
    write(tmp_path, [])
    assert (
        cache.open_verified_reader(DIGEST, cache_dir=tmp_path, schema=SCHEMA, max_bytes=1) is None
    )
    reader = cache.open_verified_reader(DIGEST, cache_dir=tmp_path, schema=SCHEMA)
    assert reader is not None
    with reader:
        assert list(reader) == []


def test_replay_read_admission_does_not_retire_a_valid_large_batch(tmp_path):
    write(tmp_path, [b"x" * 100_000])
    assert (
        cache.open_verified_reader(DIGEST, cache_dir=tmp_path, schema=SCHEMA, max_read_bytes=4096)
        is None
    )
    reader = cache.open_verified_reader(DIGEST, cache_dir=tmp_path, schema=SCHEMA)
    assert reader is not None
    with reader:
        assert reader.read_all().num_rows == 1
