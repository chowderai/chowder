"""Document cache probes reuse native Source I/O without changing digest authority."""

import hashlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

import pytest
from chowder._cancel import (
    QueryCancelledError,
    QueryCancelToken,
    bind_cancel_token,
    reset_cancel_token,
)
from chowder._native import (
    CacheReplayPass,
    ParseUnitFeed,
    SkeletonBatches,
    _SourceStopToken,
    sha256_of_file,
)


@pytest.mark.parametrize(
    "error_type", [RuntimeError, QueryCancelledError, KeyboardInterrupt, SystemExit]
)
def test_parse_feed_never_indexes_a_source_under_a_failed_unit_id(
    tmp_path, monkeypatch, error_type
):
    import uuid

    path = tmp_path / "source.pdf"
    path.write_bytes(b"source bytes; decoding is not part of feed admission")
    index = {}
    feed = ParseUnitFeed([str(path)], index, None, None, 1024)

    def fail():
        raise error_type("unit identity unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(uuid, "uuid4", fail)
        with pytest.raises(error_type, match="unit identity unavailable"):
            next(feed)
    assert index == {}, "no source may publish under an empty or fabricated ID"
    recovered = next(ParseUnitFeed([str(path)], index, None, None, 1024))
    assert recovered.unit_id in index
    assert recovered.unit_id


@pytest.mark.parametrize("reader", ["cache", "parse", "metadata"])
def test_document_precancel_precedes_missing_source_skip(tmp_path, reader):
    path = str(tmp_path / "missing.pdf")
    if reader == "cache":
        feed = CacheReplayPass(path, ["content"], tmp_path, 1024)
    elif reader == "parse":
        feed = ParseUnitFeed([path], {}, None, None, 1024)
    else:
        feed = SkeletonBatches([path], ["page_number"], None, 10, 1024)
    token = QueryCancelToken()
    token.cancel()
    binding = bind_cancel_token(token)
    try:
        with pytest.raises(QueryCancelledError):
            next(feed)
    finally:
        reset_cancel_token(binding)


def test_document_cache_pass_does_not_turn_hash_cancellation_into_a_miss(tmp_path, monkeypatch):
    from chowder.arrow._producer import document

    path = tmp_path / "document.pdf"
    payload = b"document source bytes"
    path.write_bytes(payload)
    probed = []

    def miss(digest, **kwargs):
        probed.append(digest)
        return None

    monkeypatch.setattr(document, "_replay_cached_doc", miss)
    stop = QueryCancelToken()
    stop.cancel()
    binding = bind_cancel_token(stop)
    cancelled = CacheReplayPass(str(path), ["content"], tmp_path, 1024)
    try:
        with pytest.raises(QueryCancelledError):
            next(cancelled)
    finally:
        reset_cancel_token(binding)
    assert probed == []
    assert not cancelled.missed

    recovered = CacheReplayPass(str(path), ["content"], tmp_path, 1024)
    assert list(recovered) == []
    digest = hashlib.sha256(payload).hexdigest()
    assert recovered.missed
    assert probed == [digest]


def test_document_cache_pass_keeps_ordinary_hash_io_error_skip_policy(
    tmp_path, monkeypatch, caplog
):
    from chowder.arrow._producer import document

    path = tmp_path / "document.pdf"
    path.write_bytes(b"document source bytes")

    def unavailable(path):
        raise OSError("source became unreadable")

    monkeypatch.setattr(document._cache, "sha256_of_file", unavailable)
    replay = CacheReplayPass(str(path), ["content"], tmp_path, 1024)
    assert list(replay) == []
    assert not replay.missed
    assert "source became unreadable" in caplog.text


@pytest.mark.parametrize("cached", [None, [], ["first batch", "second batch"]])
def test_single_source_cache_probe_runs_once_and_distinguishes_empty_hit(
    tmp_path, monkeypatch, cached
):
    from chowder.arrow._producer import document

    path = tmp_path / "document.pdf"
    path.write_bytes(b"source")
    probed = []

    def replay(digest, **kwargs):
        probed.append(digest)
        return cached

    monkeypatch.setattr(document, "_replay_cached_doc", replay)
    probe = CacheReplayPass(str(path), ["content"], tmp_path, 1024)
    expected = [] if cached is None else [(str(path), batch) for batch in cached or [None]]
    assert list(probe) == expected
    assert probe.missed is (cached is None)
    assert list(probe) == []
    assert probed == [hashlib.sha256(b"source").hexdigest()]
    assert not hasattr(probe, "emitted")
    assert not hasattr(probe, "misses")


@pytest.mark.parametrize("owner, cancel", [(QueryCancelToken, "cancel"), (_SourceStopToken, "set")])
def test_document_hash_precancel_skips_open_and_new_execution_recovers(tmp_path, owner, cancel):
    path = tmp_path / "document.pdf"
    stop = owner()
    getattr(stop, cancel)()
    binding = bind_cancel_token(stop)
    try:
        with pytest.raises(QueryCancelledError):
            sha256_of_file(path)  # Must not become a missing-file OSError.
    finally:
        reset_cancel_token(binding)
    payload = b"same document bytes" * 100_000
    path.write_bytes(payload)
    assert sha256_of_file(path) == hashlib.sha256(payload).hexdigest()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires a POSIX FIFO")
def test_document_hash_stop_during_read_cannot_return_partial_or_complete_digest(tmp_path):
    path = tmp_path / "held.pdf"
    os.mkfifo(path)
    entered = threading.Event()
    release = threading.Event()
    stop = QueryCancelToken()

    def writer():
        with path.open("wb", buffering=0) as stream:
            entered.set()
            assert release.wait(5), "test did not release the pending filesystem read"
            # Cancellation does not forcibly terminate a kernel read. Let it
            # return; the native safe point must then reject digest publication.
            # The stop may be observed before the pending read starts.
            with suppress(BrokenPipeError):
                stream.write(b"document bytes")

    def reader():
        binding = bind_cancel_token(stop)
        try:
            return sha256_of_file(path)
        finally:
            reset_cancel_token(binding)

    with ThreadPoolExecutor(max_workers=2) as pool:
        writing = pool.submit(writer)
        reading = pool.submit(reader)
        try:
            assert entered.wait(3)
            stop.cancel()
            release.set()
            with pytest.raises(QueryCancelledError):
                reading.result(timeout=3)
            writing.result(timeout=3)
        finally:
            release.set()
