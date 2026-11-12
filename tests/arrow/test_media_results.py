"""Complete-source storage reuses the document URI index and unified result budget."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pyarrow as pa
import pytest
from chowder._cache import _results as cache
from chowder.arrow._producer.media_cache import SourceDigest
from chowder.arrow._producer.media_results import SourceResultCache

SCHEMA = pa.schema([("image", pa.binary()), ("transcript", pa.string())])
PAYLOAD = b"0123456789"


def make(root, *, payload=PAYLOAD, version="v1", schema=SCHEMA, output="model-a", identity="video"):
    reads = []

    def read(offset, length):
        reads.append((offset, length))
        return payload[offset : offset + length]

    source = SourceDigest(read, len(payload), lambda: None)
    result = SourceResultCache(
        name="hf://bucket/video.mp4",
        source=source,
        source_version=version,
        identity=identity,
        schema=schema,
        full_schema=SCHEMA,
        cache_dir=root,
        candidates=lambda: (output,),
        effective=lambda: output,
    )
    return SimpleNamespace(cache=result, reads=reads, source=source)


def publish(candidate):
    with candidate.cache:
        candidate.cache.append(pa.record_batch([[b"jpeg"], ["spoken words"]], schema=SCHEMA))
        assert candidate.cache.complete()


def test_version_hit_reuses_document_index_without_source_content(tmp_path):
    cold = make(tmp_path)
    assert cold.cache.read() is None
    assert cold.reads == []  # No full-file pre-read on a cold miss.
    cold.source.read_at(0, 4)
    cold.source.read_at(8, 2)  # Out-of-order reads cannot be hashed in arrival order.
    publish(cold)
    assert cache.uri_index_get("hf://bucket/video.mp4", "v1", cache_dir=tmp_path) == (
        hashlib.sha256(PAYLOAD).hexdigest()
    )
    assert cold.reads == [(0, 4), (8, 2), (4, 6)]
    warm = make(tmp_path)
    reader = warm.cache.read()
    assert reader is not None
    with reader:
        assert reader.read_all().column("image").to_pylist() == [b"jpeg"]
    assert warm.reads == []


def test_unversioned_sources_rehash_before_replay(tmp_path):
    publish(make(tmp_path, version=None))
    warm = make(tmp_path, version=None)
    with warm.cache.read() as reader:
        assert reader.read_all().num_rows == 1
    assert warm.reads == [(0, 10)]
    changed = make(tmp_path, version=None, payload=b"changed!!!")
    assert changed.cache.read() is None
    assert changed.reads == [(0, 10)]


def test_pre_provenance_fix_complete_results_are_not_replayed(tmp_path, monkeypatch):
    from chowder.arrow._producer import media_results

    with monkeypatch.context() as old:
        old.setattr(media_results, "VERSION", 1)
        publish(make(tmp_path))
    candidate = make(tmp_path)
    assert candidate.cache.read() is None
    assert candidate.reads == []
    publish(candidate)
    reader = make(tmp_path).cache.read()
    assert reader is not None
    reader.close()


def test_reverted_source_reuses_verified_content_despite_stale_locator(tmp_path):
    for payload, text in ((PAYLOAD, "version A"), (b"otherbytes", "version B")):
        candidate = make(tmp_path, version=None, payload=payload)
        with candidate.cache:
            candidate.cache.append(pa.record_batch([[b"jpeg"], [text]], schema=SCHEMA))
            assert candidate.cache.complete()

    # Both payloads exist, but the source-name locator last recorded B.
    reverted = make(tmp_path, version=None)
    reader = reverted.cache.read()
    assert reader is not None
    with reader:
        assert reader.read_all().column("transcript").to_pylist() == ["version A"]
    assert reverted.reads == [(0, len(PAYLOAD))]
    assert reverted.cache.output_used == "model-a"


def test_version_and_model_and_settings_invalidate(tmp_path):
    publish(make(tmp_path))
    for candidate in (
        make(tmp_path, version="v2"),
        make(tmp_path, output="model-b"),
        make(tmp_path, identity="other-sampling"),
    ):
        assert candidate.cache.read() is None
        assert candidate.reads == []


def test_full_entry_covers_narrower_projection_but_not_reverse(tmp_path):
    publish(make(tmp_path))
    narrow = make(tmp_path, schema=pa.schema([SCHEMA.field("image")]))
    with narrow.cache.read() as reader:
        assert reader.schema == SCHEMA  # Caller selects the requested coverage.
    other_root = tmp_path / "narrow-only"
    narrow = make(other_root, schema=pa.schema([SCHEMA.field("image")]))
    with narrow.cache:
        narrow.cache.append(pa.record_batch([[b"jpeg"]], schema=narrow.cache.schema))
        assert narrow.cache.complete()
    assert make(other_root).cache.read() is None


@pytest.mark.parametrize("accelerator", ["cpu", "cuda"])
def test_resource_planning_changes_replay_complete_media_results(
    tmp_path, monkeypatch, accelerator
):
    from dataclasses import replace

    from chowder.arrow._producer import media_stream
    from chowder.runtime import hardware

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    profile = replace(hardware.planning_hardware(), accelerator=accelerator)
    monkeypatch.setattr(hardware, "planning_hardware", lambda: profile)
    publish(make(tmp_path, identity=media_stream.result_output_identity()))
    profile = replace(profile, host_signature="another-host", cpu_count=2, ram_bytes=1 << 30)
    warm = make(tmp_path, identity=media_stream.result_output_identity())
    reader = warm.cache.read()
    assert reader is not None
    with reader:
        assert reader.read_all().column("transcript").to_pylist() == ["spoken words"]
    assert warm.reads == []


def test_partial_abandonment_does_not_hash_or_publish(tmp_path):
    candidate = make(tmp_path)
    with candidate.cache:
        candidate.cache.append(pa.record_batch([[b"jpeg"], ["partial"]], schema=SCHEMA))
    assert candidate.reads == []
    assert make(tmp_path).cache.read() is None
    assert cache.uri_index_get("hf://bucket/video.mp4", "v1", cache_dir=tmp_path) is None


def test_schema_change_never_replays_incompatible_payload(tmp_path):
    publish(make(tmp_path))
    changed = make(
        tmp_path, schema=pa.schema([("image", pa.string()), ("transcript", pa.string())])
    )
    assert changed.cache.read() is None


def test_staging_admission_declines_without_hashing_source(tmp_path, monkeypatch):
    from chowder.arrow._producer import media_results

    monkeypatch.setattr(media_results, "MAX_STAGING_BYTES", 1)
    candidate = make(tmp_path)
    with candidate.cache:
        candidate.cache.append(pa.record_batch([[b"jpeg"], ["speech"]], schema=SCHEMA))
        assert not candidate.cache.complete()
    assert candidate.reads == []
    assert make(tmp_path).cache.read() is None


def test_source_change_during_completion_never_publishes(tmp_path):
    candidate = make(tmp_path)

    def changed():
        raise OSError("source changed")

    candidate.source.validate = changed
    with candidate.cache:
        candidate.cache.append(pa.record_batch([[b"jpeg"], ["speech"]], schema=SCHEMA))
        with pytest.raises(OSError, match="source changed"):
            candidate.cache.complete()
    assert make(tmp_path).cache.read() is None


@pytest.mark.parametrize("miss", ["payload", "model", "settings", "schema"])
def test_unversioned_incompatible_or_missing_payload_does_not_read_source(tmp_path, miss):
    publish(make(tmp_path, version=None))
    options = {"version": None}
    if miss == "payload":
        for payload in tmp_path.rglob("*.arrow"):
            payload.unlink()  # Retain the hint/catalog entry to exercise stale membership.
    elif miss == "model":
        options["output"] = "different-model"
    elif miss == "settings":
        options["identity"] = "different-settings"
    else:
        options["schema"] = pa.schema([("image", pa.string()), ("transcript", pa.string())])
    candidate = make(tmp_path, **options)
    assert candidate.cache.read() is None
    assert candidate.reads == []


def test_source_verification_failure_closes_complete_payload(tmp_path, monkeypatch):
    publish(make(tmp_path, version=None))
    candidate = make(tmp_path, version=None)
    closed = []
    original = cache._ValidatedReader.close

    def close(reader):
        original(reader)
        closed.append(reader._source.closed)

    def failed():
        raise OSError("source verification failed")

    monkeypatch.setattr(cache._ValidatedReader, "close", close)
    candidate.source.verify = failed
    with pytest.raises(OSError, match="source verification failed"):
        candidate.cache.read()
    assert closed == [True]


@pytest.mark.parametrize("encoder", range(4))
def test_result_identity_tracks_jpeg_encoder(monkeypatch, encoder):
    import chowder._native as native
    from chowder.arrow._producer import media_stream

    identity = media_stream.result_output_identity
    before = identity()
    changed = list(native._video_encoder_identity())
    changed[encoder] = "changed-codec-component"
    monkeypatch.setattr(native, "_video_encoder_identity", lambda: tuple(changed))
    assert identity() != before
