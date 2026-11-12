"""Complete native-window cache replay, real bounded decode, deterministic ASR."""

import contextlib
import io
import threading
import wave
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest
from chowder._cancel import QueryCancelledError, bind_cancel_token, reset_cancel_token
from chowder.arrow._producer import media_cache, media_stream
from chowder.arrow._producer.media._scan import _media_scan


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    payload = io.BytesIO()
    with wave.open(payload, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(np.zeros(70 * 16000, dtype="<i2").tobytes())
    data = payload.getvalue()
    calls = []
    plan = SimpleNamespace(
        resident=SimpleNamespace(runtime=SimpleNamespace(binary_fingerprint="verified"))
    )
    runtime = SimpleNamespace(
        resolve=lambda _: plan,
        cache_request_identity=lambda: "request",
        output_identity=lambda _: "exact-output",
        cache_candidate_identities=lambda _: ("exact-output",),
        effective_media_window=lambda _: 1,
    )

    class Session:
        def run(self, pcm, left, eof, cancel):
            assert not cancel()
            calls.append(len(pcm))
            return [(1, 2, "speech")], min(480000, len(pcm) // 4 - left)

        def close(self):
            pass

    def run(
        window=5,
        limit=None,
        source="source-version",
        validate=lambda: None,
        payload=None,
        native=False,
    ):
        raw = data if payload is None else payload
        native_audio = None

        def read(offset, length):
            return raw[offset : offset + length]

        if native:
            from chowder._native import _ByteSource

            path = tmp_path / "native.wav"
            path.write_bytes(raw)
            with path.open("rb") as stream:
                owned = _ByteSource.from_fd(stream.fileno())
            native_audio = media_stream.NativeMediaSource(owned, 64 * 1024)
            read = owned.read_at
            original_validate = validate

            def validate():
                original_validate()
                owned.validate()

        scan = _media_scan(
            "audio",
            columns=["window_number", "transcript"],
            limit=limit,
            filters=None,
            window_s=window,
            max_batch_rows=32,
            whisper_runtime=runtime,
        )
        return media_stream.source_batches(
            read,
            len(raw),
            "clip",
            "audio",
            scan,
            SimpleNamespace(native_windows=Session),
            source_identity=source,
            validate_source=validate,
            cache_dir=tmp_path,
            native_media=native_audio,
        )

    run.runtime = runtime
    run.session = Session
    run.plan = plan
    run.data = data
    return run, calls, tmp_path


def texts(batches):
    return [
        segment
        for row in pa.Table.from_batches(list(batches)).to_pylist()
        for segment in row["transcript"]
    ]


def test_complete_stream_replays_without_decode_and_rebuckets(pipeline, monkeypatch):
    run, calls, _ = pipeline
    cold = texts(run())
    assert len(calls) == 3
    monkeypatch.setattr(
        media_stream.NativeMediaSource,
        "blocks",
        lambda *_: pytest.fail("cache replay decoded audio"),
    )
    assert texts(run(window=7)) == cold
    assert len(calls) == 3


def test_completed_replay_validates_checksum_before_exposing_rows(pipeline, monkeypatch):
    run, calls, _ = pipeline
    expected = texts(run())
    states = []
    original = media_cache.cache._ChecksummedInput.close

    def observe_close(reader):
        states.append(reader._validated)
        original(reader)

    monkeypatch.setattr(media_cache.cache._ChecksummedInput, "close", observe_close)
    assert texts(run()) == expected
    assert len(calls) == 3
    assert states and all(states), "successful replay bypassed payload checksum validation"


def test_underreported_duration_does_not_publish_a_partial_source_cache(pipeline, monkeypatch):
    run, calls, root = pipeline
    # Simulate container metadata shorter than actual decodable PCM. Do not drain
    # an unrequested tail merely to make caching succeed.
    native_source = media_stream.NativeMediaSource

    def short_metadata(source, readahead):
        actual = native_source(source, readahead)
        return SimpleNamespace(
            source=SimpleNamespace(probe_audio=lambda *_args, **_kwargs: (5.0, 0.0)),
            readahead=readahead,
            blocks=actual.blocks,
        )

    monkeypatch.setattr(media_stream, "NativeMediaSource", short_metadata)
    rows = pa.Table.from_batches(list(run())).to_pylist()
    assert len(rows) == 1 and rows[0]["transcript"]
    assert len(calls) == 1
    assert not list(root.rglob("*.arrow")), "partial decode must never become a complete hit"
    assert pa.Table.from_batches(list(run())).to_pylist() == rows
    assert len(calls) == 2


def test_late_cache_read_error_is_a_miss_before_result_publication(pipeline, monkeypatch):
    run, calls, _ = pipeline
    expected = texts(run())
    original = media_cache.cache._ValidatedReader.__next__
    reads = 0

    def fail_second(reader):
        nonlocal reads
        reads += 1
        if reads == 2:
            raise OSError("injected late cache read failure")
        return original(reader)

    monkeypatch.setattr(media_cache.cache._ValidatedReader, "__next__", fail_second)
    monkeypatch.setattr(
        media_cache.SourceDigest, "verify", lambda _: pytest.fail("invalid cache verified source")
    )
    assert texts(run()) == expected
    assert len(calls) == 6, "cache failure must recompute rather than expose a partial replay"


def test_corrupt_cached_text_is_never_published(pipeline, monkeypatch):
    run, calls, root = pipeline
    expected = texts(run())
    payloads = list(root.rglob("*.arrow"))
    assert len(payloads) == 1
    payload = payloads[0].read_bytes()
    assert b"speech" in payload
    payloads[0].write_bytes(payload.replace(b"speech", b"damage", 1))
    monkeypatch.setattr(
        media_cache.SourceDigest, "verify", lambda _: pytest.fail("corrupt cache verified source")
    )
    assert texts(run()) == expected
    assert len(calls) == 6


@pytest.mark.parametrize(
    "change",
    [
        {"start": float("nan")},
        {"stop": 0.0},
        {"origin": -1.0},
        {"segments": None},
        {"segments": [None]},
        {"segments": [{"start": 1.0, "end": 0.0, "text": "bad"}]},
        {"segments": [{"start": 0.0, "end": 1.0, "text": None}]},
    ],
)
def test_invalid_cached_window_is_a_miss_before_publication(pipeline, monkeypatch, change):
    run, calls, _ = pipeline
    expected = texts(run())
    original = media_cache.cache._ValidatedReader.__next__

    def invalid(reader):
        batch = original(reader)
        row = batch.to_pylist()[0] | change
        return pa.RecordBatch.from_pylist([row], schema=media_cache.SCHEMA)

    monkeypatch.setattr(media_cache.cache._ValidatedReader, "__next__", invalid)
    monkeypatch.setattr(
        media_cache.SourceDigest, "verify", lambda _: pytest.fail("invalid cache verified source")
    )
    assert texts(run()) == expected
    assert len(calls) == 6


def test_cached_payload_admission_rejection_is_a_miss(pipeline, monkeypatch):
    run, calls, _ = pipeline
    expected = texts(run())
    monkeypatch.setattr(media_cache, "MAX_STAGING_BYTES", 512)
    monkeypatch.setattr(
        media_cache.SourceDigest, "verify", lambda _: pytest.fail("source verified")
    )
    assert texts(run()) == expected
    assert len(calls) == 6


def test_evicted_payload_does_not_verify_source(pipeline, monkeypatch):
    run, calls, _ = pipeline
    expected = texts(run())
    monkeypatch.setattr(media_cache.cache, "open_reader", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        media_cache.SourceDigest, "verify", lambda _: pytest.fail("source verified")
    )
    assert texts(run()) == expected
    assert len(calls) == 6


def test_trailing_moov_with_skipped_padding_declines_cache_without_extra_reads(
    pipeline, monkeypatch
):
    from tests.arrow.test_media_stream import make_video

    run, calls, root = pipeline
    path = root / "trailing-moov.mp4"
    make_video(path, seconds=65)
    raw = path.read_bytes()
    # Insert a legal free box before the trailing moov. Packet offsets stay valid;
    # the decoder has no reason to consume this large padding region.
    offset = 0
    while raw[offset + 4 : offset + 8] != b"moov":
        size = int.from_bytes(raw[offset : offset + 4], "big")
        assert size >= 8
        offset += size
        assert offset < len(raw)
    assert b"mdat" in raw[:offset]
    padding_size = 256 * 1024
    payload = (
        raw[:offset]
        + padding_size.to_bytes(4, "big")
        + b"free"
        + bytes(padding_size - 8)
        + raw[offset:]
    )
    monkeypatch.setattr(
        media_cache.SourceDigest, "verify", lambda _: pytest.fail("extra source pass")
    )
    first = texts(run(payload=payload))
    cold_calls = len(calls)
    assert first and cold_calls > 0
    assert not list(root.rglob("*.arrow"))
    assert texts(run(payload=payload)) == first
    assert len(calls) == 2 * cold_calls


@pytest.mark.parametrize("failure", ["mismatch", "source", "cancel"])
def test_source_verification_exit_closes_cache_reader(pipeline, monkeypatch, failure):
    run, calls, _ = pipeline
    expected = texts(run())
    closed = []
    original = media_cache.cache._ValidatedReader.close

    def close(reader):
        closed.append(True)
        original(reader)

    def verify(_):
        if failure == "source":
            raise OSError("source verification failed")
        if failure == "cancel":
            raise QueryCancelledError("cancelled")
        return "different digest"

    monkeypatch.setattr(media_cache.cache._ValidatedReader, "close", close)
    monkeypatch.setattr(media_cache.SourceDigest, "verify", verify)
    if failure == "mismatch":
        assert texts(run()) == expected
        assert len(calls) == 6
    else:
        error = OSError if failure == "source" else QueryCancelledError
        with pytest.raises(error):
            texts(run())
        assert len(calls) == 3
    assert closed


@pytest.mark.parametrize("method", ["read_all", "read_next_batch"])
def test_transient_reader_error_does_not_retire_cache_descriptor(method):
    retired = []

    def fail():
        raise OSError("transient device failure")

    source = SimpleNamespace(retire=lambda: retired.append(True))
    reader = media_cache.cache._ValidatedReader(
        SimpleNamespace(read_all=fail, read_next_batch=fail), source
    )
    with pytest.raises(OSError, match="transient"):
        getattr(reader, method)()
    assert not retired


@pytest.mark.parametrize("finish", ["close", "limit", "source_changed"])
def test_partial_or_invalid_source_never_publishes(pipeline, finish):
    run, calls, root = pipeline
    if finish == "close":
        with contextlib.closing(run()) as reader:
            assert next(reader).num_rows > 0
    elif finish == "limit":
        assert sum(batch.num_rows for batch in run(limit=1)) == 1
    else:

        def changed():
            if calls:
                raise OSError("source changed")

        with pytest.raises(OSError, match="source changed"):
            list(run(validate=changed))
    assert not list(root.rglob("*.arrow")), "partial result became a durable transcript"
    before = len(calls)
    texts(run())
    assert len(calls) == before + 3


def test_different_source_version_misses(pipeline):
    run, calls, _ = pipeline
    texts(run())
    texts(run(source="replacement-version"))
    assert len(calls) == 6


def test_identical_metadata_cannot_authorize_changed_content(pipeline):
    run, calls, _ = pipeline
    texts(run())
    changed = run.data[:-2] + b"\x01\x00"
    assert len(changed) == len(run.data)
    texts(run(payload=changed))
    assert len(calls) == 6, "unchanged source hint admitted stale transcript bytes"


def test_cold_cache_does_not_preverify_source(pipeline, monkeypatch):
    run, calls, _ = pipeline
    monkeypatch.setattr(
        media_cache.SourceDigest, "verify", lambda _: pytest.fail("cold source was pre-read")
    )
    with contextlib.closing(run()) as reader:
        assert next(reader).num_rows > 0
    assert len(calls) == 1, "first results waited for whole-source transcription"


def test_source_content_keys_do_not_include_path_hint(pipeline):
    run, calls, root = pipeline
    texts(run(source="path-one"))
    texts(run(source="path-two"))
    assert len(calls) == 6  # A new path has no candidate hint; no cold pre-read.
    assert len(list(root.rglob("*.arrow"))) == 1, "identical content got path-dependent keys"


def test_source_digest_is_incremental_and_warm_verification_is_bounded():
    import hashlib

    payload = b"01234567" * 20000
    reads = []

    def read_at(offset, length):
        reads.append((offset, length))
        return payload[offset : offset + length]

    source = media_cache.SourceDigest(read_at, len(payload), lambda: None)
    assert source.observed() is None and not reads
    source.read_at(0, 16)
    source.read_at(100, 20)  # A seek never silently invents missing hash bytes.
    assert source.observed() is None
    source.read_at(8, len(payload) - 8)  # Overlap is hashed exactly once.
    expected = hashlib.sha256(payload).hexdigest()
    assert source.observed() == expected
    reads.clear()
    assert source.verify() == expected
    assert sum(length for _, length in reads) == len(payload)
    assert max(length for _, length in reads) <= 64 * 1024
    reads.clear()
    assert source.verify() == expected
    assert reads == [], "cache layers must share the first successful source verification"

    def changed():
        raise OSError("pinned source changed")

    source.validate = changed
    with pytest.raises(OSError, match="pinned source changed"):
        source.verify()


def test_cache_limit_forfeits_cache_not_results(pipeline, monkeypatch):
    run, calls, root = pipeline
    monkeypatch.setattr(media_cache, "MAX_STAGING_BYTES", 1)
    first = texts(run())
    assert texts(run()) == first
    assert len(calls) == 6
    assert not list(root.rglob("*.arrow"))


def test_version_validation_is_required_even_on_hit(pipeline):
    run, _, _ = pipeline
    texts(run())

    def changed():
        raise OSError("source changed")

    with pytest.raises(OSError, match="source changed"):
        list(run(validate=changed))


@pytest.mark.parametrize("reason", ["unverified_source", "unresolved_binary", "unknown_output"])
def test_unverifiable_identity_never_publishes(pipeline, reason):
    run, calls, root = pipeline
    source = "source-version"
    if reason == "unverified_source":
        source = None
    elif reason == "unresolved_binary":
        run.plan.resident.runtime.binary_fingerprint = "unresolved"
    else:
        run.runtime.output_identity = lambda _: None
    first = texts(run(source=source))
    assert texts(run(source=source)) == first
    assert len(calls) == 6
    assert not list(root.rglob("*.arrow"))


def test_live_output_allowlist_rejects_stale_hint(pipeline):
    run, calls, _ = pipeline
    original = texts(run())
    run.runtime.cache_candidate_identities = lambda _: ("new-output",)
    run.runtime.output_identity = lambda _: "new-output"
    assert texts(run()) == original
    assert len(calls) == 6
    assert texts(run(window=7)) == original
    assert len(calls) == 6


def test_effective_fallback_is_replayed_only_while_still_allowed(pipeline, monkeypatch):
    run, calls, _ = pipeline
    # The requested primary is not the execution receipt. Only the fallback
    # actually used for the completed stream may label this cache entry.
    run.runtime.cache_output_identity = lambda _: "primary"
    run.runtime.output_identity = lambda _: "fallback"
    run.runtime.cache_candidate_identities = lambda _: ("primary", "fallback")
    cold = texts(run())
    assert len(calls) == 3
    decode = media_stream.NativeMediaSource.blocks
    monkeypatch.setattr(
        media_stream.NativeMediaSource, "blocks", lambda *_: pytest.fail("fallback hit decoded")
    )
    assert texts(run(window=7)) == cold
    assert len(calls) == 3
    # Dropping CPU fallback from the live plan must invalidate the old locator.
    monkeypatch.setattr(media_stream.NativeMediaSource, "blocks", decode)
    run.runtime.cache_candidate_identities = lambda _: ("primary",)
    run.runtime.output_identity = lambda _: "primary"
    assert texts(run()) == cold
    assert len(calls) == 6


def test_missing_locator_recomputes_without_guessing_an_execution_identity(pipeline, monkeypatch):
    run, calls, _ = pipeline
    cold = texts(run())
    monkeypatch.setattr(media_cache.cache, "hint_get", lambda *_a, **_kw: None)
    assert texts(run()) == cold
    assert len(calls) == 6


@pytest.mark.parametrize(
    "operation", ["hint_get", "open_reader", "write_batch", "commit", "hint_put"]
)
def test_cache_io_failure_preserves_inference(pipeline, monkeypatch, operation):
    run, calls, root = pipeline
    expected = texts(run())
    # Read failures exercise a warm locator. Write failures use a distinct source
    # so the successful first entry cannot hide the failing storage operation.
    source = "source-version" if operation in {"hint_get", "open_reader"} else "new-source"

    def unavailable(*args, **kwargs):
        raise OSError("cache storage unavailable")

    target = (
        media_cache.cache.ExternalStreamWriter
        if operation in {"write_batch", "commit"}
        else media_cache.cache
    )
    monkeypatch.setattr(target, operation, unavailable)
    assert texts(run(source=source)) == expected
    assert len(calls) == 6
    assert not list((root / "staging").glob("*"))


@pytest.mark.parametrize("warm", [False, True])
def test_cancelled_reader_closes_staging_and_can_restart(pipeline, warm):
    run, calls, root = pipeline
    if warm:
        texts(run())
    stopped = threading.Event()
    token = bind_cancel_token(stopped)
    try:
        with contextlib.closing(run()) as reader:
            assert next(reader).num_rows > 0
            stopped.set()
            with pytest.raises(QueryCancelledError):
                list(reader)
    finally:
        reset_cancel_token(token)
    assert not list((root / "staging").glob("*"))
    before = len(calls)
    texts(run())
    assert len(calls) == before + (0 if warm else 3)
