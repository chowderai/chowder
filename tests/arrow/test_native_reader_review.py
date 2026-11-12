"""Admission and lifecycle regressions from the production-reader review."""

import contextlib
import errno
import gc
import io
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import chowder
import pyarrow as pa
import pytest
from chowder._native import _ByteSource
from chowder.arrow._producer import media_stream
from chowder.reader_config import ReaderConfig

from tests._media_guards import forbid_pyav
from tests.arrow.test_media_stream import wav_bytes
from tests.engine.test_generator_teardown import _register


def test_custom_handle_ranges_are_serialized_without_owning_the_handle():
    class YieldingHandle(io.BytesIO):
        def read(self, size=-1):
            time.sleep(0.001)  # Release the GIL between seek and read.
            return super().read(size)

    payload = bytes(range(256)) * 16
    with YieldingHandle(payload) as handle:
        handle.seek(7)
        source, fd = media_stream.native_source_for_handle(handle)
        assert fd is None and handle.tell() == 7
        assert source is not None
        with contextlib.closing(source), ThreadPoolExecutor(max_workers=4) as pool:
            offsets = list(range(0, 2048, 37))
            results = list(pool.map(lambda offset: source.read_at(offset, 31), offsets))
            assert results == [payload[offset : offset + 31] for offset in offsets]
        assert not handle.closed


def test_eager_audio_uses_native_decode_and_count(monkeypatch):
    from chowder.arrow._producer.media import _decode
    from chowder.arrow._producer.shared import BlobSource

    forbid_pyav(monkeypatch)
    payload = wav_bytes(2)
    with io.BytesIO(payload) as handle:
        assert _decode._count_source_handle(handle, "audio", 1.0) == 2
        assert not handle.closed
    batches = list(
        media_stream.iter_sources(
            [BlobSource.eager("memory.wav", payload)],
            "audio",
            columns=["window_number"],
            window_s=1.0,
            _reader_config=ReaderConfig(source_concurrency=1),
        )
    )
    assert sum(batch.num_rows for batch in batches) == 2


def test_frame_identity_includes_native_encoder_configuration(monkeypatch):
    import chowder._native as native

    before = media_stream.result_output_identity()
    monkeypatch.setattr(native, "_video_encoder_identity", lambda: ("changed-subsampling",))
    assert media_stream.result_output_identity() != before


def test_admission_cancellation_is_not_a_skipped_source(tmp_path, monkeypatch):
    from chowder._cancel import QueryCancelledError
    from chowder.arrow._producer.shared import BlobSource

    path = tmp_path / "cancel.wav"
    path.write_bytes(wav_bytes(1))
    handle = path.open("rb")

    def cancelled(*args, **kwargs):
        raise QueryCancelledError("query cancelled during admission")

    monkeypatch.setattr(media_stream, "native_source_for_handle", cancelled)
    source = BlobSource(
        str(path), lambda: pytest.fail("whole-file fetch"), open_handle=lambda: handle
    )
    with pytest.raises(QueryCancelledError, match="during admission"):
        list(
            media_stream.iter_sources(
                [source],
                "audio",
                columns=["window_number"],
                _reader_config=ReaderConfig(source_concurrency=1),
            )
        )
    assert handle.closed


@pytest.mark.parametrize("window", [1, 2])
@pytest.mark.parametrize("failure", [errno.EMFILE, errno.ENFILE, errno.EINVAL])
def test_source_admission_failure_skips_only_failed_source(tmp_path, monkeypatch, window, failure):
    from chowder.arrow._producer.shared import BlobSource

    paths = [tmp_path / f"{i}.wav" for i in range(2)]
    for path in paths:
        path.write_bytes(wav_bytes(1))
    original = media_stream.native_source_for_handle
    handles = []

    def opener(path):
        def opened():
            handle = path.open("rb")
            handles.append(handle)
            return handle

        return opened

    def admit(target, **kwargs):
        if target.name == str(paths[0]):
            raise OSError(failure, "injected admission failure")
        return original(target, **kwargs)

    monkeypatch.setattr(media_stream, "native_source_for_handle", admit)
    sources = [
        BlobSource(str(p), lambda: pytest.fail("whole-file fetch"), open_handle=opener(p))
        for p in paths
    ]
    with pytest.warns(RuntimeWarning, match="source admission failed"):
        batches = list(
            media_stream.iter_sources(
                sources,
                "audio",
                columns=["window_number"],
                _reader_config=ReaderConfig(source_concurrency=window),
            )
        )
    assert sum(batch.num_rows for batch in batches) == 1
    assert all(handle.closed for handle in handles)


def test_source_close_does_not_finalize_unrelated_abandoned_generator(tmp_path):
    closed = []
    path = tmp_path / "bytes"
    path.write_bytes(b"abc")
    with path.open("rb") as handle:
        source = _ByteSource.from_fd(handle.fileno())
    with chowder.Engine(progress="off") as engine:
        _register(engine, closed)
        relation = engine.sql("SELECT * FROM docs")
        reader = pa.RecordBatchReader.from_stream(relation)
        reader.read_next_batch()
        del reader, relation
        gc.collect()
        assert closed == []
        source.close()
        assert closed == [], "source close must not flush unrelated finalizers"
        engine._session.reclaim_generators()
        assert closed == [1]


def test_transport_retirement_is_scoped_and_refuses_live_cursors():
    class Callback:
        def __call__(self, offset, length):
            return b"abc"[offset : offset + length]

    callback = Callback()
    ref = weakref.ref(callback)
    source = _ByteSource._from_range_transport(3, callback)
    del callback
    with contextlib.closing(source.open_reader(3)) as cursor:
        with pytest.raises(ValueError, match="active cursors"):
            source._retire_transport()
        assert cursor.read(3) == b"abc"
    source._retire_transport()
    assert ref() is None
    source._retire_transport()
