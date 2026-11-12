"""Provider/codec composition gates for shared buffering across native Flight."""

import contextlib
import hashlib
import json

import chowder
import pyarrow as pa
import pytest
from chowder._native import _ByteSource, _NativeFlightServer
from chowder.engine._media_exchange import native_media_backend

from tests._media_fixtures import ffmpeg, write_video
from tests._media_lease import SessionLeasing, leased
from tests.arrow.test_media_stream import wav_bytes
from tests.arrow.test_native_source_buffer import native_source as native_source


def roundtrip(source, size, consume, *, statistics=None):
    schema = pa.schema([("digest", pa.string())])

    class Handler:
        def authorize(self, headers):
            pass

        def prepare_exchange(self, command, headers):
            return "media", (size, 1, schema), self.execute

        def execute(self, exchange):
            with native_media_backend(exchange) as backend, backend.native_media() as media:
                digest = consume(media.source, media.readahead)
            if statistics is not None:
                statistics.update(exchange.statistics())
            exchange.write_batch(pa.record_batch([[digest]], schema=schema))
            exchange.finish()

    server = _NativeFlightServer("127.0.0.1:0", SessionLeasing(Handler()))
    try:
        with (
            chowder.Engine(location=f"grpc://127.0.0.1:{server.port}") as engine,
            contextlib.closing(
                leased(engine._session.media_flight_transport()).exchange(
                    source,
                    json.dumps({"fn": "media", "size": size, "result_credits": 1}),
                    schema,
                    readahead=5 * 1024 * 1024,
                )
            ) as exchange,
        ):
            batch, _ = exchange.read_chunk()
            result = batch.column(0)[0].as_py()
            exchange.acknowledge()
            with pytest.raises(StopIteration):
                exchange.read_chunk()
            return result
    finally:
        server.shutdown()


@pytest.mark.parametrize("native_source", [{"data": bytes(range(251)) * 42000}], indirect=True)
@pytest.mark.parametrize("failure", [None, "short", "identity"])
def test_http_flight_refills_preserve_bytes_and_source_failures(native_source, failure):
    source, state, _, _, data = native_source
    # A streamed response is immutable once opened. Inject truncation before
    # opening it, not by changing the server after it has already sent its body.
    state["short"] = failure == "short"

    def consume(remote, readahead):
        digest = hashlib.sha256()
        with contextlib.closing(remote.open_reader(readahead)) as reader:
            first = reader.read(readahead)
            assert first == data[:readahead]
            digest.update(first)
            if failure == "identity":
                state["etag"] = '"replaced"'
                # Force a new pinned request instead of consuming the original
                # response, which correctly still describes the original object.
                reader.seek(len(data) - 16)
            while block := reader.read(readahead):
                digest.update(block)
        return digest.hexdigest()

    if failure == "short":
        with pytest.raises(RuntimeError, match="ended before requested length"):
            roundtrip(source, len(data), consume)
    else:
        # The client pushes the whole source through one pinned response, so a
        # later replacement cannot mix object versions: there is no second request.
        consumed = data if failure is None else data[: 5 * 1024 * 1024] + data[-16:]
        assert roundtrip(source, len(data), consume) == hashlib.sha256(consumed).hexdigest()
        assert len(state["ranges"]) == 1
    assert all(end - start <= 64 * 1024 * 1024 for start, end in state["ranges"])


@pytest.mark.parametrize("native_source", [{"data": wav_bytes(180)}], indirect=True)
def test_http_flight_audio_decode_matches_direct_source(native_source):
    source, state, _, _, data = native_source

    def consume(native, readahead):
        digest = hashlib.sha256()
        samples = 0
        with contextlib.closing(native.open_audio(0, readahead)) as reader:
            for block in reader:
                samples += len(block) // 4
                digest.update(block)
        assert samples == 180 * 16000
        return digest.hexdigest()

    expected = consume(source, 5 * 1024 * 1024)
    state["ranges"].clear()
    assert roundtrip(source, len(data), consume) == expected
    assert len(state["ranges"]) == 1


@pytest.mark.parametrize("media", ["wav", "mp3", "flac", "mp4", "faststart.mp4", "mkv"])
def test_native_codec_outputs_match_across_flight(tmp_path, media):
    path = tmp_path / f"clip.{media}"
    video = media.endswith(("mp4", "mkv"))
    if video:
        write_video(path, seconds=8, with_audio=True, faststart=media == "faststart.mp4")
    else:
        ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=16000",
                "-t",
                "8",
                "-threads",
                "1",
                str(path),
            ]
        )
    with path.open("rb") as file:
        source = _ByteSource.from_fd(file.fileno())

    def consume(native, readahead):
        digest = hashlib.sha256()
        with contextlib.closing(native.open_audio(0, readahead)) as audio:
            samples = 0
            for block in audio:
                samples += len(block)
                digest.update(block)
            assert samples > 7 * 16000 * 4
        if video:
            with contextlib.closing(native.open_video(1, readahead)) as frames:
                count = 0
                for image, index, duration, timestamp, extra in frames:
                    digest.update(image or b"")
                    digest.update(repr((index, duration, timestamp, extra)).encode())
                    count += bool(image)
                assert count == 8
        return digest.hexdigest()

    with contextlib.closing(source):
        expected = consume(source, 5 * 1024 * 1024)
        assert roundtrip(source, path.stat().st_size, consume) == expected


def test_small_source_repeated_decoder_refills_remain_within_budget(tmp_path):
    data = bytes(range(256)) * (6 * 1024 * 1024 // 256)
    path = tmp_path / "ranges.bin"
    path.write_bytes(data)
    with path.open("rb") as file:
        source = _ByteSource.from_fd(file.fileno())

    def consume(remote, readahead):
        for offset in [0, 1024 * 1024] * 3:
            assert remote.read_at(offset, readahead) == data[offset : offset + readahead]
        return "complete"

    with contextlib.closing(source):
        assert roundtrip(source, len(data), consume) == "complete"
