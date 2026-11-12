from __future__ import annotations

from collections.abc import Callable
from threading import Event, Lock, Thread
from typing import Any

from chowder.arrow import mcap_media
from chowder.arrow.mcap_media import _McapVideoDecoder
from pytest import MonkeyPatch


class _Frame:
    width = 640
    height = 480

    def __init__(self, pts: int) -> None:
        self.pts = pts

    def encode_jpeg(self) -> bytes:
        return b"jpeg-frame"


class _Packet:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.pts: int | None = None
        self.dts: int | None = None
        self.time_base = None


class _Context:
    def __init__(self) -> None:
        self.packets: list[bytes] = []

    def parse(self, payload: bytes | None) -> list[_Packet]:
        return [] if payload is None else [_Packet(payload)]

    def decode(self, packet: _Packet | None) -> list[_Frame]:
        if packet is None:
            return []
        self.packets.append(packet.payload)
        assert packet.pts is not None
        return [_Frame(packet.pts)]


def _install_fake_decoder(
    monkeypatch: MonkeyPatch,
    context_factory: Callable[[str, str], _Context],
    jpeg_encoder: Callable[[Any], bytes] | None = None,
) -> None:
    """Inject deterministic packet outcomes, not a second media decoder."""

    class Decoder:
        def __init__(self, codec: str) -> None:
            self.context = context_factory(codec, "r")

        def decode_message(self, payload: bytes, token: int):
            frames = []
            try:
                for packet in self.context.parse(payload):
                    packet.pts = token
                    frames.extend(self.context.decode(packet))
                return frames, None
            except ValueError as error:
                return frames, str(error)

        def finish(self):
            try:
                return self.context.decode(None), None
            except ValueError as error:
                return [], str(error)

    monkeypatch.setattr(mcap_media, "_McapPacketDecoder", Decoder)
    if jpeg_encoder is not None:
        monkeypatch.setattr(_Frame, "encode_jpeg", jpeg_encoder)


def _decode_and_wait(
    decoder: _McapVideoDecoder,
    channel_id: int,
    token: int,
    codec: str,
    payload: bytes,
    content: bool,
    wanted: bool,
) -> tuple[list[tuple[int, bytes | None, str | None, int | None, int | None, int]], str | None]:
    outcomes, errors = decoder.decode(channel_id, token, codec, payload, content, wanted)
    ready, waited_errors = decoder.wait(channel_id, token)
    outcomes.extend(ready)
    errors.extend(waited_errors)
    projected = [outcome[1:] for outcome in outcomes if outcome[0] == channel_id]
    matching = [
        error
        for channel, error_token, error in errors
        if (channel, error_token) == (channel_id, token)
    ]
    assert len(matching) <= 1
    return projected, matching[0] if matching else None


def test_mcap_video_decoder_keeps_one_context_per_channel(monkeypatch: MonkeyPatch) -> None:
    contexts: list[tuple[str, str, _Context]] = []

    def create(codec: str, mode: str) -> _Context:
        context = _Context()
        contexts.append((codec, mode, context))
        return context

    _install_fake_decoder(monkeypatch, create, lambda frame: b"jpeg-frame")
    decoder = _McapVideoDecoder()

    assert _decode_and_wait(decoder, 7, 0, "h265", b"first", True, True) == (
        [(0, b"jpeg-frame", "jpeg", 640, 480, 1)],
        None,
    )
    assert _decode_and_wait(decoder, 7, 1, "h265", b"second", True, True)[0][0][1] == b"jpeg-frame"
    assert _decode_and_wait(decoder, 8, 0, "h264", b"other", True, True)[0][0][1] == b"jpeg-frame"

    assert [(codec, mode) for codec, mode, _ in contexts] == [
        ("hevc", "r"),
        ("h264", "r"),
    ]
    assert contexts[0][2].packets == [b"first", b"second"]
    assert contexts[1][2].packets == [b"other"]


def test_mcap_video_decoder_skips_jpeg_encoding_for_metadata_projection(
    monkeypatch: MonkeyPatch,
) -> None:
    def unexpected_encode(frame: _Frame) -> bytes:
        raise AssertionError("metadata-only media projection encoded a JPEG")

    _install_fake_decoder(monkeypatch, lambda codec, mode: _Context(), unexpected_encode)
    assert _decode_and_wait(_McapVideoDecoder(), 1, 0, "h264", b"packet", False, True) == (
        [(0, None, "jpeg", 640, 480, 1)],
        None,
    )


def test_mcap_video_decoder_returns_original_packet_tokens_after_reordering(
    monkeypatch: MonkeyPatch,
) -> None:
    class ReorderingContext(_Context):
        def __init__(self) -> None:
            super().__init__()
            self.pending: list[int] = []

        def decode(self, packet: _Packet | None) -> list[_Frame]:
            if packet is None:
                return [_Frame(token) for token in reversed(self.pending)]
            assert packet.pts is not None
            self.pending.append(packet.pts)
            if len(self.pending) < 2:
                return []
            return [_Frame(self.pending.pop(0))]

    _install_fake_decoder(
        monkeypatch,
        lambda codec, mode: ReorderingContext(),
        lambda frame: bytes([frame.pts]),
    )
    decoder = _McapVideoDecoder()
    assert _decode_and_wait(decoder, 3, 10, "h265", b"a", True, True) == ([], None)
    assert _decode_and_wait(decoder, 3, 11, "h265", b"b", True, True) == (
        [(10, b"\x0a", "jpeg", 640, 480, 1)],
        None,
    )
    assert decoder.finish(True) == (
        [(3, 11, b"\x0b", "jpeg", 640, 480, 1)],
        [],
        [],
    )


def test_mcap_video_decoder_reports_multiple_images_for_one_message(
    monkeypatch: MonkeyPatch,
) -> None:
    class MultiFrameContext(_Context):
        def parse(self, payload: bytes | None) -> list[_Packet]:
            return [] if payload is None else [_Packet(b"image-a"), _Packet(b"image-b")]

    def unexpected_encode(frame: _Frame) -> bytes:
        raise AssertionError("one-to-many video outcome encoded a discarded JPEG")

    _install_fake_decoder(monkeypatch, lambda codec, mode: MultiFrameContext(), unexpected_encode)
    assert _decode_and_wait(_McapVideoDecoder(), 5, 17, "h265", b"two-images", True, True) == (
        [(17, None, None, None, None, 2)],
        None,
    )


def test_mcap_video_decoder_keeps_token_open_for_a_delayed_second_image(
    monkeypatch: MonkeyPatch,
) -> None:
    class DelayedSecondFrameContext(_Context):
        def __init__(self) -> None:
            super().__init__()
            self.delayed: int | None = None

        def parse(self, payload: bytes | None) -> list[_Packet]:
            if payload == b"two-access-units":
                return [_Packet(b"immediate"), _Packet(b"delayed")]
            return super().parse(payload)

        def decode(self, packet: _Packet | None) -> list[_Frame]:
            if packet is None:
                return []
            assert packet.pts is not None
            if packet.payload == b"delayed":
                self.delayed = packet.pts
                return []
            output = [_Frame(packet.pts)]
            if self.delayed is not None:
                output.insert(0, _Frame(self.delayed))
                self.delayed = None
            return output

    _install_fake_decoder(
        monkeypatch,
        lambda codec, mode: DelayedSecondFrameContext(),
        lambda frame: bytes([frame.pts]),
    )
    decoder = _McapVideoDecoder()
    assert _decode_and_wait(decoder, 5, 17, "h265", b"two-access-units", True, True) == (
        [(17, b"\x11", "jpeg", 640, 480, 1)],
        None,
    )
    outcomes, error = _decode_and_wait(decoder, 5, 18, "h265", b"next", True, True)
    assert error is None
    assert outcomes == [
        (17, b"\x11", "jpeg", 640, 480, 1),
        (18, b"\x12", "jpeg", 640, 480, 1),
    ]


def test_mcap_video_decoder_preserves_prior_frames_when_current_packet_fails(
    monkeypatch: MonkeyPatch,
) -> None:
    class ErrorAfterReleaseContext(_Context):
        def __init__(self) -> None:
            super().__init__()
            self.delayed: int | None = None

        def parse(self, payload: bytes | None) -> list[_Packet]:
            if payload == b"bad-current":
                return [_Packet(b"release"), _Packet(b"malformed")]
            return super().parse(payload)

        def decode(self, packet: _Packet | None) -> list[_Frame]:
            if packet is None:
                return []
            assert packet.pts is not None
            if packet.payload == b"pending":
                self.delayed = packet.pts
                return []
            if packet.payload == b"malformed":
                raise ValueError("malformed current packet")
            if packet.payload == b"release":
                assert self.delayed is not None
                frame = _Frame(self.delayed)
                self.delayed = None
                return [frame]
            return [_Frame(packet.pts)]

    _install_fake_decoder(monkeypatch, lambda codec, mode: ErrorAfterReleaseContext())

    decoder = _McapVideoDecoder()
    assert _decode_and_wait(decoder, 2, 3, "h264", b"pending", False, True) == ([], None)
    outcomes, error = _decode_and_wait(decoder, 2, 4, "h264", b"bad-current", False, True)
    assert outcomes == [(3, None, "jpeg", 640, 480, 1)]
    assert error is not None
    assert "malformed current packet" in error


def test_mcap_video_decoder_drains_channels_independently(
    monkeypatch: MonkeyPatch,
) -> None:
    class FailingDrainContext(_Context):
        def decode(self, packet: _Packet | None) -> list[_Frame]:
            if packet is None:
                raise ValueError("corrupt channel tail")
            return []

    class SuccessfulDrainContext(_Context):
        def __init__(self) -> None:
            super().__init__()
            self.pending: int | None = None

        def decode(self, packet: _Packet | None) -> list[_Frame]:
            if packet is None:
                assert self.pending is not None
                return [_Frame(self.pending)]
            assert packet.pts is not None
            self.pending = packet.pts
            return []

    contexts = {"h264": FailingDrainContext(), "hevc": SuccessfulDrainContext()}
    _install_fake_decoder(monkeypatch, lambda codec, mode: contexts[codec])
    decoder = _McapVideoDecoder()
    assert _decode_and_wait(decoder, 1, 4, "h264", b"bad-tail", False, True) == ([], None)
    assert _decode_and_wait(decoder, 2, 9, "h265", b"good-tail", False, True) == ([], None)

    outcomes, packet_errors, errors = decoder.finish(False)
    assert outcomes == [(2, 9, None, "jpeg", 640, 480, 1)]
    assert packet_errors == []
    assert len(errors) == 1
    assert errors[0][0] == 1
    assert "corrupt channel tail" in errors[0][1]


def test_mcap_video_decoder_does_not_count_parameter_packets_as_images(
    monkeypatch: MonkeyPatch,
) -> None:
    class ParameterAndImageContext(_Context):
        def parse(self, payload: bytes | None) -> list[_Packet]:
            return [] if payload is None else [_Packet(b"parameters"), _Packet(b"image")]

        def decode(self, packet: _Packet | None) -> list[_Frame]:
            if packet is None or packet.payload == b"parameters":
                return []
            return super().decode(packet)

    _install_fake_decoder(
        monkeypatch,
        lambda codec, mode: ParameterAndImageContext(),
        lambda frame: b"jpeg-frame",
    )
    assert _decode_and_wait(
        _McapVideoDecoder(), 6, 23, "h265", b"parameters-and-image", True, True
    ) == (
        [(23, b"jpeg-frame", "jpeg", 640, 480, 1)],
        None,
    )


def test_mcap_video_decoder_overlaps_independent_channels(monkeypatch: MonkeyPatch) -> None:
    release = Event()
    both_started = Event()
    lock = Lock()
    active_channels: set[int] = set()
    next_channel = iter([1, 2])

    class BlockingContext(_Context):
        def __init__(self, channel_id: int) -> None:
            super().__init__()
            self.channel_id = channel_id

        def decode(self, packet: _Packet | None) -> list[_Frame]:
            if packet is None:
                return []
            assert packet.pts is not None
            with lock:
                active_channels.add(self.channel_id)
                if active_channels == {1, 2}:
                    both_started.set()
            assert release.wait(2), "independent MCAP channels did not overlap"
            with lock:
                active_channels.remove(self.channel_id)
            return [_Frame(packet.pts)]

    _install_fake_decoder(
        monkeypatch,
        lambda codec, mode: BlockingContext(next(next_channel)),
    )
    executor = mcap_media.ThreadPoolExecutor(max_workers=2)
    monkeypatch.setattr(mcap_media, "_EXECUTOR", executor)
    decoder = _McapVideoDecoder()
    try:
        decoder.decode(1, 0, "h264", b"left", False, True)
        decoder.decode(2, 0, "h264", b"right", False, True)

        assert both_started.wait(2)
        release.set()
        first, _ = decoder.wait(1, 0)
        second, _ = decoder.wait(2, 0)
        assert {outcome[0] for outcome in first + second} == {1, 2}
        decoder.finish(False)
    finally:
        release.set()
        decoder.close()
        executor.shutdown(wait=True)


def test_mcap_video_decoder_serializes_packets_within_a_channel(
    monkeypatch: MonkeyPatch,
) -> None:
    entered = Event()
    release = Event()
    lock = Lock()
    active = 0
    peak = 0

    class SerialContext(_Context):
        def decode(self, packet: _Packet | None) -> list[_Frame]:
            nonlocal active, peak
            if packet is None:
                return []
            with lock:
                active += 1
                peak = max(peak, active)
            if packet.payload == b"\x00":
                entered.set()
                assert release.wait(2)
            output = super().decode(packet)
            with lock:
                active -= 1
            return output

    context = SerialContext()
    _install_fake_decoder(monkeypatch, lambda codec, mode: context)
    decoder = _McapVideoDecoder()

    for token in range(32):
        decoder.decode(7, token, "h265", bytes([token]), False, True)
    assert entered.wait(2)
    release.set()
    decoder.wait(7, 31)

    assert context.packets == [bytes([token]) for token in range(32)]
    assert peak == 1
    decoder.finish(False)


def test_mcap_video_decoder_close_cancels_queued_packets(monkeypatch: MonkeyPatch) -> None:
    entered = Event()
    release = Event()

    class BlockingContext(_Context):
        def decode(self, packet: _Packet | None) -> list[_Frame]:
            if packet is None:
                return []
            self.packets.append(packet.payload)
            entered.set()
            assert release.wait(2)
            assert packet.pts is not None
            return [_Frame(packet.pts)]

    context = BlockingContext()
    _install_fake_decoder(monkeypatch, lambda codec, mode: context)
    decoder = _McapVideoDecoder()
    for token in range(32):
        decoder.decode(9, token, "h264", bytes([token]), False, True)
    assert entered.wait(2)

    thread = Thread(target=decoder.close)
    thread.start()
    thread.join(0.5)
    assert not thread.is_alive(), "close waited for the active FFmpeg call"
    assert context.packets == [b"\x00"]

    release.set()
    with decoder._condition:
        assert decoder._condition.wait_for(lambda: not decoder._channels, timeout=2)


def test_mcap_video_decoder_reports_projection_errors_without_stalling(
    monkeypatch: MonkeyPatch,
) -> None:
    def fail_encode(frame: _Frame) -> bytes:
        raise ValueError("jpeg encoder failed")

    _install_fake_decoder(monkeypatch, lambda codec, mode: _Context(), fail_encode)
    outcomes, error = _decode_and_wait(_McapVideoDecoder(), 4, 0, "h264", b"packet", True, True)

    assert outcomes == []
    assert error is not None
    assert "jpeg encoder failed" in error


def test_mcap_video_decoder_attributes_projection_errors_to_delayed_tokens(
    monkeypatch: MonkeyPatch,
) -> None:
    class DelayedContext(_Context):
        def __init__(self) -> None:
            super().__init__()
            self.delayed: int | None = None

        def decode(self, packet: _Packet | None) -> list[_Frame]:
            if packet is None:
                return []
            assert packet.pts is not None
            if self.delayed is None:
                self.delayed = packet.pts
                return []
            delayed = self.delayed
            self.delayed = None
            return [_Frame(delayed), _Frame(packet.pts)]

    def encode(frame: _Frame) -> bytes:
        if frame.pts == 0:
            raise ValueError("delayed frame failed")
        return b"current-frame"

    _install_fake_decoder(monkeypatch, lambda codec, mode: DelayedContext(), encode)
    decoder = _McapVideoDecoder()
    decoder.decode(4, 0, "h264", b"delayed", True, True)
    decoder.wait(4, 0)
    outcomes, errors = decoder.decode(4, 1, "h264", b"current", True, True)
    ready, waited_errors = decoder.wait(4, 1)

    assert outcomes + ready == [(4, 1, b"current-frame", "jpeg", 640, 480, 1)]
    assert errors + waited_errors == [(4, 0, "could not project video frame: delayed frame failed")]
    decoder.finish(True)


def test_mcap_video_decoder_accounts_for_queued_and_active_payloads(
    monkeypatch: MonkeyPatch,
) -> None:
    entered = Event()
    release = Event()

    class BlockingContext(_Context):
        def decode(self, packet: _Packet | None) -> list[_Frame]:
            if packet is None:
                return []
            entered.set()
            assert release.wait(2)
            return super().decode(packet)

    _install_fake_decoder(monkeypatch, lambda codec, mode: BlockingContext())
    payloads = [b"a" * 17, b"b" * 23, b"c" * 31]
    budget = mcap_media._PayloadBudget(sum(map(len, payloads)))
    decoder = _McapVideoDecoder(_payload_budget=budget)
    for token, payload in enumerate(payloads):
        decoder.decode(8, token, "h264", payload, False, True)
    assert entered.wait(2)
    with budget._condition:
        assert budget._used == sum(map(len, payloads))

    thread = Thread(target=decoder.cancel)
    thread.start()
    release.set()
    thread.join(2)
    assert not thread.is_alive()
    with budget._condition:
        assert budget._condition.wait_for(lambda: budget._used == 0, timeout=2)


def test_mcap_video_decoder_applies_byte_backpressure_without_pending_rows(
    monkeypatch: MonkeyPatch,
) -> None:
    entered = Event()
    release = Event()
    second_started = Event()
    second_returned = Event()

    class BlockingContext(_Context):
        def decode(self, packet: _Packet | None) -> list[_Frame]:
            if packet is None:
                return []
            entered.set()
            assert release.wait(2)
            return super().decode(packet)

    _install_fake_decoder(monkeypatch, lambda codec, mode: BlockingContext())
    budget = mcap_media._PayloadBudget(16)
    first_decoder = _McapVideoDecoder(_payload_budget=budget)
    second_decoder = _McapVideoDecoder(_payload_budget=budget)
    first_decoder.decode(1, 0, "h264", b"a" * 12, False, False)
    assert entered.wait(2)

    def submit_second() -> None:
        second_started.set()
        second_decoder.decode(2, 0, "h264", b"b" * 12, False, False)
        second_returned.set()

    thread = Thread(target=submit_second)
    thread.start()
    assert second_started.wait(2)
    assert not second_returned.wait(0.05)
    release.set()
    thread.join(2)

    assert second_returned.is_set()
    first_decoder.finish(False)
    second_decoder.finish(False)


def test_mcap_video_decoder_wait_observes_query_cancellation(
    monkeypatch: MonkeyPatch,
) -> None:
    entered = Event()
    release = Event()
    cancelled = Event()

    class BlockingContext(_Context):
        def decode(self, packet: _Packet | None) -> list[_Frame]:
            if packet is None:
                return []
            entered.set()
            assert release.wait(2)
            return super().decode(packet)

    _install_fake_decoder(monkeypatch, lambda codec, mode: BlockingContext())
    monkeypatch.setattr(mcap_media, "capture_cancel_check", lambda: cancelled.is_set)
    decoder = _McapVideoDecoder()
    decoder.decode(1, 0, "h264", b"packet", False, True)
    assert entered.wait(2)

    completed = Event()

    def wait_for_packet() -> None:
        decoder.wait(1, 0)
        completed.set()

    waiter = Thread(target=wait_for_packet)
    waiter.start()
    cancelled.set()
    waiter.join(1)

    assert completed.is_set(), "wait ignored the captured query cancellation"
    release.set()
    with decoder._condition:
        assert decoder._condition.wait_for(lambda: not decoder._channels, timeout=2)


def test_mcap_video_decoder_codec_initialization_failure_is_terminal(
    monkeypatch: MonkeyPatch,
) -> None:
    attempts = 0

    def fail_create(codec: str, mode: str) -> _Context:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("codec initialization failed")

    _install_fake_decoder(monkeypatch, fail_create)
    decoder = _McapVideoDecoder()
    decoder.decode(2, 0, "h264", b"packet", False, True)
    outcomes, errors = decoder.wait(2, 0)
    later = decoder.decode(2, 1, "h264", b"later", False, True)
    finished = decoder.finish(False)

    assert attempts == 1
    assert outcomes == []
    assert errors == [(2, 0, "MCAP video worker failed: codec initialization failed")]
    assert later == ([], [(2, 1, "MCAP video decoder channel is closed")])
    assert finished == (
        [],
        [],
        [(2, "MCAP video worker failed: codec initialization failed")],
    )
