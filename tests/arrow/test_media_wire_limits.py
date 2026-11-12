"""The media server limits a client reads from capabilities."""

import pytest
from chowder.arrow._producer.media_wire import server_file_limit


def test_the_server_file_limit_is_read_from_capabilities() -> None:
    assert server_file_limit(None) is None
    assert server_file_limit({}) is None
    assert server_file_limit({"limits": {}}) is None
    assert server_file_limit({"limits": {"max_file_bytes": 42}}) == 42


@pytest.mark.parametrize("bad", [0, -1, 1.5, "42", True])
def test_an_invalid_server_file_limit_is_rejected(bad) -> None:
    with pytest.raises(RuntimeError, match="invalid media server file limit"):
        server_file_limit({"limits": {"max_file_bytes": bad}})


def test_a_remote_count_applies_the_servers_file_limit() -> None:
    """Review of #344: count(*) over remote objects agrees with the scan under a server's lower
    file limit; the lister alone applies only the local cap."""
    import io
    import struct
    import wave

    from chowder.arrow._producer.media._audio import _remote_count_probe

    def wav(seconds: int) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(struct.pack("<h", 0) * 16000 * seconds)
        return buffer.getvalue()

    small, big = wav(6), wav(60)
    blobs = [("a.wav", small), ("big.wav", big)]
    unlimited = _remote_count_probe("audio", lambda: iter(blobs), 5)()
    limited = _remote_count_probe("audio", lambda: iter(blobs), 5, lambda: len(small) + 1)()
    assert unlimited == 2 + 12 and limited == 2


def test_a_stalled_limit_discovery_ends_when_the_query_is_cancelled() -> None:
    """Review of #344: the limit is read on a worker thread that carries the query's
    cancellation, so Engine.interrupt() ends a stalled discovery."""
    import threading
    import time

    from chowder._cancel import QueryCancelledError, bind_cancel_token, reset_cancel_token
    from chowder.engine._backends import _media_file_limit

    released = threading.Event()

    class StalledTransport:
        def capabilities(self) -> str:
            released.wait(10)  # a server that never answers
            return '{"limits": {"max_file_bytes": 42}}'

    cancel = threading.Event()
    binding = bind_cancel_token(cancel)
    try:
        threading.Timer(0.2, cancel.set).start()
        started = time.monotonic()
        with pytest.raises(QueryCancelledError):
            _media_file_limit(StalledTransport())
        assert time.monotonic() - started < 2.0, "cancelled promptly, not after the server answered"
    finally:
        reset_cancel_token(binding)
        released.set()

    class Transport:
        def capabilities(self) -> str:
            return '{"limits": {"max_file_bytes": 42}}'

    assert _media_file_limit(Transport()) == 42
