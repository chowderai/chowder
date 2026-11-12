"""Flight wire version from the native wire implementation's single authority, and the client's
reading of a server's refusal."""

from chowder._native import SQLError, flight_wire_version

FLIGHT_WIRE_VERSION = flight_wire_version()

# The refusal code a media exchange carries when its pinned transcription revision is stale:
# the client re-plans against the server's current revision and retries once.
STALE_WHISPER_REVISION = "CHOWDER_STALE_WHISPER_REVISION"

# The most transcription chunks one media source may have in flight: the ceiling on a client's
# requested ``chunk_concurrency`` and on a transcription route's per-source ``media_concurrency``.
# Clients request the ceiling by default, so the serving route's own setting is what bounds the
# window. A chunk is at most 30 s of 16 kHz float32 PCM (1.83 MiB); a serving process holds about
# three copies of each chunk it has in flight (the planned array, its request body and the native
# transcriber's copy, about 5.5 MiB), so one source at this ceiling can hold about 350 MiB. A
# route's ``media_concurrency`` is therefore a memory bound as well as a GPU one.
MEDIA_CHUNK_CONCURRENCY_MAX = 64


def refusal_code(error: BaseException) -> str | None:
    """The code of the server refusal that caused ``error``, or ``None``.

    Only a typed :class:`SQLError` raised for a status the server sent carries one; its message is
    the server's reason without the code. The cause chain is searched because a source worker may
    re-raise the refusal inside its own error. Error text is never parsed: a local error whose
    message merely looks like ``CODE: reason`` is not a refusal.
    """

    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, SQLError) and current.code is not None:
            return current.code
        current = current.__cause__ or current.__context__
    return None


__all__ = [
    "FLIGHT_WIRE_VERSION",
    "MEDIA_CHUNK_CONCURRENCY_MAX",
    "STALE_WHISPER_REVISION",
    "refusal_code",
]
