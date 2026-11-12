"""The same native cursor over pinned local descriptors, without Python reads."""

import contextlib
import gc
import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from chowder._cancel import (
    QueryCancelledError,
    QueryCancelToken,
    bind_cancel_token,
    reset_cancel_token,
)
from chowder._native import _ByteSource


def test_native_local_cursors_survive_original_close_and_keep_independent_positions(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"0123456789abcdef")
    with path.open("rb") as original:
        original.seek(7)
        source = _ByteSource.from_fd(original.fileno())
        assert source.size == 16
        assert source.read_at(1, 3) == b"123"
        a = source.open_reader(4)
        b = source.open_reader(8)
        a.seek(2)
        b.seek(9)
        assert a.read(2) == b"23"
        assert b.read(2) == b"9a"
        assert original.tell() == 7
        assert original.read(1) == b"7"
    del source
    with contextlib.closing(a), contextlib.closing(b):
        assert a.read(99) == b"45"
        assert b.read(99) == b"bcdef"
        a.seek(0, 2)
        a.seek(3)
        assert a.read(1) == b"3"


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("mutation", ["truncate", "same_size"])
def test_native_local_mutation_invalidates_even_already_buffered_bytes(tmp_path, strict, mutation):
    path = tmp_path / "source"
    path.write_bytes(b"abcdefgh")
    with path.open("rb") as original:
        source = _ByteSource.from_fd(original.fileno(), strict_identity=strict)
    with contextlib.closing(source.open_reader(8)) as reader:
        assert reader.read(1) == b"a"
        old = path.stat()
        path.write_bytes(b"short" if mutation == "truncate" else b"12345678")
        # No sleep/granularity assumption: the new mtime is deterministic.
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns + 1_000_000_000))
        with pytest.raises(OSError, match="source changed"):
            reader.read(1)
        with pytest.raises(OSError, match="source changed"):
            source.read_at(0, 1)
        assert reader.tell() == 1


@pytest.mark.parametrize("strict", [True, False])
def test_native_local_replacement_preserves_existing_descriptor_identity_policy(tmp_path, strict):
    path = tmp_path / "source"
    path.write_bytes(b"abcdefgh")
    with path.open("rb") as original:
        source = _ByteSource.from_fd(original.fileno(), strict_identity=strict)
        before = os.fstat(original.fileno())
        with contextlib.closing(source.open_reader(4)) as reader:
            assert reader.read(1) == b"a"
            replacement = tmp_path / "replacement"
            replacement.write_bytes(b"12345678")
            replacement.replace(path)
            after = os.fstat(original.fileno())
            # Match the existing descriptor policy, not a pathname watch. On
            # Linux a fast unlink can retain the same ctime tick. The pinned
            # inode still contains the original bytes in that case.
            if strict and before.st_ctime_ns != after.st_ctime_ns:
                with pytest.raises(OSError, match="source changed"):
                    reader.read(1)
                with pytest.raises(OSError, match="source changed"):
                    source.read_at(0, 1)
            else:
                assert reader.read(1) == b"b"
                reader.seek(5)
                assert reader.read(2) == b"fg", "reader reopened the replaced pathname"
                assert source.read_at(0, 3) == b"abc"


def test_native_local_source_rejects_bad_descriptors_ranges_and_nonfiles(tmp_path):
    with pytest.raises(OSError):
        _ByteSource.from_fd(-1)
    r, w = os.pipe()
    try:
        with pytest.raises(OSError, match="regular file"):
            _ByteSource.from_fd(r)
    finally:
        os.close(r)
        os.close(w)
    path = tmp_path / "source"
    path.write_bytes(b"abc")
    with path.open("rb") as original:
        source = _ByteSource.from_fd(original.fileno())
    for offset, count in [(2, 2), (4, 0), (2**64 - 1, 1)]:
        with pytest.raises(ValueError):
            source.read_at(offset, count)
    assert source.read_at(3, 0) == b""


def test_native_local_queries_and_cursor_closes_have_separate_stop_scopes(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"abcdefgh")
    with path.open("rb") as original:
        source = _ByteSource.from_fd(original.fileno())
    query = QueryCancelToken()
    binding = bind_cancel_token(query)
    try:
        first = source.open_reader(8)
        second = source.open_reader(8)
        assert first.read(1) == b"a"
        first.close()
        assert not query.is_set()
        assert second.read(1) == b"a"
        query.cancel()
        with pytest.raises(QueryCancelledError):
            second.read(1)
        with pytest.raises(QueryCancelledError):
            source.read_at(0, 1)
    finally:
        reset_cancel_token(binding)
        first.close()
        second.close()
    with contextlib.closing(source.open_reader(8)) as fresh:
        assert fresh.read(8) == b"abcdefgh"


def test_native_local_many_cursors_share_no_seek_position(tmp_path):
    path = tmp_path / "source"
    data = bytes(range(256)) * 256
    path.write_bytes(data)
    with path.open("rb") as original:
        source = _ByteSource.from_fd(original.fileno())

    def consume(start):
        with contextlib.closing(source.open_reader(97)) as reader:
            for offset in range(start, len(data) - 8, 509):
                reader.seek(offset)
                assert reader.read(8) == data[offset : offset + 8]

    with ThreadPoolExecutor(max_workers=8) as workers:
        list(workers.map(consume, range(16)))


def matching_descriptors(pinned):
    found = 0
    for name in os.listdir("/dev/fd"):
        try:
            stat = os.fstat(int(name))
        except (OSError, ValueError):
            continue
        found += (stat.st_dev, stat.st_ino) == (pinned.st_dev, pinned.st_ino)
    return found


def test_closed_native_source_releases_owner_but_not_active_cursors(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"abc")
    pinned = path.stat()
    with path.open("rb") as original:
        source = _ByteSource.from_fd(original.fileno())
    reader = source.open_reader(2)
    source.close()
    source.close()
    with pytest.raises(ValueError, match="closed"):
        source.open_reader(2)
    assert reader.read(3) == b"ab"  # Native reads retain the configured byte bound.
    assert reader.read(3) == b"c"
    assert matching_descriptors(pinned) == 1
    reader.close()
    assert matching_descriptors(pinned) == 0


def test_native_local_cursors_release_descriptors(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"abc")
    with path.open("rb") as original:
        pinned = os.fstat(original.fileno())

        baseline = matching_descriptors(pinned)
        for _ in range(25):
            source = _ByteSource.from_fd(original.fileno())
            reader = source.open_reader(2)
            assert reader.read(1) == b"a"
            del source
            reader.close()
            del reader
        gc.collect()
        assert matching_descriptors(pinned) == baseline
