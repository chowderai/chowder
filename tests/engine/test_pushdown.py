"""Producer predicate pushdown must prune work and match an unfiltered control.

Inexact structural bounds retain DataFusion's filter. Synthetic media tests check
both returned rows and avoided decoding/source reads, so downstream re-filtering alone
cannot satisfy the test.
"""

from __future__ import annotations

import wave
from pathlib import Path
from types import SimpleNamespace

import chowder
import pytest
from chowder._cache import _results as result_cache
from chowder.arrow._producer import document as document_producer
from chowder.arrow._producer import media as producer
from chowder.arrow._producer import media_stream
from chowder.arrow._producer.media._audio import _count_one_blob
from chowder.arrow._producer.media._decode import _grid_bounds
from chowder.reader_config import ReaderConfig

from tests._media_fixtures import write_video
from tests._media_guards import forbid_pyav


@pytest.fixture(autouse=True)
def native_media_only(monkeypatch):
    forbid_pyav(monkeypatch)


@pytest.fixture
def native_calls(monkeypatch):
    """Stub only inference; retain real bounded decoding and sample advancement."""
    # A stub has no real model identity; do not resolve one through transcript caching.
    monkeypatch.setenv("CHOWDER_MEDIA_CACHE", "0")
    calls = []

    class Session:
        def run(self, pcm, left, eof, cancel):
            assert not cancel()
            calls.append(len(pcm) // 4)
            return [], min(480000, len(pcm) // 4 - left)

        def close(self):
            pass

    monkeypatch.setattr(
        media_stream, "local_transcriber", lambda *_: SimpleNamespace(native_windows=Session)
    )
    return calls


def _write_mp4(path: Path, *, seconds: int = 20, src_fps: int = 5) -> None:
    write_video(path, seconds=seconds, src_fps=src_fps)


def _write_wav(path: Path, *, seconds: int = 20) -> None:
    """``seconds`` of silent mono PCM audio @ 16 kHz — enough to window without transcription."""
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(bytes(seconds * 16000 * 2))


def _rows(engine: chowder.Engine, sql: str) -> list[dict]:
    return engine.sql(sql).to_arrow_table().to_pylist()


@pytest.mark.parametrize("bound", [2**63, 2**64 - 1])
def test_unsigned_structural_hint_preserves_full_integer_range(tmp_path, bound):
    import pyarrow as pa
    from chowder._native import PyGenProvider

    observed = []
    values = [0, 2**63 - 1, 2**63, 2**64 - 1]
    schema = pa.schema([("position", pa.uint64())])

    def factory(hints):
        rows = values
        for column, op, literal in hints.filters or []:
            observed.append((column, op, literal))
            assert column == "position" and op == "<"
            rows = [value for value in rows if value < literal]
        table = pa.table({"position": rows}, schema=schema)
        if hints.columns is not None:
            table = table.select(hints.columns)
        yield from table.to_batches()

    with chowder.Engine(cache_dir=str(tmp_path / "cache")) as engine:
        engine._session.register_table(
            "positions", PyGenProvider(schema, factory, pushdown_cols=["position"])
        )
        result = _rows(engine, f"SELECT * FROM positions WHERE position < {bound}")
    assert observed == [("position", "<", bound)]
    assert result == [{"position": value} for value in values if value < bound]


def test_grid_bounds_none_and_empty() -> None:
    assert _grid_bounds(None, 1.0) == (0, None)
    assert _grid_bounds([], 1.0) == (0, None)


def test_grid_bounds_index_columns_exact() -> None:
    # Public window numbers are one-based; returned private grid indices are zero-based.
    assert _grid_bounds([("window_number", ">=", 15)], 1.0) == (14, None)
    lo, hi = _grid_bounds([("window_number", "=", 4)], 1.0)
    assert lo == 3 and hi == 3


def test_grid_bounds_time_columns_have_margin() -> None:
    # frame_timestamp_s maps to k via window_s, widened 1 window each open side (seek/PTS drift).
    lo, hi = _grid_bounds(
        [("frame_timestamp_s", ">=", 10.0), ("frame_timestamp_s", "<=", 20.0)], 5.0
    )
    assert lo <= 2 and hi is not None and hi >= 4  # [10,20]/5 = [2,4], margins widen it

    # end_s is the window END → its index is val/window_s - 1.
    _, hi2 = _grid_bounds([("end_s", "<=", 30.0)], 5.0)
    assert hi2 is not None and hi2 >= 5


def test_grid_bounds_never_under_selects() -> None:
    # The contract: the returned range must COVER every window the strict predicate keeps (it may
    # over-cover; the FilterExec trims). Check a few window_s values don't clip the true answer.
    for w in (1.0, 2.5, 5.0):
        lo, _ = _grid_bounds([("frame_timestamp_s", ">=", 7.0)], w)
        assert lo <= 7.0 / w


def _video_producer_rows(path: Path, filters) -> int:
    return sum(
        b.num_rows
        for b in producer.iter_video_batches(
            str(path), window_s=1, columns=["frame_timestamp_s"], filters=filters
        )
    )


def test_video_producer_prunes_the_grid(tmp_path: Path) -> None:
    """The producer emits FEWER rows for a pushed range than the full grid — it enumerated/decoded
    only the sliced windows (the FilterExec above, not tested here, trims the margin to exact)."""
    p = tmp_path / "clip.mp4"
    _write_mp4(p, seconds=20)
    full = _video_producer_rows(p, None)
    assert full == 20
    upper = _video_producer_rows(p, [("frame_timestamp_s", "<", 5.0)])
    assert upper < full
    assert upper <= 7  # ~5 windows + the 1-window conservative margin
    between = _video_producer_rows(
        p, [("frame_timestamp_s", ">=", 8.0), ("frame_timestamp_s", "<=", 12.0)]
    )
    assert between < full
    assert between >= 5


def test_video_seek_path_prunes(tmp_path: Path) -> None:
    """The remote SEEK peer (``iter_video_batches_from_blobs``) also slices the grid — a time range
    seeks only its windows, the biggest win (native seekable cursors can reuse buffered
    ranges/response continuations)."""
    import io

    from chowder.arrow._producer.shared import BlobSource

    p = tmp_path / "clip.mp4"
    _write_mp4(p, seconds=20)
    data = p.read_bytes()

    def rows(filters):
        blob = BlobSource(name=str(p), read=lambda: data, open_handle=lambda: io.BytesIO(data))
        return sum(
            b.num_rows
            for b in producer.iter_video_batches_from_blobs(
                [blob], window_s=1, columns=["frame_timestamp_s"], filters=filters
            )
        )

    assert rows(None) == 20
    assert rows([("frame_timestamp_s", "<", 5.0)]) <= 7


def test_audio_producer_prunes_the_grid(tmp_path: Path) -> None:
    p = tmp_path / "a.wav"
    _write_wav(p, seconds=20)

    def rows(filters):
        return sum(
            b.num_rows
            for b in producer.iter_audio_batches(
                str(p), window_s=1, columns=["start_s"], filters=filters
            )
        )

    assert rows(None) == 20
    assert rows([("window_number", ">=", 16)]) == 5


def test_video_pushdown_equals_control(tmp_path: Path) -> None:
    p = tmp_path / "clip.mp4"
    _write_mp4(p, seconds=20)
    with chowder.Engine() as e:
        full = _rows(e, f"SELECT window_number, frame_timestamp_s FROM read_videos('{p}', 1)")
        for pred, keep in [
            (
                "frame_timestamp_s >= 5 AND frame_timestamp_s < 10",
                lambda r: 5 <= r["frame_timestamp_s"] < 10,
            ),
            ("frame_timestamp_s BETWEEN 8 AND 12", lambda r: 8 <= r["frame_timestamp_s"] <= 12),
            ("window_number = 3", lambda r: r["window_number"] == 3),
            ("window_number >= 15", lambda r: r["window_number"] >= 15),
        ]:
            got = _rows(
                e,
                f"SELECT window_number, frame_timestamp_s FROM read_videos('{p}', 1) WHERE {pred}",
            )
            want = [r for r in full if keep(r)]
            assert got == want, pred


def test_audio_pushdown_equals_control(tmp_path: Path) -> None:
    p = tmp_path / "a.wav"
    _write_wav(p, seconds=20)
    with chowder.Engine() as e:
        full = _rows(e, f"SELECT window_number, start_s, end_s FROM read_audio('{p}', 1)")
        for pred, keep in [
            ("start_s BETWEEN 8 AND 12", lambda r: 8 <= r["start_s"] <= 12),
            ("end_s <= 5", lambda r: r["end_s"] <= 5),
            ("window_number >= 15", lambda r: r["window_number"] >= 15),
        ]:
            got = _rows(
                e, f"SELECT window_number, start_s, end_s FROM read_audio('{p}', 1) WHERE {pred}"
            )
            want = [r for r in full if keep(r)]
            assert got == want, pred


def _plan(engine: chowder.Engine, sql: str) -> str:
    return engine._session.physical_plan_string(sql)


def test_pushed_predicate_marks_the_scan_and_keeps_filterexec(tmp_path: Path) -> None:
    p = tmp_path / "clip.mp4"
    _write_mp4(p, seconds=20)
    with chowder.Engine() as e:
        q = f"SELECT frame_timestamp_s FROM read_videos('{p}', 1) WHERE frame_timestamp_s >= 5"
        plan = _plan(e, q)
        assert "PyGenExec: pushdown=[" in plan
        assert "FilterExec" in plan


def test_manifest_predicate_marks_scan_and_keeps_filterexec(tmp_path: Path) -> None:
    p = tmp_path / "clip.mp4"
    _write_mp4(p, seconds=20)
    with chowder.Engine() as e:
        plan = _plan(
            e, f"SELECT frame_timestamp_s FROM read_videos('{p}', 1) WHERE window_count > 3"
        )
        assert "PyGenExec: pushdown=[window_count>3]" in plan
        assert "FilterExec" in plan


def test_content_predicate_is_not_pushed(tmp_path: Path) -> None:
    """A content-derived field has no cheap manifest authority and stays above the scan."""
    from PIL import Image

    for i in range(3):
        Image.new("RGB", (10 + i, 10)).save(tmp_path / f"img{i}.png")
    with chowder.Engine() as e:
        plan = _plan(e, f"SELECT width FROM read_images('{tmp_path}/*.png') WHERE width > 10")
        assert "PyGenExec: pushdown=[" not in plan


def test_media_manifest_pushdown_equals_control(tmp_path: Path) -> None:
    """Mixed sources retain exactly the files whose constant duration/count can satisfy WHERE."""
    _write_mp4(tmp_path / "short.mp4", seconds=4)
    _write_mp4(tmp_path / "long.mp4", seconds=9)
    _write_wav(tmp_path / "short.wav", seconds=4)
    _write_wav(tmp_path / "long.wav", seconds=9)
    with chowder.Engine() as e:
        videos = _rows(
            e,
            f"SELECT DISTINCT source FROM read_videos('{tmp_path}/*.mp4', 1) WHERE duration_s <= 5",
        )
        audio = _rows(
            e,
            f"SELECT DISTINCT source FROM read_audio('{tmp_path}/*.wav', 1) WHERE window_count = 4",
        )
    assert [Path(row["source"]).name for row in videos] == ["short.mp4"]
    assert [Path(row["source"]).name for row in audio] == ["short.wav"]


@pytest.mark.parametrize(("kind", "suffix"), [("video", "mp4"), ("audio", "wav")])
def test_manifest_rejection_precedes_decode_and_transcription(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, suffix: str, native_calls
) -> None:
    """A rejected source never decodes PCM; accepted sources never need a full hash."""
    write = _write_mp4 if kind == "video" else _write_wav
    write(tmp_path / f"short.{suffix}", seconds=4)
    write(tmp_path / f"long.{suffix}", seconds=9)
    monkeypatch.setattr(
        result_cache, "sha256_of_open_file", lambda *_: pytest.fail("whole-source hash")
    )
    iterator = producer.iter_video_batches if kind == "video" else producer.iter_audio_batches
    rows = [
        row
        for batch in iterator(
            str(tmp_path / f"*.{suffix}"),
            window_s=1,
            columns=["source", "duration_s", "transcript"],
            filters=[("duration_s", "<=", 5)],
        )
        for row in batch.to_pylist()
    ]
    assert {Path(row["source"]).name for row in rows} == {f"short.{suffix}"}
    assert native_calls == ([4 * 16000] if kind == "audio" else [])


def test_remote_video_manifest_filter_never_fetches_whole_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both headers use seekable handles; rejected sources and silent video need no ASR."""
    import io

    from chowder.arrow._producer.shared import BlobSource

    short_path, long_path = tmp_path / "short.mp4", tmp_path / "long.mp4"
    _write_mp4(short_path, seconds=4)
    _write_mp4(long_path, seconds=9)
    payloads = {"short.mp4": short_path.read_bytes(), "long.mp4": long_path.read_bytes()}
    reads: list[str] = []

    def blob(name: str) -> BlobSource:
        data = payloads[name]

        def read() -> bytes:
            reads.append(name)
            return data

        return BlobSource(name=name, read=read, open_handle=lambda: io.BytesIO(data))

    monkeypatch.setattr(
        media_stream.NativeMediaSource,
        "blocks",
        lambda *_: pytest.fail("video has no audio stream"),
    )
    rows = [
        row
        for batch in producer.iter_video_batches_from_blobs(
            [blob("short.mp4"), blob("long.mp4")],
            window_s=1,
            columns=["source", "duration_s", "transcript"],
            filters=[("duration_s", "<=", 5)],
            _reader_config=ReaderConfig(source_concurrency=1),
        )
        for row in batch.to_pylist()
    ]
    assert {row["source"] for row in rows} == {"short.mp4"}
    assert reads == []


def test_remote_audio_manifest_rejection_precedes_decode(tmp_path: Path, native_calls) -> None:
    import io

    from chowder.arrow._producer.shared import BlobSource

    short_path, long_path = tmp_path / "short.wav", tmp_path / "long.wav"
    _write_wav(short_path, seconds=4)
    _write_wav(long_path, seconds=9)
    payloads = {"short.wav": short_path.read_bytes(), "long.wav": long_path.read_bytes()}
    reads: list[str] = []

    def blob(name: str) -> BlobSource:
        data = payloads[name]

        def read() -> bytes:
            reads.append(name)
            return data

        return BlobSource(name=name, read=read, open_handle=lambda: io.BytesIO(data))

    rows = [
        row
        for batch in producer.iter_audio_batches_from_blobs(
            [blob("short.wav"), blob("long.wav")],
            window_s=1,
            columns=["source", "duration_s", "transcript"],
            filters=[("window_count", "=", 4)],
            _reader_config=ReaderConfig(source_concurrency=1),
        )
        for row in batch.to_pylist()
    ]
    assert {row["source"] for row in rows} == {"short.wav"}
    assert reads == []
    assert native_calls == [4 * 16000]


def test_irrelevant_manifest_predicates_do_not_add_a_header_prepass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An irrelevant filter adds no separate header prepass to the pinned source handle."""
    import io

    from chowder.arrow._producer.shared import BlobSource

    path = tmp_path / "clip.mp4"
    _write_mp4(path, seconds=2)
    data = path.read_bytes()
    handles: list[bool] = []

    def open_handle():
        handles.append(True)
        return io.BytesIO(data)

    for filters in (None, [("duration_s", "!=", 2)]):
        list(
            producer.iter_video_batches_from_blobs(
                [BlobSource(name="clip.mp4", read=lambda: data, open_handle=open_handle)],
                window_s=1,
                columns=["source", "transcript"],
                filters=filters,
                _reader_config=ReaderConfig(source_concurrency=1),
            )
        )
    assert handles == [True, True]


def test_manifest_source_open_failure_never_falls_back_to_whole_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transport failure cannot silently reintroduce unbounded whole-object fetching."""
    from chowder.arrow._producer.shared import BlobSource

    path = tmp_path / "clip.mp4"
    _write_mp4(path, seconds=2)
    data = path.read_bytes()
    reads: list[bool] = []

    def read() -> bytes:
        reads.append(True)
        return data

    def broken_handle():
        raise RuntimeError("range transport unavailable")

    with pytest.raises(RuntimeError, match="range transport unavailable"):
        list(
            producer.iter_video_batches_from_blobs(
                [BlobSource(name="clip.mp4", read=read, open_handle=broken_handle)],
                window_s=1,
                columns=["source", "transcript"],
                filters=[("duration_s", "<=", 3)],
                _reader_config=ReaderConfig(source_concurrency=1),
            )
        )
    assert reads == []


def test_invalid_manifest_source_closes_handle_without_whole_object_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid media closes its pinned handle and skips the source without a full download."""
    import io

    from chowder.arrow._producer.shared import BlobSource

    path = tmp_path / "clip.mp4"
    _write_mp4(path, seconds=2)
    handles: list[io.BytesIO] = []

    def open_handle() -> io.BytesIO:
        handle = io.BytesIO(b"not a media container")
        handles.append(handle)
        return handle

    def read() -> bytes:
        pytest.fail("invalid media triggered whole-object fetching")

    rows = [
        row
        for batch in producer.iter_video_batches_from_blobs(
            [BlobSource(name="clip.mp4", read=read, open_handle=open_handle)],
            window_s=1,
            columns=["source", "transcript"],
            filters=[("duration_s", "<=", 3)],
            _reader_config=ReaderConfig(source_concurrency=1),
        )
        for row in batch.to_pylist()
    ]
    assert rows == []
    assert len(handles) == 1
    assert handles[0].closed


def test_manifest_probe_stays_lazy_under_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A LIMIT closes after the first accepted source instead of probing the remaining feed."""
    import io

    from chowder.arrow._producer.shared import BlobSource

    paths = [tmp_path / f"clip{i}.mp4" for i in range(3)]
    for path in paths:
        _write_mp4(path, seconds=2)
    payloads = [path.read_bytes() for path in paths]
    discovered: list[str] = []

    def blobs():
        for i, data in enumerate(payloads):
            name = f"clip{i}.mp4"
            discovered.append(name)
            yield BlobSource(
                name=name,
                read=lambda d=data: d,
                open_handle=lambda d=data: io.BytesIO(d),
            )

    rows = [
        row
        for batch in producer.iter_video_batches_from_blobs(
            blobs(),
            window_s=1,
            columns=["source", "transcript"],
            filters=[("duration_s", "<=", 3)],
            limit=1,
            _reader_config=ReaderConfig(source_concurrency=1),
        )
        for row in batch.to_pylist()
    ]
    assert len(rows) == 1
    assert discovered == ["clip0.mp4"]


def test_count_probe_without_seekable_source_never_fetches_whole_object():
    from chowder.arrow._producer.shared import BlobSource

    blob = BlobSource(name="clip.wav", read=lambda: pytest.fail("whole-object count probe"))
    assert _count_one_blob("audio", blob, 1) is None


@pytest.mark.parametrize("valid", [False, True])
def test_count_probe_closes_source_handle(tmp_path, valid):
    import io

    from chowder.arrow._producer.shared import BlobSource

    path = tmp_path / "clip.wav"
    _write_wav(path, seconds=2)
    handle = io.BytesIO(path.read_bytes() if valid else b"not audio")
    blob = BlobSource(
        name="clip.wav", read=lambda: pytest.fail("whole read"), open_handle=lambda: handle
    )
    assert _count_one_blob("audio", blob, 1) == (2 if valid else 0)
    assert handle.closed


def test_pushdown_composes_with_limit(tmp_path: Path) -> None:
    p = tmp_path / "clip.mp4"
    _write_mp4(p, seconds=20)
    with chowder.Engine() as e:
        rows = _rows(
            e,
            f"SELECT frame_timestamp_s FROM read_videos('{p}', 1) "
            "WHERE frame_timestamp_s >= 5 LIMIT 2",
        )
        assert len(rows) == 2
        assert all(r["frame_timestamp_s"] >= 5 for r in rows)


def test_count_star_with_pushed_where_is_correct(tmp_path: Path) -> None:
    """``count(*) WHERE <pushed>`` runs a real scan + FilterExec + aggregate (the count-probe rule
    declines when scan.filters is non-empty) — so the count is exact, not the whole-file probe."""
    p = tmp_path / "clip.mp4"
    _write_mp4(p, seconds=20)
    with chowder.Engine() as e:
        n = _rows(
            e,
            f"SELECT count(*) AS n FROM read_videos('{p}', 1) WHERE frame_timestamp_s < 5",
        )[0]["n"]
        assert n == 5


_DOC_DATA = Path(__file__).resolve().parent.parent / "data"
_FORM_11K = _DOC_DATA / "synthetic-text-10-pages.pdf"


def test_page_ceiling_upper_bounds_only() -> None:
    """`_page_ceiling` maps pushed `page_number <cmp> literal` to the max 1-based page to explode.
    Only
    UPPER bounds tighten it (`page_number` is 1-indexed); a lower bound / `!=` / non-page column is
    left to
    the FilterExec (the page lower-bound is deferred — it would break the reducer's cross-page
    passes)."""
    assert document_producer._page_ceiling([("page_number", "<=", 5)]) == 5
    assert document_producer._page_ceiling([("page_number", "<", 5)]) == 4
    assert document_producer._page_ceiling([("page_number", "=", 5)]) == 5
    assert document_producer._page_ceiling([("page_number", "<=", 8), ("page_number", "<", 4)]) == 3
    assert document_producer._page_ceiling([("page_number", ">=", 3)]) is None
    assert document_producer._page_ceiling([("page_number", "!=", 3)]) is None
    assert document_producer._page_ceiling([("page_count", "<=", 5)]) is None
    assert document_producer._page_ceiling(None) is None


def test_read_documents_page_predicate_is_pushed() -> None:
    """Push ``WHERE page_number <= k`` onto the read_documents scan.

    The plan shows ``pushdown=[page_number…]`` with the ``FilterExec`` above (Inexact). A content
    predicate is NOT pushed.
    """
    if not _FORM_11K.exists():
        pytest.skip("PDF fixture missing")
    with chowder.Engine() as e:
        q = f"SELECT page_number FROM read_documents('{_FORM_11K}') WHERE page_number <= 3"
        plan = e._session.physical_plan_string(q)
        assert "PyGenExec: pushdown=[page_number<=3]" in plan
        assert "FilterExec" in plan
        # A predicate on undeclared derived payload field has_table is not pushed.
        cq = f"SELECT page_number FROM read_documents('{_FORM_11K}') WHERE has_table"
        assert "pushdown=[" not in e._session.physical_plan_string(cq)


def test_read_documents_page_ceiling_end_to_end() -> None:
    """End-to-end: WHERE page_number <= 2 returns the leading two page skeletons.
    This metadata-only projection uses page-tree probing and the structural ceiling;
    it does not run ONNX parsing or observe the content explode count."""
    if not _FORM_11K.exists():
        pytest.skip("PDF fixture missing")
    with chowder.Engine() as e:
        rows = _rows(
            e,
            f"SELECT page_number FROM read_documents('{_FORM_11K}') "
            "WHERE page_number <= 2 ORDER BY page_number",
        )
        assert [r["page_number"] for r in rows] == [1, 2]


def test_filter_literal_floats_never_constrain_integer_bounds() -> None:
    """``int()`` TRUNCATES a float (``int(1000.5) == 1000``), which flips the ``<`` → ``v-1``
    arithmetic from conservative to UNDER-inclusive: ``size_bytes < 1000.5`` must KEEP a
    1000-byte file. A non-integral literal therefore must not constrain the bound at all
    (robust at this layer by contract, not by DataFusion's incidental
    cast-wrapping of coerced comparisons); an exactly-integral float still constrains."""
    from chowder.arrow._producer.image import _size_bounds
    from chowder.arrow._producer.shared import _pushed_upper_ceiling

    assert _size_bounds([("size_bytes", "<", 1000.5)]) == (0, None)
    assert _size_bounds([("size_bytes", ">", 99.5)]) == (0, None)
    assert _size_bounds([("size_bytes", "<", True)]) == (0, None)  # a bool is not a byte size
    assert _size_bounds([("size_bytes", "<", 1000.0)]) == (0, 999)
    assert _pushed_upper_ceiling([("page_number", "<", 3.5)], "page_number") is None
    assert _pushed_upper_ceiling([("page_number", "<=", 3.0)], "page_number") == 3
