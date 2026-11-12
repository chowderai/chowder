"""One query's leases open together: its first real remote work triggers its AI leases.

A query over uncached documents with an AI expression needs a document lane and an AI route, each
on its own data lease, and each may wait for a cold processing server. The AI lease must not wait
for the first parsed row: opening the document lane (or sending the first media exchange) opens
the AI route's lease at the same time, so the servers start concurrently. A query that sends no
remote work (a full cache replay) still leases nothing, and an early lease nobody takes is
released when the query ends: the release assertions below run while the Engine (and so its
session) is still open, so they prove the query's group released the lease, not session close.

The test server here can hold a lease's grant (heartbeating) until a condition holds, e.g. until
it has seen the AI lease request: on a client that leases sequentially, the AI request only
follows the first parsed row, so it never arrives while the lane waits.
"""

import logging
import threading
import time

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder.engine._data_lease import DataLeases, LeaseCallContext
from chowder.engine._flight import ChowderFlightServer

from tests.arrow.test_media_stream import make_video
from tests.engine._mock_inference import _NATIVE_DIM, MockInference
from tests.engine.test_parse_source_window import _stub_documents

INFER = "SELECT infer(content, 'firm?', BOOL)['output'] AS out FROM read_documents('{glob}')"
# No row reaches the AI operator, but the documents are parsed (so a lane is leased).
NO_AI_ROWS = INFER + " WHERE page_number < 0"
BOTH = (
    "SELECT infer(content, 'firm?', BOOL)['output'] AS out, "
    "embed(content)['output'] AS vec FROM read_documents('{glob}')"
)
# Frames are decoded remotely (and cached), but no row reaches the AI operator.
MEDIA = (
    "SELECT infer(CAST(window_number AS VARCHAR), 'firm?', BOOL)['output'] AS out "
    "FROM read_videos('{path}', 5) WHERE image IS NULL"
)
TEXTS = [f"a firm row {i}" if i % 2 else f"row {i}" for i in range(6)]
# Holding a grant longer than this means the awaited lease was not requested concurrently.
HOLD_S = 4.0


def _wait(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.05)


@pytest.fixture
def mock():
    mock = MockInference(keyword="firm")
    mock.start()
    yield mock
    mock.stop()


def _endpoints(mock):
    return {
        # Pinned model hashes make both routes' results cacheable (their output identity).
        "infer:bool": {"url": mock.url, "model": "mock-bool", "model_hash": "b" * 64},
        "embed": {
            "url": mock.url,
            "model": "mock-embed",
            "model_hash": "e" * 64,
            "dim": _NATIVE_DIM,
        },
    }


class _Server:
    """A server that leases document lanes, media and AI routes, recording each lease request.

    ``hold`` maps a face (or ``"ai:<route>"``) to a condition over this server: that lease's
    grant waits, heartbeating, until the condition holds or ``HOLD_S`` passes (forever when
    the condition is ``None``); ``"exchange:<fn>"`` holds an exchange's start the same way
    (bounded). ``concurrent`` records, per hold, whether its condition held.
    ``refuse_ai`` refuses AI leases with that reason."""

    def __init__(self, mock, monkeypatch, *, hold=None, refuse_ai=None, documents=True):
        self.leases = DataLeases("grpc+tls://127.0.0.1:0")
        self.server = ChowderFlightServer(
            "grpc://127.0.0.1:0",
            inference_endpoints=_endpoints(mock),
            data_leases=self.leases,
            ai_leases=True,
            reader_config={"source_concurrency": 2},
            **({"document_lanes": 1} if documents else {}),
        )
        self.requests: list[tuple[str, str | None]] = []
        self.concurrent: list[bool] = []
        self.abandoned: list[str] = []
        # Diagnostics for held grants: which are being held now, and how each one ended
        # ("grant", "cancel seen", or "write failed": the client left between the check and
        # the heartbeat, so the write raised before is_cancelled() said so).
        self.holding: set[str] = set()
        self.ended: dict[str, str] = {}
        self.ai_exchanges: list[object] = []
        self._lock = threading.Lock()
        hold = hold or {}
        serve = self.leases.serve

        def observed(writer, is_cancelled, principal=None, request=None):
            face = (request or {}).get("face", "media")
            route = (request or {}).get("route")
            with self._lock:
                self.requests.append((face, route))
            if face == "ai" and refuse_ai:
                raise flight.FlightUnavailableError(refuse_ai)
            name = f"ai:{route}" if face == "ai" else face
            if name in hold:
                with self._lock:
                    self.holding.add(name)
                try:
                    ended = self._hold(name, hold[name], writer, is_cancelled)
                finally:
                    with self._lock:
                        self.holding.discard(name)
                if ended != "grant":
                    return None
            return serve(writer, is_cancelled, principal, request)

        monkeypatch.setattr(self.leases, "serve", observed)
        dispatch = self.server._dispatch_exchange

        def exchanges(req, context, *args, **kwargs):
            if req.get("fn") in {"infer", "embed"}:
                self.ai_exchanges.append(
                    context._lease if isinstance(context, LeaseCallContext) else None
                )
            return dispatch(req, context, *args, **kwargs)

        monkeypatch.setattr(self.server, "_dispatch_exchange", exchanges)
        request = self.server._exchange_request

        def held_exchange(command):
            # ``"exchange:<fn>"`` holds that exchange's start (bounded) until its condition.
            req = request(command)
            until = hold.get(f"exchange:{req.get('fn')}")
            if until is not None:
                deadline = time.monotonic() + HOLD_S
                while not until(self) and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.concurrent.append(until(self))
            return req

        monkeypatch.setattr(self.server, "_exchange_request", held_exchange)

    def _hold(self, name, until, writer, is_cancelled):
        """Hold ``name``'s grant, heartbeating, until ``until`` holds (bounded by ``HOLD_S``;
        forever when it is ``None``) or the client leaves. Returns how the hold ended."""
        deadline = time.monotonic() + HOLD_S
        ended = "grant"
        try:
            while until is None or (not until(self) and time.monotonic() < deadline):
                if is_cancelled():
                    ended = "cancel seen"
                    break
                try:
                    writer.write_metadata(b'{"type":"heartbeat"}')
                except flight.FlightCancelledError:
                    # The exchange drops its reply channel just before it flags cancellation,
                    # so a heartbeat racing the client's exit fails first: also abandonment.
                    ended = "write failed"
                    break
                time.sleep(0.05)
        except BaseException as error:
            with self._lock:
                self.ended[name] = f"raised {error!r}"
            raise
        with self._lock:
            self.ended[name] = ended
            if ended != "grant":
                self.abandoned.append(name)
        if ended == "grant":
            self.concurrent.append(until(self))
        return ended

    def hold_report(self, name):
        with self._lock:
            if name in self.holding:
                return f"{name} is still held: the client never cancelled it (a leak)"
            return f"{name} ended as {self.ended.get(name, 'never held')!r}"

    def engine(self, cache):
        return chowder.Engine(location=f"grpc://127.0.0.1:{self.server.port}", cache_dir=str(cache))

    def asked(self, face, route=None):
        with self._lock:
            return sum(1 for f, r in self.requests if f == face and route in (None, r))

    def active(self, face):
        """Leases of ``face`` the server holds now (idle requires zero active query leases)."""
        with self.leases._lock:
            return sum(1 for lease in self.leases._leases.values() if lease.face == face)

    def ai_idle(self):
        return self.active("ai") == 0

    def idle(self):
        return self.leases.statistics()["active"] == 0


# Hold the lane's grant until the AI lease request arrived, so it is observed before the query
# can finish (and close its group) whatever the scheduling.
AI_FIRST = {"parse": lambda s: s.asked("ai") >= 1}


def _rows(engine, sql):
    return engine.sql(sql).to_arrow_table().to_pylist()


def test_the_ai_lease_opens_while_the_document_lane_waits(mock, tmp_path, monkeypatch):
    glob, pages = _stub_documents(monkeypatch, tmp_path, 2)
    server = _Server(mock, monkeypatch, hold={"parse": lambda s: s.asked("ai") >= 1})
    try:
        cache = tmp_path / "cache"
        with server.engine(cache) as engine:
            rows = _rows(engine, INFER.format(glob=glob))
            assert len(rows) == 2 * pages > 0
            # The AI route's lease was requested while the lane's grant was still pending.
            assert server.concurrent == [True], "the AI lease waited for the document lane"
            # Exactly once: one AI lease, and every AI exchange ran on it.
            assert server.asked("ai") == 1
            assert server.ai_exchanges and None not in server.ai_exchanges
            assert len({id(lease) for lease in server.ai_exchanges}) == 1
            _wait(server.idle)
        # A full cache replay still leases nothing: no remote work, so nothing triggers.
        before = list(server.requests)
        with server.engine(cache) as engine:
            assert _rows(engine, INFER.format(glob=glob)) == rows
        assert server.requests == before, "a full cache replay leased"
    finally:
        server.server.shutdown()


def test_two_ai_routes_both_lease_at_the_trigger(mock, tmp_path, monkeypatch):
    glob, pages = _stub_documents(monkeypatch, tmp_path, 1)
    server = _Server(mock, monkeypatch, hold={"parse": lambda s: s.asked("ai") >= 2})
    try:
        with server.engine(tmp_path / "cache") as engine:
            rows = _rows(engine, BOTH.format(glob=glob))
            assert len(rows) == pages > 0 and all(len(row["vec"]) > 0 for row in rows)
            assert server.concurrent == [True], "a route's lease waited for the document lane"
            assert server.asked("ai", "embed") == server.asked("ai", "infer:bool") == 1
            # One lease per route, each taken by its stream.
            assert len({id(lease) for lease in server.ai_exchanges}) == 2
            assert None not in server.ai_exchanges
            _wait(server.idle)
    finally:
        server.server.shutdown()


def test_an_untaken_early_lease_is_released_when_the_query_ends(mock, tmp_path, monkeypatch):
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 2)
    server = _Server(mock, monkeypatch, hold=AI_FIRST)
    try:
        with server.engine(tmp_path / "cache") as engine:
            assert _rows(engine, NO_AI_ROWS.format(glob=glob)) == []
            # The lane opened, so the AI route leased early; no row took it: released by the
            # query, with the session still open.
            assert server.asked("ai") == 1
            assert server.ai_exchanges == []
            _wait(server.idle)
    finally:
        server.server.shutdown()


def test_an_exhausted_reader_still_referenced_releases_its_early_lease(mock, tmp_path, monkeypatch):
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 2)
    server = _Server(mock, monkeypatch, hold=AI_FIRST)
    try:
        with server.engine(tmp_path / "cache") as engine:
            # An exported Arrow reader: exhausting it does not drop it (nor its execution).
            reader = pa.RecordBatchReader.from_stream(engine.sql(NO_AI_ROWS.format(glob=glob)))
            assert reader.read_all().num_rows == 0
            assert server.asked("ai") == 1
            # The reader is exhausted but alive: its query must not hold the untaken lease.
            _wait(server.idle)
            reader.close()
    finally:
        server.server.shutdown()


def test_a_reader_that_ended_on_an_error_still_referenced_releases_its_early_lease(
    mock, tmp_path, monkeypatch
):
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 2)
    server = _Server(mock, monkeypatch, hold=AI_FIRST)
    # The cast fails on the first parsed page: an error batch, before any row reaches the AI.
    sql = INFER.format(glob=glob) + " WHERE CAST(content AS INT) > 0"
    try:
        with server.engine(tmp_path / "cache") as engine:
            reader = pa.RecordBatchReader.from_stream(engine.sql(sql))
            with pytest.raises(pa.ArrowException):
                reader.read_all()
            assert server.asked("ai") == 1 and server.ai_exchanges == []
            # The reader ended on the error but is alive: the untaken lease must not stay held.
            _wait(server.ai_idle)
            reader.close()
    finally:
        server.server.shutdown()


def test_a_limited_query_releases_its_early_lease(mock, tmp_path, monkeypatch):
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 4)
    server = _Server(mock, monkeypatch, hold=AI_FIRST)
    try:
        with server.engine(tmp_path / "cache") as engine:
            assert len(_rows(engine, INFER.format(glob=glob) + " LIMIT 1")) == 1
            assert server.asked("ai") == 1
            _wait(server.idle)
    finally:
        server.server.shutdown()


def test_an_early_lease_refusal_fails_only_a_query_that_needs_it(mock, tmp_path, monkeypatch):
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 2)
    reason = "AI lease capacity is full"
    server = _Server(mock, monkeypatch, hold=AI_FIRST, refuse_ai=reason)
    try:
        with server.engine(tmp_path / "unused") as engine:
            # No row reaches the AI operator: the parked refusal is nobody's; the query succeeds.
            assert _rows(engine, NO_AI_ROWS.format(glob=glob)) == []
            assert server.asked("ai") == 1
            _wait(server.idle)
        with server.engine(tmp_path / "needed") as engine:
            # The query whose rows need the route fails with the server's reason, as before.
            with pytest.raises(chowder.SQLExecutionError) as raised:
                _rows(engine, INFER.format(glob=glob))
            assert str(raised.value) == reason
            assert raised.value.status == "UNAVAILABLE"
            _wait(server.idle)
    finally:
        server.server.shutdown()


def test_an_interrupt_releases_a_granted_early_lease(mock, tmp_path, monkeypatch):
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 2)
    server = _Server(mock, monkeypatch, hold={"parse": None})
    outcome: list[BaseException | None] = []
    try:
        with server.engine(tmp_path / "cache") as engine:

            def run():
                try:
                    engine.sql(INFER.format(glob=glob)).to_arrow_table()
                    outcome.append(None)
                except BaseException as error:  # the interrupt's own error
                    outcome.append(error)

            thread = threading.Thread(target=run)
            thread.start()
            # The AI route is granted while the lane never is: the lease is parked, untaken.
            _wait(lambda: server.active("ai") == 1)
            engine.interrupt()
            thread.join(timeout=15)
            assert not thread.is_alive()
            assert outcome and isinstance(outcome[0], chowder.QueryCancelledError)
            _wait(server.idle)
    finally:
        server.server.shutdown()


def test_session_close_during_an_early_grant_leaks_nothing(mock, tmp_path, monkeypatch, caplog):
    glob, _pages = _stub_documents(monkeypatch, tmp_path, 2)
    # Neither the lane nor the AI route is ever granted: the early open is in flight at close.
    server = _Server(mock, monkeypatch, hold={"parse": None, "ai:infer:bool": None})
    caplog.set_level(logging.WARNING)
    outcome: list[BaseException | None] = []
    try:
        engine = server.engine(tmp_path / "cache")

        def run():
            try:
                engine.sql(INFER.format(glob=glob)).to_arrow_table()
                outcome.append(None)
            except BaseException as error:  # the close's own error
                outcome.append(error)

        thread = threading.Thread(target=run)
        thread.start()
        _wait(lambda: server.asked("ai") == 1)
        engine.close()
        thread.join(timeout=15)
        assert not thread.is_alive()
        assert outcome and outcome[0] is not None
        # The in-flight open was abandoned (its exchange cancelled), and nothing was granted.
        name = "ai:infer:bool"
        try:
            _wait(lambda: name in server.abandoned)
        except AssertionError:
            pytest.fail(server.hold_report(name))
        assert server.leases.statistics()["granted"] == 0
        _wait(server.idle)
        assert not [r for r in caplog.records if "AI" in r.getMessage() or "ai" in r.name]
    finally:
        server.server.shutdown()


def test_an_ai_operator_on_a_join_side_that_yields_no_rows(mock, tmp_path, monkeypatch):
    glob, pages = _stub_documents(monkeypatch, tmp_path, 2)
    server = _Server(mock, monkeypatch, hold=AI_FIRST)
    sql = (
        f"SELECT d.page_number, length(d.content) AS chars, a.out FROM (SELECT page_number, "
        f"content FROM read_documents('{glob}')) d "
        "LEFT JOIN (SELECT infer(text, 'firm?', BOOL)['output'] AS out, length(text) AS n "
        "FROM data WHERE length(text) < 0) a ON d.page_number = a.n"
    )
    data = pa.table({"text": TEXTS})  # noqa: F841 — autocaptured by the engine
    try:
        with server.engine(tmp_path / "cache") as engine:
            rows = engine.sql(sql).to_arrow_table().to_pylist()
            assert len(rows) == 2 * pages > 0 and all(row["out"] is None for row in rows)
            # The lane opened and triggered the AI side's registered lease; that side's AI
            # operator never received a row, so the lease went untaken and was released.
            assert server.asked("parse") >= 1 and server.asked("ai") == 1
            assert server.ai_exchanges == []
            _wait(server.idle)
    finally:
        server.server.shutdown()


def test_a_bare_ai_call_triggers_the_registered_leases(mock, tmp_path, monkeypatch):
    # A grouping key is a bare AI call (no AI operator); the embed above it is an operator.
    sql = (
        "SELECT embed(CAST(k AS VARCHAR))['output'] AS vec FROM ("
        "SELECT infer(text, 'firm?', BOOL)['output'] AS k FROM data GROUP BY 1)"
    )
    server = _Server(
        mock,
        monkeypatch,
        documents=False,
        hold={"ai:infer:bool": lambda s: s.asked("ai", "embed") >= 1},
    )
    data = pa.table({"text": TEXTS})  # noqa: F841 — autocaptured by the engine
    try:
        with server.engine(tmp_path / "cache") as engine:
            plan = engine.sql(sql).explain()
            assert plan.count("AiProjectExec") == 1, plan
            rows = engine.sql(sql).to_arrow_table().to_pylist()
            assert len(rows) == 2 and all(len(row["vec"]) > 0 for row in rows)
            # The bare call opened its own lease (nothing was parked for it) and that opened the
            # operator's lease at once, while the bare call's grant was still pending.
            assert server.concurrent == [True], "the bare call did not trigger the group"
            assert server.asked("ai", "infer:bool") == server.asked("ai", "embed") == 1
            _wait(server.idle)
    finally:
        server.server.shutdown()


def test_the_first_media_exchange_triggers_and_a_cached_lookup_leases_no_ai(
    mock, tmp_path, monkeypatch
):
    path = tmp_path / "query.mp4"
    make_video(path, seconds=10)
    first = _Server(
        mock,
        monkeypatch,
        documents=False,
        hold={"exchange:media": lambda s: s.asked("ai") >= 1},
    )
    second = _Server(mock, monkeypatch, documents=False)
    cache = tmp_path / "cache"
    try:
        with first.engine(cache) as engine:
            assert _rows(engine, MEDIA.format(path=path)) == []
            assert first.server.exchange_counts["media"] == 1
            # The media exchange triggered the AI route's lease; no row took it.
            assert first.asked("ai") == 1 and first.concurrent == [True]
            _wait(first.ai_idle)
        with first.engine(cache) as engine:
            # A full replay: no media lease, no exchange, no AI lease.
            assert _rows(engine, MEDIA.format(path=path)) == []
        assert first.server.exchange_counts["media"] == 1 and first.asked("ai") == 1
        with second.engine(cache) as engine:
            # Another endpoint first asks its own server for the media identity (a media
            # lease held during the cache lookup); the result then replays without an
            # exchange, so no AI lease opens.
            assert _rows(engine, MEDIA.format(path=path)) == []
        assert second.asked("media") == 1
        assert "media" not in second.server.exchange_counts
        assert second.asked("ai") == 0, "a media cache lookup leased an AI route"
    finally:
        first.server.shutdown()
        second.server.shutdown()
