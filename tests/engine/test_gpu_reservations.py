"""GPU reservations: ``num_gpus`` units for each GPU stage of a query.

src/flight/reservation.rs. The reference server grants every reserved stage the
query's ``num_gpus`` units on itself; each unit is one data lease, so the tests tell units apart
by the lease an exchange runs on and count each unit's work there (rows in flight for AI,
sources in process for documents, open exchanges for media). The control and data endpoints
dispatch into one in-process server.
"""

import contextlib
import json
import logging
import os
import socket
import threading
import time
import warnings
from collections import defaultdict
from pathlib import Path

import chowder
import pyarrow as pa
import pyarrow.flight as flight
import pytest
from chowder.engine import _flight
from chowder.engine._data_lease import DataLeases, LeaseCallContext, SessionLeases
from chowder.engine._flight import ChowderFlightServer

from tests.engine._mock_inference import _NATIVE_DIM, MockInference

TEXTS = [f"a firm row {i}" if i % 3 == 0 else f"row {i}" for i in range(24)]
OTHER = [f"another firm text {i}" if i % 2 else f"other {i}" for i in range(18)]
# Each unit's advertised AI window: the reference server's wire window for concurrency 1.
WINDOW = 2


def _wait(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.02)


@pytest.fixture
def mock():
    mock = MockInference(keyword="firm", delay=0.02)
    mock.start()
    yield mock
    mock.stop()


def _endpoints(mock):
    return {
        "infer:bool": {"url": mock.url, "model": "mock-bool"},
        "infer": {"url": mock.url, "model": "mock-infer"},
        "embed": {
            "url": mock.url,
            "model": "mock-embed",
            "model_hash": "e" * 64,
            "dim": _NATIVE_DIM,
        },
    }


class _Units:
    """The server's reservations and its units' work, counted per lease (one lease, one unit)."""

    def __init__(self, server, monkeypatch):
        self.server = server
        self.reservations: list[dict] = []
        self.heartbeats = 0
        self.lock = threading.Lock()
        # AI rows read and not yet answered, per lease: now and at most.
        self.rows = defaultdict(int)
        self.peak_rows = defaultdict(int)
        # Each AI exchange's (lease id, command) in arrival order, and each row's question (its
        # expression) in arrival order.
        self.ai_exchanges: list[tuple[int, str]] = []
        self.row_order: list[str] = []
        # Document sources received and not yet retired, per lease (lane).
        self.sources = defaultdict(int)
        self.peak_sources = defaultdict(int)
        self.parse_exchanges: list[int] = []
        # Each AI exchange open per lease (unit) and its expression (its rows' question, once its
        # first row arrives), and per lease the most open exchanges beyond one per expression
        # with an exchange open.
        self.open_questions: dict[int, dict[int, str | None]] = defaultdict(dict)
        self.peak_extra_ai = defaultdict(int)
        # Per question, the most of its exchanges open at once; and every set of questions seen
        # with exchanges open together.
        self.peak_open_by_question = defaultdict(int)
        self.open_together: set[tuple[str, ...]] = set()
        # Media exchanges open per lease.
        self.media = defaultdict(int)
        self.peak_media = defaultdict(int)
        self.leases: dict[int, object] = {}
        # Called with an AI exchange's expression when its input ends, before the server sees
        # the end: a test can hold that exchange open (and still counted) meanwhile.
        self.on_input_end = lambda question: None
        dispatch = server._dispatch_exchange

        def observe(req, context, reader, writer, *args, **kwargs):
            fn = req.get("fn")
            lease = context._lease if isinstance(context, LeaseCallContext) else None
            key = id(lease) if lease is not None else None
            if lease is not None:
                self.leases[key] = lease
            if fn == "gpu_reservation":
                self.reservations.append(req)
                writer = _CountHeartbeats(writer, self)
            elif fn in {"infer", "embed"} and lease is not None:
                command = json.dumps(req, sort_keys=True)
                with self.lock:
                    self.ai_exchanges.append((key, command))
                reader = _CountRows(reader, self, key, command)
                writer = _AnswerRows(writer, self, key)
                with self.lock:
                    self.open_questions[key][id(reader)] = None
                try:
                    return dispatch(req, context, reader, writer, *args, **kwargs)
                finally:
                    with self.lock:
                        del self.open_questions[key][id(reader)]
            elif fn == "parse" and lease is not None:
                with self.lock:
                    self.parse_exchanges.append(key)
                reader = _CountSources(reader, self, key)
                writer = _RetireSources(writer, self, key)
            elif fn == "media" and lease is not None:
                with self.lock:
                    self.media[key] += 1
                    self.peak_media[key] = max(self.peak_media[key], self.media[key])
                try:
                    return dispatch(req, context, reader, writer, *args, **kwargs)
                finally:
                    with self.lock:
                        self.media[key] -= 1
            return dispatch(req, context, reader, writer, *args, **kwargs)

        monkeypatch.setattr(server, "_dispatch_exchange", observe)

    def first_question(self, key, exchange, question):
        """Record an open exchange's expression (under the lock) and the unit's excess: open
        exchanges beyond one per expression that has one open (one still unknown counts as its
        own expression)."""
        exchanges = self.open_questions[key]
        if exchanges.get(exchange, question) is not None:
            return
        exchanges[exchange] = question
        known = {q for q in exchanges.values() if q is not None}
        unknown = sum(1 for q in exchanges.values() if q is None)
        extra = len(exchanges) - len(known) - unknown
        self.peak_extra_ai[key] = max(self.peak_extra_ai[key], extra)
        for each in known:
            open_now = sum(1 for q in exchanges.values() if q == each)
            self.peak_open_by_question[each] = max(self.peak_open_by_question[each], open_now)
        self.open_together.add(tuple(sorted(known)))

    def leases_of(self, face):
        return {key for key, lease in self.leases.items() if lease.face == face}


class _CountHeartbeats:
    def __init__(self, writer, units):
        self._writer, self._units = writer, units

    def write_metadata(self, metadata):
        if json.loads(bytes(metadata)).get("type") == "heartbeat":
            self._units.heartbeats += 1
        return self._writer.write_metadata(metadata)

    def __getattr__(self, name):
        return getattr(self._writer, name)


class _CountRows:
    def __init__(self, reader, units, key, command):
        self._reader, self._units, self._key, self._command = reader, units, key, command

    def read_chunk(self):
        try:
            chunk = self._reader.read_chunk()
        except StopIteration:
            units = self._units
            with units.lock:
                question = units.open_questions[self._key].get(id(self))
            units.on_input_end(question)
            raise
        if chunk.data is not None:
            units = self._units
            with units.lock:
                units.rows[self._key] += chunk.data.num_rows
                units.peak_rows[self._key] = max(units.peak_rows[self._key], units.rows[self._key])
                if "question" in chunk.data.schema.names:
                    questions = chunk.data.column("question").to_pylist()
                    units.row_order.extend(questions)
                    units.first_question(self._key, id(self), questions[0])
        return chunk

    def __getattr__(self, name):
        return getattr(self._reader, name)


class _AnswerRows:
    def __init__(self, writer, units, key):
        self._writer, self._units, self._key = writer, units, key

    def write_batch(self, batch):
        # Counted as answered before the reply leaves: the client may send the next row the
        # moment it arrives.
        with self._units.lock:
            self._units.rows[self._key] -= batch.num_rows
        return self._writer.write_batch(batch)

    def __getattr__(self, name):
        return getattr(self._writer, name)


class _CountSources:
    def __init__(self, reader, units, key):
        self._reader, self._units, self._key = reader, units, key

    def read_source(self, max_bytes):
        batch = self._reader.read_source(max_bytes)
        if batch is not None:
            units = self._units
            with units.lock:
                units.sources[self._key] += 1
                units.peak_sources[self._key] = max(
                    units.peak_sources[self._key], units.sources[self._key]
                )
        return batch

    def __getattr__(self, name):
        return getattr(self._reader, name)


class _RetireSources:
    def __init__(self, writer, units, key):
        self._writer, self._units, self._key = writer, units, key

    def write_with_metadata(self, batch, metadata):
        if json.loads(bytes(metadata)).get("type") == "parse_source_done":
            with self._units.lock:
                self._units.sources[self._key] -= 1
        return self._writer.write_with_metadata(batch, metadata)

    def __getattr__(self, name):
        return getattr(self._writer, name)


def _server(mock=None, *, reservations=True, documents=False, ai=True, window=2, leases=None):
    leases = leases if leases is not None else DataLeases("grpc+tls://127.0.0.1:0")
    return leases, ChowderFlightServer(
        "grpc://127.0.0.1:0",
        inference_endpoints=_endpoints(mock) if mock is not None else None,
        data_leases=leases,
        ai_leases=ai,
        document_lanes=1 if documents else 0,
        gpu_reservations=reservations,
        reader_config={"source_concurrency": window},
    )


def _engine(server, cache, **options):
    return chowder.Engine(
        location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(cache), **options
    )


def _run(server, sql, cache, tables=None, **options):
    tables = tables or {"data": pa.table({"text": TEXTS})}
    # In scope for the engine's table autocapture.
    data = tables.get("data")  # noqa: F841
    other = tables.get("other")  # noqa: F841
    with _engine(server, cache, **options) as engine:
        return engine.sql(sql).to_arrow_table()


INFER = "SELECT text, infer(text, 'firm?', BOOL) AS v FROM data ORDER BY text"
TWO_EXPRESSIONS = (
    "SELECT text, infer(text, 'a', VARCHAR)['output'] AS a, "
    "infer(text, 'b', VARCHAR)['output'] AS b FROM data ORDER BY text"
)


# The knob and the reservation exchange.


@pytest.mark.parametrize(
    ("engine_value", "statements", "sent"),
    [
        (None, [], None),
        (2, [], 2),
        (2, ["SET chowder.num_gpus = 3"], 3),
        (2, ["SET chowder.num_gpus = 3", "RESET chowder.num_gpus"], 2),
        (None, ["SET chowder.num_gpus = 1"], 1),
    ],
)
def test_the_session_option_then_the_engine_parameter_then_the_server_default(
    mock, tmp_path, monkeypatch, engine_value, statements, sent
):
    leases, server = _server(mock)
    try:
        units = _Units(server, monkeypatch)
        options = {} if engine_value is None else {"num_gpus": engine_value}
        data = pa.table({"text": TEXTS})  # noqa: F841 — autocaptured by the engine
        with _engine(server, tmp_path / "cache", **options) as engine:
            for statement in statements:
                engine.sql(statement).to_arrow_table()
            assert engine.sql(INFER).to_arrow_table().num_rows == len(TEXTS)
        (request,) = units.reservations
        assert request.get("num_gpus") == sent
        assert request["stages"] == [{"face": "ai", "route": "infer:bool"}]
        # Every stage got what was asked (1 when unset): one lease per unit, each named.
        assert len(units.leases_of("ai")) == (sent or 1)
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        server.shutdown()


def test_a_grant_below_the_request_warns_once_with_the_servers_reason(mock, tmp_path, monkeypatch):
    _leases, server = _server(mock)
    notice = "infer got 1 of 2 GPUs: your plan allows 2 GPUs at once"
    monkeypatch.setattr(server, "_grant_gpu_reservation", lambda stages, n: ([1], notice))
    try:
        units = _Units(server, monkeypatch)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            table = _run(server, INFER, tmp_path / "cache", num_gpus=2)
        assert table.num_rows == len(TEXTS)
        raised = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert [str(w.message) for w in raised] == [notice]
        assert len(units.leases_of("ai")) == 1
    finally:
        server.shutdown()


def test_a_refusal_fails_the_query_before_any_gpu_starts(mock, tmp_path, monkeypatch):
    leases, server = _server(mock)

    def refuse(stages, num_gpus):
        raise flight.FlightServerError(
            "CHOWDER_PLAN_GPU_LIMIT: this query has 2 GPU stages and your plan allows 1 GPU"
        )

    monkeypatch.setattr(server, "_grant_gpu_reservation", refuse)
    try:
        units = _Units(server, monkeypatch)
        with pytest.raises(chowder.SQLError) as raised:
            _run(server, INFER, tmp_path / "cache", num_gpus=2)
        assert raised.value.code == "CHOWDER_PLAN_GPU_LIMIT"
        assert "your plan allows 1 GPU" in str(raised.value)
        # Refused before any lease or exchange.
        assert leases.statistics()["granted"] == 0
        assert units.ai_exchanges == [] and mock.requests == 0
    finally:
        server.shutdown()


def test_heartbeats_cover_a_grant_that_takes_a_while(mock, tmp_path, monkeypatch):
    _leases, server = _server(mock)
    monkeypatch.setattr(_flight, "RESERVATION_HEARTBEAT_S", 0.05)
    grant = server._grant_gpu_reservation

    def slow(stages, num_gpus):
        time.sleep(0.6)  # the caller's own releasing units clearing, say
        return grant(stages, num_gpus)

    monkeypatch.setattr(server, "_grant_gpu_reservation", slow)
    try:
        units = _Units(server, monkeypatch)
        assert _run(server, INFER, tmp_path / "cache", num_gpus=2).num_rows == len(TEXTS)
        assert units.heartbeats >= 3, "the wait sent no heartbeats"
        assert len(units.leases_of("ai")) == 2
    finally:
        server.shutdown()


class _Exchange:
    """A reservation exchange's server side, served directly: the caller's identity, whether the
    client has left, and the messages written to it."""

    def __init__(self, principal):
        self.principal = principal
        self.left = threading.Event()
        self.messages: list[dict] = []

    def is_cancelled(self):
        return self.left.is_set()

    def write_metadata(self, metadata):
        self.messages.append(json.loads(bytes(metadata)))


def _reserve(server, request, principal):
    """Serve one ``gpu_reservation`` exchange on a thread; returns it once granted."""
    exchange = _Exchange(principal)
    errors: list[BaseException] = []

    def serve():
        try:
            server._serve_gpu_reservation(request, exchange, exchange)
        except flight.FlightError as error:
            errors.append(error)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    _wait(lambda: errors or any(m["type"] == "reservation" for m in exchange.messages))
    if errors:
        thread.join()
        raise errors[0]
    exchange.thread = thread
    exchange.grant = next(m for m in exchange.messages if m["type"] == "reservation")
    return exchange


def _refusal(call):
    with pytest.raises(flight.FlightError) as raised:
        call()
    return type(raised.value), str(raised.value)


def test_a_foreign_reservation_id_is_refused_exactly_as_an_unknown_one(mock):
    """Neither ``extends`` nor a lease confirms that another caller's reservation exists: an
    unknown, an ended and a foreign id get one status and one message."""
    leases, server = _server(mock)
    try:
        theirs = _reserve(server, {"fn": "gpu_reservation", "stages": [{"face": "media"}]}, "b")
        ended = _reserve(server, {"fn": "gpu_reservation", "stages": [{"face": "media"}]}, "a")
        ended.left.set()
        ended.thread.join(5)
        ids = {
            "unknown": "no-such-reservation",
            "ended": ended.grant["id"],
            "foreign": theirs.grant["id"],
        }

        def extend(reservation_id):
            request = {
                "fn": "gpu_reservation",
                "stages": [{"face": "parse", "scans": 1}],
                "extends": reservation_id,
            }
            return _refusal(lambda: _reserve(server, request, "a"))

        def bind(reservation_id):
            request = {"reservation": reservation_id, "unit": 0}
            return _refusal(lambda: leases.reservations.bind(request, "media", "a"))

        for refuse in (extend, bind):
            refusals = {name: refuse(reservation_id) for name, reservation_id in ids.items()}
            assert refusals["foreign"] == refusals["unknown"] == refusals["ended"]
            assert refusals["foreign"][0] is flight.FlightUnavailableError
            assert "another caller" not in refusals["foreign"][1]
            assert "run the query again" in refusals["foreign"][1]
        # The owner's live reservation is still extended and bound.
        assert leases.reservations.require_live(theirs.grant["id"], "b").id == theirs.grant["id"]
        theirs.left.set()
        theirs.thread.join(5)
    finally:
        server.shutdown()


def test_an_extending_reservation_ends_when_the_reservation_it_extends_ends(mock):
    leases, server = _server(mock)
    try:
        first = _reserve(server, {"fn": "gpu_reservation", "stages": [{"face": "media"}]}, "a")
        second = _reserve(
            server,
            {
                "fn": "gpu_reservation",
                "stages": [{"face": "parse", "scans": 1}],
                "extends": first.grant["id"],
            },
            "a",
        )
        extending = leases.reservations.require_live(second.grant["id"], "a")
        assert extending.extends is leases.reservations.require_live(first.grant["id"], "a")
        # Only the first exchange's client leaves; the extending exchange ends with it.
        first.left.set()
        first.thread.join(5)
        second.thread.join(5)
        assert not second.thread.is_alive() and not second.left.is_set()
        assert extending.ended.is_set()
        assert _refusal(lambda: leases.reservations.require_live(second.grant["id"], "a"))[0] is (
            flight.FlightUnavailableError
        )
        # Its own exchange ending leaves the reservation it extends live.
        third = _reserve(server, {"fn": "gpu_reservation", "stages": [{"face": "media"}]}, "a")
        fourth = _reserve(
            server,
            {
                "fn": "gpu_reservation",
                "stages": [{"face": "parse", "scans": 1}],
                "extends": third.grant["id"],
            },
            "a",
        )
        fourth.left.set()
        fourth.thread.join(5)
        assert leases.reservations.require_live(third.grant["id"], "a")
        third.left.set()
        third.thread.join(5)
    finally:
        server.shutdown()


def _registered(reservations):
    return list(reservations._live.values())


def test_ending_a_long_extension_chain_ends_every_reservation_in_it():
    """Chained extensions are allowed, so ending the root ends them all, however deep."""
    reservations = DataLeases("grpc+tls://127.0.0.1:0").reservations
    chain = [reservations.open("a", {("media", None, None): 1})]
    for _ in range(2000):
        chain.append(reservations.open("a", {("parse", None, None): 1}, chain[-1]))
    reservations.end(chain[0])
    assert _registered(reservations) == []
    assert all(reservation.ended.is_set() for reservation in chain)


def test_ending_a_branching_extension_tree_ends_every_branch_and_nothing_else():
    reservations = DataLeases("grpc+tls://127.0.0.1:0").reservations
    unit = {("parse", None, None): 1}
    root = reservations.open("a", {("media", None, None): 1})
    tree, level = [root], [root]
    for _ in range(4):
        level = [reservations.open("a", unit, parent) for parent in level for _ in range(3)]
        tree.extend(level)
    other = reservations.open("a", {("media", None, None): 1})
    beside = reservations.open("a", unit, other)
    # Ending a branch ends its subtree only.
    branch = tree[1]
    reservations.end(branch)
    below = [r for r in tree if _extends_from(r, branch)]
    assert len(below) == 1 + 3 + 9 + 27
    assert all(r.ended.is_set() for r in below)
    assert not root.ended.is_set()
    reservations.end(root)
    assert all(r.ended.is_set() for r in tree)
    assert _registered(reservations) == [other, beside]
    assert not other.ended.is_set() and not beside.ended.is_set()


def _extends_from(reservation, ancestor):
    while reservation is not None:
        if reservation is ancestor:
            return True
        reservation = reservation.extends
    return False


def test_a_server_without_reservations_keeps_one_unit_and_ignores_num_gpus(
    mock, tmp_path, monkeypatch, caplog
):
    leases, server = _server(mock, reservations=False)
    try:
        units = _Units(server, monkeypatch)
        caplog.set_level("DEBUG", logger="chowder.engine")
        table = _run(server, INFER, tmp_path / "cache", num_gpus=4)
        assert table.num_rows == len(TEXTS)
        assert units.reservations == []
        assert len(units.leases_of("ai")) == 1
        ignored = [r for r in caplog.records if "num_gpus=4 is ignored" in r.getMessage()]
        assert [r.levelname for r in ignored] == ["DEBUG"]
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        server.shutdown()


def test_a_cached_query_reserves_nothing(mock, tmp_path, monkeypatch):
    _leases, server = _server(mock)
    sql = "SELECT text, embed(text)['output'] AS v FROM data ORDER BY text"
    try:
        units = _Units(server, monkeypatch)
        first = _run(server, sql, tmp_path / "cache", num_gpus=2)
        assert len(units.reservations) == 1
        assert _run(server, sql, tmp_path / "cache", num_gpus=2) == first
        assert len(units.reservations) == 1, "a full cache replay reserved GPUs"
    finally:
        server.shutdown()


# The plan walk.


def test_a_union_of_two_routes_reserves_both_before_either_branch_runs(mock, tmp_path, monkeypatch):
    _leases, server = _server(mock)
    sql = (
        "SELECT CAST(infer(text, 'firm?', BOOL)['output'] AS VARCHAR) AS v FROM data "
        "UNION ALL SELECT CAST(embed(text)['output'][1] AS VARCHAR) AS v FROM data"
    )
    try:
        units = _Units(server, monkeypatch)
        assert _run(server, sql, tmp_path / "cache", num_gpus=2).num_rows == 2 * len(TEXTS)
        (request,) = units.reservations
        assert sorted(stage["route"] for stage in request["stages"]) == ["embed", "infer:bool"]
        routes = defaultdict(set)
        for key, lease in units.leases.items():
            routes[lease.route].add(key)
        assert {route: len(keys) for route, keys in routes.items()} == {"embed": 2, "infer:bool": 2}
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    ("sql", "rows"),
    [
        ("SELECT text FROM data ORDER BY infer(text, 'rank', VARCHAR)['output'], text", len(TEXTS)),
        (
            "SELECT infer(text, 'k', VARCHAR)['output'] AS k, count(*) AS n FROM data GROUP BY 1",
            2,  # the mock answers "true" for the firm rows, "false" for the rest
        ),
        (
            "SELECT text, row_number() OVER (PARTITION BY infer(text, 'p', VARCHAR)['output'] "
            "ORDER BY text) AS r FROM data",
            len(TEXTS),
        ),
        (
            "SELECT count(*) AS n FROM data HAVING count(*) > 0 AND "
            "max(infer(text, 'h', VARCHAR)['output']) IS NOT NULL",
            1,
        ),
    ],
    ids=["order-by", "group-by", "window", "aggregate-argument"],
)
def test_an_ai_call_in_any_position_is_a_reserved_stage(mock, tmp_path, monkeypatch, sql, rows):
    _leases, server = _server(mock)
    try:
        units = _Units(server, monkeypatch)
        assert _run(server, sql, tmp_path / "cache", num_gpus=2).num_rows == rows
        (request,) = units.reservations
        assert request["stages"] == [{"face": "ai", "route": "infer"}]
        assert len(units.leases_of("ai")) == 2
    finally:
        server.shutdown()


# AI dispatch.


def test_two_expressions_on_one_route_share_its_units_within_each_window(
    mock, tmp_path, monkeypatch
):
    _leases, server = _server(mock)
    try:
        units = _Units(server, monkeypatch)
        table = _run(server, TWO_EXPRESSIONS, tmp_path / "cache", num_gpus=2)
        assert table.num_rows == len(TEXTS)
        (request,) = units.reservations
        assert request["stages"] == [{"face": "ai", "route": "infer"}]
        ai_units = units.leases_of("ai")
        assert len(ai_units) == 2, "one stage, two units, whatever the number of expressions"
        # Each expression has its own exchange per unit it used, on that unit's lease: at least
        # one per expression, and every exchange on a unit of the stage.
        assert len(units.ai_exchanges) >= 2
        assert {key for key, _ in units.ai_exchanges} == ai_units
        assert set(units.row_order) == {"a", "b"}
        assert all(units.peak_rows[key] <= WINDOW for key in ai_units), dict(units.peak_rows)
        assert max(units.peak_rows.values()) >= 1
    finally:
        server.shutdown()


def test_neither_of_two_concurrent_expressions_starves(mock, tmp_path, monkeypatch):
    _leases, server = _server(mock)
    try:
        units = _Units(server, monkeypatch)
        _run(server, TWO_EXPRESSIONS, tmp_path / "cache", num_gpus=1)
        order = units.row_order
        assert sorted(set(order)) == ["a", "b"] and len(order) == 2 * len(TEXTS)
        last = {question: max(i for i, q in enumerate(order) if q == question) for question in "ab"}
        # Rows of the two expressions interleave: neither waits for the other to finish.
        assert order.index("b") < last["a"] and order.index("a") < last["b"]
    finally:
        server.shutdown()


def test_a_limit_on_one_branch_mid_flight_keeps_every_unit_within_its_window(
    mock, tmp_path, monkeypatch
):
    leases, server = _server(mock)
    sql = (
        "SELECT * FROM (SELECT infer(text, 'a', VARCHAR)['output'] AS v FROM data LIMIT 3) "
        "UNION ALL SELECT infer(text, 'b', VARCHAR)['output'] AS v FROM other"
    )
    tables = {"data": pa.table({"text": TEXTS}), "other": pa.table({"text": OTHER})}
    try:
        units = _Units(server, monkeypatch)
        table = _run(server, sql, tmp_path / "cache", tables=tables, num_gpus=2)
        assert table.num_rows == 3 + len(OTHER)
        ai_units = units.leases_of("ai")
        assert len(ai_units) == 2
        assert all(units.peak_rows[key] <= WINDOW for key in ai_units), dict(units.peak_rows)
        _wait(lambda: leases.statistics()["active"] == 0)
        assert all(units.rows[key] == 0 for key in ai_units), "a unit kept rows in flight"
    finally:
        server.shutdown()


def test_a_filter_feeding_a_projection_on_one_stage_completes(mock, tmp_path, monkeypatch):
    _leases, server = _server(mock)
    sql = (
        "SELECT text, infer(text, 'b', VARCHAR)['output'] AS b FROM data "
        "WHERE infer(text, 'a', VARCHAR)['output'] IS NOT NULL ORDER BY text"
    )
    try:
        units = _Units(server, monkeypatch)
        data = pa.table({"text": TEXTS})  # noqa: F841 — autocaptured by the engine
        with _engine(server, tmp_path / "cache", num_gpus=2) as engine:
            plan = engine.sql(sql).explain()
            assert "AiFilterExec" in plan and "AiProjectExec" in plan, plan
            table = engine.sql(sql).to_arrow_table()
        assert table.num_rows == len(TEXTS)
        (request,) = units.reservations
        assert request["stages"] == [{"face": "ai", "route": "infer"}]
        assert all(units.peak_rows[key] <= WINDOW for key in units.leases_of("ai"))
    finally:
        server.shutdown()


@pytest.mark.parametrize("sql", [INFER, TWO_EXPRESSIONS])
def test_results_are_identical_on_one_unit_and_on_several(mock, tmp_path, monkeypatch, sql):
    _leases, server = _server(mock)
    try:
        one = _run(server, sql, tmp_path / "one", num_gpus=1)
        several = _run(server, sql, tmp_path / "several", num_gpus=3)
        assert one.num_rows == len(TEXTS)
        assert several == one, "order, rows and envelopes differ between 1 and 3 units"
        _legacy_leases, legacy = _server(mock, reservations=False)
        try:
            assert _run(legacy, sql, tmp_path / "legacy") == one
        finally:
            legacy.shutdown()
    finally:
        server.shutdown()


class _Forwarder:
    """A TCP forwarder in front of the data listener that counts the connections clients open
    to it. TLS passes through untouched: the grant pins the listener's identity, not its port."""

    def __init__(self, admit=None):
        # Connections past the first `admit` are closed at once, as a link that refuses them.
        self.target, self.admit = None, admit
        self.accepted = 0
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            self.accepted += 1
            if self.admit is not None and self.accepted > self.admit:
                client.close()
                continue
            upstream = socket.create_connection(("127.0.0.1", self.target))
            for source, sink in ((client, upstream), (upstream, client)):
                threading.Thread(target=self._pipe, args=(source, sink), daemon=True).start()

    @staticmethod
    def _pipe(source, sink):
        try:
            while data := source.recv(65536):
                sink.sendall(data)
        except OSError:
            pass
        finally:
            for end in (source, sink):
                with contextlib.suppress(OSError):
                    end.shutdown(socket.SHUT_RDWR)

    def close(self):
        self._listener.close()


@pytest.mark.parametrize("connections", [None, "1"])
def test_a_units_rows_spread_over_its_connections_within_its_window(
    mock, tmp_path, monkeypatch, connections
):
    """One unit's rows go out over up to CHOWDER_FLIGHT_UNIT_CONNECTIONS (default 4) of the
    connections its lease grants (the reference server grants 4), one exchange per expression
    on each, with the unit's window shared by all of them; the results are those of one."""
    forwarder = _Forwarder()
    leases = DataLeases("grpc+tls://127.0.0.1:0", location=f"grpc+tls://127.0.0.1:{forwarder.port}")
    _leases, server = _server(mock, leases=leases)
    forwarder.target = leases.port
    _plain_leases, plain = _server(mock)
    try:
        expected = _run(plain, INFER, tmp_path / "expected", num_gpus=1)
    finally:
        plain.shutdown()
    try:
        units = _Units(server, monkeypatch)
        if connections is not None:
            monkeypatch.setenv("CHOWDER_FLIGHT_UNIT_CONNECTIONS", connections)
        assert _run(server, INFER, tmp_path / "cache", num_gpus=1) == expected
        (unit,) = units.leases_of("ai")
        exchanges = [key for key, _ in units.ai_exchanges]
        assert set(exchanges) == {unit}
        # One expression: one exchange per connection, each connection dialed once.
        assert forwarder.accepted == len(exchanges)
        if connections == "1":
            assert len(exchanges) == 1
        else:
            assert 1 < len(exchanges) <= 4
        assert 1 <= units.peak_rows[unit] <= WINDOW, dict(units.peak_rows)
    finally:
        server.shutdown()
        forwarder.close()


def test_a_connection_that_cannot_be_dialed_leaves_the_unit_on_the_others(
    mock, tmp_path, monkeypatch
):
    """A unit's further connections are extra bandwidth: one its link refuses is left out, and
    the query completes on the connection that works, with the same results."""
    forwarder = _Forwarder(admit=1)
    leases = DataLeases("grpc+tls://127.0.0.1:0", location=f"grpc+tls://127.0.0.1:{forwarder.port}")
    _leases, server = _server(mock, leases=leases)
    forwarder.target = leases.port
    _plain_leases, plain = _server(mock)
    try:
        expected = _run(plain, INFER, tmp_path / "expected", num_gpus=1)
    finally:
        plain.shutdown()
    try:
        units = _Units(server, monkeypatch)
        assert _run(server, INFER, tmp_path / "cache", num_gpus=1) == expected
        assert forwarder.accepted > 1, "the further connections were tried"
        assert len(units.ai_exchanges) == 1
    finally:
        server.shutdown()
        forwarder.close()


@pytest.mark.parametrize("expressions", [2, 6])
def test_a_unit_holds_no_more_exchanges_than_its_connections_or_expressions(
    mock, tmp_path, monkeypatch, expressions
):
    """Spreading over connections adds at most connections - 1 exchanges (3 here) to the one
    per expression a unit needs: an expression opens another exchange only while the unit holds
    fewer than its connections."""
    _leases, server = _server(mock)
    calls = ", ".join(f"infer(text, 'q{i}', VARCHAR)['output'] AS a{i}" for i in range(expressions))
    try:
        units = _Units(server, monkeypatch)
        table = _run(
            server, f"SELECT text, {calls} FROM data ORDER BY text", tmp_path / "c", num_gpus=1
        )
        assert table.num_rows == len(TEXTS)
        (unit,) = units.leases_of("ai")
        exchanges = [key for key, _ in units.ai_exchanges]
        assert set(exchanges) == {unit}
        assert set(units.row_order) == {f"q{i}" for i in range(expressions)}
        # Every expression has its own exchange, and the unit holds at most 3 more.
        assert expressions <= len(exchanges) <= expressions + 3
        assert units.peak_rows[unit] <= WINDOW
    finally:
        server.shutdown()


def test_an_expression_ending_early_keeps_its_exchanges_counted_until_they_drain(
    tmp_path, monkeypatch
):
    """An expression that stops at its LIMIT drains its exchanges in the background (the rows
    on them still run on the unit). Until they have drained they still count toward the unit's
    bound, so an expression starting meanwhile opens no extra: the unit never holds more than
    connections - 1 (3 here) exchanges beyond one per expression with an exchange open, and a
    server admitting only that many serves the query.

    The cross join's build side (left) runs to its LIMIT first, while its first four rows, one on
    each of the unit's connections, are still on the model; only then does the probe side's
    expression start. The build side's exchanges are held open once their input ends until the
    probe side's first row arrives, so that overlap does not depend on timing."""
    texts = [f"firm {i}" for i in range(4)] + [f"row {i}" for i in range(4, 24)]
    mock = MockInference(keyword="firm", delay=0.05)
    verdict = mock._verdict

    def slow_when_firm(document):
        # The rows the build side does not keep answer last, so it stops with them in flight.
        if found := verdict(document):
            time.sleep(2.0)
        return found

    mock._verdict = slow_when_firm
    mock.start()
    # A unit window of 8 (wire window of concurrency 4) keeps rows in flight on every connection.
    endpoints = {"infer": {"url": mock.url, "model": "mock-infer", "concurrency": 4}}
    server = ChowderFlightServer(
        "grpc://127.0.0.1:0",
        inference_endpoints=endpoints,
        data_leases=DataLeases("grpc+tls://127.0.0.1:0"),
        ai_leases=True,
        gpu_reservations=True,
    )
    # Fail-fast admission of exactly the bound for these two expressions.
    server._ai_stream_slots = threading.BoundedSemaphore(2 + 3)
    sql = (
        "SELECT b.a, p.c FROM "
        "(SELECT a FROM (SELECT infer(text, 'build', VARCHAR)['output'] AS a FROM data) "
        "WHERE a = 'false' LIMIT 4) b "
        "CROSS JOIN (SELECT infer(text, 'probe', VARCHAR)['output'] AS c FROM data) p"
    )
    try:
        units = _Units(server, monkeypatch)
        probe_started = threading.Event()
        first_question = units.first_question

        def note_probe(key, exchange, question):
            first_question(key, exchange, question)
            if question == "probe":
                probe_started.set()

        def hold_build(question):
            if question == "build":
                probe_started.wait(timeout=30)

        units.first_question = note_probe
        units.on_input_end = hold_build
        table = _run(server, sql, tmp_path / "c", {"data": pa.table({"text": texts})}, num_gpus=1)
        assert table.num_rows == 4 * len(texts)
        (unit,) = units.leases_of("ai")
        assert units.row_order.count("build") >= 8, "the build side stopped with rows in flight"
        # The premise: the build side spread over several connections, and the probe side opened
        # an exchange while the build side's were still open (draining).
        assert units.peak_open_by_question["build"] >= 2, dict(units.peak_open_by_question)
        assert ("build", "probe") in units.open_together, units.open_together
        assert units.peak_extra_ai[unit] <= 3, dict(units.peak_extra_ai)
    finally:
        server.shutdown()
        mock.stop()


def test_one_unit_failing_fails_the_query_and_releases_every_lease(mock, tmp_path, monkeypatch):
    mock.delay = 0.1
    leases, server = _server(mock)
    reason = "CHOWDER_UNIT_LOST: the processing server went away"
    dispatch = server._dispatch_exchange
    revoked = []

    def revoke_one_unit(req, context, *args, **kwargs):
        if isinstance(context, LeaseCallContext) and not revoked:
            lease = context._lease
            revoked.append(lease)
            lease.reason = reason
            threading.Timer(0.2, lambda: leases._revoke(lease)).start()
        return dispatch(req, context, *args, **kwargs)

    monkeypatch.setattr(server, "_dispatch_exchange", revoke_one_unit)
    try:
        with pytest.raises(chowder.SQLError) as raised:
            _run(server, INFER, tmp_path / "cache", num_gpus=2)
        assert raised.value.code == "CHOWDER_UNIT_LOST"
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        server.shutdown()


def test_interrupt_stops_every_unit_and_ends_the_reservation(mock, tmp_path, monkeypatch):
    mock.delay = 0.2
    leases, server = _server(mock)
    try:
        units = _Units(server, monkeypatch)
        data = pa.table({"text": TEXTS * 4})  # noqa: F841 — autocaptured by the engine
        with _engine(server, tmp_path / "cache", num_gpus=2) as engine:
            stop = threading.Timer(0.8, engine.interrupt)
            stop.start()
            try:
                with pytest.raises(chowder.QueryCancelledError):
                    engine.sql(INFER).to_arrow_table()
            finally:
                stop.cancel()
        assert len(units.reservations) == 1
        _wait(lambda: leases.statistics()["active"] == 0)
        _wait(lambda: not leases.reservations._live)
    finally:
        server.shutdown()


# Documents.


@pytest.fixture
def documents(monkeypatch, tmp_path):
    from tests.engine.test_parse_source_window import _stub_documents

    return _stub_documents(monkeypatch, tmp_path, 6)


def _pages(table):
    return sorted(
        zip(
            table.column("source").to_pylist(),
            table.column("page_number").to_pylist(),
            strict=True,
        )
    )


def test_two_scans_with_their_own_predicates_and_limits_return_their_own_pages(
    documents, tmp_path, monkeypatch
):
    glob, _count = documents
    sql = (
        f"SELECT * FROM (SELECT source, page_number, content FROM read_documents('{glob}') "
        "WHERE page_number = 1 LIMIT 4) UNION ALL "
        f"SELECT source, page_number, content FROM read_documents('{glob}') WHERE page_number <= 2"
    )
    leases, server = _server(documents=True, window=2)
    try:
        units = _Units(server, monkeypatch)
        table = _run(server, sql, tmp_path / "cache", num_gpus=2)
        rows = _pages(table)
        firsts = [row for row in rows if row[1] == 1]
        # The first scan: 4 first pages; the second: both first pages of every document.
        assert len(rows) == 4 + 6 * 2
        assert len(firsts) == 4 + 6 and all(row[1] in (1, 2) for row in rows)
        (request,) = units.reservations
        assert request["stages"] == [{"face": "parse", "scans": 2}]
        lanes = units.leases_of("parse")
        assert len(lanes) == 2, "two units, one lane each, shared by both scans"
        assert all(units.peak_sources[lane] <= 2 for lane in lanes), dict(units.peak_sources)
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        server.shutdown()


def test_the_same_documents_in_two_scans_are_returned_twice(documents, tmp_path, monkeypatch):
    glob, pages = documents
    one = f"SELECT source, page_number, content FROM read_documents('{glob}')"
    sql = f"{one} UNION ALL {one}"
    _leases, server = _server(documents=True, window=2)
    try:
        units = _Units(server, monkeypatch)
        table = _run(server, sql, tmp_path / "cache", num_gpus=2)
        assert table.num_rows == 2 * 6 * pages
        assert len(set(_pages(table))) == 6 * pages
        assert all(units.peak_sources[lane] <= 2 for lane in units.leases_of("parse"))
    finally:
        server.shutdown()


def test_a_join_with_documents_on_both_sides_completes(documents, tmp_path, monkeypatch):
    glob, pages = documents
    sql = (
        f"SELECT a.source, a.page_number FROM read_documents('{glob}') a "
        f"JOIN read_documents('{glob}') b ON a.source = b.source AND a.page_number = b.page_number"
    )
    _leases, server = _server(documents=True, window=2)
    try:
        table = _run(server, sql, tmp_path / "cache", num_gpus=2)
        assert table.num_rows == 6 * pages
    finally:
        server.shutdown()


def test_documents_are_identical_on_one_unit_and_on_several(documents, tmp_path, monkeypatch):
    import re

    glob, pages = documents
    sql = (
        f"SELECT source, page_number, content FROM read_documents('{glob}') "
        "ORDER BY source, page_number"
    )

    def stable(table):
        # The stub parser tags content with its pipeline unit; that differs between any two runs.
        rows = table.to_pylist()
        return [{**row, "content": re.sub(r" d\d+ ", " d ", row["content"])} for row in rows]

    _leases, server = _server(documents=True, window=2)
    try:
        one = _run(server, sql, tmp_path / "one", num_gpus=1)
        several = _run(server, sql, tmp_path / "several", num_gpus=3)
        assert one.num_rows == 6 * pages
        assert stable(several) == stable(one)
    finally:
        server.shutdown()


# Cached documents beside AI stages (src/flight/reservation.rs, "Cached documents").

THREE_STAGES = (
    "SELECT source, page_number, content, embed(content)['output'] AS e, "
    "infer(content, 'Summarize', VARCHAR)['output'] AS s FROM read_documents('{glob}') "
    "ORDER BY source, page_number"
)
DOCUMENTS_ONLY = "SELECT source, page_number, content FROM read_documents('{glob}')"


@pytest.fixture
def stable_documents(monkeypatch, tmp_path):
    """Six stub PDFs whose parsed pages depend only on their page number, so a parse and a
    cache replay of an earlier parse return the same rows, AI outputs included."""
    from chowder.arrow._producer import document
    from chowder.pdf.stages import DecomposeStage, ReducerStage
    from chowder.pdf.types import BBoxPt, BBoxPx, ContentBlock, PageResult
    from chowder.pipeline import ErrorEnvelope, Pipeline, Stage

    from tests.engine.test_parse_source_window import _stub_documents

    class _Parse(Stage):
        def run(self, stream):  # type: ignore[no-untyped-def]
            for unit in stream:
                if isinstance(unit, ErrorEnvelope):
                    yield unit
                    continue
                n = unit.metadata.get("page_number", 1)
                block = ContentBlock(
                    kind="text",
                    text=f"Page {n} of a firm document." if n % 2 else f"Page {n} body.",
                    bbox=BBoxPt((0.0, 1.0, 10.0, 11.0)),
                    bbox_px=BBoxPx((0.0, 0.0, 10.0, 10.0)),
                )
                yield unit.replace(
                    payload=PageResult(
                        content=[block], route="FAST", worker_id="fake", render_dpi=144.0
                    )
                )
                del unit

    glob, pages = _stub_documents(monkeypatch, tmp_path, 6)
    monkeypatch.setattr(
        document,
        "get_pipeline",
        lambda **kwargs: Pipeline.linear([DecomposeStage(), _Parse(), ReducerStage()]),
    )
    return glob, pages


def _hash_after_reservation(units, monkeypatch, marker=b"% source-9"):
    """Hold the changed document's content hash until the query has reserved, so its miss comes
    after the reservation (as when its cached neighbours' rows reach the AI stages first)."""
    from chowder._cache import _results as cache

    sha256_of_bytes = cache.sha256_of_bytes

    def held(payload):
        if marker in payload:
            _wait(lambda: units.reservations)
        return sha256_of_bytes(payload)

    monkeypatch.setattr(cache, "sha256_of_bytes", held)


def _capped(server, leases, monkeypatch, cap):
    """Grant within a hard cap of ``cap`` GPUs over every live reservation (one unit a stage at
    ``num_gpus=1``), refusing past it before any lease, as a capped serving deployment does."""
    grant = server._grant_gpu_reservation

    def capped(stages, num_gpus):
        held = sum(sum(r.units.values()) for r in list(leases.reservations._live.values()))
        if held + len(stages) > cap:
            raise flight.FlightServerError(
                f"CHOWDER_PLAN_GPU_LIMIT: this query needs {held + len(stages)} GPUs at once; "
                f"your plan allows {cap}"
            )
        return grant(stages, num_gpus)

    monkeypatch.setattr(server, "_grant_gpu_reservation", capped)


def _settled(leases):
    """Wait until the server has ended every earlier query's reservation and lease."""
    _wait(lambda: leases.statistics()["active"] == 0 and not leases.reservations._live)


def _stages(request):
    return sorted(stage.get("route") or stage["face"] for stage in request["stages"])


def test_cached_documents_beside_two_ai_stages_take_no_gpu_at_a_cap_of_two(
    mock, stable_documents, tmp_path, monkeypatch
):
    """Documents → infer → embed over documents parsed in an earlier query: the reservation
    lists only the AI stages, so it fits a cap of 2, and no document lane is leased. Its rows
    equal an uncached run's."""
    glob, pages = stable_documents
    leases, server = _server(mock, documents=True, window=2)
    try:
        units = _Units(server, monkeypatch)
        _capped(server, leases, monkeypatch, cap=3)
        uncached = _run(server, THREE_STAGES.format(glob=glob), tmp_path / "fresh", num_gpus=1)
        assert [_stages(r) for r in units.reservations] == [["embed", "infer", "parse"]]
        _settled(leases)
        assert _run(server, DOCUMENTS_ONLY.format(glob=glob), tmp_path / "c", num_gpus=1)
        _settled(leases)
        _capped(server, leases, monkeypatch, cap=2)
        units.reservations.clear()
        lanes = units.leases_of("parse")
        cached = _run(server, THREE_STAGES.format(glob=glob), tmp_path / "c", num_gpus=1)
        assert [_stages(r) for r in units.reservations] == [["embed", "infer"]]
        assert units.leases_of("parse") == lanes, "a cached query leased a document lane"
        assert cached.num_rows == 6 * pages
        assert cached.column("e").null_count == 0 and cached.column("s").null_count == 0
        assert cached == uncached
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        server.shutdown()


def test_a_partly_cached_scan_still_reserves_parse_up_front(mock, documents, tmp_path, monkeypatch):
    glob, pages = documents
    leases, server = _server(mock, documents=True, window=2)
    try:
        units = _Units(server, monkeypatch)
        some = glob.replace("*.pdf", "[0-2].pdf")
        assert _run(server, DOCUMENTS_ONLY.format(glob=some), tmp_path / "c", num_gpus=1)
        _settled(leases)
        units.reservations.clear()
        sql = (
            "SELECT source, infer(content, 'Summarize', VARCHAR)['output'] AS s "
            f"FROM read_documents('{glob}')"
        )
        table = _run(server, sql, tmp_path / "c", num_gpus=1)
        assert table.num_rows == 6 * pages
        # One reservation, at the query's first remote work, with parse among its stages.
        assert [_stages(r) for r in units.reservations] == [["infer", "parse"]]
        assert "extends" not in units.reservations[0]
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        server.shutdown()


def _change_in_place(path):
    """New content of the same size, in place, with the old modification time: the file's stat
    identity (the cache's lookup hint) is unchanged, its content hash is not."""
    before = path.stat()
    data = path.read_bytes()
    marker = b"% source-0"
    assert marker in data
    path.write_bytes(data.replace(marker, b"% source-9"))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )


def test_a_cached_document_whose_content_changed_reserves_parse_when_it_misses(
    mock, stable_documents, tmp_path, monkeypatch
):
    """The probe trusts the unchanged stat hint, so the query reserves only its AI stages; the
    scan's content check then misses, and that miss reserves parse on a second reservation that
    names the first (``extends``), within the cap. The rows equal an uncached run's."""
    glob, pages = stable_documents
    leases, server = _server(mock, documents=True, window=2)
    try:
        units = _Units(server, monkeypatch)
        sql = THREE_STAGES.format(glob=glob)
        assert _run(server, DOCUMENTS_ONLY.format(glob=glob), tmp_path / "c", num_gpus=1)
        _settled(leases)
        _change_in_place(Path(glob).parent / "0.pdf")
        _capped(server, leases, monkeypatch, cap=3)
        units.reservations.clear()
        parsed = len(units.parse_exchanges)
        _hash_after_reservation(units, monkeypatch)
        changed = _run(server, sql, tmp_path / "c", num_gpus=1)
        first, second = units.reservations
        assert _stages(first) == ["embed", "infer"] and "extends" not in first
        assert second["stages"] == [{"face": "parse", "scans": 1}]
        assert type(second["extends"]) is str and second["extends"]
        assert len(units.parse_exchanges) == parsed + 1, "one scan's exchange on one lane"
        assert changed.num_rows == 6 * pages
        _settled(leases)
        assert changed == _run(server, sql, tmp_path / "fresh", num_gpus=1)
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        server.shutdown()


def test_a_changed_document_past_the_cap_fails_the_query_with_the_servers_refusal(
    mock, documents, tmp_path, monkeypatch
):
    glob, _pages = documents
    leases, server = _server(mock, documents=True, window=2)
    try:
        units = _Units(server, monkeypatch)
        assert _run(server, DOCUMENTS_ONLY.format(glob=glob), tmp_path / "c", num_gpus=1)
        _settled(leases)
        _change_in_place(Path(glob).parent / "0.pdf")
        _capped(server, leases, monkeypatch, cap=2)
        units.reservations.clear()
        parsed = len(units.parse_exchanges)
        _hash_after_reservation(units, monkeypatch)
        with pytest.raises(chowder.SQLError) as raised:
            _run(server, THREE_STAGES.format(glob=glob), tmp_path / "c", num_gpus=1)
        assert raised.value.code == "CHOWDER_PLAN_GPU_LIMIT"
        assert "this query needs 3 GPUs at once; your plan allows 2" in str(raised.value)
        assert [_stages(r) for r in units.reservations] == [["embed", "infer"], ["parse"]]
        assert len(units.parse_exchanges) == parsed, "refused before any document lane"
        _settled(leases)
    finally:
        server.shutdown()


def test_two_scans_missing_a_changed_document_share_one_extends_reservation(
    mock, stable_documents, tmp_path, monkeypatch
):
    glob, pages = stable_documents
    leases, server = _server(mock, documents=True, window=2)
    try:
        units = _Units(server, monkeypatch)
        assert _run(server, DOCUMENTS_ONLY.format(glob=glob), tmp_path / "c", num_gpus=1)
        _settled(leases)
        _change_in_place(Path(glob).parent / "0.pdf")
        units.reservations.clear()
        _hash_after_reservation(units, monkeypatch)
        one = (
            "SELECT source, infer(content, 'Summarize', VARCHAR)['output'] AS s "
            f"FROM read_documents('{glob}')"
        )
        table = _run(server, f"{one} UNION ALL {one}", tmp_path / "c", num_gpus=1)
        assert table.num_rows == 2 * 6 * pages
        first, second = units.reservations
        assert _stages(first) == ["infer"]
        assert second["stages"] == [{"face": "parse", "scans": 2}] and second["extends"]
        _settled(leases)
    finally:
        server.shutdown()


def test_cached_documents_on_a_server_leasing_only_documents_still_reserve_parse(
    mock, stable_documents, tmp_path, monkeypatch
):
    """Without AI leases the reservation has no other stage: `parse` is reserved as before, so a
    document missing after all never leases lanes outside a reservation."""
    glob, pages = stable_documents
    leases, server = _server(mock, documents=True, ai=False, window=2)
    try:
        units = _Units(server, monkeypatch)
        assert _run(server, DOCUMENTS_ONLY.format(glob=glob), tmp_path / "c", num_gpus=1)
        _settled(leases)
        units.reservations.clear()
        sql = (
            "SELECT source, infer(content, 'Summarize', VARCHAR)['output'] AS s "
            f"FROM read_documents('{glob}')"
        )
        assert _run(server, sql, tmp_path / "c", num_gpus=1).num_rows == 6 * pages
        assert [_stages(r) for r in units.reservations] == [["parse"]]
        _settled(leases)
    finally:
        server.shutdown()


def test_the_cache_probe_reads_only_hints(tmp_path, monkeypatch):
    """``remote_scan_needs_parse`` answers from the URI index or a source's stat hint and one
    catalog lookup: it reads no source, skips oversize sources, and says yes at the first miss."""
    from chowder._cache import _results as cache
    from chowder.arrow._producer.document import remote_scan_needs_parse
    from chowder.arrow._producer.shared import BlobSource, DemandedSource

    def unread():
        raise AssertionError("the probe read a source")

    digest = "a" * 64
    monkeypatch.setattr(cache, "contains", lambda d, *, cache_dir: d == digest)
    cache_dir = tmp_path / "cache"
    cache.uri_index_put("s3://b/v.pdf", "etag", digest, cache_dir=cache_dir)
    cache.source_hint_put("/d/h.pdf", "1:2:3:4", digest, cache_dir=cache_dir)
    cache.source_hint_put("/d/gone.pdf", "1:2:3:4", "b" * 64, cache_dir=cache_dir)

    def needs(*blobs):
        return remote_scan_needs_parse(blobs, cache_dir=cache_dir, max_bytes=100)

    versioned = BlobSource("s3://b/v.pdf", unread, version="etag", size=10)
    hinted = BlobSource("/d/h.pdf", unread, size=10, hint="1:2:3:4")
    assert not needs(versioned, hinted)
    assert not needs(hinted, BlobSource("/d/big.pdf", unread, size=101))  # skipped, not parsed
    assert needs(versioned, BlobSource("/d/h.pdf", unread, size=10, hint="1:2:3:5"))  # changed
    assert needs(BlobSource("/d/gone.pdf", unread, size=10, hint="1:2:3:4"))  # entry evicted
    assert needs(BlobSource("/d/new.pdf", unread, size=10))  # no hint at all
    assert needs(DemandedSource(lambda: None))
    assert not needs()


# Media.


def _audio(tmp_path, scans, files):
    from tests.arrow.test_media_stream import wav_bytes

    clip = wav_bytes(6)
    globs = []
    for scan in range(scans):
        folder = tmp_path / f"scan{scan}"
        folder.mkdir()
        for index in range(files):
            (folder / f"clip{index}.wav").write_bytes(clip)
        globs.append(f"{folder}/*.wav")
    return globs


def test_two_media_scans_keep_each_unit_within_its_source_window(tmp_path, monkeypatch):
    first, second = _audio(tmp_path, 2, 5)
    sql = (
        f"SELECT source, window_number FROM read_audio('{first}', 5) "
        f"UNION ALL SELECT source, window_number FROM read_audio('{second}', 5)"
    )
    leases, server = _server(leases=SessionLeases(), window=2, ai=False)
    try:
        units = _Units(server, monkeypatch)
        one = _run(server, sql, tmp_path / "one", num_gpus=1)
        several = _run(server, sql, tmp_path / "several", num_gpus=2)
        assert one.num_rows == 2 * 5 * 2 > 0
        assert sorted(several.to_pylist(), key=str) == sorted(one.to_pylist(), key=str)
        assert [r["stages"] for r in units.reservations] == [[{"face": "media", "scans": 2}]] * 2
        media = units.leases_of("media")
        assert len(media) == 1 + 2
        assert all(units.peak_media[key] <= 2 for key in media), dict(units.peak_media)
        # Leases are query-scoped: nothing is held between consecutive queries.
        _wait(lambda: leases.statistics()["active"] == 0)
    finally:
        server.shutdown()


@pytest.mark.parametrize("late", [None, 0, 1], ids=["together", "unit-0-late", "unit-1-late"])
def test_media_sources_split_evenly_over_units_whichever_lease_turns_ready_first(
    tmp_path, monkeypatch, caplog, late
):
    """Each unit's window holds every source, so the unit whose lease turns ready first could take
    them all. It takes only its share of what is outstanding, so a unit whose lease turns ready
    before the first unit's sources end still gets half."""
    from chowder._native import PipelineAdmission

    (glob,) = _audio(tmp_path, 1, 8)
    leases, server = _server(leases=SessionLeases(), window=8, ai=False)
    # The reference server's process-wide admission would hide the client's own: each unit
    # here is a lease on this one process.
    server._media_source_admission = PipelineAdmission(16)
    serve = leases.serve

    def grant_late(writer, is_cancelled, principal=None, request=None):
        if late is not None and (request or {}).get("unit") == late:
            time.sleep(0.3)
        return serve(writer, is_cancelled, principal, request)

    monkeypatch.setattr(leases, "serve", grant_late)
    units = _Units(server, monkeypatch)
    dispatch = server._dispatch_exchange
    lock = threading.Lock()
    sources = defaultdict(int)

    def slow(req, context, reader, writer, *args, **kwargs):
        if req.get("fn") == "media":
            lease = context._lease if isinstance(context, LeaseCallContext) else None
            with lock:
                sources[id(lease)] += 1
            time.sleep(1.5)
        return dispatch(req, context, reader, writer, *args, **kwargs)

    monkeypatch.setattr(server, "_dispatch_exchange", slow)
    try:
        sql = f"SELECT source, window_number FROM read_audio('{glob}', 5)"
        one = _run(server, sql, tmp_path / "one", num_gpus=1)
        sources.clear()
        with caplog.at_level(logging.DEBUG, logger="chowder.engine"):
            several = _run(server, sql, tmp_path / "several", num_gpus=2)
        assert one.num_rows == 8 * 2 > 0
        assert sorted(several.to_pylist(), key=str) == sorted(one.to_pylist(), key=str)
        assert sorted(sources.values()) == [4, 4], dict(sources)
        assert len(units.leases_of("media")) == 1 + 2
        # Each unit's readiness, then the sources each unit was handed, as debug lines.
        lines = [r.getMessage() for r in caplog.records if r.name == "chowder.engine"]
        ready = sorted(line.split(" ready ")[0] for line in lines if " ready " in line)
        assert ready == ["media unit 1 of 2", "media unit 2 of 2"], lines
        assert "sources handed to each media unit: [4, 4]" in lines, lines
    finally:
        server.shutdown()


def test_consecutive_media_queries_hold_no_lease_between_them(tmp_path, monkeypatch):
    (glob,) = _audio(tmp_path, 1, 2)
    sql = f"SELECT source, window_number FROM read_audio('{glob}', 5)"
    leases, server = _server(leases=SessionLeases(), ai=False, reservations=False)
    try:
        with _engine(server, tmp_path / "cache") as engine:
            for query in range(2):
                assert engine.sql(sql).to_arrow_table().num_rows > 0
                _wait(lambda: leases.statistics()["active"] == 0)
                assert leases.statistics()["granted"] == query + 1
    finally:
        server.shutdown()


_WHISPER_MODEL = os.environ.get("CHOWDER_TEST_WHISPER_MODEL")


@pytest.mark.skipif(
    not (_WHISPER_MODEL and Path(_WHISPER_MODEL).exists()),
    reason="set CHOWDER_TEST_WHISPER_MODEL to compare transcripts on one unit and on several",
)
def test_transcripts_are_identical_on_one_unit_and_on_several(tmp_path):
    """A source stays on one unit for its whole life, so its decoder state, timestamps and window
    assignment are those of a one-unit run: the transcripts match."""
    from chowder.engine._flight import build_flight_server
    from chowder.serving import SecurityConfig

    from tests.engine.test_flight import _flight_whisper_runtime
    from tests.engine.test_read_audio import _jfk_wav

    clip = Path(_jfk_wav()).read_bytes()
    folder = tmp_path / "audio"
    folder.mkdir()
    for index in range(4):
        (folder / f"jfk{index}.wav").write_bytes(clip)
    server = build_flight_server(
        "grpc://127.0.0.1:0", security=SecurityConfig(), local_runtime=_flight_whisper_runtime()
    )
    sql = (
        f"SELECT source, window_number, transcript FROM read_audio('{folder}/*.wav', 5) "
        "ORDER BY source, window_number"
    )
    try:
        one = _run(server, sql, tmp_path / "one", num_gpus=1)
        several = _run(server, sql, tmp_path / "several", num_gpus=2)
    finally:
        server.shutdown()
    text = " ".join(s["text"] for row in one.to_pylist() for s in row["transcript"] or [])
    assert "country" in text.lower()
    assert several == one


# Scans whose projection is empty, and units lost while idle.


def test_an_empty_projection_over_media_is_still_a_media_stage(tmp_path, monkeypatch):
    """`SELECT 1` over media still opens each source's media exchange, so it is a stage: it is
    reserved with the query's num_gpus like any other media scan."""
    (glob,) = _audio(tmp_path, 1, 3)
    _leases, server = _server(leases=SessionLeases(), window=2, ai=False)
    try:
        units = _Units(server, monkeypatch)
        table = _run(
            server, f"SELECT 1 AS one FROM read_audio('{glob}', 5)", tmp_path / "c", num_gpus=2
        )
        assert table.num_rows == 3 * 2 > 0
        assert [r["stages"] for r in units.reservations] == [[{"face": "media", "scans": 1}]]
        assert len(units.leases_of("media")) == 2
    finally:
        server.shutdown()


def test_an_empty_projection_over_media_beside_a_reserved_ai_stage(mock, tmp_path, monkeypatch):
    (glob,) = _audio(tmp_path, 1, 3)
    sql = (
        f"SELECT 'x' AS v FROM read_audio('{glob}', 5) "
        "UNION ALL SELECT infer(text, 'q', VARCHAR)['output'] AS v FROM data"
    )
    _leases, server = _server(mock, window=2)
    try:
        units = _Units(server, monkeypatch)
        table = _run(server, sql, tmp_path / "c", num_gpus=2)
        assert table.num_rows == 3 * 2 + len(TEXTS)
        (request,) = units.reservations
        assert request["stages"] == [
            {"face": "media", "scans": 1},
            {"face": "ai", "route": "infer"},
        ]
        assert len(units.leases_of("media")) == 2 and len(units.leases_of("ai")) == 2
    finally:
        server.shutdown()


def test_an_empty_projection_over_videos_is_still_a_media_stage(tmp_path, monkeypatch):
    from tests.arrow.test_media_stream import make_video

    make_video(tmp_path / "clip.mp4", seconds=6)
    _leases, server = _server(leases=SessionLeases(), window=2, ai=False)
    try:
        units = _Units(server, monkeypatch)
        sql = f"SELECT 1 AS one FROM read_videos('{tmp_path}/clip.mp4', 5)"
        assert _run(server, sql, tmp_path / "c", num_gpus=2).num_rows > 0
        assert [r["stages"] for r in units.reservations] == [[{"face": "media", "scans": 1}]]
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    "select", ["SELECT 1 AS one FROM {scan}", "SELECT count(*) AS n FROM {scan}"]
)
def test_metadata_free_document_and_image_scans_reserve_nothing(
    documents, tmp_path, monkeypatch, select
):
    """A document scan with no content columns is answered locally (page metadata or a count),
    and images have no GPU stage: neither opens a remote exchange, so neither is reserved."""
    from tests.engine.test_read_images import _write_jpeg

    glob, _count = documents
    images = tmp_path / "images"
    images.mkdir()
    _write_jpeg(images / "a.jpg", 16, 16)
    _leases, server = _server(documents=True, window=2)
    try:
        units = _Units(server, monkeypatch)
        for scan in (f"read_documents('{glob}')", f"read_images('{images}/*.jpg')"):
            assert _run(server, select.format(scan=scan), tmp_path / "c", num_gpus=2).num_rows >= 1
        assert units.reservations == [] and units.parse_exchanges == []
    finally:
        server.shutdown()


def test_an_idle_unit_whose_lease_ends_fails_the_query_and_releases_the_rest(
    mock, tmp_path, monkeypatch
):
    """The embed stage's units sit idle while the grouping below them waits for every infer row; one
    of them loses its lease then. The query fails at once with the reason, and the reservation
    and every other lease end."""
    mock.delay = 0.3
    leases, server = _server(mock)
    serve = leases.serve
    revoked = []

    def revoke_an_embed_unit(writer, is_cancelled, principal=None, request=None):
        if (request or {}).get("route") == "embed" and not revoked:
            revoked.append(True)

            def revoke():
                for lease in list(leases._leases.values()):
                    if lease.route == "embed":
                        leases._revoke(lease)
                        return

            threading.Timer(0.3, revoke).start()
        return serve(writer, is_cancelled, principal, request)

    monkeypatch.setattr(leases, "serve", revoke_an_embed_unit)
    sql = (
        "SELECT embed(k)['output'] AS v FROM "
        "(SELECT infer(text, 'k', VARCHAR)['output'] AS k FROM data GROUP BY 1)"
    )
    try:
        units = _Units(server, monkeypatch)
        started = time.monotonic()
        with pytest.raises(chowder.SQLError, match="lease ended during the query"):
            _run(server, sql, tmp_path / "c", num_gpus=2)
        assert time.monotonic() - started < 30
        assert revoked
        assert not [key for key, lease in units.leases.items() if lease.route == "embed"], (
            "an embed unit received rows before its lease ended: it was not idle"
        )
        _wait(lambda: leases.statistics()["active"] == 0)
        _wait(lambda: not leases.reservations._live)
    finally:
        server.shutdown()


def test_the_client_source_ceiling_is_per_granted_unit(tmp_path, monkeypatch):
    """An unconfigured remote read admits at most ``REMOTE_SOURCE_WINDOW_MAX`` sources per
    server; under a reservation that is per granted unit, so two units are not held to one
    unit's ceiling."""
    from chowder._native import PipelineAdmission
    from chowder.arrow._producer import media_stream

    monkeypatch.setattr(media_stream, "REMOTE_SOURCE_WINDOW_MAX", 2)
    (glob,) = _audio(tmp_path, 1, 8)
    _leases, server = _server(leases=SessionLeases(), window=4, ai=False)
    server._media_source_admission = PipelineAdmission(16)
    units = _Units(server, monkeypatch)
    dispatch = server._dispatch_exchange
    lock = threading.Lock()
    active = peak = 0

    def slow(req, context, reader, writer, *args, **kwargs):
        nonlocal active, peak
        if req.get("fn") != "media":
            return dispatch(req, context, reader, writer, *args, **kwargs)
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.3)
            return dispatch(req, context, reader, writer, *args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(server, "_dispatch_exchange", slow)
    try:
        sql = f"SELECT source, window_number FROM read_audio('{glob}', 5)"
        peaks = []
        for num_gpus in (1, 2):
            peak = 0
            assert _run(server, sql, tmp_path / f"c{num_gpus}", num_gpus=num_gpus).num_rows == 16
            peaks.append(peak)
        assert peaks == [2, 4]
        assert all(units.peak_media[key] <= 2 for key in units.leases_of("media"))
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    ("reservations", "options", "expected"),
    [
        (True, {}, 3),  # three units, one slot each: the stage admits three sources
        (True, {"reader_config": {"source_concurrency": 2}}, 2),  # an explicit limit still caps
        (False, {}, 1),  # without a reservation: one server's window, as before
    ],
    ids=["stage-window", "explicit-limit", "no-reservation"],
)
def test_media_admission_follows_the_granted_stage_window(
    tmp_path, monkeypatch, reservations, options, expected
):
    from chowder._native import PipelineAdmission

    (glob,) = _audio(tmp_path, 1, 6)
    _leases, server = _server(leases=SessionLeases(), window=1, ai=False, reservations=reservations)
    # The reference server's process-wide media admission would hide the client's own: each
    # unit here is a lease on this one process.
    server._media_source_admission = PipelineAdmission(8)
    units = _Units(server, monkeypatch)
    dispatch = server._dispatch_exchange
    lock = threading.Lock()
    active = peak = 0

    def slow(req, context, reader, writer, *args, **kwargs):
        nonlocal active, peak
        if req.get("fn") != "media":
            return dispatch(req, context, reader, writer, *args, **kwargs)
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.2)
            return dispatch(req, context, reader, writer, *args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(server, "_dispatch_exchange", slow)
    # Without a reservation a window of one keeps today's serial admission (its exact shared
    # LIMIT quota); a stage's scan widens instead.
    from chowder.arrow._producer import shared

    serial_scans = []
    stream = shared._parallel_source_stream

    def observed(sources, per_source, *, window, **kwargs):
        if kind_of(per_source) == "media":
            serial_scans.append(not callable(window) and window <= 1)
        return stream(sources, per_source, window=window, **kwargs)

    def kind_of(per_source):
        return "media" if per_source.__module__.endswith("media_stream") else "other"

    monkeypatch.setattr(shared, "_parallel_source_stream", observed)
    try:
        sql = f"SELECT source, window_number FROM read_audio('{glob}', 5)"
        table = _run(server, sql, tmp_path / "c", num_gpus=3, **options)
        assert table.num_rows == 12
        assert peak == expected
        # Each unit's own slots still bound it: never more than its window of one.
        assert all(units.peak_media[key] <= 1 for key in units.leases_of("media"))
        assert serial_scans == ([True] if not reservations else [False])
    finally:
        server.shutdown()
