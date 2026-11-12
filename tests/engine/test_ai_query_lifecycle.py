"""AI-query lifecycle: a `infer` Relation that is constructed but never consumed must not pin
the model (no llama-server spawn) and must tear down cleanly — for BOTH AI operators, the filter
conveyor (`WHERE infer`) and the projection (`SELECT infer`).

Regression for a segfault: an AI operator's `execute` used to pin the model (a Python call) eagerly
at stream creation, so an abandoned query (a Relation constructed but never drained — common in
notebooks / on an exception / when the engine closes mid-flight) left a half-set-up operator whose
teardown dropped the model lease in an unsafe context (off-GIL / under GC), corrupting the
interpreter heap and crashing a later, unrelated GC. The fix defers the pin to the FIRST poll, so an
unconsumed stream never pins — which is why these tests need no real model: construction does zero
Python inference work. The conveyor (`ensure_inited`) deferred from the start; the projection
(`AiProjectExec`, originally eager) was brought to parity (`ensure_runtimes`).
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from typing import Any

import chowder
import pyarrow as pa
import pytest

AI_Q = "SELECT content FROM docs WHERE infer(content, 'mentions finance?', BOOL)['output'] LIMIT 1"
PROJECT_Q = "SELECT infer(content, 'mentions finance?', BOOL) AS hit FROM docs"


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT embed('cache-width-regression') AS result",
        "SELECT embed(content) AS result FROM width_docs",
        "SELECT embed(content) AS result FROM width_docs ORDER BY embed(content)['output']",
    ],
    ids=["constant", "projection", "scalar-sort"],
)
@pytest.mark.parametrize("reopen", [False, True], ids=["same-engine", "fresh-engine"])
def test_wrong_width_embedding_is_not_persisted(tmp_path, sql, reopen):
    from contextlib import ExitStack

    from tests.engine._mock_inference import _NATIVE_DIM, mock_backed_by

    calls = []

    def embed(text):
        calls.append(text)
        return [1.0] if len(calls) == 1 else [1.0] * _NATIVE_DIM

    cache_dir = str(tmp_path / "cache")
    with mock_backed_by(embed=embed, cache_dir=cache_dir) as engine, ExitStack() as recovery:
        engine._session.register_memtable(
            "width_docs", pa.table({"content": ["cache-width-regression"]}).to_reader()
        )
        first = engine.sql(sql).to_arrow_table().to_pylist()[0]["result"]
        assert first["output"] is None
        assert "dimension mismatch" in first["error"]
        if reopen:
            engine.close()
            engine = recovery.enter_context(chowder.Engine(cache_dir=cache_dir))
            engine._session.register_memtable(
                "width_docs", pa.table({"content": ["cache-width-regression"]}).to_reader()
            )
        second = engine.sql(sql).to_arrow_table().to_pylist()[0]["result"]
        assert second["error"] is None
        assert len(second["output"]) == _NATIVE_DIM
        assert len(calls) == 2
        assert engine.sql(sql).to_arrow_table().to_pylist()[0]["result"] == second
        assert len(calls) == 2


def test_unconsumed_ai_projection_does_not_pin() -> None:
    """The PROJECTION peer of the conveyor guard below. `AiProjectExec` used to pin EAGERLY at
    `execute()` (unlike the conveyor's lazy pin), so an unconsumed / GC'd `SELECT infer(..., BOOL)`
    dropped its model lease in an unsafe teardown — the dormant twin of the conveyor segfault.
    Direct assertion: the native manager has no resident or active model before first poll."""

    docs = pa.table({"content": [f"report {i}" for i in range(5)]})  # noqa: F841 — in-scope
    with chowder.Engine() as e:
        r = e.sql(PROJECT_Q)
        assert "An executable query plan." in repr(r)
        assert e._host._total_in_use() == 0
        assert e._host.resident_models() == []
        del r


def test_unconsumed_ai_projection_over_file_scan_does_not_pin(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """File-scan analog of the guard above. The early, pre-`ProjectionPushdown` `AiProjectRule`
    forms `AiProjectExec` over a parquet `ListingTable` (where the projection would otherwise inline
    into the scan). Constructing-but-not-consuming such a query must STILL pin nothing — the
    operator's lazy-acquire (`ensure_runtimes`) is source-independent, and the file scan below holds
    no Python state (it's pure object_store/Arrow). Covers the new scenario the file-scan fix
    introduced, so the finalization safety can't silently regress for file sources."""
    import pyarrow.parquet as pq
    from chowder.llm.models import embed as embed_mod

    # ``embed`` has a fixed-size-list output, so planning legitimately resolves its width even
    # though execution remains lazy. Keep this lifecycle test hermetic: artifact acquisition is
    # covered separately, while this test owns only the no-pin-before-first-poll invariant.
    monkeypatch.setattr(embed_mod, "resolve_embed_dim", lambda _spec=None: 8)

    tbl = pa.table({"content": [f"report {i}" for i in range(5)]})
    path = tmp_path / "data.parquet"
    pq.write_table(tbl, path)
    with chowder.Engine() as e:
        e._session.register_listing("t", [str(path)], "parquet", "", tbl.schema, pa.schema([]))
        r = e.sql("SELECT *, infer(content, 'q?', BOOL) AS a, embed(content) AS b FROM t")
        assert e._host._total_in_use() == 0
        assert e._host.resident_models() == []
        del r


def test_unconsumed_ai_query_does_not_pin_and_tears_down_cleanly() -> None:
    docs = pa.table({"content": [f"quarterly report {i}" for i in range(5)]})  # noqa: F841 — in-scope
    # Repeated abandoned queries must construct/drop without pinning models or
    # corrupting later GC; reaching the end without a crash is the assertion.
    for _ in range(3):
        e = chowder.Engine()
        r = e.sql(AI_Q)
        e.close()
        del r


def test_repeated_unconsumed_ai_queries_on_one_engine() -> None:
    # Same engine, many abandoned AI results live + dropped — exercises the conveyor stream's lazy
    # init + clean Drop without ever pinning.
    docs = pa.table({"content": [f"doc {i}" for i in range(5)]})  # noqa: F841 — in-scope
    with chowder.Engine() as e:
        results = [e.sql(AI_Q) for _ in range(5)]
        del results
        assert e.sql(AI_Q).schema is not None


def test_pinned_then_abandoned_ai_query_releases_lease_under_gc() -> None:
    """The consumed-then-GC path releases a native lease without Python finalization.

    The tests above cover lazy-acquire (unconsumed → pins NOTHING, so no lease to drop). This one
    pins a real model against the mock server, then abandons the reader mid-stream and forces GC.
    The lease is pure Rust, so native teardown can release it directly from any thread. No crash
    and no model left in use is the contract."""
    import gc

    from tests.engine._mock_inference import mock_inference

    with mock_inference("report"):
        for _ in range(4):
            e = chowder.Engine(progress=False)
            # Several batches so ONE read leaves the stream — and its live lease — un-drained.
            batches = [
                pa.record_batch({"content": pa.array([f"report {i}-{j}" for j in range(4)])})
                for i in range(6)
            ]
            docs = pa.Table.from_batches(batches)  # noqa: F841 — autocaptured
            r = e.sql("SELECT infer(content, 'q?', BOOL) AS hit FROM docs")
            reader = pa.RecordBatchReader.from_stream(r)
            reader.read_next_batch()
            del reader, r
            e.close()
            assert e._host._total_in_use() == 0
            del e
            gc.collect()  # native lease Drop may run during teardown/GC — it must remain safe


def test_local_transport_outage_fails_loud_in_both_positions() -> None:
    """A dead/unreachable llama-server is a SYSTEMIC failure and must ERROR the query loud in BOTH
    positions, matching the Flight arm. Previously the local backend
    folded connection-refused into per-row envelope errors, so `WHERE infer(..., BOOL)` returned an
    EMPTY result over a dead server (silent row drops) and SELECT quietly stamped every row with
    an error field."""
    import pytest

    from tests.engine._mock_inference import _StubBackedServer, mock_backed_by

    server = _StubBackedServer(ask=lambda q, d: True)
    with mock_backed_by(server=server) as engine:
        docs = pa.table({"content": ["alpha", "beta"]})  # noqa: F841 — frame-captured
        server.stop()
        with pytest.raises(Exception, match="before a trustworthy row result"):
            engine.sql(
                "SELECT content FROM docs WHERE infer(content, 'q?', BOOL)['output']"
            ).to_arrow_table()
        with pytest.raises(Exception, match="before a trustworthy row result"):
            engine.sql("SELECT infer(content, 'q?', BOOL) AS e FROM docs").to_arrow_table()


@pytest.mark.parametrize("status", [200, 503])
def test_malformed_provider_response_fails_loud_not_empty(
    status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-JSON HTTP response cannot become a trustworthy provider row.

    Valid non-success provider responses are covered as row data in ``test_infer.py``. This fixture
    isolates the different boundary, including an HTML 503 from a proxy: the adapter cannot
    interpret the provider protocol at all, so the query must fail loudly rather than silently
    empty a WHERE. A 503 is first waited out within the per-request ceiling, shortened here.
    """
    monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "1")
    import http.server
    import threading

    import pytest

    from tests.engine._mock_inference import mock_backed_by

    class _Misbehave(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # type: ignore[no-untyped-def]
            body = b"<html>not json</html>"
            self.send_response(status)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):  # type: ignore[no-untyped-def]
            pass

    class _BadServer:
        """Quacks like _StubBackedServer for mock_backed_by (start/stop/url)."""

        def __init__(self) -> None:
            self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Misbehave)
            self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"

        def start(self) -> None:
            threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

        def stop(self) -> None:
            self._httpd.shutdown()

    server = _BadServer()
    with mock_backed_by(server=server) as engine:
        docs = pa.table({"content": ["alpha", "beta"]})  # noqa: F841 — frame-captured
        with pytest.raises(Exception, match="before a trustworthy row result"):
            engine.sql(
                "SELECT content FROM docs WHERE infer(content, 'q?', BOOL)['output']"
            ).to_arrow_table()
        with pytest.raises(Exception, match="not JSON"):
            engine.sql("SELECT infer(content, 'q?', BOOL) AS e FROM docs").to_arrow_table()


def test_flight_serving_batch_emits_provider_rejections_as_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The server-side adapter, not the remote client, makes the same normalization decision. The
    provider's 503 is first waited out within the per-request ceiling, shortened here."""
    monkeypatch.setenv("CHOWDER_AI_TIMEOUT_S", "1")
    from chowder._native import AiServingRuntime, boolean_batch

    from tests.engine._mock_inference import _StubBackedServer

    def reject_every_request(_kind: str, _request: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 503, {
            "error": {
                "code": 503,
                "type": "provider_error",
                "message": "provider supplied this diagnostic",
            }
        }

    server = _StubBackedServer(reject_request=reject_every_request)
    server.start()
    try:
        parsed = boolean_batch(
            server.url,
            ["q?", "q?"],
            ["alpha", "beta"],
            concurrency=2,
            runtime=AiServingRuntime(max_inflight=2),
        )
    finally:
        server.stop()

    assert parsed["output"] == [None, None]
    assert parsed["error"] == [
        "llama-server HTTP 503: provider supplied this diagnostic",
        "llama-server HTTP 503: provider supplied this diagnostic",
    ]


def test_flight_serving_batch_raises_when_no_provider_response_exists() -> None:
    from chowder._native import AiServingRuntime, UpstreamUnreachableError, boolean_batch

    from tests.engine._mock_inference import _StubBackedServer

    server = _StubBackedServer()
    server.start()
    url = server.url
    server.stop()

    # A stopped server refuses the connection: the upstream, not the request, failed.
    with pytest.raises(UpstreamUnreachableError, match="before a trustworthy row result"):
        boolean_batch(url, ["q?"], ["alpha"], runtime=AiServingRuntime(max_inflight=1))


@pytest.mark.parametrize("progress", [False, True])
@pytest.mark.parametrize(
    ("query", "plan_marker"),
    [
        ("SELECT infer(content, 'q?', BOOL) AS hit FROM docs", "AiProjectExec"),
        (
            "SELECT content FROM docs WHERE infer(content, 'q?', BOOL)['output']",
            "AiFilterExec",
        ),
    ],
)
def test_abandoned_ai_stream_releases_native_lease_after_quiescence(
    progress: bool, query: str, plan_marker: str
) -> None:
    """One reclaim quiesces abandoned tasks and drops their entirely native model lease.

    PyArrow may destroy the native stream without the GIL. That is now harmless for model
    residency: stream Drop cancels admitted client work, and reclaim joins native retirement.
    The mock HTTP server deliberately ignores client cancellation while parked. That foreign
    server callback must not retain the client's resource guard or make reclamation wait for it.
    """
    import threading
    from types import SimpleNamespace

    from tests.engine._mock_inference import _StubBackedServer, mock_backed_by

    class _YesAsk:
        """Park every non-head row inside inference until the test releases it.

        A sleep only makes live tasks LIKELY; on a 2-CPU runner the sleep can elapse before the
        test looks and there is nothing left to abandon. Blocking on an event makes it a fact: the
        test waits for `parked` before abandoning, so at least one inference is provably mid-flight
        at that moment and stays there until `resume` is set."""

        def __init__(self) -> None:
            self.parked = threading.Semaphore(0)  # released once per blocked inference
            self.resume = threading.Event()

        def batch(self, items: list) -> list:
            if not items[0][1].endswith("-0"):
                self.parked.release()
                self.resume.wait(timeout=30)
            return [SimpleNamespace(answer=True, confidence=None) for _ in items]

    ask = _YesAsk()
    server = _StubBackedServer(ask=ask)
    with mock_backed_by(server=server, progress=progress) as e:
        docs = pa.Table.from_batches(  # noqa: F841 — frame-captured
            [
                pa.record_batch({"content": pa.array([f"doc {i}-{j}" for j in range(8)])})
                for i in range(8)
            ]
        )
        r = e.sql(query)
        assert plan_marker in r.explain(), f"query did not exercise {plan_marker}"
        reader = pa.RecordBatchReader.from_stream(r)
        reader.read_next_batch()  # fast row emits while its slow siblings remain in flight
        assert ask.parked.acquire(timeout=30), (
            "test did not abandon with an inference task still running"
        )
        assert e._host._total_in_use() > 0, "live inference did not hold a native model lease"

        close_done = threading.Event()
        close_errors: list[BaseException] = []

        def close_reader(stream: pa.RecordBatchReader) -> None:
            try:
                stream.close()  # SmartPtrNoGIL drops the native stream off-GIL
                e._session.reclaim_generators()
            except BaseException as exc:
                close_errors.append(exc)
            finally:
                close_done.set()

        closer = threading.Thread(target=close_reader, args=(reader,), daemon=True)
        closer.start()
        try:
            # Client retirement must not wait for the parked HTTP server callback.
            # A timeout fails while `finally` still releases the task for clean teardown.
            assert close_done.wait(timeout=10), (
                "reader.close() blocked waiting for an abandoned inference task"
            )
            assert e._host._total_in_use() == 0, (
                "cancelled client work retained its lease behind a server callback"
            )
        finally:
            ask.resume.set()
            closer.join(timeout=30)
        assert not closer.is_alive(), "reader.close() did not finish after inference resumed"
        if close_errors:
            raise close_errors[0]
        del reader, r

        # One safe point is the contract. It awaits every retired task; their final RustRuntime
        # drops release native leases directly, with no Python finalizer or graveyard phase.
        e._session.reclaim_generators()
        assert e._host._total_in_use() == 0


@pytest.mark.parametrize("progress", [False, True])
def test_materialized_ai_result_releases_native_lease(progress: bool) -> None:
    """The common ``to_arrow_table`` drain leaves no native model lease active."""
    from types import SimpleNamespace

    from tests.engine._mock_inference import _StubBackedServer, mock_backed_by

    class _YesAsk:
        def batch(self, items: list) -> list:
            return [SimpleNamespace(answer=True, confidence=None) for _ in items]

    with mock_backed_by(server=_StubBackedServer(ask=_YesAsk()), progress=progress) as e:
        docs = pa.table({"content": ["alpha", "beta", "gamma"]})  # noqa: F841
        table = e.sql("SELECT infer(content, 'q?', BOOL) AS hit FROM docs").to_arrow_table()
        assert table.num_rows == 3
        assert e._host._total_in_use() == 0, (
            "the materialized result retained its native model lease past drain exit"
        )


@pytest.mark.parametrize(
    ("query", "plan_marker"),
    [
        (
            "SELECT content FROM docs ORDER BY infer(content, 'q?', BOOL)['output']",
            "SortExec",
        ),
        (
            "SELECT content FROM docs WHERE infer(content, 'q?', BOOL)['output']",
            "AiFilterExec",
        ),
    ],
    ids=["bare-udf", "filter-operator"],
)
def test_every_ai_execution_path_hands_off_lease_before_drain_exit(
    query: str,
    plan_marker: str,
) -> None:
    """Completion is a lease-handoff barrier for the bare UDF and both native operators."""
    from types import SimpleNamespace

    from tests.engine._mock_inference import _StubBackedServer, mock_backed_by

    class _YesAsk:
        def batch(self, items: list) -> list:
            return [SimpleNamespace(answer=True, confidence=None) for _ in items]

    with mock_backed_by(server=_StubBackedServer(ask=_YesAsk())) as e:
        docs = pa.table({"content": ["alpha", "beta", "gamma"]})  # noqa: F841
        result = e.sql(query)
        plan = result.explain()
        assert plan_marker in plan
        if plan_marker == "SortExec":
            assert "AiProjectExec" not in plan and "AiFilterExec" not in plan
        table = result.to_arrow_table()
        assert table.num_rows == 3
        assert e._host._total_in_use() == 0, (
            "AI path reported drain completion before dropping its native model lease"
        )


def test_ai_stream_teardown_is_process_safe() -> None:
    """Run the fatal boundary in a child process so a native regression fails one test, not pytest.

    Repetition covers both Arrow export shapes and the timing-sensitive handoff from aborted tasks
    to native lease drop. The in-process tests assert the activity count; this is the crash
    firewall.
    """
    code = textwrap.dedent(
        """
        from tests.engine.test_ai_query_lifecycle import (
            test_abandoned_ai_stream_releases_native_lease_after_quiescence,
            test_materialized_ai_result_releases_native_lease,
        )

        abandoned_paths = [
            ("SELECT infer(content, 'q?', BOOL) AS hit FROM docs", "AiProjectExec"),
            (
                "SELECT content FROM docs WHERE infer(content, 'q?', BOOL)['output']",
                "AiFilterExec",
            ),
        ]
        for _ in range(4):
            for query, marker in abandoned_paths:
                test_abandoned_ai_stream_releases_native_lease_after_quiescence(
                    False, query, marker
                )
                test_abandoned_ai_stream_releases_native_lease_after_quiescence(
                    True, query, marker
                )
            test_materialized_ai_result_releases_native_lease(False)
            test_materialized_ai_result_releases_native_lease(True)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert completed.returncode == 0, (
        f"AI stream teardown child exited {completed.returncode}\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )


def test_native_lease_ignores_traceback_cycle_retaining_the_transfer_token() -> None:
    """A retained Python transfer token must not retain the native model lease.

    The pin lease reaches Rust as a Python object; releasing it used to rely on that reference
    being the last one, so refcount would hit zero and ``__del__`` would unpin. Anything holding
    another reference silently defeats that — and something routinely does.

    The former Python launcher polled ``/health`` with httpx while the subprocess booted, so every
    poll before the port was listening raised ``ConnectionRefusedError``.
    httpx maps it through
    ``@contextmanager`` wrappers (``map_exceptions`` / ``map_httpcore_exceptions``), and an
    exception passing through a generator context manager builds a traceback -> frame -> generator
    cycle that refcounting cannot break. That cycle pins every frame below it — including the pin
    factory's own frame, whose ``lease`` local then outlives the call. The lease never reached
    refcount zero, so ``Engine.close()`` burned its full 30 s drain budget waiting for an unpin
    that could only happen at the next gc pass.

    Production now takes the native lease out of the Python token synchronously while the pin call
    returns. This reproduces the retained-frame shape and asserts that the emptied token cannot keep
    the model active. GC is disabled so collection cannot mask the result.
    """
    import contextlib
    import gc
    from types import SimpleNamespace

    import chowder.engine._engine as engine_mod

    from tests.engine._mock_inference import _StubBackedServer, mock_backed_by

    @contextlib.contextmanager
    def _map_exceptions() -> Any:
        """httpx's exception-mapper shape: a generator CM that re-raises."""
        try:
            yield
        except OSError as exc:
            raise RuntimeError("mapped") from exc

    def _leave_a_traceback_cycle() -> None:
        # Runs on the pin factory's stack, so the cycle pins ITS frame via the f_back chain —
        # exactly what a refused /health poll did inside the old Python startup path.
        with contextlib.suppress(RuntimeError), _map_exceptions():
            raise OSError("connection refused")

    class _YesAsk:
        def batch(self, items: list) -> list:
            return [SimpleNamespace(answer=True, confidence=None) for _ in items]

    real_factory = engine_mod._boolean_pin_factory

    def cycle_factory(*args: Any, **kwargs: Any) -> Any:
        pin = real_factory(*args, **kwargs)

        def cycle_pin(*pin_args: Any, **pin_kwargs: Any) -> Any:
            result = pin(*pin_args, **pin_kwargs)
            # Retain this frame AFTER its result local contains the transfer token. Rust must take
            # the token's native lease before the callback returns to build_runtime.
            _leave_a_traceback_cycle()
            return result

        return cycle_pin

    engine_mod._boolean_pin_factory = cycle_factory
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        with mock_backed_by(server=_StubBackedServer(ask=_YesAsk())) as e:
            docs = pa.table({"content": ["alpha", "beta", "gamma"]})  # noqa: F841
            table = e.sql("SELECT infer(content, 'q?', BOOL) AS hit FROM docs").to_arrow_table()
            assert table.num_rows == 3
            in_use = e._host._total_in_use()
            assert in_use == 0, (
                f"{in_use} model pin(s) still held after a full drain — the Python transfer "
                "token retained native lease authority"
            )
    finally:
        engine_mod._boolean_pin_factory = real_factory
        gc.collect()
        if gc_was_enabled:
            gc.enable()
