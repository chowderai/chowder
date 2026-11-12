"""Native source scopes preserve local stop ownership and interrupt pending byte reads."""

import contextlib
import http.server
import threading

import pytest
from chowder._cancel import (
    QueryCancelledError,
    QueryCancelToken,
    bind_cancel_token,
    capture_source_stop,
    reset_cancel_token,
)
from chowder._native import RemoteSource, _SourceStopToken


def test_child_scope_does_not_cancel_parent_or_independent_readers():
    query = QueryCancelToken()
    consumer = _SourceStopToken(query)
    siblings = _SourceStopToken(consumer)
    child = _SourceStopToken(siblings)
    independent = _SourceStopToken(query)
    siblings.set()
    assert child.is_set()
    assert not consumer.is_set()
    assert not independent.is_set()
    assert not query.is_set()
    query.cancel()
    assert consumer.is_set() and independent.is_set()
    assert _SourceStopToken(consumer).is_set()


def test_custom_event_and_exception_remain_explicit_python_boundaries():
    event = threading.Event()
    child = _SourceStopToken(event)
    assert not child.is_set()
    event.set()
    assert child.is_set()

    class CustomError(Exception):
        pass

    class Broken:
        def is_set(self):
            raise CustomError("original callback")

    child = _SourceStopToken(Broken())
    with pytest.raises(CustomError, match="original callback"):
        child.is_set()


@pytest.fixture
def stalled_http_source():
    entered = threading.Event()
    release = threading.Event()
    stall_head = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_HEAD(self):
            if stall_head.is_set():
                entered.set()
                release.wait(5)
            self.send_response(200)
            self.send_header("Content-Length", "3")
            self.send_header("ETag", '"pinned"')
            self.end_headers()

        def do_GET(self):
            ranged = "Range" in self.headers
            self.send_response(206 if ranged else 200)
            self.send_header("Content-Length", "3")
            if ranged:
                self.send_header("Content-Range", "bytes 0-2/3")
            self.send_header("ETag", '"pinned"')
            self.end_headers()
            self.wfile.flush()
            entered.set()
            release.wait(5)
            # The cancelled request must not need a body to retire.
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(b"abc")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    serving = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    serving.start()
    try:
        uri = f"http://127.0.0.1:{server.server_port}/clip"
        yield RemoteSource(uri), uri, entered, release, stall_head
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        serving.join(3)


@pytest.mark.parametrize(
    "stop_owner,custom_parent",
    [
        ("query", False),
        ("consumer", False),
        ("siblings", False),
        ("consumer", True),
        ("siblings", True),
    ],
)
def test_stopped_scope_interrupts_inflight_http_body(
    stalled_http_source, stop_owner, custom_parent
):
    remote, _uri, entered, release, _stall_head = stalled_http_source
    worker = None
    try:
        query = threading.Event() if custom_parent else QueryCancelToken()
        consumer = _SourceStopToken(query)
        siblings = _SourceStopToken(consumer)
        binding = bind_cancel_token(siblings)
        try:
            scope = capture_source_stop()
            assert not scope.is_set()
            source = remote.open_byte_source(next(remote))
        finally:
            reset_cancel_token(binding)

        errors = []

        def read():
            binding = bind_cancel_token(siblings)
            try:
                source.read_at(0, 3)
            except BaseException as error:
                errors.append(error)
            finally:
                reset_cancel_token(binding)

        worker = threading.Thread(target=read, daemon=True)
        worker.start()
        assert entered.wait(3), "native read never reached the HTTP body"
        if stop_owner == "query":
            query.cancel()
        elif stop_owner == "consumer":
            consumer.set()
        else:
            siblings.set()
        worker.join(1)
        assert not worker.is_alive(), (
            "native read waited for the blocked source instead of its stop"
        )
        assert len(errors) == 1 and isinstance(errors[0], QueryCancelledError)
        assert query.is_set() == (stop_owner == "query")
        assert scope.is_set()
        # A source owns data identity, not the first query that happened to open it.
        # A new query must be able to use this same handle after the old one stopped.
        release.set()
        assert source.read_at(0, 3) == b"abc"
    finally:
        release.set()
        if worker is not None:
            worker.join(3)


@pytest.mark.parametrize("operation", ["list", "head", "pinned", "whole_pinned"])
def test_all_remote_io_waits_observe_the_calling_scope(stalled_http_source, operation):
    remote, uri, entered, release, stall_head = stalled_http_source
    query = QueryCancelToken()
    errors = []
    if operation in {"list", "head"}:
        stall_head.set()

    def read():
        binding = bind_cancel_token(query)
        try:
            if operation == "list":
                next(remote)
            elif operation == "head":
                remote.head(uri)
            elif operation == "whole_pinned":
                remote.get_pinned((uri, 3, '"pinned"', None, None))
            else:
                remote.open_byte_source((uri, 3, '"pinned"', None, None)).read_at(0, 3)
        except BaseException as error:
            errors.append(error)
        finally:
            reset_cancel_token(binding)

    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    try:
        assert entered.wait(3), "I/O never reached the controlled remote stall"
        query.cancel()
        worker.join(1)
        assert not worker.is_alive(), f"{operation} did not observe query cancellation"
        assert len(errors) == 1 and isinstance(errors[0], QueryCancelledError)
    finally:
        release.set()
        worker.join(3)

    if operation == "head":
        assert remote.head(uri)[1] == 3  # Reusable client does not retain the cancelled scope.


def test_sibling_failure_retires_blocked_io_and_preserves_original_error(stalled_http_source):
    from chowder.arrow._producer.shared import _parallel_source_stream

    remote, uri, entered, release, _stall_head = stalled_http_source
    retired = threading.Event()
    query = QueryCancelToken()

    def source(index):
        if index == 1:
            assert entered.wait(3)
            raise ValueError("original source failure")
        try:
            remote.get_pinned((uri, 3, '"pinned"', None, None))
        finally:
            retired.set()
        yield index

    binding = bind_cancel_token(query)
    stream = _parallel_source_stream([0, 1], source, window=2)
    try:
        with pytest.raises(ValueError, match="original source failure"):
            list(stream)
        assert retired.wait(1), "failed sibling left another source's I/O active"
        assert not query.is_set(), "local source failure must not overwrite query ownership"
    finally:
        release.set()
        stream.close()
        reset_cancel_token(binding)


def test_consumer_close_retires_blocked_io(stalled_http_source):
    from chowder.arrow._producer.shared import _threaded_batch_stream

    remote, uri, entered, release, _stall_head = stalled_http_source
    retired = threading.Event()

    def produce(emit, _stop):
        try:
            emit("first")
            remote.get_pinned((uri, 3, '"pinned"', None, None))
        finally:
            retired.set()

    stream = _threaded_batch_stream(produce)
    try:
        assert next(stream) == "first"
        assert entered.wait(3)
        stream.close()
        assert retired.wait(1), "consumer close left its remote read active"
    finally:
        release.set()
        stream.close()


@pytest.mark.parametrize("custom_parent", [False, True])
def test_native_scope_crosses_pipeline_without_waiting_for_output_drain(
    stalled_http_source, custom_parent
):
    from chowder import _native
    from chowder.pipeline import Pipeline, Stage

    remote, uri, entered, release, _stall_head = stalled_http_source
    retired = threading.Event()
    parent = threading.Event() if custom_parent else QueryCancelToken()
    scope = _SourceStopToken(parent)

    class Read(Stage):
        def run(self, stream):
            for item in stream:
                try:
                    remote.get_pinned((uri, 3, '"pinned"', None, None))
                finally:
                    retired.set()
                yield item

    binding = bind_cancel_token(scope)
    try:
        run = _native.run_pipeline(Pipeline.linear([Read()]), ["first"])
    finally:
        reset_cancel_token(binding)
    try:
        assert entered.wait(3)
        scope.set()
        assert retired.wait(1), "native source stop needed the Python output drain to run"
        assert not parent.is_set()
    finally:
        release.set()
        run.close()
