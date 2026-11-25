"""Baseline for native CSV header handling and object-store streaming I/O."""

import csv
import http.server
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial
from pathlib import Path

import chowder
import pyarrow as pa
import pytest

from tests.engine._s3_requests import S3Response


@pytest.mark.parametrize("remote", [False, True], ids=["local", "s3"])
@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        pytest.param(b"b,a\n20,10\n", [{"a": 20, "b": 10}], id="reordered"),
        pytest.param(b"a,c\n10,30\n", [{"a": 10, "b": 30}], id="missing-name-same-width"),
        pytest.param(b"a\n10\n", None, id="missing-field"),
        pytest.param(b"", [], id="empty"),
        pytest.param(b"\n\r\n", [], id="blank"),
        pytest.param(b"a,b\n", [], id="header-only"),
    ],
)
def test_saved_csv_header_baseline(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    remote: bool,
    payload: bytes,
    expected: list[dict[str, int]] | None,
) -> None:
    client = request.getfixturevalue("moto_s3")[0] if remote else None

    def write(name: str, data: bytes) -> None:
        if client is None:
            (tmp_path / name).write_bytes(data)
        else:
            client.put_object(Bucket="docs", Key=f"headers/{name}", Body=data)

    write("first.csv", b"a,b\n1,2\n")
    source = "s3://docs/headers/" if remote else f"{tmp_path}/"
    first = {"a": 1, "b": 2}
    with chowder.Engine() as engine:
        relation = engine.sql(f"SELECT a, b FROM read_csv('{source}') ORDER BY a")
        assert relation.to_arrow_table().to_pylist() == [first]
        write("second.csv", payload)
        # Current behavior decodes the new file by position against the saved schema.
        if expected is None:
            with pytest.raises(chowder.SQLExecutionError, match="incorrect number of fields"):
                relation.to_arrow_table()
        else:
            assert relation.to_arrow_table().to_pylist() == [first, *expected]


@pytest.mark.parametrize(
    "header", ["a", "x" * 20000, 'quoted,"\n日本'], ids=["short", "large", "multiline"]
)
def test_native_csv_streams_from_http_without_range_support(tmp_path: Path, header: str) -> None:
    path = tmp_path / "data.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow([header, "b"])
        stream.write("1,2\n" * 65536)
    prefix_size = path.stat().st_size
    with path.open("ab") as stream:
        stream.write(b"3,4\n")

    release_tail = threading.Event()
    requests: list[tuple[int, str | None]] = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        hold_tail = False

        def log_message(self, *_args: object) -> None:
            pass

        def send_response(self, code: int, message: str | None = None) -> None:
            if self.command == "GET":
                requests.append((code, self.headers.get("Range")))
            super().send_response(code, message)

        def copyfile(self, source, outputfile) -> None:
            if not self.hold_tail:
                return super().copyfile(source, outputfile)
            with suppress(BrokenPipeError, ConnectionResetError):
                outputfile.write(source.read(prefix_size))
                outputfile.flush()
                if release_tail.wait(15):
                    super().copyfile(source, outputfile)

    handler = partial(Handler, directory=str(tmp_path))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/{path.name}"
            with chowder.Engine(progress=False) as engine, ThreadPoolExecutor(1) as pool:
                relation = engine.read_csv(url)
                assert relation.schema.names == [header, "b"]
                scan_start = len(requests)
                Handler.hold_tail = True
                # Read the first batch while the server is still withholding EOF.
                # Consume the rest on the same worker after letting the tail through.
                with pa.RecordBatchReader.from_stream(relation) as reader:
                    first = pool.submit(reader.read_next_batch)
                    try:
                        batch = first.result(timeout=10)
                        assert batch.num_rows > 0
                        assert batch.slice(0, 1).to_pylist() == [{header: 1, "b": 2}]
                    finally:
                        release_tail.set()
                    remaining = pool.submit(reader.read_all).result(timeout=10)
                assert batch.num_rows + remaining.num_rows == 65537
                assert remaining.slice(remaining.num_rows - 1, 1).to_pylist() == [
                    {header: 3, "b": 4}
                ]
            assert requests[scan_start:]
            assert all(status == 200 and byte_range is None for status, byte_range in requests)
        finally:
            server.shutdown()
            worker.join()


@pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_LARGE_CSV_S3") != "1",
    reason="set CHOWDER_TEST_LARGE_CSV_S3=1 to seed the paginated Moto directory",
)
def test_large_native_csv_s3_request_baseline(
    moto_s3, s3_responses: list[S3Response], record_testsuite_property
) -> None:
    """Measure one directory with enough files to require paginated S3 LISTs."""
    client, _ = moto_s3
    count = 1024
    padding = "x" * 2048
    for index in range(count):
        client.put_object(
            Bucket="docs", Key=f"csv-io/{index:04}.csv", Body=f"v,payload\n{index},{padding}\n"
        )

    def report(start: int, phase: str) -> None:
        requests = s3_responses[start:]
        gets = [reply for reply in requests if reply.method == "GET"]
        metrics = {
            "lists": sum(reply.method == "LIST" for reply in requests),
            "heads": sum(reply.method == "HEAD" for reply in requests),
            "gets": len(gets),
            "ranged_gets": sum(reply.range_header is not None for reply in gets),
            "objects_read": len({reply.path for reply in gets}),
            "object_bytes": sum(reply.body_bytes for reply in gets),
        }
        print(f"large_csv_{phase}: {metrics}")
        for key, value in metrics.items():
            record_testsuite_property(f"large_csv_{phase}_{key}", value)

    expected = [{"n": count, "total": count * (count - 1) // 2}]
    with chowder.Engine() as engine:
        start = len(s3_responses)
        relation = engine.sql(
            "SELECT COUNT(*) AS n, SUM(v) AS total FROM read_csv('s3://docs/csv-io/')"
        )
        report(start, "bind")
        for attempt in ("first", "repeat"):
            start = len(s3_responses)
            with pa.RecordBatchReader.from_stream(relation) as reader:
                report(start, f"{attempt}_plan")
                start = len(s3_responses)
                assert reader.read_all().to_pylist() == expected
            report(start, f"{attempt}_scan")
