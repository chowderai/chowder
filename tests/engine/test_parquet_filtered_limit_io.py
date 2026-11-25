"""Report native Parquet I/O by phase with pytest -s or --junitxml."""

from dataclasses import asdict, dataclass
from typing import Literal

import chowder
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@dataclass(frozen=True)
class S3Response:
    method: str
    path: str
    body_bytes: int


@pytest.fixture
def s3_responses() -> list[S3Response]:
    return []


@pytest.fixture
def moto_s3_app(moto_s3_app, s3_responses: list[S3Response]):
    def app(environ, start_response):
        method = environ["REQUEST_METHOD"]
        path = environ["PATH_INFO"]
        query = environ["QUERY_STRING"]

        def record(status, headers, exc_info=None):
            is_listing = method == "GET" and path.rstrip("/") == "/docs" and "list-type=2" in query
            is_object = method in {"GET", "HEAD"} and path.startswith("/docs/filtered/")
            if is_listing or is_object:
                # Content-Length is the full or ranged response body size. HEAD advertises
                # the object size but transfers no body. Exclude headers and socket overhead.
                body_bytes = 0 if method == "HEAD" else int(dict(headers)["Content-Length"])
                s3_responses.append(S3Response("LIST" if is_listing else method, path, body_bytes))
            return start_response(status, headers, exc_info)

        return moto_s3_app(environ, record)

    return app


@dataclass(frozen=True)
class S3Cost:
    lists: int
    heads: int
    gets: int
    objects_read: int
    listing_bytes: int
    object_bytes: int


def _report_cost(responses: list[S3Response], label: str, record_property) -> S3Cost:
    # Prefetched reads can still reach Moto after a LIMIT is satisfied. Report counts
    # at the client phase boundaries without fixing an exact request budget in CI.
    listings = [response for response in responses if response.method == "LIST"]
    gets = [response for response in responses if response.method == "GET"]
    cost = S3Cost(
        lists=len(listings),
        heads=sum(response.method == "HEAD" for response in responses),
        gets=len(gets),
        objects_read=len({response.path for response in gets}),
        listing_bytes=sum(response.body_bytes for response in listings),
        object_bytes=sum(response.body_bytes for response in gets),
    )
    print(f"{label}: {cost}")
    for field, count in asdict(cost).items():
        record_property(f"{label}_{field}", count)
    return cost


@pytest.mark.parametrize("mode", ["relation", "view", "prepared"])
@pytest.mark.parametrize("limit", [True, False], ids=["limited", "unlimited"])
def test_filtered_parquet_limit_io(
    moto_s3,
    s3_responses: list[S3Response],
    record_testsuite_property,
    mode: Literal["relation", "view", "prepared"],
    limit: bool,
) -> None:
    client, _ = moto_s3
    matching_files = 20

    def seed(generation: str, value: int) -> list[str]:
        keys = [f"filtered/{generation}-{index:02}.parquet" for index in range(matching_files + 1)]
        for payload_value, group in ((0, keys[:1]), (value, keys[1:])):
            output = pa.BufferOutputStream()
            pq.write_table(
                pa.table({"v": [*range(8191), payload_value]}), output, row_group_size=4096
            )
            payload = output.getvalue().to_pybytes()
            for key in group:
                client.put_object(Bucket="docs", Key=key, Body=payload)
        return keys

    variant = "limited" if limit else "unlimited"

    def report(start: int, phase: str) -> S3Cost:
        label = f"{mode}_{variant}_{phase}"
        return _report_cost(s3_responses[start:], label, record_testsuite_property)

    keys = seed("initial", 100_000)
    query = "SELECT v FROM read_parquet('s3://docs/filtered/') WHERE v >= 100000"
    if limit:
        query += " LIMIT 1"
    expected_rows = 1 if limit else matching_files
    with chowder.Engine() as engine:
        start = len(s3_responses)
        relation = None
        if mode == "relation":
            relation = engine.sql(query)
        elif mode == "view":
            engine.sql(f"CREATE VIEW filtered AS {query}").close()
        else:
            engine.sql(f"PREPARE filtered AS {query}").to_arrow_table()
        binding = report(start, "bind")
        assert binding.lists > 0 and binding.object_bytes > 0

        for attempt, expected in (("first", 100_000), ("repeat", 100_000), ("replaced", 200_000)):
            if attempt == "replaced":
                for key in keys:
                    client.delete_object(Bucket="docs", Key=key)
                seed("replacement", expected)
            start = len(s3_responses)
            result = relation
            if result is None:
                result = engine.sql(
                    "SELECT * FROM filtered" if mode == "view" else "EXECUTE filtered"
                )
            # Opening the lazy Arrow stream completes any replanning. Polling it starts the scan.
            with pa.RecordBatchReader.from_stream(result) as reader:
                report(start, f"{attempt}_plan")
                start = len(s3_responses)
                assert reader.read_all().column("v").to_pylist() == [expected] * expected_rows
            assert report(start, f"{attempt}_scan").object_bytes > 0
