"""Report native S3 discovery requests by phase with pytest -s or --junitxml."""

from urllib.parse import parse_qs

import chowder
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.engine._s3_requests import S3Response


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("selection", ["directory", "bare_prefix", "glob"])
def test_saved_native_discovery_io(
    moto_s3, s3_responses: list[S3Response], record_testsuite_property, kind: str, selection: str
) -> None:
    client, _ = moto_s3

    def put(name: str, value: int) -> None:
        if kind == "csv":
            payload = f"v\n{value}\n".encode()
        elif kind == "json":
            payload = f'{{"v":{value}}}\n'.encode()
        else:
            output = pa.BufferOutputStream()
            pq.write_table(pa.table({"v": [value]}), output)
            payload = output.getvalue().to_pybytes()
        client.put_object(Bucket="docs", Key=f"discovery/{name}.{kind}", Body=payload)

    def report(start: int, phase: str) -> None:
        requests = s3_responses[start:]
        listings = [parse_qs(reply.query) for reply in requests if reply.method == "LIST"]
        heads = [reply.path for reply in requests if reply.method == "HEAD"]
        label = f"{kind}_{selection}_{phase}"
        print(f"{label}: LIST {listings}, HEAD {heads}")
        record_testsuite_property(f"{label}_lists", len(listings))
        record_testsuite_property(f"{label}_heads", len(heads))

    put("a", 1)
    suffix = {"directory": "/", "bare_prefix": "", "glob": f"/*.{kind}"}[selection]
    source = f"s3://docs/discovery{suffix}"
    with chowder.Engine() as engine:
        start = len(s3_responses)
        relation = engine.sql(f"SELECT v FROM read_{kind}('{source}') ORDER BY v")
        report(start, "bind")
        assert any(response.method == "LIST" for response in s3_responses[start:])

        def read(phase: str, expected: list[int]) -> None:
            start = len(s3_responses)
            with pa.RecordBatchReader.from_stream(relation) as reader:
                report(start, f"{phase}_plan")
                start = len(s3_responses)
                assert reader.read_all().column("v").to_pylist() == expected
            report(start, f"{phase}_scan")

        read("first", [1])
        read("repeat", [1])
        put("b", 2)
        read("added", [1, 2])
        client.delete_object(Bucket="docs", Key=f"discovery/a.{kind}")
        read("removed", [2])
