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


@pytest.mark.parametrize("kind", ["csv", "json", "parquet"])
@pytest.mark.parametrize("selection", ["literal", "directory", "glob"])
def test_shared_discovery_per_planning_phase(
    moto_s3, s3_responses: list[S3Response], kind, selection
):
    """Two references share discovery, but a later execution must discover again."""
    client, _ = moto_s3
    key = f"shared/data.{kind}"

    def write(value: int) -> None:
        if kind == "parquet":
            output = pa.BufferOutputStream()
            pq.write_table(pa.table({"v": [value]}), output)
            body = output.getvalue().to_pybytes()
        elif kind == "json":
            body = f'{{"v":{value}}}\n'.encode()
        else:
            body = f"v\n{value}\n".encode()
        client.put_object(Bucket="docs", Key=key, Body=body)

    write(1)
    source = {"literal": key, "directory": "shared/", "glob": f"shared/*.{kind}"}[selection]
    sql = f"SELECT v FROM read_{kind}('s3://docs/{source}')"
    with chowder.Engine() as engine:
        s3_responses.clear()
        relation = engine.sql(f"{sql} UNION ALL {sql}")
        for value in (1, 2):
            if value == 2:
                write(value)
                s3_responses.clear()
            assert relation.to_arrow_table().column("v").to_pylist() == [value, value]
            discovery = [r.method for r in s3_responses if r.method in {"LIST", "HEAD"}]
            pinned = selection == "literal" and kind == "parquet"
            phases = 2 if value == 1 and not pinned else 1
            assert discovery == (["HEAD"] if selection == "literal" else ["LIST"]) * phases


def test_discovery_keeps_filters_and_globs_distinct(moto_s3, s3_responses: list[S3Response]):
    """Selectors can have the same store and prefix but different matching sets."""
    client, _ = moto_s3
    for name, body in [("a.csv", b"v\n1\n"), ("b.csv", b"v\n2\n"), ("a.json", b'{"v":3}\n')]:
        client.put_object(Bucket="docs", Key=f"shared/{name}", Body=body)

    with chowder.Engine() as engine:
        sql = """
            SELECT v FROM read_csv('s3://docs/shared/')
            UNION ALL SELECT v FROM read_json('s3://docs/shared/')
            UNION ALL SELECT v FROM read_csv('s3://docs/shared/a*.csv')
            UNION ALL SELECT v FROM read_csv('s3://docs/shared/b*.csv')
            ORDER BY v
        """
        s3_responses.clear()
        assert engine.sql(sql).to_arrow_table().column("v").to_pylist() == [1, 1, 2, 2, 3]
        assert sum(r.method == "LIST" for r in s3_responses) == 8
