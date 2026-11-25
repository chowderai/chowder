"""Observe object reads from the native readers' Moto S3 fixture."""

from dataclasses import dataclass
from urllib.parse import parse_qs


@dataclass(frozen=True)
class S3Response:
    method: str
    path: str
    body_bytes: int
    query: str
    range_header: str | None


def record_s3_reads(app, responses: list[S3Response]):
    def record_app(environ, start_response):
        method = environ["REQUEST_METHOD"]
        path = environ["PATH_INFO"]
        query = environ["QUERY_STRING"]
        is_listing = (
            method == "GET"
            and path.rstrip("/") == "/docs"
            and parse_qs(query).get("list-type") == ["2"]
        )
        is_object = method in {"GET", "HEAD"} and path.startswith("/docs/")
        if not (is_listing or is_object):
            return app(environ, start_response)

        def record(status, headers, exc_info=None):
            # HEAD advertises object size but has no response body. Count full or
            # ranged response bodies without headers or other transport overhead.
            body_bytes = 0 if method == "HEAD" else int(dict(headers)["Content-Length"])
            responses.append(
                S3Response(
                    "LIST" if is_listing else method,
                    path,
                    body_bytes,
                    query,
                    environ.get("HTTP_RANGE"),
                )
            )
            return start_response(status, headers, exc_info)

        return app(environ, record)

    return record_app
