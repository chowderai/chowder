"""External range gate for the decoder GIL test; never used by production."""

import contextlib
import http.server
import json
import select
import sys
import time
from pathlib import Path


def main():
    data = Path(sys.argv[1]).read_bytes()
    events = Path(sys.argv[2])
    first = True

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", '"fixed"')
            self.end_headers()

        def do_GET(self):
            nonlocal first
            start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            with events.open("a") as log:
                log.write(json.dumps({"at": time.monotonic_ns(), "start": start}) + "\n")
            if first:
                first = False
                print("held", flush=True)
                ready, _, _ = select.select([sys.stdin], [], [], 5)
                if not ready or sys.stdin.buffer.read(1) != b"x":
                    return
                # Let the caller enter its GIL-holding C call before releasing
                # the first response. The independent process cannot be stalled
                # by a decoder accidentally retaining the caller's GIL.
                time.sleep(0.15)
            self.send_response(206)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("ETag", '"fixed"')
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(data[start : end + 1])

    # A paused, partially consumed response must not prevent a decoder seek from
    # opening another range. The production cursor intentionally retains response
    # continuations; serial serving would test socket backpressure, not the GIL.
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/source", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
