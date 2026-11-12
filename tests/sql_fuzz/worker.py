"""A fuzz worker: one Chowder build answering queries over JSON lines on stdin/stdout.

The regression oracle (``tools/sql_fuzz_regress.py``) runs two of these, each under its own
build's Python, so the same query can be compared across builds in one driver.

Requests, one JSON object per line:
- ``{"op": "dataset", "seed": N}``: build seed N's random tables and the three engines.
- ``{"op": "run", "sql": ..., "ordered": bool, "twin": str | null}``: run the query on this build,
  return its outcome and its single-build oracle verdict (Oracles 1, 2 and the dot/bracket twin).
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.sql_fuzz.engines import Engines, Finding, attempt, classify_all, is_panic
from tests.sql_fuzz.gen import random_tables


def build_info() -> dict[str, object]:
    """Which Chowder build this interpreter runs: its checkout, commit and linked DataFusion."""
    import chowder

    root = Path(chowder.__file__).resolve().parents[2]
    lock = (root / "Cargo.lock").read_text()
    found = re.search(r'name = "datafusion"\nversion = "([^"]+)"', lock)
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    return {"root": str(root), "head": head, "datafusion": found.group(1) if found else None}


def plans(eng: Engines, sql: str) -> tuple[bool, BaseException | None]:
    """Whether this build produces an analyzed logical plan (``Engine.sql`` plans eagerly and
    executes nothing), and the planning panic if planning panicked."""
    _, error = attempt(lambda: eng.chowder.sql(sql))
    return error is None, (error if error is not None and is_panic(error) else None)


def run_reply(eng: Engines, sql: str, ordered: bool, twin: str | None) -> dict[str, object]:
    """One query's outcome on this build and every single-build finding. The bracket twin is
    also answered as a query of its own (``twin_reply``), so the regression oracle compares the
    twin across builds instead of trusting the dot form's verdict for it. Ordinary harness failures
    become HARNESS_ERROR replies;
    KeyboardInterrupt and SystemExit propagate."""
    reply, error = attempt(lambda: _run_reply(eng, sql, ordered, twin))
    if error is None:
        return reply  # type: ignore[no-any-return]
    return harness_reply(f"run_reply: {type(error).__name__}: {error}", panic=is_panic(error))


def harness_reply(message: str, panic: bool = False) -> dict[str, object]:
    """A reply for a query the worker could not answer normally (its own failure, or a panic
    outside the engine calls): a failing finding, never a dead worker."""
    kind = "CRASH" if panic else "HARNESS_ERROR"
    return {
        "ok": False,
        "panic": panic,
        "error": message[:300],
        "rows": [],
        "types": [],
        "names": [],
        "stock_ok": False,
        "stock_error": "",
        "duck_error": "",
        "stock_name_error": False,
        "plan_ok": False,
        "findings": [kind],
        "finding": kind,
        "detail": message[:400],
    }


def _run_reply(eng: Engines, sql: str, ordered: bool, twin: str | None) -> dict[str, object]:
    found = classify_all(eng, sql, ordered, twin)
    mine, stock = eng.run_chowder(sql), eng.last_stock
    duck = eng.run_duck(sql)
    plan_ok, plan_panic = (True, None) if mine.ok else plans(eng, sql)
    if plan_panic is not None and not any(f.kind == "CRASH" for f in found):
        found.insert(0, Finding("CRASH", f"plan panic: {type(plan_panic).__name__}: {plan_panic}"))
    rows = list(mine.rows)
    if not ordered:
        rows.sort(key=repr)
    reply: dict[str, object] = {
        "ok": mine.ok,
        "panic": mine.panic or plan_panic is not None,
        "error": mine.error.splitlines()[0][:300] if mine.error else "",
        "phase": mine.phase,
        "rows": rows,
        "types": list(mine.types),
        "names": list(mine.names),
        "stock_ok": stock.ok,
        "stock_error": stock.error.splitlines()[0][:200] if stock.error else "",
        "duck_error": duck.error.splitlines()[0][:200] if duck.error else "",
        "stock_name_error": stock.field_not_found,
        # Whether the query plans, so a name-resolution failure is visible even where execution
        # fails on both builds (e.g. map literals on DataFusion 54).
        "plan_ok": plan_ok,
        "findings": [f.kind for f in found],
        "finding": found[0].kind if found else None,
        "detail": found[0].detail[:400] if found else "",
    }
    if twin is not None and twin != sql:
        reply["twin_reply"] = run_reply(eng, twin, ordered, None)
    return reply


def serve(lines: Any, out: Any, make_engines: Any = Engines) -> None:
    """Answer JSON-line requests until ``lines`` ends. Failures inside a valid decoded request
    handler — panics, engine
    construction or harness errors — get error replies so serving can continue.
    Malformed JSON, shutdown/write failures and explicit interrupts can terminate serving."""
    eng: Engines | None = None
    for line in lines:
        request = json.loads(line)

        def handle(request: dict[str, Any] = request) -> dict[str, object]:
            nonlocal eng
            if request["op"] == "dataset":
                if eng is not None:
                    eng.close()
                    eng = None
                eng = make_engines(random_tables(random.Random(request["seed"])))
                return {"ok": True}
            if request["op"] == "info":
                return build_info()
            if request["op"] == "run":
                if eng is None:
                    return harness_reply("no dataset: the dataset request failed")
                return run_reply(eng, request["sql"], request["ordered"], request.get("twin"))
            return {"error": f"unknown op {request['op']!r}"}

        reply, error = attempt(handle)
        if error is not None:
            message = f"{request.get('op')}: {type(error).__name__}: {error}"
            reply = harness_reply(message, panic=is_panic(error))
        out.write(json.dumps(reply, default=str) + "\n")
        out.flush()
    if eng is not None:
        eng.close()


def main() -> None:
    serve(sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
