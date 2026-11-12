"""Every Python name the Rust core imports BY STRING must actually resolve.

The Rust core reaches back into Python by name — ``py.import("chowder._cancel")``,
``.getattr("CANCEL_POLL_S")``. Ruff and mypy do not validate these Rust string references.
This test complements registered-callback ABI tests and runtime error propagation.

That combination has already cost a full bench run. Deleting
``chowder.pipeline.execution._queue_base`` left ``src/pdf/parse/decompose.rs`` importing a module
that no longer existed — the test suite at the time stayed green, and the break surfaced only as a
200-PDF
bench that stopped making progress. A rename on the Python side is a compile-clean, lint-clean,
type-clean way to break the engine.

So: assert the bridge resolves. A cheap dynamic check of a static fact.
"""

from __future__ import annotations

import ast
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
NATIVE_STUB = Path(__file__).resolve().parents[1] / "python" / "chowder" / "_native.pyi"
PYTHON_BRIDGE = SRC / "python_bridge" / "callbacks.rs"


def test_media_readahead_has_one_native_authority():
    from chowder._native import _MEDIA_READ_SIZE, _MEDIA_READAHEAD
    from chowder.engine._media_exchange import _DECODER_READAHEAD

    assert _DECODER_READAHEAD == _MEDIA_READAHEAD
    assert _MEDIA_READAHEAD == 20 * _MEDIA_READ_SIZE


def _registered_callbacks() -> list[tuple[str, str]]:
    """The authoritative inventory used by the Rust call sites themselves."""
    from chowder._native import lockstep_snapshot

    return [tuple(pair) for pair in lockstep_snapshot()["python_callbacks"]]


def test_bridge_callbacks_are_registered_and_resolve() -> None:
    """Every catalogued callback resolves, including attrs reached through stored modules.

    This replaced a source regex that could associate only directly chained calls and therefore
    degraded stored-module imports to module-only checks. Rust now uses the constants behind this
    runtime inventory, so the test covers the actual callback ABI without source-pattern guesses.
    """
    callbacks = _registered_callbacks()
    assert len(callbacks) >= 20, "the callback inventory unexpectedly shrank"
    assert {module for module, _ in callbacks} >= {"chowder.pipeline", "chowder.pdf.types"}
    for module, attr in callbacks:
        try:
            mod = importlib.import_module(module)
        except ImportError as exc:  # pragma: no cover - the failure this test exists to catch
            pytest.fail(f"the Rust core imports {module!r} by name, but it does not import: {exc}")
        assert hasattr(mod, attr), (
            f"the Rust core reaches `{module}.{attr}` by name, but it does not exist"
        )


def test_callback_snapshot_covers_the_whole_registry() -> None:
    source = PYTHON_BRIDGE.read_text(encoding="utf-8")
    declared: set[tuple[str, str]] = set()
    for module_match in re.finditer(r"pub\(crate\) mod \w+ \{(?P<body>.*?)\n\}", source, re.DOTALL):
        constants = dict(
            re.findall(r'pub\(crate\) const (\w+): &str = "([^"]+)";', module_match["body"])
        )
        module = constants.pop("MODULE")
        declared.update((module, attr) for attr in constants.values())
    assert set(_registered_callbacks()) == declared


def test_chowder_callback_literals_live_only_in_the_registry() -> None:
    """New call sites must extend `python_bridge/callbacks.rs`, not scatter ABI strings."""
    offenders: list[str] = []
    for rs in sorted(SRC.rglob("*.rs")):
        if rs == PYTHON_BRIDGE:
            continue
        source = rs.read_text(encoding="utf-8")
        for match in re.finditer(r'import\s*\(\s*"chowder\.', source):
            line_no = source.count("\n", 0, match.start()) + 1
            offenders.append(f"{rs.relative_to(SRC)}:{line_no}")
    assert not offenders, (
        f"centralize these Python imports in python_bridge/callbacks.rs: {offenders}"
    )


def test_explicit_native_stubs_match_runtime(tmp_path: Path) -> None:
    """Validate exports, class members, and signatures rather than top-level names alone."""
    env = os.environ.copy()
    env["MYPY_CACHE_DIR"] = str(tmp_path / "mypy-cache")
    checked = subprocess.run(
        [sys.executable, "-m", "mypy.stubtest", "chowder._native"],
        cwd=NATIVE_STUB.parents[2],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr


def test_architectural_native_interfaces_are_explicitly_typed() -> None:
    """The session/provider/stage boundary must never fall through module `Any`."""
    tree = ast.parse(NATIVE_STUB.read_text(encoding="utf-8"))
    declared = {
        node.name for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }
    important = {
        "AiServingRuntime",
        "BatchProgress",
        "boolean_batch",
        "infer_batch",
        "embed_batch",
        "ChowderSession",
        "PyGenProvider",
        "ScanHints",
        "RemoteSource",
        "QuotaFlusher",
        "TextLineScan",
        "ImageFileScan",
        "CacheReplayPass",
        "ParseUnitFeed",
        "DrivePipeline",
        "SkeletonBatches",
        "PageTextSession",
        "_NativeFlightServer",
        "_NativeMediaExchange",
    }
    assert important <= declared


def test_every_blocking_channel_send_releases_the_gil() -> None:
    """`send_cancelable` blocks on a full channel — call sites in pipeline_rt.rs must detach first.

    The sibling of the name-resolution rule above, and just as invisible: nothing in Rust's type
    system says "this function parks the thread, so don't hold the GIL across it." Holding it
    deadlocks the run outright — the consumer that would drain the channel needs the GIL to run at
    all. `tests/pipeline/test_native_stages.py` provides a runtime deadlock probe; this static
    heuristic checks
    nearby detach text for recognized call sites, not semantic scope enclosure.
    """
    lines = (SRC / "pipeline_rt.rs").read_text(encoding="utf-8").splitlines()
    # Skip the definition itself and doc-comment mentions; check real call sites.
    calls = [
        (i, line.strip())
        for i, line in enumerate(lines)
        if "send_cancelable(" in line
        and not line.lstrip().startswith(("///", "//", "fn "))
        and "fn send_cancelable" not in line
    ]
    assert calls, "expected send_cancelable call sites in pipeline_rt.rs"
    # Accept detach text on this line or within the preceding six lines. This
    # proximity heuristic matches send_eos’s loop shape but does not prove enclosure.
    undetached = [
        call
        for i, call in calls
        if "py.detach" not in call and "py.detach" not in "\n".join(lines[max(0, i - 6) : i])
    ]
    assert not undetached, (
        "these `send_cancelable` calls block while holding the GIL — wrap each in "
        f"`py.detach(...)`, or hoist it into an enclosing detach: {undetached}"
    )


# Pin values still declared independently across FFI. Prefer passing a single
# authority where practical; compilation cannot detect two self-consistent but
# divergent registries, predicates or tuning constants.


def test_native_tvf_kinds_and_names_match_python() -> None:
    """Rust's ``NATIVE_TVFS`` ↔ ``NATIVE_KINDS`` + ``READ_FN_BY_KIND``.

    Rust's list decides which kinds bypass the Python producer registry for a native provider
    (including ListingTable, text and MCAP implementations); Python's decides which get an object
    store registered for their remote reads
    (``Engine._register_native_source_stores``). A kind in one and not the other is a native reader
    with no credentials, or a store registered for a reader that never uses it."""
    from chowder._native import lockstep_snapshot
    from chowder.arrow._source_kinds import NATIVE_KINDS, READ_FN_BY_KIND

    snap = lockstep_snapshot()
    assert set(snap["native_tvf_kinds"]) == set(NATIVE_KINDS)
    # The SQL name each registers under must be the one spelling Python owns.
    assert set(snap["native_tvf_names"]) == {READ_FN_BY_KIND[k] for k in NATIVE_KINDS}


def test_dynamic_budget_warmup_covers_one_explode_chunk() -> None:
    """Rust's ``CHOWDER_DYN_WARMUP_ROWS`` default ≥ Python's ``EXPLODE_CHUNK_PAGES``.

    A paced claim is ONE chunk, so a warmup below the chunk size means the FIRST claim is
    under-funded and the explode's anti-starvation valve enters the hot path — costing
    ``_PACED_PATIENCE_S`` (0.5 s) of dead wait for an underfunded claim under
    ``WHERE infer(..., BOOL).output LIMIT k``.
    Measured, and previously enforced only by two comments pointing at each other, so raising either
    constant alone was a silent throughput regression."""
    from chowder._native import lockstep_snapshot
    from chowder.pdf.stages.decompose import EXPLODE_CHUNK_PAGES

    warmup = lockstep_snapshot()["dyn_warmup_rows_default"]
    assert warmup >= EXPLODE_CHUNK_PAGES, (
        f"the dynamic-budget warmup ({warmup}) must fund at least one explode chunk "
        f"({EXPLODE_CHUNK_PAGES}), or the anti-starvation valve fires on every query"
    )


def test_udf_counter_schema_matches_python_decoder() -> None:
    """Rust's untyped counter vector must match Python's exact version and arity.

    The Rust snapshot first builds a fixed-size array at this arity, so adding or removing a field
    also fails compilation until the Rust constant changes. This lockstep assertion then forces the
    Python decoder to change in the same revision.
    """
    from chowder._native import lockstep_snapshot
    from chowder._progress._native import _NATIVE_COUNTER_ARITY, _NATIVE_COUNTER_SCHEMA

    snap = lockstep_snapshot()
    assert snap["udf_counter_schema_version"] == _NATIVE_COUNTER_SCHEMA
    assert snap["udf_counter_arity"] == _NATIVE_COUNTER_ARITY


def test_source_counter_schema_matches_python_decoder() -> None:
    """Rust's source tuple and termination key must match Python's exact decoder contract."""
    from chowder._native import lockstep_snapshot
    from chowder._progress._native import (
        _NATIVE_SOURCE_COUNTER_ARITY,
        _NATIVE_SOURCE_COUNTER_SCHEMA,
        _PHASE_TERMINATION_KEY,
    )

    snap = lockstep_snapshot()
    assert snap["source_counter_schema_version"] == _NATIVE_SOURCE_COUNTER_SCHEMA
    assert snap["source_counter_arity"] == _NATIVE_SOURCE_COUNTER_ARITY
    assert snap["source_phase_termination_prefix"] == _PHASE_TERMINATION_KEY
