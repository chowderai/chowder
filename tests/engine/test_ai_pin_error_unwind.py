"""A pinned AI model whose query then errors must surface the real error.

The model lease is now entirely native. Query unwind drops it without calling Python, so it cannot
clobber the exception currently propagating through Python or depend on finalizer timing.

The trigger: an AI function (``embed`` / ``infer``) pins its model AT EXECUTION, then a runtime
``CAST`` failure (a non-numeric string → INT) errors DURING execution, after the pin — so the
pin-lease releases on the failed query's unwind. A runtime cast is used deliberately: it's decoupled
from any one feature's coverage, so the test can't silently go vacuous when an operator later starts
handling what used to error. The lease is built per ``execute()``, so the error MUST be
execution-time (not plan-time) to exercise the release-on-unwind at all.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

from tests.engine._mock_inference import mock_inference


def _corpus() -> pa.Table:
    # id is a NON-numeric string, so CAST(id AS INT) fails at runtime (not plan time).
    return pa.table({"id": pa.array(["a", "b"])})


def _corpus_txt() -> pa.Table:
    # a text column feeds infer (the pin); id feeds the failing CAST.
    return pa.table({"id": pa.array(["a", "b"]), "txt": pa.array(["hello world", "foo bar"])})


def test_pinned_model_survives_a_query_error_with_a_clean_message() -> None:
    import chowder

    # mock_inference() acquires a real native lease against an in-process mock server, so embed('q')
    # genuinely pins, then releases on the failed query's unwind.
    with mock_inference(), chowder.Engine(progress=False) as e:
        t = _corpus()  # noqa: F841 — autocaptured
        # array_agg(embed('q').output) forces embed to RUN (pin) at execution; sum(CAST(id AS INT))
        # then fails the runtime cast DURING execution, after the pin. The lease releases on unwind.
        sql = "SELECT array_agg(embed('q').output) AS e, sum(CAST(id AS INT)) AS n FROM t"
        with pytest.raises(Exception) as excinfo:
            e.sql(sql).to_arrow_table()

    err = excinfo.value
    # The clean, actionable error must survive — not a SystemError clobber from the lease release.
    assert type(err).__name__ != "SystemError", f"pin-lease unwind clobbered the error: {err!r}"
    assert "cast" in str(err).lower(), f"expected the runtime cast error, got: {err!r}"


def test_a_different_pinned_function_also_survives_the_unwind() -> None:
    """Generality check: the fix is at the shared lease-release choke point, not embed-specific. A
    DIFFERENT AI function (``infer``, a different model + lease) pinned when a query errors must
    survive the same way — proving the guard isn't tied to the reported scenario."""
    import chowder

    with mock_inference("hello"), chowder.Engine(progress=False) as e:
        t = _corpus_txt()  # noqa: F841 — autocaptured
        # GROUP BY infer(..., BOOL) pins the Boolean model (a different lease than embed)
        # at execution; sum(CAST(id AS INT)) then fails the runtime cast during execution, after the
        # pin. GROUP BY (not WHERE) keeps every row, so the failure never depends on a truth value.
        sql = (
            "SELECT infer(txt, 'q?', BOOL)['output'] AS b, sum(CAST(id AS INT)) AS n "
            "FROM t GROUP BY infer(txt, 'q?', BOOL)['output']"
        )
        with pytest.raises(Exception) as excinfo:
            e.sql(sql).to_arrow_table()

    err = excinfo.value
    assert type(err).__name__ != "SystemError", f"infer lease unwind clobbered the error: {err!r}"
    assert "cast" in str(err).lower(), f"expected the runtime cast error, got: {err!r}"
