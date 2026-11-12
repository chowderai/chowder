"""End-to-end integration tests for the ``tokenize`` / ``tokens`` SQL UDFs. These drive the real
built ``chowder._native`` extension (HuggingFace's ``tokenizers`` Rust crate), so they require a
current native build, installed via a wheel or ``maturin develop``.

Both are model-free (no llama-server) and non-AI (cheap, run-first conjuncts), so a plain
``chowder.Engine()`` suffices. To stay offline + deterministic, the tests write a tiny hand-built
``tokenizer.json`` (a whitespace WordLevel tokenizer) and pass its PATH as the 2nd arg — exercising
the same load → encode → Arrow path as the default ``Qwen/Qwen3.5-0.8B`` HF fetch, without the
network. The Qwen default is covered by
``test_default_tokenizer_fetches_from_release_catalog`` (network-gated).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import chowder
import pytest
from chowder._progress._native import decode_counts

# A minimal whitespace WordLevel tokenizer: splits on whitespace, one id per known word. Tiny and
# deterministic, so the tests assert exact token strings + counts with no model download.
TINY_TOKENIZER = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [],
    "normalizer": None,
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": None,
    "decoder": None,
    "model": {
        "type": "WordLevel",
        "vocab": {"hello": 0, "world": 1, "a": 2, "b": 3, "c": 4, "[UNK]": 5},
        "unk_token": "[UNK]",
    },
}


def _tokenizer_path(tmp_path) -> str:
    path = tmp_path / "tiny_tokenizer.json"
    path.write_text(json.dumps(TINY_TOKENIZER))
    return str(path)


def test_tokenize_returns_token_strings(tmp_path) -> None:
    """``tokenize(text, path)`` → ``list<utf8>`` of the surface token strings."""
    p = _tokenizer_path(tmp_path)
    with chowder.Engine(progress=False) as engine:
        toks = (
            engine.sql(f"SELECT tokenize('a b c', '{p}') AS toks")
            .to_arrow_table()
            .column("toks")
            .to_pylist()
        )
    assert toks == [["a", "b", "c"]]


def test_tokens_returns_count(tmp_path) -> None:
    """``tokens(text, path)`` → the integer token count (without a token-string list output)."""
    p = _tokenizer_path(tmp_path)
    with chowder.Engine(progress=False) as engine:
        n = (
            engine.sql(f"SELECT tokens('hello world', '{p}') AS n")
            .to_arrow_table()
            .column("n")
            .to_pylist()
        )
    assert n == [2]


def test_null_row_yields_null(tmp_path) -> None:
    """A null text row → null count and null token list (not an error, not an empty list)."""
    p = _tokenizer_path(tmp_path)
    with chowder.Engine(progress=False) as engine:
        tbl = engine.sql(
            f"SELECT tokens(col, '{p}') AS n, tokenize(col, '{p}') AS toks "
            f"FROM (VALUES ('hello world'), (CAST(NULL AS VARCHAR)), ('a')) AS v(col)"
        ).to_arrow_table()
    assert tbl.column("n").to_pylist() == [2, None, 1]
    assert tbl.column("toks").to_pylist() == [["hello", "world"], None, ["a"]]


def test_token_udfs_report_exact_tokens_without_retokenizing(tmp_path) -> None:
    p = _tokenizer_path(tmp_path)
    with chowder.Engine(progress="json") as engine:
        result = engine.sql(
            f"SELECT tokens(col, '{p}') AS n, tokenize(col, '{p}') AS toks "
            "FROM (VALUES ('hello world'), (CAST(NULL AS VARCHAR)), ('a')) AS v(col)"
        )
        execution = result._pending_execution
        assert execution is not None
        result.to_arrow_table()
        snapshot = execution.udf_progress_snapshot()

    by_kind = {
        kind: [decode_counts(value) for label, value in snapshot.items() if label.startswith(kind)]
        for kind in ("tokens(", "tokenize(")
    }
    for counters in by_kind.values():
        assert counters
        assert sum(item.tokens for item in counters) == 3, snapshot
        assert sum(item.token_observations for item in counters) == 2


@pytest.mark.parametrize(
    ("expression", "kind"),
    [
        ("tokens(content, '{path}')", "tokens("),
        ("tokenize(content, '{path}')", "tokenize("),
    ],
)
def test_token_progress_uses_exact_memtable_input_rows(tmp_path, expression, kind) -> None:
    """An in-scope Arrow table is a re-scannable MemTable with exact statistics. The completed
    physical plan must carry that authoritative cardinality to both token UDFs; a batch size is not
    a substitute (and used to leave these phases permanently denominator-less)."""
    import pyarrow as pa

    path = _tokenizer_path(tmp_path)
    corpus = pa.table({"content": ["hello", "hello world", "a b c", "world"]})
    with chowder.Engine(progress="json") as engine:
        result = engine.sql(f"SELECT {expression.format(path=path)} AS value FROM corpus")
        execution = result._pending_execution
        assert execution is not None
        result.to_arrow_table()
        snapshot = execution.udf_progress_snapshot()

    counters = [decode_counts(value) for label, value in snapshot.items() if label.startswith(kind)]
    assert len(counters) == 1, snapshot
    assert counters[0].rows == corpus.num_rows
    assert counters[0].total_rows == corpus.num_rows


@pytest.mark.parametrize(
    "expression",
    [
        "CASE WHEN i < 2 THEN tokens(content, '{path}') END",
        "i < 2 AND tokens(content, '{path}') > 0",
        "i >= 2 OR tokens(content, '{path}') > 0",
    ],
)
def test_token_progress_fails_closed_under_conditional_evaluation(tmp_path, expression) -> None:
    """CASE branches and the RHS of AND/OR can receive a DataFusion-filtered sub-batch. Exact
    operator input statistics are therefore not an exact tokenization denominator."""
    import pyarrow as pa

    path = _tokenizer_path(tmp_path)
    corpus = pa.table({"i": range(10), "content": ["hello world"] * 10})
    with chowder.Engine(progress="json") as engine:
        engine._session.register_memtable("conditional_corpus", corpus)
        result = engine.sql(
            f"SELECT {expression.format(path=path)} AS value FROM conditional_corpus"
        )
        execution = result._pending_execution
        assert execution is not None
        result.to_arrow_table()
        snapshot = execution.udf_progress_snapshot()

    counters = [
        decode_counts(value) for label, value in snapshot.items() if label.startswith("tokens(")
    ]
    assert len(counters) == 1, snapshot
    assert 0 < counters[0].rows <= corpus.num_rows
    assert counters[0].total_rows is None


def test_token_progress_counts_only_raw_input_aggregate_stages(tmp_path, monkeypatch) -> None:
    """A Final aggregate retains the raw tokens() argument for accumulator-state metadata but
    evaluates it only in the Partial stage. The metadata copy must not poison the exact total."""
    import pyarrow as pa

    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")
    monkeypatch.setenv("CHOWDER_MIN_PARTITION_ROWS", "1")
    path = _tokenizer_path(tmp_path)
    corpus = pa.table({"content": ["hello world"] * 20})
    with chowder.Engine(progress="json") as engine:
        engine._session.register_memtable("aggregate_corpus", corpus)
        result = engine.sql(f"SELECT SUM(tokens(content, '{path}')) AS total FROM aggregate_corpus")
        assert "AggregateExec: mode=Final" in result.explain()
        execution = result._pending_execution
        assert execution is not None
        result.to_arrow_table()
        snapshot = execution.udf_progress_snapshot()

    counters = [
        decode_counts(value) for label, value in snapshot.items() if label.startswith("tokens(")
    ]
    assert len(counters) == 1, snapshot
    assert counters[0].rows == corpus.num_rows
    assert counters[0].total_rows == corpus.num_rows


def test_tokens_grouping_uses_exact_pre_aggregate_input_rows(tmp_path, capsys) -> None:
    """The denominator belongs to the rows tokenized, not the two-row GROUP BY result. This is the
    notebook shape that exposed the regression."""
    import pyarrow as pa

    path = _tokenizer_path(tmp_path)
    corpus = pa.table({"content": ["hello", "hello world", "a b c", "world"]})
    with chowder.Engine(progress="json") as engine:
        result = engine.sql(
            f"SELECT tokens(content, '{path}') > 1 AS long, count(*) AS rows "
            "FROM corpus GROUP BY ALL"
        )
        execution = result._pending_execution
        assert execution is not None
        table = result.to_arrow_table()
        snapshot = execution.udf_progress_snapshot()

    assert table.num_rows == 2
    counters = [
        decode_counts(value) for label, value in snapshot.items() if label.startswith("tokens(")
    ]
    assert len(counters) == 1, snapshot
    assert counters[0].rows == corpus.num_rows
    assert counters[0].total_rows == corpus.num_rows
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    token_events = [event for event in events if event["kind"] == "tokens"]
    assert token_events and all(event["total"] == corpus.num_rows for event in token_events)


def test_token_progress_keeps_streaming_input_total_unknown(tmp_path) -> None:
    """A PyGen stream exposes no exact row statistics. Chowder must keep it as a count-up even
    when this particular generator happens to yield a known number of rows in the test."""
    import pyarrow as pa
    from chowder._native import PyGenProvider

    path = _tokenizer_path(tmp_path)
    corpus = pa.table({"content": ["hello", "hello world", "a b c", "world"]})

    def factory(hints):
        yield from corpus.to_batches()

    with chowder.Engine(progress="json") as engine:
        engine._session.register_table("streaming_corpus", PyGenProvider(corpus.schema, factory))
        result = engine.sql(f"SELECT tokens(content, '{path}') FROM streaming_corpus")
        execution = result._pending_execution
        assert execution is not None
        result.to_arrow_table()
        snapshot = execution.udf_progress_snapshot()

    counters = [
        decode_counts(value) for label, value in snapshot.items() if label.startswith("tokens(")
    ]
    assert len(counters) == 1, snapshot
    assert counters[0].rows == corpus.num_rows
    assert counters[0].total_rows is None


@pytest.mark.parametrize(("limit", "expected_total"), [("", 4), (" LIMIT 1", None)])
def test_token_filter_fails_closed_when_datafusion_fuses_a_binding_fetch(
    tmp_path, limit, expected_total
) -> None:
    """A stock FilterExec can own a pushed fetch. Its exact child count is not the number of rows
    whose predicate will actually run when that fetch binds, so only a non-binding filter gets a
    denominator."""
    import pyarrow as pa

    path = _tokenizer_path(tmp_path)
    table = pa.table({"content": ["hello", "hello world", "a b c", "world"]})
    with chowder.Engine(progress="json") as engine:
        engine._session.register_memtable("filter_corpus", table)
        result = engine.sql(
            f"SELECT content FROM filter_corpus WHERE tokens(content, '{path}') > 0{limit}"
        )
        execution = result._pending_execution
        assert execution is not None
        result.to_arrow_table()
        snapshot = execution.udf_progress_snapshot()

    counters = [
        decode_counts(value) for label, value in snapshot.items() if label.startswith("tokens(")
    ]
    assert len(counters) == 1, snapshot
    assert counters[0].total_rows == expected_total


def test_token_progress_fails_closed_below_a_binding_multi_input_limit(tmp_path) -> None:
    """A LIMIT above UNION may consume only one child. Even though each MemTable and pushed child
    fetch is exact in isolation, their shared token phase has no exact whole-execution total."""
    import pyarrow as pa

    path = _tokenizer_path(tmp_path)
    left = pa.table({"content": ["hello", "world"]})
    right = pa.table({"content": ["a", "b"]})
    with chowder.Engine(progress="json") as engine:
        engine._session.register_memtable("left_corpus", left)
        engine._session.register_memtable("right_corpus", right)
        result = engine.sql(
            f"SELECT tokens(content, '{path}') AS n FROM left_corpus "
            f"UNION ALL SELECT tokens(content, '{path}') AS n FROM right_corpus LIMIT 1"
        )
        execution = result._pending_execution
        assert execution is not None
        result.to_arrow_table()
        snapshot = execution.udf_progress_snapshot()

    counters = [
        decode_counts(value) for label, value in snapshot.items() if label.startswith("tokens(")
    ]
    assert len(counters) == 1, snapshot
    assert counters[0].total_rows is None


def test_concurrent_token_queries_keep_exact_totals_execution_scoped(tmp_path) -> None:
    """Two executions using the same tokenizer progress key must retain their own physical-plan
    denominator; a session-global declaration would race and make one bar inherit the other size."""
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow as pa

    path = _tokenizer_path(tmp_path)
    small = pa.table({"content": ["hello"] * 3})
    large = pa.table({"content": ["world"] * 7})
    with chowder.Engine(progress="json") as engine:
        engine._session.register_memtable("small_corpus", small)
        engine._session.register_memtable("large_corpus", large)
        small_result = engine.sql(f"SELECT tokens(content, '{path}') FROM small_corpus")
        large_result = engine.sql(f"SELECT tokens(content, '{path}') FROM large_corpus")
        small_execution = small_result._pending_execution
        large_execution = large_result._pending_execution
        assert small_execution is not None and large_execution is not None
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda result: result.to_arrow_table(), [small_result, large_result]))
        snapshots = [
            small_execution.udf_progress_snapshot(),
            large_execution.udf_progress_snapshot(),
        ]

    totals = []
    for snapshot in snapshots:
        counters = [
            decode_counts(value) for label, value in snapshot.items() if label.startswith("tokens(")
        ]
        assert len(counters) == 1, snapshot
        totals.append(counters[0].total_rows)
    assert totals == [3, 7]


@pytest.mark.parametrize(("limit", "expected_total"), [("", 4), (" LIMIT 1", None)])
def test_token_progress_accounts_for_ai_filter_execution_grain(
    tmp_path, monkeypatch, limit, expected_total
) -> None:
    """The AI optimizer owns cheap token predicates after rewriting the stock FilterExec. An
    unbounded filter still consumes every exact MemTable row; a fused binding LIMIT makes the raw
    number of batches pulled data-dependent and must fail closed to a count-up. Force a
    multipartition MemTable so this also proves OrderedCoalesceExec preserves whole-input stats."""
    import pyarrow as pa
    from _mock_inference import mock_inference

    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "4")
    monkeypatch.setenv("CHOWDER_MIN_PARTITION_ROWS", "1")
    path = _tokenizer_path(tmp_path)
    table = pa.table({"content": ["firm one", "firm two", "firm three", "firm four"]})
    with mock_inference(keyword="firm"), chowder.Engine(progress="json") as engine:
        engine._session.register_memtable("corpus", table)
        result = engine.sql(
            f"SELECT content FROM corpus WHERE tokens(content, '{path}') > 0 "
            f"AND infer(content, 'firm?', BOOL)['output']{limit}"
        )
        assert "OrderedCoalesceExec" in result.explain()
        execution = result._pending_execution
        assert execution is not None
        result.to_arrow_table()
        snapshot = execution.udf_progress_snapshot()

    counters = [
        decode_counts(value) for label, value in snapshot.items() if label.startswith("tokens(")
    ]
    assert len(counters) == 1, snapshot
    assert counters[0].total_rows == expected_total


def test_token_progress_fails_closed_for_later_ai_filter_cheap_conjunct(
    tmp_path, monkeypatch
) -> None:
    """AiFilterExec filters between cheap conjuncts. A tokenizer after another cheap predicate
    runs on survivors, so the raw input's exact cardinality must not become its denominator."""
    import pyarrow as pa
    from _mock_inference import mock_inference

    # Keep this single-partition so an unknown OrderedCoalesce statistic cannot mask the conjunct
    # ordering contract this test isolates.
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "1")
    path = _tokenizer_path(tmp_path)
    table = pa.table({"i": range(10), "content": [f"firm {i}" for i in range(10)]})
    with mock_inference(keyword="firm"), chowder.Engine(progress="json") as engine:
        engine._session.register_memtable("later_cheap_corpus", table)
        result = engine.sql(
            f"SELECT content FROM later_cheap_corpus WHERE i < 2 "
            f"AND tokens(content, '{path}') > 0 "
            "AND infer(content, 'firm?', BOOL)['output']"
        )
        execution = result._pending_execution
        assert execution is not None
        result.to_arrow_table()
        snapshot = execution.udf_progress_snapshot()

    counters = [
        decode_counts(value) for label, value in snapshot.items() if label.startswith("tokens(")
    ]
    assert len(counters) == 1, snapshot
    assert counters[0].rows == 2
    assert counters[0].total_rows is None


def test_length_filter_is_the_primary_use_case(tmp_path) -> None:
    """The headline query: filter a corpus by token length. ``WHERE tokens(col) < 3`` keeps only
    the short rows — the cheap, run-first token gate (non-AI, so it runs BEFORE any infer)."""
    p = _tokenizer_path(tmp_path)
    with chowder.Engine(progress=False) as engine:
        tbl = engine.sql(
            f"SELECT col, tokens(col, '{p}') AS num_tokens "
            f"FROM (VALUES ('a'), ('a b c'), ('hello world')) AS v(col) "
            f"WHERE tokens(col, '{p}') < 3"
        ).to_arrow_table()
    rows = dict(
        zip(tbl.column("col").to_pylist(), tbl.column("num_tokens").to_pylist(), strict=True)
    )
    assert rows == {"a": 1, "hello world": 2}


def test_array_length_of_tokenize_equals_tokens(tmp_path) -> None:
    """``array_length(tokenize(x))`` and ``tokens(x)`` agree — ``tokens`` is the efficient twin."""
    p = _tokenizer_path(tmp_path)
    with chowder.Engine(progress=False) as engine:
        tbl = engine.sql(
            f"SELECT array_length(tokenize('a b c hello', '{p}')) AS via_array, "
            f"tokens('a b c hello', '{p}') AS via_count"
        ).to_arrow_table()
    assert tbl.column("via_array")[0].as_py() == tbl.column("via_count")[0].as_py() == 4


def test_parallel_path_preserves_order(tmp_path) -> None:
    """A batch over the 64 KiB threshold takes the PARALLEL encode branch (``into_par_iter``). The
    indexed collect must keep row order, so every row's count matches ITS content — a mis-ordered
    collect would attach a count to the wrong row. (Tiny literal-arg tests only hit the serial path,
    so this is the only coverage of the rayon branch.)"""
    import pyarrow as pa
    from chowder._native import PyGenProvider

    p = _tokenizer_path(tmp_path)
    n = 10_000  # ~11 bytes/row → the scan batch exceeds the 64 KiB PARALLEL_MIN_BYTES gate
    contents = ["hello world" if i % 2 == 0 else "a b c a b c" for i in range(n)]
    table = pa.table({"idx": pa.array(range(n), pa.int64()), "content": pa.array(contents)})

    def factory(hints):
        columns = hints.columns
        for b in table.to_batches():
            yield b if columns is None else b.select(columns)

    with chowder.Engine(progress=False) as engine:
        engine._session.register_table("corpus", PyGenProvider(table.schema, factory))
        out = engine.sql(
            f"SELECT idx, content, tokens(content, '{p}') AS n FROM corpus ORDER BY idx"
        ).to_arrow_table()

    assert out.column("idx").to_pylist() == list(range(n))
    pairs = zip(out.column("content").to_pylist(), out.column("n").to_pylist(), strict=True)
    assert all(n == (2 if c == "hello world" else 6) for c, n in pairs)


def test_path_must_be_a_constant_not_a_column(tmp_path) -> None:
    """The tokenizer path is a constant literal — a column reference is a clear error."""
    p = _tokenizer_path(tmp_path)
    with (
        chowder.Engine(progress=False) as engine,
        pytest.raises(Exception, match="constant string literal, not a column"),
    ):
        engine.sql(f"SELECT tokens(col, col) FROM (VALUES ('{p}')) AS v(col)").to_arrow_table()


def test_default_tokenizer_selects_its_role_through_the_python_bridge(tmp_path) -> None:
    """The managed target also contains a license, so the Rust bridge must select its tokenizer.

    Run in a fresh process: the Rust tokenizer cache is process-global, and a warm default would
    otherwise let this test pass without exercising the Python resolver at all.
    """

    tokenizer = _tokenizer_path(tmp_path)
    program = textwrap.dedent(
        """
        import sys

        import chowder
        from chowder.runtime import release_catalog

        calls = []

        def resolve(target_id, **kwargs):
            calls.append((target_id, kwargs))
            return sys.argv[1]

        release_catalog.resolve_release_file = resolve
        with chowder.Engine(progress=False) as engine:
            result = engine.sql("SELECT tokens('hello world') AS n").to_arrow_table()

        assert result.column("n").to_pylist() == [2]
        assert calls == [("tokenizer.default", {"role": "tokenizer"})], calls
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", program, tokenizer],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_TOKENIZER") != "1",
    reason="set CHOWDER_TEST_TOKENIZER=1 to fetch the default from the release artifact source",
)
def test_default_tokenizer_fetches_from_release_catalog() -> None:
    """With no path arg, the default tokenizer resolves from the release catalog and shared
    artifact source. Network-gated. Its count is stable across calls, checking deterministic
    output."""
    with chowder.Engine(progress=False) as engine:
        n1 = engine.sql("SELECT tokens('The quick brown fox jumps') AS n").to_arrow_table()
        n2 = engine.sql("SELECT tokens('The quick brown fox jumps') AS n").to_arrow_table()
    c1, c2 = n1.column("n")[0].as_py(), n2.column("n")[0].as_py()
    assert c1 >= 5 and c1 == c2


# Guard DataFusion denominator assumptions against upgrades: whenever a total
# is declared, it must equal actual tokenized rows. Exact cases require a total;
# unknown cases require none across conditional evaluation and aggregate shapes.
_SENTINEL_SHAPES: list[tuple[str, str, str, bool]] = [
    # (name, sql, expectation: exact | unknown, needs_ai)
    ("projection", "SELECT tokens(content, '{p}') FROM sentinel_corpus", "exact", False),
    (
        "nested argument",
        "SELECT tokens(upper(content), '{p}') FROM sentinel_corpus",
        "exact",
        False,
    ),
    (
        "two occurrences summed",
        "SELECT tokens(content, '{p}') + tokens(upper(content), '{p}') FROM sentinel_corpus",
        "exact",
        False,
    ),
    (
        "common subexpression",
        "SELECT tokens(content, '{p}') AS a, tokens(content, '{p}') AS b FROM sentinel_corpus",
        "exact",
        False,
    ),
    ("filter", "SELECT i FROM sentinel_corpus WHERE tokens(content, '{p}') > 0", "exact", False),
    (
        "filter with non-binding limit",
        "SELECT i FROM sentinel_corpus WHERE tokens(content, '{p}') > 0 LIMIT 5000",
        "exact",
        False,
    ),
    (
        "filter with binding limit",
        "SELECT i FROM sentinel_corpus WHERE tokens(content, '{p}') > 0 LIMIT 5",
        "unknown",
        False,
    ),
    ("aggregate", "SELECT sum(tokens(content, '{p}')) FROM sentinel_corpus", "exact", False),
    (
        "group by",
        "SELECT tokens(content, '{p}') AS t, count(*) FROM sentinel_corpus GROUP BY t",
        "exact",
        False,
    ),
    ("distinct", "SELECT DISTINCT tokens(content, '{p}') FROM sentinel_corpus", "exact", False),
    (
        # Filter pushdown leaves one occurrence in the FilterExec (exact) and a second in the
        # projection above it, whose input is the filter's inexact survivor count.
        "subquery filtered on the token count",
        "SELECT t FROM (SELECT tokens(content, '{p}') AS t FROM sentinel_corpus) WHERE t > 0",
        "unknown",
        False,
    ),
    (
        "union all",
        "SELECT tokens(content, '{p}') FROM sentinel_corpus "
        "UNION ALL SELECT tokens(content, '{p}') FROM sentinel_other",
        "exact",
        False,
    ),
    (
        "case branch",
        "SELECT CASE WHEN i < 100 THEN tokens(content, '{p}') END FROM sentinel_corpus",
        "unknown",
        False,
    ),
    (
        "coalesce rewritten to case",
        "SELECT coalesce(CASE WHEN i >= 100 THEN i END, tokens(content, '{p}')) "
        "FROM sentinel_corpus",
        "unknown",
        False,
    ),
    (
        "and right operand",
        "SELECT i < 100 AND tokens(content, '{p}') > 0 FROM sentinel_corpus",
        "unknown",
        False,
    ),
    (
        "or right operand",
        "SELECT i >= 100 OR tokens(content, '{p}') > 0 FROM sentinel_corpus",
        "unknown",
        False,
    ),
    (
        "and left operand",
        "SELECT tokens(content, '{p}') > 0 AND i < 100 FROM sentinel_corpus",
        "exact",
        False,
    ),
    (
        "order by key",
        "SELECT i FROM sentinel_corpus ORDER BY tokens(content, '{p}'), i",
        "exact",
        False,
    ),
    (
        "top-k",
        "SELECT tokens(content, '{p}') FROM sentinel_corpus ORDER BY i LIMIT 5",
        "unknown",
        False,
    ),
    (
        "window partition key",
        "SELECT count(*) OVER (PARTITION BY tokens(content, '{p}')) FROM sentinel_corpus",
        "exact",
        False,
    ),
    (
        "join key",
        "SELECT count(*) FROM sentinel_corpus JOIN sentinel_other "
        "ON tokens(sentinel_corpus.content, '{p}') = tokens(sentinel_other.content, '{p}')",
        "exact",
        False,
    ),
    (
        "ai filter first cheap conjunct",
        "SELECT i FROM sentinel_corpus WHERE tokens(content, '{p}') > 0 AND i < 100 "
        "AND infer(content, 'firm?', BOOL)['output']",
        "exact",
        True,
    ),
    (
        "ai filter later cheap conjunct",
        "SELECT i FROM sentinel_corpus WHERE i < 100 AND tokens(content, '{p}') > 0 "
        "AND infer(content, 'firm?', BOOL)['output']",
        "unknown",
        True,
    ),
    (
        "ai projection sibling",
        "SELECT infer(content, 'firm?', BOOL)['output'] AS hit, tokens(content, '{p}') AS n "
        "FROM sentinel_corpus",
        "exact",
        True,
    ),
]


@pytest.mark.parametrize(
    ("name", "sql", "expectation", "needs_ai"),
    _SENTINEL_SHAPES,
    ids=[shape[0] for shape in _SENTINEL_SHAPES],
)
def test_token_progress_denominator_never_drifts_from_observed_rows(
    tmp_path, monkeypatch, name: str, sql: str, expectation: str, needs_ai: bool
) -> None:
    import contextlib

    import pyarrow as pa

    # Keep this matrix on one partition so developer/CI tuning variables cannot silently change its
    # physical shapes. Dedicated tests above cover Partial→Final and OrderedCoalesceExec plans.
    monkeypatch.setenv("CHOWDER_TARGET_PARTITIONS", "1")
    path = _tokenizer_path(tmp_path)
    # 1 000 rows in one batch: `i < 100` selects 10%, below the threshold where DataFusion
    # pre-selects an AND right operand. OR remains unknown because a uniform left operand may skip
    # its right operand entirely, even though a mixed left operand currently evaluates it in full.
    corpus = pa.table({"i": range(1000), "content": ["firm hello"] * 1000})
    other = pa.table({"i": range(10), "content": ["a b c"] * 10})
    ai_context = contextlib.nullcontext()
    if needs_ai:
        from _mock_inference import mock_inference

        ai_context = mock_inference(keyword="firm")
    with ai_context, chowder.Engine(progress="json") as engine:
        engine._session.register_memtable("sentinel_corpus", corpus)
        engine._session.register_memtable("sentinel_other", other)
        result = engine.sql(sql.format(p=path))
        execution = result._pending_execution
        assert execution is not None
        result.to_arrow_table()
        snapshot = execution.udf_progress_snapshot()

    counters = [
        decode_counts(value) for label, value in snapshot.items() if label.startswith("tokens(")
    ]
    assert len(counters) == 1, snapshot
    rows, total = counters[0].rows, counters[0].total_rows
    assert rows > 0, name
    assert total is None or rows == total, f"{name}: tokenized {rows} rows but declared {total}"
    if expectation == "exact":
        assert total is not None, f"{name}: expected an exact denominator, got a count-up"
    elif expectation == "unknown":
        assert total is None, f"{name}: expected a fail-closed count-up, got total={total}"
    else:
        raise AssertionError(f"{name}: unsupported sentinel expectation {expectation!r}")
