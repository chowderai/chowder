"""Adversarial source ownership and bounded-admission release audit."""

import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import chowder
import pyarrow as pa
import pytest
from chowder._native import PyGenProvider

from tests.engine._mock_inference import (
    YesAsk,
    _extract_document,
    _message_content,
    _StubBackedServer,
)
from tests.engine.test_remote_ai_publication import query, serving


def _sql(position):
    if position == "nested":
        return (
            "SELECT infer(content, 'explain?', TEXT) FROM docs "
            "WHERE infer(content, 'keep?', BOOL)['output']"
        )
    return query(position, "infer")


@pytest.mark.parametrize("position", ["projection", "filter", "alias", "nested"])
@pytest.mark.parametrize("action", ["interrupt", "close"])
def test_cooperative_source_token_survives_isolation(tmp_path, monkeypatch, position, action):
    entered, exited = threading.Event(), threading.Event()
    escape = threading.Event()
    batch = pa.record_batch({"content": ["ownership audit document"]})

    def source(hints):
        from chowder._cancel import is_cancelled

        yield batch if hints.columns is None else batch.select(hints.columns)
        entered.set()
        try:
            while not is_cancelled() and not escape.wait(0.01):
                pass
        finally:
            exited.set()

    with serving(monkeypatch, include_bool=position == "nested") as server:
        engine = chowder.Engine(location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path))
        engine._session.register_table("docs", PyGenProvider(batch.schema, source))
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(lambda: engine.sql(_sql(position)).to_arrow_table())
            try:
                assert entered.wait(5), "source tail never entered"
                getattr(engine, action)()
                with pytest.raises(chowder.QueryCancelledError):
                    task.result(timeout=3)
                assert exited.wait(3), "isolated source did not inherit query cancellation"
                if action == "interrupt":
                    assert engine.sql("SELECT 9").to_arrow_table().num_rows == 1
            finally:
                escape.set()
                engine.close()


@pytest.mark.parametrize("position", ["projection", "filter", "alias", "nested"])
def test_idle_consumer_cannot_trigger_unbounded_source_admission(tmp_path, monkeypatch, position):
    monkeypatch.setenv("CHOWDER_AI_PROJECT_BUFFER", "4")
    monkeypatch.setenv("CHOWDER_AI_FILTER_BUFFER", "4")
    produced = []
    schema = pa.schema([("content", pa.string())])

    def source(hints):
        for index in range(1000):
            batch = pa.record_batch({"content": [f"ownership audit {index}"]})
            produced.append(index)
            yield batch if hints.columns is None else batch.select(hints.columns)

    with serving(monkeypatch, include_bool=position == "nested") as server:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
        ) as engine:
            engine._session.register_table("docs", PyGenProvider(schema, source))
            reader = iter(engine.sql(_sql(position)))
            try:
                first = next(reader)
                time.sleep(0.1)  # let the already-demanded source pull settle
                before = len(produced)
                time.sleep(0.15)
                assert len(produced) == before, "producer kept draining without consumer demand"
                assert before <= first.num_rows + 16, "admission escaped bounded operator windows"
            finally:
                reader.close()
            assert engine.sql("SELECT 9").to_arrow_table().num_rows == 1
        assert not list(tmp_path.rglob("*.memo")), "cancelled query staging leaked"


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("position", ["projection", "alias", "nested"])
def test_seeded_batch_seams_close_cancel_and_recover(tmp_path, monkeypatch, seed, position):
    """Seed inputs/delays, not timing expectations; every wait has a bounded escape."""
    monkeypatch.setenv("CHOWDER_AI_PROJECT_BUFFER", "4")
    monkeypatch.setenv("CHOWDER_AI_FILTER_BUFFER", "4")
    rng = random.Random(seed)
    delays = {}

    def jitter(_kind, request):
        document = _extract_document(_message_content(request))
        time.sleep(delays[document])

    mock = _StubBackedServer(ask=YesAsk(), reject_request=jitter)
    with serving(monkeypatch, mock=mock, include_bool=position == "nested") as server:
        with chowder.Engine(
            location=f"grpc://127.0.0.1:{server.port}", cache_dir=str(tmp_path)
        ) as engine:
            for cycle, action in enumerate(["close", "interrupt", "drain"]):
                documents = [f"seed-{seed}-cycle-{cycle}-row-{row}" for row in range(12)]
                delays.update({document: rng.choice([0, 0.001, 0.004]) for document in documents})
                delays[documents[0]] = 0.015  # reproducible head straggler
                table = pa.table({"content": documents, "row": list(range(12))})
                seams = []
                offset = 0
                while offset < table.num_rows:
                    size = min(rng.randint(1, 3), table.num_rows - offset)
                    seams.extend(table.slice(offset, size).to_batches())
                    offset += size

                entered, exited, escape = threading.Event(), threading.Event(), threading.Event()
                admitted = []

                def source(
                    hints,
                    *,
                    chunks=seams,
                    stall=action == "interrupt",
                    entered=entered,
                    exited=exited,
                    escape=escape,
                    admitted=admitted,
                ):
                    from chowder._cancel import is_cancelled

                    try:
                        for index, batch in enumerate(chunks):
                            if stall and index == 1:
                                entered.set()
                                while not is_cancelled() and not escape.wait(0.01):
                                    pass
                                if is_cancelled():
                                    return
                            admitted.extend(batch.column("row").to_pylist())
                            yield batch if hints.columns is None else batch.select(hints.columns)
                    finally:
                        exited.set()

                name = f"seed_docs_{cycle}"
                engine._session.register_table(name, PyGenProvider(table.schema, source))
                expression = "infer(content, 'summary?', TEXT)"
                sql = f"SELECT row, content, {expression} AS answer FROM {name}"
                if position == "alias":
                    sql = f"SELECT * FROM ({sql}) q WHERE answer['output'] IS NOT NULL"
                elif position == "nested":
                    sql += " WHERE infer(content, 'keep?', BOOL)['output']"

                def check_batches(batches, *, complete, documents=documents):
                    rows = [row for batch in batches for row in batch.to_pylist()]
                    assert [row["row"] for row in rows] == list(range(len(rows)))
                    for row in rows:
                        assert row["content"] == documents[row["row"]]
                        assert row["answer"]["output"] == f"summary: {row['content']}"
                    if complete:
                        assert len(rows) == 12

                reader = iter(engine.sql(sql))
                try:
                    if action == "drain":
                        check_batches(list(reader), complete=True)
                    else:
                        first = next(reader)
                        check_batches([first], complete=False)
                        if action == "interrupt":
                            assert entered.wait(5), "seeded source gap never entered"
                            with ThreadPoolExecutor(max_workers=1) as pool:
                                pending = pool.submit(list, reader)
                                engine.interrupt()
                                with pytest.raises(chowder.QueryCancelledError):
                                    pending.result(timeout=3)
                            assert exited.wait(3), "seeded cancellation stranded source"
                        else:
                            time.sleep(0.03)
                            before = len(admitted)
                            time.sleep(0.03)
                            assert len(admitted) == before
                            # Two nested operator windows plus one whole input batch.
                            assert before <= first.num_rows + 11
                finally:
                    escape.set()
                    reader.close()
                assert engine.sql("SELECT 9").to_arrow_table().num_rows == 1
                assert not list(tmp_path.rglob("*.memo")), "seeded abandonment leaked staging"

                # Drain an identical source after every abandonment, then replay
                # it again: ordering/pairing must survive both recovery and cache hits.
                recovery = f"recovery_{cycle}"
                engine._session.register_memtable(recovery, table.to_reader())
                recovery_sql = sql.replace(name, recovery)
                for _ in range(2):
                    check_batches([engine.sql(recovery_sql).to_arrow_table()], complete=True)
                assert not list(tmp_path.rglob("*.memo")), "successful replay leaked staging"
        assert mock.peak_inflight <= 2, "seeded cycles escaped shared replica capacity"
