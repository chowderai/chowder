"""Unit tests for the minimal GGUF metadata reader (``chowder.llm.gguf_meta``).

Hermetic: a synthetic GGUF header is written in-memory (no model download). One opt-in test
(``CHOWDER_TEST_QWEN3_VL_EMBED=1``) checks the reader against the real default embedding GGUF."""

from __future__ import annotations

import io
import os
import threading
import time as real_time
from pathlib import Path
from types import SimpleNamespace

import pytest
from chowder.llm import gguf_meta
from chowder.llm.gguf_meta import (
    GgufError,
    _model_metadata_unchanged,
    embedding_length_of,
    model_metadata_of,
    read_embedding_length,
)
from chowder.runtime import artifact_identity

from tests._gguf import (
    gguf_bytes,
    kv_f32_array,
    kv_str_array,
    kv_string,
    kv_u32,
    write_minimal_gguf,
)


def test_reads_arch_scoped_embedding_length_skipping_arrays() -> None:
    """The reader returns ``<arch>.embedding_length``, seeking past intervening arrays
    (string vocab + float arrays) without materializing them."""
    data = gguf_bytes(
        [
            kv_string("general.architecture", "qwen3"),
            kv_str_array("tokenizer.ggml.tokens", ["a", "bb", "ccc"]),
            kv_u32("qwen3.embedding_length", 1024),
            kv_f32_array("some.weights.stats", [1.0, 2.0, 3.0, 4.0]),
        ]
    )
    assert read_embedding_length(io.BytesIO(data)) == 1024


def test_unrelated_scalar_string_is_not_materialized() -> None:
    class BoundedReads(io.BytesIO):
        def read(self, size=-1):
            assert 0 <= size <= 128, "unrelated metadata was materialized"
            return super().read(size)

    data = gguf_bytes(
        [
            kv_string("general.description", "x" * 4096),
            kv_string("general.architecture", "qwen3"),
            kv_u32("qwen3.embedding_length", 1024),
        ]
    )
    assert read_embedding_length(BoundedReads(data)) == 1024


@pytest.mark.parametrize("array", [kv_f32_array("unused", [1.0]), kv_str_array("unused", ["abc"])])
def test_truncated_skipped_array_is_rejected(array) -> None:
    data = gguf_bytes([kv_u32("qwen3.embedding_length", 1024), array])[:-1]
    with pytest.raises(GgufError, match="truncated"):
        read_embedding_length(io.BytesIO(data))


def test_falls_back_to_sole_embedding_length_when_arch_absent() -> None:
    data = gguf_bytes([kv_u32("bert.embedding_length", 768)])
    assert read_embedding_length(io.BytesIO(data)) == 768


def test_errors_when_no_embedding_length() -> None:
    data = gguf_bytes([kv_string("general.architecture", "qwen3")])
    with pytest.raises(GgufError, match="no embedding length"):
        read_embedding_length(io.BytesIO(data))


def test_errors_on_bad_magic() -> None:
    with pytest.raises(GgufError, match="bad magic"):
        read_embedding_length(io.BytesIO(b"NOPE" + b"\x00" * 16))


def test_errors_on_truncated_header() -> None:
    # magic + version 3, then nothing (the u64 tensor/kv counts are missing).
    with pytest.raises(GgufError, match="truncated"):
        read_embedding_length(io.BytesIO(b"GGUF\x03\x00\x00\x00"))


def test_model_metadata_is_parsed_once_per_stable_file_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.gguf"
    write_minimal_gguf(path)
    fixed_ns = real_time.time_ns() + 10 * artifact_identity._RACY_WINDOW_NS
    monkeypatch.setattr(artifact_identity, "time", SimpleNamespace(time_ns=lambda: fixed_ns))
    original = gguf_meta.read_model_metadata
    parses = 0

    def counted(stream: object) -> object:
        nonlocal parses
        parses += 1
        return original(stream)  # type: ignore[arg-type]

    monkeypatch.setattr(gguf_meta, "read_model_metadata", counted)
    _model_metadata_unchanged.cache_clear()

    assert model_metadata_of(str(path)).embedding_length == 1024
    assert embedding_length_of(str(path)) == 1024
    assert parses == 1


def test_concurrent_metadata_lookups_share_one_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.gguf"
    write_minimal_gguf(path)
    fixed_ns = real_time.time_ns() + 10 * artifact_identity._RACY_WINDOW_NS
    monkeypatch.setattr(artifact_identity, "time", SimpleNamespace(time_ns=lambda: fixed_ns))
    original = gguf_meta.read_model_metadata
    parses = 0
    parse_guard = threading.Lock()
    start = threading.Barrier(8)
    failures: list[BaseException] = []

    def counted(stream: object) -> object:
        nonlocal parses
        with parse_guard:
            parses += 1
        real_time.sleep(0.05)
        return original(stream)  # type: ignore[arg-type]

    monkeypatch.setattr(gguf_meta, "read_model_metadata", counted)
    _model_metadata_unchanged.cache_clear()

    def read() -> None:
        try:
            start.wait(timeout=5)
            assert model_metadata_of(str(path)).embedding_length == 1024
        except BaseException as error:
            failures.append(error)

    workers = [threading.Thread(target=read) for _ in range(8)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=5)

    assert all(not worker.is_alive() for worker in workers)
    assert failures == []
    assert parses == 1


def test_replacing_a_gguf_at_the_same_path_invalidates_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.gguf"
    replacement = tmp_path / "replacement.gguf"

    write_minimal_gguf(path)
    fixed_ns = real_time.time_ns() + 10 * artifact_identity._RACY_WINDOW_NS
    monkeypatch.setattr(artifact_identity, "time", SimpleNamespace(time_ns=lambda: fixed_ns))
    _model_metadata_unchanged.cache_clear()

    assert model_metadata_of(str(path)).embedding_length == 1024
    write_minimal_gguf(replacement, 2048)
    os.replace(replacement, path)
    assert model_metadata_of(str(path)).embedding_length == 2048


@pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_QWEN3_VL_EMBED") != "1",
    reason="set CHOWDER_TEST_QWEN3_VL_EMBED=1 to read the managed Qwen3-VL GGUF header",
)
def test_real_default_model_dim() -> None:
    """Compare the planner's declared width with the hash-verified release model's header."""
    from chowder.llm.models.artifacts import EMBED_MAIN, managed_resource
    from chowder.llm.models.embed import resolve_embed_dim

    weights = managed_resource(EMBED_MAIN)
    assert resolve_embed_dim() == embedding_length_of(str(weights.path))
