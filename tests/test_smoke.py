"""Smoke tests: package imports + a pipeline run on the native runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

_REPOSITORY_TEXT_SUFFIXES = frozenset(
    {".md", ".py", ".pyi", ".rs", ".sh", ".toml", ".yaml", ".yml"}
)
_REPOSITORY_TEXT_DIRECTORIES = (
    ".github",
    "bench",
    "docs",
    "examples",
    "python/chowder",
    "scripts",
    "src",
    "tests",
    "tools",
)


def _repository_text_files(root: Path) -> tuple[Path, ...]:
    files = {
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix in _REPOSITORY_TEXT_SUFFIXES
    }
    for relative_directory in _REPOSITORY_TEXT_DIRECTORIES:
        directory = root / relative_directory
        if directory.is_dir():
            files.update(
                path
                for path in directory.rglob("*")
                if path.is_file() and path.suffix in _REPOSITORY_TEXT_SUFFIXES
            )
    return tuple(sorted(files))


def _files_mentioning(
    tokens: tuple[str, ...], *, excluded: frozenset[str] = frozenset()
) -> dict[str, tuple[str, ...]]:
    root = Path(__file__).parents[1]
    occurrences: dict[str, tuple[str, ...]] = {}
    for path in _repository_text_files(root):
        relative = str(path.relative_to(root))
        if relative in excluded:
            continue
        text = path.read_text(errors="ignore")
        matches = tuple(token for token in tokens if token in text)
        if matches:
            occurrences[relative] = matches
    return occurrences


def _spawn_echo_exceptions(queue: Any, errors: list[BaseException]) -> None:
    queue.put(errors)


def test_chowder_imports() -> None:
    import chowder

    assert chowder.__version__ == "0.1.0.post1"


def test_chowder_import_leaves_logging_to_the_host() -> None:
    import subprocess
    import sys

    code = """
import logging

root = logging.getLogger()
root_before = (root.level, tuple(root.handlers))

import chowder

logger = logging.getLogger("chowder")
assert logger.level == logging.NOTSET
assert logger.propagate
assert [type(handler) for handler in logger.handlers] == [logging.NullHandler]
assert (root.level, tuple(root.handlers)) == root_before
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_chowder_import_keeps_artifact_transports_lazy() -> None:
    import subprocess
    import sys

    code = """
import sys
import chowder

assert "fsspec" not in sys.modules
assert "chowder.runtime.artifact_source._dispatch" not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_chowder_import_keeps_progress_implementation_lazy() -> None:
    import subprocess
    import sys

    code = """
import sys
import chowder
import chowder.progress

assert "chowder._progress._types" in sys.modules
assert not any(
    name in sys.modules
    for name in (
        "chowder._progress._artifacts",
        "chowder._progress._execution",
        "chowder._progress._native",
        "chowder._progress._phases",
        "chowder._progress._renderers",
        "chowder._progress._reporter",
        "chowder._progress._routing",
    )
)
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_cache_helpers_keep_result_encoding_lazy() -> None:
    import subprocess
    import sys

    code = """
import sys
import chowder
import chowder._cache._files
import chowder._cache._maintenance
import chowder._cache._paths

assert "chowder._cache._results" not in sys.modules
assert "pyarrow" not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_arrow_exports_use_canonical_owners_without_cache_facade() -> None:
    import importlib.util

    from chowder._cache import _results
    from chowder.arrow import PAGE_SCHEMA, sha256_of_file
    from chowder.arrow.schema import PAGE_SCHEMA as canonical_schema

    assert PAGE_SCHEMA is canonical_schema
    assert sha256_of_file is _results.sha256_of_file
    assert importlib.util.find_spec("chowder.arrow.cache") is None


def test_v01_public_python_surface_is_deliberate() -> None:
    import inspect
    import typing

    import chowder
    import chowder.progress as progress
    from chowder.engine import SqlResult

    assert set(chowder.__all__) == {
        "EmbedConfig",
        "Engine",
        "LlamaCppConfig",
        "LocalRuntimeConfig",
        "LocalTranscriptionConfig",
        "ModelMemoryError",
        "OnnxRuntimeConfig",
        "ProgressMode",
        "QueryCancelledError",
        "ReaderConfig",
        "Relation",
        "SQLError",
        "SQLExecutionError",
        "SQLPlanningError",
        "SqlResult",
        "StatementResult",
        "WhisperCppConfig",
        "clear_cache",
        "close",
        "default_engine",
        "display",
        "interrupt",
        "serve",
        "sql",
    }
    assert all(
        not hasattr(chowder, name)
        for name in (
            "Any",
            "Callable",
            "Iterable",
            "Mapping",
            "PathLike",
            "_abc",
            "_typing",
            "acceleration_status",
            "calibrate_local_runtime",
            "clear_local_runtime_calibrations",
            "local_runtime_calibrations",
            "prefetch_llama_binary",
        )
    )
    assert chowder.SqlResult is SqlResult
    assert progress.__all__ == ["ProgressMode"]
    assert not hasattr(progress, "ProgressRouter")

    parameters = inspect.signature(chowder.Engine).parameters
    assert "_runtime_workload_overrides" not in parameters
    assert parameters["embed_config"].annotation == "EmbedConfig | None"
    assert not hasattr(chowder.Engine, "_with_runtime_workload_overrides")

    engine_hints = typing.get_type_hints(chowder.Engine.__init__)
    assert engine_hints["embed_config"] == chowder.EmbedConfig | None
    from collections.abc import Mapping

    assert engine_hints["reader_config"] == chowder.ReaderConfig | Mapping[str, typing.Any] | None
    assert typing.get_type_hints(chowder.sql)["return"] is SqlResult
    assert typing.get_type_hints(chowder.default_engine)["return"] is chowder.Engine
    assert typing.get_type_hints(chowder.serve)["return"] is type(None)


def test_runtime_calibration_modules_are_absent() -> None:
    import importlib

    root = Path(__file__).parents[1] / "python" / "chowder"
    modules = (
        "chowder.calibration",
        "chowder.llm.autoconfig",
        "chowder.llm.calibration",
        "chowder.onnx.calibration",
        "chowder.runtime.calibration_process",
        "chowder.runtime.calibration_safety",
        "chowder.runtime.tuning",
        "chowder.whisper.calibration",
    )

    for module in modules:
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(module)
    assert not (root / "_calibration_types.py").exists()


def test_public_flight_contract_module_is_absent() -> None:
    import importlib

    root = Path(__file__).parents[1]
    assert not (root / "python" / "chowder" / "flight_contract.py").exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("chowder.flight_contract")


def test_retired_root_maintenance_paths_are_absent() -> None:
    retired = tuple(
        "chowder." + name
        for name in (
            "acceleration_status",
            "calibrate_local_runtime",
            "clear_local_runtime_calibrations",
            "local_runtime_calibrations",
            "prefetch_llama_binary",
        )
    )
    occurrences = _files_mentioning(
        retired,
        excluded=frozenset({"CHANGELOG.md"}),
    )
    assert occurrences == {}


def test_retired_split_cache_settings_are_absent_from_product_and_docs() -> None:
    retired = (
        "CHOWDER_" + "MAX_CACHE_GB",
        "CHOWDER_" + "ARROW_CACHE_DIR",
        "CHOWDER_" + "AI_CACHE_DIR",
    )
    occurrences = _files_mentioning(retired)
    assert occurrences == {}


def test_clear_cache_is_surgical_on_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catalog membership is authoritative: clear removes registered results and preserves unrelated
    # files parked in the root.
    import chowder
    from chowder._cache import _results as cache

    assert "clear_cache" in chowder.__all__
    results = tmp_path / "results"
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    keep = results / "keep.txt"
    keep.parent.mkdir(parents=True)
    keep.write_bytes(b"z" * 50)
    digest = "a" * 64
    batch = __import__("pyarrow").RecordBatch.from_arrays(
        [
            __import__("pyarrow").array([0.0]),
            __import__("pyarrow").array([1.0]),
            __import__("pyarrow").array(["x"]),
        ],
        names=["start_s", "end_s", "text"],
    )
    cache.write(
        digest,
        [batch],
        cache_dir=results,
        schema=batch.schema,
        namespace="transcript",
        version=1,
    )

    with chowder.Engine(cache_dir=str(results), progress=False) as engine:
        freed = engine.clear_cache()

    assert freed["results"]["entries"] == 1
    assert freed["results"]["bytes_by_kind"]["transcript"] > 0
    assert (
        cache.open_reader(
            digest,
            cache_dir=results,
            schema=batch.schema,
            namespace="transcript",
            version=1,
        )
        is None
    )
    assert keep.exists()


def test_clear_cache_full_sweeps_all_chowder_owned_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # artifacts=True clears the unified result catalog plus separately-owned artifacts.
    import chowder
    from chowder.llm import managed_binary

    results = tmp_path / "results"
    models = tmp_path / "models"
    release_artifacts = tmp_path / "artifacts"
    coreml = tmp_path / "coreml"  # accel derives coreml as a sibling of CHOWDER_MODEL_CACHE_DIR
    llama_bin = tmp_path / "llama-bin"
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(models))
    models.mkdir()
    (models / "w.onnx").write_bytes(b"b" * 200)
    release_artifacts.mkdir()
    (release_artifacts / ".interrupted-download").write_bytes(b"a" * 125)
    coreml.mkdir()
    (coreml / "c.bin").write_bytes(b"c" * 50)
    managed_server = llama_bin / "10454" / "macos-arm64" / "llama-server"
    managed_server.parent.mkdir(parents=True)
    managed_server.write_bytes(b"e" * 75)
    monkeypatch.setattr(managed_binary, "_resolved", managed_server)
    monkeypatch.setattr(managed_binary, "_attempted", True)
    with chowder.Engine(cache_dir=str(results), progress=False) as engine:
        engine._result_cache.hint_put("test", "one", "value")
        freed = engine.clear_cache(artifacts=True)

    assert freed["results"]["bytes_by_kind"]["metadata"] == len("value")
    assert freed["artifacts"]["models"]["bytes"] == 200
    assert freed["artifacts"]["release-artifacts"]["bytes"] == 125
    assert freed["artifacts"]["coreml"]["bytes"] == 50
    assert freed["artifacts"]["llama-bin"]["bytes"] == 75
    assert (
        not models.exists()
        and not release_artifacts.exists()
        and not coreml.exists()
        and not llama_bin.exists()
    )
    assert managed_binary._resolved is None and managed_binary._attempted is False


def test_clear_cache_default_keeps_every_artifact_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Results and artifacts are separate stores that clear_cache() merely sweeps in sequence.
    # The default runs only the first, so iterating on prompts or runtime parameters does not
    # re-download gigabytes of weights and the managed llama-server binary.
    import chowder
    from chowder.llm import managed_binary

    results = tmp_path / "results"
    models = tmp_path / "models"
    release_artifacts = tmp_path / "artifacts"
    coreml = tmp_path / "coreml"
    llama_bin = tmp_path / "llama-bin"
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(models))
    models.mkdir()
    (models / "w.onnx").write_bytes(b"b" * 200)
    release_artifacts.mkdir()
    (release_artifacts / "weights.gguf").write_bytes(b"a" * 125)
    coreml.mkdir()
    (coreml / "c.bin").write_bytes(b"c" * 50)
    managed_server = llama_bin / "10454" / "macos-arm64" / "llama-server"
    managed_server.parent.mkdir(parents=True)
    managed_server.write_bytes(b"e" * 75)
    monkeypatch.setattr(managed_binary, "_resolved", managed_server)
    monkeypatch.setattr(managed_binary, "_attempted", True)

    with chowder.Engine(cache_dir=str(results), progress=False) as engine:
        engine._result_cache.hint_put("test", "one", "value")
        freed = engine.clear_cache()

    assert freed["results"]["bytes_by_kind"]["metadata"] == len("value")
    # An untouched root reports nothing rather than zero bytes freed, so "skipped" cannot be
    # misread as "already empty".
    assert freed["artifacts"] == {}
    assert (models / "w.onnx").read_bytes() == b"b" * 200
    assert (release_artifacts / "weights.gguf").read_bytes() == b"a" * 125
    assert (coreml / "c.bin").read_bytes() == b"c" * 50
    assert managed_server.read_bytes() == b"e" * 75
    # The managed-binary single-flight state is part of that sweep and must not be reset either:
    # a later query keeps the resolved path instead of reacquiring it.
    assert managed_binary._resolved == managed_server and managed_binary._attempted is True


def test_engine_clear_cache_uses_its_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # cache_dir selects the complete result root; artifact owners remain machine-wide.
    import chowder

    results = tmp_path / "engine-results"
    models = tmp_path / "models"
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(models))
    models.mkdir()
    (models / "w.onnx").write_bytes(b"b" * 200)

    with chowder.Engine(cache_dir=str(results), progress=False) as engine:
        engine._result_cache.hint_put("test", "one", "value")
        freed = engine.clear_cache(artifacts=True)

    assert freed["results"]["bytes_by_kind"]["metadata"] == len("value")
    assert freed["artifacts"]["models"]["bytes"] == 200
    assert not models.exists()


def test_engine_cache_status_and_clear_describe_the_same_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chowder

    results = tmp_path / "results"
    monkeypatch.setenv("CHOWDER_CACHE_GB", "0")
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    with chowder.Engine(cache_dir=str(results), progress=False) as engine:
        engine._result_cache.hint_put("test", "one", "value")
        before = engine.status()["cache"]
        cleared = engine.clear_cache()["results"]
        after = engine.status()["cache"]

    assert before["root"] == str(results.resolve())
    assert before["available"] is True
    assert before["admission"] == "enabled"
    assert before["unbounded"] is True
    assert before["budget_mismatch"] is False
    assert before["effective_budget_bytes"] is None
    assert before["kinds"]["metadata"] == {"entries": 1, "bytes": len("value")}
    assert all(artifact["budgeted"] is False for artifact in before["artifacts"].values())
    assert cleared["entries"] == 1
    assert cleared["bytes_by_kind"] == {"metadata": len("value")}
    assert after["entries"] == 0
    assert after["live_bytes"] == 0


def test_engine_status_does_not_walk_artifact_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chowder
    from chowder._cache import _files

    def fail_if_scanned(_path: Path) -> int:
        raise AssertionError("ordinary status must not recursively inventory filesystem trees")

    monkeypatch.setattr(_files, "tree_bytes", fail_if_scanned)
    with chowder.Engine(cache_dir=str(tmp_path / "results"), progress=False) as engine:
        status = engine.status()["cache"]

    assert status["physical_bytes"] is None
    assert status["orphan_bytes"] is None
    assert status["staging_bytes"] is None
    assert all(artifact["bytes"] is None for artifact in status["artifacts"].values())


def test_clear_cache_reports_an_unavailable_catalog(tmp_path: Path) -> None:
    import chowder

    blocker = tmp_path / "not-a-directory"
    blocker.write_bytes(b"block cache-root creation")
    with (
        chowder.Engine(cache_dir=str(blocker / "results"), progress=False) as engine,
        pytest.raises(RuntimeError, match="result-cache root"),
    ):
        engine.clear_cache()


def test_model_memory_error_reexported() -> None:
    import chowder
    from chowder.llm.host import ModelMemoryError

    assert "ModelMemoryError" in chowder.__all__
    assert chowder.ModelMemoryError is ModelMemoryError
    assert issubclass(chowder.ModelMemoryError, RuntimeError)


def test_sql_error_hierarchy_is_public() -> None:
    import chowder
    import chowder.engine

    assert chowder.SQLError is chowder.engine.SQLError
    assert chowder.SQLPlanningError is chowder.engine.SQLPlanningError
    assert chowder.SQLExecutionError is chowder.engine.SQLExecutionError
    assert {"SQLError", "SQLPlanningError", "SQLExecutionError"} <= set(chowder.__all__)
    assert {"SQLError", "SQLPlanningError", "SQLExecutionError"} <= set(chowder.engine.__all__)
    assert issubclass(chowder.SQLPlanningError, chowder.SQLError)
    assert issubclass(chowder.SQLExecutionError, chowder.SQLError)
    assert issubclass(chowder.SQLError, RuntimeError)


def test_public_native_exceptions_round_trip_through_spawn() -> None:
    import multiprocessing

    import chowder

    error_types = (
        chowder.QueryCancelledError,
        chowder.ModelMemoryError,
        chowder.SQLError,
        chowder.SQLPlanningError,
        chowder.SQLExecutionError,
    )
    assert all(error_type.__module__ == "chowder._native" for error_type in error_types)
    expected = [error_type(f"error-{index}") for index, error_type in enumerate(error_types)]
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_spawn_echo_exceptions, args=(queue, expected))
    process.start()
    process.join(timeout=20)
    assert process.exitcode == 0
    actual = queue.get(timeout=5)
    queue.close()
    queue.join_thread()
    assert [(type(error), error.args) for error in actual] == [
        (type(error), error.args) for error in expected
    ]


def test_engine_imports() -> None:
    import chowder.pipeline

    assert chowder.pipeline is not None
    assert chowder.pipeline.Pipeline is not None


def test_pdf_imports() -> None:
    import chowder.pdf
    import chowder.pdf.stages

    assert chowder.pdf is not None
    assert chowder.pdf.stages is not None


def test_pipeline_runs_on_the_native_runtime() -> None:
    from chowder._native import run_pipeline
    from chowder.pipeline import IdentityStage, Pipeline

    pipeline = Pipeline.linear([IdentityStage[int]()])
    assert sorted(run_pipeline(pipeline, iter([1, 2, 3]))) == [1, 2, 3]
