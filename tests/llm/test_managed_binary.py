"""The managed llama-server binary: pinned selection and strict verification.

Most tests monkeypatch the fetch. The suite-wide ``CHOWDER_MANAGED_LLAMA_BIN=0``
opt-out prevents implicit acquisition by default; explicitly gated tests can re-enable it.
This module also includes a gated real fetch.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from chowder.llm import managed_binary
from chowder.runtime.artifact_source import CancelCheck
from chowder.runtime.model_artifact import ArtifactResolutionError


@pytest.fixture(autouse=True)
def _reset_singleflight(monkeypatch: pytest.MonkeyPatch):
    """Each test gets a fresh process-level acquisition state and an enabled resolver."""
    monkeypatch.setattr(managed_binary, "_attempted", False)
    monkeypatch.setattr(managed_binary, "_resolved", None)
    monkeypatch.setattr(managed_binary, "_cuda_attempted", False)
    monkeypatch.setattr(managed_binary, "_cuda_resolved", None)
    monkeypatch.delenv(managed_binary.DISABLE_ENV_VAR, raising=False)
    monkeypatch.delenv(managed_binary.CUDA_BACKEND_ENV_VAR, raising=False)
    monkeypatch.delenv("CHOWDER_LLAMA_GPU", raising=False)


def _write_verified_install(
    install: Path,
    *,
    build: int,
    key: str,
    payloads: dict[str, bytes] | None = None,
) -> Path:
    resolved_payloads = payloads or {"llama-server": b"#!binary"}
    install.mkdir(parents=True, exist_ok=True)
    files: dict[str, managed_binary._ArtifactFile] = {}
    for name, payload in resolved_payloads.items():
        destination = install / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        files[name] = managed_binary._ArtifactFile(
            sha256=hashlib.sha256(payload).hexdigest(),
            size=len(payload),
        )
    managed_binary._write_install_receipt(
        install,
        build=build,
        key=key,
        files=files,
    )
    return install / "llama-server"


@pytest.mark.parametrize("value", ["0", "false", "off", "no"])
def test_opt_out_env_prevents_any_attempt(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    """The knob parses through `_config.env_opt_out`, so every standard spelling disables."""
    monkeypatch.setenv(managed_binary.DISABLE_ENV_VAR, value)
    monkeypatch.setattr(
        managed_binary, "_fetch", lambda key: pytest.fail("opt-out must prevent the fetch")
    )
    assert managed_binary.managed_llama_binary() is None


def test_unknown_platform_resolves_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(managed_binary, "_platform_key", lambda: None)
    monkeypatch.setattr(managed_binary, "_fetch", lambda key: pytest.fail("no platform → no fetch"))
    assert managed_binary.managed_llama_binary() is None


def test_catalog_failure_leaves_no_managed_executable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        managed_binary,
        "_platform_key",
        lambda: (_ for _ in ()).throw(ValueError("corrupt packaged catalog")),
    )
    monkeypatch.setattr(
        managed_binary, "_fetch", lambda key: pytest.fail(f"catalog failure fetched {key}")
    )

    with caplog.at_level(logging.INFO):
        assert managed_binary.managed_llama_binary() is None

    assert "catalog unavailable (ValueError: corrupt packaged catalog)" in caplog.text


def test_fetch_failure_degrades_to_none_and_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"n": 0}

    def failing(key: str) -> Path:
        calls["n"] += 1
        raise OSError("offline")

    monkeypatch.setattr(managed_binary, "_platform_key", lambda: "linux-x86_64")
    monkeypatch.setattr(managed_binary, "_fetch", failing)
    assert managed_binary.managed_llama_binary() is None
    assert managed_binary.managed_llama_binary() is None
    assert calls["n"] == 1, "acquisition is single-flight per process, failures included"


def test_query_cancellation_propagates_and_does_not_poison_singleflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chowder._cancel import QueryCancelledError

    calls = 0

    def cancelled(_key: str) -> Path:
        nonlocal calls
        calls += 1
        raise QueryCancelledError("query cancelled")

    monkeypatch.setattr(managed_binary, "_platform_key", lambda: "linux-x86_64")
    monkeypatch.setattr(managed_binary, "_fetch", cancelled)

    with pytest.raises(QueryCancelledError):
        managed_binary.managed_llama_binary()
    with pytest.raises(QueryCancelledError):
        managed_binary.managed_llama_binary()
    assert calls == 2


def test_offline_does_not_select_another_cached_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Even receipt-verified builds cannot replace the catalog's selected executable."""
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key = "linux-x86_64"
    for build in ("10454", "10600"):
        install = tmp_path / "llama-bin" / build / key
        _write_verified_install(install, build=int(build), key=key)

    def failing(_key: str) -> Path:
        raise OSError("offline")

    monkeypatch.setattr(managed_binary, "_platform_key", lambda: key)
    monkeypatch.setattr(managed_binary, "_fetch", failing)
    resolved = managed_binary.managed_llama_binary()
    assert resolved is None


def test_resolution_never_searches_path_or_developer_directories(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("CHOWDER_LLAMA_SERVER_BIN", raising=False)
    monkeypatch.setenv(managed_binary.DISABLE_ENV_VAR, "0")
    monkeypatch.setenv("HOME", str(tmp_path))
    directory = tmp_path / "dev/llama.cpp/build/bin"
    directory.mkdir(parents=True)
    binary = directory / "llama-server"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(directory))
    assert managed_binary.resolve_llama_server_binary() is None
    monkeypatch.setenv("CHOWDER_LLAMA_SERVER_BIN", str(binary))
    assert managed_binary.resolve_llama_server_binary() == binary


def test_offline_never_uses_an_unreceipted_or_corrupted_install(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key = "linux-x86_64"
    bare = tmp_path / "llama-bin" / "10601" / key
    bare.mkdir(parents=True)
    (bare / "llama-server").write_bytes(b"unverified")
    verified = tmp_path / "llama-bin" / "10600" / key
    binary = _write_verified_install(verified, build=10600, key=key)
    binary.write_bytes(b"corrupted-after-verification")

    def offline(_key: str) -> Path:
        raise OSError("offline")

    monkeypatch.setattr(managed_binary, "_platform_key", lambda: key)
    monkeypatch.setattr(managed_binary, "_fetch", offline)

    assert managed_binary.managed_llama_binary() is None


def test_cache_base_expands_a_tilde_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", "~/custom-chowder/models")
    assert managed_binary._cache_root() == Path.home() / "custom-chowder" / "llama-bin"


def test_artifact_source_can_be_repointed_without_changing_installer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        managed_binary.ARTIFACT_SOURCE_ENV_VAR,
        "https://artifacts.chowder.ai/llama-runtime/",
    )
    source = managed_binary._configured_source()
    assert source.location == "https://artifacts.chowder.ai/llama-runtime"


def test_blank_artifact_source_uses_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(managed_binary.ARTIFACT_SOURCE_ENV_VAR, "  \t")
    assert managed_binary._configured_source().location == managed_binary.DEFAULT_ARTIFACT_SOURCE


def test_platform_selection_uses_catalog_selectors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        managed_binary,
        "current_host_selectors",
        lambda: {"os": "macos", "arch": "arm64"},
    )

    assert managed_binary._platform_key() == "macos-arm64"


def test_prefetch_seeds_the_single_flight_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"#!binary")
    calls = {"n": 0}

    def fetch(key: str) -> Path:
        calls["n"] += 1
        return binary

    monkeypatch.setattr(managed_binary, "_platform_key", lambda: "linux-x86_64")
    monkeypatch.setattr(managed_binary, "_fetch", fetch)
    assert managed_binary.prefetch_llama_binary() == binary
    assert managed_binary.managed_llama_binary() == binary
    assert calls["n"] == 1, "a prefetch must spare the first AI query another resolution"


def test_success_is_cached_across_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"#!binary")
    calls = {"n": 0}

    def fetch(key: str) -> Path:
        calls["n"] += 1
        return binary

    monkeypatch.setattr(managed_binary, "_platform_key", lambda: "linux-x86_64")
    monkeypatch.setattr(managed_binary, "_fetch", fetch)
    assert managed_binary.managed_llama_binary() == binary
    assert managed_binary.managed_llama_binary() == binary
    assert calls["n"] == 1


def _fake_bucket(
    monkeypatch: pytest.MonkeyPatch,
    *,
    corrupt: str | None = None,
    platform_build: int | None = None,
) -> tuple[str, Any]:
    """A packaged catalog plus payloads served by a fake artifact source.

    ``corrupt`` names one payload whose served bytes will not match its catalog hash.
    """
    import json

    from chowder.runtime.release_catalog import parse_release_catalog

    key = "linux-x86_64"
    payloads = {"libggml-base.so": b"library-bytes", "llama-server": b"#!server-bytes"}
    files = {
        name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        for name, data in payloads.items()
    }
    build = platform_build or 10454
    artifact_prefix = f"artifacts/runtimes/llama-server/build-{build}/{key}"
    catalog = parse_release_catalog(
        json.dumps(
            {
                "format_version": 2,
                "chowder_version": "0.0.1",
                "targets": {
                    "runtime.llama-server": {
                        "kind": "runtime",
                        "variants": [
                            {
                                "id": key,
                                "selectors": {"os": "linux", "arch": "x86_64"},
                                "metadata": {"llama_build": build},
                                "files": [
                                    {
                                        "path": (
                                            f"{artifact_prefix}/sha256/{metadata['sha256']}/{name}"
                                        ),
                                        "install_name": name,
                                        "role": "executable"
                                        if name == "llama-server"
                                        else "backend",
                                        "sha256": metadata["sha256"],
                                        "size": metadata["size"],
                                        "executable": name == "llama-server",
                                    }
                                    for name, metadata in files.items()
                                ],
                            }
                        ],
                    }
                },
            }
        )
    )
    if corrupt is not None:
        payloads[corrupt] = b"tampered"

    class FakeSource:
        location = "memory://chowder-runtime"

        def __init__(self) -> None:
            self.downloaded: list[str] = []

        def _payload(self, path: str) -> bytes:
            return payloads[path.rsplit("/", 1)[-1]]

        def download(
            self,
            path: str,
            destination: Path,
            *,
            advance: Callable[[int], None] | None = None,
            cancel_check: CancelCheck | None = None,
        ) -> None:
            self.downloaded.append(path)
            if cancel_check is not None and cancel_check():
                from chowder._cancel import QueryCancelledError

                raise QueryCancelledError("query cancelled")
            data = self._payload(path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            if advance is not None:
                advance(len(data))

        def download_many(
            self,
            files: Sequence[tuple[str, Path]],
            *,
            advance: Callable[[int], None] | None = None,
            cancel_check: CancelCheck | None = None,
        ) -> None:
            for path, destination in files:
                self.download(
                    path,
                    destination,
                    advance=advance,
                    cancel_check=cancel_check,
                )

    source = FakeSource()
    monkeypatch.setattr(managed_binary, "_configured_source", lambda: source)
    monkeypatch.setattr(managed_binary, "release_catalog", lambda: catalog)
    return key, source


def test_release_selection_does_not_reparse_trusted_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key, _source = _fake_bucket(monkeypatch)
    monkeypatch.setattr(
        managed_binary,
        "_parse_artifact_files",
        lambda _raw: pytest.fail("packaged catalog entries are already validated"),
    )

    selected = managed_binary._select_release(key)

    assert set(selected.files) == {"libggml-base.so", "llama-server"}


def test_fetch_installs_atomically_and_executably(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The full hermetic install: verified payloads land, the binary is executable (the bit
    arrives WITH the bytes, set on the staging file), and no staging litter survives."""
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, _source = _fake_bucket(monkeypatch)
    binary = managed_binary._fetch(key)
    assert binary == tmp_path / "llama-bin" / "10454" / key / "llama-server"
    assert binary.read_bytes() == b"#!server-bytes"
    assert os.access(binary, os.X_OK), "the executable bit must arrive with the bytes"
    assert (binary.parent / "libggml-base.so").read_bytes() == b"library-bytes"
    assert (binary.parent / managed_binary._INSTALL_RECEIPT).is_file()
    leftovers = [p for p in binary.parent.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == [], "atomic staging files must never survive an install"


def test_fetch_places_download_scratch_on_the_install_filesystem(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import tempfile

    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, _source = _fake_bucket(monkeypatch)
    real_temporary_directory = tempfile.TemporaryDirectory
    scratch_parents: list[Path] = []

    def temporary_directory(*args: object, **kwargs: object) -> tempfile.TemporaryDirectory[str]:
        scratch_parents.append(Path(kwargs["dir"]))
        return real_temporary_directory(*args, **kwargs)

    monkeypatch.setattr(tempfile, "TemporaryDirectory", temporary_directory)

    binary = managed_binary._fetch(key)

    assert scratch_parents == [binary.parent.parent]


def test_fetch_uses_the_build_pinned_by_the_packaged_catalog(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, source = _fake_bucket(monkeypatch, platform_build=10500)

    binary = managed_binary._fetch(key)

    assert binary == tmp_path / "llama-bin" / "10500" / key / "llama-server"
    assert source.downloaded
    assert all(
        path.startswith("artifacts/runtimes/llama-server/build-10500/")
        for path in source.downloaded
    )


def test_fetch_hash_mismatch_installs_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A tampered payload must not publish a final llama-bin installation."""
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, _source = _fake_bucket(monkeypatch, corrupt="libggml-base.so")
    with pytest.raises(ArtifactResolutionError, match=r"(size|hash).*(expected|mismatch)"):
        managed_binary._fetch(key)
    assert not (tmp_path / "llama-bin").exists()


def test_fetch_checks_captured_cancellation_after_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from chowder._cancel import QueryCancelledError

    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, source = _fake_bucket(monkeypatch)
    cancelled = threading.Event()
    original_download_many = source.download_many

    def download_then_cancel(
        files: Sequence[tuple[str, Path]],
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        original_download_many(files, advance=advance, cancel_check=cancel_check)
        cancelled.set()

    monkeypatch.setattr(source, "download_many", download_then_cancel)
    monkeypatch.setattr(managed_binary, "capture_cancel_check", lambda: cancelled.is_set)

    with pytest.raises(QueryCancelledError):
        managed_binary._fetch(key)

    assert not (tmp_path / "llama-bin" / "10454" / key).exists()


def test_fetch_names_an_unpublished_platform(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A stale code/platform map should produce deployment guidance, not a raw KeyError."""
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    _key, _source = _fake_bucket(monkeypatch)
    with pytest.raises(
        RuntimeError,
        match=r"macos-arm64.*not published.*linux-x86_64",
    ):
        managed_binary._fetch("macos-arm64")


def test_fetch_reports_one_payload_phase(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tests._progress_stubs import recording_reporter

    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, source = _fake_bucket(monkeypatch)
    reporter, events = recording_reporter()

    with managed_binary.managed_binary_progress(reporter):
        managed_binary._fetch(key)
    reporter.close()

    downloads = [event for event in events if event.kind == "download"]
    assert [event.event for event in downloads if event.event != "updated"] == [
        "started",
        "finished",
    ]
    assert downloads[0].label == f"Download runtime.llama-server[{key}]"
    assert downloads[0].metrics["artifact_source"] == "memory://chowder-runtime"
    assert downloads[-1].status == "success"
    assert (
        downloads[-1].completed
        == downloads[-1].total
        == len(b"library-bytes") + len(b"#!server-bytes")
    )
    assert {path.rsplit("/", 1)[-1] for path in source.downloaded} == {
        "libggml-base.so",
        "llama-server",
    }


def test_fetch_without_a_query_owns_a_standalone_download_reporter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("CHOWDER_PROGRESS", "json")
    key, _source = _fake_bucket(monkeypatch)

    managed_binary._fetch(key)

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert events
    assert all(event["kind"] != "query" for event in events)
    assert all(event["run_id"].startswith("m_") for event in events)
    assert all(event["scope"] == "maintenance" for event in events)
    downloads = [event for event in events if event["kind"] == "download"]
    assert downloads[0]["event"] == "started"
    assert downloads[-1]["event"] == "finished"
    assert downloads[-1]["completed"] == downloads[-1]["total"]


def test_fetch_never_requests_remote_catalog_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, source = _fake_bucket(monkeypatch, platform_build=10500)

    managed_binary._fetch(key)

    assert source.downloaded
    assert all(path.startswith("artifacts/") for path in source.downloaded)
    assert all(not path.endswith(("manifest.json", "MANIFEST.json")) for path in source.downloaded)


def test_fetch_revalidates_a_cache_hit_against_the_selected_catalog(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, source = _fake_bucket(monkeypatch)
    binary = managed_binary._fetch(key)
    library = binary.parent / "libggml-base.so"
    library.write_bytes(b"stale-source-or-corrupt-cache")
    source.downloaded.clear()

    assert managed_binary._fetch(key) == binary

    assert library.read_bytes() == b"library-bytes"
    assert any(path.endswith("/libggml-base.so") for path in source.downloaded)


def test_unchanged_receipted_cache_hit_does_not_rehash_payloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, source = _fake_bucket(monkeypatch)
    binary = managed_binary._fetch(key)
    source.downloaded.clear()
    monkeypatch.setattr(
        managed_binary.FileIdentitySnapshot,
        "memoizable",
        lambda self, *, age_ns=None: True,
    )
    monkeypatch.setattr(
        managed_binary,
        "_configured_source",
        lambda: pytest.fail("a verified warm cache must not construct the source"),
    )
    # The first old-enough observation hashes once to promote the previously racy install
    # identities into durable lookup hints.
    assert managed_binary._fetch(key) == binary
    source.downloaded.clear()
    monkeypatch.setattr(
        managed_binary,
        "_hash_file",
        lambda path: pytest.fail(f"unchanged receipt should avoid hashing {path}"),
    )

    assert managed_binary._fetch(key) == binary
    assert source.downloaded == []


def test_a_library_a_previous_catalog_installed_is_removed_before_a_cache_hit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Upgrade from a catalog that shipped the AMX CPU variant (#393): the verified install still
    holds that library, and llama-server loads every ggml backend beside it. The cache is a hit
    only once the library is gone, without downloading anything again."""
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, source = _fake_bucket(monkeypatch)
    binary = managed_binary._fetch(key)
    dropped = binary.parent / "libggml-cpu-sapphirerapids.so"
    dropped.write_bytes(b"from the previous catalog")
    source.downloaded.clear()

    assert managed_binary._fetch(key) == binary
    assert not dropped.exists()
    assert source.downloaded == [], "the catalog's files were already verified in place"
    assert sorted(p.name for p in binary.parent.iterdir()) == sorted(
        ["libggml-base.so", "llama-server", managed_binary._INSTALL_RECEIPT]
    )


def test_a_stray_library_is_never_a_cache_hit_outside_the_install_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The unlocked fast path must not delete anything (a concurrent installer stages its files in
    the install directory), so a directory with a file the catalog doesn't list is simply a miss."""
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, _ = _fake_bucket(monkeypatch)
    binary = managed_binary._fetch(key)
    stray = binary.parent / "libggml-base.so.123.abc.tmp"
    stray.write_bytes(b"a peer's staging file")
    selected = managed_binary._select_release(key)

    assert (
        managed_binary._verified_cached_binary(
            selected.target, selected.files, build=selected.build, key=key
        )
        is None
    )
    assert stray.exists(), "only the locked path removes files"


def test_failed_refresh_never_falls_back_to_the_cache_install_it_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, source = _fake_bucket(monkeypatch)
    binary = managed_binary._fetch(key)
    (binary.parent / "libggml-base.so").write_bytes(b"corrupt")

    def fail_refresh(
        files: Sequence[tuple[str, Path]],
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        del files, advance, cancel_check
        raise OSError("offline during refresh")

    monkeypatch.setattr(source, "download_many", fail_refresh)
    monkeypatch.setattr(managed_binary, "_platform_key", lambda: key)

    with caplog.at_level(logging.INFO, logger=managed_binary.__name__):
        assert managed_binary.managed_llama_binary() is None
    assert binary.is_file(), "the rejected cache remains recoverable but must not be executed"
    assert "failed verification and its refresh failed" in caplog.text
    assert "manifest unreachable" not in caplog.text


def test_cancelled_refresh_is_not_wrapped_as_a_rejected_cache_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from chowder._cancel import QueryCancelledError

    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    key, source = _fake_bucket(monkeypatch)
    binary = managed_binary._fetch(key)
    (binary.parent / "libggml-base.so").write_bytes(b"corrupt")

    def cancel_refresh(
        files: Sequence[tuple[str, Path]],
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        del files, advance, cancel_check
        raise QueryCancelledError("query cancelled")

    monkeypatch.setattr(source, "download_many", cancel_refresh)
    monkeypatch.setattr(managed_binary, "_platform_key", lambda: key)

    with pytest.raises(QueryCancelledError):
        managed_binary.managed_llama_binary()
    assert managed_binary._attempted is False


def test_prefetch_refuses_when_opted_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Downloading an artifact the resolver would then refuse to use is not a success."""
    monkeypatch.setenv(managed_binary.DISABLE_ENV_VAR, "0")
    monkeypatch.setattr(
        managed_binary, "_fetch", lambda key: pytest.fail("opt-out must prevent the fetch")
    )
    with pytest.raises(RuntimeError, match=managed_binary.DISABLE_ENV_VAR):
        managed_binary.prefetch_llama_binary()


def test_prefetch_retries_after_a_failed_managed_attempt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failure is final for the quiet path, but an explicit prefetch asks again."""
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"#!binary")
    monkeypatch.setattr(managed_binary, "_platform_key", lambda: "linux-x86_64")
    monkeypatch.setattr(managed_binary, "_attempted", True)  # a prior failed acquisition
    monkeypatch.setattr(managed_binary, "_fetch", lambda key: binary)
    assert managed_binary.prefetch_llama_binary() == binary
    assert managed_binary.managed_llama_binary() == binary


@pytest.mark.skipif(
    os.environ.get("CHOWDER_TEST_HF_NETWORK") != "1",
    reason="set CHOWDER_TEST_HF_NETWORK=1 to fetch the managed binary from the private repo",
)
def test_real_fetch_verifies_installs_and_runs(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The full acquisition path against the real artifact source: catalog, hashes, install,
    executable bit — and the binary actually answers ``--version`` with the catalog's build
    (which is also the cache directory name, so the pin and the artifact agree)."""
    import subprocess

    monkeypatch.setenv("CHOWDER_MODEL_CACHE_DIR", str(tmp_path / "models"))
    binary = managed_binary.prefetch_llama_binary()
    assert binary.is_file() and os.access(binary, os.X_OK)
    assert str(tmp_path) in str(binary), "must install under the overridden cache root"

    out = subprocess.run(
        [str(binary), "--version"], capture_output=True, text=True, timeout=60, check=False
    )
    combined = out.stdout + out.stderr
    build = int(binary.parent.parent.name)
    assert f"build {build}" in combined, combined


def _no_cuda_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        managed_binary,
        "resolve_release_file",
        lambda *_a, **_k: pytest.fail("no visible device → no artifact-source access"),
    )


def test_cuda_backend_needs_a_visible_device_not_merely_the_wheels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provider list answers the wrong question; only a device distinguishes a GPU host."""

    import chowder.accel as accel

    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 0)
    _no_cuda_resolution(monkeypatch)
    assert managed_binary.managed_cuda_backend() is None


def test_cuda_backend_honours_the_gpu_opt_out_before_downloading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chowder.accel as accel

    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 4)
    monkeypatch.setenv("CHOWDER_LLAMA_GPU", "0")
    _no_cuda_resolution(monkeypatch)
    assert managed_binary.managed_cuda_backend() is None


def test_cuda_backend_override_outranks_the_managed_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A self-built backend wins without a device probe, mirroring CHOWDER_LLAMA_SERVER_BIN."""

    override = tmp_path / "libggml-cuda.so"
    override.write_bytes(b"self-built")
    monkeypatch.setenv(managed_binary.CUDA_BACKEND_ENV_VAR, str(override))
    _no_cuda_resolution(monkeypatch)
    assert managed_binary.managed_cuda_backend() == override


def test_cuda_backend_resolution_failure_degrades_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional CUDA acquisition failures fall back to no CUDA binary; cancellation propagates."""

    import chowder.accel as accel

    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(managed_binary, "_platform_key", lambda: "linux-x86_64")

    def missing(*_args: object, **_kwargs: object) -> Path:
        raise KeyError("release catalog has no target 'runtime.llama-cuda-backend'")

    monkeypatch.setattr(managed_binary, "resolve_release_file", missing)
    assert managed_binary.managed_cuda_backend() is None


def test_cuda_backend_is_selected_by_role_not_by_being_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The variant also ships a license, so role selection is required, not incidental."""

    import chowder.accel as accel

    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(managed_binary, "_platform_key", lambda: "linux-x86_64")
    seen: dict[str, object] = {}

    def record(target_id: str, **kwargs: object) -> Path:
        seen.update(kwargs)
        return Path("/cache/libggml-cuda.so")

    monkeypatch.setattr(managed_binary, "resolve_release_file", record)
    managed_binary.managed_cuda_backend()
    assert seen["role"] == "backend"
    assert seen["variant_id"] == "linux-x86_64"


def test_cuda_backend_logging_cannot_turn_success_into_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chowder.accel as accel

    backend = Path("/cache/libggml-cuda.so")
    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(managed_binary, "_platform_key", lambda: "linux-x86_64")
    monkeypatch.setattr(managed_binary, "resolve_release_file", lambda *_args, **_kwargs: backend)
    monkeypatch.setattr(
        managed_binary._log,
        "info",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("broken host filter")),
    )

    with pytest.raises(RuntimeError, match="broken host filter"):
        managed_binary.managed_cuda_backend()

    assert managed_binary._cuda_resolved == backend


def test_cuda_backend_acquisition_is_single_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    import chowder.accel as accel

    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(managed_binary, "_platform_key", lambda: "linux-x86_64")
    calls: list[str] = []

    def once(target_id: str, **kwargs: object) -> Path:
        calls.append(target_id)
        return Path("/cache/libggml-cuda.so")

    monkeypatch.setattr(managed_binary, "resolve_release_file", once)
    assert managed_binary.managed_cuda_backend() == Path("/cache/libggml-cuda.so")
    assert managed_binary.managed_cuda_backend() == Path("/cache/libggml-cuda.so")
    assert calls == [managed_binary.CUDA_BACKEND_TARGET]
