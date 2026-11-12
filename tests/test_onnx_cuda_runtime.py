"""Selection gates for the release-managed ONNX Runtime CUDA runtime.

Hermetic: no test loads ONNX Runtime or reaches an artifact source. Resolution is replaced by a
recording stub, so a gate that wrongly lets selection through shows up as a recorded call rather
than being hidden by the fallback (which handles ordinary acquisition errors but propagates
cancellation).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType

import pytest
from chowder import _ort, accel
from chowder._cancel import QueryCancelledError
from chowder.runtime import onnx_cuda_runtime, onnx_identity
from chowder.runtime.model_artifact import ArtifactResolutionError
from chowder.runtime.release_catalog import ResolvedReleaseTarget, parse_release_catalog

_WHEEL_LIBRARY = b"the wheel's libonnxruntime.so.1.26.0"
_PROVIDER = b"patched libonnxruntime_providers_cuda.so"
_ROLES = {
    "libonnxruntime.so.1.26.0": ("runtime", _WHEEL_LIBRARY),
    "libonnxruntime_providers_shared.so": ("library", b"provider bridge"),
    "libonnxruntime_providers_cuda.so": ("backend", _PROVIDER),
    "LICENSE.onnxruntime": ("license", b"MIT"),
}


def _catalog(*, with_target: bool = True, runtime_bytes: bytes = _WHEEL_LIBRARY):
    roles = dict(_ROLES)
    roles["libonnxruntime.so.1.26.0"] = ("runtime", runtime_bytes)
    files = []
    for name, (role, payload) in roles.items():
        digest = hashlib.sha256(payload).hexdigest()
        files.append(
            {
                "path": (
                    "artifacts/runtimes/onnxruntime/1.26.0-cuda-conv-plan-cache-v1/"
                    f"cuda12-linux-x86_64/sha256/{digest}/{name}"
                ),
                "install_name": name,
                "role": role,
                "sha256": digest,
                "size": len(payload),
                "executable": False,
            }
        )
    targets: dict[str, object] = {
        "model.unrelated": {
            "kind": "model",
            "variants": [
                {
                    "id": "default",
                    "selectors": {},
                    "metadata": {},
                    "files": [
                        {
                            "path": f"artifacts/models/test/sha256/{'0' * 63}1/model.bin",
                            "install_name": "model.bin",
                            "role": "model",
                            "sha256": "0" * 63 + "1",
                            "size": 1,
                            "executable": False,
                        }
                    ],
                }
            ],
        }
    }
    if with_target:
        targets[onnx_cuda_runtime.TARGET] = {
            "kind": "runtime",
            "variants": [
                {
                    "id": "linux-x86_64",
                    "selectors": {"os": "linux", "arch": "x86_64"},
                    "metadata": {"onnxruntime_version": "1.26.0"},
                    "files": files,
                }
            ],
        }
    return parse_release_catalog(
        json.dumps({"format_version": 2, "chowder_version": "0.0.1", "targets": targets})
    )


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """A Linux CUDA host whose wheel library matches the catalog; returns the resolution calls."""

    wheel = tmp_path / "wheel" / "libonnxruntime.so.1.26.0"
    wheel.parent.mkdir()
    wheel.write_bytes(_WHEEL_LIBRARY)
    monkeypatch.setattr(_ort, "_discovered", str(wheel))
    monkeypatch.setenv("ORT_DYLIB_PATH", str(wheel))
    monkeypatch.delenv(onnx_cuda_runtime.DISABLE_ENV_VAR, raising=False)
    monkeypatch.delenv(accel.ACCEL_ENV_VAR, raising=False)
    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(
        onnx_cuda_runtime, "current_host_selectors", lambda: {"os": "linux", "arch": "x86_64"}
    )
    catalog = _catalog()
    monkeypatch.setattr(onnx_cuda_runtime, "release_catalog", lambda: catalog)
    install = tmp_path / "install"
    install.mkdir()
    calls: list[str] = []

    def _resolve(target_id: str, **kwargs: object) -> ResolvedReleaseTarget:
        calls.append(target_id)
        target = catalog.target(target_id)
        variant = catalog.variant(target_id, str(kwargs["variant_id"]))
        files = {item.install_name: install / item.install_name for item in variant.files}
        return ResolvedReleaseTarget(
            target, variant, install, MappingProxyType(files), catalog.chowder_version
        )

    monkeypatch.setattr(onnx_cuda_runtime, "resolve_release_target", _resolve)
    return calls


def test_selects_the_managed_runtime_on_a_matching_cuda_host(host: list[str], tmp_path: Path):
    selection = onnx_cuda_runtime.select_onnx_runtime_library()

    assert host == [onnx_cuda_runtime.TARGET]
    assert selection.library == str(tmp_path / "install" / "libonnxruntime.so.1.26.0")
    assert selection.reason is None
    assert selection.managed == {
        "target": onnx_cuda_runtime.TARGET,
        "variant": "linux-x86_64",
        "catalog_version": "0.0.1",
        "provider_sha256": hashlib.sha256(_PROVIDER).hexdigest(),
    }


def test_a_caller_chosen_ort_dylib_path_is_authoritative(
    host: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    custom = tmp_path / "custom.so"
    custom.write_bytes(_WHEEL_LIBRARY)
    monkeypatch.setenv("ORT_DYLIB_PATH", str(custom))

    selection = onnx_cuda_runtime.select_onnx_runtime_library()

    assert host == []
    assert selection.library is None
    assert selection.reason == "ORT_DYLIB_PATH was chosen by the caller"


@pytest.mark.parametrize(
    ("variable", "value", "reason"),
    [
        (onnx_cuda_runtime.DISABLE_ENV_VAR, "0", "CHOWDER_MANAGED_ONNX_CUDA_RUNTIME is off"),
        ("CHOWDER_ACCEL", "cpu", "CHOWDER_ACCEL=cpu"),
    ],
)
def test_opt_outs_stop_before_any_artifact_access(
    host: list[str], monkeypatch: pytest.MonkeyPatch, variable: str, value: str, reason: str
):
    monkeypatch.setenv(variable, value)

    selection = onnx_cuda_runtime.select_onnx_runtime_library()

    assert host == []
    assert (selection.library, selection.reason) == (None, reason)


def test_a_release_without_the_target_keeps_the_wheel(
    host: list[str], monkeypatch: pytest.MonkeyPatch
):
    catalog = _catalog(with_target=False)
    monkeypatch.setattr(onnx_cuda_runtime, "release_catalog", lambda: catalog)

    selection = onnx_cuda_runtime.select_onnx_runtime_library()

    assert host == []
    assert selection.reason == "this release has no managed ONNX Runtime CUDA runtime"


def test_another_platform_keeps_the_wheel(host: list[str], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        onnx_cuda_runtime, "current_host_selectors", lambda: {"os": "macos", "arch": "arm64"}
    )

    selection = onnx_cuda_runtime.select_onnx_runtime_library()

    assert host == []
    assert selection.reason == "no managed ONNX Runtime CUDA runtime for this platform"


def test_a_host_without_a_visible_device_never_downloads(
    host: list[str], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(accel, "_cuda_device_count", lambda: 0)

    selection = onnx_cuda_runtime.select_onnx_runtime_library()

    assert host == []
    assert selection.reason == "no visible CUDA device"


def test_a_different_wheel_build_keeps_the_wheel(host: list[str], monkeypatch: pytest.MonkeyPatch):
    catalog = _catalog(runtime_bytes=b"the build the managed runtime was produced from")
    monkeypatch.setattr(onnx_cuda_runtime, "release_catalog", lambda: catalog)

    selection = onnx_cuda_runtime.select_onnx_runtime_library()

    assert host == []
    assert selection.library is None
    assert "differs from the build" in str(selection.reason)


def test_resolution_failure_falls_back_without_raising(
    host: list[str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    def _fail(target_id: str, **_kwargs: object) -> ResolvedReleaseTarget:
        host.append(target_id)
        raise ArtifactResolutionError("source unavailable")

    monkeypatch.setattr(onnx_cuda_runtime, "resolve_release_target", _fail)

    with caplog.at_level("INFO", logger=onnx_cuda_runtime.__name__):
        selection = onnx_cuda_runtime.select_onnx_runtime_library()

    assert host == [onnx_cuda_runtime.TARGET]
    assert selection.library is None
    assert selection.reason == "managed runtime unavailable: source unavailable"
    assert "source unavailable" in caplog.text


def test_query_cancellation_propagates(host: list[str], monkeypatch: pytest.MonkeyPatch):
    def _cancel(target_id: str, **_kwargs: object) -> ResolvedReleaseTarget:
        raise QueryCancelledError("cancelled")

    monkeypatch.setattr(onnx_cuda_runtime, "resolve_release_target", _cancel)

    with pytest.raises(QueryCancelledError):
        onnx_cuda_runtime.select_onnx_runtime_library()


def _native_identity(library: str | None) -> str:
    return json.dumps(
        {
            "version": "1.26.0",
            "build_info": "ORT Build Info: git-commit-id=8c546c37b4",
            "available_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "library_path": library,
        }
    )


def test_runtime_identity_configures_the_selected_library_before_loading(
    host: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import chowder._native as native

    managed = tmp_path / "install" / "libonnxruntime.so.1.26.0"
    managed.write_bytes(_WHEEL_LIBRARY)
    events: list[tuple[str, str | None]] = []

    def _configure(path: str) -> None:
        events.append(("configure", path))

    def _identity() -> str:
        events.append(("identity", None))
        return _native_identity(str(managed))

    monkeypatch.setattr(native, "configure_onnx_runtime_library", _configure, raising=False)
    monkeypatch.setattr(native, "onnx_runtime_identity", _identity, raising=False)
    onnx_identity.runtime_identity.cache_clear()
    try:
        identity = onnx_identity.runtime_identity()
    finally:
        onnx_identity.runtime_identity.cache_clear()

    assert events == [("configure", str(managed)), ("identity", None)]
    assert identity.library_path == str(managed.resolve())
    assert identity.library_sha256 == hashlib.sha256(_WHEEL_LIBRARY).hexdigest()
    assert identity.managed_cuda_runtime is not None
    assert identity.fingerprint_material()["managed_cuda_runtime"] == identity.managed_cuda_runtime


def test_runtime_identity_reports_the_library_actually_loaded(
    host: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import chowder._native as native

    already_loaded = Path(str(_ort._discovered))
    monkeypatch.setattr(native, "configure_onnx_runtime_library", lambda _path: None, raising=False)
    monkeypatch.setattr(
        native,
        "onnx_runtime_identity",
        lambda: _native_identity(str(already_loaded)),
        raising=False,
    )
    onnx_identity.runtime_identity.cache_clear()
    try:
        identity = onnx_identity.runtime_identity()
    finally:
        onnx_identity.runtime_identity.cache_clear()

    # ONNX Runtime was loaded before the selection could take effect: the wheel is what runs.
    assert identity.library_path == str(already_loaded.resolve())
    assert identity.managed_cuda_runtime is None


def test_native_library_configuration_is_idempotent_but_rejects_conflicts():
    # A fresh process, and no ONNX Runtime use after configuring, so nothing is loaded.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from chowder._native import configure_onnx_runtime_library
configure_onnx_runtime_library('/managed/libonnxruntime.so.1.26.0')
configure_onnx_runtime_library('/managed/libonnxruntime.so.1.26.0')
try:
    configure_onnx_runtime_library('/other/libonnxruntime.so.1.26.0')
except RuntimeError as error:
    assert 'already configured' in str(error)
else:
    raise AssertionError('conflicting library silently accepted')
""",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
