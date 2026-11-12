"""Cross-platform packaging contracts for the managed llama-server artifact."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _load_tool() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "tools" / "package_runtime_artifact.py"
    spec = importlib.util.spec_from_file_location("_package_runtime_artifact_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def packager() -> ModuleType:
    return _load_tool()


def test_catalog_validation_accepts_only_the_packaged_release_closure(
    packager: ModuleType,
) -> None:
    variant = packager.release_catalog().variant("runtime.llama-server", "macos-arm64")
    entry = {
        "llama_build": variant.metadata["llama_build"],
        "files": {
            item.install_name: {"sha256": item.sha256, "size": item.size} for item in variant.files
        },
    }

    assert packager._catalog_variant("macos-arm64", entry) == variant

    with pytest.raises(RuntimeError, match="does not match catalog llama_build"):
        packager._catalog_variant("macos-arm64", {**entry, "llama_build": 10500})
    changed = {**entry, "files": dict(entry["files"])}
    changed["files"]["llama-server"] = {"sha256": "different", "size": 1}
    with pytest.raises(RuntimeError, match="does not match the packaged release catalog"):
        packager._catalog_variant("macos-arm64", changed)


def test_fragment_bootstraps_a_new_build_from_the_staged_closure(packager: ModuleType) -> None:
    entry = {
        "llama_build": 10600,
        "llama_commit": "abc123",
        "cmake": {"GGML_BACKEND_DL": "ON"},
        "files": {
            "LICENSE.llama.cpp": {"sha256": "a" * 64, "size": 10},
            "libggml-metal.so": {"sha256": "b" * 64, "size": 20},
            "llama-server": {"sha256": "c" * 64, "size": 30},
        },
    }

    fragment = packager._fragment("macos-arm64", entry)

    variant = fragment["variant"]
    assert variant["metadata"] == {
        "llama_build": 10600,
        "llama_commit": "abc123",
        "cmake": {"GGML_BACKEND_DL": "ON"},
    }
    assert variant["selectors"] == {"os": "macos", "arch": "arm64"}
    assert [item["path"] for item in variant["files"]] == [
        (
            "artifacts/runtimes/llama-server/licenses"
            if name == "LICENSE.llama.cpp"
            else "artifacts/runtimes/llama-server/build-10600/macos-arm64"
        )
        + f"/sha256/{entry['files'][name]['sha256']}/{name}"
        for name in sorted(entry["files"])
    ]
    assert [item["role"] for item in variant["files"]] == [
        "license",
        "backend",
        "executable",
    ]


def test_staging_a_new_build_does_not_require_catalog_preapproval(
    packager: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entry = {
        "llama_build": 10600,
        "llama_commit": "abc123",
        "cmake": {},
        "files": {"llama-server": {"sha256": "c" * 64, "size": 30}},
    }
    written: dict[str, object] = {}
    monkeypatch.setattr(packager, "stage", lambda *_args: (tmp_path / "out", entry))
    monkeypatch.setattr(
        packager,
        "_catalog_variant",
        lambda *_args: pytest.fail("staging must not require catalog preapproval"),
    )
    monkeypatch.setattr(packager, "_write_json", lambda path, value: written.update(value))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "package_runtime_artifact.py",
            "--build-dir",
            str(tmp_path / "build"),
            "--platform",
            "macos-arm64",
            "--stage",
            str(tmp_path / "stage"),
        ],
    )

    assert packager.main() == 0
    assert written["variant"]["metadata"]["llama_build"] == 10600


def test_macos_needed_skips_only_a_dylib_identity(
    packager: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = """TARGET:
    @rpath/libself.dylib (compatibility version 0.0.0, current version 0.0.0)
    @rpath/libdependency.dylib (compatibility version 0.0.0, current version 0.0.0)
"""
    monkeypatch.setattr(packager, "_run_output", lambda args: output)
    assert packager._macos_needed(tmp_path / "libself.dylib") == ["@rpath/libdependency.dylib"]
    assert packager._macos_needed(tmp_path / "llama-server") == [
        "@rpath/libself.dylib",
        "@rpath/libdependency.dylib",
    ]


def test_macos_dylib_install_name_uses_compatibility_identity(
    packager: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = tmp_path / "libwhisper.1.8.3.dylib"
    monkeypatch.setattr(
        packager,
        "_run_output",
        lambda args: f"{binary}:\n@rpath/libwhisper.1.dylib\n",
    )

    assert packager._macos_dylib_install_name(binary) == "libwhisper.1.dylib"


def test_whisper_macos_staging_uses_dylib_install_names_and_includes_backends(
    packager: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    build_root = tmp_path / "build"
    build_dir = build_root / "bin"
    build_dir.mkdir(parents=True)
    license_path = tmp_path / "LICENSE"
    license_path.write_text("whisper license")
    sources = {
        build_root / "src" / "libwhisper.dylib": (
            "libwhisper.1.8.3.dylib",
            "libwhisper.1.dylib",
        ),
        build_root / "ggml" / "src" / "libggml.dylib": (
            "libggml.0.9.5.dylib",
            "libggml.0.dylib",
        ),
        build_root / "ggml" / "src" / "libggml-base.dylib": (
            "libggml-base.0.9.5.dylib",
            "libggml-base.0.dylib",
        ),
    }
    install_names: dict[str, str] = {}
    for link, (real_name, install_name) in sources.items():
        link.parent.mkdir(parents=True, exist_ok=True)
        real = link.parent / real_name
        real.write_bytes(real_name.encode())
        link.symlink_to(real.name)
        install_names[real_name] = install_name
    for name in ("libggml-cpu-apple_m1.so", "libggml-metal.so", "libggml-blas.so"):
        (build_dir / name).write_bytes(name.encode())

    relocated: list[str] = []
    monkeypatch.setattr(packager, "_validate_host", lambda *_args: None)
    monkeypatch.setattr(packager, "_source_license", lambda _build_dir: license_path)
    monkeypatch.setattr(
        packager,
        "_whisper_provenance",
        lambda _build_dir: {"whisper_cpp_version": "1.8.3", "ggml_version": "0.9.5"},
    )
    monkeypatch.setattr(packager, "_cmake_provenance", lambda _build_dir: {})
    monkeypatch.setattr(
        packager,
        "_macos_dylib_install_name",
        lambda path: install_names[path.name],
    )
    monkeypatch.setattr(
        packager,
        "_relocate_macos",
        lambda _out_dir, names: relocated.extend(names),
    )

    out_dir, entry = packager.stage_whisper(build_dir, "macos-arm64", tmp_path / "stage")

    expected = {
        "LICENSE.whisper.cpp",
        "libggml-base.0.dylib",
        "libggml-blas.so",
        "libggml-cpu-apple_m1.so",
        "libggml-metal.so",
        "libggml.0.dylib",
        "libwhisper.1.dylib",
    }
    assert set(entry["files"]) == expected
    assert set(path.name for path in out_dir.iterdir()) == expected
    assert set(relocated) == expected - {"LICENSE.whisper.cpp"}


def test_whisper_macos_fragment_uses_one_base_bundle_with_backend_roles(
    packager: ModuleType,
) -> None:
    entry = {
        "whisper_cpp_version": "1.8.3",
        "ggml_version": "0.9.5",
        "cmake": {"GGML_METAL": "ON"},
        "files": {
            "LICENSE.whisper.cpp": {"sha256": "a" * 64, "size": 10},
            "libggml-metal.so": {"sha256": "b" * 64, "size": 20},
            "libwhisper.1.dylib": {"sha256": "c" * 64, "size": 30},
        },
    }

    fragment = packager._fragment("macos-arm64", entry, packager.WHISPER_TARGET)

    assert fragment["target"] == packager.WHISPER_TARGET
    assert fragment["variant"]["selectors"] == {"os": "macos", "arch": "arm64"}
    assert [item["role"] for item in fragment["variant"]["files"]] == [
        "license",
        "backend",
        "library",
    ]
    assert all(
        "/whisper-cpp/1.8.3/macos-arm64/" in item["path"]
        for item in fragment["variant"]["files"]
        if item["role"] != "license"
    )


def test_macos_closure_includes_cpu_metal_blas_and_local_libraries(
    packager: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    names = (
        "llama-server",
        "libllama-server-impl.dylib",
        "libllama.dylib",
        "libggml-base.dylib",
        "libggml-cpu-apple_m1.so",
        "libggml-cpu-apple_m2_m3.so",
        "libggml-metal.so",
        "libggml-blas.so",
        "libggml-cuda.so",
    )
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    dependencies = {
        "llama-server": [
            "@rpath/libllama-server-impl.dylib",
            "/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation",
        ],
        "libllama-server-impl.dylib": ["@rpath/libllama.dylib"],
        "libllama.dylib": ["@rpath/libggml-base.dylib"],
        "libggml-cpu-apple_m1.so": ["@rpath/libggml-base.dylib"],
        "libggml-cpu-apple_m2_m3.so": ["@rpath/libggml-base.dylib"],
        "libggml-metal.so": ["@rpath/libggml-base.dylib"],
        "libggml-blas.so": ["@rpath/libggml-base.dylib"],
        "libggml-base.dylib": ["/usr/lib/libc++.1.dylib"],
    }
    monkeypatch.setattr(packager, "_macos_needed", lambda path: dependencies[path.name])

    closure = packager._collect_binary_closure(tmp_path, "macos-arm64")
    assert set(closure) == {
        "llama-server",
        "libllama-server-impl.dylib",
        "libllama.dylib",
        "libggml-base.dylib",
        "libggml-cpu-apple_m1.so",
        "libggml-cpu-apple_m2_m3.so",
        "libggml-metal.so",
        "libggml-blas.so",
    }
    assert "libggml-cuda.so" not in closure


def test_macos_closure_rejects_homebrew_dependencies(
    packager: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "llama-server").write_bytes(b"server")
    (tmp_path / "libggml-cpu-apple_m1.so").write_bytes(b"cpu")
    (tmp_path / "libggml-metal.so").write_bytes(b"metal")

    def dependencies(path: Path) -> list[str]:
        if path.name == "llama-server":
            return ["/opt/homebrew/opt/openssl@3/lib/libssl.3.dylib"]
        return []

    monkeypatch.setattr(packager, "_macos_needed", dependencies)
    with pytest.raises(RuntimeError, match="neither a macOS system library nor present"):
        packager._collect_binary_closure(tmp_path, "macos-arm64")


def test_macos_relocation_rewrites_load_commands_and_resigns(
    packager: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    names = ["llama-server", "libllama.dylib"]
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    relocated: set[str] = set()
    cleaned_rpath: set[str] = set()
    calls: list[list[str]] = []

    def needed(path: Path) -> list[str]:
        if path.name != "llama-server":
            return []
        if path.name in relocated:
            return ["@loader_path/libllama.dylib"]
        return ["/private/tmp/build/libllama.dylib"]

    def rpaths(path: Path) -> list[str]:
        return ["@loader_path"] if path.name in cleaned_rpath else ["/private/tmp/build"]

    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[:2] == ["install_name_tool", "-change"]:
            relocated.add(Path(args[-1]).name)
        if args[:2] == ["install_name_tool", "-add_rpath"]:
            cleaned_rpath.add(Path(args[-1]).name)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(packager, "_macos_needed", needed)
    monkeypatch.setattr(packager, "_macos_rpaths", rpaths)
    monkeypatch.setattr(packager, "_run_output", lambda args: "arm64\n")
    monkeypatch.setattr(subprocess, "run", run)

    packager._relocate_macos(tmp_path, names)
    assert [
        "install_name_tool",
        "-change",
        "/private/tmp/build/libllama.dylib",
        "@loader_path/libllama.dylib",
        str(tmp_path / "llama-server"),
    ] in calls
    assert any(
        call[:3] == ["install_name_tool", "-delete_rpath", "/private/tmp/build"] for call in calls
    )
    assert any(call[:3] == ["install_name_tool", "-add_rpath", "@loader_path"] for call in calls)
    assert ["codesign", "--verify", "--strict", str(tmp_path / "llama-server")] in calls


def _cuda_entry(packager: ModuleType) -> dict[str, object]:
    variant = packager.release_catalog().variant(packager.CUDA_TARGET, "linux-x86_64")
    return {
        "llama_build": variant.metadata["llama_build"],
        "llama_commit": variant.metadata["llama_commit"],
        "cuda_toolkit": variant.metadata["cuda_toolkit"],
        "cmake": dict(variant.metadata["cmake"]),
        "files": {
            item.install_name: {"sha256": item.sha256, "size": item.size} for item in variant.files
        },
    }


def test_cuda_artifact_root_separates_toolkit_majors_for_one_llama_build(
    packager: ModuleType,
) -> None:
    """A CUDA 13 backend is a different artifact for the same build and must not collide."""

    entry = _cuda_entry(packager)
    twelve = packager._artifact_root(packager.CUDA_TARGET, "linux-x86_64", entry)
    thirteen = packager._artifact_root(
        packager.CUDA_TARGET, "linux-x86_64", {**entry, "cuda_toolkit": "13.0.1"}
    )
    assert twelve.endswith("/llama-server/build-10454/cuda12-linux-x86_64")
    assert thirteen.endswith("/llama-server/build-10454/cuda13-linux-x86_64")
    # The build is the outer grouping for both targets: it is the ABI boundary the backend must
    # match, so a CUDA bundle never becomes a second build root beside its own server.
    server = packager._artifact_root(packager.SERVER_TARGET, "linux-x86_64", entry)
    assert server.endswith("/llama-server/build-10454/linux-x86_64")
    assert twelve.rsplit("/", 1)[0] == server.rsplit("/", 1)[0]


def test_cuda_fragment_matches_the_packaged_catalog_paths_exactly(packager: ModuleType) -> None:
    fragment = packager._fragment("linux-x86_64", _cuda_entry(packager), packager.CUDA_TARGET)
    variant = packager.release_catalog().variant(packager.CUDA_TARGET, "linux-x86_64")

    assert fragment["target"] == packager.CUDA_TARGET
    assert fragment["variant"]["metadata"]["cuda_toolkit"] == variant.metadata["cuda_toolkit"]
    assert [item["path"] for item in fragment["variant"]["files"]] == [
        item.path for item in variant.files
    ]
    # The backend is dlopened by path, never executed.
    assert all(item["executable"] is False for item in fragment["variant"]["files"])
    assert {item["role"] for item in fragment["variant"]["files"]} == {"backend", "license"}


def test_cuda_catalog_validation_rejects_a_backend_from_another_llama_build(
    packager: ModuleType,
) -> None:
    """The backend shares ggml's un-negotiated ABI with the server; a build skew must not ship."""

    entry = _cuda_entry(packager)
    packager._catalog_variant("linux-x86_64", entry, packager.CUDA_TARGET)
    with pytest.raises(RuntimeError, match="does not match catalog llama_build"):
        packager._catalog_variant(
            "linux-x86_64", {**entry, "llama_build": 99999}, packager.CUDA_TARGET
        )


def test_cuda_staging_requires_a_server_in_the_same_tree(
    packager: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Provenance is read from a co-built server, not from driftable git metadata."""

    monkeypatch.setattr(
        packager, "current_host_selectors", lambda: {"os": "linux", "arch": "x86_64"}
    )
    build_dir = tmp_path / "bin"
    build_dir.mkdir()
    with pytest.raises(RuntimeError, match=r"libggml-cuda\.so is missing"):
        packager.stage_cuda(build_dir, "linux-x86_64", tmp_path / "stage")

    (build_dir / "libggml-cuda.so").write_bytes(b"backend")
    with pytest.raises(RuntimeError, match="build the llama-server target too"):
        packager.stage_cuda(build_dir, "linux-x86_64", tmp_path / "stage")


def test_cuda_target_is_linux_only_and_cannot_be_staged_elsewhere(
    packager: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        packager, "current_host_selectors", lambda: {"os": "macos", "arch": "arm64"}
    )
    with pytest.raises(RuntimeError, match=r"cannot package runtime\.llama-cuda-backend"):
        packager._validate_host("linux-x86_64", packager.CUDA_TARGET)


def _onnxruntime_build(tmp_path: Path) -> Path:
    build = tmp_path / "onnxruntime-cuda"
    build.mkdir()
    for name in (
        "libonnxruntime.so.1.26.0",
        "libonnxruntime_providers_shared.so",
        "libonnxruntime_providers_cuda.so",
        "LICENSE.onnxruntime",
        "ThirdPartyNotices.onnxruntime.txt",
    ):
        (build / name).write_bytes(name.encode())
    info = {
        "onnxruntime_version": "1.26.0",
        "onnxruntime_commit": "8c546c37b43caaca1fa25db430dab94b901cf277",
        "patch": "cuda-conv-plan-cache-v1.patch",
        "patch_sha256": "c" * 64,
        "wheel": "onnxruntime_gpu-1.26.0-cp312-cp312-manylinux_2_28_x86_64.whl",
        "wheel_sha256": "d" * 64,
        "cuda_toolkit": "12.8",
        "cudnn_headers": "9.8.0",
        "compiler": "gcc (GCC) 14.2.1",
        "cmake": {"CMAKE_CUDA_ARCHITECTURES": "86-real;90a-real;90-virtual"},
    }
    (build / "build-info.json").write_text(
        json.dumps(info),
        encoding="utf-8",
    )
    return build


def test_onnxruntime_staging_writes_semantic_paths_and_roles(
    packager: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        packager, "current_host_selectors", lambda: {"os": "linux", "arch": "x86_64"}
    )
    monkeypatch.setattr(packager, "_run_output", lambda _args: " 0x1 (NEEDED) [libcudnn.so.9]\n")
    out_dir, entry = packager.stage_onnxruntime_cuda(
        _onnxruntime_build(tmp_path), "linux-x86_64", tmp_path / "stage"
    )

    fragment = packager._fragment("linux-x86_64", entry, packager.ORT_CUDA_TARGET)

    assert fragment["target"] == "runtime.onnxruntime-cuda"
    variant = fragment["variant"]
    assert variant["selectors"] == {"os": "linux", "arch": "x86_64"}
    assert variant["metadata"]["onnxruntime_commit"] == "8c546c37b43caaca1fa25db430dab94b901cf277"
    assert variant["metadata"]["cuda_toolkit"] == "12.8"
    files = {item["install_name"]: item for item in variant["files"]}
    assert {name: item["role"] for name, item in files.items()} == {
        "LICENSE.onnxruntime": "license",
        "ThirdPartyNotices.onnxruntime.txt": "license",
        "libonnxruntime.so.1.26.0": "runtime",
        "libonnxruntime_providers_cuda.so": "backend",
        "libonnxruntime_providers_shared.so": "library",
    }
    provider = files["libonnxruntime_providers_cuda.so"]
    assert provider["path"] == (
        "artifacts/runtimes/onnxruntime/1.26.0-cuda-conv-plan-cache-v1/cuda12-linux-x86_64/"
        f"sha256/{provider['sha256']}/libonnxruntime_providers_cuda.so"
    )
    license_file = files["LICENSE.onnxruntime"]
    assert license_file["path"] == (
        f"artifacts/runtimes/onnxruntime/licenses/sha256/{license_file['sha256']}/"
        "LICENSE.onnxruntime"
    )
    assert sorted(path.name for path in out_dir.iterdir()) == sorted(files)
    # The fragment must parse as a catalog variant the runtime would accept.
    from chowder.runtime.release_catalog import parse_release_catalog

    parse_release_catalog(
        json.dumps(
            {
                "format_version": 3,
                "chowder_version": fragment["chowder_version"],
                "targets": {fragment["target"]: {"kind": "runtime", "variants": [variant]}},
            }
        )
    )


def test_onnxruntime_staging_rejects_a_provider_with_a_runpath(
    packager: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        packager, "current_host_selectors", lambda: {"os": "linux", "arch": "x86_64"}
    )
    monkeypatch.setattr(packager, "_run_output", lambda _args: " 0x1d (RUNPATH) [/build/lib]\n")

    with pytest.raises(RuntimeError, match="RUNPATH"):
        packager.stage_onnxruntime_cuda(
            _onnxruntime_build(tmp_path), "linux-x86_64", tmp_path / "stage"
        )


def test_public_packager_rejects_upload_before_staging(packager, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        packager, "stage", lambda *_args: pytest.fail("must reject upload before staging")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "package_runtime_artifact.py",
            "--build-dir",
            str(tmp_path),
            "--platform",
            "macos-arm64",
            "--stage",
            str(tmp_path / "out"),
            "--upload",
        ],
    )
    with pytest.raises(SystemExit) as caught:
        packager.main()
    assert caught.value.code == 2
    assert "unrecognized arguments: --upload" in capsys.readouterr().err
