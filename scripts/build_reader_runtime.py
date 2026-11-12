"""Build the candidate reader-only FFmpeg profile from verified upstream archives.

This is a qualification build, not a publisher. Uses upstream Meson/Ninja and
FFmpeg configure/make without decoder patches.
Does not alter an existing prefix.
Run with the isolated tool environment (meson 1.9.1, ninja 1.13.0 on PATH).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

SOURCES = {
    "ffmpeg": (
        "ffmpeg-8.1.2",
        "464beb5e7bf0c311e68b45ae2f04e9cc2af88851abb4082231742a74d97b524c",
        "https://ffmpeg.org/releases/ffmpeg-8.1.2.tar.xz",
    ),
    "dav1d": (
        "dav1d-1.5.3",
        "732010aa5ef461fa93355ed2c6c5fedb48ddc4b74e697eaabe8907eaeb943011",
        "https://downloads.videolan.org/pub/videolan/dav1d/1.5.3/dav1d-1.5.3.tar.xz",
    ),
    "jpeg": (
        "libjpeg-turbo-3.1.4.1",
        "ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022",
        "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz",
    ),
    "nvcodec": (
        "nv-codec-headers-e844e5b26f46bb77479f063029595293aa8f812d",
        "42d72fbcca46e05a1c05a79f1cda1fedd68ba686b21adf917e05d908153645d9",
        "https://github.com/FFmpeg/nv-codec-headers/archive/e844e5b26f46bb77479f063029595293aa8f812d.tar.gz",
    ),
}

# This pinned revision has no standalone LICENSE. Each header carries its own
# copyright/permission notice; ship the exact headers instead of synthesizing one.
NVCODEC_NOTICE_HEADERS = (
    "dynlink_cuda.h",
    "dynlink_cuviddec.h",
    "dynlink_loader.h",
    "dynlink_nvcuvid.h",
    "nvEncodeAPI.h",
)


def copy_nvcodec_notices(source: Path, destination: Path) -> None:
    headers = Path("include/ffnvcodec")
    (destination / headers).mkdir(parents=True)
    for name in NVCODEC_NOTICE_HEADERS:
        shutil.copy2(source / headers / name, destination / headers / name)


def verified_archive(path: Path, expected: str) -> Path:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"source checksum mismatch: {path}")
    return path.resolve()


def runtime_environment(prefix: Path, system: str, macos_target: str) -> dict[str, str]:
    """Build/repair environment only; installed wheels must work without it."""
    environment = {
        "FFMPEG_DIR": str(prefix),
        "PKG_CONFIG_LIBDIR": str(prefix / "lib/pkgconfig"),
        "PKG_CONFIG_PATH": str(prefix / "lib/pkgconfig"),
        "TURBOJPEG_DYNAMIC": "1",
    }
    if system == "Darwin":
        environment["MACOSX_DEPLOYMENT_TARGET"] = macos_target
        environment["DYLD_LIBRARY_PATH"] = str(prefix / "lib")
    else:
        # pkg-config controls compilation, but wheel repair resolves transitive
        # libraries through the loader search path. Do not select system dav1d.
        environment["LD_LIBRARY_PATH"] = str(prefix / "lib")
    return environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--dav1d", type=Path)
    parser.add_argument("--jpeg", type=Path)
    parser.add_argument("--nvcodec", type=Path)
    parser.add_argument("--download", action="store_true", help="fetch the pinned source archives")
    parser.add_argument("--work-parent", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, help="append KEY=VALUE build environment lines")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--macos-target", default="11.0")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    system = platform.system()
    if system not in {"Darwin", "Linux"}:
        parser.error("this qualification profile currently covers macOS and Linux")
    supplied = [getattr(args, name) is not None for name in SOURCES]
    if (args.download and any(supplied)) or (not args.download and not all(supplied)):
        parser.error("provide all pinned archives, or --download without archive arguments")
    if args.download:
        downloads = Path(tempfile.mkdtemp(prefix="chowder-reader-sources-", dir=args.work_parent))
        for name, spec in SOURCES.items():
            destination = downloads / spec[2].rsplit("/", 1)[1]
            # Use curl's established redirect/retry behavior; verify the exact
            # source checksum below before extracting or executing anything.
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--retry",
                    "3",
                    "--output",
                    str(destination),
                    spec[2],
                ],
                check=True,
            )
            setattr(args, name, destination)
    archives = {
        name: verified_archive(getattr(args, name), spec[1]) for name, spec in SOURCES.items()
    }
    # Never overwrite or clean a user's prefix, even after an interrupted build.
    work = Path(tempfile.mkdtemp(prefix="chowder-reader-runtime-", dir=args.work_parent))
    prefix = work / "prefix"
    source = work / "source"
    source.mkdir()
    print(f"Qualification work directory: {work}", flush=True)
    for archive in archives.values():
        with tarfile.open(archive) as bundle:
            bundle.extractall(source, filter="data")

    env = os.environ.copy()
    # Prevent Homebrew/system optional libraries from changing the closure.
    env["PKG_CONFIG_LIBDIR"] = str(prefix / "lib/pkgconfig")
    env["PKG_CONFIG_PATH"] = str(prefix / "lib/pkgconfig")
    env["SOURCE_DATE_EPOCH"] = "0"
    if system == "Darwin":
        env["MACOSX_DEPLOYMENT_TARGET"] = args.macos_target
        flags = f"-mmacosx-version-min={args.macos_target}"
        env["CFLAGS"] = flags
        env["LDFLAGS"] = flags

    commands: list[list[str]] = []

    def run(command: list[str], cwd: Path = work) -> None:
        commands.append(command)
        (work / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        subprocess.run(command, cwd=cwd, env=env, check=True)

    jpeg_build = work / "jpeg-build"
    run(
        [
            "cmake",
            "-S",
            str(source / SOURCES["jpeg"][0]),
            "-B",
            str(jpeg_build),
            "-G",
            "Ninja",
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
            "-DCMAKE_INSTALL_DEFAULT_LIBDIR=lib",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DENABLE_SHARED=ON",
            "-DENABLE_STATIC=OFF",
            "-DWITH_TURBOJPEG=ON",
            "-DREQUIRE_SIMD=ON",
            *([f"-DCMAKE_OSX_DEPLOYMENT_TARGET={args.macos_target}"] if system == "Darwin" else []),
        ]
    )
    run(["cmake", "--build", str(jpeg_build), "--parallel", str(args.jobs)])
    run(["cmake", "--install", str(jpeg_build)])

    dav1d = source / SOURCES["dav1d"][0]
    run(
        [
            "meson",
            "setup",
            str(work / "dav1d-build"),
            str(dav1d),
            f"--prefix={prefix}",
            "--libdir=lib",
            "--buildtype=release",
            "--default-library=shared",
            "--wrap-mode=nodownload",
            "-Denable_tools=false",
            "-Denable_tests=false",
        ]
    )
    run(["ninja", "-C", str(work / "dav1d-build"), f"-j{args.jobs}", "install"])

    if system == "Linux":
        # Header-only upstream interface; load NVIDIA's system driver at runtime.
        # No CUDA toolkit, compiler or NVIDIA shared libraries are bundled.
        run(["make", "install", f"PREFIX={prefix}"], source / SOURCES["nvcodec"][0])

    build = work / "ffmpeg-build"
    build.mkdir()
    configure = [
        str(source / SOURCES["ffmpeg"][0] / "configure"),
        f"--prefix={prefix}",
        "--enable-shared",
        "--disable-static",
        "--disable-autodetect",
        "--disable-gpl",
        "--disable-nonfree",
        "--disable-version3",
        "--disable-programs",
        "--disable-doc",
        "--disable-debug",
        "--disable-avdevice",
        "--disable-network",
        "--disable-protocols",
        "--disable-encoders",
        "--disable-muxers",
        "--enable-encoder=mjpeg,png",
        "--enable-libdav1d",
        "--enable-zlib",
        "--enable-bzlib",
        "--enable-iconv",
        "--enable-pthreads",
    ]
    if system == "Darwin":
        configure += [
            "--cc=clang",
            "--install-name-dir=@rpath",
            # The Darwin SDK supplies iconv separately from libc.
            "--extra-libs=-liconv",
            f"--extra-cflags=-mmacosx-version-min={args.macos_target}",
            f"--extra-ldflags=-mmacosx-version-min={args.macos_target}",
        ]
    else:
        configure += ["--enable-ffnvcodec", "--enable-nvdec"]
    run(configure, build)
    run(["make", f"-j{args.jobs}"], build)
    run(["make", "install"], build)

    notices = prefix / "share/chowder-native-reader"
    notices.mkdir(parents=True)
    for name, spec in SOURCES.items():
        destination = notices / name
        destination.mkdir()
        for license_file in (source / spec[0]).glob("COPYING*"):
            shutil.copy2(license_file, destination)
        if name == "jpeg":
            for filename in ("LICENSE.md", "README.ijg"):
                shutil.copy2(source / spec[0] / filename, destination)
        if name == "nvcodec":
            copy_nvcodec_notices(source / spec[0], destination)
        # Retain the exact unmodified corresponding sources for release delivery.
        # Offline inputs may have arbitrary local names. Preserve a canonical
        # archive name in the distribution so wheel delivery is independent of
        # how the developer named the downloaded file.
        shutil.copy2(archives[name], destination / Path(urlsplit(spec[2]).path).name)
    shutil.copy2(build / "config.h", notices / "ffmpeg-config.h")
    shutil.copy2(build / "ffbuild/config.mak", notices / "ffmpeg-config.mak")
    record = {
        "profile": "reader-qualification-v2",
        "status": "not release-qualified",
        "sources": SOURCES,
        "commands": commands,
        "system": system,
        "machine": platform.machine(),
        "macos_target": args.macos_target if system == "Darwin" else None,
        "tools": {
            tool: subprocess.run(
                [tool, "--version"], env=env, check=True, capture_output=True, text=True
            ).stdout
            for tool in (
                "clang" if system == "Darwin" else "cc",
                "meson",
                "ninja",
                "make",
                "pkg-config",
                "cmake",
            )
        },
        "libraries": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (prefix / "lib").iterdir()
            if path.is_file()
            and not path.is_symlink()
            and (path.suffix == ".dylib" or ".so" in path.suffixes)
        },
    }
    (notices / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    build_env = runtime_environment(prefix, system, args.macos_target)
    if args.env_file is not None:
        if any("\n" in value or "\r" in value for value in build_env.values()):
            raise ValueError("build environment values must be single-line paths")
        with args.env_file.open("a") as output:
            output.writelines(f"{key}={value}\n" for key, value in build_env.items())
    print(f"FFMPEG_DIR={prefix}", flush=True)


if __name__ == "__main__":
    main()
