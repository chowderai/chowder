#!/usr/bin/env bash
# Build Chowder's Linux ABI3 wheel inside a manylinux_2_28 container, so the wheel installs on
# glibc 2.28+ hosts (Ubuntu 20.04+, Debian 11+, RHEL/Alma/Rocky 8+). The host build in ci.yml runs
# on Ubuntu 24.04 and is tagged manylinux_2_39, which pip refuses on Ubuntu 22.04 and Debian 12.
#
# Run inside the pinned image (see .github/workflows/wheel-manylinux.yml), with the repository
# mounted at $CHOWDER_REPO:
#
#   docker run --rm -v "$PWD:/io" -v "$PWD/.manylinux-cache:/cache" \
#     quay.io/pypa/manylinux_2_28_x86_64:2026.10.03-1@sha256:39df0042d5cc900b085aa25a0659368b42a0006c54c474299b785b44c1b4ff82 \
#     /io/tools/build_manylinux_wheel.sh
#
# Nothing is uploaded anywhere; the wheel lands in $CHOWDER_WHEEL_OUT.
set -euo pipefail

repo="${CHOWDER_REPO:-/io}"
cache="${CHOWDER_CACHE:-/cache}"
out="${CHOWDER_WHEEL_OUT:-$repo/dist-manylinux}"
jobs="${CHOWDER_JOBS:-4}"
python=/opt/python/cp312-cp312/bin/python3.12
uv_version=0.9.26
cmake_version=3.31.6
patchelf_version=0.17.2.4

# Build tools. nasm is in AppStream on EL8 (the FFmpeg and dav1d assemblers); clang-devel gives
# bindgen its libclang. All Cargo dependencies resolve from the public registry.
dnf install -y nasm zlib-devel bzip2-devel clang-devel pkgconf-pkg-config git unzip \
  >/dev/null || dnf --enablerepo=powertools install -y nasm zlib-devel bzip2-devel clang-devel \
  pkgconf-pkg-config git unzip >/dev/null

"$python" -m pip install --quiet "uv==$uv_version"
uv="$(dirname "$python")/uv"
export UV_PYTHON="$python" UV_CACHE_DIR="$cache/uv"
"$uv" tool install --quiet "patchelf==$patchelf_version"
export PATH="$HOME/.local/bin:$PATH"

export CARGO_HOME="$cache/cargo" RUSTUP_HOME="$cache/rustup"
if ! command -v "$CARGO_HOME/bin/cargo" >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain none --no-modify-path
fi
export PATH="$CARGO_HOME/bin:$PATH"
cd "$repo"
# rust-toolchain.toml selects (and installs) the pinned Rust release.
rustc --version
"$python" scripts/check_package_licenses.py --check-source

# The checksum-pinned FFmpeg/dav1d/TurboJPEG prefix, built here so its libraries target glibc 2.28.
# A cached prefix is reused only while its recipe is unchanged: the pinned sources and build steps
# (scripts/build_reader_runtime.py), the build tools, and the container's compiler and OS. The
# workflow also keys its cache on the recipe, but a persistent local cache needs this check itself:
# without it, changed pins would reuse the old libraries and fail the source check after the build.
reader="$cache/reader"
recipe="$( { sha256sum scripts/build_reader_runtime.py
             echo "meson==1.9.1 ninja==1.13.0 cmake==$cmake_version"
             gcc --version | head -n 1
             cat /etc/os-release; } | sha256sum | cut -d' ' -f1 )"
if [ ! -f "$reader/build.env" ] || [ "$(cat "$reader/recipe.sha256" 2>/dev/null)" != "$recipe" ]; then
  rm -rf "$reader"
  mkdir -p "$reader"
  "$uv" run --no-project --with meson==1.9.1 --with ninja==1.13.0 --with "cmake==$cmake_version" \
    python scripts/build_reader_runtime.py --download --work-parent "$reader" --jobs "$jobs" \
    --env-file "$reader/build.env.partial"
  # Keep only the installed prefix (with its source/notice bundle); drop sources and build trees.
  for work in "$reader"/chowder-reader-runtime-*; do rm -rf "$work/source"; done
  rm -rf "$reader"/chowder-reader-sources-*
  mv "$reader/build.env.partial" "$reader/build.env"
  # Written last: a prefix whose build was interrupted has no fingerprint and is rebuilt.
  echo "$recipe" > "$reader/recipe.sha256"
fi
while IFS= read -r assignment; do export "$assignment"; done < "$reader/build.env"

# Wheel repair can rewrite a hard-linked Cargo artifact, so a repeated build would reuse an
# extension that references the previous wheel's renamed libraries (README.md).
# Relink the package before every build.
cargo clean --release -p chowder
# Maturin's PEP 517 frontend defaults to --compatibility off; pass it as separate tokens.
rm -rf "$out"
MATURIN_PEP517_ARGS="--locked --strip --auditwheel=repair --compatibility manylinux_2_28" \
  "$uv" build --wheel --out-dir "$out"
wheel="$(find "$out" -maxdepth 1 -type f -name '*.whl')"
case "$wheel" in
  *-cp312-abi3-manylinux_2_28_x86_64.whl) ;;
  *) echo "expected one cp312-abi3 manylinux_2_28 wheel, got: $wheel" >&2; exit 1 ;;
esac
unzip -p "$wheel" chowder/runtime/release-manifest.json | cmp - python/chowder/runtime/release-manifest.json
auditwheel show "$wheel"
"$python" scripts/check_linux_wheel.py "$wheel" --runtime-prefix "$FFMPEG_DIR"
"$python" scripts/check_reader_sources.py "$wheel"
"$python" scripts/check_package_licenses.py "$wheel"
ls -l "$wheel"
