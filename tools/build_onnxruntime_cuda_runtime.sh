#!/usr/bin/env bash
# Build Chowder's ONNX Runtime CUDA runtime: the pinned onnxruntime-gpu release with the cuDNN
# frontend Conv plan cache (vendor/onnxruntime/patches/cuda-conv-plan-cache-v1.patch) compiled into
# its CUDA execution provider. See vendor/onnxruntime/PROVENANCE.txt.
#
# Only libonnxruntime_providers_cuda.so is compiled. The core runtime and the provider bridge are
# copied unchanged from the pinned onnxruntime-gpu wheel, whose hash uv.lock records, so the CPU
# execution provider and every non-CUDA path stay byte-identical to the wheel Chowder installs.
# The provider is built the way upstream builds the wheel's (tools/ci_build/github/linux/
# build_linux_python_package.sh at the pinned commit, CUDA 12.8): the same CUDA toolkit, the same
# architecture list, LTO and the same CMake options, on the same glibc 2.28 baseline.
#
# Run inside the pinned image, with the repository mounted at $CHOWDER_REPO:
#
#   docker run --rm --cpuset-cpus 0-23 -v "$PWD:/io:ro" -v "$PWD/.ort-cache:/cache" \
#     -v "$PWD/dist-ort:/out" \
#     nvidia/cuda:12.8.1-cudnn-devel-rockylinux8@sha256:80363de3c9cb2f4fe4b5cfba921e74d80456914757dbfecdb05f72a6174c9a2d \
#     /io/tools/build_onnxruntime_cuda_runtime.sh
#
# The cache keeps the ONNX Runtime checkout, its fetched dependencies and the CMake build tree
# between runs; a full build of the provider takes about an hour on 16 cores. The runtime directory lands in $CHOWDER_ORT_OUT;
# stage it locally with tools/package_runtime_artifact.py --target runtime.onnxruntime-cuda.
# Nothing is uploaded by this script.
set -euo pipefail

repo="${CHOWDER_REPO:-/io}"
cache="${CHOWDER_CACHE:-/cache}"
out="${CHOWDER_ORT_OUT:-/out}"
jobs="${CHOWDER_JOBS:-$(nproc)}"

ort_version=1.26.0
ort_commit=8c546c37b43caaca1fa25db430dab94b901cf277
# Upstream's CUDA 12.8 wheel list (build_linux_python_package.sh). The stock provider carries
# exactly this SASS/PTX set, so every device selects the same kernel image from either provider.
cuda_archs="60-real;70-real;75-real;80-real;86-real;90a-real;90-virtual"
wheel_name=onnxruntime_gpu-1.26.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
wheel_url="https://files.pythonhosted.org/packages/94/fd/59bee7cffaa435da44fefdeb63e29c61de4dbfa4b279852f59cd02c042ae/$wheel_name"
wheel_sha256=3c01119ed4d9449d60367fa8ccffcd02bd3fe736754284e4b198d131f54edad6
cmake_version=3.31.6
ninja_version=1.11.1.4
patchelf_version=0.17.2.4
patch="$repo/vendor/onnxruntime/patches/cuda-conv-plan-cache-v1.patch"

nvcc_version="$(/usr/local/cuda/bin/nvcc --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')"
if [ "$nvcc_version" != "12.8" ]; then
  echo "expected the CUDA 12.8 toolkit of the pinned image, found $nvcc_version" >&2
  exit 1
fi

# gcc-toolset-14 is the compiler of upstream's manylinux_2_28 build image.
dnf install -y gcc-toolset-14 python3.12 python3.12-pip git patch unzip >/dev/null
# shellcheck disable=SC1091
source /opt/rh/gcc-toolset-14/enable
python3.12 -m venv "$cache/venv"
"$cache/venv/bin/pip" install --quiet "cmake==$cmake_version" "ninja==$ninja_version" \
  "patchelf==$patchelf_version" numpy packaging
export PATH="$cache/venv/bin:$PATH"

src="$cache/onnxruntime"
if [ ! -d "$src/.git" ]; then
  git clone --quiet --filter=blob:none --no-checkout https://github.com/microsoft/onnxruntime.git "$src"
fi
git -C "$src" fetch --quiet origin "refs/tags/v$ort_version:refs/tags/v$ort_version"
git -C "$src" checkout --quiet --force "v$ort_version"
git -C "$src" clean -fdq
if [ "$(git -C "$src" rev-parse HEAD)" != "$ort_commit" ]; then
  echo "tag v$ort_version does not resolve to the pinned commit $ort_commit" >&2
  exit 1
fi
git -C "$src" apply --check "$patch"
git -C "$src" apply "$patch"

# The provider and nothing else; tests and Python bindings are not part of the artifact.
python3.12 "$src/tools/ci_build/build.py" \
  --build_dir "$cache/build" --config Release --build_shared_lib --parallel "$jobs" \
  --skip_tests --skip_submodule_sync --allow_running_as_root --cmake_generator Ninja \
  --use_binskim_compliant_compile_flags --enable_lto \
  --use_cuda --cuda_version=12.8 --cuda_home=/usr/local/cuda-12.8 --cudnn_home=/usr --nvcc_threads=1 \
  --cmake_extra_defines "CMAKE_CUDA_ARCHITECTURES=$cuda_archs" onnxruntime_USE_FPA_INTB_GEMM=OFF \
  onnxruntime_BUILD_UNIT_TESTS=OFF \
  --target onnxruntime_providers_cuda
built="$cache/build/Release/libonnxruntime_providers_cuda.so"

wheel="$cache/$wheel_name"
if [ ! -f "$wheel" ] || ! echo "$wheel_sha256  $wheel" | sha256sum --check --status; then
  curl --proto '=https' --tlsv1.2 -fsSL -o "$wheel.part" "$wheel_url"
  mv "$wheel.part" "$wheel"
fi
echo "$wheel_sha256  $wheel" | sha256sum --check --status
stock="$cache/wheel"
rm -rf "$stock"
mkdir -p "$stock"
unzip -q "$wheel" 'onnxruntime/capi/*.so*' onnxruntime/LICENSE onnxruntime/ThirdPartyNotices.txt -d "$stock"
capi="$stock/onnxruntime/capi"

# The patched provider must link exactly what the stock one links and carry the same kernel images.
# Each listing must be nonempty, so a tool failure cannot make two empty lists compare equal.
nonempty() { local out; out="$("$@")"; [ -n "$out" ] || { echo "empty listing: $*" >&2; exit 1; }; echo "$out"; }
needed() { nonempty readelf -d "$1" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | sort; }
elves() { nonempty /usr/local/cuda/bin/cuobjdump "--list-$2" "$1" | sed -E 's/.*\.(sm_[0-9a-z]+)\..*/\1/' | sort -u; }
for lib in "$built" "$capi/libonnxruntime_providers_cuda.so"; do
  [ -n "$(needed "$lib")" ] && [ -n "$(elves "$lib" elf)" ] && [ -n "$(elves "$lib" ptx)" ] || {
    echo "cannot list the libraries or kernel images of $lib" >&2
    exit 1
  }
done
if [ "$(needed "$built")" != "$(needed "$capi/libonnxruntime_providers_cuda.so")" ]; then
  diff <(needed "$capi/libonnxruntime_providers_cuda.so") <(needed "$built") >&2 || true
  echo "patched provider links a different library set than the stock provider" >&2
  exit 1
fi
for kind in elf ptx; do
  if [ "$(elves "$built" "$kind")" != "$(elves "$capi/libonnxruntime_providers_cuda.so" "$kind")" ]; then
    echo "patched provider $kind architectures differ from the stock provider" >&2
    exit 1
  fi
done

rm -rf "$out/onnxruntime-cuda"
mkdir -p "$out/onnxruntime-cuda"
dest="$out/onnxruntime-cuda"
cp "$capi/libonnxruntime.so.$ort_version" "$capi/libonnxruntime_providers_shared.so" "$dest/"
strip --strip-unneeded -o "$dest/libonnxruntime_providers_cuda.so" "$built"
# CMake leaves a build-tree RUNPATH; the stock provider has none and finds the CUDA libraries that
# Chowder preloads from the [cuda] wheels by SONAME.
patchelf --remove-rpath "$dest/libonnxruntime_providers_cuda.so"
if readelf -d "$dest/libonnxruntime_providers_cuda.so" | grep -q -E "R(UN)?PATH"; then
  echo "patched provider still carries a RUNPATH" >&2
  exit 1
fi
cp "$stock/onnxruntime/LICENSE" "$dest/LICENSE.onnxruntime"
cp "$stock/onnxruntime/ThirdPartyNotices.txt" "$dest/ThirdPartyNotices.onnxruntime.txt"

cmake_value() { sed -n "s/^$1:[A-Z]*=//p" "$cache/build/Release/CMakeCache.txt"; }
cat > "$dest/build-info.json" <<EOF
{
  "onnxruntime_version": "$ort_version",
  "onnxruntime_commit": "$ort_commit",
  "patch": "$(basename "$patch")",
  "patch_sha256": "$(sha256sum "$patch" | cut -d' ' -f1)",
  "wheel": "$wheel_name",
  "wheel_sha256": "$wheel_sha256",
  "cuda_toolkit": "$nvcc_version",
  "cudnn_headers": "$(sed -n 's/#define CUDNN_\(MAJOR\|MINOR\|PATCHLEVEL\) //p' /usr/include/cudnn_version.h | paste -sd.)",
  "compiler": "$(gcc --version | head -1)",
  "cmake": {
    "CMAKE_BUILD_TYPE": "$(cmake_value CMAKE_BUILD_TYPE)",
    "CMAKE_CUDA_ARCHITECTURES": "$cuda_archs",
    "onnxruntime_USE_FPA_INTB_GEMM": "$(cmake_value onnxruntime_USE_FPA_INTB_GEMM)",
    "onnxruntime_ENABLE_LTO": "$(cmake_value onnxruntime_ENABLE_LTO)"
  }
}
EOF
(cd "$dest" && sha256sum -- * > SHA256SUMS)
cat "$dest/SHA256SUMS"
echo "BUILD_DONE $dest"
