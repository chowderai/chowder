#!/usr/bin/env bash
# Reproduce Chowder's Qwen3-VL-Embedding-2B GGUF pair from the official Qwen weights.
#
# Usage:
#   tools/convert_qwen3_vl_embedding.sh /absolute/work-directory
#
# The work directory is intentionally retained: it contains the pinned source snapshot,
# converter checkout, F16 intermediate, and publishable artifacts needed for an audit.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
METADATA_FILE="${REPO_ROOT}/tools/model-provenance/qwen3-vl-embedding-2b/metadata.json"
CONVERTER_LOCK="${REPO_ROOT}/tools/requirements-qwen3-vl-convert.lock"

SOURCE_REPO="Qwen/Qwen3-VL-Embedding-2B"
SOURCE_REVISION="9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
SOURCE_WEIGHT_SHA256="c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1"
MAIN_Q4_SHA256="bb7b49ab3c30685ac708986d5627d1509c262411a14e3ad209f26647bba387e9"
MMPROJ_F16_SHA256="b786f9fbf1958a2dc19d996c4f773d685bd5642dfcefae1dcbec23a6e7cd4484"
LLAMA_REPO="https://github.com/ggml-org/llama.cpp.git"
LLAMA_REVISION="48d22e295e2b86b47366c16390794f3e05ba970a"

MAIN_F16="Qwen3-VL-Embedding-2B-F16.gguf"
MAIN_Q4="Qwen3-VL-Embedding-2B-Q4_K_M.gguf"
MMPROJ_F16="mmproj-Qwen3-VL-Embedding-2B-F16.gguf"

if [[ $# -ne 1 || -z "${1}" || "${1}" != /* || "${1}" == "/" ]]; then
    echo "usage: $0 /absolute/work-directory" >&2
    exit 2
fi

for command_name in cmake git hf shasum uv; do
    if ! command -v "${command_name}" >/dev/null 2>&1; then
        echo "required command not found: ${command_name}" >&2
        exit 2
    fi
done

WORK_DIR="${1}"
SOURCE_DIR="${WORK_DIR}/source"
LLAMA_DIR="${WORK_DIR}/llama.cpp"
CONVERTER_VENV="${WORK_DIR}/converter-venv"
ARTIFACT_DIR="${WORK_DIR}/artifacts"

mkdir -p "${WORK_DIR}" "${ARTIFACT_DIR}"

if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
    git clone --filter=blob:none --no-checkout "${LLAMA_REPO}" "${LLAMA_DIR}"
fi
git -C "${LLAMA_DIR}" fetch origin "${LLAMA_REVISION}"
git -C "${LLAMA_DIR}" checkout --detach "${LLAMA_REVISION}"

actual_llama_revision="$(git -C "${LLAMA_DIR}" rev-parse HEAD)"
if [[ "${actual_llama_revision}" != "${LLAMA_REVISION}" ]]; then
    echo "llama.cpp revision mismatch: ${actual_llama_revision}" >&2
    exit 1
fi

hf download "${SOURCE_REPO}" \
    --revision "${SOURCE_REVISION}" \
    --local-dir "${SOURCE_DIR}"

actual_weight_sha256="$(shasum -a 256 "${SOURCE_DIR}/model.safetensors" | awk '{print $1}')"
if [[ "${actual_weight_sha256}" != "${SOURCE_WEIGHT_SHA256}" ]]; then
    echo "official source weight checksum mismatch: ${actual_weight_sha256}" >&2
    exit 1
fi

if [[ ! -x "${CONVERTER_VENV}/bin/python" ]]; then
    uv venv --python 3.12 "${CONVERTER_VENV}"
fi
uv pip install \
    --python "${CONVERTER_VENV}/bin/python" \
    --index-strategy unsafe-best-match \
    --requirement "${LLAMA_DIR}/requirements/requirements-convert_hf_to_gguf.txt" \
    --constraint "${CONVERTER_LOCK}"

"${CONVERTER_VENV}/bin/python" "${LLAMA_DIR}/convert_hf_to_gguf.py" \
    "${SOURCE_DIR}" \
    --outtype f16 \
    --metadata "${METADATA_FILE}" \
    --outfile "${ARTIFACT_DIR}/${MAIN_F16}"

"${CONVERTER_VENV}/bin/python" "${LLAMA_DIR}/convert_hf_to_gguf.py" \
    "${SOURCE_DIR}" \
    --mmproj \
    --outtype f16 \
    --metadata "${METADATA_FILE}" \
    --outfile "${ARTIFACT_DIR}/${MMPROJ_F16}"

cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DGGML_NATIVE=OFF \
    -DGGML_METAL=OFF \
    -DGGML_BLAS=OFF \
    -DGGML_CPU_ARM_ARCH=armv8-a
cmake --build "${LLAMA_DIR}/build" --target llama-quantize --parallel 2
quantizer="${LLAMA_DIR}/build/bin/llama-quantize"

if [[ ! -x "${quantizer}" ]]; then
    echo "llama-quantize not executable: ${quantizer}" >&2
    exit 1
fi

"${quantizer}" \
    "${ARTIFACT_DIR}/${MAIN_F16}" \
    "${ARTIFACT_DIR}/${MAIN_Q4}" \
    Q4_K_M

verify_artifact() {
    local path="$1"
    local expected="$2"
    local actual
    actual="$(shasum -a 256 "${path}" | awk '{print $1}')"
    if [[ "${actual}" != "${expected}" ]]; then
        echo "artifact checksum mismatch for ${path}: expected ${expected}, got ${actual}" >&2
        exit 1
    fi
}

verify_artifact "${ARTIFACT_DIR}/${MAIN_Q4}" "${MAIN_Q4_SHA256}"
verify_artifact "${ARTIFACT_DIR}/${MMPROJ_F16}" "${MMPROJ_F16_SHA256}"

echo "Official source: ${SOURCE_REPO}@${SOURCE_REVISION}"
echo "llama.cpp: ${LLAMA_REVISION}"
echo "Verified ${MAIN_Q4_SHA256}  ${ARTIFACT_DIR}/${MAIN_Q4}"
echo "Verified ${MMPROJ_F16_SHA256}  ${ARTIFACT_DIR}/${MMPROJ_F16}"
