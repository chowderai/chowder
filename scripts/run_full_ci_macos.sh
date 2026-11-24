#!/usr/bin/env bash

set -euo pipefail

artifact_access=private-staging
case "${1:-}" in
  "") ;;
  --anonymous) artifact_access=anonymous; shift ;;
  --help)
    echo "usage: $0 [--anonymous]"
    echo "Default: private staging with HF_TOKEN. Anonymous mode needs published public artifacts."
    exit 0 ;;
  *) echo "usage: $0 [--anonymous]" >&2; exit 2 ;;
esac
if [[ $# -ne 0 ]]; then echo "usage: $0 [--anonymous]" >&2; exit 2; fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "error: this command reproduces the macOS CI jobs and must run on macOS" >&2
  exit 1
fi

for command_name in uv cargo nasm cmake pkg-config curl; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "error: $command_name is required but was not found on PATH" >&2
    exit 1
  fi
done

ci_tmp_base="${TMPDIR:-/tmp}"
ci_tmp_base="${ci_tmp_base%/}"
ci_tmp="$(mktemp -d "$ci_tmp_base/chowder-local-ci.XXXXXX")"

cleanup() {
  # Only remove the directory created by mktemp above. Model caches deliberately live outside it
  # and survive subsequent runs.
  if [[ -n "${ci_tmp:-}" && -d "$ci_tmp" && ! -L "$ci_tmp" ]]; then
    case "$ci_tmp" in
      "$ci_tmp_base"/chowder-local-ci.*) rm -rf -- "$ci_tmp" ;;
      *) echo "warning: refusing to remove unexpected temporary path: $ci_tmp" >&2 ;;
    esac
  fi
}
trap cleanup EXIT

# Validate staging credentials before expensive builds. Never load dotenv in anonymous mode.
uv run --no-project --python 3.12 --with python-dotenv==1.2.2 \
  python scripts/ci_artifact_access.py --mode "$artifact_access" --load-dotenv \
  --cache-root "$ci_tmp/anonymous" --output "$ci_tmp/artifact-access.env"
while IFS= read -r assignment; do export "$assignment"; done < "$ci_tmp/artifact-access.env"

ci_venv="$ci_tmp/venv"
wheel_dir="$ci_tmp/dist"

echo "==> Installing the CI Python versions"
uv python install 3.12 3.13

echo "==> Building the optimized cp312-abi3 macOS wheel"
uv run --no-project --python 3.12 --with meson==1.9.1 --with ninja==1.13.0 \
  python scripts/build_reader_runtime.py --download --work-parent "$ci_tmp" \
  --jobs 4 --env-file "$ci_tmp/reader-build.env"
while IFS= read -r assignment; do
  export "$assignment"
done < "$ci_tmp/reader-build.env"
# Repair can patch the package's cached cdylib. Reuse dependency crates, not a
# previously repaired extension with wheel-specific library names.
cargo clean --release -p chowder
UV_PYTHON=3.12 MATURIN_PEP517_ARGS="--locked --strip --auditwheel=repair" \
  uv build --wheel --out-dir "$wheel_dir" --clear

shopt -s nullglob
wheels=("$wheel_dir"/*.whl)
shopt -u nullglob
if [[ "${#wheels[@]}" -ne 1 ]]; then
  echo "error: expected exactly one wheel, found ${#wheels[@]}" >&2
  exit 1
fi
wheel="${wheels[0]}"
case "$(basename "$wheel")" in
  *-cp312-abi3-macosx_*.whl) ;;
  *) echo "error: expected a macOS cp312-abi3 wheel, got: $wheel" >&2; exit 1 ;;
esac
"$(uv python find 3.12)" scripts/check_macos_wheel.py "$wheel"
"$(uv python find 3.12)" scripts/check_reader_sources.py "$wheel"

echo "==> Creating an isolated Python 3.13 test environment"
uv venv --python 3.13 "$ci_venv"
VIRTUAL_ENV="$ci_venv" uv sync --locked --extra dev --no-install-project --active
uv pip install --python "$ci_venv/bin/python" --no-deps "$wheel"
"$ci_venv/bin/python" -c "import chowder, chowder._native"

export VIRTUAL_ENV="$ci_venv"
export PATH="$ci_venv/bin:$PATH"

echo "==> Running source and Rust quality gates"
ruff check .
ruff format --check .
mypy python/chowder
cargo fmt --check
cargo clippy --lib -- -D warnings
# A standalone Rust test binary cannot locate uv's Python standard library from argv[0].
ci_python_home="$(python -c 'import sys; print(sys.base_prefix)')"
PYTHONHOME="$ci_python_home" cargo test --lib

echo "==> Prefetching the catalog-pinned inference runtimes"
pinned_llama="$(python -c 'from chowder.llm.managed_binary import prefetch_llama_binary; print(prefetch_llama_binary())')"
export PATH="$(dirname "$pinned_llama"):$PATH"
python -c 'from chowder.whisper.managed_runtime import prefetch_whisper_runtime; print(prefetch_whisper_runtime())'

echo "==> Resolving the Whisper E2E model"
CHOWDER_TEST_WHISPER_MODEL="$(python -c 'import os; from chowder.whisper.artifacts import resolve_default_whisper_model; token = os.environ.get("HF_TOKEN") or False; print(resolve_default_whisper_model(token=token))')"
export CHOWDER_TEST_WHISPER_MODEL
export CHOWDER_TEST_EXPECT_AUDIO=1
export CHOWDER_TEST_MANAGED_WHISPER_DEFAULT=1
# Match release CI by enabling managed whisper acquisition; conftest disables it
# for hermetic tests, which would otherwise depend on a local developer build.
export CHOWDER_MANAGED_WHISPER_RUNTIME=1

# CPU semantic tests remain portable; the dedicated automatic-default gate requires real Metal.
if [[ "$(uname -m)" == "arm64" ]]; then
  export CHOWDER_TEST_WHISPER_METAL=1
fi
# Keep ambient accelerator overrides out of all other tests.
unset CHOWDER_ACCEL CHOWDER_LLAMA_GPU

# The real llama-server tests run separately with the same CPU policy as macOS CI.
export CHOWDER_TEST_QWEN3_VL_EMBED="" CHOWDER_TEST_INFER_BOOLEAN_MODEL="" CHOWDER_TEST_INFER_MODEL=""
export CHOWDER_TEST_TOKENIZER=1

if [[ "$artifact_access" == private-staging ]]; then
  export CHOWDER_TEST_MCAP_HF_E2E=1 CHOWDER_TEST_HF_NETWORK=1
  echo "==> Running the complete authenticated E2E suite"
  pytest
else
  unset CHOWDER_TEST_MCAP_HF_E2E CHOWDER_TEST_HF_NETWORK
  echo "==> Running public/model E2E; private-fixture network tests are not selected"
  pytest
  CHOWDER_TEST_HF_NETWORK=1 pytest \
    tests/engine/test_engine_df.py::test_hf_tabular_real_public
fi

echo "==> Running the model-gated integration tests on CPU"
(
  export CHOWDER_MANAGED_LLAMA_BIN=1
  export CHOWDER_TEST_QWEN3_VL_EMBED=1
  export CHOWDER_TEST_INFER_BOOLEAN_MODEL=1
  export CHOWDER_TEST_INFER_MODEL=1
  CHOWDER_ACCEL=cpu CHOWDER_LLAMA_GPU=0 pytest \
    tests/llm/test_rust_transport.py \
    tests/llm/test_rust_embed_transport.py \
    tests/llm/test_gguf_meta.py::test_real_default_model_dim \
    tests/engine/test_rust_infer_e2e.py \
    tests/engine/test_rust_conveyor_e2e.py \
    tests/engine/test_qwen3_vl_embed_real_e2e.py \
    tests/engine/test_rust_exotic_filter_e2e.py \
    tests/engine/test_rust_embed_project_e2e.py \
    tests/engine/test_rust_project_e2e.py \
    tests/engine/test_rust_per_row_question_e2e.py
)

echo "==> Local macOS CI passed"
