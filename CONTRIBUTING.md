# Contributing to Chowder

You can contribute to Chowder through ideas, bug reports, code, and more.
We appreciate your help making Chowder better.

Thank you!

## Contributor license agreement

When you open your first pull request, a bot will ask you to read and accept the
[Chowder Individual Contributor License Agreement (CLA)](https://gist.github.com/JohnsonKuan/f114da4f719ca668bf3bbcdf6877784f).
Please complete this step before your code contribution can be merged.

## Engineering principles

### Simplicity and performance

- Eliminate unnecessary work before optimizing the remaining steps.
- Reuse existing execution paths and upstream library features when they
  meet the requirements.
- Explain what correctness issue or measured performance bottleneck justifies
  added complexity.
- For performance changes, benchmark representative workloads before and
  after the change. Report the results and investigate regressions.
- Verify that optimizations preserve query results and the streaming
  guarantees below.

### Streaming and memory

Chowder is a streaming-first query engine. Preserve incremental execution,
backpressure, cancellation, and early termination.

Prefer bounded memory for both data and metadata. When materialization is
necessary, explain who owns the retained data, when it is released, and how
memory use grows with input size. Verify these properties with tests where
practical.

### Source identity and execution consistency

Resolve each storage backend once per execution. Use that same client for
discovery, schema inference, statistics, and reads, even if another query
replaces the registration. Reusable plans retain the source selector and
bound schema. Resolve the client again when the plan runs again.

Scope cached metadata to the store instance, object path, and a reliable
version or change token. Different endpoints can return the same ETag.
Test replacement both between queries and while a read is in flight.

## Source development

Use Python 3.12 or newer, uv, and Rust via rustup (the pinned toolchain is in
`rust-toolchain.toml`). Source builds support macOS and Linux. Install a C/C++
toolchain with libclang, make, CMake, pkg-config, curl and NASM; Linux also needs
zlib and bzip2 development headers. Install the FFmpeg CLI to generate synthetic
media fixtures for tests.

Build the pinned native reader libraries and load their build environment from
the repository root. Keep the generated prefix while using the editable build:

```bash
reader_work="$(mktemp -d)"
uv run --no-project --python 3.12 --with meson==1.9.1 --with ninja==1.13.0 \
  python scripts/build_reader_runtime.py --download --work-parent "$reader_work" \
  --jobs 4 --env-file "$reader_work/build.env"
while IFS= read -r assignment; do
  export "$assignment"
done < "$reader_work/build.env"
uv sync --locked --extra dev
uvx maturin==1.15.0 develop
```

The reader script verifies source hashes and retains the corresponding sources,
licenses and build recipe. `vendor/*/PROVENANCE.txt` records vendored component
origins, downstream patches and compatibility requirements.

Run checks from the repository root:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy python/chowder
cargo fmt --check
cargo clippy --lib -- -D warnings
```

Tests requiring downloaded models, external datasets, or specific GPUs are opt-in.
See individual tests for their `CHOWDER_TEST_*` controls and required inputs.

User guides and SQL reference: https://docs.chowder.ai/.
