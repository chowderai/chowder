"""The general ``infer`` route: declared output types via constrained decoding.

Given a question/instruction and text or supported image input, return the shared SQL envelope;
its ``output`` has the declared type (including ``STRUCT<...>``). A local llama.cpp route
compiles that type to JSON Schema for constrained decoding. Decoding/validation can still fail
per row; the envelope reports those failures rather than promising every response conforms.
Unlike the Boolean route's true/false/unknown classifier, this target defaults to a general
instruct model.

The GIL-free Rust transport in ``src/ai/`` builds prompts, submits requests and decodes responses
into Arrow. This module declares the local model spec and completion-mode ``LlamaCppConfig``.

The managed pair resolves through the release catalog and configured artifact source; the
``CHOWDER_TEST_INFER_*_FILE`` test seams replace it with local files.

This module stays domain-neutral (no ``chowder.pdf``). See ``python/chowder/llm/models/infer.py``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from chowder._config import env_nonblank
from chowder.llm.model_spec import MANAGED_LLAMA_CPP_DEFAULTS, LlamaModelContract, LlmModel
from chowder.llm.models import artifacts as model_artifacts
from chowder.runtime.artifact_reference import ResolvedArtifact

_TEST_MAIN_FILE_ENV = "CHOWDER_TEST_INFER_MAIN_FILE"
_TEST_MMPROJ_FILE_ENV = "CHOWDER_TEST_INFER_MMPROJ_FILE"
# A small GENERAL instruct model (unlike the Boolean route's three-way classifier). The grammar
# guarantees JSON, so a small model only needs to fill sensible values; a ~1.4 GB Q4_K_M build
# keeps it co-resident with Boolean infer/embed on a 16 GB Mac.

# Structured inference needs context for both the prompt and the generated JSON. Every slot holds
# INFER_MAX_CONTEXT_TOKENS (prompt plus output), the same per-request limit as the Boolean route, so
# a document of about 10,000 tokens fits with room for the answer; a longer request is rejected per
# row by llama-server, never truncated. ctx_size is total: split KV gives each of four slots
# 12,288 tokens. The managed Qwen3.5-2B keeps per-token KV in only its 6 full-attention layers
# (2 KV heads x 256 dims: 12 KiB/token in f16), so four full slots cost about 576 MiB; its 18
# linear-attention layers keep a small fixed state per slot. Keep mlock and prompt caching off for
# memory pressure and distinct-document workloads; micro-batches bound prefill memory.
# Jinja is required to apply each GGUF’s chat template and enable_thinking=false.
# Legacy template guessing does not satisfy the arbitrary-model contract.
INFER_MAX_CONTEXT_TOKENS = 12_288
INFER_LLAMA_CPP = dataclasses.replace(
    MANAGED_LLAMA_CPP_DEFAULTS,
    ctx_size=4 * INFER_MAX_CONTEXT_TOKENS,
    parallel=4,
    batch_size=2048,
    ubatch_size=512,
    mlock=False,
    cache_ram=0,
)
INFER_CONTRACT = LlamaModelContract(jinja=True)
# The managed Qwen-VL pair's image budget: 1,024 tokens (about 1 megapixel for its 32 px tokens;
# its built-in maximum is 4,096). Measured, it costs accuracy only on fine detail in large images
# while doubling image throughput (src/ai/image_prep.rs); 2,048 remains available
# through an explicit ``LlamaCppConfig.image_max_tokens``. Only the managed pair declares it:
# llama.cpp would RAISE the limit for a caller-chosen model trained on fewer tokens per image.
MANAGED_INFER_IMAGE_MAX_TOKENS = 1024
# The managed pair's processor geometry: one token covers 32 x 32 pixels (patch 16 x merge 2),
# and images under 65,536 pixels are scaled up. Chowder prepares each image to this geometry
# before sending it, so the receiver's own resize is a no-op.
MANAGED_INFER_IMAGE_TOKEN_SIDE = 32
MANAGED_INFER_IMAGE_MIN_PIXELS = 65_536


def _resolve_infer_resource() -> ResolvedArtifact:
    """Resolve the infer main GGUF lazily at use: the release catalog's ``model.infer.main``,
    unless the test seam names a local file. Resolution does not run at import time."""
    seam = model_artifacts.seam_resource(_TEST_MAIN_FILE_ENV)
    return seam or model_artifacts.managed_resource(model_artifacts.INFER_MAIN)


def _projector_seam() -> ResolvedArtifact | None:
    """The test seam's projector, validated as one unit with its main GGUF."""
    main, projector = env_nonblank(_TEST_MAIN_FILE_ENV), env_nonblank(_TEST_MMPROJ_FILE_ENV)
    if main is None and projector is None:
        return None
    if main is None or projector is None:
        raise ValueError(
            f"vision infer requires {_TEST_MAIN_FILE_ENV} and {_TEST_MMPROJ_FILE_ENV} together; "
            "a main model and projector are one compatibility unit"
        )
    return ResolvedArtifact.local(projector)


def _resolve_infer_projector_resource() -> ResolvedArtifact:
    """Resolve the vision projector lazily, only for ``infer_model(vision=True)``: the release
    catalog's ``model.infer.projector`` unless the test seam replaces the pair. Text-only workloads
    do not acquire or load it."""
    return _projector_seam() or model_artifacts.managed_resource(model_artifacts.INFER_PROJECTOR)


def _uses_managed_infer_pair() -> bool:
    """Whether vision infer serves Chowder's own main/projector pair (no test seam)."""
    return env_nonblank(_TEST_MAIN_FILE_ENV) is None and env_nonblank(_TEST_MMPROJ_FILE_ENV) is None


def _infer_runtime_identity() -> str:
    """Identify the lazy projector for both text-first and vision-upgraded residents, without
    fetching it: the managed projector by its catalog hash, a seam projector by its file's hash.
    A seam main without a projector is text-only, so it has no projector to identify."""
    projector = env_nonblank(_TEST_MMPROJ_FILE_ENV)
    if projector is not None:
        from chowder.llm.model_spec import model_provenance

        projector_hash = model_provenance(Path(projector).expanduser()).model_hash
        return f"infer-projector:sha256:{projector_hash}"
    if env_nonblank(_TEST_MAIN_FILE_ENV) is not None:
        return "infer-projector:unconfigured"
    projector_hash = model_artifacts.managed_sha256(model_artifacts.INFER_PROJECTOR)
    return f"infer-projector:sha256:{projector_hash}"


def infer_model(*, vision: bool = False) -> LlmModel:
    """The managed ``infer`` :class:`LlmModel`, gguf resolved (downloaded if needed) at call time.
    No RAM estimate; the host eager-loads + evicts-on-OOM, so it just loads if the OS has room.

    ``vision=True`` → the VLM variant: the SAME LLM gguf, but the server also loads the ``--mmproj``
    projector (:func:`_resolve_infer_projector_resource`) so ``/v1/chat/completions`` can encode
    image
    content-parts to visual tokens. The projector is resolved ONLY here, so a text-only session
    never pays its download/RAM. The model **name is unchanged** (``"infer"``) across
    both variants — that's load-bearing: the host keys residency by name, so a vision call finding
    the text-only ``"infer"`` resident UPGRADES it in place rather than
    running a second LLM copy. A VLM serves plain text too, so the upgrade is one-way (no
    downgrade)."""
    # An invalid seam pair fails before any fetch.
    if vision:
        _projector_seam()
    main = _resolve_infer_resource()
    projector = _resolve_infer_projector_resource() if vision else None
    managed = projector is not None and _uses_managed_infer_pair()
    contract = (
        dataclasses.replace(
            INFER_CONTRACT,
            mmproj=projector.path,
            image_max_tokens=MANAGED_INFER_IMAGE_MAX_TOKENS if managed else None,
            image_token_side=MANAGED_INFER_IMAGE_TOKEN_SIDE if managed else None,
            image_min_pixels=MANAGED_INFER_IMAGE_MIN_PIXELS if managed else None,
        )
        if projector
        else INFER_CONTRACT
    )
    return LlmModel(
        name="infer",
        gguf_path=main.path,
        artifact_references=(main.reference,) + ((projector.reference,) if projector else ()),
        runtime=INFER_LLAMA_CPP,
        contract=contract,
        runtime_identity=_infer_runtime_identity(),
    )
