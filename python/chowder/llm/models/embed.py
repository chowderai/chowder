"""``embed`` — text/image → fixed-size float32 vector, via llama.cpp (GPU-accelerated).

The embedding peer of ``boolean``: a model the native manager serves via ``llama-server`` in
**embedding mode** (``--embedding``) — one text in, one pooled vector out. It runs the
same ``llama-server`` + lifecycle as ``infer``, so it offloads to the GPU (Metal
``-ngl -1`` on Apple silicon, CUDA on an NVIDIA host) the same way ``infer`` does.

The managed runtime uses llama.cpp for text and image embeddings. Historical measurements for
this artifact are recorded in ``tests/llm/test_qwen3_vl_embed.py``; they do
not establish a general speedup over ONNX Runtime or a quality guarantee for other quantizations.

Model: Chowder's reproducibly converted Qwen3-VL-Embedding-2B GGUF plus its projector. The server
returns raw last-token embedding; optional L2 normalization (the :class:`EmbedConfig` knob) is
applied in the Rust transport. The default vector width is 2048 with no MRL slice.

Model file resolution: the managed pair resolves through the release catalog and configured
artifact source; the ``CHOWDER_TEST_EMBED_*_FILE`` test seams replace it with local files.

The managed default serves both opaque text and encoded image bytes with a Qwen3-VL main/projector
pair. The route remains domain-neutral (no ``chowder.pdf``).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from chowder._config import env_nonblank
from chowder._embed_config import EmbedConfig as EmbedConfig
from chowder.llm.model_spec import (
    LLAMA_SERVER_MIN_BUILD,
    MANAGED_LLAMA_CPP_DEFAULTS,
    LlamaModelContract,
    LlmModel,
)
from chowder.llm.models import artifacts as model_artifacts
from chowder.runtime.artifact_reference import ResolvedArtifact

# Chowder-owned artifact pair. Qwen has not published an official GGUF, so Chowder reproducibly
# converts the official weights with a pinned llama.cpp revision; the release catalog serves it.
_TEST_MAIN_FILE_ENV = "CHOWDER_TEST_EMBED_MAIN_FILE"
_TEST_MMPROJ_FILE_ENV = "CHOWDER_TEST_EMBED_MMPROJ_FILE"
QWEN3_VL_MIN_LLAMA_BUILD = LLAMA_SERVER_MIN_BUILD

# The managed Qwen3-VL embedder accepts inputs of up to EMBED_MAX_CONTEXT_TOKENS, the same
# per-request limit as infer and the Boolean route, so a document of about 10,000 tokens embeds
# whole; a longer input is a row error, never truncated. One slot holds the whole context:
# Qwen3-VL-Embedding keeps full KV in all 28 layers (8 KV heads x 128 dims: 112 KiB/token in f16,
# about 1.3 GiB at 12,288), so a second full slot would cost as much again on a 16 GB machine, and
# one pool shared by two slots fails BOTH of two concurrent long inputs ("Context size has been
# exceeded"), making a row's success depend on what else is in flight. Locally each text row is one
# llama-server request (input lists are a vLLM-only path), so with one slot rows run one at a time:
# short rows are slower. Measured on an RTX A6000 (Q4_K_M, b10454): 1 x 12,288 peaks at 5.1 GiB vs
# 3.5 GiB for the previous 2 x 4,096 and 6.5 GiB for 2 x 12,288; through chowder.sql, 512 short
# rows (~200 tokens) ran at 32.4 rows/s vs 40.6 for 2 x 4,096 (about 20% slower), the price of
# whole-document inputs within this memory. Two concurrent ~10k-token inputs both succeed (queued).
# Keep
# the physical micro-batch at 2048: b10360+ tiles longer pooled sequences, and larger tiles
# increased swap or hit Metal OOM. Pooling is explicit. Apply the minimum build to the whole
# logical resident so a text-first load cannot bypass the guard before a vision upgrade. Rust
# normalizes output; the server does not (embd_normalize=-1). Keep mlock off for unified-memory
# pressure.
# Flash attention is on: without it the attention scratch for this long slot and the vision
# encoder dominates. Measured on an RTX A6000 (b10454,
# 300 rows, peak GPU memory): images 10.1 -> 5.1 GiB and 3.3 -> 3.7 images/s; text 4.5 -> 4.0
# GiB at the same speed. Vectors move slightly (cosine >= 0.9966 per image) and retrieval holds:
# Flickr30k 1k text->image recall@1 80.74 -> 80.70, image->text 93.5 -> 94.0. The embedding cache
# key moved to transport-v4 with this change, so vectors computed with it off are never replayed.
EMBED_MAX_CONTEXT_TOKENS = 12_288
QWEN3_VL_EMBED_LLAMA_CPP = replace(
    MANAGED_LLAMA_CPP_DEFAULTS,
    ctx_size=EMBED_MAX_CONTEXT_TOKENS,
    parallel=1,
    batch_size=EMBED_MAX_CONTEXT_TOKENS,
    ubatch_size=2_048,
    cache_ram=0,
    mlock=False,
    flash_attn="on",
)
QWEN3_VL_EMBED_CONTRACT = LlamaModelContract(
    embedding=True,
    pooling="last",
    embd_normalize=-1,
    min_llama_build=QWEN3_VL_MIN_LLAMA_BUILD,
)
# The managed Qwen3-VL pair's image budget, the same as the managed infer pair's: 1,024 tokens
# (about 1 megapixel; its built-in maximum is 4,096). Measured, it costs under one retrieval point
# on large document pages and nothing on photos, while nearly tripling image throughput
# (src/ai/image_prep.rs). Only the exact managed pair declares it, not the test
# seam's files: llama.cpp would RAISE the limit for a model trained on fewer tokens per image.
MANAGED_EMBED_IMAGE_MAX_TOKENS = 1024
# The managed pair's processor geometry: one token covers 32 x 32 pixels (patch 16 x merge 2), and
# images under 8 tokens (8,192 pixels, llama.cpp's own Qwen-VL minimum, which Chowder does not
# override) are scaled up. Chowder prepares each image to this geometry before sending it, so the
# receiver's own resize is a no-op (src/ai/image_prep.rs).
MANAGED_EMBED_IMAGE_TOKEN_SIDE = 32
MANAGED_EMBED_IMAGE_MIN_PIXELS = 8 * 32 * 32


def _seam_pair() -> tuple[str, str] | None:
    """The test seam's local main/projector pair, which must be set together, or ``None``."""
    main, projector = env_nonblank(_TEST_MAIN_FILE_ENV), env_nonblank(_TEST_MMPROJ_FILE_ENV)
    if main is None and projector is None:
        return None
    if main is None or projector is None:
        raise ValueError(
            f"the embed test seam needs {_TEST_MAIN_FILE_ENV} and {_TEST_MMPROJ_FILE_ENV} "
            "together; a main model and projector are one compatibility unit"
        )
    return main, projector


def _resolve_qwen3_vl_resource(*, projector: bool) -> ResolvedArtifact:
    """The managed Qwen3-VL main or projector from the release catalog, or the test seam's file."""
    pair = _seam_pair()
    if pair is not None:
        return ResolvedArtifact.local(pair[1] if projector else pair[0])
    target = model_artifacts.EMBED_PROJECTOR if projector else model_artifacts.EMBED_MAIN
    return model_artifacts.managed_resource(target)


def _uses_managed_qwen3_vl_pair() -> bool:
    """Whether vision embed serves Chowder's own main/projector pair (no test seam)."""
    return _seam_pair() is None


def _managed_runtime_identity() -> str:
    """Stable identity for the lazy projector without forcing a text query to download it: the
    managed projector's catalog hash, or the seam projector's file hash."""
    pair = _seam_pair()
    projector_hash: str | None
    if pair is None:
        projector_hash = model_artifacts.managed_sha256(model_artifacts.EMBED_PROJECTOR)
    else:
        from chowder.llm.model_spec import model_provenance

        projector_hash = model_provenance(Path(pair[1]).expanduser()).model_hash
    return f"qwen3-vl-projector:sha256:{projector_hash}"


def embedding_dimension(gguf_path: Path | str, model_hash: str | None = None) -> int:
    """The embedding width recorded in the GGUF at ``gguf_path``. A resident embed model captures
    it in its cold load (the pin's provenance ``companion``), beside its hash."""
    from chowder.llm.gguf_meta import GgufError, embedding_length_of

    try:
        return embedding_length_of(str(gguf_path))
    except GgufError as e:
        raise ValueError(f"could not resolve the embedding dimension from {gguf_path}: {e}") from e


def resolve_embed_dim() -> int:
    """The embedding **dimension** of the managed embed model — the ``N`` of ``embed``'s
    ``fixed_size_list<float32, N>`` output, read from the GGUF the server loads.

    ``embed`` enforces a fixed-size vector type, so the planner must know ``N`` at plan time.
    The dimension is **never hardcoded**: it is the ``<arch>.embedding_length`` recorded in the
    same GGUF ``llama-server`` loads (:func:`embed_model`'s ``gguf_path``), so the declared
    width is guaranteed to equal the runtime vector width (the Arrow C-Data FFI checks them).
    The shared GGUF metadata cache keys by file identity, so replacing a model at the same path
    invalidates its dimension as well.

    Resolving touches the GGUF file (downloading the managed weights if not already cached,
    exactly the file inference will use; only its header is parsed — see
    :mod:`chowder.llm.gguf_meta`). Raises if the GGUF carries no embedding-length metadata, rather
    than silently falling back to a variable-width list."""
    from chowder.llm.gguf_meta import GgufError, embedding_length_of

    gguf_path = embed_model().gguf_path
    try:
        return embedding_length_of(str(gguf_path))
    except GgufError as e:
        raise ValueError(
            f"could not resolve the embedding dimension for embed model "
            f"{model_artifacts.EMBED_MAIN!r} from {gguf_path}: {e}"
        ) from e


def embed_model(*, vision: bool = False) -> LlmModel:
    """The managed Qwen3-VL ``embed`` :class:`LlmModel`, gguf resolved (downloaded if needed) at
    call time; ``vision=True`` adds its projector."""
    main = _resolve_qwen3_vl_resource(projector=False)
    projector = _resolve_qwen3_vl_resource(projector=True) if vision else None
    managed = projector is not None and _uses_managed_qwen3_vl_pair()
    contract = (
        replace(
            QWEN3_VL_EMBED_CONTRACT,
            mmproj=projector.path,
            image_max_tokens=MANAGED_EMBED_IMAGE_MAX_TOKENS if managed else None,
            image_token_side=MANAGED_EMBED_IMAGE_TOKEN_SIDE if managed else None,
            image_min_pixels=MANAGED_EMBED_IMAGE_MIN_PIXELS if managed else None,
        )
        if projector
        else QWEN3_VL_EMBED_CONTRACT
    )
    return LlmModel(
        name="embed",
        gguf_path=main.path,
        artifact_references=(main.reference,) + ((projector.reference,) if projector else ()),
        runtime=QWEN3_VL_EMBED_LLAMA_CPP,
        contract=contract,
        runtime_identity=_managed_runtime_identity(),
    )
