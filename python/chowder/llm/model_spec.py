"""Frozen model specifications consumed by Rust's ``LocalModelManager``.

``LlmModel`` describes the GGUF and server settings. Process ownership and inference
transport remain native; model-specific declarations live in ``chowder.llm.models``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chowder._config import env_opt_out
from chowder._native import _IMAGE_PREPARATION as IMAGE_PREPARATION
from chowder.model_runtime import LlamaCppConfig
from chowder.runtime.artifact_reference import ArtifactReference

if TYPE_CHECKING:
    from collections.abc import Callable

    from chowder.ai_envelope import ModelProvenance


LLAMA_SERVER_MIN_BUILD = 10_360
"""Oldest llama.cpp build supported by Chowder's managed local inference runtime."""


MANAGED_LLAMA_CPP_DEFAULTS = LlamaCppConfig(
    parallel=8,
    ctx_size=32_000,
    batch_size=4096,
    ubatch_size=4096,
    gpu_layers="all",
    flash_attn="on",
    mlock=True,
    cont_batching=True,
    context_shift=False,
)
"""Fully resolved conservative defaults from which managed route profiles are derived.

``kv_unified`` is deliberately absent: it is left unset so the pinned llama.cpp build's own
default applies. See :data:`~chowder.llm.runtime_config._OMITTABLE_LLAMA_FIELDS`.
"""


@dataclass(frozen=True, slots=True)
class LlamaModelContract:
    """Managed model semantics that runtime overrides are never allowed to change."""

    jinja: bool = False
    """Launch with ``--jinja`` so ``/v1/chat/completions`` (and ``/apply-template``) apply the
    model's OWN chat template from the GGUF and honor ``chat_template_kwargs``. Set on the
    chat-endpoint functions (Boolean and structured ``infer`` routes); an embedding server leaves
    it off.
    A first-class flag, like ``mlock`` / ``flash_attn`` — not an ``extra_args`` string."""
    mmproj: Path | None = None
    """Multimodal projector GGUF (``--mmproj``): the vision encoder that lets `/v1/chat/completions`
    turn image content-parts into visual tokens. ``None`` → text-only. Set on the VISION variant of
    infer or embedding resident, loaded lazily when a query needs image input
    (for example ``infer_model(vision=True)``). A first-class capability flag like ``jinja``, so the
    argv stays
    spec-driven + unit-testable; a model with an ``mmproj`` also serves plain text."""
    min_llama_build: int | None = LLAMA_SERVER_MIN_BUILD
    """Minimum numeric ``llama-server --version`` build for this model capability.

    Chowder defaults to :data:`LLAMA_SERVER_MIN_BUILD`, the build used to validate its explicit
    unified-KV and Qwen-VL contracts. ``None`` remains available for a deliberately unmanaged
    custom spec, but disables only the version check: the caller is responsible for ensuring that
    its binary supports every flag selected by this :class:`LlamaCppConfig`. The process manager
    checks the floor before loading weights, turning an incompatible binary into upgrade guidance.
    """
    embedding: bool = False
    """Launch in embedding mode (``--embedding``).

    How ``ctx_size`` relates to a single request depends on the KV layout, which Chowder no longer
    pins (see :data:`MANAGED_LLAMA_CPP_DEFAULTS`). Under **split** KV — llama.cpp's default since
    ggml-org/llama.cpp#14363 — ``ctx_size`` is divided statically, giving each of ``parallel``
    slots ``ctx_size // parallel`` tokens. Under **unified** (``--kv-unified``) it is one pool
    shared dynamically by the active slots. Either way the server rejects a request that does not
    fit rather than silently truncating it, so the sizing rule is the same: provision
    ``ctx_size >= parallel * max_tokens_per_sequence``."""

    pooling: str | None = None
    """Embedding pooling (``--pooling``): ``"last"`` (last-token / EOS — the
    Qwen3-Embedding convention), ``"mean"``, ``"cls"``. ``None`` → server
    default. Only meaningful when ``embedding`` is set."""

    embd_normalize: int | None = None
    """Embedding normalization (``--embd-normalize``): ``2`` = L2 (cosine-ready),
    ``-1`` = raw (no normalization), ``1`` = taxicab, ``0`` = max-abs. ``None`` →
    server default. Only meaningful when ``embedding`` is set."""

    image_max_tokens: int | None = None
    """This model's default image token budget (``--image-max-tokens``), declared only by a model
    whose range Chowder knows. llama.cpp replaces the model's built-in maximum with any value it
    is given rather than lowering it, so a shared default would RAISE the limit for models trained
    on fewer tokens per image. ``LlamaCppConfig.image_max_tokens``, set explicitly, overrides."""

    image_token_side: int | None = None
    """Side in pixels of the square one image token covers (patch size × spatial merge), declared
    only by a model whose processor geometry Chowder knows. With :attr:`image_min_pixels` it lets
    the client prepare each image to the model's exact input size
    (``src/ai/image_prep.rs``); ``None`` sends images as their original bytes."""

    image_min_pixels: int | None = None
    """The processor's minimum image area in pixels; smaller images are scaled up to it."""


@dataclass(frozen=True, slots=True)
class LlmModel:
    """One model the native ``LocalModelManager`` can serve.

    Pure spec: the gguf weights + the server knobs. Prompt formatting,
    sampling, and response parsing live in the Rust transport (``src/ai/``),
    not here — a completion model (boolean) and an embedding model
    (``contract.embedding``) differ only in their managed contract + runtime config + gguf.
    """

    name: str
    """Short identifier (also used as the dict key in any registry)."""

    gguf_path: Path
    """Filesystem path to the GGUF weights, resolved at construction time.
    Missing weights fail resolution or native server startup; the exception type depends on
    the layer reporting the failure."""

    runtime: LlamaCppConfig = field(default_factory=lambda: MANAGED_LLAMA_CPP_DEFAULTS)
    contract: LlamaModelContract = field(default_factory=LlamaModelContract)
    runtime_source: str = "profiled"
    runtime_fingerprint: str | None = None
    llama_gpu_enabled: bool = field(default_factory=lambda: env_opt_out("CHOWDER_LLAMA_GPU"))
    """Frozen process-level GPU deployment decision for this resolved spec.

    ``LocalRuntimeState`` supplies its Engine-frozen boolean. Direct specs snapshot
    ``CHOWDER_LLAMA_GPU`` at construction. Native conversion and subprocess launch
    never reread the environment after this value has been resolved.
    """
    runtime_identity: str | None = None
    """Identity of lazy companion artifacts that affect one logical resident but may not be loaded
    in this modality yet (for example, a text-first multimodal resident's projector)."""

    server_binary: str | None = None
    """The llama-server binary the plan fingerprint recorded (explicit override → managed
    artifact), carried to the Rust spawn so the fingerprinted binary is the spawned
    binary. ``None`` is allowed for external endpoints; native managed launch rejects it
    without searching for another binary."""

    cuda_backend: str | None = None
    """The ``libggml-cuda.so`` this plan resolved, or ``None`` on a host without a visible CUDA
    device (or with GPU offload opted out).

    Travels to the spawn exactly like :attr:`server_binary` and becomes the child's
    ``GGML_BACKEND_PATH``. It rides the spec rather than the environment for the same reason: a
    mid-execution ``putenv`` races glibc ``getenv`` on GIL-released native threads. ``None`` is
    the ordinary CPU case — the base build is complete without it."""

    cuda_library_dirs: tuple[str, ...] = ()
    """CUDA runtime library directories the ``chowder[cuda]`` wheels ship, for the child's
    ``LD_LIBRARY_PATH``.

    Appended by the spawn, never prepended, so a system CUDA install keeps winning. Empty on a
    host without the wheels — including every host whose CUDA came from the system, where the
    backend's own linkage already resolves."""

    artifact_references: tuple[ArtifactReference, ...] = field(
        default=(), compare=False, repr=False
    )
    """Presentation only: declared resources selected for this load, never native identity."""


def model_provenance(gguf_path: str | Path) -> ModelProvenance:
    """The internal ``(model, model_hash)`` provenance resolved once at model load (never per
    row). The AI envelope emits ``model`` and the first 12 hash characters as ``model_id``.

    ``model`` is the GGUF filename stem — it captures the repo model AND the quantization
    (e.g. ``Qwen3-Embedding-0.6B-Q8_0``), so two different quants read as different models.
    ``model_hash`` is the file's computed content sha256 — the validity authority for internal
    consumers (durable result cache, launch-plan fingerprints, wire provenance). Hashing is
    memoized against the file's filesystem-identity snapshot in a bounded process-local cache, so
    repeated resolutions normally avoid rereading an unchanged file. A huggingface_hub cache
    blob's sha256 filename is a corruption
    cross-check, never the authority: a readable blob whose bytes contradict its name raises
    rather than stamping the pristine hash onto wrong bytes. ``model_hash`` is ``None`` only
    when the path can't be resolved or read (absence of information, not evidence of
    corruption)."""
    from chowder.ai_envelope import ModelProvenance
    from chowder.runtime.artifact_identity import identify_local_artifact

    stem = Path(gguf_path).stem
    try:
        identity = identify_local_artifact(gguf_path)
    except (OSError, RuntimeError):
        return ModelProvenance(model=stem, model_hash=None)
    return ModelProvenance(model=stem, model_hash=identity.sha256)


def effective_image_max_tokens(spec: LlmModel) -> int | None:
    """The image budget the server launches with: an explicit runtime value, else the model's."""
    if spec.runtime.image_max_tokens is not None:
        return spec.runtime.image_max_tokens
    return spec.contract.image_max_tokens


def image_geometry(spec: LlmModel) -> tuple[int, int, int] | None:
    """The ``(factor, min_pixels, max_pixels)`` geometry the client prepares images to, or ``None``.

    Present only for a vision spec whose contract declares the processor geometry and whose image
    budget is known; ``max_pixels`` follows the effective budget, so an explicit
    ``LlamaCppConfig.image_max_tokens`` moves it with the server's own limit.
    """
    contract = spec.contract
    budget = effective_image_max_tokens(spec)
    if (
        contract.mmproj is None
        or contract.image_token_side is None
        or contract.image_min_pixels is None
        or budget is None
    ):
        return None
    side = contract.image_token_side
    return side, contract.image_min_pixels, budget * side * side


def model_spec_provenance(spec: LlmModel) -> ModelProvenance:
    """Content identity for every artifact that affects one served model.

    Text-only models retain their historical main-GGUF provenance byte-for-byte. A multimodal
    model also depends on its projector, so its hash is a domain-separated digest of both content
    hashes. Its image token budget (:func:`effective_image_max_tokens`) decides how large images
    are downscaled before the model sees them, so a set budget joins that digest too: a result
    computed under one budget is never replayed under another. If either artifact cannot be
    identified, the combined hash is unavailable and the durable result cache safely declines to
    reuse the result. When the client prepares images to the model's geometry
    (:func:`image_geometry`), the preparation policy's version joins it as well, so a change to
    how pixels are prepared is a clean cache miss even at an unchanged budget.
    """
    return _model_spec_provenances(spec)[1]


def _model_spec_provenances(spec: LlmModel) -> tuple[ModelProvenance, ModelProvenance]:
    """Return main-only and complete provenance without identifying the main GGUF twice."""

    import hashlib

    if not isinstance(spec, LlmModel):
        raise TypeError("model provenance requires a LlmModel specification")
    main = model_provenance(spec.gguf_path)
    mmproj = spec.contract.mmproj
    if mmproj is None:
        return main, main
    projector = model_provenance(mmproj)
    if main.model_hash is None or projector.model_hash is None:
        return main, type(main)(model=main.model, model_hash=None)
    digest = hashlib.sha256()
    parts = [(b"model", main.model_hash), (b"mmproj", projector.model_hash)]
    image_budget = effective_image_max_tokens(spec)
    if image_budget is not None:
        parts.append((b"image-max-tokens", str(image_budget)))
    geometry = image_geometry(spec)
    if geometry is not None:
        # The geometry decides the prepared pixels as much as the preparation version does, so
        # both join the identity: a change to either changes every image key.
        parts.append((b"image-preparation", IMAGE_PREPARATION))
        parts.append((b"image-geometry", ",".join(str(value) for value in geometry)))
    for role, value in parts:
        digest.update(role)
        digest.update(b"\0")
        digest.update(value.encode("ascii"))
        digest.update(b"\0")
    return main, type(main)(model=main.model, model_hash=digest.hexdigest())


class ModelProvenanceResolver:
    """Resolve one exact model spec and retain its latest verified provenance.

    A warm resident needs the provenance stamped by its cold load without re-running the model
    factory.  A later cold lifecycle must resolve a fresh spec because model selection, runtime
    headroom, the local artifact, or the selected binary may have changed.  :meth:`resolve_spec`
    therefore resolves and hashes one spec atomically for a caller, while :attr:`provenance`
    preserves the historical lazy/memoized inspection API.
    """

    def __init__(
        self,
        spec_factory: Callable[[], Any],
        *,
        companion: Callable[[Any, str | None], object] | None = None,
    ) -> None:
        self._spec_factory = spec_factory
        self._companion_factory = companion
        self._main_provenance: ModelProvenance | None = None
        self._provenance: ModelProvenance | None = None
        self._companion: object = None
        self._image_geometry: tuple[int, int, int] | None = None

    def resolve_spec(self) -> tuple[Any, ModelProvenance]:
        """Resolve one spec and derive the provenance from that exact object.

        A ``companion`` (the Boolean route's classifier contract) is derived here too, from the
        same spec and hash, so a resident's model, hash and companion are established together in
        its cold load and a warm pin never rereads a file that may since have changed."""

        spec = self._spec_factory()
        main, provenance = _model_spec_provenances(spec)
        companion = (
            None
            if self._companion_factory is None
            else self._companion_factory(spec.gguf_path, provenance.model_hash)
        )
        self._main_provenance = main
        self._provenance = provenance
        self._companion = companion
        self._image_geometry = image_geometry(spec)
        return spec, provenance

    @property
    def companion_factory(self) -> Callable[[Any, str | None], object] | None:
        """The function that derives the companion, for a resolver of the same resident."""

        return self._companion_factory

    @property
    def cached_companion(self) -> object:
        """The companion established with :attr:`cached_provenance`, without causing one."""

        return self._companion

    @property
    def cached_image_geometry(self) -> tuple[int, int, int] | None:
        """The image geometry of the spec behind :attr:`cached_provenance`, without causing one."""

        return self._image_geometry

    @property
    def cached_main_provenance(self) -> ModelProvenance | None:
        """The main-artifact identity from the latest resolution, without causing one."""

        return self._main_provenance

    @property
    def cached_provenance(self) -> ModelProvenance | None:
        """The provenance established by the latest resolution, without causing one."""

        return self._provenance

    def remember_provenance(self, provenance: ModelProvenance, companion: object = None) -> None:
        """Record provenance established from another capability of the same resident.

        A managed vision spec contains the same main GGUF used by its text capability.  Resolving
        vision first can therefore establish text's main-artifact provenance without constructing
        a second runtime spec merely to serve a later warm text pin. The companion established by
        that load travels with it.
        """

        self._main_provenance = self._provenance = provenance
        self._companion = companion
        self._image_geometry = None

    @property
    def provenance(self) -> ModelProvenance:
        """Return the content identity of the model's complete artifact set."""
        if self._provenance is None:
            return self.resolve_spec()[1]
        return self._provenance
