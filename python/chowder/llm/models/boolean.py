"""Specialized Boolean inference over arbitrary text: ``infer(document, question, BOOLEAN)``.

Given a proposition (the ``question`` argument) and a document, return the shared SQL envelope
with Boolean ``output``, label ``confidence``, and ``probabilities``. The managed model is
**Bitsy**, a three-way sequence classifier (``true`` /
``false`` / ``unknown``; ``unknown`` = the document doesn't settle the proposition) served through
an unmodified ``llama-server``. Its GGUF (``tools/convert_boolean_classifier.py``) places the
classifier's weights in three rows of an otherwise-zero output layer and carries its serving
contract under ``chowder.classifier.*``: the user-turn template, the checkpoint's chat template and
Hugging Face tokenizer, and the training length. :func:`classifier_contract` reads it, the pin hands
it to the Rust transport (``src/ai/classifier.rs``), and the transport renders and tokenizes the
prompt exactly as the checkpoint was trained and sends token ids to ``/completion``.

**``unknown`` maps to SQL ``NULL``** in the envelope's ``output`` field. A predicate such as
``WHERE infer(document, question, BOOLEAN).output`` treats it as non-matching;
``infer(document, question, BOOLEAN).output IS NULL`` selects null outputs.
``confidence`` is the probability of the returned label, and ``probabilities`` maps every label
to its probability.

A Boolean GGUF without a classifier contract (a test seam's generative model) keeps the
one-token chat path; its envelope has no ``probabilities``.

Model file resolution (``_resolve_boolean_gguf``): the release-catalog Q4_K_M GGUF
(``model.boolean.main``) fetched from ``CHOWDER_ARTIFACT_SOURCE``; the test seam
``CHOWDER_TEST_BOOLEAN_MODEL_FILE`` replaces it with a local GGUF. Build + publish recipe:
``tools/convert_boolean_classifier.py``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from chowder.llm.gguf_meta import classifier_contract_of
from chowder.llm.model_spec import MANAGED_LLAMA_CPP_DEFAULTS, LlamaModelContract, LlmModel
from chowder.llm.models import artifacts as model_artifacts
from chowder.runtime.artifact_reference import ResolvedArtifact

_TEST_FILE_ENV = "CHOWDER_TEST_BOOLEAN_MODEL_FILE"


def _resolve_boolean_resource() -> ResolvedArtifact:
    """Resolve the Boolean-route GGUF: the release catalog's ``model.boolean.main``, verified by
    size and SHA-256 before use, unless the test seam names a local file.

    The fetch is lazy: this resource-returning path runs only at server boot. The module-level
    placeholder uses the cache-only lookup below, so importing Chowder never needs network
    access."""
    seam = model_artifacts.seam_resource(_TEST_FILE_ENV)
    return seam or model_artifacts.managed_resource(model_artifacts.BOOLEAN_MAIN)


def _resolve_boolean_gguf(*, allow_download: bool = True) -> Path:
    """Resolve the runtime resource, or return an inert import-time path placeholder."""
    if allow_download:
        return _resolve_boolean_resource().path
    seam = model_artifacts.seam_resource(_TEST_FILE_ENV)
    if seam is not None:
        return seam.path
    from chowder.runtime.model_artifact import ArtifactResolutionError

    try:
        return model_artifacts.managed_resource(
            model_artifacts.BOOLEAN_MAIN,
            local_files_only=True,
            # The placeholder may use a receipt-committed cache path, but import must not hash a
            # 2.5 GB model. Runtime resolution verifies the bytes before spawning.
            verify=False,
        ).path
    except ArtifactResolutionError:
        pass
    try:
        return Path(model_artifacts.managed_install_name(model_artifacts.BOOLEAN_MAIN))
    except ArtifactResolutionError:
        # An unreadable packaged catalog fails resolution, not import.
        return Path(model_artifacts.BOOLEAN_MAIN)


def classifier_contract(gguf_path: Path | str, model_hash: str | None) -> dict[str, object] | None:
    """The pinned Boolean GGUF's classifier contract for the Rust transport, or ``None`` for a
    generative Boolean model (no ``chowder.classifier.*`` keys).

    ``key`` identifies the contract's bytes so the transport builds its tokenizer once per model:
    the GGUF's content hash, which also keys the result cache. Without one (an unhashed local
    path), the path and its file identity stand in. Values are passed through as read; the
    transport validates them and names any field that doesn't conform."""
    contract = classifier_contract_of(str(gguf_path))
    if contract is None:
        return None
    key = model_hash
    if key is None:
        stat = Path(gguf_path).stat()
        key = f"{gguf_path}:{stat.st_size}:{stat.st_mtime_ns}"
    fields = (
        "contract",
        "labels",
        "label_token_ids",
        "user_template",
        "chat_template",
        "hf_tokenizer",
        "hf_tokenizer_config",
        "max_prompt_tokens",
        "truncation",
    )
    return {"key": key, **{name: contract.get(name) for name in fields}}


# Bitsy accepts prompts up to 12,288 tokens (its training length; the transport cuts longer prompts
# from the left, as training did, so the proposition survives). ctx_size is total: split KV gives
# each of four slots 12,800 tokens, room for the longest prompt plus the one predicted token. Only
# Bitsy's 6 full-attention layers keep per-token KV (~24 KB/token in f16, ~0.3 GB per full slot);
# its linear-attention layers keep a small fixed state per slot. Keep mlock off to avoid starving
# OS/GPU memory, and ubatch_size 512 to bound prefill memory on a 16 GB Mac. Disable cross-request
# prompt caching because documents differ and Rust already deduplicates exact repeats. Jinja stays
# on for a generative Boolean model's chat path; the classifier path renders its own template.
BOOLEAN_MAX_PROMPT_TOKENS = 12_288
BOOLEAN_LLAMA_CPP = replace(
    MANAGED_LLAMA_CPP_DEFAULTS,
    ctx_size=4 * 12_800,
    parallel=4,
    batch_size=2048,
    ubatch_size=512,
    mlock=False,
    cache_ram=0,
)
BOOLEAN_CONTRACT = LlamaModelContract(jinja=True)

# The classifier path truncates as training did.
BOOLEAN_MODEL = LlmModel(
    name="infer:bool",
    gguf_path=_resolve_boolean_gguf(allow_download=False),
    runtime=BOOLEAN_LLAMA_CPP,
    contract=BOOLEAN_CONTRACT,
)


def boolean_model() -> LlmModel:
    """``BOOLEAN_MODEL`` with its gguf path re-resolved at call time.

    The module-level ``BOOLEAN_MODEL`` froze its path when this module was
    imported. Re-resolving here keeps the test seam live — a process that sets it *after*
    importing ``chowder.llm`` still gets the local file. The model host builds its native
    llama-server resident from this."""
    main = _resolve_boolean_resource()
    return replace(BOOLEAN_MODEL, gguf_path=main.path, artifact_references=(main.reference,))
