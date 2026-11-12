"""Resolve one Engine's ONNX Runtime request against Chowder's PDF-model policy.

The public request lives in :mod:`chowder.model_runtime`.  This module is deliberately in the PDF
implementation layer: importing or constructing an Engine must not import ONNX Runtime, inspect
providers, or initialize a model.  Resolution happens only when a content-bearing document scan
needs the production pipeline.

Automatic provider selection permits CUDA for all PDF ONNX models and CoreML only for Heron,
with CPU fallback. Apple-Silicon OCR may use its separate MNN runtime. An explicit provider list
is a different contract.  It is applied to every PDF ONNX session, validated against the runtime's
actual providers, and never silently replaced with a provider the user did not request.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from chowder.model_runtime import OnnxRuntimeConfig
from chowder.pdf.onnx_contracts import PdfOnnxModel

_CPU = "CPUExecutionProvider"
_CUDA = "CUDAExecutionProvider"
_COREML = "CoreMLExecutionProvider"


@dataclass(frozen=True, slots=True)
class ResolvedOnnxRuntime:
    """A model-specific, native-serializable ONNX session plan."""

    model: PdfOnnxModel
    requested: OnnxRuntimeConfig
    providers: tuple[str, ...]
    explicit_providers: bool
    native_json: str
    fingerprint: str

    def status(self) -> dict[str, Any]:
        return {
            "requested": self.requested.requested(),
            "resolved": {
                "providers": list(self.providers),
                **{
                    key: value
                    for key, value in self.requested.requested().items()
                    if key not in {"providers", "provider_options"}
                },
                "provider_options": {
                    provider: dict(options)
                    for provider, options in (self.requested.provider_options or {}).items()
                    if provider in self.providers
                },
            },
            "source": "explicit" if self.explicit_providers else "model_policy",
            "fingerprint": self.fingerprint,
        }


def _available_providers() -> tuple[str, ...]:
    # Native sessions honor ``ORT_DYLIB_PATH``. The importable Python wheel may be a different
    # build when an operator uses that documented custom-runtime escape hatch, so provider policy
    # must consume the same native identity as exact planning.
    from chowder.runtime.onnx_identity import runtime_identity

    return runtime_identity().available_providers


# Measured provider policy: CoreML benefits Heron; OCR/triage regress and TATR
# fails at initialization. Apple-Silicon OCR uses MNN independently. CUDA benefits
# all parse models, with small OCR differences accepted by the quality gate.
_CUDA_MODELS: frozenset[str] = frozenset({"heron", "triage", "tatr", "ocr"})
_COREML_MODELS: frozenset[str] = frozenset({"heron"})


def _automatic_providers(model: PdfOnnxModel) -> tuple[str, ...]:
    from chowder.accel import _resolve_native_accel

    selected = _resolve_native_accel(
        coreml_ok=model in _COREML_MODELS, cuda_ok=model in _CUDA_MODELS
    )
    if selected == "cuda":
        return (_CUDA, _CPU)
    if selected == "coreml":
        return (_COREML, _CPU)
    return (_CPU,)


def resolve_onnx_runtime(
    config: OnnxRuntimeConfig,
    *,
    model: PdfOnnxModel,
) -> ResolvedOnnxRuntime:
    """Resolve ``config`` lazily for one PDF model.

    Explicit providers must all be present in the ONNX Runtime build.  This check happens before
    artifact resolution/session construction, giving the user a provider-specific error rather
    than a later model-load failure.  Automatic selection is model-specific and may include CPU as
    a validated fallback for Heron.
    """

    explicit = config.providers is not None
    if explicit:
        assert config.providers is not None
        available = frozenset(_available_providers())
        unavailable = [provider for provider in config.providers if provider not in available]
        if unavailable:
            raise ValueError(
                "explicit ONNX Runtime provider(s) unavailable: "
                + ", ".join(unavailable)
                + "; available providers: "
                + (", ".join(sorted(available)) or "none")
            )
        providers = config.providers
    else:
        providers = _automatic_providers(model)

    if _CUDA in providers:
        # The one point every CUDA session decision converges on, explicit and automatic alike.
        # The pip nvidia wheels sit off the loader path, so without the preload a session that
        # LISTS CUDA still fails its dlopen at init — silently degrading on the automatic path and
        # erroring (error_on_failure) on the explicit one. See accel._preload_cuda_libs.
        from chowder.accel import _preload_cuda_libs

        _preload_cuda_libs()

    provider_options = {
        provider: {key: value for key, value in options.items()}
        for provider, options in (config.provider_options or {}).items()
        if provider in providers
    }
    payload = {
        "providers": list(providers),
        "provider_options": provider_options,
        "explicit_providers": explicit,
        "intra_op_num_threads": config.intra_op_num_threads,
        "inter_op_num_threads": config.inter_op_num_threads,
        "execution_mode": config.execution_mode,
        "graph_optimization_level": config.graph_optimization_level,
    }
    native_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(native_json.encode()).hexdigest()
    return ResolvedOnnxRuntime(
        model=model,
        requested=config,
        providers=providers,
        explicit_providers=explicit,
        native_json=native_json,
        fingerprint=fingerprint,
    )


__all__ = [
    "PdfOnnxModel",
    "ResolvedOnnxRuntime",
    "resolve_onnx_runtime",
]
