"""Typed model-runtime configuration for a local :class:`chowder.Engine`.

The objects in this module are import-light, immutable request specifications. They do not load a
model, inspect hardware, import ONNX Runtime, or launch a backend. Resolution happens lazily at the
model boundary; remote engines retain these values only as inactive local configuration.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from dataclasses import field as dataclass_field
from types import MappingProxyType
from typing import Any, Literal

from chowder._config import config_from_mapping as _from_mapping
from chowder._config import positive_int as _positive

GpuLayers = int | Literal["auto", "all"]
FlashAttention = Literal["on", "off", "auto"]
OnnxExecutionMode = Literal["ORT_SEQUENTIAL", "ORT_PARALLEL"]
OnnxGraphOptimizationLevel = Literal[
    "ORT_DISABLE_ALL",
    "ORT_ENABLE_BASIC",
    "ORT_ENABLE_EXTENDED",
    "ORT_ENABLE_ALL",
]

ONNX_RUNTIME_PROVIDERS = frozenset(
    {
        "CPUExecutionProvider",
        "CUDAExecutionProvider",
        "CoreMLExecutionProvider",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class LlamaCppConfig:
    """llama.cpp runtime overrides using canonical ``llama-server`` option names.

    ``None`` means unresolved. CLI hyphens are normalized to Python underscores and no synonym
    layer is accepted: for example, ``parallel`` maps directly to ``--parallel``.
    """

    parallel: int | None = None
    ctx_size: int | None = None
    batch_size: int | None = None
    ubatch_size: int | None = None
    threads: int | None = None
    threads_batch: int | None = None
    gpu_layers: GpuLayers | None = None
    flash_attn: FlashAttention | None = None
    cont_batching: bool | None = None
    context_shift: bool | None = None
    kv_unified: bool | None = None
    mlock: bool | None = None
    cache_ram: int | None = None
    image_max_tokens: int | None = None
    """Most tokens one image may take (``--image-max-tokens``), for models with a vision
    projector: larger images are downscaled by the model's own preprocessing. Unset keeps the
    model's own default: Chowder's managed models declare one, any other model its built-in.
    llama.cpp REPLACES a model's built-in maximum with this value, so set it only knowing that
    model's range: several vision models are trained for far fewer tokens per image."""

    def __post_init__(self) -> None:
        for name in (
            "parallel",
            "ctx_size",
            "batch_size",
            "ubatch_size",
            "threads",
            "threads_batch",
            "image_max_tokens",
        ):
            _positive(name, getattr(self, name))
        if self.gpu_layers is not None:
            value = self.gpu_layers
            if isinstance(value, bool) or not (
                (isinstance(value, int) and value >= 0) or value in {"auto", "all"}
            ):
                raise ValueError(
                    f"gpu_layers must be a non-negative integer, 'auto', or 'all', got {value!r}"
                )
        if self.flash_attn not in {None, "on", "off", "auto"}:
            raise ValueError(f"flash_attn must be 'on', 'off', or 'auto', got {self.flash_attn!r}")
        if self.cache_ram is not None and (
            isinstance(self.cache_ram, bool)
            or not isinstance(self.cache_ram, int)
            or self.cache_ram < -1
        ):
            raise ValueError(
                "cache_ram must be -1 (unlimited), 0 (disabled), or a positive integer MiB "
                f"value, got {self.cache_ram!r}"
            )
        for name in ("cont_batching", "context_shift", "kv_unified", "mlock"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean, got {value!r}")

    def requested(self) -> dict[str, Any]:
        """Only explicitly supplied fields, suitable for status and decision records."""
        return {
            field.name: value
            for field in fields(self)
            if (value := getattr(self, field.name)) is not None
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class OnnxRuntimeConfig:
    """ONNX Runtime session overrides using canonical SessionOptions/provider names."""

    providers: tuple[str, ...] | None = None
    provider_options: Mapping[str, Mapping[str, Any]] | None = None
    intra_op_num_threads: int | None = None
    inter_op_num_threads: int | None = None
    execution_mode: OnnxExecutionMode | None = None
    graph_optimization_level: OnnxGraphOptimizationLevel | None = None

    def __post_init__(self) -> None:
        if self.providers is not None:
            providers = tuple(self.providers)
            if not providers or any(not isinstance(name, str) or not name for name in providers):
                raise ValueError("providers must contain one or more non-empty provider names")
            if len(providers) != len(set(providers)):
                raise ValueError(f"providers contains duplicates: {providers!r}")
            unknown = set(providers).difference(ONNX_RUNTIME_PROVIDERS)
            if unknown:
                raise ValueError(
                    "unsupported ONNX Runtime provider(s): "
                    + ", ".join(sorted(unknown))
                    + "; Chowder supports "
                    + ", ".join(sorted(ONNX_RUNTIME_PROVIDERS))
                )
            if "CPUExecutionProvider" in providers and providers[-1] != "CPUExecutionProvider":
                raise ValueError(
                    "CPUExecutionProvider must be last because ONNX Runtime provider order is "
                    "priority order"
                )
            object.__setattr__(self, "providers", providers)
        for name in ("intra_op_num_threads", "inter_op_num_threads"):
            _positive(name, getattr(self, name))
        if self.provider_options is not None:
            if self.providers is None:
                raise ValueError(
                    "provider_options requires an explicit providers list so no backend option "
                    "can be silently ignored by model-specific automatic provider selection"
                )
            normalized: dict[str, Mapping[str, Any]] = {}
            for provider, options in self.provider_options.items():
                if not isinstance(provider, str) or not provider:
                    raise ValueError("provider_options keys must be non-empty provider names")
                if not isinstance(options, Mapping):
                    raise ValueError(f"provider_options[{provider!r}] must be a mapping")
                if provider not in ONNX_RUNTIME_PROVIDERS:
                    raise ValueError(f"provider_options contains unsupported provider {provider!r}")
                normalized_options: dict[str, str | int | float | bool] = {}
                for key, option in options.items():
                    if not isinstance(key, str) or not key:
                        raise ValueError(
                            f"provider_options[{provider!r}] keys must be non-empty strings"
                        )
                    if not isinstance(option, (str, int, float, bool)):
                        raise ValueError(
                            f"provider_options[{provider!r}][{key!r}] must be a string, "
                            "integer, float, or boolean"
                        )
                    if isinstance(option, float) and not math.isfinite(option):
                        raise ValueError(f"provider_options[{provider!r}][{key!r}] must be finite")
                    normalized_options[key] = option
                normalized[provider] = MappingProxyType(normalized_options)
            if self.providers is not None:
                unknown = set(normalized).difference(self.providers)
                if unknown:
                    raise ValueError(
                        "provider_options contains providers absent from providers: "
                        + ", ".join(sorted(unknown))
                    )
            object.__setattr__(self, "provider_options", MappingProxyType(normalized))
        if self.execution_mode not in {None, "ORT_SEQUENTIAL", "ORT_PARALLEL"}:
            raise ValueError(
                "execution_mode must be 'ORT_SEQUENTIAL' or 'ORT_PARALLEL', "
                f"got {self.execution_mode!r}"
            )
        if self.graph_optimization_level not in {
            None,
            "ORT_DISABLE_ALL",
            "ORT_ENABLE_BASIC",
            "ORT_ENABLE_EXTENDED",
            "ORT_ENABLE_ALL",
        }:
            raise ValueError(
                "graph_optimization_level must be an ONNX Runtime GraphOptimizationLevel "
                f"member name, got {self.graph_optimization_level!r}"
            )

    def requested(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            if field.name == "provider_options":
                value = {name: dict(options) for name, options in value.items()}
            elif field.name == "providers":
                value = list(value)
            values[field.name] = value
        return values


@dataclass(frozen=True, slots=True, kw_only=True)
class WhisperCppConfig:
    """whisper.cpp overrides using canonical ``whisper_context_params`` names.

    Context fields participate in resident identity; ``threads`` is a per-transcription execution
    field. ``None`` leaves a decision to Chowder's planner. The native backend executes the frozen
    plan rather than consulting a second configuration source. Apple Silicon with Metal defaults
    to flash attention; an explicit ``flash_attn=False`` disables it.
    """

    use_gpu: bool | None = None
    flash_attn: bool | None = None
    gpu_device: int | None = None
    threads: int | None = None

    def __post_init__(self) -> None:
        for name in ("use_gpu", "flash_attn"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean, got {value!r}")
        if self.gpu_device is not None and (
            isinstance(self.gpu_device, bool)
            or not isinstance(self.gpu_device, int)
            or self.gpu_device < 0
        ):
            raise ValueError(f"gpu_device must be a non-negative integer, got {self.gpu_device!r}")
        if self.gpu_device is not None and self.use_gpu is False:
            raise ValueError("gpu_device conflicts with use_gpu=False")
        if self.flash_attn is True and self.use_gpu is False:
            raise ValueError("flash_attn=True requires use_gpu=True")
        _positive("threads", self.threads)

    def requested(self) -> dict[str, Any]:
        return {
            field.name: value
            for field in fields(self)
            if (value := getattr(self, field.name)) is not None
        }


@dataclass(frozen=True, slots=True, init=False)
class LocalTranscriptionConfig:
    """Local Whisper model file and backend overrides; ReaderConfig owns source admission.

    ``model`` is a local ggml file path (absolute, ``./``, ``../`` or ``~``); omitted, Chowder's
    managed English default is used.
    """

    model: str | None = None
    whisper_cpp: WhisperCppConfig = dataclass_field(default_factory=WhisperCppConfig)

    def __init__(
        self,
        *,
        model: str | None = None,
        whisper_cpp: WhisperCppConfig | Mapping[str, Any] | None = None,
    ) -> None:
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ValueError("transcription.model must be a non-empty local file path")
        runtime = (
            WhisperCppConfig()
            if whisper_cpp is None
            else _from_mapping(WhisperCppConfig, whisper_cpp, field_name="whisper_cpp")
        )
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "whisper_cpp", runtime)

    def requested(self) -> dict[str, Any]:
        values: dict[str, Any] = {"whisper_cpp": self.whisper_cpp.requested()}
        if self.model is not None:
            values["model"] = self.model
        return values


@dataclass(frozen=True, slots=True, init=False)
class LocalRuntimeConfig:
    """Local backend defaults for Chowder's managed models."""

    llama_cpp: LlamaCppConfig = dataclass_field(default_factory=LlamaCppConfig)
    onnx_runtime: OnnxRuntimeConfig = dataclass_field(default_factory=OnnxRuntimeConfig)
    transcription: LocalTranscriptionConfig = dataclass_field(
        default_factory=LocalTranscriptionConfig
    )

    def __init__(
        self,
        *,
        llama_cpp: LlamaCppConfig | Mapping[str, Any] | None = None,
        onnx_runtime: OnnxRuntimeConfig | Mapping[str, Any] | None = None,
        transcription: LocalTranscriptionConfig | Mapping[str, Any] | None = None,
    ) -> None:
        llama = (
            LlamaCppConfig()
            if llama_cpp is None
            else _from_mapping(LlamaCppConfig, llama_cpp, field_name="llama_cpp")
        )
        onnx = (
            OnnxRuntimeConfig()
            if onnx_runtime is None
            else _from_mapping(OnnxRuntimeConfig, onnx_runtime, field_name="onnx_runtime")
        )
        transcription_config = (
            LocalTranscriptionConfig()
            if transcription is None
            else _from_mapping(LocalTranscriptionConfig, transcription, field_name="transcription")
        )
        object.__setattr__(self, "llama_cpp", llama)
        object.__setattr__(self, "onnx_runtime", onnx)
        object.__setattr__(self, "transcription", transcription_config)

    def requested(self) -> dict[str, Any]:
        """Complete, pickle-safe requested configuration for status and worker boundaries."""
        return {
            "llama_cpp": self.llama_cpp.requested(),
            "onnx_runtime": self.onnx_runtime.requested(),
            "transcription": self.transcription.requested(),
        }


def normalize_local_runtime(
    value: LocalRuntimeConfig | Mapping[str, Any] | None,
) -> LocalRuntimeConfig:
    """Normalize the one accepted Engine input into the typed immutable representation."""
    if value is None:
        return LocalRuntimeConfig()
    return _from_mapping(LocalRuntimeConfig, value, field_name="local_runtime")


__all__ = [
    "LlamaCppConfig",
    "LocalRuntimeConfig",
    "LocalTranscriptionConfig",
    "OnnxRuntimeConfig",
    "WhisperCppConfig",
]
