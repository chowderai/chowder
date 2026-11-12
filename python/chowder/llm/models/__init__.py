"""Model-specific specifications for the Boolean, embedding and structured infer routes.

Keep artifact selection and configuration with each route. Inference executes in Rust.
"""

from chowder.llm.models.boolean import (
    BOOLEAN_LLAMA_CPP,
    BOOLEAN_MODEL,
    boolean_model,
)
from chowder.llm.models.embed import (
    QWEN3_VL_EMBED_LLAMA_CPP,
    EmbedConfig,
    embed_model,
)
from chowder.llm.models.infer import (
    INFER_LLAMA_CPP,
    infer_model,
)

__all__ = [
    "BOOLEAN_LLAMA_CPP",
    "BOOLEAN_MODEL",
    "INFER_LLAMA_CPP",
    "QWEN3_VL_EMBED_LLAMA_CPP",
    "EmbedConfig",
    "boolean_model",
    "embed_model",
    "infer_model",
]
