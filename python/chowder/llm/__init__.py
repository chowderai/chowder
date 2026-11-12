"""``chowder.llm`` — local LLM inference + AI function primitives.

This layer is **domain-neutral**: it knows nothing about PDFs. Production residency and process
authority live in Rust's ``LocalModelManager``. This package holds:

- ``LocalModelManager`` — the one native ``llama-server`` lifecycle and command authority used by
  production, tests, and benchmarks.
- ``LlmModel`` — frozen spec for a model: gguf path + server params.
  Bespoke models register one instance per model under
  ``chowder.llm.models.<name>``.
- AI model routes (``chowder.llm.models.boolean`` etc.) — typed
  callables built on top of the server. The first primitive is
  ``BOOLEAN_MODEL``: specialized boolean reading comprehension behind ``infer(..., BOOLEAN)``.

Discipline: ``chowder.llm.*`` MUST NOT import ``chowder.pdf.*`` — enforced
by ``tests/test_layer_discipline.py``. The PDF layer wires LLM primitives
into its own DAG; the LLM layer never reaches back into PDF.
"""

from chowder.llm.host import LocalModelManager
from chowder.llm.model_spec import LlmModel
from chowder.model_runtime import LlamaCppConfig

__all__ = [
    "LlamaCppConfig",
    "LlmModel",
    "LocalModelManager",
]
