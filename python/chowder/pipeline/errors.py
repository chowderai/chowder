"""Native ErrorEnvelope carrier for per-item stage failures.

Downstream stages preserve envelopes; reducers use them to assemble partial output.
See ``python/chowder/pipeline/pipeline.py`` for the error-flow contract.
"""

from __future__ import annotations

# Explicit re-export (``as``): ``mypy --strict`` implies ``no_implicit_reexport``.
from chowder._native import ErrorEnvelope as ErrorEnvelope
