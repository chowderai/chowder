"""Test-suite environment setup.

Load the repository's .env without overriding developer or CI environment values.
Default to disabled progress and hermetic managed-runtime acquisition; focused
integration gates opt back in, and explicit environment overrides take precedence.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_REPO_ROOT / ".env", override=False)

# Disable progress by default for tests; focused tests opt back in. setdefault
# preserves an explicit developer override.
os.environ.setdefault("CHOWDER_PROGRESS", "0")

# Disable managed llama acquisition for hermetic tests, including plan fingerprinting.
# Network integration tests opt back in; explicit developer overrides win.
os.environ.setdefault("CHOWDER_MANAGED_LLAMA_BIN", "0")

# Disable managed whisper acquisition during planning for hermetic tests. Local
# runtime directories remain available; gated CI steps opt back in to acquisition.
os.environ.setdefault("CHOWDER_MANAGED_WHISPER_RUNTIME", "0")

# Load the wheel's own ONNX Runtime by default, so CUDA hosts stay hermetic. CUDA gates that
# qualify the managed runtime opt back in.
os.environ.setdefault("CHOWDER_MANAGED_ONNX_CUDA_RUNTIME", "0")
