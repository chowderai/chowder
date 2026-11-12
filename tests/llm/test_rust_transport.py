"""Integration test: the Rust inference transport (`_native.boolean_batch`) classifies
correctly end to end against a real llama-server — it builds the user-turn content, does the HTTP
`/v1/chat/completions`, and parses the response, all in Rust. There is no Python client any more,
so we assert the verdict DIRECTLY on obvious cases.

Gated: spawns a real llama-server on the boolean GGUF (needs the model + HF_TOKEN). Run with
``CHOWDER_TEST_INFER_BOOLEAN_MODEL=1``.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("CHOWDER_TEST_INFER_BOOLEAN_MODEL"),
    reason=(
        "set CHOWDER_TEST_INFER_BOOLEAN_MODEL=1 to spawn a real llama-server on the boolean GGUF"
    ),
)

# Each pair is (question, document, expected answer) on a deliberately unambiguous case, so the
# temp-0 verdict is stable across GPU runs.
_CASES = [
    ("Does this mention revenue?", "The company reported strong quarterly revenue growth.", True),
    ("Is this about cats?", "The earnings call covered margins and full-year guidance.", False),
    ("Does this discuss the weather?", "It was a bright sunny day with clear blue skies.", True),
    (
        "Is the document about finance?",
        "The quarterly financial report detailed revenue, net income, and cash flow.",
        True,
    ),
]


def test_rust_transport_classifies_obvious_cases() -> None:
    from chowder import LocalRuntimeConfig
    from chowder._native import AiServingRuntime, LocalModelManager, boolean_batch
    from chowder.llm.models import BOOLEAN_LLAMA_CPP
    from chowder.llm.models.boolean import BOOLEAN_MODEL, boolean_model
    from chowder.llm.runtime_config import LocalRuntimeState
    from chowder.llm.workloads import WorkloadId

    # Resolve at use time so a clean gated run downloads the managed GGUF. BOOLEAN_MODEL is the
    # deliberately network-free import-time template and may still carry its cache-miss sentinel.
    # Apply the production runtime plan too: it resolves the managed llama-server and carries that
    # exact path on the immutable model spec to the native manager. This test deliberately calls
    # the native transport directly, so there is no Engine layer to perform that handoff for it.
    model = LocalRuntimeState(LocalRuntimeConfig()).apply(
        boolean_model(),
        WorkloadId.INFER_BOOLEAN,
        BOOLEAN_LLAMA_CPP,
    )
    assert model.server_binary is not None
    manager = LocalModelManager(idle_seconds=0)
    url, lease, concurrency = manager.pin("test:boolean-transport", lambda: model)
    assert concurrency == model.runtime.parallel
    try:
        parsed = boolean_batch(
            url,
            [q for q, _, _ in _CASES],
            [d for _, d, _ in _CASES],
            concurrency=BOOLEAN_MODEL.runtime.parallel,
            runtime=AiServingRuntime(max_inflight=concurrency),
        )
        for index, (q, _, expected) in enumerate(_CASES):
            answer = parsed["output"][index]
            confidence = parsed["confidence"][index]
            raw_token = parsed["raw_token"][index]

            assert answer is expected, f"Rust said {answer!r} for {q!r} (expected {expected!r})"
            assert isinstance(raw_token, str) and raw_token
            assert parsed["confidence_method"][index] == "emitted_token_probability"
            assert parsed["confidence_error"][index] is None
            assert parsed["error"][index] is None
            # Confidence = the emitted token's probability. infer ALWAYS requests logprobs on the
            # chat endpoint, so a real server MUST return one — a None here means the chat logprobs
            # path broke (e.g. a llama.cpp response-shape change), which we want to fail loudly.
            assert isinstance(confidence, float) and 0.0 <= confidence <= 1.0, (
                f"expected a [0, 1] confidence for {q!r}, got {confidence!r}"
            )
    finally:
        lease.release()
        manager.close()
