"""The Boolean classifier converter's layout and contract, without a real checkpoint.

The conversion itself (llama.cpp's converter over a 6.6 GB checkpoint) runs on a GPU host; its
output was checked against the original model there (``tools/convert_boolean_classifier.py``). These
tests pin the parts that decide correctness: which output rows hold the classifier, and the
contract the GGUF carries.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


def _tool() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "tools" / "convert_boolean_classifier.py"
    spec = importlib.util.spec_from_file_location("_convert_boolean_classifier_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_output_layer_is_zero_except_the_three_label_rows():
    tool = _tool()
    score = np.arange(12, dtype=np.float32).reshape(3, 4) + 1
    head = tool.classifier_output_rows(score, 10, [7, 2, 5])
    assert head.shape == (10, 4) and head.dtype == np.float32
    np.testing.assert_array_equal(head[[7, 2, 5]], score)
    assert not head[[0, 1, 3, 4, 6, 8, 9]].any()


def test_a_misshapen_head_or_out_of_range_label_is_refused():
    tool = _tool()
    with pytest.raises(SystemExit, match="score head"):
        tool.classifier_output_rows(np.zeros((2, 4)), 10, [1, 2, 3])
    with pytest.raises(SystemExit, match="outside"):
        tool.classifier_output_rows(np.zeros((3, 4)), 10, [1, 2, 10])


def test_each_label_must_be_one_distinct_token():
    tool = _tool()
    vocab = {"true": [11], "false": [12], "unknown": [13]}
    assert tool.label_token_ids(vocab.__getitem__) == [11, 12, 13]
    with pytest.raises(SystemExit, match="not one token"):
        tool.label_token_ids({**vocab, "unknown": [13, 14]}.__getitem__)
    with pytest.raises(SystemExit, match="collide"):
        tool.label_token_ids({**vocab, "false": [11]}.__getitem__)


def test_the_contract_carries_the_serving_template_and_training_length():
    tool = _tool()
    contract = tool.contract_metadata(
        ids=[11, 12, 13],
        user_template=tool.BITSY_USER_TEMPLATE,
        chat_template="{{ messages }}",
        tokenizer_json="{}",
        tokenizer_config_json="{}",
        max_prompt_tokens=12288,
    )
    assert contract["contract"] == "chowder-classifier-v1"
    assert contract["labels"] == ["true", "false", "unknown"]
    assert contract["label_token_ids"] == [11, 12, 13]
    assert contract["max_prompt_tokens"] == 12288 and contract["truncation"] == "left"
    # Bitsy's training template: grounding line, document first, proposition last, answer cue.
    template = str(contract["user_template"])
    assert template.startswith("Decide using only the document below.")
    assert template.index("{document}") < template.index("{proposition}")
    assert template.endswith("The answer to the proposition based on the document is:")
    with pytest.raises(SystemExit, match="must contain"):
        tool.contract_metadata(
            ids=[1, 2, 3],
            user_template="no slots",
            chat_template="",
            tokenizer_json="",
            tokenizer_config_json="",
            max_prompt_tokens=1,
        )
