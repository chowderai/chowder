"""Convert a true/false/unknown sequence classifier into Chowder's Boolean classifier GGUF.

    python tools/convert_boolean_classifier.py HF_DIR LLAMA_CPP_DIR OUT.gguf [--outtype bf16]

The Boolean route serves a three-way classifier through an unmodified ``llama-server``. A
sequence-classification checkpoint reads its ``score`` head (``Linear(hidden, 3, bias=False)``)
over the final-normed hidden state of the last prompt token, which is exactly the input a causal
LM's output head sees. So the GGUF's output tensor is zero except three rows, the classifier's
weights, placed at the token ids of the label words ``true``, ``false`` and ``unknown``. At the last
prompt position those three logits equal the classifier's logits; a softmax over just the three is
its probability vector (the transport restricts sampling to them, so the other, zero, logits never
take part). Input token embeddings stay unchanged; the classifier output head is separate; llama.cpp needs no patch.

The GGUF also carries the classifier's serving contract under ``chowder.classifier.*``, so one file
describes how to call it and its content hash covers that contract:

- ``labels`` / ``label_token_ids``: the label order and the output rows that hold them;
- ``user_template``: the user turn, with ``{document}`` and ``{proposition}`` placeholders;
- ``chat_template``, ``hf_tokenizer``, ``hf_tokenizer_config``: the checkpoint's own Jinja chat
  template and Hugging Face tokenizer, so Chowder renders and tokenizes the prompt exactly as the
  checkpoint was trained, and sends token ids rather than text;
- ``max_prompt_tokens`` / ``truncation``: the training length and side (``left`` keeps the
  proposition, which comes last).

Run with the converter dependencies of the llama.cpp checkout that matches Chowder's pinned
``llama-server`` build (see ``tools/convert_boolean_classifier.py``), plus ``transformers``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

LABELS = ("true", "false", "unknown")
CONTRACT = "chowder-classifier-v1"
KEY = "chowder.classifier."

# Bitsy's serving contract (its training template): grounding line, document first, proposition
# last, and the answer cue. Placeholders are substituted in one pass by the transport.
BITSY_USER_TEMPLATE = (
    "Decide using only the document below. Do not use outside knowledge, even if you know the "
    "answer.\n\n"
    "## Document:\n{document}\n\n## Proposition:\n{proposition}\n\n"
    "The answer to the proposition based on the document is:"
)


def label_token_ids(encode: Any) -> list[int]:
    """The single token id of each label word, in label order. ``encode(word)`` returns ids."""
    ids = []
    for word in LABELS:
        encoded = list(encode(word))
        if len(encoded) != 1:
            raise SystemExit(f"label {word!r} is not one token: {encoded}")
        ids.append(int(encoded[0]))
    if len(set(ids)) != len(ids):
        raise SystemExit(f"label tokens collide: {ids}")
    return ids


def classifier_output_rows(score: Any, vocab: int, ids: Sequence[int]) -> Any:
    """The ``(vocab, hidden)`` output matrix: zero except row ``ids[i]`` = ``score[i]``.

    ``score`` is any array with ``.shape`` and NumPy-style indexing (a NumPy array or a torch
    tensor); the result has its type and dtype."""
    if len(score.shape) != 2 or score.shape[0] != len(ids):
        raise SystemExit(f"score head must be ({len(ids)}, hidden), got {tuple(score.shape)}")
    if any(not 0 <= i < vocab for i in ids):
        raise SystemExit(f"label ids {list(ids)} outside a {vocab}-token vocabulary")
    head = score.new_zeros((vocab, score.shape[1])) if hasattr(score, "new_zeros") else None
    if head is None:
        import numpy as np

        head = np.zeros((vocab, score.shape[1]), dtype=score.dtype)
    for row, token in enumerate(ids):
        head[token] = score[row]
    return head


def contract_metadata(
    *,
    ids: Sequence[int],
    user_template: str,
    chat_template: str,
    tokenizer_json: str,
    tokenizer_config_json: str,
    max_prompt_tokens: int,
) -> dict[str, object]:
    """The ``chowder.classifier.*`` key/value pairs the GGUF carries (keys without the prefix)."""
    if "{document}" not in user_template or "{proposition}" not in user_template:
        raise SystemExit("user_template must contain {document} and {proposition}")
    return {
        "contract": CONTRACT,
        "labels": list(LABELS),
        "label_token_ids": [int(i) for i in ids],
        "user_template": user_template,
        "chat_template": chat_template,
        "hf_tokenizer": tokenizer_json,
        "hf_tokenizer_config": tokenizer_config_json,
        "max_prompt_tokens": int(max_prompt_tokens),
        "truncation": "left",
    }


def _chat_template(hf: Path) -> str:
    template_file = hf / "chat_template.jinja"
    if template_file.exists():
        return template_file.read_text()
    config = json.loads((hf / "tokenizer_config.json").read_text())
    template = config.get("chat_template")
    if not isinstance(template, str):
        raise SystemExit(f"{hf} has no chat_template.jinja or tokenizer_config chat_template")
    return template


def _causal_view(hf: Path, work: Path) -> Path:
    """The same files, with a config declaring an untied causal LM (and no classifier keys)."""
    view = work / "causal"
    view.mkdir(parents=True)
    for f in hf.iterdir():
        if f.name != "config.json" and f.is_file():
            os.symlink(f.resolve(), view / f.name)
    config = json.loads((hf / "config.json").read_text())
    expected = {str(i): label for i, label in enumerate(LABELS)}
    if config.get("id2label") != expected:
        raise SystemExit(f"id2label must be {expected}, got {config.get('id2label')}")
    architectures = config.get("architectures") or []
    causal = [a.replace("TextForSequenceClassification", "ForCausalLM") for a in architectures]
    causal = [a.replace("ForSequenceClassification", "ForCausalLM") for a in causal]
    config.update(architectures=causal, tie_word_embeddings=False)
    for key in ("id2label", "label2id", "num_labels", "problem_type"):
        config.pop(key, None)
    (view / "config.json").write_text(json.dumps(config, indent=2))
    return view


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("hf", type=Path, help="sequence-classification checkpoint directory")
    ap.add_argument("llama_cpp", type=Path, help="llama.cpp checkout (convert_hf_to_gguf.py)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--outtype", default="bf16")
    ap.add_argument("--max-prompt-tokens", type=int, default=12288)
    ap.add_argument("--no-mtp", action="store_true", help="pass --no-mtp (Qwen3.5/3.6 bases)")
    args = ap.parse_args()

    from safetensors import safe_open
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.hf))
    ids = label_token_ids(lambda word: tokenizer.encode(word, add_special_tokens=False))
    with safe_open(str(args.hf / "model.safetensors"), "pt") as f:
        score = f.get_tensor("score.weight")
        vocab, _hidden = f.get_slice("model.embed_tokens.weight").get_shape()
    head = classifier_output_rows(score, vocab, ids)
    metadata = contract_metadata(
        ids=ids,
        user_template=BITSY_USER_TEMPLATE,
        chat_template=_chat_template(args.hf),
        tokenizer_json=(args.hf / "tokenizer.json").read_text(),
        tokenizer_config_json=(args.hf / "tokenizer_config.json").read_text(),
        max_prompt_tokens=args.max_prompt_tokens,
    )
    print(f"label ids {dict(zip(LABELS, ids))}; output {vocab} rows", flush=True)

    sys.path.insert(0, str(args.llama_cpp))
    sys.path.insert(0, str(args.llama_cpp / "gguf-py"))
    import convert_hf_to_gguf as convert
    from conversion import get_model_class
    from conversion.base import LazyTorchTensor

    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        view = _causal_view(args.hf, Path(tmp))
        architecture = json.loads((view / "config.json").read_text())["architectures"][0]
        model_class = get_model_class(architecture)
        index_tensors = model_class.index_tensors
        set_parameters = model_class.set_gguf_parameters

        def patched_index_tensors(self: Any, remote_hf_model_id: Any = None) -> Any:
            tensors = index_tensors(self, remote_hf_model_id)
            if tensors.pop("score.weight", None) is None:
                raise SystemExit("score.weight not found: is this a sequence-classification model?")
            tensors["lm_head.weight"] = lambda: LazyTorchTensor.from_eager(head)
            return tensors

        def patched_set_parameters(self: Any) -> None:
            set_parameters(self)
            writer = self.gguf_writer
            for key, value in metadata.items():
                if isinstance(value, str):
                    writer.add_string(KEY + key, value)
                elif isinstance(value, int):
                    writer.add_uint32(KEY + key, value)
                else:
                    writer.add_array(KEY + key, value)

        model_class.index_tensors = patched_index_tensors
        model_class.set_gguf_parameters = patched_set_parameters
        argv = ["convert_hf_to_gguf.py", str(view), "--outfile", str(args.out)]
        argv += ["--outtype", args.outtype] + (["--no-mtp"] if args.no_mtp else [])
        sys.argv = argv
        convert.main()


if __name__ == "__main__":
    main()
