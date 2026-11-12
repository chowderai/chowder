"""Write a Boolean classifier GGUF's serving contract as JSON, for a served classifier route.

    python tools/export_classifier_contract.py MODEL.gguf CONTRACT.json

A ``chowder.serve()`` Boolean route that fronts the classifier on a server with a ``/classify``
endpoint (the checkpoint's own weights in a pooling server) renders and tokenizes each row with
this contract, exactly as a local Engine does from the GGUF: the ``chowder.classifier.*`` keys,
unchanged. Pin the written file with its SHA-256 in the route's ``classifier_contract_sha256``. See
``tools/convert_boolean_classifier.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("gguf", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()

    from chowder.llm.gguf_meta import read_classifier_contract

    with args.gguf.open("rb") as stream:
        contract = read_classifier_contract(stream)
    if contract is None:
        raise SystemExit(f"{args.gguf} declares no chowder.classifier.* contract")
    data = json.dumps(contract, ensure_ascii=False, sort_keys=True, indent=1).encode()
    args.out.write_bytes(data)
    print(f"{args.out}  sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
