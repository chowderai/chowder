"""Resolve one literal HF file for source consumers, without globbing or listing."""

from __future__ import annotations

from collections.abc import Callable

from chowder.engine._backends import _hf_source_url
from chowder.runtime._isolated_worker import worker_main


def resolve(source: str, _emit: Callable[[object], None]) -> str:
    from huggingface_hub import HfFileSystem

    return _hf_source_url(HfFileSystem(), source, {}, literal_file=True)


if __name__ == "__main__":
    worker_main(resolve)
