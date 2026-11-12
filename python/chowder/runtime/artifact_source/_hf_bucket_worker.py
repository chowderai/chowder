"""Private subprocess entry point for cancellable Hugging Face Bucket Xet batches."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from chowder.runtime._isolated_worker import worker_main


def download(request: Any, _emit: Callable[[object], None]) -> None:
    from huggingface_hub import HfApi
    from huggingface_hub.utils.tqdm import disable_progress_bars

    bucket_id, files, token = request
    disable_progress_bars()
    HfApi().download_bucket_files(bucket_id, files, raise_on_missing_files=True, token=token)


if __name__ == "__main__":
    worker_main(download)
