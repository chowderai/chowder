"""Import-light source admission requests, independent of model/runtime selection.

The reader adapters own execution. This module does not create workers, resolve
hardware, load models, or implement an adaptive concurrency policy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from chowder._config import config_from_mapping, positive_int


@dataclass(frozen=True, slots=True, kw_only=True)
class ReaderConfig:
    """Upper bound on concurrently admitted independent sources in one reader.

    One source can emit many incremental result batches. The bound does not
    configure decoder threads, model calls, document pages or output batch size.
    Existing process/service limits may impose a lower effective bound.
    """

    source_concurrency: int = 4

    def __post_init__(self) -> None:
        # Unlike optional model overrides, this request always has a concrete
        # positive bound; None must not silently mean unlimited or automatic.
        if self.source_concurrency is None:
            raise ValueError("reader.source_concurrency must be a positive integer, got None")
        positive_int("reader.source_concurrency", self.source_concurrency)

    def requested(self) -> dict[str, int]:
        return {"source_concurrency": self.source_concurrency}


def normalize_reader_config(value: ReaderConfig | Mapping[str, Any] | None) -> ReaderConfig:
    return (
        ReaderConfig()
        if value is None
        else config_from_mapping(ReaderConfig, value, field_name="reader_config")
    )
