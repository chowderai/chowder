"""The stock oracle must be the DataFusion release Chowder links, or differences are noise."""

from __future__ import annotations

import re
from pathlib import Path

_LOCK = Path(__file__).resolve().parents[2] / "Cargo.lock"


def locked_datafusion() -> str:
    text = _LOCK.read_text()
    found = re.search(r'name = "datafusion"\nversion = "([^"]+)"', text)
    if found is None:
        raise RuntimeError("datafusion not found in Cargo.lock")
    return found.group(1)


def check_stock_version() -> None:
    import datafusion

    locked = locked_datafusion()
    if datafusion.__version__ != locked:
        raise RuntimeError(
            f"the stock oracle is datafusion {datafusion.__version__} but Cargo.lock links "
            f"{locked}: bump the dev extra's datafusion pin to match"
        )
