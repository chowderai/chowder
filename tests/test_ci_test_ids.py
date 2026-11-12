"""Every test a CI workflow names explicitly must exist.

pytest exits 4 on a node ID it can't find, and gated steps that list tests by name only run in
CI, so a renamed or deleted test would otherwise break main after merge.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODE_ID = re.compile(r"(tests/[\w/]+\.py)((?:::\w+)+)")


def test_workflow_test_ids_exist() -> None:
    named = {
        match.groups()
        for workflow in (ROOT / ".github/workflows").glob("*.yml")
        for match in NODE_ID.finditer(workflow.read_text())
    }
    assert named, "expected workflows to name tests explicitly"
    missing = []
    for path, parts in sorted(named):
        source = ROOT / path
        names = parts.strip(":").split("::")
        text = source.read_text() if source.exists() else ""
        if not all(
            re.search(rf"^\s*(?:async\s+)?(?:def|class)\s+{name}\b", text, re.M) for name in names
        ):
            missing.append(f"{path}{parts}")
    assert missing == [], f"workflows name tests that don't exist: {missing}"
