"""Failed version probes are not successful, unversioned packages."""

import os

import pytest
from chowder._native import llama_server_build


@pytest.mark.skipif(os.name != "posix", reason="local server process management requires Unix")
@pytest.mark.parametrize("allow_unknown", ["0", "1"])
@pytest.mark.parametrize(
    ("output", "exit_code", "expected"),
    [
        ("version: 10454 (test)", 0, 10454),
        ("custom unversioned build", 0, None),
        ("version: 10454 (test)", 1, None),
    ],
)
def test_failed_probe_cannot_be_bypassed_as_unknown_build(
    tmp_path, monkeypatch, allow_unknown, output, exit_code, expected
):
    monkeypatch.setenv("CHOWDER_LLAMA_ALLOW_UNKNOWN_BUILD", allow_unknown)
    binary = tmp_path / "version-probe"
    binary.write_text(f"#!/bin/sh\nprintf '%s\\n' '{output}'\nexit {exit_code}\n")
    binary.chmod(0o700)
    if exit_code:
        with pytest.raises(RuntimeError, match=r"--version: version probe exited with exit code 1"):
            llama_server_build(str(binary))
    else:
        assert llama_server_build(str(binary)) == expected
