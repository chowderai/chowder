"""Contributor checks stay secret-free; authenticated staging must fail closed."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts/ci_artifact_access.py"


@pytest.fixture()
def access():
    spec = importlib.util.spec_from_file_location("_ci_access_test", HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def workflow(name):
    return yaml.load((ROOT / f".github/workflows/{name}.yml").read_text(), Loader=yaml.BaseLoader)


@pytest.mark.parametrize("token", [None, "", "   "])
def test_private_staging_refuses_missing_token(access, token):
    with pytest.raises(ValueError, match="private-staging requires HF_TOKEN"):
        access.settings("private-staging", {} if token is None else {"HF_TOKEN": token}, None)


def test_staging_preserves_credentials_without_changing_caches(access):
    result = access.settings("private-staging", {"HF_TOKEN": "fixture-token"}, None)
    assert result == {"CHOWDER_CI_ARTIFACT_ACCESS": "private-staging", "HF_TOKEN": "fixture-token"}


def test_anonymous_clears_auth_and_runtime_overrides(access, tmp_path):
    result = access.settings("anonymous", {"HF_TOKEN": "must-not-be-used"}, tmp_path / "fresh")
    for key in [
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACEHUB_API_TOKEN",
        "CHOWDER_ARTIFACT_SOURCE",
        "CHOWDER_LLAMA_SERVER_BIN",
        "CHOWDER_WHISPER_RUNTIME_DIR",
        "GGML_BACKEND_PATH",
    ]:
        assert result[key] == ""
    assert result["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert result["PYTHON_DOTENV_DISABLED"] == "1"
    for key in ["HF_HOME", "CHOWDER_MODEL_CACHE_DIR", "CHOWDER_CACHE_DIR"]:
        assert Path(result[key]).is_relative_to(tmp_path / "fresh")


def test_anonymous_refuses_warm_cache(access, tmp_path):
    with pytest.raises(ValueError, match="must not already exist"):
        access.settings("anonymous", {}, tmp_path)
    with pytest.raises(ValueError, match="fresh cache root"):
        access.settings("anonymous", {}, None)


def test_environment_output_cannot_inject_another_variable(access):
    with pytest.raises(ValueError, match="single-line"):
        access.settings("private-staging", {"HF_TOKEN": "fixture\nOTHER=value"}, None)


def test_cli_default_requires_token_before_writing_output(tmp_path):
    env = {**os.environ, "HF_TOKEN": ""}
    output = tmp_path / "access.env"
    result = subprocess.run(
        [sys.executable, str(HELPER), "--output", str(output)],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert "private-staging requires HF_TOKEN" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("mode", ["private-staging", "anonymous"])
def test_cli_dotenv_rules_and_no_token_logging(tmp_path, mode):
    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    helper = scripts / HELPER.name
    shutil.copyfile(HELPER, helper)
    (project / ".env").write_text("HF_TOKEN=fixture-from-dotenv\n")
    env = {k: v for k, v in os.environ.items() if k not in {"HF_TOKEN", "PYTHON_DOTENV_DISABLED"}}
    output = tmp_path / "access.env"
    result = subprocess.run(
        [
            sys.executable,
            str(helper),
            "--mode",
            mode,
            "--load-dotenv",
            "--cache-root",
            str(tmp_path / "fresh"),
            "--output",
            str(output),
        ],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert values["HF_TOKEN"] == ("fixture-from-dotenv" if mode == "private-staging" else "")
    assert "fixture-from-dotenv" not in result.stdout + result.stderr
    assert output.stat().st_mode & 0o077 == 0


def test_pr_checks_use_unprivileged_trigger_and_native_free_tools():
    pr = workflow("pr")
    assert "pull_request" in pr["on"] and "pull_request_target" not in pr["on"]
    assert pr["permissions"] == {"contents": "read"}
    text = (ROOT / ".github/workflows/pr.yml").read_text()
    assert "secrets." not in text and "uv sync" not in text
    assert "cargo fmt --check" in text and "--no-project" in text
    assert "tests/test_ci_artifact_access.py" in text


def test_artwork_only_changes_skip_expensive_workflows():
    for name in ["ci", "bench"]:
        assert "assets/**" in workflow(name)["on"]["push"]["paths-ignore"]


def test_anonymous_is_explicit_and_staging_remains_default():
    ci = workflow("ci")
    mode = ci["on"]["workflow_dispatch"]["inputs"]["artifact_access"]
    assert mode["default"] == "private-staging"
    assert set(mode["options"]) == {"private-staging", "anonymous"}
    steps = ci["jobs"]["test"]["steps"]
    credentials = [step for step in steps if "HF_TOKEN" in step.get("env", {})]
    assert [step["name"] for step in credentials] == ["Configure artifact access"]
    assert "private-staging" in credentials[0]["run"]


def test_ci_does_not_cache_authenticated_artifacts():
    steps = workflow("ci")["jobs"]["test"]["steps"]
    for step in steps:
        if step.get("uses", "").startswith("actions/cache"):
            cache = step["with"]
            assert "chowder-e2e-artifacts" not in cache.get("key", "")
            assert ".cache/huggingface" not in cache.get("path", "")
            assert ".cache/chowder" not in cache.get("path", "")


def test_private_fixture_gates_stay_authenticated_and_models_run_in_both_modes():
    steps = {s.get("name"): s for s in workflow("ci")["jobs"]["test"]["steps"]}
    private = steps["Run authenticated network integration tests"]
    anonymous = steps["Run anonymous public network integration tests"]
    assert "!= 'anonymous'" in private["if"] and "== 'anonymous'" in anonymous["if"]
    assert "test_hf_tabular_real_private_bearer_auth" in private["run"]
    assert "test_read_videos_private_hf_range_e2e" in private["run"]
    assert "test_hf_tabular_real_public" in anonymous["run"]
    assert "private" not in anonymous["run"] and "test_read_mcap" not in anonymous["run"]
    for name in ["Run model-gated integration tests", "Run Whisper-gated integration tests"]:
        assert "artifact_access" not in steps[name]["if"]


def test_mac_cli_offers_explicit_anonymous_mode_without_building():
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/run_full_ci_macos.sh"), "--help"],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0
    assert "--anonymous" in result.stdout and "private staging with HF_TOKEN" in result.stdout


def test_github_env_append_clears_ambient_credentials(tmp_path):
    output = tmp_path / "github.env"
    output.write_text("UNCHANGED=value\n")
    env = {**os.environ, "HF_TOKEN": "fixture-ambient-token", "HUGGING_FACE_HUB_TOKEN": "legacy"}
    result = subprocess.run(
        [
            sys.executable,
            str(HELPER),
            "--mode",
            "anonymous",
            "--cache-root",
            str(tmp_path / "fresh"),
            "--output",
            str(output),
            "--append",
        ],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert values["UNCHANGED"] == "value"
    assert values["HF_TOKEN"] == values["HUGGING_FACE_HUB_TOKEN"] == ""
    assert "fixture-ambient-token" not in result.stdout + result.stderr


@pytest.mark.parametrize("hub_staging", ["0", "1"])
def test_anonymous_isolates_real_hub_sdk_token_and_caches(access, tmp_path, hub_staging):
    warm = tmp_path / "ambient"
    warm.mkdir()
    token = warm / "token"
    token.write_text("hf_fixture_not_a_real_credential")
    env = {**os.environ, "HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}
    for key in [
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_ASSETS_CACHE",
        "HUGGINGFACE_ASSETS_CACHE",
        "HF_XET_CACHE",
    ]:
        env[key] = str(warm / key.lower())
    env.update(HF_TOKEN_PATH=str(token), HUGGINGFACE_CO_STAGING="0")
    probe = r"""
import json
import sys
from pathlib import Path

def deny_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise AssertionError("SDK regression must remain offline")
sys.addaudithook(deny_network)
from huggingface_hub import constants, get_token
from huggingface_hub.utils import build_hf_headers
root = Path(sys.argv[1])
paths = [constants.HF_TOKEN_PATH, constants.HF_STORED_TOKENS_PATH,
         constants.HF_HUB_CACHE, constants.HUGGINGFACE_HUB_CACHE,
         constants.HF_ASSETS_CACHE, constants.HUGGINGFACE_ASSETS_CACHE,
         constants.HF_XET_CACHE]
assert all(Path(path).is_relative_to(root) for path in paths)
value = get_token()
headers = build_hf_headers(token=value)
print(json.dumps({"token_found": value is not None,
                  "authorization": "authorization" in headers,
                  "production_endpoint": constants.ENDPOINT == "https://huggingface.co"}))
"""

    def inspect(child_env, root):
        result = subprocess.run(
            [sys.executable, "-c", probe, str(root)],
            env=child_env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout)

    # Positive control: the real SDK discovers the synthetic saved credential.
    assert inspect(env, warm)["token_found"]
    assert inspect(env, warm)["authorization"]
    env.update(HUGGINGFACE_CO_STAGING=hub_staging, HF_ENDPOINT="https://invalid.example")
    fresh = tmp_path / "fresh"
    env.update(access.settings("anonymous", env, fresh))
    assert inspect(env, fresh) == {
        "token_found": False,
        "authorization": False,
        "production_endpoint": True,
    }


def test_release_wheel_builds_are_manually_dispatched_with_artifact_access():
    release = workflow("release-wheels")
    manylinux = workflow("wheel-manylinux")
    assert set(release["on"]) == {"workflow_dispatch"}
    assert set(manylinux["on"]) == {"workflow_dispatch", "workflow_call"}
    assert release["jobs"]["linux"]["secrets"] == {"HF_TOKEN": "${{ secrets.HF_TOKEN }}"}
    assert "HF_TOKEN" in manylinux["on"]["workflow_call"]["secrets"]
