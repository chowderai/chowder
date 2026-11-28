"""Remote compute is opted into, never implied: ``CHOWDER_API_URL`` and ``CHOWDER_API_TOKEN`` say
where and who; ``location=``, ``remote=`` or ``CHOWDER_REMOTE`` say whether. No engine here is
dialled: construction alone decides the mode."""

import chowder
import pytest

URL = "grpc://127.0.0.1:50051"


@pytest.fixture(autouse=True)
def _configured_but_not_opted_in(monkeypatch):
    monkeypatch.delenv("CHOWDER_REMOTE", raising=False)
    monkeypatch.setenv("CHOWDER_API_URL", URL)
    monkeypatch.setenv("CHOWDER_API_TOKEN", "acct.front")


def _mode(**kwargs) -> tuple[str, str | None]:
    with chowder.Engine(progress=False, **kwargs) as engine:
        status = engine.status()
        return status["mode"], status.get("location")


def test_a_configured_url_and_token_alone_keep_an_engine_local():
    assert _mode()[0] == "local"


def test_a_configured_url_and_token_alone_keep_module_level_sql_local():
    chowder.close()
    try:
        assert chowder.sql("SELECT 1 AS x").to_arrow_table().to_pylist() == [{"x": 1}]
        assert chowder.default_engine().status()["mode"] == "local"
    finally:
        chowder.close()


def test_the_retired_endpoint_name_is_ignored(monkeypatch):
    monkeypatch.delenv("CHOWDER_API_URL")
    monkeypatch.setenv("CHOWDER_FLIGHT_COMPUTE_ENDPOINT", URL)
    assert _mode()[0] == "local"


@pytest.mark.parametrize("value", ["0", "false", ""])
def test_chowder_remote_off_keeps_an_engine_local(monkeypatch, value):
    monkeypatch.setenv("CHOWDER_REMOTE", value)
    assert _mode()[0] == "local"


def test_remote_true_connects_to_the_configured_url():
    assert _mode(remote=True) == ("remote", URL)


def test_chowder_remote_opts_in_and_remote_false_overrides_it(monkeypatch):
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    assert _mode() == ("remote", URL)
    assert _mode(remote=False)[0] == "local"


def test_an_explicit_location_is_remote_and_wins_over_the_url():
    other = "grpc://127.0.0.1:50052"
    assert _mode(location=other) == ("remote", other)
    assert _mode(location=other, remote=True) == ("remote", other)


@pytest.mark.parametrize("url", [None, "", "  "], ids=["unset", "empty", "whitespace"])
@pytest.mark.parametrize("via_env", [False, True], ids=["remote-argument", "remote-env"])
def test_remote_without_a_url_requires_an_endpoint(monkeypatch, url, via_env):
    if url is None:
        monkeypatch.delenv("CHOWDER_API_URL")
    else:
        monkeypatch.setenv("CHOWDER_API_URL", url)
    if via_env:
        monkeypatch.setenv("CHOWDER_REMOTE", "1")
    with pytest.raises(ValueError, match=r"Set CHOWDER_API_URL or pass location="):
        _mode(remote=None if via_env else True)
    assert _mode(remote=False)[0] == "local"


def test_location_with_remote_false_is_contradictory():
    with pytest.raises(ValueError, match="remote=False contradicts it"):
        chowder.Engine(location=URL, remote=False)


@pytest.mark.parametrize("value", [1, "yes", 0])
def test_remote_is_a_bool(value):
    with pytest.raises(ValueError, match="remote must be True or False"):
        chowder.Engine(remote=value)


def test_num_gpus_follows_the_resolved_mode(monkeypatch):
    with pytest.raises(ValueError, match="num_gpus applies to a remote location"):
        chowder.Engine(num_gpus=2)
    with chowder.Engine(remote=True, num_gpus=2, progress=False):
        pass
