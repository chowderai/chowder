"""Engine-neutral serving layer (``chowder.serving``) — secure-by-bind policy,
the ``SecurityConfig`` facts, the protocol registry, and import-lightness.

Pure stdlib (no pyarrow / no Flight transport), so unlike the Flight server
tests these run without importing pyarrow — which is the point: this layer is
reached on the lazy ``chowder.serve`` path and must stay framework-free."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from chowder import serving as s


@pytest.mark.parametrize(
    ("location", "loopback"),
    [
        ("grpc://127.0.0.1:8816", True),
        ("grpc://127.0.0.1:8816/", True),
        ("grpc://localhost:8816", True),
        ("grpc://[::1]:8816", True),
        ("grpc://0.0.0.0:8816", False),
        ("grpc://10.0.0.5:8816", False),
        ("grpc://example.com:8816", False),
        ("grpc://:8816", False),  # no host → conservatively non-loopback
    ],
)
def test_is_loopback_location(location: str, loopback: bool) -> None:
    assert s.is_loopback_location(location) is loopback


def test_default_location_is_loopback() -> None:
    assert s.is_loopback_location(s.DEFAULT_LOCATION)


def test_require_safe_bind_allows_loopback() -> None:
    s.SecurityConfig().require_safe_bind("grpc://127.0.0.1:8816")


def test_require_safe_bind_refuses_non_loopback() -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        s.SecurityConfig().require_safe_bind("grpc://0.0.0.0:8816")


def test_require_safe_bind_allowed_with_explicit_optin() -> None:
    s.SecurityConfig(allow_insecure_bind=True).require_safe_bind("grpc://0.0.0.0:8816")


def test_require_safe_bind_allowed_with_token() -> None:
    s.SecurityConfig(token="s3cret").require_safe_bind("grpc+tls://example.com:8816")


def test_from_env_reads_the_public_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHOWDER_FLIGHT_TOKEN", "tok")
    monkeypatch.setenv("CHOWDER_FLIGHT_TLS_CERT", "/c.pem")
    monkeypatch.setenv("CHOWDER_FLIGHT_TLS_KEY", "/k.pem")
    monkeypatch.setenv("CHOWDER_ALLOW_INSECURE_BIND", "1")
    cfg = s.SecurityConfig.from_env()
    assert cfg.token == "tok"
    assert cfg.tls_cert_path == "/c.pem"
    assert cfg.tls_key_path == "/k.pem"
    assert cfg.allow_insecure_bind is True


def test_from_env_empty_is_anonymous_plaintext(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "CHOWDER_FLIGHT_TOKEN",
        "CHOWDER_FLIGHT_TLS_CERT",
        "CHOWDER_FLIGHT_TLS_KEY",
        "CHOWDER_ALLOW_INSECURE_BIND",
    ):
        monkeypatch.delenv(var, raising=False)
    cfg = s.SecurityConfig.from_env()
    assert cfg.token is None
    assert cfg.has_tls() is False
    assert cfg.allow_insecure_bind is False


_INFER_ENV = (
    "CHOWDER_INFER_BOOLEAN_INFERENCE_URL",
    "CHOWDER_INFER_BOOLEAN_INFERENCE_MODEL_NAME",
    "CHOWDER_INFER_BOOLEAN_INFERENCE_MODEL_HASH",
    "CHOWDER_INFER_BOOLEAN_INFERENCE_CONCURRENCY",
    "CHOWDER_INFER_INFERENCE_URL",
    "CHOWDER_INFER_INFERENCE_MODEL_NAME",
    "CHOWDER_INFER_INFERENCE_MODEL_HASH",
    "CHOWDER_INFER_INFERENCE_CONCURRENCY",
    "CHOWDER_EMBED_INFERENCE_URL",
    "CHOWDER_EMBED_INFERENCE_MODEL_NAME",
    "CHOWDER_EMBED_INFERENCE_MODEL_HASH",
    "CHOWDER_EMBED_INFERENCE_CONCURRENCY",
    "CHOWDER_EMBED_INFERENCE_PROMPT_CONTRACT",
)


def test_inference_endpoints_from_env_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing set → advertise none (the Flight `infer` fallback; zero-config still works)."""
    for var in _INFER_ENV:
        monkeypatch.delenv(var, raising=False)
    assert s.inference_endpoints_from_env() == {}


def test_inference_endpoints_from_env_reads_url_and_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in _INFER_ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CHOWDER_INFER_BOOLEAN_INFERENCE_URL", "https://gpu:8080/")
    monkeypatch.setenv("CHOWDER_INFER_BOOLEAN_INFERENCE_MODEL_NAME", "qwen3-0.6b")
    monkeypatch.setenv("CHOWDER_INFER_BOOLEAN_INFERENCE_MODEL_HASH", "A0" * 32)
    monkeypatch.setenv("CHOWDER_INFER_INFERENCE_URL", "https://gpu:8082/")
    monkeypatch.setenv("CHOWDER_INFER_INFERENCE_MODEL_NAME", "qwen3.5-2b")
    monkeypatch.setenv("CHOWDER_INFER_INFERENCE_MODEL_HASH", "B1" * 32)
    monkeypatch.setenv("CHOWDER_INFER_INFERENCE_CONCURRENCY", "3")
    monkeypatch.setenv("CHOWDER_EMBED_INFERENCE_URL", "https://gpu:8081")  # url-only, no provenance
    monkeypatch.setenv("CHOWDER_EMBED_INFERENCE_CONCURRENCY", "2")
    monkeypatch.setenv("CHOWDER_EMBED_INFERENCE_PROMPT_CONTRACT", "raw")
    endpoints = s.inference_endpoints_from_env()
    assert endpoints == {
        "infer:bool": {
            "url": "https://gpu:8080",
            "model": "qwen3-0.6b",
            "model_hash": "a0" * 32,
        },
        "infer": {
            "url": "https://gpu:8082",
            "model": "qwen3.5-2b",
            "model_hash": "b1" * 32,
            "concurrency": 3,
        },
        "embed": {
            "url": "https://gpu:8081",
            "concurrency": 2,
            "prompt_contract": "raw",
        },
    }


@pytest.mark.parametrize("value", ["abc123", "g" * 64, "a" * 63, "a" * 65])
def test_inference_endpoint_rejects_malformed_model_hash(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    for var in _INFER_ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CHOWDER_INFER_INFERENCE_URL", "https://gpu:8082")
    monkeypatch.setenv("CHOWDER_INFER_INFERENCE_MODEL_HASH", value)

    with pytest.raises(
        ValueError,
        match="CHOWDER_INFER_INFERENCE_MODEL_HASH must be a 64-character hexadecimal SHA-256",
    ):
        s.inference_endpoints_from_env()


def test_embed_endpoint_defaults_to_managed_qwen_prompt_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in _INFER_ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CHOWDER_EMBED_INFERENCE_URL", "https://gpu:8081")
    assert s.inference_endpoints_from_env()["embed"]["prompt_contract"] == "qwen3-vl-chat-v1"


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_inference_endpoint_rejects_invalid_parallelism(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("CHOWDER_INFER_INFERENCE_URL", "https://gpu:8082")
    monkeypatch.setenv("CHOWDER_INFER_INFERENCE_CONCURRENCY", value)
    with pytest.raises(ValueError, match="positive integer"):
        s.inference_endpoints_from_env()


def test_embed_endpoint_rejects_unknown_prompt_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHOWDER_EMBED_INFERENCE_URL", "https://gpu:8081")
    monkeypatch.setenv("CHOWDER_EMBED_INFERENCE_PROMPT_CONTRACT", "guess")
    with pytest.raises(ValueError, match="PROMPT_CONTRACT"):
        s.inference_endpoints_from_env()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        (" on ", True),
        # Falsy strings must not enable insecure binding; bool(nonempty_string) is unsafe here.
        ("0", False),
        ("false", False),
        ("no", False),
        ("off", False),
        ("", False),
        ("garbage", False),  # unrecognized → safe default (false) + a warning
    ],
)
def test_allow_insecure_bind_parses_falsy_strings_as_false(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    monkeypatch.setenv("CHOWDER_ALLOW_INSECURE_BIND", value)
    if value == "garbage":
        with pytest.warns(RuntimeWarning, match="CHOWDER_ALLOW_INSECURE_BIND"):
            cfg = s.SecurityConfig.from_env()
    else:
        cfg = s.SecurityConfig.from_env()
    assert cfg.allow_insecure_bind is expected
    # And the rail itself: a falsy opt-in must still refuse an anonymous non-loopback bind.
    if not expected:
        with pytest.raises(ValueError):
            cfg.require_safe_bind("grpc://0.0.0.0:8816")


def test_tls_certificates_none_when_unset() -> None:
    assert s.SecurityConfig().tls_certificates() is None


def test_tls_certificates_requires_both(tmp_path: Path) -> None:
    cert = tmp_path / "c.pem"
    cert.write_bytes(b"CERT")
    cfg = s.SecurityConfig(tls_cert_path=str(cert))  # key missing
    with pytest.raises(ValueError, match="BOTH"):
        cfg.tls_certificates()


def test_tls_certificates_reads_both(tmp_path: Path) -> None:
    (tmp_path / "c.pem").write_bytes(b"CERTPEM")
    (tmp_path / "k.pem").write_bytes(b"KEYPEM")
    cfg = s.SecurityConfig(
        tls_cert_path=str(tmp_path / "c.pem"), tls_key_path=str(tmp_path / "k.pem")
    )
    assert cfg.tls_certificates() == [(b"CERTPEM", b"KEYPEM")]
    assert cfg.has_tls() is True


def test_registry_has_flight() -> None:
    assert s.PROTOCOL_REGISTRY["flight"] == "chowder.engine._flight"
    assert s.DEFAULT_PROTOCOL == "flight"


def test_run_server_unknown_protocol_raises() -> None:
    # Resolved before any bind, so this never touches the network.
    with pytest.raises(ValueError, match="unknown chowder protocol"):
        s.run_server("grpc://127.0.0.1:8816", protocol="bogus")


def test_run_server_surfaces_cleartext_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeServer:
        def serve(self) -> None:
            pass

    class FakeModule:
        @staticmethod
        def build_server(*_args: Any, **_kwargs: Any) -> FakeServer:
            return FakeServer()

    monkeypatch.setattr(
        s.SecurityConfig,
        "from_env",
        classmethod(lambda _cls: s.SecurityConfig(token="secret", allow_insecure_bind=True)),
    )
    monkeypatch.setattr(
        s,
        "inference_endpoints_from_env",
        lambda: {
            "infer": {
                "url": "http://gpu:8080",
                "model": "model",
                "model_hash": "sha256:abc",
            }
        },
    )
    monkeypatch.setattr(s.importlib, "import_module", lambda _path: FakeModule())
    monkeypatch.setattr(s, "_install_parent_death_watch", lambda: None)

    with pytest.warns(RuntimeWarning) as caught:
        s.run_server("grpc://10.0.0.5:8816")

    messages = [str(item.message) for item in caught]
    assert any("account key crosses the wire in cleartext" in message for message in messages)
    assert any(
        "server-side api_key goes to that tier in cleartext" in message for message in messages
    )


def test_parent_death_logging_cannot_prevent_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    sleeps: list[float] = []
    exits: list[int] = []

    def capture_watch(fd: int, callback: Any) -> None:
        captured.update(fd=fd, callback=callback)

    def broken_logger(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("broken host filter")

    monkeypatch.setenv(s.DEATH_FD_ENV, "123")
    monkeypatch.setattr(s, "watch_parent_death", capture_watch)
    monkeypatch.setattr(s._log, "warning", broken_logger)
    monkeypatch.setattr(s.time, "sleep", sleeps.append)
    monkeypatch.setattr(s.os, "_exit", exits.append)

    s._install_parent_death_watch()
    captured["callback"]()

    assert captured["fd"] == 123
    assert sleeps == [s._PARENT_DEATH_GRACE_S]
    assert exits == [0]


def test_serving_cli_accepts_server_owned_local_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_run_server(location: str, **kwargs: Any) -> None:
        captured["location"] = location
        captured.update(kwargs)

    monkeypatch.setattr(s, "run_server", fake_run_server)
    s._main(
        [
            "--location",
            "grpc://127.0.0.1:9999",
            "--local-runtime",
            '{"transcription":{"model":"/models/whisper.bin"}}',
        ]
    )

    assert captured == {
        "location": "grpc://127.0.0.1:9999",
        "protocol": "flight",
        "local_runtime": {"transcription": {"model": "/models/whisper.bin"}},
        "reader_config": None,
    }


def test_serving_rejects_removed_result_cache_option(monkeypatch: pytest.MonkeyPatch) -> None:
    import chowder

    retired = {"cache_dir": "/must-not-create"}
    for call in (chowder.serve, s.run_server):
        with pytest.raises(TypeError, match="cache_dir"):
            call(**retired)

    monkeypatch.setattr(s, "run_server", lambda *a, **kw: pytest.fail("server must not start"))
    with pytest.raises(SystemExit) as error:
        s._main(["--cache-dir", "/must-not-create"])
    assert error.value.code == 2


@pytest.mark.parametrize("value", ["[1, 2]", "not-json"])
@pytest.mark.parametrize("option", ["--local-runtime", "--reader-config"])
def test_serving_cli_rejects_invalid_runtime_config(value: str, option: str) -> None:
    with pytest.raises(SystemExit, match="2"):
        s._main([option, value])


def test_serving_cli_and_public_entrypoint_forward_reader_config(monkeypatch) -> None:
    import chowder

    calls = []
    monkeypatch.setattr(s, "run_server", lambda *args, **kwargs: calls.append((args, kwargs)))
    s._main(["--reader-config", '{"source_concurrency":8}'])
    assert calls[-1][1]["reader_config"] == {"source_concurrency": 8}
    request = chowder.ReaderConfig(source_concurrency=2)
    chowder.serve(reader_config=request)
    assert calls[-1][1]["reader_config"] is request


def test_import_chowder_and_serving_stay_framework_free() -> None:
    """``import chowder`` + ``import chowder.serving`` must not pull pyarrow (and so
    the Flight transport that rides it) — the serving layer is stdlib-only at
    import time so a plain ``import chowder`` stays cheap. Checked in a fresh
    interpreter."""
    code = (
        "import sys, chowder, chowder.serving\n"
        "leaked = [m for m in ('pyarrow', 'httpx') if m in sys.modules]\n"
        "assert not leaked, f'heavy imports leaked: {leaked}'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_require_safe_bind_refuses_cleartext_token_non_loopback() -> None:
    """A token on a plaintext non-loopback bind is refused: chowder's own client
    by default refuses to send a bearer token over plaintext, so warn-and-permit stood up a
    working-looking server a default chowder client could not authenticate to. The shared explicit
    insecure-bind opt-in permits this configuration on both halves."""
    with pytest.raises(ValueError, match="cleartext"):
        s.SecurityConfig(token="s3cret").require_safe_bind("grpc://10.0.0.5:8816")


_TRANSCRIBE_ENV = (
    "CHOWDER_TRANSCRIBE_INFERENCE_URL",
    "CHOWDER_TRANSCRIBE_INFERENCE_MODEL_NAME",
    "CHOWDER_TRANSCRIBE_INFERENCE_MODEL_HASH",
    "CHOWDER_TRANSCRIBE_INFERENCE_CONCURRENCY",
)


def _configure_transcribe_route(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (*_INFER_ENV, *_TRANSCRIBE_ENV):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CHOWDER_TRANSCRIBE_INFERENCE_URL", "https://gpu:8000/")
    monkeypatch.setenv("CHOWDER_TRANSCRIBE_INFERENCE_MODEL_NAME", "openai/whisper-large-v3")
    monkeypatch.setenv("CHOWDER_TRANSCRIBE_INFERENCE_MODEL_HASH", "C2" * 32)


def test_transcribe_endpoint_reads_url_provenance_and_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The transcribe route joins the same env family as infer/embed: one prefix, same suffixes."""
    _configure_transcribe_route(monkeypatch)
    monkeypatch.setenv("CHOWDER_TRANSCRIBE_INFERENCE_CONCURRENCY", "4")
    assert s.inference_endpoints_from_env() == {
        "transcribe": {
            "url": "https://gpu:8000",
            "model": "openai/whisper-large-v3",
            "model_hash": "c2" * 32,
            "concurrency": 4,
        }
    }
    assert "transcribe" in s.INFERENCE_ENDPOINT_ROUTES


@pytest.mark.parametrize(
    "missing",
    ["CHOWDER_TRANSCRIBE_INFERENCE_MODEL_NAME", "CHOWDER_TRANSCRIBE_INFERENCE_MODEL_HASH"],
)
def test_transcribe_endpoint_requires_exact_provenance(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    """Unlike infer/embed (where a missing hash only disables caching), the transcription protocol
    hands clients exact model/hash provenance, so the route fails at build without both."""
    _configure_transcribe_route(monkeypatch)
    monkeypatch.delenv(missing)
    with pytest.raises(ValueError, match=f"requires {missing}"):
        s.inference_endpoints_from_env()


def test_require_safe_bind_cleartext_token_allowed_with_explicit_optin() -> None:
    s.SecurityConfig(token="s3cret", allow_insecure_bind=True).require_safe_bind(
        "grpc://10.0.0.5:8816"
    )
