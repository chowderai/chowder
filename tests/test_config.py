"""One env-knob policy, asserted — including the cases that motivated it.

Scope: the HELPERS. The security rail they gate (``CHOWDER_ALLOW_INSECURE_BIND`` →
``SecurityConfig.require_safe_bind``) is owned by ``tests/test_serving.py``, which parametrizes the
full spelling table against the real bind check — this file must not grow a second, narrower copy.

``chowder._config`` and ``src/config.rs`` are peers: the same policy on both sides of the FFI, so a
knob behaves the same whichever half reads it. The Rust
half is covered by its own unit tests; this covers the Python half and the one rule both must agree
on (``env_flag``'s vocabulary, which straddles a security rail).
"""

from __future__ import annotations

import pytest
from chowder._config import env_choice, env_flag, env_float, env_int, env_nonblank, env_opt_out


def test_blank_means_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """``VAR=`` in a shell profile, or ``docker -e VAR=``, is "I didn't set this"."""
    monkeypatch.setenv("CHOWDER_TEST_KNOB", "   ")
    assert env_nonblank("CHOWDER_TEST_KNOB") is None
    assert env_int("CHOWDER_TEST_KNOB", 7) == 7
    monkeypatch.delenv("CHOWDER_TEST_KNOB")
    assert env_nonblank("CHOWDER_TEST_KNOB") is None


def test_choice_canonicalizes_aliases_and_can_preserve_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    choices = {"auto": "auto", "1": "auto", "off": "off", "0": "off"}
    monkeypatch.setenv("CHOWDER_TEST_KNOB", " 1 ")
    assert env_choice("CHOWDER_TEST_KNOB", "auto", choices) == "auto"
    monkeypatch.setenv("CHOWDER_TEST_KNOB", "")
    assert env_choice("CHOWDER_TEST_KNOB", "auto", choices, blank="off") == "off"
    monkeypatch.setenv("CHOWDER_TEST_KNOB", "sometimes")
    with pytest.warns(RuntimeWarning, match="CHOWDER_TEST_KNOB.*sometimes"):
        assert env_choice("CHOWDER_TEST_KNOB", "auto", choices) == "auto"


def test_a_unit_suffixed_value_falls_back_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The motivating case: a value with its unit attached is not a number, and the old readers
    could accept the default WITHOUT a word — so the user believed they had tuned it."""
    monkeypatch.setenv("CHOWDER_TEST_KNOB", "10s")
    with pytest.warns(RuntimeWarning, match="CHOWDER_TEST_KNOB.*10s"):
        assert env_int("CHOWDER_TEST_KNOB", 30) == 30


def test_the_floor_is_per_knob_and_zero_can_be_meaningful(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``minimum`` is explicit at each call site because the floor genuinely differs: ``0`` disables
    the idle reaper and means "unbounded" for the cache cap, but is nonsense for a shard size."""
    monkeypatch.setenv("CHOWDER_TEST_KNOB", "0")
    with pytest.warns(RuntimeWarning, match="integer >= 1"):
        assert env_int("CHOWDER_TEST_KNOB", 5) == 5
    assert env_float("CHOWDER_TEST_KNOB", 5.0, minimum=0.0) == 0.0
    monkeypatch.setenv("CHOWDER_TEST_KNOB", "-3")
    with pytest.warns(RuntimeWarning, match="finite number"):
        assert env_float("CHOWDER_TEST_KNOB", 5.0, minimum=0.0) == 5.0


@pytest.mark.parametrize("raw", ["nan", "NaN", "inf", "+Infinity", "-inf"])
def test_non_finite_float_falls_back_loudly(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    """IEEE non-finite spellings parse as floats but are unusable for sizes and timeouts. NaN also
    evades an ordinary minimum comparison, so the shared parser must reject it explicitly.

    The message must say **finite**: ``inf`` satisfies ``>= minimum``, so naming only the floor
    would give the user no reason their value was refused — they'd reasonably set it again."""
    monkeypatch.setenv("CHOWDER_TEST_KNOB", raw)
    with pytest.warns(RuntimeWarning) as caught:
        assert env_float("CHOWDER_TEST_KNOB", 5.0, minimum=0.0) == 5.0
    messages = [str(item.message) for item in caught]
    assert any("CHOWDER_TEST_KNOB" in message and raw in message for message in messages)
    assert any("finite" in message for message in messages), messages


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on", " On "])
def test_flag_truthy_spellings(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("CHOWDER_TEST_KNOB", raw)
    assert env_flag("CHOWDER_TEST_KNOB") is True


@pytest.mark.parametrize("raw", ["0", "false", "no", "off", "", "   "])
def test_flag_falsy_spellings(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    """``"0"`` in particular: ``bool(os.environ.get(...))`` would read it as TRUE, so a user
    disabling a feature would enable it. That trap is the reason this helper exists."""
    monkeypatch.setenv("CHOWDER_TEST_KNOB", raw)
    assert env_flag("CHOWDER_TEST_KNOB") is False


def test_flag_is_fail_safe_on_an_unrecognized_spelling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load-bearing: ``env_flag``'s users are security rails (``CHOWDER_ALLOW_INSECURE_BIND``), so a
    typo must read as OFF. Fail-safe, not fail-default — the one place the module's "fall back to
    the default" policy is deliberately overridden."""
    monkeypatch.setenv("CHOWDER_TEST_KNOB", "yeah")
    with pytest.warns(RuntimeWarning, match="using False"):
        assert env_flag("CHOWDER_TEST_KNOB") is False


@pytest.mark.parametrize("raw", ["0", "false", "no", "off"])
def test_opt_out_falsy_spellings_disable(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("CHOWDER_TEST_KNOB", raw)
    assert env_opt_out("CHOWDER_TEST_KNOB") is False


@pytest.mark.parametrize("raw", [None, "", "1", "true", "yes", "on", "maybe"])
def test_opt_out_defaults_to_enabled(monkeypatch: pytest.MonkeyPatch, raw: str | None) -> None:
    if raw is None:
        monkeypatch.delenv("CHOWDER_TEST_KNOB", raising=False)
    else:
        monkeypatch.setenv("CHOWDER_TEST_KNOB", raw)
    if raw == "maybe":
        with pytest.warns(RuntimeWarning, match="using True"):
            assert env_opt_out("CHOWDER_TEST_KNOB") is True
    else:
        assert env_opt_out("CHOWDER_TEST_KNOB") is True


@pytest.mark.parametrize(
    "raw",
    ["1", "true", "TRUE", "yes", "on", "0", "false", "no", "off", "yeah", "2", "-1", " on "],
)
def test_python_and_rust_flag_policies_agree(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    """The two halves gate the SAME rail from opposite sides — ``CHOWDER_ALLOW_INSECURE_BIND`` lets
    the SERVER bind cleartext (Python) and lets the CLIENT send a token over cleartext (Rust) — so a
    vocabulary that differed could opt one half of a deployment in and not the other, which is
    exactly the state the rail exists to prevent."""
    from chowder._native import env_flag_native

    monkeypatch.setenv("CHOWDER_TEST_KNOB", raw)
    if raw in {"yeah", "2", "-1"}:
        with pytest.warns(RuntimeWarning):
            python_value = env_flag("CHOWDER_TEST_KNOB")
    else:
        python_value = env_flag("CHOWDER_TEST_KNOB")
    assert python_value is env_flag_native("CHOWDER_TEST_KNOB"), f"disagreed on {raw!r}"
