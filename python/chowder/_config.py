"""Import-light environment readers with shared validation and fallback policy.

Invalid values warn and use the default. Security-sensitive ``env_flag`` instead fails
safe. Callers specify ``minimum`` because zero disables some limits but is invalid for
others. Keep this stdlib-only module aligned with ``src/config.rs``.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Mapping
from typing import Any


def positive_int(name: str, value: int | None) -> None:
    """Validate an optional typed request, unlike forgiving environment readers."""
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def config_from_mapping[ConfigT](kind: type[ConfigT], value: Any, *, field_name: str) -> ConfigT:
    """Normalize a typed configuration or mapping under the existing model-config contract."""
    if isinstance(value, kind):
        return value
    if not isinstance(value, Mapping):
        raise TypeError(
            f"{field_name} must be a {kind.__name__} or mapping, got {type(value).__name__}"
        )
    try:
        return kind(**dict(value))
    except TypeError as error:
        raise ValueError(f"invalid {field_name}: {error}") from error


def _warn_ignored(name: str, raw: str, want: str, fallback: object) -> None:
    """One message shape for every ignored value, so the knobs are greppable and read alike."""
    warnings.warn(
        f"ignoring {name}={raw!r} ({want}); using {fallback}",
        RuntimeWarning,
        stacklevel=2,
    )


def env_nonblank(name: str) -> str | None:
    """An env var's value, treating blank/whitespace-only as UNSET. ``VAR=`` in a shell profile,
    or a docker ``-e VAR`` with no value, means "I didn't set this" — not "the empty string"."""
    raw = os.environ.get(name)
    return raw if raw and raw.strip() else None


def nonblank_value(raw: str | None) -> str | None:
    """Normalize one already-snapshotted environment value like :func:`env_nonblank`."""

    return raw if raw and raw.strip() else None


def choice_value[T](
    name: str,
    raw: str | None,
    default: T,
    choices: Mapping[str, T],
    *,
    blank: T | None = None,
) -> T:
    """Parse one snapshotted enum-like value under the shared environment policy."""

    if raw is None:
        return default
    normalized = raw.strip().lower()
    if not normalized:
        return default if blank is None else blank
    if normalized in choices:
        return choices[normalized]
    accepted = ", ".join(sorted(choices))
    _warn_ignored(name, raw, f"want one of {accepted}", default)
    return default


def env_choice[T](
    name: str,
    default: T,
    choices: Mapping[str, T],
    *,
    blank: T | None = None,
) -> T:
    """A case-insensitive enum-like knob with aliases and the shared warning policy.

    ``choices`` maps accepted spellings to canonical values. Most knobs treat blank as unset;
    callers with an explicit blank-value meaning can supply ``blank`` separately.
    """
    return choice_value(name, os.environ.get(name), default, choices, blank=blank)


def int_value(name: str, raw: str | None, default: int | None, *, minimum: int = 1) -> int | None:
    """Parse one snapshotted integer, retaining ``None`` as an automatic/unset fallback."""

    raw = nonblank_value(raw)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        _warn_ignored(name, raw, f"want an integer >= {minimum}", default)
        return default
    if value < minimum:
        _warn_ignored(name, raw, f"want an integer >= {minimum}", default)
        return default
    return value


def env_int(name: str, default: int, *, minimum: int = 1) -> int:
    """An integer knob, floored at ``minimum`` (default: positive). Below the floor or non-numeric →
    warn and use ``default``."""
    value = int_value(name, os.environ.get(name), default, minimum=minimum)
    assert value is not None
    return value


def env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    """A numeric knob (sizes in MB/GB, timeouts in seconds), floored at ``minimum``. Below the floor
    or non-finite/non-numeric → warn and use ``default``."""
    # Name the finiteness requirement too: infinity satisfies the minimum bound.
    want = f"want a finite number >= {minimum}"
    raw = env_nonblank(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        _warn_ignored(name, raw, want, default)
        return default
    # `float()` accepts NaN and infinity, which bypass or poison downstream range arithmetic.
    if not math.isfinite(value) or value < minimum:
        _warn_ignored(name, raw, want, default)
        return default
    return value


def _gib_bytes(name: str, raw: str | None, default_gib: float) -> tuple[int | None, bool]:
    """Lower one snapshotted GiB value and report whether it was explicitly valid."""
    raw = nonblank_value(raw)
    explicit = raw is not None
    want = "want a finite number >= 0.0"
    if raw is None:
        gib = default_gib
    else:
        try:
            gib = float(raw)
        except ValueError:
            _warn_ignored(name, raw, want, default_gib)
            gib = default_gib
            explicit = False
        if not math.isfinite(gib) or gib < 0:
            _warn_ignored(name, raw, want, default_gib)
            gib = default_gib
            explicit = False
    if gib == 0:
        return None, explicit
    byte_value = gib * (1 << 30)
    if byte_value > (1 << 64) - 1:
        _warn_ignored(
            name,
            raw or str(gib),
            "want a GiB value representable as bytes",
            default_gib,
        )
        return int(default_gib * (1 << 30)), False
    return max(1, int(byte_value)), explicit


def env_gib_bytes(name: str, default_gib: float) -> int | None:
    """Lower a non-negative GiB setting to bytes; zero is the unbounded sentinel."""
    return _gib_bytes(name, os.environ.get(name), default_gib)[0]


def env_gib_bytes_with_intent(name: str, default_gib: float) -> tuple[int | None, bool]:
    """Return ``(bytes, explicit)`` for a persisted-policy setting.

    An unset or invalid value supplies the default only when initializing a new authority. It must
    not overwrite policy already persisted by an explicitly configured Engine.
    """
    return _gib_bytes(name, os.environ.get(name), default_gib)


def env_flag(name: str) -> bool:
    """A boolean OPT-IN knob. Explicit-truthy only, and FAIL-SAFE: anything unrecognized is false.

    ``bool(os.environ.get(name))`` is the trap this exists to avoid — every non-empty string is
    truthy there, including ``"0"``, ``"false"`` and ``"no"``, so a user setting ``NAME=0`` to
    *disable* something would enable it. On a security rail (``CHOWDER_ALLOW_INSECURE_BIND``) that
    is
    the wrong failure mode in the worst possible place. Mirrors ``env_flag`` in ``src/config.rs``,
    which enforces the same policy on the other half of that same rail."""
    raw = env_nonblank(name)
    if raw is None:
        return False
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    _warn_ignored(name, raw, "want 1/0, true/false, yes/no, on/off", False)
    return False


def env_opt_out(name: str) -> bool:
    """A boolean OPT-OUT knob: enabled unless explicitly disabled.

    This is the Python peer of Rust's ``env_opt_out``. An unrecognized value warns and leaves the
    feature enabled, so a typo cannot silently disable an acceleration feature.
    """
    raw = env_nonblank(name)
    if raw is None:
        return True
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    _warn_ignored(name, raw, "want 1/0, true/false, yes/no, on/off", True)
    return True
