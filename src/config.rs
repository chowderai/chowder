//! Shared environment readers and validation policy.
//!
//! Invalid values warn and fall back to defaults. Security-sensitive `env_flag` fails
//! safe: an unrecognized value cannot enable insecure binding. Keep the Python peer
//! in `chowder._config` aligned with this policy.

use std::time::Duration;

/// One message shape for every ignored value, so the knobs are greppable and read alike.
pub(crate) fn warn_ignored(name: &str, raw: &str, want: &str, fallback: &str) {
    eprintln!("chowder: ignoring {name}={raw:?} ({want}); using {fallback}");
}

/// An env var's value, treating blank/whitespace-only as UNSET. `VAR=` in a shell profile or a
/// docker `-e VAR` with no value is "I didn't set this", not "I set it to empty string".
pub(crate) fn env_nonblank(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// A POSITIVE integer knob (row counts, byte budgets, partition counts). Zero and negative are
/// rejected along with non-numeric: every caller here means "how many", where 0 would disable a
/// mechanism the caller doesn't expect to be disable-able.
pub(crate) fn env_usize(name: &str, default: usize) -> usize {
    parse_usize(name, env_nonblank(name).as_deref(), default)
}

fn parse_usize(name: &str, raw: Option<&str>, default: usize) -> usize {
    let Some(raw) = raw.filter(|value| !value.trim().is_empty()) else {
        return default;
    };
    match raw.parse::<usize>() {
        Ok(v) if v > 0 => v,
        _ => {
            warn_ignored(name, raw, "want a positive integer", &default.to_string());
            default
        }
    }
}

/// Positive-integer timeout in seconds, using the same warning-and-default policy as [`env_usize`].
pub(crate) fn env_secs(name: &str, default: u64) -> Duration {
    parse_secs(name, env_nonblank(name).as_deref(), default)
}

fn parse_secs(name: &str, raw: Option<&str>, default: u64) -> Duration {
    let Some(raw) = raw.filter(|value| !value.trim().is_empty()) else {
        return Duration::from_secs(default);
    };
    match raw.parse::<u64>() {
        Ok(v) if v > 0 => Duration::from_secs(v),
        _ => {
            warn_ignored(
                name,
                raw,
                "want a positive whole number of seconds",
                &format!("{default}s"),
            );
            Duration::from_secs(default)
        }
    }
}

/// A boolean OPT-IN knob. Explicit-truthy only, and FAIL-SAFE: anything unrecognized is false.
///
/// `bool(os.environ.get(...))`-style parsing is the trap this exists to avoid — every non-empty
/// string is truthy there, so a user setting `NAME=0` to DISABLE something would enable it. On a
/// security rail (`CHOWDER_ALLOW_INSECURE_BIND`) that is the wrong failure mode in the worst place, so
/// unrecognized spellings warn and read as off. Mirrors `_env_flag` in `chowder/serving.py`, which
/// enforces the same policy on the server half of that same rail.
pub(crate) fn env_flag(name: &str) -> bool {
    parse_flag(name, env_nonblank(name).as_deref())
}

fn parse_flag(name: &str, raw: Option<&str>) -> bool {
    let Some(raw) = raw.filter(|value| !value.trim().is_empty()) else {
        return false;
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => {
            warn_ignored(name, raw, "want 1/0, true/false, yes/no, on/off", "false");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Explicit inputs exercise validation without mutating the process environment.
    #[test]
    fn unset_and_blank_both_mean_default() {
        for raw in [None, Some(""), Some("   ")] {
            assert_eq!(parse_usize("COUNT", raw, 7), 7);
            assert_eq!(parse_secs("TIMEOUT", raw, 30), Duration::from_secs(30));
            assert!(!parse_flag("FLAG", raw));
        }
    }

    #[test]
    fn a_unit_suffixed_timeout_falls_back_instead_of_being_accepted() {
        assert_eq!(
            parse_secs("TIMEOUT", Some("10s"), 30),
            Duration::from_secs(30)
        );
        assert_eq!(
            parse_secs("TIMEOUT", Some("45"), 30),
            Duration::from_secs(45)
        );
        assert_eq!(parse_usize("COUNT", Some("45"), 4), 45);
    }

    #[test]
    fn invalid_counts_and_timeouts_use_the_default() {
        for raw in ["0", "-1", "nope", "1.5", " 2 ", "18446744073709551616"] {
            assert_eq!(parse_usize("COUNT", Some(raw), 4), 4, "{raw}");
            assert_eq!(
                parse_secs("TIMEOUT", Some(raw), 9),
                Duration::from_secs(9),
                "{raw}"
            );
        }
    }

    #[test]
    fn flags_are_explicit_and_fail_safe() {
        for on in ["1", "true", "TRUE", "yes", "on", "  On  "] {
            assert!(parse_flag("FLAG", Some(on)), "{on}");
        }
        for off in ["0", "false", "no", "off", "", "yeah", "2"] {
            assert!(!parse_flag("FLAG", Some(off)), "{off}");
        }
    }
}
