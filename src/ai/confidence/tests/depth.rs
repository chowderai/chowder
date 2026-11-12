//! The depth guard, which is load-bearing here in a way it is not in Python.
//!
//! CPython raises `RecursionError` and the original catches it. A Rust stack
//! overflow aborts the process -- no unwinding, nothing a caller could catch --
//! so the limit has to be enforced before the stack is at risk, and it has to be
//! shown to actually be beneath it.

use super::{ConfidenceScorer, Token, MAX_DEPTH};

fn nested(depth: usize) -> String {
    format!("{}1{}", "[".repeat(depth), "]".repeat(depth))
}

#[test]
fn scans_at_the_limit() {
    let document = nested(MAX_DEPTH);
    let tokens = [Token::new(&document, -0.1)];
    assert!(ConfidenceScorer::new().score(&document, &tokens).is_ok());
}

#[test]
fn refuses_one_level_past_the_limit() {
    let document = nested(MAX_DEPTH + 1);
    let tokens = [Token::new(&document, -0.1)];
    let error = ConfidenceScorer::new()
        .score(&document, &tokens)
        .unwrap_err();
    assert!(
        matches!(error, super::Error::TooDeep { .. }),
        "expected TooDeep, got {error}"
    );
}

/// The guard is worth nothing if the stack gives out first.
///
/// 2 MiB is what Rust gives a spawned thread by default, so this is the
/// guarantee that actually matters to a caller. Measured cost at this depth is
/// ~423 KiB in debug and ~135 KiB in release; the assertion is that the limit
/// sits comfortably beneath the stack, not merely that one document happened to
/// fit. `examples/stack_probe` is the tool that produced those numbers.
#[test]
fn scans_at_max_depth_within_a_default_thread_stack() {
    let handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let document = nested(MAX_DEPTH);
            let tokens = [Token::new(&document, -0.1)];
            ConfidenceScorer::new().score(&document, &tokens).is_ok()
        })
        .expect("spawning the measurement thread");
    assert!(handle.join().expect("thread survived the scan"));
}

/// A document too deep to scan must be refused rather than crashing, however far
/// past the limit it goes.
#[test]
fn refuses_pathological_nesting_without_overflowing() {
    for depth in [MAX_DEPTH + 1, 5_000, 100_000] {
        let document = nested(depth);
        let tokens = [Token::new(&document, -0.1)];
        let error = ConfidenceScorer::new()
            .score(&document, &tokens)
            .unwrap_err();
        assert!(
            matches!(error, super::Error::TooDeep { .. }),
            "depth {depth}: expected TooDeep, got {error}"
        );
    }
}
