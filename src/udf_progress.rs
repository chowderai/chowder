//! Execution-scoped progress counters keyed by rendered call-site expressions.
//!
//! Different prompts have separate keys; a question column contributes its expression,
//! not a new key for each value. Python hashes identities into safe display labels.
//! Registry lookup and snapshots take locks; counter updates use resolved Arc atomics.
//!
//! Counters distinguish activation, rows, cache hits, deduplication, nulls, token grains
//! and model-preparation lifecycle. Exact work totals come from plan/operator metadata,
//! never a progress-only source probe. Query operators share their own UdfProgress;
//! the session instance is a fallback for direct calls outside a query.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

pub(crate) const PROGRESS_SCHEMA_VERSION: u64 = 6;
pub(crate) const PROGRESS_COUNTER_ARITY: usize = 17;
pub(crate) type ProgressCounts = Vec<u64>;
pub(crate) type ProgressSnapshot = HashMap<String, ProgressCounts>;

/// One call site's counters. `activations` rises at each invocation's start (drives "show the bar at
/// 0"); `rows` rises as rows are processed (incl. memo hits / null inputs — "how far through the
/// data"). Both monotonic; the monitor reads deltas off a per-query baseline.
#[derive(Debug)]
pub(crate) struct CallCounter {
    enabled: bool,
    activations: AtomicU64,
    rows: AtomicU64,
    cache_hits: AtomicU64,
    deduplicated_rows: AtomicU64,
    null_rows: AtomicU64,
    error_rows: AtomicU64,
    input_tokens: AtomicU64,
    input_token_observations: AtomicU64,
    output_tokens: AtomicU64,
    output_token_observations: AtomicU64,
    tokens: AtomicU64,
    token_observations: AtomicU64,
    preparations_started: AtomicU64,
    preparations_completed: AtomicU64,
    preparations_failed: AtomicU64,
    /// Exact expected rows encoded as `rows + 1`; zero means unknown. This is metadata supplied by
    /// the physical plan, never a count scan performed for progress.
    expected_rows_plus_one: AtomicU64,
    /// True when the completed physical plan supplied one aggregate exact total for this call-site
    /// key. Tokenizer UDFs activate once per input batch and cannot carry that whole-plan fact in
    /// `ScalarFunctionArgs`; their `activate(None)` must not erase it. Kept internal (not part of the
    /// Rust/Python snapshot schema).
    expected_rows_declared: std::sync::atomic::AtomicBool,
}

impl Default for CallCounter {
    fn default() -> Self {
        Self {
            enabled: true,
            activations: AtomicU64::default(),
            rows: AtomicU64::default(),
            cache_hits: AtomicU64::default(),
            deduplicated_rows: AtomicU64::default(),
            null_rows: AtomicU64::default(),
            error_rows: AtomicU64::default(),
            input_tokens: AtomicU64::default(),
            input_token_observations: AtomicU64::default(),
            output_tokens: AtomicU64::default(),
            output_token_observations: AtomicU64::default(),
            tokens: AtomicU64::default(),
            token_observations: AtomicU64::default(),
            preparations_started: AtomicU64::default(),
            preparations_completed: AtomicU64::default(),
            preparations_failed: AtomicU64::default(),
            expected_rows_plus_one: AtomicU64::default(),
            expected_rows_declared: std::sync::atomic::AtomicBool::default(),
        }
    }
}

impl CallCounter {
    fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }
}

fn disabled_counter() -> Arc<CallCounter> {
    static COUNTER: OnceLock<Arc<CallCounter>> = OnceLock::new();
    COUNTER
        .get_or_init(|| Arc::new(CallCounter::disabled()))
        .clone()
}

impl CallCounter {
    /// Input rows with a non-null final envelope error, including duplicate results and partial
    /// confidence failures. Successful invocations avoid an atomic write altogether.
    pub(crate) fn add_error_rows(&self, n: u64) {
        if self.enabled && n > 0 {
            self.error_rows.fetch_add(n, Ordering::Relaxed);
        }
    }

    /// Bump the processed-row count by `n`. Called per row (infer/embed, off the network-bound
    /// path) or once per batch (tokenize, to avoid false-sharing on its CPU-bound hot path).
    pub(crate) fn add_rows(&self, n: u64) {
        if !self.enabled {
            return;
        }
        self.rows.fetch_add(n, Ordering::Relaxed);
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn add_cache_hits(&self, n: u64) {
        if !self.enabled {
            return;
        }
        self.cache_hits.fetch_add(n, Ordering::Relaxed);
    }

    pub(crate) fn add_deduplicated_rows(&self, n: u64) {
        if !self.enabled {
            return;
        }
        self.deduplicated_rows.fetch_add(n, Ordering::Relaxed);
    }

    pub(crate) fn add_null_rows(&self, n: u64) {
        if !self.enabled {
            return;
        }
        self.null_rows.fetch_add(n, Ordering::Relaxed);
    }

    /// Record one native batch's authoritative token telemetry at one semantic grain. Callers
    /// accumulate while walking rows they already have to inspect, then update relaxed atomics once
    /// per batch. `observations` is separate from `tokens`: zero tokens can be a real observation,
    /// whereas zero observations means that this backend supplied no authoritative token usage.
    fn add_observed_tokens(
        token_counter: &AtomicU64,
        observation_counter: &AtomicU64,
        tokens: u64,
        observations: u64,
    ) {
        if observations == 0 {
            return;
        }
        if tokens > 0 {
            token_counter.fetch_add(tokens, Ordering::Relaxed);
        }
        observation_counter.fetch_add(observations, Ordering::Relaxed);
    }

    pub(crate) fn add_input_token_stats(&self, tokens: u64, observations: u64) {
        if !self.enabled {
            return;
        }
        Self::add_observed_tokens(
            &self.input_tokens,
            &self.input_token_observations,
            tokens,
            observations,
        );
    }

    pub(crate) fn add_output_token_stats(&self, tokens: u64, observations: u64) {
        if !self.enabled {
            return;
        }
        Self::add_observed_tokens(
            &self.output_tokens,
            &self.output_token_observations,
            tokens,
            observations,
        );
    }

    pub(crate) fn add_token_stats(&self, tokens: u64, observations: u64) {
        if !self.enabled {
            return;
        }
        Self::add_observed_tokens(&self.tokens, &self.token_observations, tokens, observations);
    }

    pub(crate) fn preparation_completed(&self) {
        if !self.enabled {
            return;
        }
        self.preparations_completed.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn preparation_failed(&self) {
        if !self.enabled {
            return;
        }
        self.preparations_failed.fetch_add(1, Ordering::Relaxed);
    }
}

/// Execution-scoped progress counters keyed by the raw call-site expression. Python hashes that
/// identity into a stable phase id and assigns a safe ordinal display label.
#[derive(Debug)]
pub(crate) struct UdfProgress {
    enabled: bool,
    remote_ai_dispatched: AtomicBool,
    calls: RwLock<HashMap<String, Arc<CallCounter>>>,
}

impl Default for UdfProgress {
    fn default() -> Self {
        Self::new(true)
    }
}

/// Defensive bound on distinct call-site labels (the label embeds the prompt literal, so
/// cardinality is QUERY-driven, not code-driven — an agent loop would otherwise grow the map
/// unboundedly). Far above any dashboard's usefulness; overflow sites lose only their bar.
const MAX_CALL_SITES: usize = 512;

impl UdfProgress {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            remote_ai_dispatched: AtomicBool::default(),
            calls: RwLock::default(),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn mark_remote_ai_dispatched(&self) {
        if self.enabled {
            self.remote_ai_dispatched.store(true, Ordering::Relaxed);
        }
    }

    pub(crate) fn remote_ai_dispatched(&self) -> bool {
        self.remote_ai_dispatched.load(Ordering::Relaxed)
    }

    fn resolve(&self, label: &str) -> Arc<CallCounter> {
        if let Some(c) = self
            .calls
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(label)
        {
            return c.clone();
        }
        let mut calls = self
            .calls
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if calls.len() >= MAX_CALL_SITES && !calls.contains_key(label) {
            return disabled_counter();
        }
        calls.entry(label.to_string()).or_default().clone()
    }

    /// Resolve (creating on first sight) the counter for call-site `label` and bump its activation
    /// count. Call at the TOP of an invocation, before the work, so the monitor renders the bar at 0
    /// immediately. Returns the `Arc` so the caller bumps `rows` per row/batch without re-locking.
    /// Recovers from a poisoned lock rather than panicking — progress must never break the data path.
    pub(crate) fn activate(&self, label: &str, expected_rows: Option<usize>) -> Arc<CallCounter> {
        if !self.enabled {
            return disabled_counter();
        }
        let c = self.resolve(label);
        if !c.enabled {
            return c;
        }
        // A completed-plan declaration is global to every physical occurrence sharing this key;
        // the per-batch tokenizer activation has no competing cardinality fact. AI operators do
        // carry their own per-invocation total and retain the old latest-activation behavior when
        // no declaration exists.
        if !c.expected_rows_declared.load(Ordering::Acquire) {
            let encoded = expected_rows
                .map(|rows| (rows as u64).saturating_add(1))
                .unwrap_or(0);
            c.expected_rows_plus_one.store(encoded, Ordering::Relaxed);
        }
        c.activations.fetch_add(1, Ordering::Relaxed);
        c
    }

    /// Publish an exact, whole-execution row total derived from the completed DataFusion physical
    /// plan. This is deliberately separate from [`Self::activate`]: plain scalar UDFs only see one
    /// `RecordBatch` at a time, while the plan owns the authoritative denominator. Callers must
    /// fail closed (make no declaration) when any occurrence has unknown/inexact cardinality.
    pub(crate) fn declare_expected_rows(&self, label: &str, expected_rows: u64) {
        if !self.enabled {
            return;
        }
        let Some(encoded) = expected_rows.checked_add(1) else {
            return;
        };
        let c = self.resolve(label);
        if !c.enabled {
            return;
        }
        c.expected_rows_plus_one.store(encoded, Ordering::Relaxed);
        c.expected_rows_declared.store(true, Ordering::Release);
    }

    /// Mark an AI RUNTIME BUILD — the pin/lease/backend wiring done before a call site's first
    /// inference row. The returned counter must be completed or failed by the caller.
    ///
    /// **Telemetry, not display.** This fires on EVERY build, including the overwhelmingly common
    /// warm one that returns in microseconds, so it cannot distinguish "a model is loading" from
    /// "a model was already loaded" — narrating it put a spurious `loading… / ready` pair on every
    /// AI query. The interactive display instead narrates `model_load`, announced by whichever
    /// component actually performs a load (`chowder.progress.announce_load`). This counter stays
    /// because it is still the right answer to a different question — how many runtimes a query
    /// built, and how many failed — and because under remote compute (`location=`) the load happens
    /// server-side, where no client-side `model_load` can be raised at all.
    pub(crate) fn prepare(&self, label: &str) -> Arc<CallCounter> {
        if !self.enabled {
            return disabled_counter();
        }
        let c = self.resolve(label);
        if !c.enabled {
            return c;
        }
        c.preparations_started.fetch_add(1, Ordering::Relaxed);
        c
    }

    /// Versioned compact progress state for every call site seen in this execution. Python decodes
    /// the tuple once at the native boundary and carries the
    /// latest exact-total metadata through unchanged. Relaxed loads are enough: progress needs
    /// eventual visibility, not synchronization with the data path.
    pub(crate) fn snapshot(&self) -> ProgressSnapshot {
        if !self.enabled {
            return ProgressSnapshot::new();
        }
        self.calls
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(label, c)| {
                // The fixed-size intermediate restores the compile-time arity check lost when
                // PyO3's tuple conversions topped out below this schema's width. Adding or
                // removing a field must widen PROGRESS_COUNTER_ARITY before this can compile.
                let counts: [u64; PROGRESS_COUNTER_ARITY] = [
                    PROGRESS_SCHEMA_VERSION,
                    c.activations.load(Ordering::Relaxed),
                    c.rows.load(Ordering::Relaxed),
                    c.cache_hits.load(Ordering::Relaxed),
                    c.deduplicated_rows.load(Ordering::Relaxed),
                    c.null_rows.load(Ordering::Relaxed),
                    c.input_tokens.load(Ordering::Relaxed),
                    c.input_token_observations.load(Ordering::Relaxed),
                    c.output_tokens.load(Ordering::Relaxed),
                    c.output_token_observations.load(Ordering::Relaxed),
                    c.tokens.load(Ordering::Relaxed),
                    c.token_observations.load(Ordering::Relaxed),
                    c.preparations_started.load(Ordering::Relaxed),
                    c.preparations_completed.load(Ordering::Relaxed),
                    c.preparations_failed.load(Ordering::Relaxed),
                    c.expected_rows_plus_one.load(Ordering::Relaxed),
                    c.error_rows.load(Ordering::Relaxed),
                ];
                (label.clone(), counts.to_vec())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflow_sites_reuse_disabled_counter_without_disabling_existing_sites() {
        let progress = UdfProgress::default();
        for i in 0..MAX_CALL_SITES {
            progress.activate(&format!("site-{i}"), None);
        }
        let overflow = progress.activate("overflow", Some(7));
        overflow.add_rows(7);
        progress.declare_expected_rows("overflow", 7);
        let preparation = progress.prepare("overflow");
        preparation.preparation_completed();
        assert!(Arc::ptr_eq(&overflow, &preparation));
        assert!(!overflow.is_enabled());
        assert_eq!(overflow.activations.load(Ordering::Relaxed), 0);
        assert_eq!(overflow.rows.load(Ordering::Relaxed), 0);
        assert_eq!(overflow.expected_rows_plus_one.load(Ordering::Relaxed), 0);
        assert_eq!(overflow.preparations_started.load(Ordering::Relaxed), 0);
        assert_eq!(overflow.preparations_completed.load(Ordering::Relaxed), 0);
        progress.activate("site-0", Some(7)).add_rows(7);
        let snapshot = progress.snapshot();
        assert_eq!(snapshot.len(), MAX_CALL_SITES);
        assert!(!snapshot.contains_key("overflow"));
        assert_eq!(snapshot["site-0"][1], 2);
        assert_eq!(snapshot["site-0"][2], 7);
    }

    #[test]
    fn declared_total_survives_batch_activations_without_changing_snapshot_shape() {
        let progress = UdfProgress::default();
        progress.declare_expected_rows("tokens(test)", 7);
        progress.activate("tokens(test)", None).add_rows(3);
        progress.activate("tokens(test)", None).add_rows(4);

        let snapshot = progress.snapshot();
        let counts = &snapshot["tokens(test)"];
        assert_eq!(counts.len(), PROGRESS_COUNTER_ARITY);
        assert_eq!(counts[1], 2);
        assert_eq!(counts[2], 7);
        assert_eq!(counts[15], 8); // encoded exact total (rows + 1)
    }

    #[test]
    fn ordinary_activations_retain_latest_total_behavior_without_a_declaration() {
        let progress = UdfProgress::default();
        progress.activate("infer(test)", Some(7));
        progress.activate("infer(test)", None);

        assert_eq!(progress.snapshot()["infer(test)"][15], 0);
    }

    #[test]
    fn disabled_progress_never_allocates_or_mutates_call_sites() {
        let progress = UdfProgress::new(false);
        progress.declare_expected_rows("tokens(test)", 7);
        let counter = progress.activate("tokens(test)", Some(7));
        counter.add_rows(7);
        counter.add_cache_hits(1);
        counter.add_deduplicated_rows(2);
        counter.add_null_rows(3);
        counter.add_error_rows(2);
        counter.add_input_token_stats(11, 1);
        counter.add_output_token_stats(5, 1);
        counter.add_token_stats(16, 2);
        let preparation = progress.prepare("infer(test)");
        preparation.preparation_completed();
        preparation.preparation_failed();

        assert!(progress.snapshot().is_empty());
        assert!(progress.calls.read().unwrap().is_empty());
    }
}
