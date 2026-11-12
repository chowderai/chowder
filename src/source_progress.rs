//! Query-scoped progress handles for Rust-native source scans.
//!
//! Native sources cannot call Python once per batch without putting the GIL back on their hot
//! path. Each participating physical plan therefore owns small atomic counters implementing
//! [`SourceProgressRun`]. The session collects their stable registries after physical optimization
//! and returns one Python handle with the reader, so reset-created execution generations remain
//! visible while a pending relation or unrelated query can never contaminate
//! another drain's progress.

use std::collections::HashMap;
use std::fmt::Debug;
use std::ops::Deref;
use std::sync::{Arc, Mutex};

use pyo3::prelude::*;

pub(crate) const PROGRESS_SCHEMA_VERSION: u64 = 2;
pub(crate) const PHASE_TERMINATION_KEY_PREFIX: &str = "phase:";
pub(crate) type SourceProgressCounts = (u64, u64, u64, u64, u64, u64);
pub(crate) type SourceProgressSnapshot = HashMap<String, SourceProgressCounts>;

/// One physical native-source run. Implementations own query-local counters and must be cheap to
/// sample from Python's monitor thread while execution continues.
/// Writers retain a strong `Arc` for the duration of updates; weak references must not be used
/// to resume retired work. The registry compacts a run once it is the sole strong owner.
pub(crate) trait SourceProgressRun: Debug + Send + Sync {
    /// Aggregation key. Native counted sources use their semantic kind; termination-only Python
    /// scans use `phase:<exact reporter phase id>` after their producer binds that uniquified ID.
    /// `None` means the physical scan has not started its reporter phase yet.
    fn key(&self) -> Option<String>;
    /// Activations, settled sources, semantic sub-items, exact source total, and LIMIT reached.
    fn counts(&self) -> (u64, u64, u64, u64, u64);
}

/// Stable query-scoped owner for every execution generation of one physical source.
///
/// DataFusion resets stateful plans before recursive iterations and scalar-subquery re-execution.
/// The reset plan receives a fresh counter run, while the monitor keeps this registry and therefore
/// discovers each generation without polling a stale `Arc` captured during initial planning.
#[derive(Debug, Default)]
pub(crate) struct SourceProgressRegistry {
    state: Mutex<SourceProgressState>,
}

#[derive(Debug, Default)]
struct SourceProgressState {
    runs: Vec<Arc<dyn SourceProgressRun>>,
    // One summary per semantic kind / exact reporter phase, not per reset generation.
    // Distinct reporter phases are intentionally preserved for the query's final snapshot.
    retired: SourceProgressSnapshot,
}

impl SourceProgressState {
    fn compact(&mut self) {
        self.runs.retain(|run| {
            // Only the registry still owns this run: no plan, stream or Python scan handle
            // can update it now. Preserve its final counters, not its per-source payloads.
            // Active generations must remain independently sampled, even after a reset.
            if Arc::strong_count(run) != 1 {
                return true;
            }
            accumulate_run(&mut self.retired, run.as_ref());
            false
        });
    }
}

fn accumulate_counts(
    snapshot: &mut SourceProgressSnapshot,
    key: String,
    counts: SourceProgressCounts,
) {
    let total = snapshot
        .entry(key)
        .or_insert((PROGRESS_SCHEMA_VERSION, 0, 0, 0, 0, 0));
    total.1 = total.1.saturating_add(counts.1);
    total.2 = total.2.saturating_add(counts.2);
    total.3 = total.3.saturating_add(counts.3);
    total.4 = total.4.saturating_add(counts.4);
    total.5 = total.5.max(counts.5);
}

fn accumulate_run(snapshot: &mut SourceProgressSnapshot, run: &dyn SourceProgressRun) {
    let (activations, sources, sub_items, total_sources, limit_reached) = run.counts();
    // Reset may register alternative paths before execution chooses one. Inactive runs
    // contribute neither totals nor terminal state.
    if activations == 0 {
        return;
    }
    if let Some(key) = run.key() {
        accumulate_counts(
            snapshot,
            key,
            (
                PROGRESS_SCHEMA_VERSION,
                activations,
                sources,
                sub_items,
                total_sources,
                limit_reached,
            ),
        );
    }
}

impl SourceProgressRegistry {
    fn register<T>(&self, run: Arc<T>)
    where
        T: SourceProgressRun + 'static,
    {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Compact on admission too, so retention does not depend on a progress monitor.
        state.compact();
        state.runs.push(run);
    }
}

/// One plan node's current run plus the stable registry shared by all of its reset generations.
#[derive(Debug)]
pub(crate) struct RegisteredSourceProgress<T> {
    registry: Arc<SourceProgressRegistry>,
    run: Arc<T>,
}

impl<T> Clone for RegisteredSourceProgress<T> {
    fn clone(&self) -> Self {
        Self {
            registry: self.registry.clone(),
            run: self.run.clone(),
        }
    }
}

impl<T> RegisteredSourceProgress<T>
where
    T: SourceProgressRun + 'static,
{
    pub(crate) fn new(run: Arc<T>) -> Self {
        let registry = Arc::new(SourceProgressRegistry::default());
        registry.register(run.clone());
        Self { registry, run }
    }

    pub(crate) fn with_run(&self, run: Arc<T>) -> Self {
        self.registry.register(run.clone());
        Self {
            registry: self.registry.clone(),
            run,
        }
    }

    pub(crate) fn registry(&self) -> Arc<SourceProgressRegistry> {
        self.registry.clone()
    }

    pub(crate) fn run(&self) -> &Arc<T> {
        &self.run
    }
}

impl<T> AsRef<T> for RegisteredSourceProgress<T> {
    fn as_ref(&self) -> &T {
        &self.run
    }
}

impl<T> Deref for RegisteredSourceProgress<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.run
    }
}

/// The native progress handle paired with exactly one returned query stream.
#[pyclass(name = "NativeSourceProgress", module = "chowder._native")]
pub(crate) struct QuerySourceProgress {
    registries: Vec<Arc<SourceProgressRegistry>>,
}

impl QuerySourceProgress {
    pub(crate) fn new(registries: Vec<Arc<SourceProgressRegistry>>) -> Self {
        Self { registries }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.registries.is_empty()
    }
}

#[pymethods]
impl QuerySourceProgress {
    /// Aggregate physical runs by semantic source kind. Multiple `read_mcap` inputs deliberately
    /// compose into one `Read MCAP` phase, while each run retains its own settlement authority.
    pub(crate) fn snapshot(&self) -> SourceProgressSnapshot {
        let mut snapshot = HashMap::new();
        for registry in &self.registries {
            let mut state = registry
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.compact();
            for (key, counts) in &state.retired {
                accumulate_counts(&mut snapshot, key.clone(), *counts);
            }
            for run in &state.runs {
                accumulate_run(&mut snapshot, run.as_ref());
            }
        }
        snapshot
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct FixedRun(&'static str, (u64, u64, u64, u64, u64));

    impl SourceProgressRun for FixedRun {
        fn key(&self) -> Option<String> {
            Some(self.0.to_string())
        }

        fn counts(&self) -> (u64, u64, u64, u64, u64) {
            self.1
        }
    }

    #[test]
    fn query_handle_aggregates_runs_by_semantic_kind() {
        let first = RegisteredSourceProgress::new(Arc::new(FixedRun("mcap", (1, 2, 17, 3, 0))));
        let inactive = first.with_run(Arc::new(FixedRun("mcap", (0, 0, 0, 99, 1))));
        let second = inactive.with_run(Arc::new(FixedRun("mcap", (1, 1, 5, 4, 1))));
        let handle = QuerySourceProgress::new(vec![second.registry()]);
        assert_eq!(handle.snapshot()["mcap"], (2, 2, 3, 22, 7, 1));
    }

    #[test]
    fn retired_generations_release_payloads_without_losing_counts() {
        let mut current =
            RegisteredSourceProgress::new(Arc::new(FixedRun("mcap", (1, 1, 5, 1, 0))));
        let first = Arc::downgrade(current.run());
        let handle = QuerySourceProgress::new(vec![current.registry()]);
        for _ in 0..2048 {
            current = current.with_run(Arc::new(FixedRun("mcap", (1, 1, 5, 1, 0))));
        }
        assert!(
            first.upgrade().is_none(),
            "admission must compact without polling"
        );
        {
            let state = current.registry.state.lock().unwrap();
            assert_eq!(
                state.runs.len(),
                2,
                "current and just-retired generation only"
            );
            assert_eq!(state.retired.len(), 1);
        }
        let expected = (2, 2049, 2049, 10245, 2049, 0);
        assert_eq!(handle.snapshot()["mcap"], expected);
        assert!(first.upgrade().is_none(), "retired run is still retained");
        let last = Arc::downgrade(current.run());
        assert_eq!(handle.snapshot()["mcap"], expected);
        assert!(last.upgrade().is_some(), "active owner must remain live");
        drop(current);
        assert_eq!(handle.snapshot()["mcap"], expected);
        assert!(last.upgrade().is_none());
        assert_eq!(handle.snapshot()["mcap"], expected);
    }

    #[test]
    fn compaction_preserves_live_phase_binding_and_retired_limit_state() {
        let run = crate::PyGenProgressRun::new(Arc::from("source.read.image"), 2);
        let first = RegisteredSourceProgress::new(run.clone());
        let second = first.with_run(first.reset());
        let handle = QuerySourceProgress::new(vec![second.registry()]);
        run.activate();
        assert!(handle.snapshot().is_empty(), "phase not yet bound");
        run.bind_phase("source.read.image").unwrap();
        run.observe_emitted(2);
        second.activate();
        second.bind_phase("source.read.image.2").unwrap();
        let expected = handle.snapshot();
        assert_eq!(expected["phase:source.read.image"], (2, 1, 0, 0, 0, 1));
        assert_eq!(expected["phase:source.read.image.2"], (2, 1, 0, 0, 0, 0));
        drop(first);
        drop(run);
        assert_eq!(handle.snapshot(), expected);
        second.observe_emitted(2);
        assert_eq!(handle.snapshot()["phase:source.read.image.2"].5, 1);
        drop(second);
        let retired = handle.snapshot();
        assert_eq!(retired["phase:source.read.image"].5, 1);
        assert_eq!(retired["phase:source.read.image.2"].5, 1);
        assert_eq!(
            handle.snapshot(),
            retired,
            "retirement must not double count"
        );
    }

    #[test]
    fn pygen_limit_state_is_execution_local_and_resettable() {
        let run = crate::PyGenProgressRun::new(Arc::from("source.read.image"), 2);
        run.activate();
        run.observe_emitted(1);
        assert_eq!(
            run.key(),
            None,
            "the producer has not bound its unique phase yet"
        );
        run.bind_phase("source.read.image.2").unwrap();
        assert_eq!(run.counts(), (1, 0, 0, 0, 0));
        run.observe_emitted(2);
        assert_eq!(run.counts(), (1, 0, 0, 0, 1));

        let reset = run.reset();
        assert_eq!(reset.key(), None);
        assert_eq!(reset.counts(), (0, 0, 0, 0, 0));
    }
}
