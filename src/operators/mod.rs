//! chowder's custom physical operators and their optimizer rules — the AI-aware
//! planner made concrete.
//!
//! [`ai_conveyor`] — `AiFilterExec`, the continuous-feed AI filter. [`ai_project`] —
//! `AiProjectExec`, its projection peer (appends AI envelope columns). [`ai_rules`] —
//! `AiFilterRule` + `AiProjectRule`, the `PhysicalOptimizerRule`s that rewrite a `FilterExec` /
//! `ProjectionExec` with canonical infer/embed calls into them. This module also contains kNN, coalescing
//! and spill support, plus shared conjunct helpers.

pub(crate) mod ai_conveyor;
pub(crate) mod ai_project;
pub(crate) mod ai_rules;
pub(crate) mod knn;
pub(crate) mod ordered_coalesce;
pub(crate) mod spill;
pub(crate) mod streaming_repartition;
pub(crate) mod token_progress;

use std::fmt;
use std::future::Future;
use std::sync::{Arc, Mutex};

use datafusion::arrow::array::{BooleanArray, RecordBatch};
use datafusion::arrow::compute::filter_record_batch;
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::physical_expr::PhysicalExpr;
use pyo3::prelude::*;

type Conjunct = Arc<dyn PhysicalExpr>;

/// Session-owned landing zone for a local-AI stream that is dropped before it reaches EOF.
///
/// PyArrow may drop a native stream on an arbitrary thread, where `Drop` cannot block waiting for
/// async cancellation. It instead aborts the tasks and moves both their [`tokio::task::JoinHandle`]s
/// and the stream's authoritative runtime owner here. The next session reclaim awaits the handles;
/// only then is `owner` dropped, releasing its native model lease deterministically.
///
/// Keeping the join handles is the cancellation proof: an abort request is not completion, while an
/// awaited handle proves Tokio has dropped the task future (and therefore its `SlotGuard` owner).
#[derive(Default)]
pub(crate) struct AiTaskRetirements {
    pending: Mutex<Vec<RetiredAiTasks>>,
    active: Mutex<Vec<ManagedAiTask>>,
}

struct ManagedAiTask {
    task: tokio::task::JoinHandle<()>,
    cancellation: Option<Arc<crate::query_cancel::QueryCancellation>>,
    stopped: Arc<std::sync::atomic::AtomicBool>,
}

/// The synchronous caller may disappear before its worker observes cancellation.
/// The session already owns the join handle; this guard only requests teardown.
pub(crate) struct ManagedAiCall {
    abort: tokio::task::AbortHandle,
    stopped: Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for ManagedAiCall {
    fn drop(&mut self) {
        self.stopped
            .store(true, std::sync::atomic::Ordering::Release);
        self.abort.abort();
    }
}

struct RetiredAiTasks {
    tasks: Vec<tokio::task::JoinHandle<()>>,
    owner: Option<Box<dyn Send + 'static>>,
}

impl fmt::Debug for AiTaskRetirements {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pending = self
            .pending
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .len();
        f.debug_struct("AiTaskRetirements")
            .field("pending", &pending)
            .finish()
    }
}

impl AiTaskRetirements {
    /// Register before opening the start gate. A cancelled query's reclaim can
    /// therefore await native ownership retirement without waiting for a blocked
    /// scalar callback to hand us its task. Healthy queries are left alone.
    pub(crate) fn spawn_managed(
        &self,
        handle: &tokio::runtime::Handle,
        cancellation: Option<Arc<crate::query_cancel::QueryCancellation>>,
        work: impl Future<Output = ()> + Send + 'static,
    ) -> ManagedAiCall {
        let (start, started) = tokio::sync::oneshot::channel();
        let stopped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let signal = stopped.clone();
        let token = cancellation.clone();
        let task = handle.spawn(crate::execution_boundary::scope_with(
            async move {
                if started.await.is_ok()
                    && !signal.load(std::sync::atomic::Ordering::Acquire)
                    && !token.as_ref().is_some_and(|token| token.is_cancelled())
                {
                    work.await;
                }
            },
            cancellation.clone(),
        ));
        let abort = task.abort_handle();
        {
            let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
            // Completed scalar invocations do not accumulate for an entire long
            // query. is_finished proves their captured owners have been dropped.
            active.retain(|entry| !entry.task.is_finished());
            active.push(ManagedAiTask {
                task,
                cancellation,
                stopped: stopped.clone(),
            });
        }
        let _ = start.send(());
        ManagedAiCall { abort, stopped }
    }

    /// Transfer an abandoned execution into session ownership. Safe from any thread and with or
    /// without the GIL: this only requests Tokio cancellation and moves Rust values under a mutex.
    pub(crate) fn retire<O>(&self, tasks: Vec<tokio::task::JoinHandle<()>>, owner: O)
    where
        O: Send + 'static,
    {
        for task in &tasks {
            task.abort();
        }
        if tasks.is_empty() {
            // No task can still hold a runtime clone, so release the authoritative native owner now.
            drop(owner);
            return;
        }
        self.pending
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .push(RetiredAiTasks {
                tasks,
                owner: Some(Box::new(owner)),
            });
    }

    /// Await every execution retired before (or while) this call runs, then drop its authoritative
    /// runtime owner. The caller runs this with the Python GIL detached because waiting is blocking,
    /// not because lease release itself requires Python.
    pub(crate) async fn quiesce(&self) {
        loop {
            let mut retired = std::mem::take(
                &mut *self
                    .pending
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner()),
            );
            {
                let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
                let mut index = 0;
                while index < active.len() {
                    let entry = &active[index];
                    if entry.task.is_finished()
                        || entry.stopped.load(std::sync::atomic::Ordering::Acquire)
                        || entry
                            .cancellation
                            .as_ref()
                            .is_some_and(|token| token.is_cancelled())
                    {
                        let entry = active.swap_remove(index);
                        entry.task.abort();
                        retired.push(RetiredAiTasks {
                            tasks: vec![entry.task],
                            owner: None,
                        });
                    } else {
                        index += 1;
                    }
                }
            }
            if retired.is_empty() {
                return;
            }
            for mut execution in retired {
                // All tasks were aborted before registration. Awaiting each handle proves Tokio has
                // destroyed its future; SlotGuard drops its runtime clone before that destruction
                // becomes observable. Ignore JoinError: cancellation and panic are both terminal.
                for task in execution.tasks.drain(..) {
                    let _ = task.await;
                }
                drop(execution.owner.take());
            }
            // Loop so a concurrent stream Drop registered while the current set was being awaited
            // is covered by this same reclaim rather than requiring a second flush.
        }
    }
}

// ── dynamic parse budget helpers (src/row_budget.rs) ────────
// The grantor (`AiFilterExec`) tops up a shared growable `RowBudget` the
// scan paces on — page-grain flow control under `WHERE infer(..., BOOL).output LIMIT k`.
/// Grant `n` more rows to a shared growable `RowBudget` (a `chowder.pipeline` Python object)
/// the scan's `DecomposeStage` paces on. A no-op for `n == 0`.
pub(crate) fn grant(budget: &Py<PyAny>, n: usize) -> DFResult<()> {
    if n == 0 {
        return Ok(());
    }
    Python::attach(|py| budget.bind(py).call_method1("grant", (n,)).map(|_| ()))
        .map_err(|e| exec_datafusion_err!("dynamic budget grant failed: {e}"))
}

/// Evaluate a boolean `PhysicalExpr` over `batch` into a `BooleanArray` mask.
pub(crate) fn eval_mask(expr: &Conjunct, batch: &RecordBatch) -> DFResult<BooleanArray> {
    let value = expr.evaluate(batch)?;
    let array = value.into_array(batch.num_rows())?;
    array
        .as_any()
        .downcast_ref::<BooleanArray>()
        .cloned()
        .ok_or_else(|| exec_datafusion_err!("filter predicate did not return a BooleanArray"))
}

/// Filter `batch` down to the rows passing every conjunct (ANDed), short-circuiting once empty.
/// The conveyor uses it twice: vectorized cheap-conjunct prune before the model, and per-row AI
/// evaluation (a 1-row batch through the AI conjuncts) in the feed.
pub(crate) fn filter_by_conjuncts(
    mut batch: RecordBatch,
    conjuncts: &[Conjunct],
) -> DFResult<RecordBatch> {
    for c in conjuncts {
        if batch.num_rows() == 0 {
            break;
        }
        let mask = eval_mask(c, &batch)?;
        batch = filter_record_batch(&batch, &mask)?;
    }
    Ok(batch)
}

/// Keep synchronous extension predicates off async AI task workers as well as
/// off stream polls. Native structural predicates retain the inline fast path.
pub(crate) async fn filter_by_conjuncts_async(
    batch: RecordBatch,
    conjuncts: Arc<[Conjunct]>,
) -> DFResult<RecordBatch> {
    if conjuncts
        .iter()
        .all(crate::execution_boundary::nonblocking_expr)
    {
        filter_by_conjuncts(batch, &conjuncts)
    } else {
        crate::execution_boundary::run(move || filter_by_conjuncts(batch, &conjuncts)).await
    }
}

/// Send-on-drop slot resolution for a spawned AI task — the guarantee that EVERY submitted slot
/// resolves, unconditionally. The task's happy/error paths call [`SlotGuard::resolve`]; if the
/// task instead PANICS (Tokio records a `JoinError`, but the stream advances through its
/// completion channel rather than polling that handle) or is dropped mid-compute, the guard's `Drop` (which
/// runs when tokio drops the future's state) sends the panic message instead. Without it a panic
/// anywhere under `call.compute` (e.g. a poisoned in-process model mutex) left `in_flight`
/// forever-decremented-never and the stream parked on `Poll::Pending` with NO waker — an
/// un-interruptible hang, since the blocked `block_on` sits inside `py.detach` where CPython
/// can't run the SIGINT handler. On the deliberate teardown
/// path for an abandoned stream, its receiver is gone and sends are harmless no-ops.
/// Fused LIMIT quiescence instead retains the receiver and awaits abort acknowledgements. Shared by filter and projection task submission.
/// `owner` is task-scoped state that MUST be dropped
/// before completion becomes observable — specifically the task's `Arc<RustRuntime>` clone(s).
/// The lease itself is native and safe to drop on any thread; the ordering is required so a
/// completion count of zero proves no task still owns a lease before the stream releases its own
/// runtime owners and exposes EOF. Making that proof part of this guard covers success, error,
/// panic, and abort with one rule.
pub(crate) struct SlotGuard<M, O> {
    tx: tokio::sync::mpsc::UnboundedSender<M>,
    owner: Option<O>,
    on_unresolved: Option<Box<dyn FnOnce() -> M + Send>>,
}

impl<M, O> SlotGuard<M, O> {
    pub(crate) fn with_owner(
        tx: tokio::sync::mpsc::UnboundedSender<M>,
        owner: O,
        on_unresolved: impl FnOnce() -> M + Send + 'static,
    ) -> Self {
        Self {
            tx,
            owner: Some(owner),
            on_unresolved: Some(Box::new(on_unresolved)),
        }
    }

    /// Task-owned state used during computation. It remains present until [`Self::resolve`] or
    /// `Drop`, both of which relinquish it before notifying the stream.
    pub(crate) fn owner(&self) -> &O {
        self.owner
            .as_ref()
            .expect("slot owner present until completion")
    }

    /// Resolve the slot with the task's real result (defusing the drop-send). The owner is dropped
    /// FIRST: receiving this message is therefore proof that the task no longer holds its runtime.
    pub(crate) fn resolve(mut self, msg: M) {
        self.on_unresolved = None;
        drop(self.owner.take());
        let _ = self.tx.send(msg);
    }
}

impl<M, O> Drop for SlotGuard<M, O> {
    fn drop(&mut self) {
        // Panic/abort must establish the same ownership barrier as normal resolution.
        drop(self.owner.take());
        if let Some(f) = self.on_unresolved.take() {
            let _ = self.tx.send(f());
        }
    }
}

#[cfg(test)]
mod managed_task_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Owner(Arc<AtomicBool>);
    impl Drop for Owner {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    #[tokio::test]
    async fn cancelled_work_retires_before_its_synchronous_caller_returns() {
        let registry = AiTaskRetirements::default();
        let cancelled = Arc::new(crate::query_cancel::QueryCancellation::default());
        let healthy = Arc::new(crate::query_cancel::QueryCancellation::default());
        let mut callers = Vec::new();
        let mut released = Vec::new();
        for token in [&cancelled, &healthy] {
            let dropped = Arc::new(AtomicBool::new(false));
            let owner = Owner(dropped.clone());
            let (started, entered) = tokio::sync::oneshot::channel();
            callers.push(registry.spawn_managed(
                &tokio::runtime::Handle::current(),
                Some(token.clone()),
                async move {
                    let _owner = owner;
                    let _ = started.send(());
                    std::future::pending::<()>().await;
                },
            ));
            entered.await.unwrap();
            released.push(dropped);
        }
        cancelled.cancel();
        registry.quiesce().await;
        // Both caller guards remain alive: reclamation cannot depend on their
        // blocking receive loops or on an arbitrary source callback returning.
        assert!(released[0].load(Ordering::Acquire));
        assert!(!released[1].load(Ordering::Acquire));
        assert_eq!(registry.active.lock().unwrap().len(), 1);
        drop(callers);
        registry.quiesce().await;
        assert!(released[1].load(Ordering::Acquire));
        assert!(registry.active.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn already_cancelled_registration_cannot_start_model_work() {
        let registry = AiTaskRetirements::default();
        let cancelled = Arc::new(crate::query_cancel::QueryCancellation::default());
        cancelled.cancel();
        registry.quiesce().await;
        let dropped = Arc::new(AtomicBool::new(false));
        let entered = Arc::new(AtomicBool::new(false));
        let observed = entered.clone();
        let owner = Owner(dropped.clone());
        let _caller = registry.spawn_managed(
            &tokio::runtime::Handle::current(),
            Some(cancelled),
            async move {
                let _owner = owner;
                observed.store(true, Ordering::Release);
            },
        );
        registry.quiesce().await;
        assert!(!entered.load(Ordering::Acquire));
        assert!(dropped.load(Ordering::Acquire));
        assert!(registry.active.lock().unwrap().is_empty());
    }
}

#[cfg(test)]
mod slot_guard_tests {
    use super::SlotGuard;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    struct DropProbe(Arc<AtomicBool>);

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .build()
            .unwrap()
    }

    /// A spawned task that panics before
    /// resolving must STILL deliver a slot message — with the old send-at-end-of-body shape the
    /// panic dropped the sender clone, the channel stayed open (the stream holds a sender), and
    /// the operator parked on a wakerless `Poll::Pending` forever.
    #[test]
    fn resolves_the_slot_on_panic() {
        let rt = rt();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(u64, Result<u32, String>)>();
        let dropped = Arc::new(AtomicBool::new(false));
        let guard = SlotGuard::with_owner(tx, DropProbe(dropped.clone()), || {
            (7, Err("unresolved (panicked)".to_string()))
        });
        let handle = rt.spawn(async move {
            let _guard = guard;
            panic!("injected compute panic");
        });
        let msg = rt.block_on(async move {
            assert!(handle.await.is_err(), "the task must have panicked");
            rx.recv().await
        });
        let (token, result) = msg.expect("the slot MUST resolve despite the panic");
        assert!(
            dropped.load(Ordering::Acquire),
            "panic notification must follow task-owner drop"
        );
        assert_eq!(token, 7);
        assert!(result.is_err());
    }

    /// A normal resolve defuses the drop-send: exactly ONE message, the real one.
    #[test]
    fn normal_resolve_sends_exactly_once() {
        let rt = rt();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(u64, Result<u32, String>)>();
        let dropped = Arc::new(AtomicBool::new(false));
        let guard = SlotGuard::with_owner(tx, DropProbe(dropped.clone()), || {
            (9, Err("unresolved".to_string()))
        });
        rt.block_on(async move {
            guard.resolve((9, Ok(42)));
            let (token, result) = rx.recv().await.expect("the real message");
            assert!(
                dropped.load(Ordering::Acquire),
                "receiving completion must prove its task owner was dropped"
            );
            assert_eq!((token, result), (9, Ok(42)));
            assert!(
                rx.recv().await.is_none(),
                "no second (drop) message after resolve"
            );
        });
    }

    /// An ABORTED task (the deliberate LIMIT-teardown path) also resolves — into a channel whose
    /// receiver is typically already gone; the send is a harmless no-op either way.
    #[test]
    fn abort_resolves_or_noops() {
        let rt = rt();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(u64, Result<u32, String>)>();
        let dropped = Arc::new(AtomicBool::new(false));
        let guard = SlotGuard::with_owner(tx, DropProbe(dropped.clone()), || {
            (3, Err("unresolved (aborted)".to_string()))
        });
        let handle = rt.spawn(async move {
            let _guard = guard;
            std::future::pending::<()>().await;
        });
        handle.abort();
        let msg = rt.block_on(async move {
            let _ = handle.await;
            rx.recv().await
        });
        assert!(msg.is_some(), "an aborted slot still resolves (drop ran)");
        assert!(
            dropped.load(Ordering::Acquire),
            "abort notification must follow task-owner drop"
        );
    }
}

#[cfg(test)]
mod retirement_tests {
    use super::AiTaskRetirements;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    struct OrderedDrop {
        sequence: Arc<AtomicUsize>,
        observed: Arc<AtomicUsize>,
    }

    impl Drop for OrderedDrop {
        fn drop(&mut self) {
            self.observed.store(
                self.sequence.fetch_add(1, Ordering::SeqCst) + 1,
                Ordering::SeqCst,
            );
        }
    }

    #[test]
    fn reclaim_waits_for_aborted_task_before_dropping_runtime_owner() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .build()
            .unwrap();
        let retirements = AiTaskRetirements::default();
        let sequence = Arc::new(AtomicUsize::new(0));
        let task_dropped = Arc::new(AtomicUsize::new(0));
        let owner_dropped = Arc::new(AtomicUsize::new(0));

        let task_owner = OrderedDrop {
            sequence: sequence.clone(),
            observed: task_dropped.clone(),
        };
        let task = rt.spawn(async move {
            let _task_owner = task_owner;
            std::future::pending::<()>().await;
        });
        let runtime_owner = OrderedDrop {
            sequence,
            observed: owner_dropped.clone(),
        };

        retirements.retire(vec![task], runtime_owner);
        rt.block_on(retirements.quiesce());

        assert_eq!(task_dropped.load(Ordering::SeqCst), 1);
        assert_eq!(owner_dropped.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn retirement_without_tasks_hands_off_owner_immediately() {
        let retirements = AiTaskRetirements::default();
        let sequence = Arc::new(AtomicUsize::new(0));
        let owner_dropped = Arc::new(AtomicUsize::new(0));
        retirements.retire(
            Vec::new(),
            OrderedDrop {
                sequence,
                observed: owner_dropped.clone(),
            },
        );
        assert_eq!(owner_dropped.load(Ordering::SeqCst), 1);
    }
}
