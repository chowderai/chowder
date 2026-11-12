//! Bounded flume pipeline runtime with one worker thread per native or Python stage.
//!
//! Owns WorkUnit routing, Tagged demultiplexing, upstream end-of-stream counting,
//! first-error propagation and cooperative cancellation. Python stage workers release
//! the GIL for channel waits and native compute. Per-stream RowBudget travels in unit
//! metadata.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread::JoinHandle;

use crate::pipeline_admission::{AdmissionCredit, PipelinePermit, SlotPool};
use flume::{bounded, Receiver, Sender};
use pyo3::prelude::*;

const DEFAULT_CAPACITY: usize = 100;
const CANCEL_POLL: std::time::Duration = crate::query_cancel::POLL_INTERVAL;
const DEFAULT_CHANNEL: &str = "default";
/// Linger for available-input batching without making output depend on another input arrival.
pub(crate) const PENDING_WORK_POLL: std::time::Duration = std::time::Duration::from_millis(5);

/// The channel a native stage's produced carrier routes to. `None` is the runtime's `"default"`.
pub(crate) type Routed = (Option<&'static str>, Py<PyAny>);

/// A stage implemented in Rust. Domain stages implement this contract; the neutral runtime owns
/// it because it is the component that drives `accept` / `poll` / `flush`.
pub(crate) trait NativeStage: Send + Sync {
    /// Take one input carrier. What it produces is drained by [`NativeStage::poll`].
    fn accept<'py>(&mut self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()>;

    /// Pull the next carrier produced by the current input (or by [`NativeStage::flush`]).
    fn poll(&mut self, py: Python<'_>) -> PyResult<Option<Routed>>;

    /// Switch to end-of-stream mode. Stateless stages need not implement it.
    fn flush(&mut self, _py: Python<'_>) -> PyResult<()> {
        Ok(())
    }

    /// Optional idle wait while a partial microbatch or asynchronous work is buffered. This is NOT
    /// end-of-stream: reducers must never interpret temporarily quiet input as
    /// permission to finalize incomplete parents.
    fn idle_timeout(&self) -> Option<std::time::Duration> {
        None
    }

    /// Process pending work after the requested idle interval, leaving the stage
    /// open to new inputs. Only stages opting into `idle_timeout` are called.
    fn flush_pending(&mut self, _py: Python<'_>) -> PyResult<()> {
        Ok(())
    }
}

/// Domain-specific native stages register at the crate's composition root (`lib.rs`). The runtime
/// therefore depends only on this callback contract, never on `crate::pdf`.
pub(crate) type DomainNativeStageResolver = for<'py> fn(
    &str,
    &str,
    Option<&Bound<'py, PyAny>>,
    &Bound<'py, PyAny>,
) -> Option<Box<dyn NativeStage>>;

static DOMAIN_NATIVE_STAGE_RESOLVER: OnceLock<DomainNativeStageResolver> = OnceLock::new();

pub(crate) fn register_domain_native_stage_resolver(resolver: DomainNativeStageResolver) {
    // Extension initialization may run more than once in one process. The resolver is a fixed
    // function in this crate, so retaining the first registration is correct.
    let _ = DOMAIN_NATIVE_STAGE_RESOLVER.set(resolver);
}

/// A domain's debug check of per-thread state that must not survive one concurrent-map job into
/// the next on a long-lived worker. Registered at the composition root, like the stage resolver.
static WORKER_JOB_CHECK: OnceLock<fn()> = OnceLock::new();

pub(crate) fn register_worker_job_check(check: fn()) {
    let _ = WORKER_JOB_CHECK.set(check);
}

/// An item on a channel: a Python WorkUnit / ErrorEnvelope handle, or the end-of-stream marker.
/// `Py<PyAny>` is `Send`, so moving it between stage threads needs no GIL (a pointer move, no
/// refcount op); pyo3 defers the decref if a leftover `Item` is dropped off-GIL at teardown.
enum Item {
    Unit(Py<PyAny>),
    Eos,
}

/// Shared run state: the cooperative cancel flag + a one-slot first-error rendezvous. Pinned PyO3 supports Send/Sync for PyErr and Py<PyAny>; we stash the
/// live exception and the drain re-raises the original type. In-process, it need not be flattened;
/// that flatten-to-`{stage, class, message}` only applies at a boundary a live object can't cross
/// (the process hop or a Flight serialization) — not here.
struct RunState {
    stop_signal: tokio_util::sync::CancellationToken,
    /// The owning SQL execution, when this pipeline was created under `PyGenExec`. Direct pipeline
    /// callers have no parent and retain their standalone cancellation behavior.
    query_cancel: Option<Arc<crate::query_cancel::QueryCancellation>>,
    first_error: Mutex<Option<Py<PyAny>>>,
    /// Workers retain the lease independently of the iterator/cancellation state. Weak here
    /// avoids a retained cancel token or traceback keeping process admission after work retires.
    admission: Weak<AdmissionCredit>,
}

impl RunState {
    fn stop(&self) {
        self.stop_signal.cancel();
    }
    fn is_cancelled(&self) -> bool {
        self.stop_signal.is_cancelled()
            || self
                .query_cancel
                .as_ref()
                .is_some_and(|token| token.is_cancelled())
    }

    fn record_error(&self, err: Py<PyAny>) {
        let mut slot = self.first_error.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(err);
        }
    }
    fn take_error(&self) -> Option<Py<PyAny>> {
        self.first_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }
}

// Rust-created threads are invisible to threading._shutdown. Keep their handles until the
// atexit hook joins them, before CPython can destroy their thread states. In
// Python 3.12, exiting with an attached worker can segfault or force-unwind through Rust.
struct PythonWorker {
    run: Option<Weak<RunState>>,
    handle: JoinHandle<()>,
    shutdown: Option<crate::python_bridge::DeferredPy>,
}

#[derive(Default)]
struct PythonWorkers {
    closing: bool,
    workers: Vec<PythonWorker>,
    activities: Vec<Weak<PythonActivity>>,
}

static PYTHON_WORKERS: Mutex<PythonWorkers> = Mutex::new(PythonWorkers {
    closing: false,
    workers: Vec::new(),
    activities: Vec::new(),
});

/// Mirrors `PythonWorkers::closing` for idle concurrent-map workers, which poll it without the
/// registry lock. Set once, by the process-exit barrier, and never cleared.
static PYTHON_WORKERS_CLOSING: AtomicBool = AtomicBool::new(false);

fn python_workers_closing() -> bool {
    PYTHON_WORKERS_CLOSING.load(Ordering::Acquire)
}

/// A blocking execution region uses Tokio's existing pool, not a pipeline thread.
/// Register the region once; individual polls touch only its own activity counter.
/// A permit follows queued/running work even after its query drops the task handle.
pub(crate) struct PythonActivity {
    state: Mutex<ActivityState>,
    retired: Condvar,
    cancellation: Option<Arc<crate::query_cancel::QueryCancellation>>,
}

#[derive(Default)]
struct ActivityState {
    closing: bool,
    active: usize,
}

impl PythonActivity {
    pub(crate) fn register(
        cancellation: Option<Arc<crate::query_cancel::QueryCancellation>>,
    ) -> Result<Arc<Self>, &'static str> {
        if !owns_python_workers() {
            return Err(
                "pipeline runtime was inherited across fork; use multiprocessing with spawn",
            );
        }
        let mut registry = PYTHON_WORKERS.lock().unwrap_or_else(|e| e.into_inner());
        if registry.closing {
            return Err("pipeline runtime is shutting down");
        }
        registry
            .activities
            .retain(|activity| activity.strong_count() != 0);
        let activity = Arc::new(Self {
            state: Mutex::default(),
            retired: Condvar::new(),
            cancellation,
        });
        registry.activities.push(Arc::downgrade(&activity));
        Ok(activity)
    }

    pub(crate) fn enter(self: &Arc<Self>) -> Result<PythonActivityPermit, &'static str> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closing {
            return Err("pipeline runtime is shutting down");
        }
        state.active += 1;
        Ok(PythonActivityPermit(self.clone()))
    }

    pub(crate) fn close(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closing = true;
        if let Some(cancellation) = &self.cancellation {
            cancellation.cancel();
        }
    }

    pub(crate) fn wait(&self) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        drop(
            self.retired
                .wait_while(state, |state| state.active != 0)
                .unwrap_or_else(|e| e.into_inner()),
        );
    }
}

pub(crate) struct PythonActivityPermit(Arc<PythonActivity>);

impl Drop for PythonActivityPermit {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active -= 1;
        // Only explicit owner/process shutdown waits here. Ordinary ready polls
        // must not broadcast a condition variable when there can be no waiter.
        if state.closing && state.active == 0 {
            self.0.retired.notify_all();
        }
    }
}

// Check before touching the mutex: fork can inherit it locked by a vanished thread.
// Neither joining nor dropping the parent's JoinHandles is valid in the child. This
// guard does not make the engine fork-safe; multiprocessing callers must use spawn.
static PYTHON_WORKERS_PID: AtomicU32 = AtomicU32::new(0);

fn owns_python_workers() -> bool {
    let pid = std::process::id();
    match PYTHON_WORKERS_PID.compare_exchange(0, pid, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => true,
        Err(owner) => owner == pid,
    }
}

fn spawn_python_worker(
    builder: std::thread::Builder,
    run: Option<&Arc<RunState>>,
    shutdown: Option<crate::python_bridge::DeferredPy>,
    work: impl FnOnce() + Send + 'static,
) -> PyResult<std::thread::Thread> {
    if !owns_python_workers() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "pipeline runtime was inherited across fork; use multiprocessing with spawn",
        ));
    }
    let mut registry = PYTHON_WORKERS.lock().unwrap_or_else(|e| e.into_inner());
    let result = if registry.closing {
        Err(pyo3::exceptions::PyRuntimeError::new_err(
            "pipeline runtime is shutting down",
        ))
    } else {
        // Completed threads hold no Python work; reap their handles so long-running parses do
        // not retain one registry entry per page. Never join an active worker under this lock.
        registry
            .workers
            .retain(|worker| !worker.handle.is_finished());
        let admission = run.and_then(|run| run.admission.upgrade());
        builder
            .spawn(move || {
                let _admission = admission;
                work();
            })
            .map_err(PyErr::from)
            .map(|handle| {
                let thread = handle.thread().clone();
                registry.workers.push(PythonWorker {
                    run: run.map(Arc::downgrade),
                    handle,
                    shutdown,
                });
                thread
            })
    };
    if result.is_err() {
        if let Some(run) = run {
            run.stop();
        }
    }
    result
}

/// Native planning callbacks sometimes require a thread without an ambient Tokio
/// runtime. Reuse worker finalization and query activity ownership for that boundary.
pub(crate) fn spawn_query_worker(
    builder: std::thread::Builder,
    cancellation: Option<Arc<crate::query_cancel::QueryCancellation>>,
    work: impl FnOnce() + Send + 'static,
) -> PyResult<()> {
    let activity = PythonActivity::register(cancellation)
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let permit = activity
        .enter()
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    spawn_python_worker(builder, None, None, move || {
        let _permit = permit;
        work();
    })
    .map(|_| ())
}

/// The source helpers keep their existing threads and bounded queues. Only thread
/// creation moves through the existing native exit registry so a caller abandoning
/// its bounded join cannot abandon the worker's process-finalization ownership.
#[pyclass(name = "_PythonWorker", module = "chowder._native")]
pub(crate) struct PythonWorkerHandle {
    thread: std::thread::Thread,
    retired: Receiver<()>,
}

#[pymethods]
impl PythonWorkerHandle {
    fn is_alive(&self) -> bool {
        !self.retired.is_disconnected()
    }

    fn is_current(&self) -> bool {
        self.thread.id() == std::thread::current().id()
    }

    #[pyo3(signature = (timeout=None))]
    fn join(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<()> {
        if self.is_current() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "cannot join current thread",
            ));
        }
        let timeout = timeout
            .map(|seconds| {
                std::time::Duration::try_from_secs_f64(seconds.max(0.0))
                    .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
            })
            .transpose()?;
        py.detach(|| match timeout {
            Some(timeout) => {
                let _ = self.retired.recv_timeout(timeout);
            }
            None => {
                let _ = self.retired.recv();
            }
        });
        Ok(())
    }
}

#[pyfunction(name = "_start_python_worker")]
pub(crate) fn start_python_worker(
    py: Python<'_>,
    callback: Py<PyAny>,
    shutdown: Py<PyAny>,
    name: String,
) -> PyResult<PythonWorkerHandle> {
    let context = py
        .import("contextvars")?
        .call_method0("copy_context")?
        .unbind();
    let (finished, retired) = bounded::<()>(0);
    let thread = spawn_python_worker(
        std::thread::Builder::new().name(name),
        None,
        Some(crate::python_bridge::DeferredPy::decref_only(shutdown)),
        move || {
            // Disconnect only after leaving Python, including callback/context decrefs.
            let _finished = finished;
            Python::attach(|py| {
                let context = context.into_bound(py);
                let callback = callback.into_bound(py);
                if let Err(error) = context.call_method1("run", (&callback,)) {
                    error.write_unraisable(py, Some(&callback));
                }
            });
        },
    )?;
    Ok(PythonWorkerHandle { thread, retired })
}

/// Stop admission, cancel live pipelines and join every worker before Python finalization.
/// Called only by ordinary atexit, after Python-owned threads finish; never by close or Rust Drop.
pub(crate) fn shutdown_pipeline_workers(py: Python<'_>) -> PyResult<()> {
    if !owns_python_workers() {
        return Ok(());
    }
    let (workers, activities) = {
        let mut registry = PYTHON_WORKERS.lock().unwrap_or_else(|e| e.into_inner());
        registry.closing = true;
        PYTHON_WORKERS_CLOSING.store(true, Ordering::Release);
        for worker in &registry.workers {
            if let Some(run) = worker.run.as_ref().and_then(Weak::upgrade) {
                run.stop();
            }
        }
        let activities = std::mem::take(&mut registry.activities)
            .into_iter()
            .filter_map(|activity| activity.upgrade())
            .collect::<Vec<_>>();
        (std::mem::take(&mut registry.workers), activities)
    };
    // Stop every region before waiting for any worker. A source poll may itself
    // be waiting on a pipeline or bounded queue whose query must be cancelled.
    for activity in &activities {
        activity.close();
    }
    // Explicit attached entry point, outside the registry lock and never from Drop.
    // Signal every source before joining any; a retained consumer may have a full queue.
    let mut interruption = py.check_signals().err();
    for worker in &workers {
        if worker.handle.is_finished() {
            continue;
        }
        if let Some(shutdown) = &worker.shutdown {
            loop {
                match shutdown.bind(py).call0() {
                    Ok(_) => break,
                    Err(error)
                        if error.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py) =>
                    {
                        // These internal callbacks only set Events. A signal between
                        // their idempotent sets must not skip cancellation and deadlock
                        // the exit join. Preserve it until all native cleanup completes.
                        interruption.get_or_insert(error);
                    }
                    Err(error) => {
                        error.write_unraisable(py, Some(shutdown.bind(py)));
                        break;
                    }
                }
            }
        }
    }
    py.detach(move || {
        for worker in workers {
            let _ = worker.handle.join();
        }
        for activity in activities {
            activity.wait();
        }
    });
    interruption.map_or(Ok(()), Err)
}

/// The per-run cancel token bound into each Stage worker thread's context so a stage's
/// `is_cancelled()` poll (a page-grain abort — decompose per page, layout per region, OCR per crop)
/// reads THIS run's cancel flag. Duck-types `threading.Event`'s `is_set()` (all `chowder._cancel`
/// checks) over the flume runtime's `RunState.stop_signal` — so a LIMIT short-circuit / teardown that sets
/// the flag aborts Python stages mid-item. This supports bounded fan-out.
#[pyclass]
pub(crate) struct FlumeCancelToken {
    state: Arc<RunState>,
}

impl FlumeCancelToken {
    pub(crate) fn stop_signal(&self) -> tokio_util::sync::CancellationToken {
        self.state.stop_signal.clone()
    }
}

#[pymethods]
impl FlumeCancelToken {
    fn is_set(&self) -> bool {
        self.state.is_cancelled()
    }

    /// The owning SQL execution, when this pipeline runs beneath a query. Standalone pipeline runs
    /// have no execution-scoped progress reporter and therefore expose ``None``.
    #[getter]
    fn progress_id(&self) -> Option<u64> {
        self.state
            .query_cancel
            .as_ref()
            .map(|token| token.execution_id())
    }
}

/// Bind this worker thread's page-grain cancel token (best-effort: a bind failure just leaves
/// `is_cancelled()` False, and the coarse channel-level cancel via `state.stop_signal` still stops the
/// stream). Called once at the top of each Stage worker, before `stage.run`.
fn bind_worker_cancel_token(py: Python<'_>, state: &Arc<RunState>) {
    if let Ok(token) = Py::new(
        py,
        FlumeCancelToken {
            state: state.clone(),
        },
    ) {
        if let Ok(cancel_mod) = py.import(crate::python_bridge::cancel::MODULE) {
            let _ =
                cancel_mod.call_method1(crate::python_bridge::cancel::BIND_CANCEL_TOKEN, (token,));
        }
    }
}

/// Capture a raised `PyErr` into the shared slot as its live exception value.
fn record_pyerr(state: &RunState, py: Python<'_>, e: PyErr) {
    state.record_error(e.into_value(py).into_any());
}

/// Re-raise a stashed exception value as the original `PyErr` (type + args preserved).
fn raise_stashed(py: Python<'_>, err: Py<PyAny>) -> PyErr {
    PyErr::from_value(err.into_bound(py))
}

/// A send that can't wedge forever on a full channel: retry with a poll timeout, rechecking cancel
/// each tick, and bail on cancel or a dropped receiver. A producer must not hang on a full
/// queue whose consumer has gone away. Returns `true` if the
/// item was enqueued, `false` if cancelled / disconnected (the item is then dropped). Blocks, so the
/// caller runs it with the GIL released.
fn send_cancelable(tx: &Sender<Item>, mut item: Item, state: &RunState) -> bool {
    loop {
        if state.is_cancelled() {
            return false;
        }
        match tx.send_timeout(item, CANCEL_POLL) {
            Ok(()) => return true,
            Err(flume::SendTimeoutError::Timeout(returned)) => item = returned,
            Err(flume::SendTimeoutError::Disconnected(_)) => return false,
        }
    }
}

/// One END_OF_STREAM per output channel (cancel-aware), announcing this stage is done. GIL released
/// around the sends so a full downstream can't stall the whole interpreter.
fn send_eos(py: Python<'_>, out_txs: &HashMap<String, Sender<Item>>, state: &RunState) {
    py.detach(|| {
        for tx in out_txs.values() {
            send_cancelable(tx, Item::Eos, state);
        }
    });
}

/// Rust-backed Python input iterator for a stage: pulls WorkUnits from the node's flume receiver,
/// counting `eos_remaining` END_OF_STREAM tokens (one per upstream) before it stops. GIL released
/// during the blocking recv; rechecks cancel on the poll timeout so a blocked stage unwinds.
#[pyclass]
struct ChannelInput {
    rx: Receiver<Item>,
    eos_remaining: usize,
    state: Arc<RunState>,
}

enum InputPoll {
    Unit(Py<PyAny>),
    Idle,
    End,
}

impl ChannelInput {
    fn poll(&mut self, py: Python<'_>, idle: Option<std::time::Duration>) -> InputPoll {
        while self.eos_remaining > 0 && !self.state.is_cancelled() {
            match py.detach(|| self.rx.recv_timeout(idle.unwrap_or(CANCEL_POLL))) {
                Ok(Item::Eos) => self.eos_remaining -= 1,
                Ok(Item::Unit(u)) => return InputPoll::Unit(u),
                Err(flume::RecvTimeoutError::Timeout) if idle.is_some() => {
                    return InputPoll::Idle;
                }
                Err(_) => {}
            }
        }
        InputPoll::End
    }
}

#[pymethods]
impl ChannelInput {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self, py: Python<'_>) -> Option<Py<PyAny>> {
        match self.poll(py, None) {
            InputPoll::Unit(unit) => Some(unit),
            InputPoll::End => None,
            InputPoll::Idle => unreachable!("blocking input has no idle timeout"),
        }
    }
}

/// One node's wiring: the Python stage, its input receiver, its `channel -> Sender` outputs, and how
/// many upstream EOS tokens to expect.
struct NodePlan {
    stage: Py<PyAny>,
    rx: Receiver<Item>,
    out_txs: HashMap<String, Sender<Item>>,
    n_upstreams: usize,
}

static FLUSH_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Private, unstable test-only introspection for [`FLUSH_CALLS`].
#[pyfunction]
pub(crate) fn _test_flush_calls(reset: bool) -> usize {
    if reset {
        FLUSH_CALLS.swap(0, std::sync::atomic::Ordering::SeqCst)
    } else {
        FLUSH_CALLS.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// A test-only stage exercising the runtime-owned streaming contract.
struct BufferAllStage {
    buffered: std::collections::VecDeque<Py<PyAny>>,
    flushing: bool,
}

impl NativeStage for BufferAllStage {
    fn accept<'py>(&mut self, _py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        self.buffered.push_back(item.clone().unbind());
        Ok(())
    }

    fn poll(&mut self, _py: Python<'_>) -> PyResult<Option<Routed>> {
        if !self.flushing {
            return Ok(None);
        }
        Ok(self.buffered.pop_front().map(|value| (None, value)))
    }

    fn flush(&mut self, _py: Python<'_>) -> PyResult<()> {
        FLUSH_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.flushing = true;
        Ok(())
    }
}

/// One `_process_one` call handed to a [`MapWorkers`] thread: the caller's context copy, the bound
/// method, the item, and the enclosing pipeline's admission lease. The lease rides with the item,
/// so an idle worker holds no admission and a running call keeps it until the call returns.
struct MapJob {
    context: Py<PyAny>,
    process_one: Py<PyAny>,
    item: Py<PyAny>,
    admission: Option<Arc<AdmissionCredit>>,
}

/// A call's result, or the exception value it raised.
type MapOutcome = Result<Py<PyAny>, Py<PyAny>>;

/// Run one job: attach, call `context.run(process_one, item)`, and release the job's Python
/// references while still attached. The admission lease is released once the Python work is done.
fn run_map_job(job: MapJob) -> MapOutcome {
    let MapJob {
        context,
        process_one,
        item,
        admission,
    } = job;
    if cfg!(debug_assertions) {
        if let Some(check) = WORKER_JOB_CHECK.get() {
            check();
        }
    }
    let outcome = Python::attach(|py| {
        let outcome = context
            .bind(py)
            .call_method1("run", (process_one.bind(py), item.bind(py)))
            .map(|value| value.unbind())
            .map_err(|error| error.into_value(py).into_any());
        drop((context, process_one, item));
        outcome
    });
    drop(admission);
    outcome
}

/// Release a result no stage will read (its stage was dropped mid-call) while attached, rather
/// than deferring the decref to whichever thread next takes the GIL.
fn discard_map_outcome(outcome: MapOutcome) {
    Python::attach(|_| drop(outcome));
}

/// One long-lived worker thread: a one-slot job channel in, a one-slot result channel out. The
/// worker owns the result sender, so a worker that exits or panics disconnects its result channel
/// instead of stranding a call.
struct MapWorker<J, R> {
    jobs: Sender<J>,
    results: Receiver<R>,
    /// Long-lived workers return to the idle set; a one-shot worker runs one call and leaves.
    persistent: bool,
}

/// The worker loop. A worker leaves when its stage drops the job sender (after finishing the job
/// it holds), when the stage stops reading results, or, while idle, when the process-exit barrier
/// closes the runtime. A one-shot worker leaves after its first call. It never waits on anything
/// but its own channels.
fn map_worker_loop<J, R>(
    jobs: Receiver<J>,
    results: Sender<R>,
    run: fn(J) -> R,
    discard: fn(R),
    one_shot: bool,
) {
    loop {
        match jobs.recv_timeout(CANCEL_POLL) {
            Ok(job) => {
                if let Err(flume::SendError(unread)) = results.send(run(job)) {
                    discard(unread);
                    return;
                }
                if one_shot {
                    return;
                }
            }
            Err(flume::RecvTimeoutError::Timeout) if python_workers_closing() => return,
            Err(flume::RecvTimeoutError::Timeout) => {}
            Err(flume::RecvTimeoutError::Disconnected) => return,
        }
    }
}

/// The stage-owned worker set behind [`ConcurrentMapStage`]: at most `limit` threads in flight.
/// Without `slots` every one is long-lived and reused for every later item. With `slots`, a
/// worker is long-lived only while it holds one of that shared budget's slots, and calls with no
/// free slot run on one-shot threads that leave after their call.
///
/// A new thread per item rebuilt every per-thread native state a call touches. ONNX Runtime's
/// CUDA provider keeps cuDNN, cuBLAS and cuBLASLt handles per thread, so a fresh thread per page
/// rebuilt them on every page. Reuse keeps that state, which costs device memory for every session
/// a long-lived worker has run; `slots` bounds that retained state across every run sharing the
/// budget, sized by whoever owns the device-memory budget. A worker's thread holds its slot until
/// it has run its last call, so a retired worker finishing a call still counts. A one-shot thread
/// releases its state when it exits.
///
/// Dropping the set only drops channel endpoints. It never joins and never touches Python, so it is
/// safe from any `Drop`; the process-exit barrier owns the join through the worker registry.
struct MapWorkers<J, R> {
    /// Slots of live workers; a one-shot worker's slot empties once its result is taken.
    workers: Vec<Option<MapWorker<J, R>>>,
    /// Long-lived workers with no job, most recently released last: reuse the warmest first.
    idle: Vec<usize>,
    limit: usize,
    slots: Option<SlotPool>,
    thread_name: String,
    run: fn(J) -> R,
    discard: fn(R),
}

impl<J: Send + 'static, R: Send + 'static> MapWorkers<J, R> {
    fn new(
        limit: usize,
        slots: Option<SlotPool>,
        thread_name: String,
        run: fn(J) -> R,
        discard: fn(R),
    ) -> Self {
        Self {
            workers: Vec::new(),
            idle: Vec::new(),
            limit: limit.max(1),
            slots,
            thread_name,
            run,
            discard,
        }
    }

    /// Let every worker go: each leaves after the call it holds, and an idle one at once. A later
    /// dispatch starts fresh workers. Like `Drop`, this only drops channel endpoints.
    fn retire(&mut self) {
        self.workers.clear();
        self.idle.clear();
    }

    /// Hand `job` to an idle long-lived worker, or start a worker if none is idle, and return its
    /// index. The caller keeps at most `limit` jobs outstanding, so a slot is always available.
    fn dispatch(&mut self, job: J) -> PyResult<usize> {
        if !owns_python_workers() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "pipeline runtime was inherited across fork; use multiprocessing with spawn",
            ));
        }
        if python_workers_closing() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "pipeline runtime is shutting down",
            ));
        }
        let index = match self.idle.pop() {
            Some(index) => index,
            None => self.start()?,
        };
        match self.worker(index).jobs.try_send(job) {
            Ok(()) => Ok(index),
            // An idle worker's slot is empty, so only a worker that has already left (process
            // exit) refuses it. It is not returned to the idle set.
            Err(_) => Err(pyo3::exceptions::PyRuntimeError::new_err(
                "pipeline runtime is shutting down",
            )),
        }
    }

    fn start(&mut self) -> PyResult<usize> {
        let live = self.workers.iter().flatten().count();
        // Only a worker that died mid-call (and failed the stage) leaves the set short of an idle
        // worker; a caller that keeps going after that error is refused rather than widened.
        if live >= self.limit {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "ConcurrentMapStage: no worker is available after a worker died",
            ));
        }
        let slot = self.slots.as_ref().map(SlotPool::try_take);
        let persistent = !matches!(slot, Some(None));
        let (jobs, job_rx) = bounded::<J>(1);
        let (result_tx, results) = bounded::<R>(1);
        let (run, discard) = (self.run, self.discard);
        spawn_python_worker(
            std::thread::Builder::new().name(self.thread_name.clone()),
            None,
            None,
            move || {
                // The thread, not the set, owns the slot: it returns once the thread has run its
                // last call, so a retired worker finishing a call still counts. Thread-local
                // native state (ORT's per-thread CUDA handles) is freed a little later, at thread
                // exit; the budget's margin covers that brief overlap.
                let _slot = slot;
                map_worker_loop(job_rx, result_tx, run, discard, !persistent);
            },
        )?;
        let worker = Some(MapWorker {
            jobs,
            results,
            persistent,
        });
        match self.workers.iter().position(Option::is_none) {
            Some(index) => {
                self.workers[index] = worker;
                Ok(index)
            }
            None => {
                self.workers.push(worker);
                Ok(self.workers.len() - 1)
            }
        }
    }

    fn worker(&self, index: usize) -> &MapWorker<J, R> {
        self.workers[index]
            .as_ref()
            .expect("an in-flight worker slot is live")
    }

    fn results(&self, index: usize) -> &Receiver<R> {
        &self.worker(index).results
    }

    /// A worker whose result has been taken: a long-lived one becomes idle, a one-shot one's slot
    /// is freed (its thread is already leaving).
    fn release(&mut self, index: usize) {
        if self.worker(index).persistent {
            self.idle.push(index);
        } else {
            self.workers[index] = None;
        }
    }
}

/// The domain-neutral bounded-concurrency dispatcher behind `ConcurrentMapStage`.
///
/// It keeps at most `_concurrency` calls in flight and yields them in submission order, or in
/// completion order when the stage sets `_ordered = False`. Submission order is the safe default;
/// completion order is what a stage whose consumer re-sequences its items (the PDF reducer sorts
/// pages by `sequence`) opts into, because with a heavy-tailed per-item cost an ordered window
/// stalls every finished slot behind its slowest head item — measured at 4.4 of 8 assembly slots
/// busy on a scanned deck. Calls use at most `_concurrency` workers; [`MapWorkers`] supplies persistent slots
/// where available, with one-shot threads when those slots are exhausted; every wait detaches from the GIL, and every call runs inside a
/// copy of the caller's `contextvars` context taken at submission, so cooperative cancellation
/// keeps working.
struct ConcurrentMapStage {
    stage: Py<PyAny>,
    concurrency: usize,
    ordered: bool,
    error_envelope_cls: Py<PyAny>,
    workers: MapWorkers<MapJob, MapOutcome>,
    /// Worker indices of the calls in flight, in submission order.
    in_flight: std::collections::VecDeque<usize>,
    out: std::collections::VecDeque<Routed>,
    flushing: bool,
}

// flume's selector checks try_recv and disconnection separately. A final send/drop
// between those checks can report disconnection with a queued result. The receiver
// itself checks queue and disconnection under one lock; preserve that authority.
fn selected_receive_result<T>(
    receiver: &flume::Receiver<T>,
    selected: Result<T, flume::RecvError>,
) -> Result<T, flume::RecvError> {
    selected.or_else(|error| receiver.try_recv().map_err(|_| error))
}

impl ConcurrentMapStage {
    /// Waits for one in-flight call — the oldest when ordered, whichever finishes first otherwise —
    /// and moves its result to the output queue.
    fn take_one(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.in_flight.is_empty() {
            return Ok(());
        }
        let (worker, outcome) = if self.ordered {
            let worker = self.in_flight.pop_front().expect("non-empty");
            let rx = self.workers.results(worker);
            (worker, py.detach(|| rx.recv()))
        } else {
            let workers = &self.workers;
            let (position, outcome) = py.detach(|| {
                let mut selector = flume::Selector::new();
                for (position, &worker) in self.in_flight.iter().enumerate() {
                    selector =
                        selector.recv(workers.results(worker), move |outcome| (position, outcome));
                }
                selector.wait()
            });
            let worker = self.in_flight.remove(position).expect("selected worker");
            (
                worker,
                selected_receive_result(self.workers.results(worker), outcome),
            )
        };
        self.queue_outcome(py, worker, outcome)
    }

    fn queue_outcome(
        &mut self,
        py: Python<'_>,
        worker: usize,
        outcome: Result<MapOutcome, flume::RecvError>,
    ) -> PyResult<()> {
        if outcome.is_ok() {
            self.workers.release(worker);
        }
        match outcome {
            Ok(Ok(value)) => {
                self.out.push_back((None, value));
                Ok(())
            }
            Ok(Err(exception)) => Err(PyErr::from_value(exception.into_bound(py))),
            Err(_) => Err(pyo3::exceptions::PyRuntimeError::new_err(
                "ConcurrentMapStage: a worker died without producing a result",
            )),
        }
    }

    fn drain(&mut self, py: Python<'_>) -> PyResult<()> {
        while !self.in_flight.is_empty() {
            self.take_one(py)?;
        }
        Ok(())
    }

    fn submit<'py>(&mut self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        let context = py
            .import("contextvars")?
            .call_method0("copy_context")?
            .unbind();
        let process_one = self.stage.bind(py).getattr("_process_one")?.unbind();
        // A ConcurrentMap call is still work owned by the enclosing pipeline. Capturing the
        // existing bound token carries both cancellation and admission through the call.
        let token = py
            .import(crate::python_bridge::cancel::MODULE)?
            .call_method0(crate::python_bridge::cancel::CURRENT_CANCEL_TOKEN)?;
        let run = token
            .cast::<FlumeCancelToken>()
            .ok()
            .map(|token| token.borrow().state.clone());
        let job = MapJob {
            context,
            process_one,
            item: item.clone().unbind(),
            admission: run.as_ref().and_then(|run| run.admission.upgrade()),
        };
        match self.workers.dispatch(job) {
            Ok(worker) => {
                self.in_flight.push_back(worker);
                Ok(())
            }
            Err(error) => {
                if let Some(run) = run {
                    run.stop();
                }
                Err(error)
            }
        }
    }
}

impl ConcurrentMapStage {
    fn release_ready(&mut self, py: Python<'_>) -> PyResult<()> {
        loop {
            // Do not wait for a running item here: spare capacity must remain available for
            // newly arriving input. Ordered stages can only release their head, whereas an
            // unordered stage may release any finished item. Both retain the same W bound.
            let candidates = if self.ordered {
                1
            } else {
                self.in_flight.len()
            };
            let workers = &self.workers;
            let ready = self.in_flight.iter().take(candidates).enumerate().find_map(
                |(position, &worker)| match workers.results(worker).try_recv() {
                    Ok(outcome) => Some((position, Ok(outcome))),
                    Err(flume::TryRecvError::Disconnected) => {
                        Some((position, Err(flume::RecvError::Disconnected)))
                    }
                    Err(flume::TryRecvError::Empty) => None,
                },
            );
            let Some((position, outcome)) = ready else {
                return Ok(());
            };
            let worker = self.in_flight.remove(position).expect("ready worker");
            self.queue_outcome(py, worker, outcome)?;
        }
    }

    fn next_output(&mut self, py: Python<'_>) -> PyResult<Option<Routed>> {
        if self.out.is_empty() && self.flushing {
            // End-of-input is not a result barrier. Release one completed call at a time so
            // a slow final item cannot withhold earlier results or downstream source credit.
            self.take_one(py)?;
        }
        Ok(self.out.pop_front())
    }

    fn map_item<'py>(&mut self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        if self.concurrency <= 1 {
            let out = self
                .stage
                .bind(py)
                .call_method1("_process_one", (item.clone(),))?;
            self.out.push_back((None, out.unbind()));
            return Ok(());
        }
        if item.is_instance(self.error_envelope_cls.bind(py))? {
            self.drain(py)?;
            self.out.push_back((None, item.clone().unbind()));
            return Ok(());
        }
        if self.in_flight.len() >= self.concurrency {
            self.take_one(py)?;
        }
        self.submit(py, item)
    }

    /// Workers are idle state once no call can arrive or be awaited: after end of input with
    /// nothing in flight, or after an error ends the stage. A retained `Stage.run()` iterator
    /// (`NativeStageRun`) would otherwise keep every worker and its per-thread native state until
    /// GC or process exit.
    fn retire_workers_when_done<T>(&mut self, result: PyResult<T>) -> PyResult<T> {
        if result.is_err() {
            self.in_flight.clear();
            self.workers.retire();
        } else if self.flushing && self.in_flight.is_empty() {
            self.workers.retire();
        }
        result
    }
}

impl NativeStage for ConcurrentMapStage {
    fn idle_timeout(&self) -> Option<std::time::Duration> {
        (!self.in_flight.is_empty()).then_some(PENDING_WORK_POLL)
    }

    fn flush_pending(&mut self, py: Python<'_>) -> PyResult<()> {
        let result = self.release_ready(py);
        self.retire_workers_when_done(result)
    }

    fn poll(&mut self, py: Python<'_>) -> PyResult<Option<Routed>> {
        let result = self.next_output(py);
        self.retire_workers_when_done(result)
    }

    fn accept<'py>(&mut self, py: Python<'py>, item: &Bound<'py, PyAny>) -> PyResult<()> {
        let result = self.map_item(py, item);
        self.retire_workers_when_done(result)
    }

    fn flush(&mut self, _py: Python<'_>) -> PyResult<()> {
        self.flushing = true;
        self.retire_workers_when_done(Ok(()))
    }
}

fn runtime_native_stage(name: &str, stage: &Bound<'_, PyAny>) -> Option<Box<dyn NativeStage>> {
    match name {
        "__buffer_all_test__" => Some(Box::new(BufferAllStage {
            buffered: std::collections::VecDeque::new(),
            flushing: false,
        })),
        "concurrent_map" => {
            let concurrency = stage
                .getattr("_concurrency")
                .and_then(|value| value.extract())
                .unwrap_or(1);
            // `None` (the default) keeps every worker long-lived. Anything that is not a
            // `WorkerSlots` keeps none, so a misdeclared budget cannot retain unbounded state.
            let slots = match stage.getattr("_persistent_slots") {
                Ok(value) if value.is_none() => None,
                Ok(value) => Some(
                    value
                        .cast::<crate::pipeline_admission::WorkerSlots>()
                        .map_or_else(|_| SlotPool::new(0), |slots| slots.get().pool()),
                ),
                Err(_) => None,
            };
            let thread_name = stage
                .getattr("_thread_name")
                .and_then(|value| value.extract())
                .unwrap_or_else(|_| "ConcurrentMapStage".to_string());
            Some(Box::new(ConcurrentMapStage {
                stage: stage.clone().unbind(),
                concurrency,
                ordered: stage
                    .getattr("_ordered")
                    .and_then(|value| value.extract())
                    .unwrap_or(true),
                error_envelope_cls: stage
                    .py()
                    .import(crate::python_bridge::pipeline_errors::MODULE)
                    .ok()?
                    .getattr(crate::python_bridge::pipeline_errors::ERROR_ENVELOPE)
                    .ok()?
                    .unbind(),
                workers: MapWorkers::new(
                    concurrency,
                    slots,
                    thread_name,
                    run_map_job,
                    discard_map_outcome,
                ),
                in_flight: std::collections::VecDeque::new(),
                out: std::collections::VecDeque::new(),
                flushing: false,
            }))
        }
        _ => None,
    }
}

/// The Rust implementation a Stage opts into via `__native_stage__`, or `None` to drive its Python
/// `run()`. A declared native implementation must resolve; it never selects a Python fallback.
fn resolve_native_stage(
    py: Python<'_>,
    stage: &Py<PyAny>,
) -> PyResult<Option<Box<dyn NativeStage>>> {
    let obj = stage.bind(py);
    let declaration = match obj.getattr("__native_stage__") {
        Ok(value) => value,
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(py) => {
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let name: String = declaration.extract()?;
    let stage_name: String = obj
        .getattr("stage_name")
        .and_then(|s| s.extract())
        .unwrap_or_else(|_| name.clone());
    let config = obj.getattr("_config").ok();
    let native = runtime_native_stage(&name, obj).or_else(|| {
        DOMAIN_NATIVE_STAGE_RESOLVER
            .get()
            .and_then(|resolver| resolver(&name, &stage_name, config.as_ref(), obj))
    });
    native.map(Some).ok_or_else(|| {
        pyo3::exceptions::PyRuntimeError::new_err(format!(
            "no native stage implementation for __native_stage__={name:?}; \
             a declared native stage cannot fall back to Python execution"
        ))
    })
}

/// Per-Stage worker for a NATIVE stage: pull carriers, call accept/flush_pending and drain poll outputs.
///
/// The loop is the runtime's, not the stage's — cancellation, backpressure and the EOS protocol
/// already live here, and a per-item stage contract keeps them there.
fn native_stage_worker(
    py: Python<'_>,
    mut native: Box<dyn NativeStage>,
    rx: Receiver<Item>,
    out_txs: &HashMap<String, Sender<Item>>,
    state: &Arc<RunState>,
    n_upstreams: usize,
) {
    let mut input = ChannelInput {
        rx,
        eos_remaining: n_upstreams.max(1),
        state: state.clone(),
    };
    let mut clean = true;
    loop {
        let polled = input.poll(py, native.idle_timeout());
        if state.is_cancelled() {
            clean = false;
            break;
        }
        let accepted = match polled {
            InputPoll::Unit(item) => native.accept(py, item.bind(py)),
            InputPoll::Idle => native.flush_pending(py),
            InputPoll::End => break,
        };
        if let Err(e) = accepted {
            record_pyerr(state, py, e);
            clean = false;
            break;
        }
        // PULL what the carrier produced, routing each as it comes. An explode (one document ->
        // thousands of pages) therefore stays O(chunk) in memory and feels backpressure per page
        // rather than per document.
        if !drain_native(py, &mut *native, out_txs, state, &mut clean) {
            break;
        }
    }
    // The stream-end flush, and ONLY on a clean end — flushing after a cancel or an error would
    // emit partially-assembled work as if it were complete.
    if clean && !state.is_cancelled() {
        match native.flush(py) {
            Ok(()) => {
                drain_native(py, &mut *native, out_txs, state, &mut clean);
            }
            Err(e) => record_pyerr(state, py, e),
        }
    }
    send_eos(py, out_txs, state);
}

/// Pump `poll` until the stage has nothing more, routing each carrier. Returns false when the
/// worker should stop (a stage error, or a send that was cancelled / lost its consumer).
fn drain_native(
    py: Python<'_>,
    native: &mut dyn NativeStage,
    out_txs: &HashMap<String, Sender<Item>>,
    state: &Arc<RunState>,
    clean: &mut bool,
) -> bool {
    loop {
        match native.poll(py) {
            Ok(None) => return true,
            Ok(Some(routed)) => {
                if !route_one(py, routed, out_txs, state) {
                    *clean = false;
                    return false;
                }
            }
            Err(e) => {
                record_pyerr(state, py, e);
                *clean = false;
                return false;
            }
        }
    }
}

/// `Stage.run(stream)` for a stage whose behavior is native: the SAME [`NativeStage`]
/// the flume worker drives, pulled by a Python iterator instead of pushed into flume channels.
///
/// This is why the stage contract is pull-based. A Python generator's consumer pulls, so a
/// push-sink stage could only be adapted here by buffering its whole per-carrier output (O(document)
/// for the explode) or by running it on a thread — and a thread would lose the caller's
/// `contextvars`, which is where the run's cancel token lives, silently breaking `is_cancelled()`.
/// Pulling in the CALLING thread keeps both properties, and keeps one implementation per stage.
#[pyclass]
pub(crate) struct NativeStageRun {
    /// `None` once the run has raised. Like a generator that raised, it is finished: dropping the
    /// stage releases what it owns (a concurrent map's workers and their per-thread native state)
    /// even while a caller or traceback still references this iterator.
    native: Option<Box<dyn NativeStage>>,
    input: Py<PyAny>,
    tagged_cls: Py<PyAny>,
    /// Set once the input is exhausted and `flush` has run — after which `poll` alone finishes it.
    flushed: bool,
}

#[pymethods]
impl NativeStageRun {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let result = self.next_item(py);
        if result.is_err() {
            self.native = None;
        }
        result
    }
}

impl NativeStageRun {
    fn next_item(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let Some(native) = self.native.as_mut() else {
            return Ok(None);
        };
        loop {
            if let Some((channel, value)) = native.poll(py)? {
                // A channel-routed carrier surfaces as the `Tagged` the Python drivers demux on, so
                // this iterator's items are exactly what the stage's Python `run()` used to yield.
                return match channel {
                    Some(chan) => Ok(Some(
                        self.tagged_cls.bind(py).call1((chan, value))?.unbind(),
                    )),
                    None => Ok(Some(value)),
                };
            }
            if self.flushed {
                return Ok(None);
            }
            match self.input.bind(py).call_method0("__next__") {
                Ok(item) => native.accept(py, &item)?,
                Err(e) if e.is_instance_of::<pyo3::exceptions::PyStopIteration>(py) => {
                    native.flush(py)?;
                    self.flushed = true;
                }
                Err(e) => return Err(e),
            }
        }
    }
}

/// Drive `stage`'s native implementation over `stream`. The stage must declare `__native_stage__`
/// and that name must resolve — a stage whose behavior lives in Rust has no Python fallback to
/// degrade to, so an unresolvable name is a loud error rather than silently different behavior.
#[pyfunction]
pub(crate) fn run_native_stage(
    py: Python<'_>,
    stage: &Bound<'_, PyAny>,
    stream: &Bound<'_, PyAny>,
) -> PyResult<NativeStageRun> {
    let stage_obj: Py<PyAny> = stage.clone().unbind();
    let native =
        resolve_native_stage(py, &stage_obj)?.ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
            "{}: no native stage implementation for __native_stage__={:?}. The stage's behavior \
             lives in Rust; there is no Python implementation to fall back to.",
            stage.get_type().name().map(|n| n.to_string()).unwrap_or_default(),
            stage.getattr("__native_stage__").ok().map(|v| v.to_string()),
        ))
        })?;
    Ok(NativeStageRun {
        native: Some(native),
        input: stream.try_iter()?.into_any().unbind(),
        tagged_cls: py
            .import(crate::python_bridge::pipeline::MODULE)?
            .getattr(crate::python_bridge::pipeline::TAGGED)?
            .unbind(),
        flushed: false,
    })
}

/// Send a carrier to its channel, returning false on cancellation. Unwired channels
/// are dropped.
///
/// Release the GIL while sending: a full channel blocks until a downstream Python
/// stage drains it, and that stage needs the GIL. Holding it here would deadlock.
fn route_one(
    py: Python<'_>,
    (channel, value): Routed,
    out_txs: &HashMap<String, Sender<Item>>,
    state: &Arc<RunState>,
) -> bool {
    let chan = channel.unwrap_or(DEFAULT_CHANNEL);
    match out_txs.get(chan) {
        Some(tx) => py.detach(|| send_cancelable(tx, Item::Unit(value), state)),
        None => true,
    }
}

/// Per-stage worker: dispatch native stages or drive stage.run(ChannelInput), routing output.
/// Clean completion sends downstream EOS. Sends remain cancellation-aware and may be skipped
/// when cancelled or disconnected.
fn stage_worker(plan: NodePlan, state: Arc<RunState>, tagged_cls: Py<PyAny>) {
    let NodePlan {
        stage,
        rx,
        out_txs,
        n_upstreams,
    } = plan;
    Python::attach(|py| {
        // Page-grain cancel: bind this thread's token so a stage polling `is_cancelled()` aborts
        // mid-item when the run is cancelled (LIMIT short-circuit / teardown).
        bind_worker_cancel_token(py, &state);

        // A stage whose behavior lives in Rust (`__native_stage__`) skips the Python generator
        // entirely — the runtime drives it item by item. See this module's `NativeStage` contract.
        match resolve_native_stage(py, &stage) {
            Ok(Some(native)) => {
                native_stage_worker(py, native, rx, &out_txs, &state, n_upstreams);
                return;
            }
            Ok(None) => {}
            Err(error) => {
                record_pyerr(&state, py, error);
                send_eos(py, &out_txs, &state);
                return;
            }
        }
        let input = match Py::new(
            py,
            ChannelInput {
                rx,
                eos_remaining: n_upstreams.max(1),
                state: state.clone(),
            },
        ) {
            Ok(o) => o,
            Err(e) => {
                record_pyerr(&state, py, e);
                send_eos(py, &out_txs, &state);
                return;
            }
        };
        // Preserve exceptions from calling run, a non-iterable return, or the generator
        // body unchanged, without stage-prefix wrapping.
        let out_obj = match stage.call_method1(py, "run", (input,)) {
            Ok(g) => g,
            Err(e) => {
                record_pyerr(&state, py, e);
                send_eos(py, &out_txs, &state);
                return;
            }
        };
        let out_iter = match out_obj.bind(py).try_iter() {
            Ok(it) => it,
            Err(e) => {
                record_pyerr(&state, py, e);
                send_eos(py, &out_txs, &state);
                return;
            }
        };
        let tagged = tagged_cls.bind(py);
        for next in out_iter {
            if state.is_cancelled() {
                break;
            }
            let item = match next {
                Ok(o) => o,
                Err(e) => {
                    record_pyerr(&state, py, e);
                    break;
                }
            };
            let (channel, value): (String, Py<PyAny>) = if item.is_instance(tagged).unwrap_or(false)
            {
                let chan = item
                    .getattr("channel")
                    .and_then(|c| c.extract::<String>())
                    .unwrap_or_else(|_| DEFAULT_CHANNEL.to_string());
                let val = item
                    .getattr("value")
                    .map(|v| v.unbind())
                    .unwrap_or_else(|_| py.None());
                (chan, val)
            } else {
                (DEFAULT_CHANNEL.to_string(), item.unbind())
            };
            // Output on an unwired channel is dropped.
            if let Some(tx) = out_txs.get(&channel) {
                if !py.detach(|| send_cancelable(tx, Item::Unit(value), &state)) {
                    break;
                }
            }
        }
        send_eos(py, &out_txs, &state);
    });
}

/// The output iterator returned to Python. Round-robin drains the leaf channels, yielding each item
/// until all leaves signal EOS; re-raises the first stashed live Python exception with its original type/arguments if one was recorded. Closing
/// it requests cancellation without waiting; process shutdown joins the registered workers.
#[pyclass]
pub(crate) struct PipelineRun {
    leaves: Vec<Receiver<Item>>,
    active: Vec<bool>,
    state: Arc<RunState>,
    admission: Option<Arc<AdmissionCredit>>,
    /// Preserve Event-shaped producer cancellation in addition to native SQL query tokens.
    cancel_check: Option<Py<PyAny>>,
}

impl PipelineRun {
    /// Cancellation stays nonblocking for LIMIT, signals and GC. Worker handles remain in the
    /// process registry so interpreter shutdown can join them at a safe attached entry point.
    fn teardown(&mut self) {
        self.state.stop();
        // A caller may retain a closed iterator. Discard its unconsumed output ownership now,
        // not at eventual GC; executing producers still own their channels and admission lease.
        self.leaves.clear();
        self.active.clear();
        self.admission.take();
    }
}

#[pymethods]
impl PipelineRun {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        loop {
            if let Some(check) = &self.cancel_check {
                match check
                    .bind(py)
                    .call0()
                    .and_then(|value| value.extract::<bool>())
                {
                    Ok(true) => self.teardown(),
                    Ok(false) => {}
                    Err(error) => {
                        self.teardown();
                        return Err(error);
                    }
                }
            }
            if self.state.is_cancelled() {
                if let Some(err) = self.state.take_error() {
                    self.teardown();
                    return Err(raise_stashed(py, err));
                }
                self.teardown();
                return Ok(None);
            }
            if !self.active.iter().any(|&a| a) {
                // A leaf may finish or fail without consuming the entire source. Retire the
                // feeder as well, including a feeder waiting for source-admission capacity.
                self.teardown();
                if let Some(err) = self.state.take_error() {
                    return Err(raise_stashed(py, err));
                }
                return Ok(None);
            }
            let mut progressed = false;
            for i in 0..self.leaves.len() {
                if !self.active[i] {
                    continue;
                }
                match py.detach(|| self.leaves[i].recv_timeout(CANCEL_POLL)) {
                    Ok(Item::Eos) => {
                        self.active[i] = false;
                        progressed = true;
                    }
                    Ok(Item::Unit(u)) => return Ok(Some(u)),
                    Err(_) => {
                        // Check Python signals on each timed-out leaf wait. Reattaching after detach
                        // does not run handlers, and a document-grain reducer can otherwise delay SIGINT
                        // for the whole parse. Checking per timeout bounds latency independently of leaf count.
                        if let Err(error) = py.check_signals() {
                            if let Some(token) = &self.state.query_cancel {
                                token.cancel_with_pyerr(py, &error);
                            }
                            self.teardown();
                            return Err(error);
                        }
                    }
                }
            }
            // Surface a stage error promptly even if leaves haven't all EOS'd.
            if !progressed {
                if let Some(err) = self.state.take_error() {
                    self.teardown();
                    return Err(raise_stashed(py, err));
                }
            }
        }
    }

    /// Cooperative close (the consumer's LIMIT / disconnect): request cancellation without waiting.
    fn close(&mut self) {
        self.teardown();
    }
}

impl Drop for PipelineRun {
    fn drop(&mut self) {
        // Cancel only — no join, no GIL work. Safe on- or off-GIL (a `del` vs a GC sweep),
        // so this respects the off-GIL-finalization rule: the only
        // Python touched at Drop is the deferred decref of any buffered `Item` handles, which PyO3's
        // release pool handles.
        self.teardown();
    }
}

/// Extract `type(stage).input_capacity` (the per-Stage bounded-queue size), defaulting to 100.
fn capacity_of(stage: &Bound<'_, PyAny>) -> usize {
    stage
        .get_type()
        .getattr("input_capacity")
        .and_then(|c| c.extract::<usize>())
        .unwrap_or(DEFAULT_CAPACITY)
}

/// Run a Python `Pipeline` over `source` on the Rust flume runtime. Returns a lazy iterator over the
/// leaf outputs. `pipeline.nodes` is `{name: DagNode(stage, after, channel)}`; `pipeline.edges` is
/// `[(src, dst, channel)]`.
#[pyfunction]
#[pyo3(signature = (pipeline, source, *, admission=None))]
pub(crate) fn run_pipeline(
    py: Python<'_>,
    pipeline: &Bound<'_, PyAny>,
    source: &Bound<'_, PyAny>,
    admission: Option<&PipelinePermit>,
) -> PyResult<PipelineRun> {
    if !owns_python_workers() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "pipeline runtime was inherited across fork; use multiprocessing with spawn",
        ));
    }
    let tagged_cls: Py<PyAny> = py
        .import(crate::python_bridge::pipeline::MODULE)?
        .getattr(crate::python_bridge::pipeline::TAGGED)?
        .unbind();

    let nodes = pipeline.getattr("nodes")?;
    let edges = pipeline.getattr("edges")?;
    let names: Vec<String> = nodes
        .call_method0("keys")?
        .try_iter()?
        .map(|k| k?.extract::<String>())
        .collect::<PyResult<_>>()?;

    let mut edge_list: Vec<(String, String, String)> = Vec::new();
    for e in edges.try_iter()? {
        let e = e?;
        edge_list.push((
            e.get_item(0)?.extract()?,
            e.get_item(1)?.extract()?,
            e.get_item(2)?.extract()?,
        ));
    }

    // One input channel per node; senders to it are shared with upstream nodes' outputs.
    let mut input_tx: HashMap<String, Sender<Item>> = HashMap::new();
    let mut input_rx: HashMap<String, Receiver<Item>> = HashMap::new();
    let mut n_upstreams: HashMap<String, usize> =
        names.iter().map(|n| (n.clone(), 0usize)).collect();
    let mut n_downstreams: HashMap<String, usize> =
        names.iter().map(|n| (n.clone(), 0usize)).collect();
    for name in &names {
        let node = nodes.get_item(name)?;
        let stage = node.getattr("stage")?;
        let (tx, rx) = bounded(capacity_of(&stage));
        input_tx.insert(name.clone(), tx);
        input_rx.insert(name.clone(), rx);
    }
    for (src, dst, _) in &edge_list {
        *n_upstreams.get_mut(dst).unwrap() += 1;
        *n_downstreams.get_mut(src).unwrap() += 1;
    }

    // Per-node outputs: channel -> the downstream node's input sender. Reject a second subscriber on
    // one (src, channel) — it would silently starve a node.
    let mut out_txs: HashMap<String, HashMap<String, Sender<Item>>> =
        names.iter().map(|n| (n.clone(), HashMap::new())).collect();
    for (src, dst, channel) in &edge_list {
        let m = out_txs.get_mut(src).unwrap();
        if m.contains_key(channel) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "node {src:?} has more than one subscriber on channel {channel:?}; the flume runtime \
                 wires exactly one consumer per (node, channel)."
            )));
        }
        m.insert(channel.clone(), input_tx.get(dst).unwrap().clone());
    }

    // Leaf sinks: a channel the drain reads from, wired as each leaf's DEFAULT output.
    let mut leaves: Vec<Receiver<Item>> = Vec::new();
    for name in &names {
        if n_downstreams[name] == 0 {
            let (tx, rx) = bounded(DEFAULT_CAPACITY);
            out_txs
                .get_mut(name)
                .unwrap()
                .insert(DEFAULT_CHANNEL.to_string(), tx);
            leaves.push(rx);
        }
    }

    let inherited = py
        .import(crate::python_bridge::cancel::MODULE)?
        .call_method0(crate::python_bridge::cancel::CURRENT_CANCEL_TOKEN)?;
    let inherited_query = inherited
        .cast::<crate::query_cancel::QueryCancelToken>()
        .ok()
        .map(|token| token.borrow().cancellation());
    let query_cancel = crate::query_cancel::current().or(inherited_query.clone());
    let inherited_signal = crate::source_stop::native_signal(&inherited);
    let admission = admission.map(PipelinePermit::retain).transpose()?;
    let cancel_check = crate::source_stop::foreign_check(&inherited)?;
    let state = Arc::new(RunState {
        stop_signal: inherited_signal
            .or_else(|| query_cancel.as_ref().map(|query| query.stop_signal()))
            .map_or_else(tokio_util::sync::CancellationToken::new, |parent| {
                parent.child_token()
            }),
        query_cancel,
        first_error: Mutex::new(None),
        admission: admission.as_ref().map_or_else(Weak::new, Arc::downgrade),
    });

    for name in &names {
        let node = nodes.get_item(name)?;
        let stage: Py<PyAny> = node.getattr("stage")?.unbind();
        let plan = NodePlan {
            stage,
            rx: input_rx.remove(name).unwrap(),
            out_txs: out_txs.remove(name).unwrap(),
            n_upstreams: n_upstreams[name],
        };
        let st = state.clone();
        let tg = tagged_cls.clone_ref(py);
        spawn_python_worker(std::thread::Builder::new(), Some(&state), None, move || {
            stage_worker(plan, st, tg);
        })?;
    }

    // Feeder: broadcast each source item to every entry node, then EOS. Runs on its own thread,
    // driving the Python source iterator under the GIL. Keyed by node name so `send_eos` (which takes
    // a `channel -> Sender` map) can post the feeder's EOS the same cancel-aware way stages do.
    let entry_map: HashMap<String, Sender<Item>> = names
        .iter()
        .filter(|n| n_upstreams[*n] == 0)
        .map(|n| (n.clone(), input_tx[n].clone()))
        .collect();
    let source_obj: Py<PyAny> = source.clone().unbind();
    let feed_state = state.clone();
    spawn_python_worker(std::thread::Builder::new(), Some(&state), None, move || {
        Python::attach(|py| {
            bind_worker_cancel_token(py, &feed_state);
            let mut it = match source_obj.bind(py).try_iter() {
                Ok(it) => it,
                Err(e) => {
                    record_pyerr(&feed_state, py, e);
                    send_eos(py, &entry_map, &feed_state);
                    return;
                }
            };
            let mut source_close =
                crate::python_bridge::DeferredPy::close_if_present(it.clone().into_any().unbind());
            loop {
                if feed_state.is_cancelled() {
                    break;
                }
                let Some(item) = it.next() else { break };
                let item = match item {
                    Ok(o) => o.unbind(),
                    Err(e) => {
                        record_pyerr(&feed_state, py, e);
                        break;
                    }
                };
                if feed_state.is_cancelled() {
                    break;
                }
                for tx in entry_map.values() {
                    let h = Item::Unit(item.clone_ref(py));
                    if !py.detach(|| send_cancelable(tx, h, &feed_state)) {
                        break;
                    }
                }
            }
            // We are in the ordinary attached worker entry point, after the last input poll.
            // Explicit close also retires a listing retained by a caller or traceback. A blocked
            // input owns the worker/permit until it returns; neither Drop nor the drain joins it.
            if let Err(error) = source_close.finalize(py) {
                record_pyerr(&feed_state, py, error);
            }
            send_eos(py, &entry_map, &feed_state);
        });
    })?;

    let active = vec![true; leaves.len()];
    Ok(PipelineRun {
        leaves,
        active,
        state,
        admission,
        cancel_check,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PyValueError;

    #[test]
    fn selected_disconnect_preserves_queued_final_result() {
        let (tx, rx) = flume::bounded(1);
        tx.send(42).unwrap();
        drop(tx);
        assert_eq!(
            selected_receive_result(&rx, Err(flume::RecvError::Disconnected)),
            Ok(42)
        );
        assert!(selected_receive_result(&rx, Err(flume::RecvError::Disconnected)).is_err());
    }

    #[test]
    fn selected_success_does_not_consume_another_result() {
        let (tx, rx) = flume::bounded(1);
        tx.send(43).unwrap();
        assert_eq!(selected_receive_result(&rx, Ok(42)), Ok(42));
        assert_eq!(rx.try_recv(), Ok(43));
    }

    fn record_thread(job: (u32, Arc<Mutex<Vec<std::thread::ThreadId>>>)) -> u32 {
        job.1.lock().unwrap().push(std::thread::current().id());
        job.0 * 2
    }

    #[test]
    fn map_workers_reuse_threads_within_the_window() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut workers =
            MapWorkers::new(2, None, "test-map-reuse".to_string(), record_thread, drop);
        let mut in_flight = std::collections::VecDeque::new();
        for value in 0..20u32 {
            if in_flight.len() == 2 {
                let index: usize = in_flight.pop_front().unwrap();
                workers.results(index).recv().unwrap();
                workers.release(index);
            }
            in_flight.push_back(workers.dispatch((value, seen.clone())).unwrap());
        }
        for index in in_flight {
            workers.results(index).recv().unwrap();
        }
        assert_eq!(
            workers.workers.iter().flatten().count(),
            2,
            "the set grew past its window"
        );
        let distinct: std::collections::HashSet<_> = seen.lock().unwrap().iter().copied().collect();
        assert_eq!(seen.lock().unwrap().len(), 20);
        assert_eq!(
            distinct.len(),
            2,
            "every call should run on one of two reused threads"
        );
    }

    #[test]
    fn calls_past_the_persistent_limit_run_on_one_shot_threads() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut workers = MapWorkers::new(
            3,
            Some(SlotPool::new(1)),
            "test-map-capped".to_string(),
            record_thread,
            drop,
        );
        for round in 0..10u32 {
            let indices: Vec<usize> = (0..3)
                .map(|offset| {
                    workers
                        .dispatch((round * 3 + offset, seen.clone()))
                        .unwrap()
                })
                .collect();
            for index in indices {
                workers.results(index).recv().unwrap();
                workers.release(index);
            }
            assert_eq!(
                workers.idle.len(),
                1,
                "only the long-lived worker is reusable"
            );
            assert!(workers.workers.iter().flatten().count() <= 1);
        }
        let seen = seen.lock().unwrap();
        let mut counts = std::collections::HashMap::new();
        for id in seen.iter() {
            *counts.entry(*id).or_insert(0) += 1;
        }
        // The long-lived worker took one call per round; every other call had its own thread.
        assert_eq!(counts.values().copied().max(), Some(10));
        assert_eq!(counts.len(), 1 + 20);
    }

    #[test]
    fn runs_sharing_slots_never_retain_more_workers_than_the_budget() {
        let slots = SlotPool::new(3);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut runs: Vec<_> = (0..4)
            .map(|_| {
                MapWorkers::new(
                    2,
                    Some(slots.clone()),
                    "test-map-shared".to_string(),
                    record_thread,
                    drop,
                )
            })
            .collect();
        for round in 0..5u32 {
            for workers in &mut runs {
                let indices: Vec<usize> = (0..2)
                    .map(|offset| {
                        workers
                            .dispatch((round * 2 + offset, seen.clone()))
                            .unwrap()
                    })
                    .collect();
                for index in indices {
                    workers.results(index).recv().unwrap();
                    workers.release(index);
                }
            }
            let retained: usize = runs.iter().map(|workers| workers.idle.len()).sum();
            assert_eq!(
                retained, 3,
                "four runs of two share three long-lived workers"
            );
            assert_eq!(slots.available(), 0);
        }
        // Retiring returns every slot once each long-lived thread has left.
        for workers in &mut runs {
            workers.retire();
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while slots.available() < 3 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(slots.available(), 3);
    }

    #[test]
    fn a_retired_worker_keeps_its_slot_until_its_call_ends() {
        fn hold(job: (flume::Sender<()>, flume::Receiver<()>)) {
            let _ = job.1.recv();
            drop(job.0);
        }
        let slots = SlotPool::new(1);
        let (finished_tx, finished) = flume::bounded::<()>(0);
        let (release, gate) = flume::bounded::<()>(0);
        let mut workers = MapWorkers::new(
            1,
            Some(slots.clone()),
            "test-map-slot-held".to_string(),
            hold,
            drop,
        );
        workers.dispatch((finished_tx, gate)).unwrap();
        assert_eq!(slots.available(), 0);
        workers.retire();
        // The call (and its per-thread state) is still alive, so the slot is still taken.
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(slots.available(), 0);
        drop(release);
        assert_eq!(
            finished.recv_timeout(std::time::Duration::from_secs(5)),
            Err(flume::RecvTimeoutError::Disconnected)
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while slots.available() < 1 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(slots.available(), 1);
    }

    #[test]
    fn map_workers_retire_when_the_stage_drops() {
        let (finished_tx, finished) = flume::bounded::<()>(0);
        fn hold(job: (flume::Sender<()>, flume::Receiver<()>)) {
            let _ = job.1.recv();
            drop(job.0);
        }
        let (release, gate) = flume::bounded::<()>(0);
        let mut workers = MapWorkers::new(1, None, "test-map-retire".to_string(), hold, drop);
        workers.dispatch((finished_tx, gate)).unwrap();
        // Dropping the set while a call runs returns at once and leaves the call running.
        let before = std::time::Instant::now();
        drop(workers);
        assert!(before.elapsed() < std::time::Duration::from_secs(1));
        assert!(finished.try_recv().is_err());
        drop(release);
        // The orphaned call still runs to completion and releases what its job owns.
        assert_eq!(
            finished.recv_timeout(std::time::Duration::from_secs(5)),
            Err(flume::RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn a_dead_map_worker_disconnects_its_result_instead_of_stranding_it() {
        fn explode(_: ()) -> u32 {
            panic!("test worker failure");
        }
        let mut workers = MapWorkers::new(1, None, "test-map-panic".to_string(), explode, drop);
        let index = workers.dispatch(()).unwrap();
        assert_eq!(
            workers
                .results(index)
                .recv_timeout(std::time::Duration::from_secs(5)),
            Err(flume::RecvTimeoutError::Disconnected)
        );
        // The dead worker is not reused and the window does not widen to replace it.
        assert!(workers.dispatch(()).is_err());
    }

    #[test]
    fn activity_exit_closes_admission_and_waits_for_owned_work() {
        let cancellation = Arc::new(crate::query_cancel::QueryCancellation::new(false));
        let activity = Arc::new(PythonActivity {
            state: Mutex::default(),
            retired: Condvar::new(),
            cancellation: Some(cancellation.clone()),
        });
        let permit = activity.enter().unwrap();
        activity.close();
        assert!(cancellation.is_cancelled());
        assert!(activity.enter().is_err());
        let (retired, observed) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            activity.wait();
            retired.send(()).unwrap();
        });
        assert!(observed.try_recv().is_err());
        drop(permit);
        observed
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        waiter.join().unwrap();
    }

    #[test]
    fn activity_permit_retires_on_panic_and_abandoned_queued_work() {
        let activity = Arc::new(PythonActivity {
            state: Mutex::default(),
            retired: Condvar::new(),
            cancellation: None,
        });
        let queued = activity.enter().unwrap();
        let running = activity.enter().unwrap();
        let worker = std::thread::spawn(move || {
            let _permit = running;
            panic!("test worker failure");
        });
        assert!(worker.join().is_err());
        assert_eq!(activity.state.lock().unwrap().active, 1);
        drop(queued);
        activity.close();
        activity.wait();
        assert_eq!(activity.state.lock().unwrap().active, 0);
    }

    #[test]
    fn a_stashed_stage_error_wins_over_concurrent_cancellation() {
        Python::initialize();
        Python::attach(|py| {
            let error = PyValueError::new_err("stage failed")
                .into_value(py)
                .into_any();
            let state = Arc::new(RunState {
                stop_signal: {
                    let signal = tokio_util::sync::CancellationToken::new();
                    signal.cancel();
                    signal
                },
                query_cancel: None,
                first_error: Mutex::new(Some(error)),
                admission: Weak::new(),
            });
            let mut run = PipelineRun {
                leaves: Vec::new(),
                active: Vec::new(),
                state,
                admission: None,
                cancel_check: None,
            };
            let raised = run.__next__(py).unwrap_err();
            assert!(raised.is_instance_of::<PyValueError>(py));
        });
    }
}
