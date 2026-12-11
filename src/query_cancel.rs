//! One query-scoped cancellation, terminal-failure and resource-retirement authority.
//!
//! The session owns the token and the blocking Python bridge installs it only while polling that
//! query. Native/Python producer runtimes inherit the same token, so `Engine.interrupt()`, a Python
//! signal, an Arrow consumer close, and a remote transport disconnect all converge on ordinary
//! stream teardown rather than maintaining backend-specific cancellation registries. Terminal AI
//! failures use the same independent wakeup without being reclassified as user cancellation.

use std::cell::RefCell;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use datafusion::common::config::{ConfigEntry, ConfigExtension, ConfigOptions, ExtensionOptions};
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::execution::TaskContext;
use pyo3::exceptions::PyKeyboardInterrupt;
use pyo3::prelude::*;
#[cfg(any(feature = "audio", test))]
use pyo3::types::PyAny;
use tokio_util::sync::CancellationToken;

pub(crate) const INTERRUPTED_MARKER: &str = "CHOWDER_QUERY_INTERRUPTED";
pub(crate) const CANCELLED_MARKER: &str = "CHOWDER_QUERY_CANCELLED";
pub(crate) const POLL_INTERVAL: Duration = Duration::from_millis(50);
pub(crate) const POLL_SECONDS: f64 = 0.05;

const CAUSE_UNSET: u8 = 0;
const CAUSE_KEYBOARD: u8 = 1;
const CAUSE_PROGRAMMATIC: u8 = 2;
const CAUSE_PYTHON_ERROR: u8 = 3;
const CAUSE_EXECUTION_ERROR: u8 = 4;
static NEXT_EXECUTION_ID: AtomicU64 = AtomicU64::new(1);

/// Query-owned native resources must be revocable independently of a blocked
/// operator stack. Closing admission is synchronous; retirement acknowledges
/// that all already-admitted uses have relinquished their resource guards.
pub(crate) trait ExecutionResource: Send + Sync {
    fn stop(&self);
    fn retired(&self) -> CancellationToken;
}

#[derive(Clone)]
struct RegisteredResource {
    resource: Weak<dyn ExecutionResource>,
    retired: CancellationToken,
}

struct ExecutionTask {
    abort: tokio::task::AbortHandle,
    retired: CancellationToken,
}

impl ExecutionResource for ExecutionTask {
    fn stop(&self) {
        self.abort.abort();
    }

    fn retired(&self) -> CancellationToken {
        self.retired.clone()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PythonCancellation {
    Keyboard,
    Programmatic,
}

impl PythonCancellation {
    pub(crate) fn code(self) -> u8 {
        match self {
            Self::Keyboard => CAUSE_KEYBOARD,
            Self::Programmatic => CAUSE_PROGRAMMATIC,
        }
    }

    pub(crate) fn from_code(code: u8) -> Option<Self> {
        match code {
            CAUSE_KEYBOARD => Some(Self::Keyboard),
            CAUSE_PROGRAMMATIC => Some(Self::Programmatic),
            _ => None,
        }
    }

    pub(crate) fn marker(self) -> &'static str {
        match self {
            Self::Keyboard => INTERRUPTED_MARKER,
            Self::Programmatic => CANCELLED_MARKER,
        }
    }

    pub(crate) fn from_pyerr(py: Python<'_>, error: &PyErr) -> Option<Self> {
        if error.is_instance_of::<PyKeyboardInterrupt>(py) {
            Some(Self::Keyboard)
        } else if error.is_instance_of::<crate::session::QueryCancelledError>(py) {
            Some(Self::Programmatic)
        } else {
            None
        }
    }

    pub(crate) fn into_pyerr(self) -> PyErr {
        match self {
            Self::Keyboard => PyKeyboardInterrupt::new_err(()),
            Self::Programmatic => crate::session::QueryCancelledError::new_err("query cancelled"),
        }
    }

    /// Interpret a textual marker only after the owning token says the query was cancelled. The
    /// gate is load-bearing: ordinary user data and error diagnostics are allowed to contain these
    /// strings without being reclassified as cancellation.
    pub(crate) fn from_cancelled_message(
        message: &str,
        cancellation: &QueryCancellation,
    ) -> Option<Self> {
        if !cancellation.is_cancelled() {
            return None;
        }
        if message.contains(INTERRUPTED_MARKER) {
            Some(Self::Keyboard)
        } else if message.contains(CANCELLED_MARKER) {
            Some(Self::Programmatic)
        } else {
            None
        }
    }
}

/// Poll Python's pending signal plus an optional Event-shaped cooperative callback. This is used
/// only at native backend safe points (currently whisper.cpp's abort callback and the synchronous
/// Flight transcription bridge), never in vectorized hot loops.
#[cfg(any(feature = "audio", test))]
pub(crate) fn poll_python(
    cancel_check: Option<&Py<PyAny>>,
) -> PyResult<Option<PythonCancellation>> {
    Python::attach(|py| {
        py.check_signals()?;
        let Some(check) = cancel_check else {
            return Ok(None);
        };
        Ok(check
            .bind(py)
            .call0()?
            .extract::<bool>()?
            .then_some(PythonCancellation::Programmatic))
    })
}

/// Recover the native cancellation authority from either a `_QueryCancelToken` or its bound
/// `is_set` method. Production whisper calls use the latter shape; resolving it once before native
/// compute lets the ggml abort callback poll an atomic without acquiring the GIL.
#[cfg(any(feature = "audio", test))]
pub(crate) fn token_from_python_check(
    cancel_check: Option<&Py<PyAny>>,
) -> Option<Arc<QueryCancellation>> {
    Python::attach(|py| {
        let check = cancel_check?.bind(py);
        if let Ok(token) = check.cast::<QueryCancelToken>() {
            return Some(token.borrow().cancellation());
        }
        check
            .getattr("__self__")
            .ok()?
            .cast::<QueryCancelToken>()
            .ok()
            .map(|token| token.borrow().cancellation())
    })
}

pub(crate) struct QueryCancellation {
    pub(crate) stores: crate::source_stores::ExecutionStores,
    /// Stable identity for this whole execution, from Python preflight through the final stream
    /// poll. Active-query registration ids are deliberately unsuitable: a dormant reader
    /// unregisters after planning and registers again on first pull, while progress must retain one
    /// identity across that boundary.
    execution_id: u64,
    pub(crate) discovery: crate::session::TabularDiscovery,
    /// Per-execution AI counters. Keeping them beside (not conceptually inside) cancellation lets
    /// both scheduler-safe carriers share one lifecycle without using session-global baselines.
    progress: Arc<crate::udf_progress::UdfProgress>,
    /// Native safe points include whisper.cpp's abort callback, which ggml may invoke from several
    /// compute workers. Keep their high-frequency read lock-free; `signal` is only the async wakeup.
    cancelled: AtomicBool,
    signal: CancellationToken,
    cause: AtomicU8,
    /// A custom Python signal-handler exception has no native cancellation enum. Keep the first
    /// one on the query token so a synchronous DataFusion bridge can return a textual marker while
    /// the owning Python boundary still restores the original exception object and type.
    python_error: Mutex<Option<PyErr>>,
    execution_error: Mutex<Option<crate::flight::remote_status::TerminalError>>,
    resources: Mutex<Vec<RegisteredResource>>,
    /// The AI leases this execution will need, opened together once it opens its first lease
    /// and closed (untaken leases released) when it stops. See `crate::flight::lease_group`.
    ai_leases: crate::flight::lease_group::AiLeaseGroup,
    /// This execution's GPU reservation, recorded from its physical plan before it runs (see
    /// `crate::flight::reservation`). Unset for a local execution or one without GPU stages.
    reservation: std::sync::OnceLock<Arc<crate::flight::reservation::Reservation>>,
    /// The execution's one media lease outside a GPU reservation, ended when it stops.
    media_lease: crate::flight::data_lease::QueryMediaLease,
}

impl Default for QueryCancellation {
    fn default() -> Self {
        Self::new(true)
    }
}

impl QueryCancellation {
    pub(crate) fn new(progress_enabled: bool) -> Self {
        let signal = CancellationToken::new();
        Self {
            discovery: Default::default(),
            stores: Default::default(),
            execution_id: NEXT_EXECUTION_ID.fetch_add(1, Ordering::Relaxed),
            progress: Arc::new(crate::udf_progress::UdfProgress::new(progress_enabled)),
            cancelled: AtomicBool::default(),
            cause: AtomicU8::default(),
            python_error: Mutex::default(),
            execution_error: Mutex::default(),
            resources: Mutex::default(),
            ai_leases: crate::flight::lease_group::LeaseGroup::new(&signal),
            reservation: std::sync::OnceLock::new(),
            media_lease: Default::default(),
            signal,
        }
    }
    pub(crate) fn execution_id(&self) -> u64 {
        self.execution_id
    }

    pub(crate) fn progress(&self) -> Arc<crate::udf_progress::UdfProgress> {
        self.progress.clone()
    }

    pub(crate) fn ai_leases(&self) -> &crate::flight::lease_group::AiLeaseGroup {
        &self.ai_leases
    }

    /// This execution is opening a lease: reserve its GPU stages (which, on a server without
    /// reservations, opens its registered AI leases), or open those leases directly, once.
    pub(crate) fn trigger_leases(&self) {
        match self.reservation.get() {
            Some(reservation) => reservation.trigger_leases(),
            None => self.ai_leases.trigger(),
        }
    }

    /// Record this execution's GPU reservation; the first one recorded is kept.
    pub(crate) fn record_reservation(
        &self,
        reservation: Arc<crate::flight::reservation::Reservation>,
    ) {
        if self.reservation.set(reservation).is_err() {
            return;
        }
        // Recorded after the execution already stopped: end it at once.
        if self.is_cancelled() || self.ai_leases.is_closed() {
            self.close_reservation();
        }
    }

    /// This execution's GPU reservation, if it has one.
    pub(crate) fn reservation(&self) -> Option<Arc<crate::flight::reservation::Reservation>> {
        self.reservation.get().cloned()
    }

    /// The execution's media lease outside a GPU reservation (see `crate::flight::data_lease`).
    pub(crate) fn media_lease(&self) -> &crate::flight::data_lease::QueryMediaLease {
        &self.media_lease
    }

    fn close_reservation(&self) {
        if let Some(reservation) = self.reservation.get() {
            reservation.close();
        }
        self.media_lease.close();
    }

    /// The execution's results are exhausted: release its early AI leases no stream took,
    /// abandon opens in flight and end its GPU reservation (and every lease under it), without
    /// cancelling it or claiming any outcome.
    pub(crate) fn close_leases(&self) {
        self.ai_leases.close();
        self.close_reservation();
    }

    pub(crate) fn progress_enabled(&self) -> bool {
        self.progress.is_enabled()
    }

    pub(crate) fn cancel(&self) {
        self.cancel_with(PythonCancellation::Programmatic);
    }

    /// Terminal execution failure shares the first-cause arbitration and wakeup
    /// with cancellation, but remains SQLExecutionError at the public boundary.
    pub(crate) fn fail(&self, message: String) {
        self.fail_with(crate::flight::remote_status::TerminalError::message(
            message,
        ));
    }

    /// [`Self::fail`] keeping a remote refusal's structure for the public error.
    pub(crate) fn fail_with(&self, error: crate::flight::remote_status::TerminalError) {
        if self
            .cause
            .compare_exchange(
                CAUSE_UNSET,
                CAUSE_EXECUTION_ERROR,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return;
        }
        *self
            .execution_error
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(error);
        self.publish();
    }

    pub(crate) fn register_resource(&self, resource: Arc<dyn ExecutionResource>) {
        {
            let mut resources = self.resources.lock().unwrap_or_else(|e| e.into_inner());
            resources.retain(|entry| !entry.retired.is_cancelled());
            resources.push(RegisteredResource {
                resource: Arc::downgrade(&resource),
                retired: resource.retired(),
            });
        }
        // Registration racing publication is closed by one side or both. No
        // callback runs under the registry lock, and stop is idempotent.
        if self.is_cancelled() {
            resource.stop();
        }
    }

    pub(crate) async fn quiesce(&self) {
        if !self.is_cancelled() {
            return;
        }
        loop {
            // Keep acknowledgements in the registry until retired. Concurrent
            // drains (or a dropped drain future) must not steal another caller's
            // proof that resource destruction has completed.
            let resources = {
                let mut resources = self.resources.lock().unwrap_or_else(|e| e.into_inner());
                resources.retain(|entry| !entry.retired.is_cancelled());
                resources.clone()
            };
            if resources.is_empty() {
                return;
            }
            for entry in &resources {
                if let Some(resource) = entry.resource.upgrade() {
                    resource.stop();
                }
            }
            futures::future::join_all(resources.iter().map(|entry| entry.retired.cancelled()))
                .await;
        }
    }

    pub(crate) fn register_task<T>(
        &self,
        task: &tokio::task::JoinHandle<T>,
        retired: CancellationToken,
    ) -> Arc<dyn ExecutionResource> {
        let resource: Arc<dyn ExecutionResource> = Arc::new(ExecutionTask {
            abort: task.abort_handle(),
            retired,
        });
        self.register_resource(resource.clone());
        resource
    }

    pub(crate) fn execution_error(&self) -> datafusion::common::DataFusionError {
        let message = self
            .execution_error
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match message.as_ref() {
            Some(error) => error.to_datafusion(),
            None => exec_datafusion_err!("{CANCELLED_MARKER}"),
        }
    }

    pub(crate) fn cancel_with(&self, cause: PythonCancellation) {
        if self
            .cause
            .compare_exchange(
                CAUSE_UNSET,
                cause.code(),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return;
        }
        self.publish();
    }

    pub(crate) fn cancel_with_pyerr(&self, py: Python<'_>, error: &PyErr) {
        if let Some(cause) = PythonCancellation::from_pyerr(py, error) {
            self.cancel_with(cause);
            return;
        }
        // Claim the first cause before storing an arbitrary Python exception, but publish
        // `cancelled` only after the payload is present. Losing racers do not publish on behalf of
        // the winner, so readers can never observe a half-initialized outcome.
        if self
            .cause
            .compare_exchange(
                CAUSE_UNSET,
                CAUSE_PYTHON_ERROR,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return;
        }
        *self
            .python_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(error.clone_ref(py));
        self.publish();
    }

    fn publish(&self) {
        // Publish the fully initialized cause/payload before either synchronous pollers or async
        // waiters can observe cancellation. Only the first-cause winner reaches this method.
        self.cancelled.store(true, Ordering::Release);
        let resources: Vec<_> = self
            .resources
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter_map(|entry| entry.resource.upgrade())
            .collect();
        for resource in resources {
            resource.stop();
        }
        self.signal.cancel();
        // The execution has stopped: early AI leases no stream took are released now, and its
        // reservation ends with every lease under it.
        self.ai_leases.close();
        self.close_reservation();
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub(crate) fn cause(&self) -> Option<PythonCancellation> {
        PythonCancellation::from_code(self.cause.load(Ordering::Acquire))
    }

    /// The enum cause whenever the token is cancelled, mapping a preserved custom Python
    /// exception (`CAUSE_PYTHON_ERROR`, which has no enum arm) to the generic programmatic
    /// cause. Native safe points MUST gate on this — never on `cause()`, whose `None` for a
    /// stored `PyErr` would make those cancellations invisible — while the owning Python
    /// boundary restores the original exception object via `take_pyerr`.
    #[cfg(any(feature = "audio", test))]
    pub(crate) fn cancelled_cause(&self) -> Option<PythonCancellation> {
        self.is_cancelled()
            .then(|| self.cause().unwrap_or(PythonCancellation::Programmatic))
    }

    pub(crate) fn take_pyerr(&self) -> PyErr {
        // Clone out first: building the Python error takes the GIL, never under this lock.
        let failure = self
            .execution_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(message) = failure {
            return match &message.remote {
                Some(remote) => crate::session::remote_status_pyerr(
                    crate::session::SqlErrorPhase::Execution,
                    remote,
                    message.message.clone(),
                ),
                None => crate::session::SQLExecutionError::new_err(message.message.clone()),
            };
        }
        if let Some(error) = self
            .python_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            return error;
        }
        self.cause()
            .unwrap_or(PythonCancellation::Programmatic)
            .into_pyerr()
    }

    /// A losing cancellation request must wait for the winning cause's payload and resource stop
    /// publication before consuming its error, rather than treating an unfinished claim as cancel.
    pub(crate) async fn published_pyerr(&self) -> PyErr {
        self.cancelled().await;
        self.take_pyerr()
    }

    pub(crate) async fn cancelled(&self) {
        self.signal.cancelled().await;
    }

    pub(crate) fn stop_signal(&self) -> CancellationToken {
        self.signal.clone()
    }
}

/// The textual cancellation marker used to cross a DataFusion error boundary. Custom Python
/// exceptions have no enum cause, so they deliberately use the generic cancellation marker; the
/// owning Python boundary restores the exception object from the token.
pub(crate) fn marker_for_cancelled(cancellation: Option<&Arc<QueryCancellation>>) -> &'static str {
    cancellation
        .filter(|token| token.is_cancelled())
        .and_then(|token| token.cause())
        .map(PythonCancellation::marker)
        .unwrap_or(CANCELLED_MARKER)
}

/// The query token's scheduler-safe carrier. `ScalarFunctionArgs` exposes the per-query
/// `ConfigOptions`, while scans receive the same token through `TaskContext`; both are populated
/// from one `SessionConfig`. Cloning deliberately shares the token because it is execution state,
/// not a user-mutable configuration value.
#[derive(Clone)]
pub(crate) struct QueryCancellationConfig(pub(crate) Arc<QueryCancellation>);

impl fmt::Debug for QueryCancellationConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QueryCancellationConfig")
            .field("cancelled", &self.0.is_cancelled())
            .finish()
    }
}

impl ConfigExtension for QueryCancellationConfig {
    const PREFIX: &'static str = "chowder_query_cancellation";
}

impl ExtensionOptions for QueryCancellationConfig {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn cloned(&self) -> Box<dyn ExtensionOptions> {
        Box::new(self.clone())
    }

    fn set(&mut self, key: &str, _value: &str) -> DFResult<()> {
        Err(exec_datafusion_err!(
            "query cancellation is internal execution state, not a configurable option: {key}"
        ))
    }

    fn entries(&self) -> Vec<ConfigEntry> {
        Vec::new()
    }
}

pub(crate) fn install_in_config(options: &mut ConfigOptions, cancellation: Arc<QueryCancellation>) {
    options
        .extensions
        .insert(QueryCancellationConfig(cancellation));
}

pub(crate) fn from_config(options: &ConfigOptions) -> Option<Arc<QueryCancellation>> {
    options
        .extensions
        .get::<QueryCancellationConfig>()
        .map(|config| config.0.clone())
}

pub(crate) fn progress_enabled_from_config(options: &ConfigOptions) -> bool {
    options
        .extensions
        .get::<QueryCancellationConfig>()
        .is_none_or(|config| config.0.progress_enabled())
}

/// Resolve the AI counters owned by this execution, retaining the session counter only as a
/// defensive fallback for direct/native test invocation outside a query context.
pub(crate) fn progress_from_config(
    options: &ConfigOptions,
    fallback: &Arc<crate::udf_progress::UdfProgress>,
) -> Arc<crate::udf_progress::UdfProgress> {
    from_config(options)
        .map(|execution| execution.progress())
        .unwrap_or_else(|| fallback.clone())
}

/// Physical operators receive the same execution through `TaskContext` rather than
/// `ScalarFunctionArgs`. Keep that carrier detail here so every AI path follows one resolution
/// rule and no operator invents its own notion of the current query.
pub(crate) fn progress_from_task_context(
    context: &TaskContext,
    fallback: &Arc<crate::udf_progress::UdfProgress>,
) -> Arc<crate::udf_progress::UdfProgress> {
    context
        .session_config()
        .get_extension::<QueryCancellation>()
        .map(|execution| execution.progress())
        .unwrap_or_else(|| fallback.clone())
}

pub(crate) enum InterruptibleRecv<T> {
    Ready(T),
    Cancelled,
    Disconnected,
}

/// Wait on a synchronous channel without hiding a query cancellation or Python signal. This is the
/// one bridge used when a synchronous DataFusion callback has delegated work to a Tokio runtime.
pub(crate) fn recv_interruptible<T>(
    receiver: &std::sync::mpsc::Receiver<T>,
    cancellation: Option<&Arc<QueryCancellation>>,
) -> PyResult<InterruptibleRecv<T>> {
    recv_with_signal_policy(receiver, cancellation, false)
}

/// Synchronous TableFunction planning blocks the outer signal-polling future.
/// That caller must pump Python signals itself; runtime worker waits must not
/// acquire the GIL while another thread already owns signal delivery.
pub(crate) fn recv_planning_interruptible<T>(
    receiver: &std::sync::mpsc::Receiver<T>,
    cancellation: Option<&Arc<QueryCancellation>>,
) -> PyResult<InterruptibleRecv<T>> {
    recv_with_signal_policy(receiver, cancellation, true)
}

fn recv_with_signal_policy<T>(
    receiver: &std::sync::mpsc::Receiver<T>,
    cancellation: Option<&Arc<QueryCancellation>>,
    planning: bool,
) -> PyResult<InterruptibleRecv<T>> {
    loop {
        if cancellation.is_some_and(|token| token.is_cancelled()) {
            return Ok(InterruptibleRecv::Cancelled);
        }
        match receiver.recv_timeout(POLL_INTERVAL) {
            Ok(value) => return Ok(InterruptibleRecv::Ready(value)),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                return Ok(InterruptibleRecv::Disconnected)
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                if cancellation.is_some() && !planning => {}
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                Python::attach(|py| {
                    py.check_signals().inspect_err(|error| {
                        if let Some(token) = cancellation {
                            token.cancel_with_pyerr(py, error);
                        }
                    })
                })?;
            }
        }
    }
}

thread_local! {
    static CURRENT: RefCell<Option<Weak<QueryCancellation>>> = const { RefCell::new(None) };
}

/// Install `cancellation` for one synchronous native/Python boundary, restoring an outer query if
/// this ever becomes nested. DataFusion propagation itself is explicit through the per-execution
/// `SessionConfig`; a `PyGenExec` recovers the TaskContext token on whichever worker polls it and
/// installs this narrow scope so nested native runtimes (for example the parse pipeline) inherit
/// the same authority.
pub(crate) fn with_current<T>(cancellation: &Arc<QueryCancellation>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Weak<QueryCancellation>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }

    let previous = CURRENT.with(|slot| slot.replace(Some(Arc::downgrade(cancellation))));
    let _restore = Restore(previous);
    f()
}

pub(crate) fn current() -> Option<Arc<QueryCancellation>> {
    CURRENT.with(|slot| slot.borrow().as_ref().and_then(Weak::upgrade))
}

/// Python loaders reached from a native AI poll do not pass through the Python source-generator
/// ContextVar bridge. Expose the same narrowly scoped execution identity that the Rust poll already
/// installs, so the Python progress router can still resolve the exact run without a process-global
/// "current reporter" slot.
#[pyfunction]
pub(crate) fn current_execution_id() -> Option<u64> {
    current().map(|execution| execution.execution_id())
}

/// Capture Python's Event-shaped view of the native token installed around a synchronous model
/// loader. The returned object owns the query Arc, so foreign download workers can poll it after
/// leaving the Rust thread-local scope without inventing a second cancellation authority.
#[pyfunction(name = "_capture_current_cancel_token")]
pub(crate) fn capture_current_cancel_token(
    py: Python<'_>,
) -> PyResult<Option<Py<QueryCancelToken>>> {
    current()
        .map(|cancellation| Py::new(py, QueryCancelToken::new(cancellation)))
        .transpose()
}

/// Python's `threading.Event`-shaped view of the current native query token. It is bound into the
/// `chowder._cancel` ContextVar while a source generator is polled, so producer code
/// and context-propagating worker pools observe the same authority without a parallel Python flag.
#[pyclass(name = "_QueryCancelToken", module = "chowder._native")]
pub(crate) struct QueryCancelToken {
    cancellation: Arc<QueryCancellation>,
}

impl QueryCancelToken {
    pub(crate) fn new(cancellation: Arc<QueryCancellation>) -> Self {
        Self { cancellation }
    }

    pub(crate) fn cancellation(&self) -> Arc<QueryCancellation> {
        self.cancellation.clone()
    }
}

#[pymethods]
impl QueryCancelToken {
    #[new]
    fn standalone() -> Self {
        Self::new(Arc::new(QueryCancellation::default()))
    }

    fn is_set(&self) -> bool {
        self.cancellation.is_cancelled()
    }

    #[getter]
    fn progress_id(&self) -> u64 {
        self.cancellation.execution_id()
    }

    fn cancel(&self) {
        self.cancellation.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PySystemExit;

    #[test]
    fn terminal_failure_keeps_first_cause_and_public_error_type() {
        Python::initialize();
        Python::attach(|py| {
            let failure = QueryCancellation::default();
            failure.fail("original transport failure".into());
            failure.cancel();
            failure.fail("secondary failure".into());
            let error = failure.take_pyerr();
            assert!(error.is_instance_of::<crate::session::SQLExecutionError>(py));
            assert!(error.to_string().contains("original transport failure"));
            assert!(!error.to_string().contains("secondary"));

            let cancelled = QueryCancellation::default();
            cancelled.cancel_with(PythonCancellation::Keyboard);
            cancelled.fail("later transport failure".into());
            assert!(cancelled
                .take_pyerr()
                .is_instance_of::<PyKeyboardInterrupt>(py));

            let other = QueryCancellation::default();
            assert!(!other.is_cancelled());
        });
    }

    #[tokio::test]
    async fn losing_python_interrupt_waits_for_failure_publication() {
        Python::initialize();
        let failure = QueryCancellation::default();
        // Pause the winner immediately after fail() claims the first cause.
        failure
            .cause
            .store(CAUSE_EXECUTION_ERROR, Ordering::Release);
        Python::attach(|py| {
            failure.cancel_with_pyerr(py, &PyKeyboardInterrupt::new_err("later interrupt"));
        });
        let error = failure.published_pyerr();
        tokio::pin!(error);
        assert!(futures::poll!(&mut error).is_pending());

        *failure.execution_error.lock().unwrap() = Some(
            crate::flight::remote_status::TerminalError::message("original Flight failure"),
        );
        // Having a payload is not enough: resource-stop publication must also complete.
        assert!(futures::poll!(&mut error).is_pending());
        failure.publish();
        let error = error.await;
        Python::attach(|py| {
            assert!(error.is_instance_of::<crate::session::SQLExecutionError>(py));
            assert!(error.to_string().contains("original Flight failure"));
        });
    }

    struct GatedResource {
        stopped: AtomicBool,
        retired: CancellationToken,
    }

    impl ExecutionResource for GatedResource {
        fn stop(&self) {
            self.stopped.store(true, Ordering::Release);
        }
        fn retired(&self) -> CancellationToken {
            self.retired.clone()
        }
    }

    #[tokio::test]
    async fn concurrent_retirement_waiters_cannot_steal_acknowledgements() {
        let query = QueryCancellation::default();
        let resource = Arc::new(GatedResource {
            stopped: AtomicBool::new(false),
            retired: CancellationToken::new(),
        });
        query.register_resource(resource.clone());
        query.cancel();
        assert!(resource.stopped.load(Ordering::Acquire));
        let mut first = Box::pin(query.quiesce());
        let mut second = Box::pin(query.quiesce());
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut second).is_pending());
        drop(first);
        let mut replacement = Box::pin(query.quiesce());
        assert!(futures::poll!(&mut replacement).is_pending());
        resource.retired.cancel();
        second.await;
        replacement.await;
    }

    #[tokio::test]
    async fn late_resource_registration_closes_admission() {
        let query = QueryCancellation::default();
        query.cancel();
        let resource = Arc::new(GatedResource {
            stopped: AtomicBool::new(false),
            retired: CancellationToken::new(),
        });
        query.register_resource(resource.clone());
        assert!(resource.stopped.load(Ordering::Acquire));
        resource.retired.cancel();
        query.quiesce().await;
    }

    #[test]
    fn registration_racing_stop_never_misses_resource() {
        for _ in 0..64 {
            let query = Arc::new(QueryCancellation::default());
            let resource = Arc::new(GatedResource {
                stopped: AtomicBool::new(false),
                retired: CancellationToken::new(),
            });
            let barrier = Arc::new(std::sync::Barrier::new(2));
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    barrier.wait();
                    query.register_resource(resource.clone());
                });
                barrier.wait();
                query.cancel();
            });
            assert!(resource.stopped.load(Ordering::Acquire));
        }
    }

    #[tokio::test]
    async fn aborted_unpolled_task_acknowledges_retirement() {
        let query = QueryCancellation::default();
        let retired = CancellationToken::new();
        let retirement = retired.clone().drop_guard();
        let task = tokio::spawn(async move {
            let _retirement = retirement;
            futures::future::pending::<()>().await;
        });
        let _control = query.register_task(&task, retired.clone());
        query.cancel();
        query.quiesce().await;
        assert!(retired.is_cancelled());
        assert!(task.await.unwrap_err().is_cancelled());
    }

    #[pyclass]
    struct RaisingProbe;

    #[pymethods]
    impl RaisingProbe {
        fn __call__(&self) -> PyResult<bool> {
            Err(PySystemExit::new_err("shutdown"))
        }
    }

    #[test]
    fn current_token_is_scoped_and_nest_safe() {
        let outer = Arc::new(QueryCancellation::default());
        let inner = Arc::new(QueryCancellation::default());
        assert!(current().is_none());
        with_current(&outer, || {
            assert!(Arc::ptr_eq(&current().unwrap(), &outer));
            with_current(&inner, || assert!(Arc::ptr_eq(&current().unwrap(), &inner)));
            assert!(Arc::ptr_eq(&current().unwrap(), &outer));
        });
        assert!(current().is_none());
    }

    #[test]
    fn execution_identity_and_progress_are_isolated() {
        let first = QueryCancellation::default();
        let second = QueryCancellation::default();
        assert_ne!(first.execution_id(), second.execution_id());

        first.progress().activate("infer(a)", None).add_rows(3);
        assert_eq!(first.progress().snapshot()["infer(a)"][2], 3);
        assert!(second.progress().snapshot().is_empty());
    }

    #[test]
    fn cancel_publishes_poll_state_and_is_not_a_lost_notification() {
        let token = QueryCancellation::default();
        token.cancel();
        assert!(token.is_cancelled());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        runtime.block_on(async {
            tokio::time::timeout(std::time::Duration::from_millis(10), token.cancelled())
                .await
                .expect("an already-cancelled token completes immediately");
        });
    }

    #[test]
    fn python_probe_preserves_non_cancellation_exceptions() {
        Python::initialize();
        Python::attach(|py| {
            let probe: Py<PyAny> = Py::new(py, RaisingProbe).unwrap().into_any();
            let error = poll_python(Some(&probe)).unwrap_err();
            assert!(error.is_instance_of::<PySystemExit>(py));
        });
    }

    #[test]
    fn custom_python_cancellation_outcome_round_trips_its_type() {
        Python::initialize();
        Python::attach(|py| {
            let token = QueryCancellation::default();
            let error = PySystemExit::new_err("shutdown");
            token.cancel_with_pyerr(py, &error);

            assert!(token.is_cancelled());
            assert_eq!(token.cause(), None);
            assert_eq!(
                token.cancelled_cause(),
                Some(PythonCancellation::Programmatic)
            );
            assert!(token.take_pyerr().is_instance_of::<PySystemExit>(py));
        });
    }

    #[test]
    fn bound_native_check_recovers_same_cancellation_authority() {
        Python::initialize();
        Python::attach(|py| {
            let cancellation = Arc::new(QueryCancellation::default());
            let token = Py::new(py, QueryCancelToken::new(cancellation.clone())).unwrap();
            let check = token.bind(py).getattr("is_set").unwrap().unbind();
            let recovered = token_from_python_check(Some(&check)).unwrap();
            assert!(Arc::ptr_eq(&recovered, &cancellation));
        });
    }

    #[test]
    fn python_capture_owns_the_current_native_cancellation_authority() {
        Python::initialize();
        let cancellation = Arc::new(QueryCancellation::default());
        with_current(&cancellation, || {
            Python::attach(|py| {
                let captured = capture_current_cancel_token(py).unwrap().unwrap();
                let recovered = captured.bind(py).borrow().cancellation();
                assert!(Arc::ptr_eq(&recovered, &cancellation));
            });
        });
        assert!(
            current().is_none(),
            "the capture must not extend the thread-local scope"
        );
    }
}
