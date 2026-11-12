//! Resident admission, reuse, upgrades, eviction, idle reaping, and close semantics.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread;
use std::time::{Duration, Instant};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};

use super::activity::{ModelActivity, ModelLease, PyModelLease};
use super::process::{looks_like_oom, ServerProcess};
use super::spec::{LlamaCppConfig, ResolvedModelSpec};
use super::{
    lock, ModelMemoryError, CLOSE_DRAIN, DEFAULT_IDLE, DEFAULT_UPGRADE_TIMEOUT, REAP_INTERVAL,
    SHUTDOWN_GRACE,
};

#[derive(Debug)]
struct ResidentModel {
    url: String,
    server: Mutex<ServerProcess>,
    activity: Arc<ModelActivity>,
    vision: bool,
    /// The successful launch configuration; its parallel count is the scheduling authority.
    runtime: LlamaCppConfig,
    source: String,
    fingerprint: Option<String>,
}

impl ResidentModel {
    fn url(&self) -> String {
        self.url.clone()
    }

    fn shutdown(&self) {
        lock(&self.server).shutdown(SHUTDOWN_GRACE);
    }

    fn is_running(&self) -> bool {
        lock(&self.server).is_running()
    }
}

#[derive(Default)]
struct ManagerState {
    residents: HashMap<String, Arc<ResidentModel>>,
    upgrading: HashSet<String>,
    loading: usize,
    reaper_started: bool,
    closed: bool,
}

#[derive(Debug)]
enum ManagerError {
    Resolve(PyErr),
    OutOfMemory(String),
    Closed(&'static str),
    UpgradeTimeout {
        name: String,
        timeout: Duration,
        active: usize,
    },
    Spawn(String),
}

impl std::fmt::Display for ManagerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Resolve(error) => write!(f, "{error}"),
            Self::OutOfMemory(error) | Self::Spawn(error) => f.write_str(error),
            Self::Closed(message) => f.write_str(message),
            Self::UpgradeTimeout {
                name,
                timeout,
                active,
            } => write!(
                f,
                "timed out after {}s waiting to upgrade resident model {name:?} to vision: \
                 it has {active} in-flight pin(s) that never drained",
                timeout.as_secs_f64()
            ),
        }
    }
}

impl ManagerError {
    fn into_pyerr(self) -> PyErr {
        match self {
            Self::Resolve(error) => error,
            Self::OutOfMemory(error) => ModelMemoryError::new_err(error),
            other => PyRuntimeError::new_err(other.to_string()),
        }
    }
}

type SpawnServer = dyn Fn(&ResolvedModelSpec, &AtomicBool) -> Result<ServerProcess, String>
    + Send
    + Sync
    + 'static;

struct ManagerInner {
    state: Mutex<ManagerState>,
    state_changed: Condvar,
    load: Mutex<()>,
    idle_timeout: Option<Duration>,
    upgrade_timeout: Duration,
    cancelled: AtomicBool,
    spawn: Arc<SpawnServer>,
}

impl ManagerInner {
    fn acquire(
        self: &Arc<Self>,
        name: &str,
        vision: bool,
        resolve: impl FnOnce() -> Result<ResolvedModelSpec, ManagerError>,
    ) -> Result<(String, ModelLease, usize), ManagerError> {
        let mut resolve = Some(resolve);

        loop {
            let (upgrade_target, stale) = {
                let mut state = lock(&self.state);
                loop {
                    if state.closed {
                        return Err(ManagerError::Closed(
                            "model manager is closed; cannot run inference",
                        ));
                    }
                    if state.upgrading.contains(name) {
                        state = self
                            .state_changed
                            .wait(state)
                            .unwrap_or_else(|poison| poison.into_inner());
                        continue;
                    }
                    match state.residents.get(name).cloned() {
                        Some(resident) if !vision || resident.vision => {
                            if resident.is_running() {
                                return Ok((
                                    resident.url(),
                                    resident.activity.acquire(),
                                    resident.runtime.parallel,
                                ));
                            }
                            // The process may die after a cancelled HTTP request (or from memory
                            // pressure / an external signal). Never let its old loopback URL remain
                            // a permanently "warm" resident. Remove it under the manager lock, then
                            // reap outside the lock before going through the ordinary cold-load path.
                            let stale = state.residents.remove(name);
                            break (None, stale);
                        }
                        Some(resident) => {
                            state.upgrading.insert(name.to_string());
                            break (Some(resident), None);
                        }
                        None => break (None, None),
                    }
                }
            };

            if let Some(stale) = stale {
                eprintln!("chowder: managed llama-server for resident {name:?} exited; respawning");
                stale.shutdown();
            }

            if let Some(resident) = &upgrade_target {
                if !resident
                    .activity
                    .wait_idle_or_cancelled(self.upgrade_timeout, &self.cancelled)
                {
                    self.finish_upgrade(name);
                    if self.cancelled.load(Ordering::Acquire) {
                        return Err(ManagerError::Closed(
                            "model manager closed while waiting for a vision upgrade",
                        ));
                    }
                    return Err(ManagerError::UpgradeTimeout {
                        name: name.to_string(),
                        timeout: self.upgrade_timeout,
                        active: resident.activity.active(),
                    });
                }
            }

            let _load = lock(&self.load);
            if upgrade_target.is_none() {
                if let Some(acquired) = self.try_fast(name, vision)? {
                    return Ok(acquired);
                }
                // A resident or upgrade may have appeared while this cold load waited for the
                // global admission lock. Drop that lock and join the per-name protocol above.
                let state = lock(&self.state);
                if state.upgrading.contains(name) || state.residents.contains_key(name) {
                    drop(state);
                    continue;
                }
            }

            let old = {
                let mut state = lock(&self.state);
                if state.closed {
                    state.upgrading.remove(name);
                    self.state_changed.notify_all();
                    return Err(ManagerError::Closed(
                        "model manager is closed; cannot run inference",
                    ));
                }
                state.loading += 1;
                upgrade_target.as_ref().and_then(|target| {
                    state
                        .residents
                        .get(name)
                        .is_some_and(|resident| Arc::ptr_eq(resident, target))
                        .then(|| state.residents.remove(name))
                        .flatten()
                })
            };
            if let Some(old) = old {
                old.shutdown();
            }

            let load_result = (|| {
                let spec = resolve
                    .take()
                    .expect("the model resolver is consumed by exactly one load")(
                )?;
                if self.cancelled.load(Ordering::Acquire) {
                    return Err(ManagerError::Closed(
                        "model manager closed while loading a model",
                    ));
                }
                let server = loop {
                    match (self.spawn)(&spec, &self.cancelled) {
                        Ok(server) => break server,
                        Err(_error) if self.cancelled.load(Ordering::Acquire) => {
                            return Err(ManagerError::Closed(
                                "model manager closed while loading a model",
                            ));
                        }
                        Err(error) if looks_like_oom(&error) => {
                            if let Some(victim) = self.take_lru_idle() {
                                victim.shutdown();
                                continue;
                            }
                            return Err(ManagerError::OutOfMemory(format!(
                                "not enough memory to load model {name:?} with the resolved \
                                 configuration; choose explicit runtime settings: {error}"
                            )));
                        }
                        Err(error) => return Err(ManagerError::Spawn(error)),
                    }
                };
                let url = server.url.clone();
                Ok(Arc::new(ResidentModel {
                    url,
                    server: Mutex::new(server),
                    activity: Arc::new(ModelActivity::default()),
                    vision: spec.contract.mmproj.is_some(),
                    runtime: spec.runtime.clone(),
                    source: spec.runtime_source.clone(),
                    fingerprint: spec.runtime_fingerprint.clone(),
                }))
            })();

            let (result, rejected) = {
                let mut state = lock(&self.state);
                match load_result {
                    Ok(resident) if !state.closed => {
                        state.residents.insert(name.to_string(), resident.clone());
                        (
                            Ok((
                                resident.url(),
                                resident.activity.acquire(),
                                resident.runtime.parallel,
                            )),
                            None,
                        )
                    }
                    Ok(resident) => (
                        Err(ManagerError::Closed(
                            "model manager closed while loading a model",
                        )),
                        Some(resident),
                    ),
                    Err(error) => (Err(error), None),
                }
            };
            if let Some(resident) = rejected {
                resident.shutdown();
            }
            {
                let mut state = lock(&self.state);
                state.loading -= 1;
                state.upgrading.remove(name);
                self.state_changed.notify_all();
            }
            if result.is_ok() {
                start_idle_reaper(self);
            }
            return result;
        }
    }

    fn try_fast(
        &self,
        name: &str,
        vision: bool,
    ) -> Result<Option<(String, ModelLease, usize)>, ManagerError> {
        let stale = {
            let mut state = lock(&self.state);
            if state.closed {
                return Err(ManagerError::Closed(
                    "model manager is closed; cannot run inference",
                ));
            }
            if state.upgrading.contains(name) {
                return Ok(None);
            }
            let Some(resident) = state.residents.get(name).cloned() else {
                return Ok(None);
            };
            if vision && !resident.vision {
                return Ok(None);
            }
            if resident.is_running() {
                return Ok(Some((
                    resident.url(),
                    resident.activity.acquire(),
                    resident.runtime.parallel,
                )));
            }
            state.residents.remove(name)
        };
        if let Some(stale) = stale {
            eprintln!("chowder: managed llama-server for resident {name:?} exited; respawning");
            stale.shutdown();
        }
        Ok(None)
    }

    fn take_lru_idle(&self) -> Option<Arc<ResidentModel>> {
        let mut state = lock(&self.state);
        let name = state
            .residents
            .iter()
            .filter(|(name, _)| !state.upgrading.contains(*name))
            .filter_map(|(name, resident)| {
                resident.activity.idle_for().map(|age| (name.clone(), age))
            })
            .max_by_key(|(_, age)| *age)
            .map(|(name, _)| name)?;
        state.residents.remove(&name)
    }

    fn reap_idle(&self) {
        let Some(timeout) = self.idle_timeout else {
            return;
        };
        let victims = {
            let mut state = lock(&self.state);
            let names: Vec<String> = state
                .residents
                .iter()
                .filter(|(name, _)| !state.upgrading.contains(*name))
                .filter_map(|(name, resident)| {
                    resident
                        .activity
                        .idle_for()
                        .filter(|age| *age >= timeout)
                        .map(|_| name.clone())
                })
                .collect();
            names
                .into_iter()
                .filter_map(|name| state.residents.remove(&name))
                .collect::<Vec<_>>()
        };
        for victim in victims {
            victim.shutdown();
        }
    }

    fn close(&self) {
        let deadline = Instant::now() + CLOSE_DRAIN;
        let residents = {
            let mut state = lock(&self.state);
            if state.closed {
                return;
            }
            state.closed = true;
            self.cancelled.store(true, Ordering::Release);
            for resident in state.residents.values() {
                resident.activity.wake_waiters();
            }
            self.state_changed.notify_all();
            while state.loading > 0 {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let (next, timeout) = self
                    .state_changed
                    .wait_timeout(state, remaining)
                    .unwrap_or_else(|poison| poison.into_inner());
                state = next;
                if timeout.timed_out() {
                    break;
                }
            }
            state.residents.values().cloned().collect::<Vec<_>>()
        };
        for resident in &residents {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if !resident.activity.wait_idle(remaining) {
                break;
            }
        }
        lock(&self.state).residents.clear();
        for resident in residents {
            resident.shutdown();
        }
    }

    fn resident_names(&self) -> Vec<String> {
        let mut names: Vec<_> = lock(&self.state).residents.keys().cloned().collect();
        names.sort_unstable();
        names
    }

    fn stderr_tail(&self, name: &str) -> Vec<String> {
        let resident = lock(&self.state).residents.get(name).cloned();
        let Some(resident) = resident else {
            return Vec::new();
        };
        let server = lock(&resident.server);
        let tail = lock(&server.stderr_tail).iter().cloned().collect();
        tail
    }

    /// Would a `(name, vision)` pin be served WITHOUT loading anything?
    ///
    /// The same satisfaction test `try_fast` applies — a text call is served by any resident, a
    /// vision call only by a vision-capable one — asked without acquiring. Its caller is the
    /// progress display, which must bracket a real load and stay silent on a warm pin: a
    /// text→vision upgrade is resident by NAME while still being a genuine reload, so a bare
    /// `resident_models()` membership test would narrate exactly backwards. A model mid-upgrade
    /// is reported as not satisfying, because the pin it is about to serve will wait for a load.
    ///
    /// Advisory by nature — a load can start or finish the moment the lock is released — which is
    /// why nothing but presentation may depend on it. Residency itself is never mirrored in
    /// Python; this is the ask that avoids the mirror.
    fn resident_satisfies(&self, name: &str, vision: bool) -> bool {
        let state = lock(&self.state);
        !state.upgrading.contains(name)
            && state
                .residents
                .get(name)
                .is_some_and(|resident| (!vision || resident.vision) && resident.is_running())
    }

    fn total_in_use(&self) -> usize {
        lock(&self.state)
            .residents
            .values()
            .map(|resident| resident.activity.active())
            .sum()
    }

    fn finish_upgrade(&self, name: &str) {
        lock(&self.state).upgrading.remove(name);
        self.state_changed.notify_all();
    }

    fn is_closed(&self) -> bool {
        lock(&self.state).closed
    }
}

fn start_idle_reaper(manager: &Arc<ManagerInner>) {
    if manager.idle_timeout.is_none() {
        return;
    }
    {
        let mut state = lock(&manager.state);
        if state.closed || state.reaper_started {
            return;
        }
        state.reaper_started = true;
    }
    let weak: Weak<ManagerInner> = Arc::downgrade(manager);
    let spawned = thread::Builder::new()
        .name("chowder-model-reaper".into())
        .spawn(move || loop {
            let Some(manager) = weak.upgrade() else {
                return;
            };
            let state = lock(&manager.state);
            let (state, _) = manager
                .state_changed
                .wait_timeout_while(state, REAP_INTERVAL, |state| !state.closed)
                .unwrap_or_else(|poison| poison.into_inner());
            if state.closed {
                return;
            }
            drop(state);
            manager.reap_idle();
        });
    if spawned.is_err() {
        lock(&manager.state).reaper_started = false;
    }
}

/// Both conversion and the deadline used by condition-variable waits must fit.
fn checked_timeout(seconds: f64) -> Option<Duration> {
    let duration = Duration::try_from_secs_f64(seconds).ok()?;
    Instant::now().checked_add(duration)?;
    Some(duration)
}

fn configured_idle_timeout() -> Option<Duration> {
    let Some(raw) = crate::config::env_nonblank("CHOWDER_MODEL_IDLE_S") else {
        return Some(DEFAULT_IDLE);
    };
    match raw
        .parse::<f64>()
        .ok()
        .and_then(|value| checked_timeout(value).map(|duration| (value, duration)))
    {
        Some((0.0, _)) => None,
        Some((_, duration)) => Some(duration),
        _ => {
            crate::config::warn_ignored(
                "CHOWDER_MODEL_IDLE_S",
                &raw,
                "want a representable finite non-negative timeout in seconds",
                "120s",
            );
            Some(DEFAULT_IDLE)
        }
    }
}

fn configured_upgrade_timeout() -> Duration {
    let Some(raw) = crate::config::env_nonblank("CHOWDER_VISION_UPGRADE_TIMEOUT_S") else {
        return DEFAULT_UPGRADE_TIMEOUT;
    };
    match raw.parse::<f64>().ok().and_then(checked_timeout) {
        Some(duration) => duration,
        _ => {
            crate::config::warn_ignored(
                "CHOWDER_VISION_UPGRADE_TIMEOUT_S",
                &raw,
                "want a representable finite non-negative timeout in seconds",
                "120s",
            );
            DEFAULT_UPGRADE_TIMEOUT
        }
    }
}

/// Production local-model manager. The resident map, leases, eviction, idle reaping, process
/// handles, and shutdown are native; Python is invoked only as a lazy cold-load spec resolver.
#[pyclass(module = "chowder._native", name = "LocalModelManager")]
pub(crate) struct PyLocalModelManager {
    inner: Arc<ManagerInner>,
}

#[pymethods]
impl PyLocalModelManager {
    #[new]
    #[pyo3(signature = (idle_seconds=None))]
    fn new(idle_seconds: Option<f64>) -> PyResult<Self> {
        let idle_timeout = match idle_seconds {
            Some(0.0) => None,
            Some(value) => Some(checked_timeout(value).ok_or_else(|| {
                PyValueError::new_err(
                    "model idle timeout must be a representable finite non-negative number",
                )
            })?),
            None => configured_idle_timeout(),
        };
        let inner = Arc::new(ManagerInner {
            state: Mutex::new(ManagerState::default()),
            state_changed: Condvar::new(),
            load: Mutex::new(()),
            idle_timeout,
            upgrade_timeout: configured_upgrade_timeout(),
            cancelled: AtomicBool::new(false),
            spawn: {
                let external_url = crate::config::env_nonblank("CHOWDER_TEST_LLAMA_SERVER_URL");
                Arc::new(move |spec, cancelled| {
                    ServerProcess::spawn(spec, external_url.as_deref(), cancelled)
                })
            },
        });
        Ok(Self { inner })
    }

    #[pyo3(signature = (name, spec_factory, *, vision=false))]
    fn pin(
        &self,
        py: Python<'_>,
        name: String,
        spec_factory: Py<PyAny>,
        vision: bool,
    ) -> PyResult<(String, PyModelLease, usize)> {
        let result = py.detach(|| {
            self.inner.acquire(&name, vision, || {
                Python::attach(|py| {
                    let spec = spec_factory.call0(py).map_err(ManagerError::Resolve)?;
                    ResolvedModelSpec::from_python(py, spec.bind(py)).map_err(ManagerError::Resolve)
                })
            })
        });
        result
            .map(|(url, lease, concurrency)| {
                (url, PyModelLease { lease: Some(lease) }, concurrency)
            })
            .map_err(ManagerError::into_pyerr)
    }

    fn resident_models(&self) -> Vec<String> {
        self.inner.resident_names()
    }

    /// Effective launch plans for successfully resident servers. This is the observability peer of
    /// the concurrency returned by `pin`: both are read from the same immutable resident record.
    fn runtime_status(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let residents = {
            let state = lock(&self.inner.state);
            state
                .residents
                .iter()
                .map(|(name, resident)| (name.clone(), resident.clone()))
                .collect::<Vec<_>>()
        };
        let output = PyDict::new(py);
        for (name, resident) in residents {
            let status = PyDict::new(py);
            status.set_item("effective", resident.runtime.to_python(py)?)?;
            status.set_item("concurrency", resident.runtime.parallel)?;
            status.set_item("source", &resident.source)?;
            status.set_item("fingerprint", &resident.fingerprint)?;
            status.set_item("vision", resident.vision)?;
            output.set_item(name, status)?;
        }
        Ok(output.into_any().unbind())
    }

    #[pyo3(signature = (name, *, vision=false))]
    fn resident_satisfies(&self, name: &str, vision: bool) -> bool {
        self.inner.resident_satisfies(name, vision)
    }

    fn _total_in_use(&self) -> usize {
        self.inner.total_in_use()
    }

    fn _stderr_tail(&self, name: &str) -> Vec<String> {
        self.inner.stderr_tail(name)
    }

    fn _reap_idle(&self, py: Python<'_>) {
        py.detach(|| self.inner.reap_idle());
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| self.inner.close());
    }
}

impl Drop for PyLocalModelManager {
    fn drop(&mut self) {
        // Python object finalization must not block the GIL for a drain or process shutdown. The
        // manager state is entirely native, so a detached closer can own the last Arc safely.
        // Explicit `close()` remains the deterministic path; this is the abandonment backstop.
        if self.inner.is_closed() {
            return;
        }
        let inner = self.inner.clone();
        let _ = thread::Builder::new()
            .name("chowder-model-close".into())
            .spawn(move || inner.close());
    }
}

#[cfg(test)]
mod tests;
