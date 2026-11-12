//! `read_videos(...)` audio transcription: the GIL-free whisper.cpp bridge (the `audio` feature).
//!
//! Source readers decode audio through the native FFmpeg path and feed bounded windows into
//! `NativeMediaSession`. The separate `transcribe` PCM compute face serves explicit Flight
//! requests; it is not an alternate source-reader execution mode. Both share resident ownership,
//! admission, cancellation and model-language policy. Heavy compute releases the GIL.
//!
//! The model (a ggml `.bin`) is loaded once in a count-bounded, lease-aware registry keyed by its
//! exact resident fingerprint. A resident owns both its `WhisperContext` and its admission gate, so
//! eviction can neither drop an active context nor create a second gate for the same live context.
//! No Python object is held across the call (a plain compute, the `probe_images` class), so the
//! native↔Python finalization hazard doesn't apply here.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::{c_char, c_void, CStr};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, Once};

use crate::whisper_ffi::{self, sys, ContextParams, FullParams, WhisperContext, WhisperError};
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use serde::{Deserialize, Serialize};

#[path = "whisper_stream.rs"]
mod stream;
pub use stream::{native_media_window_supported, NativeMediaSession};

/// Cap on distinct cached whisper models: a session uses ~one, so this never evicts in practice — a
/// defensive count ceiling (NO available-RAM estimate; see src/model_manager/mod.rs).
/// ggml weights are 100 MB–GB each, so keep it small; an in-flight transcription holds its own `Arc`,
/// so eviction is safe mid-use.
const MAX_WHISPER_MODELS: usize = 3;

static VERBOSE_NATIVE_LOGS: AtomicBool = AtomicBool::new(false);
static NATIVE_LOG_CALLBACKS: Once = Once::new();

/// Suppress informational chatter; keep warnings, errors, and any level this build does not know
/// about. Unknown levels are emitted deliberately: a future ggml severity is far more likely to be
/// worth seeing than to be noise.
fn should_emit_native_log(level: sys::ggml_log_level, verbose: bool) -> bool {
    verbose
        || !matches!(
            level,
            sys::ggml_log_level_GGML_LOG_LEVEL_NONE
                | sys::ggml_log_level_GGML_LOG_LEVEL_DEBUG
                | sys::ggml_log_level_GGML_LOG_LEVEL_INFO
                | sys::ggml_log_level_GGML_LOG_LEVEL_CONT
        )
}

/// One callback for both whisper.cpp and GGML. The native contract supplies a valid, NUL-terminated
/// message for the duration of the call. Writing its bytes directly preserves upstream's formatting
/// without allocating; an unavailable stderr is non-fatal and must never unwind across the FFI.
unsafe extern "C" fn native_log_callback(
    level: sys::ggml_log_level,
    text: *const c_char,
    _user_data: *mut c_void,
) {
    if text.is_null() || !should_emit_native_log(level, VERBOSE_NATIVE_LOGS.load(Ordering::Relaxed))
    {
        return;
    }
    // SAFETY: whisper.cpp/GGML own `text` and guarantee a valid C string for this callback.
    let message = unsafe { CStr::from_ptr(text) }.to_bytes();
    let _ = std::io::stderr().lock().write_all(message);
}

/// Replace whisper.cpp/GGML's all-level stderr callbacks before either library initializes. Normal
/// notebook output drops only informational/debug chatter; warnings, errors, and unknown future
/// levels remain visible because `WhisperError::InitError` often carries no underlying cause.
/// `CHOWDER_WHISPER_LOGS=1` preserves the complete raw upstream stream for diagnostics.
pub(crate) fn configure_native_logging() {
    VERBOSE_NATIVE_LOGS.store(
        crate::config::env_flag("CHOWDER_WHISPER_LOGS"),
        Ordering::Relaxed,
    );
    NATIVE_LOG_CALLBACKS.call_once(|| {
        // `native_log_callback` never unwinds, retains no borrowed message/user-data, and is
        // process-static. A no-op when no runtime resolved, which is not an error here: there is
        // then nothing to hear from.
        whisper_ffi::set_log_callbacks(native_log_callback);
    });
}

struct StateAdmission {
    active: Mutex<usize>,
    available: Condvar,
}

impl StateAdmission {
    fn acquire(
        self: &Arc<Self>,
        cancellation: &crate::query_cancel::QueryCancellation,
    ) -> PyResult<StatePermit> {
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while *active >= 1 {
            if let Some(cause) = cancellation.cancelled_cause() {
                return Err(cause.into_pyerr());
            }
            active = self
                .available
                .wait_timeout(active, crate::query_cancel::POLL_INTERVAL)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
        *active += 1;
        Ok(StatePermit(Arc::clone(self)))
    }
}

struct StatePermit(Arc<StateAdmission>);

impl Drop for StatePermit {
    fn drop(&mut self) {
        let mut active = self
            .0
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *active = active.saturating_sub(1);
        self.0.available.notify_one();
    }
}

struct WhisperResident {
    context: WhisperContext,
    admission: Arc<StateAdmission>,
}

struct ResidentEntry {
    resident: Arc<WhisperResident>,
    last_used: u64,
}

#[derive(Default)]
struct ResidentRegistryState {
    residents: BTreeMap<String, ResidentEntry>,
    loading: BTreeSet<String>,
    clock: u64,
}

struct WhisperResidentRegistry {
    state: Mutex<ResidentRegistryState>,
    changed: Condvar,
}

impl WhisperResidentRegistry {
    fn new() -> Self {
        Self {
            state: Mutex::new(ResidentRegistryState::default()),
            changed: Condvar::new(),
        }
    }

    fn peek(&self, key: &str) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .residents
            .contains_key(key)
    }

    /// Lease an already-resident context without ever invoking a loader. This is the atomic form of
    /// "peek then get": resident reuse must not race eviction and accidentally reload an unverified
    /// path under an old fingerprint.
    fn get_existing(&'static self, key: &str) -> Option<WhisperResidentLease> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.clock = state.clock.wrapping_add(1);
        let used = state.clock;
        let entry = state.residents.get_mut(key)?;
        entry.last_used = used;
        Some(WhisperResidentLease {
            resident: Some(Arc::clone(&entry.resident)),
            registry: self,
        })
    }

    fn get_or_load<F, E>(&'static self, key: &str, load: F) -> Result<WhisperResidentLease, E>
    where
        F: FnOnce() -> Result<WhisperContext, E>,
    {
        let mut load = Some(load);
        loop {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.clock = state.clock.wrapping_add(1);
            let used = state.clock;
            if let Some(entry) = state.residents.get_mut(key) {
                entry.last_used = used;
                return Ok(WhisperResidentLease {
                    resident: Some(Arc::clone(&entry.resident)),
                    registry: self,
                });
            }
            if state.loading.contains(key) {
                drop(
                    self.changed
                        .wait(state)
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                );
                continue;
            }
            if state.residents.len() + state.loading.len() >= MAX_WHISPER_MODELS {
                let idle = state
                    .residents
                    .iter()
                    .filter(|(_, entry)| Arc::strong_count(&entry.resident) == 1)
                    .min_by_key(|(_, entry)| entry.last_used)
                    .map(|(fingerprint, _)| fingerprint.clone());
                if let Some(fingerprint) = idle {
                    state.residents.remove(&fingerprint);
                } else {
                    drop(
                        self.changed
                            .wait(state)
                            .unwrap_or_else(std::sync::PoisonError::into_inner),
                    );
                    // Capacity and key ownership can both change while waiting.
                    // Re-enter the shared lookup before claiming a load slot.
                    continue;
                }
            }
            state.loading.insert(key.to_string());
            drop(state);

            let result = load.take().expect("one registry caller owns one loader")();
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.loading.remove(key);
            let result = result.map(|context| {
                state.clock = state.clock.wrapping_add(1);
                let resident = Arc::new(WhisperResident {
                    context,
                    admission: Arc::new(StateAdmission {
                        active: Mutex::new(0),
                        available: Condvar::new(),
                    }),
                });
                let last_used = state.clock;
                state.residents.insert(
                    key.to_string(),
                    ResidentEntry {
                        resident: Arc::clone(&resident),
                        last_used,
                    },
                );
                WhisperResidentLease {
                    resident: Some(resident),
                    registry: self,
                }
            });
            self.changed.notify_all();
            return result;
        }
    }

    fn clear(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.residents.clear();
        self.changed.notify_all();
    }
}

struct WhisperResidentLease {
    resident: Option<Arc<WhisperResident>>,
    registry: &'static WhisperResidentRegistry,
}

impl WhisperResidentLease {
    fn resident(&self) -> &WhisperResident {
        self.resident
            .as_deref()
            .expect("a live Whisper lease always owns its resident")
    }
}

impl Drop for WhisperResidentLease {
    fn drop(&mut self) {
        drop(self.resident.take());
        let _state = self
            .registry
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.registry.changed.notify_all();
    }
}

static RESIDENTS: LazyLock<WhisperResidentRegistry> = LazyLock::new(WhisperResidentRegistry::new);

#[derive(Clone, Debug, Deserialize, Serialize)]
struct WhisperContextConfig {
    resident_fingerprint: String,
    use_gpu: bool,
    flash_attn: bool,
    gpu_device: i32,
}

#[derive(Clone, Debug, Deserialize)]
struct WhisperNativePlan {
    resident_fingerprint: String,
    plan_fingerprint: String,
    model_hash: String,
    use_gpu: bool,
    flash_attn: bool,
    gpu_device: i32,
    threads: i32,
    state_concurrency: usize,
    media_window: usize,
}

impl WhisperNativePlan {
    fn parse(value: &str) -> Result<Self, String> {
        let plan: Self = serde_json::from_str(value)
            .map_err(|error| format!("invalid whisper.cpp launch plan: {error}"))?;
        if plan.resident_fingerprint.is_empty()
            || plan.plan_fingerprint.is_empty()
            || plan.model_hash.is_empty()
        {
            return Err("whisper.cpp launch-plan identity fields must not be empty".into());
        }
        if plan.threads <= 0 || plan.state_concurrency == 0 || plan.media_window == 0 {
            return Err("whisper.cpp launch-plan scheduling values must be positive".into());
        }
        if plan.state_concurrency != 1 {
            return Err(
                "this Chowder build supports whisper.cpp state_concurrency=1; wider native "
                    .to_string()
                    + "admission requires multi-state support",
            );
        }
        Ok(plan)
    }

    fn context(&self) -> WhisperContextConfig {
        WhisperContextConfig {
            resident_fingerprint: self.resident_fingerprint.clone(),
            use_gpu: self.use_gpu,
            flash_attn: self.flash_attn,
            gpu_device: self.gpu_device,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
struct EffectiveWhisperPlan {
    plan_fingerprint: String,
    resident_fingerprint: String,
    model_hash: String,
    state: &'static str,
    use_gpu: bool,
    flash_attn: bool,
    gpu_device: i32,
    threads: i32,
    state_concurrency: usize,
    media_window: usize,
}

const MAX_EFFECTIVE_WHISPER_RECORDS: usize = 32;

#[derive(Default)]
struct EffectiveWhisperRegistry {
    records: BTreeMap<String, EffectiveWhisperPlan>,
    insertion_order: VecDeque<String>,
}

static EFFECTIVE_PLANS: LazyLock<Mutex<EffectiveWhisperRegistry>> =
    LazyLock::new(|| Mutex::new(EffectiveWhisperRegistry::default()));

struct LoadedWhisper {
    resident: WhisperResidentLease,
    context: WhisperContextConfig,
}

/// Release process-resident contexts during orderly Python `atexit` teardown,
/// with the GIL held and workloads quiescent. This is not GC-time finalization.
/// The Metal backend's static destructor asserts that its residency sets are empty;
/// retaining cached contexts through process exit can therefore abort the process.
pub(crate) fn release_cache() {
    RESIDENTS.clear();
    let mut effective = EFFECTIVE_PLANS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    effective.records.clear();
    effective.insertion_order.clear();
}

#[derive(Serialize)]
struct NativeWhisperRuntimeIdentity<'a> {
    whisper_cpp_version: &'a str,
    system_info: &'a str,
    gpu_backend: &'static str,
    /// How many backends ggml accepted, or `None` when no runtime resolved. Diagnostic, and
    /// pointedly so: a zero here means ggml has no devices at all, which aborts inside whisper.cpp
    /// rather than degrading, and it is the first thing to look at if that happens.
    registered_backends: Option<usize>,
}

/// What this process can actually run on — a RUNTIME fact, not a build constant, because whisper
/// and its backends are resolved rather than linked. Python launch planning keys `use_gpu` and the
/// transcript cache's `output_equivalence_id` off this, so it must describe the ggml registry.
fn resolved_gpu_backend() -> &'static str {
    // Derived from the backend module that actually registered, never from the target OS: a macOS
    // bundle whose Metal module failed to load is genuinely running on the CPU, and a build that
    // grows a third accelerator reports it here without touching this function.
    whisper_ffi::accelerator().unwrap_or("cpu")
}

/// Seed the managed runtime paths Python resolved, before anything touches the library.
///
/// Called by `chowder.whisper.planning` ahead of the first identity query, which is the earliest
/// point the native side can be asked anything about whisper. Identical setup is
/// idempotent; conflicting setup raises instead of pretending to change a loaded runtime.
#[pyfunction]
#[pyo3(signature = (runtime_dir=None, cuda_backend=None))]
pub fn configure_whisper_runtime(
    runtime_dir: Option<String>,
    cuda_backend: Option<String>,
) -> PyResult<()> {
    whisper_ffi::configure(whisper_ffi::ManagedPaths {
        runtime_dir: runtime_dir.filter(|p| !p.is_empty()).map(Into::into),
        cuda_backend: cuda_backend.filter(|p| !p.is_empty()).map(Into::into),
    })
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

/// Exact embedded whisper.cpp build identity consumed by Python launch planning.
#[pyfunction]
pub fn whisper_runtime_identity() -> PyResult<String> {
    let gpu_backend = resolved_gpu_backend();
    serde_json::to_string(&NativeWhisperRuntimeIdentity {
        whisper_cpp_version: &whisper_ffi::version(),
        system_info: &whisper_ffi::system_info(),
        gpu_backend,
        registered_backends: whisper_ffi::registered_backends(),
    })
    .map_err(|error| {
        PyRuntimeError::new_err(format!("serialize whisper.cpp runtime identity: {error}"))
    })
}

#[pyfunction]
pub fn whisper_runtime_status() -> PyResult<String> {
    let effective = EFFECTIVE_PLANS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let records: Vec<_> = effective.records.values().cloned().collect();
    serde_json::to_string(&records).map_err(|error| {
        PyRuntimeError::new_err(format!("serialize whisper.cpp runtime status: {error}"))
    })
}

/// Lazily fetch a remote server's opaque, server-owned Whisper output revision.
#[pyfunction]
#[pyo3(signature = (endpoint, token=None))]
pub fn remote_whisper_capability(
    py: Python<'_>,
    endpoint: String,
    token: Option<String>,
) -> PyResult<String> {
    let config = crate::flight::RemoteConfig::resolve(Some(endpoint.clone()), token)
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?
        .ok_or_else(|| {
            PyRuntimeError::new_err(format!("invalid remote Whisper endpoint {endpoint:?}"))
        })?;
    py.detach(|| crate::flight::fetch_whisper_capability(&config))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

fn record_effective(plan: &WhisperNativePlan, loaded: &LoadedWhisper) {
    let mut effective = EFFECTIVE_PLANS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    effective
        .insertion_order
        .retain(|fingerprint| fingerprint != &plan.plan_fingerprint);
    effective
        .insertion_order
        .push_back(plan.plan_fingerprint.clone());
    effective.records.insert(
        plan.plan_fingerprint.clone(),
        EffectiveWhisperPlan {
            plan_fingerprint: plan.plan_fingerprint.clone(),
            resident_fingerprint: loaded.context.resident_fingerprint.clone(),
            model_hash: plan.model_hash.clone(),
            state: "effective",
            use_gpu: loaded.context.use_gpu,
            flash_attn: loaded.context.flash_attn,
            gpu_device: loaded.context.gpu_device,
            threads: plan.threads,
            state_concurrency: plan.state_concurrency,
            media_window: plan.media_window,
        },
    );
    while effective.records.len() > MAX_EFFECTIVE_WHISPER_RECORDS {
        if let Some(oldest) = effective.insertion_order.pop_front() {
            effective.records.remove(&oldest);
        }
    }
}

/// Model-context load failure with its resident-plan context.
#[derive(Debug)]
struct WhisperContextLoadError {
    model_path: String,
    source: WhisperError,
}

impl WhisperContextLoadError {
    fn into_datafusion(self) -> datafusion::common::DataFusionError {
        exec_datafusion_err!(
            "whisper: failed to load model {}: {:?}",
            self.model_path,
            self.source
        )
    }
}

impl std::fmt::Display for WhisperContextLoadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "whisper: failed to load model {}: {:?}",
            self.model_path, self.source
        )
    }
}

/// Acquire a cached model-context lease keyed by resident_fingerprint. Concurrent first calls
/// share a cold build; load failures are not cached, so later calls can retry.
fn load_context(
    model_path: &str,
    config: &WhisperContextConfig,
) -> Result<WhisperResidentLease, WhisperContextLoadError> {
    RESIDENTS.get_or_load(&config.resident_fingerprint, || {
        let context = WhisperContext::open(
            model_path,
            ContextParams {
                use_gpu: config.use_gpu,
                flash_attn: config.flash_attn,
                gpu_device: config.gpu_device,
            },
        )
        .map_err(|source| WhisperContextLoadError {
            model_path: model_path.to_string(),
            source,
        })?;
        Ok(context)
    })
}

fn load_model(model_path: &str, plan: &WhisperNativePlan) -> DFResult<LoadedWhisper> {
    let primary = plan.context();
    if let Some(resident) = RESIDENTS.get_existing(&primary.resident_fingerprint) {
        return Ok(LoadedWhisper {
            resident,
            context: primary,
        });
    }

    // No exact resident can serve this plan, so verify the artifact before *any* cold context load.
    // Another resident must never exempt changed path bytes from the plan's
    // content identity.
    let actual =
        crate::content_hash::sha256_file(std::path::Path::new(model_path)).map_err(|error| {
            exec_datafusion_err!("whisper: hash planned model {model_path}: {error}")
        })?;
    if actual != plan.model_hash {
        return Err(exec_datafusion_err!(
            "whisper: planned model content changed before load (expected {}, got {}); resolve a new launch plan",
            plan.model_hash,
            actual
        ));
    }
    let resident =
        load_context(model_path, &primary).map_err(WhisperContextLoadError::into_datafusion)?;
    Ok(LoadedWhisper {
        resident,
        context: primary,
    })
}

/// Is this exact launch plan's context ALREADY resident in the process cache? A `peek` — no load,
/// and no LRU bump, so asking cannot change what gets evicted.
///
/// The caller's question is "am I about to pay for a load?", asked so a load can be ANNOUNCED before
/// the gap it opens rather than explained after (`chowder.progress.announce_load`, whose contract is
/// that a warm hit says nothing). Answering it is the cache's job: mirroring residency on the Python
/// side would be a second source of truth for something only this map knows.
#[pyfunction]
pub fn whisper_model_resident(launch_plan: &str) -> PyResult<bool> {
    let plan = WhisperNativePlan::parse(launch_plan).map_err(PyRuntimeError::new_err)?;
    Ok(RESIDENTS.peek(&plan.resident_fingerprint))
}

/// Load `model_path` into the process cache NOW, so the transcription that follows finds it warm.
///
/// The load was always there — fused into the first `transcribe` call, where it is indistinguishable
/// from the transcription itself. Hoisting it makes the cost nameable (the producer brackets this
/// call, not the transcription) and makes a bad planned model fail before transcription begins.
/// GIL-free like `transcribe`, and idempotent: a second call is a cache hit.
#[pyfunction]
pub fn preload_whisper_model(
    py: Python<'_>,
    model_path: String,
    launch_plan: String,
) -> PyResult<()> {
    let plan = WhisperNativePlan::parse(&launch_plan).map_err(PyRuntimeError::new_err)?;
    py.detach(|| load_model(&model_path, &plan).map(|_loaded| ()))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// The size of the machine's FASTEST, homogeneous CPU cluster — the one number whisper's thread
/// count should track (see [`default_threads`]) — or `None` where the OS reports no topology.
///
/// macOS: `hw.perflevel0.logicalcpu`. `perflevel0` is always the fastest cluster on Apple silicon
/// (6 on an M2 Pro). Deliberately NOT `hw.physicalcpu`, the key one reaches for first: efficiency
/// cores are physical too, so that returns 10 on the same chip — the wrong answer, and exactly the
/// over-count this function exists to avoid. The key is absent on Intel Macs, where the call fails
/// and the caller falls back to logical-core count. Missing topology does not establish
/// homogeneous or non-SMT hardware.
#[cfg(target_os = "macos")]
fn fast_cores() -> Option<usize> {
    let mut out: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    // SAFETY: `sysctlbyname` writes at most `len` bytes into `out` (and updates `len`); the name is
    // a NUL-terminated literal and both pointers outlive the call. A missing key returns non-zero
    // and leaves `out` untouched, which the `rc == 0` guard below rejects.
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.perflevel0.logicalcpu".as_ptr(),
            std::ptr::addr_of_mut!(out).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && out > 0).then_some(out as usize)
}

/// Linux: count DISTINCT `topology/thread_siblings_list` values among the CPUs this process may run
/// on — one per physical core, so an SMT sibling pair counts ONCE. Same rule as llama.cpp's
/// `cpu_get_num_physical_cores`, and the same reason: an SMT sibling is not another fast core, it
/// shares the execution units, so counting it lands on the wrong side of the cliff below.
/// Heterogeneous ARM (big.LITTLE) is NOT distinguished here — sysfs exposes no portable key for it —
/// so such a host gets its physical count; typed runtime configuration can override it.
///
/// Only CPUs in the affinity mask count: a container pinned to 6 of a host's 52 CPUs has the cores
/// those 6 belong to, not the host's 26. A cgroup CPU quota narrower than the mask is applied by the
/// caller's `available_parallelism` clamp, which already honours `cpu.max`.
#[cfg(target_os = "linux")]
fn fast_cores() -> Option<usize> {
    // SAFETY: `cpu_set_t` is plain bits, so a zeroed value is a valid empty set; `sched_getaffinity`
    // writes at most `size_of::<cpu_set_t>()` bytes into it, and pid 0 is the calling thread.
    let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::sched_getaffinity(0, std::mem::size_of_val(&mask), &mut mask) };
    if rc != 0 {
        return None;
    }
    // SAFETY: `CPU_ISSET` only reads the set; every `cpu` is below `CPU_SETSIZE`.
    let allowed: Vec<usize> = (0..libc::CPU_SETSIZE as usize)
        .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &mask) })
        .collect();
    distinct_cores(&allowed, |cpu| {
        std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        ))
        .ok()
    })
}

/// The number of distinct sibling groups among `cpus`, `None` when no CPU reports one.
#[cfg(any(target_os = "linux", test))]
fn distinct_cores(cpus: &[usize], siblings: impl Fn(usize) -> Option<String>) -> Option<usize> {
    let groups: std::collections::HashSet<String> = cpus
        .iter()
        .filter_map(|&cpu| siblings(cpu).map(|list| list.trim().to_string()))
        .collect();
    (!groups.is_empty()).then_some(groups.len())
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn fast_cores() -> Option<usize> {
    None
}

/// The default whisper thread count — MEASURED, not inherited or guessed.
///
/// ggml splits each matmul evenly across `n_threads` and joins on the SLOWEST shard, so a
/// heterogeneous (or SMT-shared) core mix is gated by its weakest member: throughput peaks at the
/// count of FAST cores and falls off a cliff the moment a slow one joins. Measured on an M2 Pro
/// (6 performance + 4 efficiency), CPU-only, 5.5 min of speech, best of 2:
///
/// | threads     | tiny.en | base.en |                                                    |
/// |-------------|---------|---------|----------------------------------------------------|
/// | 4           | 3.40 s  |  8.81 s | whisper.cpp's OWN default (`min(4, hw_concurrency)`)|
/// | 6 (= perf)  | 2.91 s  |  7.53 s | **peak**                                           |
/// | 7           |    —    |  8.91 s | the FIRST efficiency core already costs 18%        |
/// | 8           | 3.47 s  |  8.92 s | the old `clamp(1, 8)`                              |
/// | 10 (= all)  | 3.90 s  | 12.10 s | +34% / +61% — saturating the machine is the WORST  |
///
/// So both instincts are wrong in opposite directions: whisper.cpp's built-in default leaves ~17%
/// on the table, and "use every core for maximum throughput" is the slowest setting measured. Ask
/// the OS for the fast-core count ([`fast_cores`]) rather than picking any constant; the logical
/// count is only the fallback for a machine that reports no topology (which does not prove homogeneous hardware or eliminate SMT). The result can never exceed the logical count.
///
/// This is intra-call parallelism, not source admission. The shared resident gate serializes
/// inference state use; `WhisperCppConfig.threads` overrides the per-call CPU thread count.
///
/// On the default macOS path the encoder runs on the Metal GPU and the whole spread collapses to
/// ~7% across 2..10 threads — this default matters most for CPU-only hosts.
fn default_threads() -> i32 {
    // Cache the first-use topology/available-parallelism observation; later affinity/quota changes are not resampled.
    static FAST: LazyLock<usize> = LazyLock::new(|| {
        let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
        fast_cores().unwrap_or(logical).clamp(1, logical)
    });
    *FAST as i32
}

struct WhisperCancelProbe {
    cancellation: Arc<crate::query_cancel::QueryCancellation>,
}

impl WhisperCancelProbe {
    fn should_abort(&self) -> bool {
        self.cancellation.is_cancelled()
    }
}

/// The wrapper API accepts an `FnMut`, while ggml's C callback contract does not give Chowder a
/// single-thread guarantee. Install an exact heap-stable, internally synchronized probe through the
/// raw pair instead of exposing mutable closure state across a foreign callback boundary.
unsafe extern "C" fn whisper_abort_callback(user_data: *mut std::ffi::c_void) -> bool {
    // SAFETY: `transcribe_inner` installs `Box<WhisperCancelProbe>::as_mut()` and keeps that Box
    // alive until synchronous `WhisperState::full` returns. The probe is internally synchronized
    // because ggml is free to invoke this callback from a compute worker.
    let Some(probe) = (user_data as *const WhisperCancelProbe).as_ref() else {
        return true;
    };
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| probe.should_abort())).unwrap_or(true)
}

/// English-only weights have no meaningful multilingual detection logits.
fn transcription_language(language: Option<&str>, multilingual: bool) -> Option<&str> {
    if multilingual {
        language
    } else {
        Some("en")
    }
}

fn transcribe_inner(
    samples: &[f32],
    model_path: &str,
    language: Option<&str>,
    n_threads: Option<i32>,
    launch_plan: &WhisperNativePlan,
    cancellation: Arc<crate::query_cancel::QueryCancellation>,
) -> PyResult<Vec<(f64, f64, String)>> {
    if let Some(cause) = cancellation.cancelled_cause() {
        return Err(cause.into_pyerr());
    }
    let loaded = load_model(model_path, launch_plan)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    let multilingual = loaded
        .resident
        .resident()
        .context
        .is_multilingual()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let language = transcription_language(language, multilingual);
    let _permit = loaded
        .resident
        .resident()
        .admission
        .acquire(&cancellation)?;
    if let Some(cause) = cancellation.cancelled_cause() {
        return Err(cause.into_pyerr());
    }
    let mut state = loaded
        .resident
        .resident()
        .context
        .state()
        .map_err(|e| PyRuntimeError::new_err(format!("whisper: create_state failed: {e}")))?;

    // The per-call print controls that suppress result/progress output are part of `greedy()`;
    // the process-level callback in `configure_native_logging` separately filters backend/model
    // diagnostics by severity.
    let mut params =
        FullParams::greedy().map_err(|e| PyRuntimeError::new_err(format!("whisper: {e}")))?;
    params.set_language(language); // None → whisper auto-detects the language
    params.set_n_threads(n_threads.unwrap_or_else(default_threads));

    // whisper.cpp can spend minutes inside one `full()` call. Its native abort callback is the
    // only honest safe point for query cancellation; checking only between files would make a
    // notebook stop wait for the entire clip. The callback polls the same query/Flight token the
    // producer inherited. The calling thread exclusively polls Python signals/callbacks and
    // publishes them to this token, keeping this foreign compute callback GIL-free.
    let mut cancel_probe = Box::new(WhisperCancelProbe {
        cancellation: Arc::clone(&cancellation),
    });
    // The callback/user-data pair are installed together, and `cancel_probe` is a stable Box
    // retained through the synchronous `full` call below. See `whisper_abort_callback`.
    params.set_abort_callback(
        Some(whisper_abort_callback),
        cancel_probe.as_mut() as *mut WhisperCancelProbe as *mut std::ffi::c_void,
    );

    let completed = state.full(params, samples);
    if let Some(cause) = cancellation.cancelled_cause() {
        return Err(cause.into_pyerr());
    }
    completed
        .map_err(|e| PyRuntimeError::new_err(format!("whisper: transcription failed: {e}")))?;
    // Timestamps arrive already converted from whisper's centiseconds to seconds, matching
    // `frame_timestamp_s`. Text is lossy per segment: a mangled UTF-8 boundary (whisper can split a
    // multi-byte codepoint across segments) degrades to U+FFFD in THAT segment rather than aborting
    // the whole transcription — and with it the whole query. A null segment pointer is a genuine
    // whisper failure and stays fatal.
    let segments: Vec<(f64, f64, String)> = state
        .segments(samples.len())
        .map_err(|e| PyRuntimeError::new_err(format!("whisper: {e}")))?
        .into_iter()
        .map(|(start_s, end_s, text)| (start_s, end_s, text.trim().to_string()))
        .collect();
    // Effective state is committed only after every observable output segment has been extracted.
    // A native null-pointer/decoding failure above must leave no evidence for a failed call.
    record_effective(launch_plan, &loaded);
    Ok(segments)
}

/// Transcribe 16 kHz mono f32 PCM to timestamped segments, GIL-free.
///
/// `pcm_f32le` is one compute request's mono PCM at 16 kHz (whisper.cpp's required rate)
/// as little-endian `f32` bytes — passed as a buffer (e.g. a numpy
/// `float32` array's bytes) and attached without a Python-buffer copy (`PyBackedBytes`), then decoded into
/// a new Vec<f32>, so
/// a 5-minute clip's ~5 M samples never round-trip through a Python list. `model_path` is a ggml
/// `.bin`; `language` is an ISO code (`"en"`) or `None` to auto-detect; `n_threads` defaults to the
/// resolved launch plan. A frozen launch_plan is required even though the FFI
/// signature defaults its argument to None. Returns `[(start_s, end_s, text)]` in time order — whisper's native
/// segmentation, which the caller buckets onto the frame grid. The compute (and the one-time model
/// load) run under `py.detach`, so the GIL is free for other work.
#[pyfunction]
#[pyo3(signature = (pcm_f32le, model_path, language=None, n_threads=None, launch_plan=None, cancel_check=None))]
pub fn transcribe(
    py: Python<'_>,
    pcm_f32le: PyBackedBytes,
    model_path: String,
    language: Option<String>,
    n_threads: Option<i32>,
    launch_plan: Option<String>,
    cancel_check: Option<Py<PyAny>>,
) -> PyResult<Vec<(f64, f64, String)>> {
    let plan = launch_plan
        .as_deref()
        .map(WhisperNativePlan::parse)
        .transpose()
        .map_err(PyRuntimeError::new_err)?;
    let native_cancel = crate::query_cancel::token_from_python_check(cancel_check.as_ref());
    py.detach(|| {
        let plan = plan.ok_or_else(|| {
            PyRuntimeError::new_err(
                "transcribe: local whisper.cpp execution requires a frozen launch plan; resolve one through LocalRuntimeConfig",
            )
        })?;
        // Decode the f32-LE byte buffer into a new sample vector (a trailing partial float,
        // if any, is ignored — real PCM is always a whole number of f32s) and run whisper in-process.
        let samples: Vec<f32> = pcm_f32le
            .as_ref()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        // Run whisper on a worker while the calling thread pumps Python signals/callbacks.
        // Only the main thread can execute pending signal handlers; the worker, admission
        // gate and ggml abort callback observe the shared token without the GIL.
        let token = native_cancel
            .clone()
            .unwrap_or_else(|| Arc::new(crate::query_cancel::QueryCancellation::default()));
        let synthetic_token = native_cancel.is_none();
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let worker_token = Arc::clone(&token);
            let samples = &samples;
            let model_path = &model_path;
            let language = language.as_deref();
            let plan = &plan;
            scope.spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    transcribe_inner(samples, model_path, language, n_threads, plan, worker_token)
                }))
                .unwrap_or_else(|_| {
                    Err(PyRuntimeError::new_err(
                        "whisper transcription thread panicked",
                    ))
                });
                let _ = result_tx.send(result);
            });
            loop {
                match result_rx.recv_timeout(crate::query_cancel::POLL_INTERVAL) {
                    Ok(result) => {
                        // A synthetic token is owned entirely by this call: restore the original
                        // signal exception in place of the worker's generic cancellation. A
                        // caller-provided token leaves rehydration to its owning boundary.
                        if synthetic_token && token.is_cancelled() {
                            return Err(token.take_pyerr());
                        }
                        return result;
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        if token.is_cancelled() {
                            continue; // the abort callback is stopping the worker; await its result
                        }
                        match crate::query_cancel::poll_python(cancel_check.as_ref()) {
                            Ok(Some(cause)) => token.cancel_with(cause),
                            Ok(None) => {}
                            // The token carries the original exception (KeyboardInterrupt or a
                            // custom handler's); the worker aborts at the next ggml callback and
                            // the result arms above surface it.
                            Err(error) => {
                                Python::attach(|py| token.cancel_with_pyerr(py, &error));
                            }
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        return Err(PyRuntimeError::new_err(
                            "whisper transcription thread exited without a result",
                        ));
                    }
                }
            }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_waiters_preserve_single_loader_per_key() {
        static REGISTRY: LazyLock<WhisperResidentRegistry> =
            LazyLock::new(WhisperResidentRegistry::new);
        use std::sync::atomic::AtomicUsize;
        use std::time::Duration;

        {
            let mut state = REGISTRY.state.lock().unwrap();
            for slot in 0..MAX_WHISPER_MODELS {
                state.loading.insert(format!("occupied-{slot}"));
            }
        }
        let barrier = Arc::new(std::sync::Barrier::new(13));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let workers: Vec<_> = (0..12)
            .map(|_| {
                let barrier = barrier.clone();
                let active = active.clone();
                let peak = peak.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    let result = REGISTRY.get_or_load("shared", || {
                        let count = active.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(count, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(10));
                        active.fetch_sub(1, Ordering::SeqCst);
                        Err::<WhisperContext, _>("synthetic load failure")
                    });
                    assert!(result.is_err());
                })
            })
            .collect();
        barrier.wait();
        // Give contenders an opportunity to reach the full-capacity wait. This is
        // a contention regression, not a timing assertion or native model load.
        std::thread::sleep(Duration::from_millis(50));
        REGISTRY.state.lock().unwrap().loading.clear();
        REGISTRY.changed.notify_all();
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(peak.load(Ordering::SeqCst), 1);
        assert!(REGISTRY.state.lock().unwrap().loading.is_empty());
    }

    #[test]
    fn default_threads_is_sane() {
        // The thread default must be nonzero and no greater than logical cores on either platform.
        let logical = std::thread::available_parallelism().map_or(1, |n| n.get()) as i32;
        let n = default_threads();
        assert!(
            (1..=logical).contains(&n),
            "thread count {n} outside 1..={logical} (the machine's logical cores)"
        );
    }

    #[test]
    fn cancelled_waiter_does_not_block_on_whisper_admission() {
        Python::initialize();
        let admission = Arc::new(StateAdmission {
            active: Mutex::new(1),
            available: Condvar::new(),
        });
        let cancellation = crate::query_cancel::QueryCancellation::default();
        cancellation.cancel();
        let error = match admission.acquire(&cancellation) {
            Ok(_) => panic!("cancelled waiter acquired whisper admission"),
            Err(error) => error,
        };
        Python::attach(|py| {
            assert!(error.is_instance_of::<crate::session::QueryCancelledError>(py));
        });
    }

    #[test]
    fn fast_cores_never_exceeds_logical() {
        // `fast_cores` counts a SUBSET of the machine's CPUs (a performance cluster, or one entry
        // per SMT sibling group). A value above the logical count means the probe read the wrong
        // key / parsed the wrong file, which would silently over-subscribe every transcription.
        let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
        if let Some(fast) = fast_cores() {
            assert!(
                fast >= 1 && fast <= logical,
                "fast_cores {fast} vs {logical}"
            );
        }
    }

    #[test]
    fn only_the_allowed_cpus_cores_count() {
        // A 4-core host with SMT siblings (n, n + 4).
        let siblings = |cpu: usize| Some(format!("{},{}\n", cpu % 4, cpu % 4 + 4));
        assert_eq!(distinct_cores(&[0, 1, 2, 3, 4, 5, 6, 7], siblings), Some(4));
        // Pinned to both threads of one core, then to one thread each of two cores.
        assert_eq!(distinct_cores(&[0, 4], siblings), Some(1));
        assert_eq!(distinct_cores(&[1, 2], siblings), Some(2));
        // No readable topology is "unknown", never zero.
        assert_eq!(distinct_cores(&[0, 1], |_| None), None);
        assert_eq!(distinct_cores(&[], siblings), None);
    }

    #[test]
    fn invalid_model_load_errors_without_poisoning_the_resident_cache() {
        // Real bytes with a matching content hash reach whisper.cpp context construction. Its
        // failure must surface as an error (never a panic/abort) and must not poison single-flight.
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "chowder-invalid-whisper-{}-{nonce}.bin",
            std::process::id()
        ));
        std::fs::write(&path, b"not a whisper model").unwrap();
        let model_hash = crate::content_hash::sha256_file(&path).unwrap();
        let resident_fingerprint = format!("test-invalid-resident-{nonce}");
        let plan = WhisperNativePlan {
            resident_fingerprint: resident_fingerprint.clone(),
            plan_fingerprint: format!("test-invalid-plan-{nonce}"),
            model_hash,
            use_gpu: false,
            flash_attn: false,
            gpu_device: 0,
            threads: 1,
            state_concurrency: 1,
            media_window: 1,
        };
        assert!(!RESIDENTS.peek(&resident_fingerprint));
        let err = load_model(path.to_str().unwrap(), &plan);
        std::fs::remove_file(path).ok();
        assert!(
            err.is_err(),
            "invalid model bytes must return an error, not panic"
        );
        assert!(
            !RESIDENTS.peek(&resident_fingerprint),
            "a failed context construction must not populate the resident cache"
        );
    }

    #[test]
    fn native_logging_filter_keeps_failure_diagnostics() {
        for quiet in [
            sys::ggml_log_level_GGML_LOG_LEVEL_NONE,
            sys::ggml_log_level_GGML_LOG_LEVEL_DEBUG,
            sys::ggml_log_level_GGML_LOG_LEVEL_INFO,
            // A continuation carries the tail of whatever line preceded it, so it inherits that
            // line's fate rather than being emitted on its own.
            sys::ggml_log_level_GGML_LOG_LEVEL_CONT,
        ] {
            assert!(!should_emit_native_log(quiet, false), "level {quiet}");
            assert!(should_emit_native_log(quiet, true), "verbose level {quiet}");
        }

        assert!(should_emit_native_log(
            sys::ggml_log_level_GGML_LOG_LEVEL_WARN,
            false
        ));
        assert!(should_emit_native_log(
            sys::ggml_log_level_GGML_LOG_LEVEL_ERROR,
            false
        ));
        // A severity this build has no constant for is emitted deliberately: a future ggml level
        // is likelier to be worth seeing than to be noise.
        assert!(should_emit_native_log(99, false));
    }

    #[test]
    fn model_capability_governs_language_for_both_transcription_paths() {
        for language in [None, Some(""), Some("auto"), Some("en"), Some("fr")] {
            assert_eq!(transcription_language(language, false), Some("en"));
            assert_eq!(transcription_language(language, true), language);
        }
    }
}
