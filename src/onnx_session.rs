//! One ONNX Runtime session-configuration authority for Chowder's native PDF models.
//!
//! Python resolves Engine-owned configuration against each model's measured provider policy and
//! passes a canonical JSON plan.  Every model uses the helpers here for session options/provider
//! registration and includes that JSON in its cache key.  This prevents the old failure mode where
//! a process-global session loaded by one Engine silently served another Engine with different
//! settings.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::CStr;
use std::path::Path;
use std::ptr;
use std::sync::{LazyLock, Mutex, OnceLock};

use ort::execution_providers::{
    ArbitrarilyConfigurableExecutionProvider, ExecutionProviderDispatch,
};
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::Session;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

const CPU: &str = "CPUExecutionProvider";
const CUDA: &str = "CUDAExecutionProvider";
const COREML: &str = "CoreMLExecutionProvider";
/// Per-session CUDA arena cap (bytes); see `cuda_provider_options`.
const CUDA_SESSION_MEM_LIMIT: u64 = 3 * 1024 * 1024 * 1024;
/// Intra-op threads of a CUDA-placed session the caller gave no `intra_op_num_threads`; see
/// `intra_op_threads`.
const CUDA_SESSION_INTRA_OP_THREADS: usize = 1;

#[derive(Serialize)]
struct NativeOnnxRuntimeIdentity {
    version: String,
    build_info: String,
    available_providers: Vec<String>,
    /// The file the loaded ONNX Runtime API lives in, as the dynamic loader reports it.
    library_path: Option<String>,
}

/// The ONNX Runtime library Python chose before the first native use; see
/// `configure_onnx_runtime_library`.
static CONFIGURED_LIBRARY: OnceLock<String> = OnceLock::new();

/// The library `ort` loads: the configured choice, else `ORT_DYLIB_PATH`.
fn selected_library() -> Option<String> {
    CONFIGURED_LIBRARY
        .get()
        .cloned()
        .or_else(|| std::env::var("ORT_DYLIB_PATH").ok())
}

/// Make native sessions load `path` instead of `ORT_DYLIB_PATH`, without mutating the process
/// environment (detached native threads may be reading it). Must run before the first ONNX
/// Runtime use: the library is process-frozen once loaded, and a later call cannot replace it.
/// `onnx_runtime_identity` reports the library actually loaded, so a call that came too late is
/// visible rather than assumed. Choosing a second, different library is an error.
#[pyfunction]
pub(crate) fn configure_onnx_runtime_library(path: String) -> PyResult<()> {
    let configured = CONFIGURED_LIBRARY.get_or_init(|| path.clone());
    if *configured != path {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "ONNX Runtime library already configured as {configured:?}; cannot switch to {path:?}"
        )));
    }
    // Sets ort's library path unless ort already resolved one; the environment builder itself is
    // not committed, so the default environment is unchanged.
    let _ = ort::init_from(path);
    Ok(())
}

/// The file containing the loaded ONNX Runtime API table.
#[cfg(unix)]
fn loaded_library_path(api: &ort::sys::OrtApi) -> Option<String> {
    // SAFETY: `api` points into the loaded ONNX Runtime image for the process lifetime; dladdr only
    // reads loader metadata, and `dli_fname` is copied before returning.
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    let found = unsafe { libc::dladdr(ptr::from_ref(api).cast(), &mut info) };
    if found == 0 || info.dli_fname.is_null() {
        return None;
    }
    Some(
        unsafe { CStr::from_ptr(info.dli_fname) }
            .to_string_lossy()
            .into_owned(),
    )
}

#[cfg(not(unix))]
fn loaded_library_path(_api: &ort::sys::OrtApi) -> Option<String> {
    None
}

fn runtime_version(path: &str) -> Result<String, String> {
    type OrtGetApiBase = unsafe extern "C" fn() -> *const ort::sys::OrtApiBase;

    // SAFETY: the caller-provided path is opened read-only by the platform dynamic loader. The
    // symbol and returned struct are ONNX Runtime's stable C ABI; every pointer is checked before
    // dereferencing and the version string is copied before the temporary handle is dropped.
    let library = unsafe { libloading::Library::new(path) }
        .map_err(|error| format!("load ONNX Runtime library {path:?}: {error}"))?;
    let get_api_base = unsafe {
        library
            .get::<OrtGetApiBase>(b"OrtGetApiBase\0")
            .map_err(|error| format!("resolve OrtGetApiBase from {path:?}: {error}"))?
    };
    let base = unsafe { get_api_base() };
    if base.is_null() {
        return Err(format!("OrtGetApiBase from {path:?} returned null"));
    }
    let raw = unsafe { ((*base).GetVersionString)() };
    if raw.is_null() {
        return Err(format!("GetVersionString from {path:?} returned null"));
    }
    Ok(unsafe { CStr::from_ptr(raw) }
        .to_string_lossy()
        .into_owned())
}

fn ort_status_error(api: &ort::sys::OrtApi, status: ort::sys::OrtStatusPtr) -> Option<String> {
    if status.0.is_null() {
        return None;
    }
    let raw = unsafe { (api.GetErrorMessage)(status.0) };
    let message = if raw.is_null() {
        "unknown ONNX Runtime error".to_string()
    } else {
        unsafe { CStr::from_ptr(raw) }
            .to_string_lossy()
            .into_owned()
    };
    unsafe { (api.ReleaseStatus)(status.0) };
    Some(message)
}

fn native_available_providers(api: &ort::sys::OrtApi) -> Result<Vec<String>, String> {
    let mut providers = ptr::null_mut();
    let mut provider_count = 0;
    let status = unsafe { (api.GetAvailableProviders)(&mut providers, &mut provider_count) };
    if let Some(error) = ort_status_error(api, status) {
        return Err(format!("list ONNX Runtime providers: {error}"));
    }
    if providers.is_null() || provider_count < 0 {
        return Err("ONNX Runtime returned an invalid provider list".into());
    }

    let mut values = Vec::with_capacity(provider_count as usize);
    for index in 0..provider_count {
        let raw = unsafe { *providers.offset(index as isize) };
        if raw.is_null() {
            let release = unsafe { (api.ReleaseAvailableProviders)(providers, provider_count) };
            let _ = ort_status_error(api, release);
            return Err("ONNX Runtime returned a null provider name".into());
        }
        values.push(
            unsafe { CStr::from_ptr(raw) }
                .to_string_lossy()
                .into_owned(),
        );
    }
    let release = unsafe { (api.ReleaseAvailableProviders)(providers, provider_count) };
    if let Some(error) = ort_status_error(api, release) {
        return Err(format!("release ONNX Runtime provider list: {error}"));
    }
    Ok(values)
}

/// Describe the exact dynamic library used by native ``ort`` sessions. Python planning consumes
/// this instead of interrogating the separately importable ``onnxruntime`` extension, which may be
/// a different build when ``ORT_DYLIB_PATH`` points at a custom CUDA runtime or Chowder selected
/// its managed CUDA runtime.
#[pyfunction]
pub(crate) fn onnx_runtime_identity() -> PyResult<String> {
    let path = selected_library().ok_or_else(|| {
        pyo3::exceptions::PyRuntimeError::new_err(
            "ORT_DYLIB_PATH is not configured; import chowder before resolving ONNX Runtime",
        )
    })?;
    // Opening the selected library first turns a missing or foreign file into an error rather
    // than a panic inside `ort::api()`.
    let selected_version =
        runtime_version(&path).map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let api = ort::api();
    // Report the library that actually loaded, which is `path` unless ONNX Runtime was loaded
    // before a later `configure_onnx_runtime_library` call.
    let library_path = loaded_library_path(api);
    let version = match library_path.as_deref() {
        Some(loaded) if loaded != path => {
            runtime_version(loaded).map_err(pyo3::exceptions::PyRuntimeError::new_err)?
        }
        _ => selected_version,
    };
    let build_raw = unsafe { (api.GetBuildInfoString)() };
    let build_info = if build_raw.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(build_raw) }
            .to_string_lossy()
            .into_owned()
    };
    let available_providers =
        native_available_providers(api).map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    serde_json::to_string(&NativeOnnxRuntimeIdentity {
        version,
        build_info,
        available_providers,
        library_path,
    })
    .map_err(|error| {
        pyo3::exceptions::PyRuntimeError::new_err(format!(
            "serialize ONNX Runtime identity: {error}"
        ))
    })
}

#[derive(Clone, Debug, Deserialize)]
struct OnnxPlanIdentity {
    operation: String,
    workload: String,
    fingerprint: String,
    session_concurrency: usize,
    stage_window: usize,
    batch_size: Option<usize>,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct OnnxSessionConfig {
    providers: Vec<String>,
    #[serde(default)]
    provider_options: BTreeMap<String, BTreeMap<String, Value>>,
    #[serde(default)]
    explicit_providers: bool,
    intra_op_num_threads: Option<usize>,
    inter_op_num_threads: Option<usize>,
    execution_mode: Option<String>,
    graph_optimization_level: Option<String>,
    #[serde(default)]
    plan: Option<OnnxPlanIdentity>,
}

#[derive(Serialize)]
struct OnnxSessionCacheKey<'a> {
    providers: &'a [String],
    provider_options: &'a BTreeMap<String, BTreeMap<String, Value>>,
    explicit_providers: bool,
    intra_op_num_threads: Option<usize>,
    inter_op_num_threads: Option<usize>,
    execution_mode: Option<&'a str>,
    graph_optimization_level: Option<&'a str>,
}

impl Default for OnnxSessionConfig {
    fn default() -> Self {
        Self {
            providers: vec![CPU.into()],
            provider_options: BTreeMap::new(),
            explicit_providers: false,
            intra_op_num_threads: None,
            inter_op_num_threads: None,
            execution_mode: None,
            graph_optimization_level: None,
            plan: None,
        }
    }
}

impl OnnxSessionConfig {
    /// The launch plan's native session concurrency for this workload — how many sessions a model
    /// pool may hold for one configuration. One without a plan (tests, direct construction).
    pub(crate) fn session_concurrency(&self) -> usize {
        self.plan
            .as_ref()
            .map(|plan| plan.session_concurrency.max(1))
            .unwrap_or(1)
    }

    pub(crate) fn parse(value: Option<&str>) -> Result<Self, String> {
        let config = match value {
            Some(value) => serde_json::from_str(value)
                .map_err(|error| format!("invalid ONNX Runtime configuration: {error}"))?,
            None => Self::default(),
        };
        config.validate()?;
        Ok(config)
    }

    pub(crate) fn parse_for(value: Option<&str>, expected_workload: &str) -> Result<Self, String> {
        let config = Self::parse(value)?;
        if let Some(plan) = &config.plan {
            if plan.operation != "read_documents" {
                return Err(format!(
                    "ONNX plan operation {:?} cannot configure read_documents",
                    plan.operation
                ));
            }
            if plan.workload != expected_workload {
                return Err(format!(
                    "ONNX plan workload {:?} cannot configure {expected_workload:?}",
                    plan.workload
                ));
            }
        }
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.providers.is_empty() {
            return Err("ONNX Runtime providers must not be empty".into());
        }
        let mut unique = BTreeSet::new();
        for (index, provider) in self.providers.iter().enumerate() {
            if !matches!(provider.as_str(), CPU | CUDA | COREML) {
                return Err(format!("unsupported ONNX Runtime provider {provider:?}"));
            }
            if provider == CPU && index + 1 != self.providers.len() {
                return Err("CPUExecutionProvider must be the last provider".into());
            }
            if !unique.insert(provider) {
                return Err(format!(
                    "ONNX Runtime providers contains duplicate {provider:?}"
                ));
            }
        }
        for provider in self.provider_options.keys() {
            if !unique.contains(provider) {
                return Err(format!(
                    "ONNX Runtime provider_options contains unselected provider {provider:?}"
                ));
            }
        }
        if let Some(plan) = &self.plan {
            if plan.operation.is_empty() || plan.workload.is_empty() || plan.fingerprint.is_empty()
            {
                return Err("ONNX plan identity fields must not be empty".into());
            }
            if plan.session_concurrency == 0 || plan.stage_window == 0 || plan.batch_size == Some(0)
            {
                return Err("ONNX plan scheduling values must be positive".into());
            }
        }
        Ok(())
    }

    pub(crate) fn providers(&self) -> &[String] {
        &self.providers
    }

    /// The launch plan's batch size for this workload, if it batches.
    pub(crate) fn batch_size(&self) -> Option<usize> {
        self.plan.as_ref().and_then(|plan| plan.batch_size)
    }

    /// How many identical shared sessions a pool may hold for this configuration: the plan's
    /// session concurrency on an accelerator, one on CPU (a second CPU session would only split
    /// the same cores). Every shared session is an identical copy, so the count chooses only how
    /// many session locks concurrent runs spread across, never a result.
    pub(crate) fn shared_sessions(&self) -> usize {
        let accelerated = self
            .providers
            .first()
            .is_some_and(|p| p != "CPUExecutionProvider");
        if accelerated {
            self.session_concurrency()
        } else {
            1
        }
    }

    pub(crate) fn explicit_providers(&self) -> bool {
        self.explicit_providers
    }

    fn options(&self, provider: &str) -> impl Iterator<Item = (&str, &Value)> {
        self.provider_options
            .get(provider)
            .into_iter()
            .flat_map(|options| options.iter().map(|(key, value)| (key.as_str(), value)))
    }

    pub(crate) fn cache_key(&self) -> Result<String, String> {
        // Plan identity and scheduling metadata do not change the native ORT Session. Provider
        // strictness does: explicit requests register execution providers with error-on-failure,
        // while automatic policy permits its measured fallback path. A strict caller must never
        // inherit a leniently constructed session from the process cache.
        serde_json::to_string(&OnnxSessionCacheKey {
            providers: &self.providers,
            provider_options: &self.provider_options,
            explicit_providers: self.explicit_providers,
            intra_op_num_threads: self.intra_op_num_threads,
            inter_op_num_threads: self.inter_op_num_threads,
            execution_mode: self.execution_mode.as_deref(),
            graph_optimization_level: self.graph_optimization_level.as_deref(),
        })
        .map_err(|error| format!("serialize ONNX Runtime session cache key: {error}"))
    }

    fn effective_provider(&self) -> Option<String> {
        match self.providers.as_slice() {
            [provider] => Some(provider.clone()),
            [provider, fallback] if fallback == CPU && provider != CPU => None,
            _ => None,
        }
    }

    /// Preserve explicit provider constraints when a session requires a CPU retry.
    fn cpu_retry_config(&self) -> Option<Self> {
        if !self.providers.iter().any(|provider| provider != CPU)
            || (self.explicit_providers && !self.providers.iter().any(|provider| provider == CPU))
        {
            return None;
        }
        Some(Self {
            providers: vec![CPU.into()],
            provider_options: self
                .provider_options
                .iter()
                .filter(|(provider, _)| provider.as_str() == CPU)
                .map(|(provider, options)| (provider.clone(), options.clone()))
                .collect(),
            ..self.clone()
        })
    }
}

#[derive(Clone, Debug, Serialize)]
struct EffectiveOnnxSession {
    operation: String,
    workload: String,
    fingerprint: String,
    state: &'static str,
    providers: Vec<String>,
    effective_provider: Option<String>,
    provider_evidence: &'static str,
    session_concurrency: usize,
    stage_window: usize,
    batch_size: Option<usize>,
    fallback_reason: Option<String>,
}

const MAX_EFFECTIVE_SESSION_RECORDS: usize = 32;

/// Session-owned execution evidence, combined only after successful inference.
#[derive(Clone, Debug)]
pub(crate) struct OnnxEvidence {
    provider: Option<String>,
    fallback_reason: Option<String>,
    /// Whether the session runs with the CUDA execution provider registered: requested, and
    /// neither skipped by a lenient registration failure nor replaced by a CPU retry.
    cuda: bool,
}

impl OnnxEvidence {
    fn configured(config: &OnnxSessionConfig) -> Self {
        Self {
            // Accelerator registration does not prove which graph nodes ran there.
            provider: (config.providers.as_slice() == [CPU]).then(|| CPU.into()),
            fallback_reason: None,
            cuda: config.providers.iter().any(|provider| provider == CUDA),
        }
    }

    /// Whether the session that produced this evidence runs with CUDA registered. Per-shape cuDNN
    /// plan state exists only then.
    pub(crate) fn cuda(&self) -> bool {
        self.cuda
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        if self.provider != other.provider {
            self.provider = None;
        }
        self.cuda &= other.cuda;
        // One representative failure is sufficient; do not accumulate per-crop diagnostics.
        if self.fallback_reason.is_none() {
            self.fallback_reason = other.fallback_reason.clone();
        }
    }

    pub(crate) fn record(&self, config: &OnnxSessionConfig) {
        record_evidence(config, self.provider.clone(), self.fallback_reason.clone());
    }
}

pub(crate) struct OnnxOutput<T> {
    pub(crate) value: T,
    pub(crate) evidence: OnnxEvidence,
}

#[derive(Default)]
struct EffectiveSessionRegistry {
    records: BTreeMap<String, EffectiveOnnxSession>,
    insertion_order: VecDeque<String>,
}

static EFFECTIVE_SESSIONS: LazyLock<Mutex<EffectiveSessionRegistry>> =
    LazyLock::new(|| Mutex::new(EffectiveSessionRegistry::default()));

/// Record capability only after a real workload inference succeeded.  A constructed session is
/// not enough: accelerator providers can accept a graph and then fail on the first run.
pub(crate) fn record_effective(
    config: &OnnxSessionConfig,
    effective_provider: Option<&str>,
    fallback_reason: Option<String>,
) {
    let exact_provider = effective_provider
        .map(str::to_string)
        .or_else(|| config.effective_provider());
    record_evidence(config, exact_provider, fallback_reason);
}

fn record_evidence(
    config: &OnnxSessionConfig,
    exact_provider: Option<String>,
    fallback_reason: Option<String>,
) {
    let Some(plan) = &config.plan else {
        return;
    };
    let evidence = if exact_provider.is_some() {
        "successful_workload_inference"
    } else {
        "successful_workload_inference_provider_partition_unknown"
    };
    let mut registry = EFFECTIVE_SESSIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    registry
        .insertion_order
        .retain(|fingerprint| fingerprint != &plan.fingerprint);
    registry.insertion_order.push_back(plan.fingerprint.clone());
    registry.records.insert(
        plan.fingerprint.clone(),
        EffectiveOnnxSession {
            operation: plan.operation.clone(),
            workload: plan.workload.clone(),
            fingerprint: plan.fingerprint.clone(),
            state: "effective",
            providers: config.providers.clone(),
            effective_provider: exact_provider,
            provider_evidence: evidence,
            session_concurrency: plan.session_concurrency,
            stage_window: plan.stage_window,
            batch_size: plan.batch_size,
            fallback_reason,
        },
    );
    while registry.records.len() > MAX_EFFECTIVE_SESSION_RECORDS {
        if let Some(oldest) = registry.insertion_order.pop_front() {
            registry.records.remove(&oldest);
        }
    }
}

#[pyfunction]
pub(crate) fn onnx_runtime_status() -> PyResult<String> {
    let registry = EFFECTIVE_SESSIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let records: Vec<_> = registry.records.values().cloned().collect();
    serde_json::to_string(&records).map_err(|error| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("serialize ONNX Runtime status: {error}"))
    })
}

fn option_string(value: &Value) -> Result<String, String> {
    match value {
        Value::String(value) => Ok(value.clone()),
        Value::Bool(value) => Ok(if *value { "1" } else { "0" }.into()),
        Value::Number(value) => Ok(value.to_string()),
        _ => Err(format!(
            "ONNX Runtime provider option values must be scalar, got {value}"
        )),
    }
}

pub(crate) fn session_builder(config: &OnnxSessionConfig) -> Result<SessionBuilder, String> {
    // Create the ORT environment before registering providers: CUDA registration uses
    // its logger, while lazy initialization at session commit would happen too late.
    ort::environment::get_environment()
        .map_err(|error| format!("ONNX Runtime environment: {error}"))?;
    let mut builder = Session::builder().map_err(|error| format!("session builder: {error}"))?;
    if config.providers().iter().any(|p| p == CUDA) {
        // Disable CUDA memory patterns: per-shape whole-graph allocations accumulate across
        // OCR pools. Measured peak fell from 19.5 to 3.8 GB without meaningful slowdown.
        // ORT 1.26 cannot share a CUDA arena through CreateAndRegisterAllocatorV2.
        builder = builder
            .with_memory_pattern(false)
            .map_err(|error| format!("enable_mem_pattern=false: {error}"))?;
    }
    if let Some(threads) = intra_op_threads(config, false) {
        builder = builder
            .with_intra_threads(threads)
            .map_err(|error| format!("intra_op_num_threads={threads}: {error}"))?;
    }
    if let Some(threads) = config.inter_op_num_threads {
        builder = builder
            .with_inter_threads(threads)
            .map_err(|error| format!("inter_op_num_threads={threads}: {error}"))?;
    }
    if let Some(mode) = config.execution_mode.as_deref() {
        let parallel = match mode {
            "ORT_SEQUENTIAL" => false,
            "ORT_PARALLEL" => true,
            _ => return Err(format!("unsupported ONNX Runtime execution_mode {mode:?}")),
        };
        builder = builder
            .with_parallel_execution(parallel)
            .map_err(|error| format!("execution_mode={mode}: {error}"))?;
    }
    if let Some(level) = config.graph_optimization_level.as_deref() {
        let level = match level {
            "ORT_DISABLE_ALL" => GraphOptimizationLevel::Disable,
            "ORT_ENABLE_BASIC" => GraphOptimizationLevel::Level1,
            "ORT_ENABLE_EXTENDED" => GraphOptimizationLevel::Level2,
            "ORT_ENABLE_ALL" => GraphOptimizationLevel::Level3,
            _ => {
                return Err(format!(
                    "unsupported ONNX Runtime graph_optimization_level {level:?}"
                ));
            }
        };
        builder = builder
            .with_optimization_level(level)
            .map_err(|error| format!("graph_optimization_level: {error}"))?;
    }
    Ok(builder)
}

fn strict(
    dispatch: ExecutionProviderDispatch,
    config: &OnnxSessionConfig,
) -> ExecutionProviderDispatch {
    if config.explicit_providers {
        dispatch.error_on_failure()
    } else {
        dispatch.fail_silently()
    }
}

/// The intra-op thread count a session commits with: the caller's explicit
/// `intra_op_num_threads`, else one thread once the CUDA execution provider registered, else
/// ONNX Runtime's own default (`None`: a spinning pool sized to the host's physical cores).
///
/// ORT sizes that default pool from the whole host, ignoring the process's cpuset or CPU quota,
/// and a document parse holds about 25 CUDA sessions. On an H100 host with a 4-CPU quota that was
/// about 650 spinning threads: 97% of warm-up CPU sat in the pool's spin-wait and starved the
/// threads launching kernels, so warm-up took 39-46 s and the first pass ran at a third of steady
/// state. A CUDA-placed session runs its graph on the GPU, so one thread loses nothing measured:
/// warm-up fell to about 3 s and output stayed byte-identical.
/// CPU sessions, including a CUDA config's CPU fallback, keep ORT's pool.
fn intra_op_threads(config: &OnnxSessionConfig, cuda_placed: bool) -> Option<usize> {
    config
        .intra_op_num_threads
        .or(cuda_placed.then_some(CUDA_SESSION_INTRA_OP_THREADS))
}

/// Register the CUDA execution provider on `builder`, then apply the session defaults that hold
/// only for a CUDA-placed session. A registration failure is an error when `required`; otherwise
/// the session continues on its remaining providers and keeps the CPU defaults. Returns whether
/// CUDA registered.
pub(crate) fn with_cuda(
    mut builder: SessionBuilder,
    config: &OnnxSessionConfig,
    required: bool,
) -> Result<(SessionBuilder, bool), String> {
    use ort::execution_providers::cuda::CUDAExecutionProvider;
    use ort::execution_providers::ExecutionProvider;

    let mut provider = CUDAExecutionProvider::default();
    for (key, value) in cuda_provider_options(config)? {
        provider = provider.with_arbitrary_config(key, value);
    }
    if let Err(error) = provider.register(&mut builder) {
        if required {
            return Err(format!("CUDAExecutionProvider: {error}"));
        }
        return Ok((builder, false));
    }
    // `session_builder` already applied an explicit count; only the CUDA default remains.
    if let (None, Some(threads)) = (config.intra_op_num_threads, intra_op_threads(config, true)) {
        builder = builder
            .with_intra_threads(threads)
            .map_err(|error| format!("CUDA intra_op_num_threads={threads}: {error}"))?;
    }
    Ok((builder, true))
}

/// The CUDA execution provider options a session registers: Chowder's measured defaults, then
/// the caller's explicit provider options, which replace any default with the same key.
fn cuda_provider_options(config: &OnnxSessionConfig) -> Result<BTreeMap<String, String>, String> {
    let mut options = BTreeMap::from([
        // Disable maximum cuDNN workspace: concurrent shape-keyed sessions otherwise exhausted a
        // 48 GB GPU with no measured speed benefit.
        ("cudnn_conv_use_max_workspace".to_owned(), "0".to_owned()),
        // ORT's default EXHAUSTIVE search maps to cuDNN frontend heuristic mode B, which on
        // Hopper stream-captures candidate kernels whenever a conv plan is built for a new
        // shape. Concurrent sessions on other threads invalidate those captures (CUDNN_FE
        // failure 11 / err 901, cuDNN 5003, segfaults in cuCtxSynchronize), and the probing
        // cost an H100 host most of its throughput. HEURISTIC (mode A) never captures.
        ("cudnn_conv_algo_search".to_owned(), "HEURISTIC".to_owned()),
        // Bound each session arena and grow by requested size; power-of-two growth across
        // concurrent OCR pools exhausted GPU memory.
        (
            "arena_extend_strategy".to_owned(),
            "kSameAsRequested".to_owned(),
        ),
        (
            "gpu_mem_limit".to_owned(),
            CUDA_SESSION_MEM_LIMIT.to_string(),
        ),
    ]);
    for (key, value) in config.options(CUDA) {
        options.insert(key.to_owned(), option_string(value)?);
    }
    Ok(options)
}

#[cfg(target_os = "macos")]
pub(crate) fn coreml_dispatch(
    config: &OnnxSessionConfig,
    heron_cache_dir: Option<&str>,
) -> Result<ExecutionProviderDispatch, String> {
    use ort::execution_providers::coreml::{
        CoreMLComputeUnits, CoreMLExecutionProvider, CoreMLModelFormat,
    };

    let mut provider = CoreMLExecutionProvider::default();
    if heron_cache_dir.is_some() {
        // Heron's measured policy. Explicit options below deliberately win.
        provider = provider
            .with_model_format(CoreMLModelFormat::MLProgram)
            .with_compute_units(CoreMLComputeUnits::All);
        if let Some(directory) = heron_cache_dir {
            provider = provider.with_model_cache_dir(directory);
        }
    }
    for (key, value) in config.options(COREML) {
        provider = provider.with_arbitrary_config(key, option_string(value)?);
    }
    Ok(strict(provider.build(), config))
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn coreml_dispatch(
    _config: &OnnxSessionConfig,
    _heron_cache_dir: Option<&str>,
) -> Result<ExecutionProviderDispatch, String> {
    Err("CoreMLExecutionProvider is supported only on macOS".into())
}

fn cpu_dispatch(config: &OnnxSessionConfig) -> Result<Option<ExecutionProviderDispatch>, String> {
    use ort::execution_providers::cpu::CPUExecutionProvider;

    let mut use_arena = None;
    for (key, value) in config.options(CPU) {
        if key != "use_arena" {
            return Err(format!(
                "unsupported CPUExecutionProvider option {key:?}; supported: use_arena"
            ));
        }
        use_arena = Some(match value {
            Value::Bool(value) => *value,
            Value::String(value) if value == "1" || value.eq_ignore_ascii_case("true") => true,
            Value::String(value) if value == "0" || value.eq_ignore_ascii_case("false") => false,
            _ => return Err("CPUExecutionProvider use_arena must be boolean".into()),
        });
    }
    Ok(use_arena.map(|enabled| {
        strict(
            CPUExecutionProvider::default()
                .with_arena_allocator(enabled)
                .build(),
            config,
        )
    }))
}

pub(crate) fn cpu_builder(config: &OnnxSessionConfig) -> Result<SessionBuilder, String> {
    let mut builder = session_builder(config)?;
    if let Some(provider) = cpu_dispatch(config)? {
        builder = builder
            .with_execution_providers([provider])
            .map_err(|error| format!("CPUExecutionProvider: {error}"))?;
    }
    Ok(builder)
}

/// The builder for `config`'s providers in priority order, and whether CUDA registered on it.
pub(crate) fn configured_builder(
    config: &OnnxSessionConfig,
    heron_cache_dir: Option<&str>,
) -> Result<(SessionBuilder, bool), String> {
    let mut builder = session_builder(config)?;
    let mut cuda = false;
    // Register one provider at a time, in priority order, so CUDA's session defaults follow
    // CUDA's own registration rather than its mere presence in the list.
    for provider in config.providers() {
        let dispatch = match provider.as_str() {
            CUDA => {
                (builder, cuda) = with_cuda(builder, config, config.explicit_providers)?;
                continue;
            }
            COREML => coreml_dispatch(config, heron_cache_dir)?,
            CPU => match cpu_dispatch(config)? {
                Some(provider) => provider,
                None => continue,
            },
            _ => unreachable!("validated provider"),
        };
        builder = builder
            .with_execution_providers([dispatch])
            .map_err(|error| format!("execution providers: {error}"))?;
    }
    Ok((builder, cuda))
}

/// Build a session for `config`, retrying on CPU only when the provider policy permits it.
///
/// Automatic selection permits CPU recovery after accelerated graph construction fails.
/// An explicit provider list permits it only when CPU is listed, matching Heron's contract.
/// Provider registration errors still propagate directly; this retry handles graph commit errors.
pub(crate) fn load_session(
    path: &str,
    config: &OnnxSessionConfig,
) -> Result<(Session, OnnxEvidence), String> {
    let (builder, cuda) = configured_builder(config, None)?;
    let error = match builder.commit_from_file(Path::new(path)) {
        Ok(session) => {
            let evidence = OnnxEvidence {
                cuda,
                ..OnnxEvidence::configured(config)
            };
            return Ok((session, evidence));
        }
        Err(error) => format!("load {path}: {error}"),
    };
    let Some(cpu_config) = config.cpu_retry_config() else {
        return Err(error);
    };
    eprintln!(
        "chowder: ONNX session {path} failed to build on {:?}; retrying on CPU: {error}",
        config.providers()
    );
    configured_builder(&cpu_config, None)?
        .0
        .commit_from_file(Path::new(path))
        .map_err(|cpu_error| format!("{error}; CPU retry failed: load {path}: {cpu_error}"))
        .map(|session| {
            (
                session,
                OnnxEvidence {
                    provider: Some(CPU.into()),
                    fallback_reason: Some(error),
                    cuda: false,
                },
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn identity_names_the_library_the_loaded_api_lives_in() {
        let Ok(expected) = std::env::var("ORT_DYLIB_PATH") else {
            return;
        };
        let loaded = loaded_library_path(ort::api()).expect("dladdr finds the ONNX Runtime image");
        assert_eq!(
            Path::new(&loaded).canonicalize().unwrap(),
            Path::new(&expected).canonicalize().unwrap()
        );
    }

    #[test]
    fn successful_session_evidence_overrides_requested_provider() {
        let config = OnnxSessionConfig::parse(Some(
            r#"{
            "providers":["CUDAExecutionProvider"],
            "plan":{"operation":"read_documents","workload":"document_ocr",
                "fingerprint":"session-evidence-test","session_concurrency":1,
                "stage_window":1,"batch_size":null}
        }"#,
        ))
        .unwrap();
        let accelerator = OnnxEvidence::configured(&config);
        assert!(accelerator.provider.is_none());
        let cpu = OnnxEvidence {
            provider: Some(CPU.into()),
            fallback_reason: Some("synthetic accelerated commit failure".into()),
            cuda: false,
        };
        cpu.record(&config);
        let status: Vec<Value> = serde_json::from_str(&onnx_runtime_status().unwrap()).unwrap();
        let record = status
            .iter()
            .find(|r| r["fingerprint"] == "session-evidence-test")
            .unwrap();
        assert_eq!(record["effective_provider"], CPU);
        assert_eq!(
            record["fallback_reason"],
            "synthetic accelerated commit failure"
        );

        let mut mixed = cpu.clone();
        mixed.merge(&accelerator);
        mixed.record(&config);
        let status: Vec<Value> = serde_json::from_str(&onnx_runtime_status().unwrap()).unwrap();
        let record = status
            .iter()
            .find(|r| r["fingerprint"] == "session-evidence-test")
            .unwrap();
        assert!(record["effective_provider"].is_null());
        assert_eq!(
            record["provider_evidence"],
            "successful_workload_inference_provider_partition_unknown"
        );
        assert_eq!(
            record["fallback_reason"],
            "synthetic accelerated commit failure"
        );
        for _ in 0..1024 {
            mixed.merge(&cpu);
        }
        assert!(mixed.provider.is_none());
        assert_eq!(mixed.fallback_reason, cpu.fallback_reason);
        let mut all_cpu = cpu.clone();
        all_cpu.merge(&OnnxEvidence::configured(&OnnxSessionConfig::default()));
        assert_eq!(all_cpu.provider.as_deref(), Some(CPU));
    }

    #[test]
    fn evidence_reports_cuda_only_for_sessions_that_run_on_it() {
        let cuda = OnnxSessionConfig {
            providers: vec![CUDA.into(), CPU.into()],
            ..Default::default()
        };
        assert!(OnnxEvidence::configured(&cuda).cuda());
        assert!(!OnnxEvidence::configured(&OnnxSessionConfig::default()).cuda());
        let skipped = OnnxEvidence {
            cuda: false,
            ..OnnxEvidence::configured(&cuda)
        };
        let mut merged = OnnxEvidence::configured(&cuda);
        merged.merge(&skipped);
        assert!(
            !merged.cuda(),
            "merged evidence is CUDA only if every session was"
        );
    }

    #[test]
    fn cpu_retry_preserves_explicit_provider_constraints() {
        for accelerator in [CUDA, COREML] {
            let explicit = OnnxSessionConfig {
                providers: vec![accelerator.into()],
                explicit_providers: true,
                ..Default::default()
            };
            assert!(explicit.cpu_retry_config().is_none());
            let automatic = OnnxSessionConfig {
                explicit_providers: false,
                ..explicit.clone()
            };
            assert_eq!(automatic.cpu_retry_config().unwrap().providers(), [CPU]);
            let listed_cpu = OnnxSessionConfig {
                providers: vec![accelerator.into(), CPU.into()],
                provider_options: BTreeMap::from([
                    (
                        accelerator.into(),
                        BTreeMap::from([("device_id".into(), Value::from(0))]),
                    ),
                    (
                        CPU.into(),
                        BTreeMap::from([("use_arena".into(), Value::from(false))]),
                    ),
                ]),
                intra_op_num_threads: Some(2),
                ..explicit
            };
            let retry = listed_cpu.cpu_retry_config().unwrap();
            assert_eq!(retry.providers(), [CPU]);
            assert!(retry.explicit_providers());
            assert_eq!(retry.intra_op_num_threads, Some(2));
            assert_eq!(retry.provider_options.len(), 1);
            assert_eq!(retry.provider_options[CPU]["use_arena"], Value::from(false));
        }
        assert!(OnnxSessionConfig::default().cpu_retry_config().is_none());
    }

    #[test]
    fn parses_canonical_session_configuration() {
        let raw = r#"{
            "providers":["CUDAExecutionProvider","CPUExecutionProvider"],
            "provider_options":{"CUDAExecutionProvider":{"device_id":1}},
            "explicit_providers":true,
            "intra_op_num_threads":2,
            "inter_op_num_threads":1,
            "execution_mode":"ORT_PARALLEL",
            "graph_optimization_level":"ORT_ENABLE_EXTENDED"
        }"#;
        let config = OnnxSessionConfig::parse(Some(raw)).unwrap();

        assert_eq!(
            config.providers(),
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
        );
        assert!(config.explicit_providers());
        let cache_key = config.cache_key().unwrap();
        assert!(cache_key.contains(r#""explicit_providers":true"#));
        assert!(!cache_key.contains("plan"));

        let same_session_with_plan = OnnxSessionConfig::parse(Some(
            r#"{
                "providers":["CUDAExecutionProvider","CPUExecutionProvider"],
                "provider_options":{"CUDAExecutionProvider":{"device_id":1}},
                "explicit_providers":true,
                "intra_op_num_threads":2,
                "inter_op_num_threads":1,
                "execution_mode":"ORT_PARALLEL",
                "graph_optimization_level":"ORT_ENABLE_EXTENDED",
                "plan":{"operation":"read_documents","workload":"document_layout",
                        "fingerprint":"different-plan","session_concurrency":1,
                        "stage_window":1,"batch_size":null}
            }"#,
        ))
        .unwrap();
        assert_eq!(same_session_with_plan.cache_key().unwrap(), cache_key);

        let lenient_provider_registration = OnnxSessionConfig::parse(Some(
            r#"{"providers":["CUDAExecutionProvider","CPUExecutionProvider"],
                "provider_options":{"CUDAExecutionProvider":{"device_id":1}},
                "intra_op_num_threads":2,
                "inter_op_num_threads":1,
                "execution_mode":"ORT_PARALLEL",
                "graph_optimization_level":"ORT_ENABLE_EXTENDED"}"#,
        ))
        .unwrap();
        assert_ne!(
            lenient_provider_registration.cache_key().unwrap(),
            cache_key
        );

        let different_threads = OnnxSessionConfig::parse(Some(
            r#"{"providers":["CUDAExecutionProvider","CPUExecutionProvider"],
                "provider_options":{"CUDAExecutionProvider":{"device_id":1}},
                "intra_op_num_threads":4}"#,
        ))
        .unwrap();
        assert_ne!(different_threads.cache_key().unwrap(), cache_key);
    }

    #[test]
    fn rejects_cpu_before_a_higher_priority_provider() {
        let error = OnnxSessionConfig::parse(Some(
            r#"{"providers":["CPUExecutionProvider","CUDAExecutionProvider"]}"#,
        ))
        .unwrap_err();
        assert!(error.contains("CPUExecutionProvider must be the last"));
    }

    #[test]
    fn reports_effective_state_only_for_an_exact_successful_plan() {
        let raw = r#"{
            "providers":["CPUExecutionProvider"],
            "plan":{
                "operation":"read_documents",
                "workload":"document_triage",
                "fingerprint":"native-status-test",
                "session_concurrency":1,
                "stage_window":1,
                "batch_size":32
            }
        }"#;
        let config = OnnxSessionConfig::parse(Some(raw)).unwrap();
        record_effective(&config, Some(CPU), None);

        let status: Vec<serde_json::Value> =
            serde_json::from_str(&onnx_runtime_status().unwrap()).unwrap();
        let record = status
            .iter()
            .find(|record| record["fingerprint"] == "native-status-test")
            .unwrap();
        assert_eq!(record["state"], "effective");
        assert_eq!(record["effective_provider"], CPU);
        assert_eq!(record["batch_size"], 32);
    }

    #[test]
    fn rejects_cross_workload_plan_drift() {
        let raw = r#"{
            "providers":["CPUExecutionProvider"],
            "plan":{
                "operation":"read_documents",
                "workload":"document_layout",
                "fingerprint":"wrong-workload",
                "session_concurrency":1,
                "stage_window":1,
                "batch_size":null
            }
        }"#;

        let error = OnnxSessionConfig::parse_for(Some(raw), "document_triage").unwrap_err();
        assert!(error.contains("document_layout"));
        assert!(error.contains("document_triage"));
    }

    #[test]
    fn shared_sessions_follow_the_plan_only_on_an_accelerator() {
        let config = |provider: &str, sessions: usize| {
            OnnxSessionConfig::parse(Some(&format!(
                r#"{{"providers":["{provider}"],"plan":{{"operation":"read_documents",
                "workload":"document_ocr","fingerprint":"slot-test",
                "session_concurrency":{sessions},"stage_window":1,"batch_size":null}}}}"#
            )))
            .unwrap()
        };
        assert_eq!(config("CUDAExecutionProvider", 4).shared_sessions(), 4);
        assert_eq!(config("CUDAExecutionProvider", 1).shared_sessions(), 1);
        assert_eq!(config("CPUExecutionProvider", 4).shared_sessions(), 1);
        assert_eq!(OnnxSessionConfig::default().shared_sessions(), 1);
    }

    #[test]
    fn cuda_sessions_default_to_one_intra_op_thread_and_explicit_threads_win() {
        let config = |raw: &str| OnnxSessionConfig::parse(Some(raw)).unwrap();
        let automatic = config(r#"{"providers":["CUDAExecutionProvider","CPUExecutionProvider"]}"#);
        assert_eq!(intra_op_threads(&automatic, true), Some(1));
        // The helper's CPU answer for the same config, which the CPU paths (a lenient CUDA
        // registration failure, the CPU retry, heron's CPU build) get via `session_builder`.
        assert_eq!(intra_op_threads(&automatic, false), None);
        let retry = automatic.cpu_retry_config().unwrap();
        assert_eq!(retry.providers(), [CPU]);
        assert_eq!(intra_op_threads(&retry, false), None);

        let explicit =
            config(r#"{"providers":["CUDAExecutionProvider"],"intra_op_num_threads":8}"#);
        assert_eq!(intra_op_threads(&explicit, true), Some(8));
        assert_eq!(intra_op_threads(&explicit, false), Some(8));
    }

    #[test]
    fn cpu_sessions_keep_the_onnx_runtime_thread_default() {
        assert_eq!(intra_op_threads(&OnnxSessionConfig::default(), false), None);
        let explicit = OnnxSessionConfig::parse(Some(
            r#"{"providers":["CPUExecutionProvider"],"intra_op_num_threads":3}"#,
        ))
        .unwrap();
        assert_eq!(intra_op_threads(&explicit, false), Some(3));
    }

    #[test]
    fn cuda_defaults_yield_to_explicit_provider_options() {
        let defaults = cuda_provider_options(
            &OnnxSessionConfig::parse(Some(r#"{"providers":["CUDAExecutionProvider"]}"#)).unwrap(),
        )
        .unwrap();
        assert_eq!(defaults["cudnn_conv_algo_search"], "HEURISTIC");
        assert_eq!(defaults["cudnn_conv_use_max_workspace"], "0");
        assert_eq!(defaults["arena_extend_strategy"], "kSameAsRequested");
        assert_eq!(
            defaults["gpu_mem_limit"],
            CUDA_SESSION_MEM_LIMIT.to_string()
        );

        let explicit = cuda_provider_options(
            &OnnxSessionConfig::parse(Some(
                r#"{"providers":["CUDAExecutionProvider"],
                    "provider_options":{"CUDAExecutionProvider":{
                        "cudnn_conv_algo_search":"EXHAUSTIVE",
                        "cudnn_conv_use_max_workspace":true,
                        "gpu_mem_limit":1024,
                        "device_id":1}}}"#,
            ))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(explicit["cudnn_conv_algo_search"], "EXHAUSTIVE");
        assert_eq!(explicit["cudnn_conv_use_max_workspace"], "1");
        assert_eq!(explicit["gpu_mem_limit"], "1024");
        assert_eq!(explicit["device_id"], "1");
        assert_eq!(explicit["arena_extend_strategy"], "kSameAsRequested");
    }
}
