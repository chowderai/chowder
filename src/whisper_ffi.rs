//! Safe wrapper over a **runtime-loaded** whisper.cpp.
//!
//! Chowder builds whisper.cpp itself and resolves it at runtime, exactly as it does `llama-server`
//! (`vendor/whisper-cpp/PROVENANCE.txt`). Nothing here is linked: `build.rs` generates the FFI in
//! bindgen's dynamic-loading mode, so the extension module carries no `DT_NEEDED` on whisper or
//! ggml and imports cleanly on a machine that has neither.
//!
//! The wrapper exists because the raw bindings are function pointers over raw pointers. It owns
//! three things the rest of the crate should not have to: the resolution chain, the ABI version
//! assertion, and the lifetimes of `whisper_context` / `whisper_state`.

#![allow(non_upper_case_globals, non_camel_case_types, non_snake_case)]

pub(crate) mod sys {
    #![allow(dead_code, clippy::all)]
    include!(concat!(env!("OUT_DIR"), "/whisper_ffi.rs"));
}

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::LazyLock;

/// The whisper.cpp revision `vendor/whisper-cpp/include` was taken from. The loaded runtime must
/// report this, or its struct layouts may differ from the ones compiled into this extension —
/// which is silent memory corruption, not a load error. See `vendor/whisper-cpp/PROVENANCE.txt`.
pub(crate) const WHISPER_CPP_VERSION: &str = "1.8.3";

/// Overrides the resolved runtime directory. Names a DIRECTORY: a bundle is several libraries.
pub(crate) const RUNTIME_DIR_ENV_VAR: &str = "CHOWDER_WHISPER_RUNTIME_DIR";

#[derive(Debug)]
pub(crate) enum WhisperError {
    /// No runtime resolved, or the one that did could not be loaded.
    Unavailable(String),
    /// A runtime loaded but reports a different whisper.cpp than the headers describe.
    VersionMismatch {
        expected: String,
        found: String,
    },
    /// `whisper_init_from_file_with_params` returned NULL. Deliberately a unit variant: upstream
    /// supplies no cause, and automatic CPU fallback keys on exactly this case.
    InitError,
    StateError,
    FullFailed(c_int),
    NullSegment,
}

impl std::fmt::Display for WhisperError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(why) => write!(
                f,
                "whisper.cpp runtime unavailable ({why}); set {RUNTIME_DIR_ENV_VAR} to a directory \
                 containing libwhisper, or acquire the catalog-pinned runtime"
            ),
            Self::VersionMismatch { expected, found } => write!(
                f,
                "whisper.cpp runtime is {found} but this build's headers are {expected}; the two \
                 must come from one revision"
            ),
            Self::InitError => write!(f, "whisper.cpp could not initialize the model"),
            Self::StateError => write!(f, "whisper.cpp could not create a state"),
            Self::FullFailed(code) => write!(f, "whisper.cpp inference failed (code {code})"),
            Self::NullSegment => write!(f, "whisper.cpp returned a null segment pointer"),
        }
    }
}

/// Paths Python resolved for this process, seeded once before the library is first touched.
///
/// They ride an explicit call rather than the environment for the reason llama's do: the plan
/// fingerprint and the native loader must agree by construction, and a mutable process variable
/// between the two layers breaks that. `OnceLock` because the library resolves once per process —
/// a later change could not take effect and must not appear to.
#[derive(Default, PartialEq, Eq)]
pub(crate) struct ManagedPaths {
    pub(crate) runtime_dir: Option<PathBuf>,
    pub(crate) cuda_backend: Option<PathBuf>,
}

static MANAGED: std::sync::OnceLock<ManagedPaths> = std::sync::OnceLock::new();

/// The unversioned name CMake leaves as a symlink in a build tree. A published bundle does not
/// contain it: the artifact installer creates files, not CMake's symlink chain.
#[cfg(target_os = "macos")]
const WHISPER_LIBRARY_LINK_NAME: &str = "libwhisper.dylib";
#[cfg(not(target_os = "macos"))]
const WHISPER_LIBRARY_LINK_NAME: &str = "libwhisper.so";

/// The versioned name consumers actually record (ELF `SONAME` / Mach-O install name), which is
/// what a published bundle installs and what the platform loader can search for.
#[cfg(target_os = "macos")]
const WHISPER_LIBRARY_SONAME: &str = "libwhisper.1.dylib";
#[cfg(not(target_os = "macos"))]
const WHISPER_LIBRARY_SONAME: &str = "libwhisper.so.1";

/// ggml builds its loadable backends as CMake `MODULE` libraries, which take `.so` on **every**
/// platform — macOS included, where the core libraries beside them are `SHARED` and take
/// `.dylib`. Both halves of that matter: the suffix is how the backends are found, and it is also
/// what keeps `libggml-base.0.dylib` out of `ggml_backend_load`, which is not a backend and would
/// be refused. Do not "correct" this to `.dylib` on macOS; it breaks discovery in both directions.
const BACKEND_MODULE_SUFFIX: &str = ".so";

/// ggml backend modules that are hardware accelerators, named by the token after `libggml-`. The
/// CPU registry (`libggml-cpu-*`) and BLAS both compute on the host, so neither makes a transcript
/// GPU-derived — and the transcript cache's `output_equivalence_id` is keyed on this answer, so a
/// wrong one silently serves CPU transcripts for GPU queries and vice versa.
const ACCELERATOR_BACKENDS: &[&str] = &[
    "cann", "cuda", "hip", "metal", "musa", "opencl", "sycl", "vulkan", "webgpu",
];

/// The accelerator a loadable backend file provides, or `None` for a host backend.
fn accelerator_kind(path: &std::path::Path) -> Option<&'static str> {
    let name = path.file_name()?.to_str()?;
    let token = name.strip_prefix("libggml-")?.split('.').next()?;
    ACCELERATOR_BACKENDS
        .iter()
        .copied()
        .find(|known| *known == token)
}

/// Freeze one explicit selection. Repeated identical planning is valid; a
/// conflicting selection must not receive provenance for the first runtime.
pub(crate) fn configure(paths: ManagedPaths) -> Result<(), WhisperError> {
    configure_paths(&MANAGED, paths)
}

fn configure_paths(
    selected: &std::sync::OnceLock<ManagedPaths>,
    paths: ManagedPaths,
) -> Result<(), WhisperError> {
    match selected.set(paths) {
        Ok(()) => Ok(()),
        Err(requested) if selected.get() == Some(&requested) => Ok(()),
        Err(_) => Err(WhisperError::Unavailable(
            "Whisper runtime selection is already fixed for this process; restart to change it"
                .into(),
        )),
    }
}

fn managed() -> &'static ManagedPaths {
    // `get`, never `get_or_init`: initialising here would permanently lock in the defaults the
    // first time anything consulted the chain, so a later `configure` could never take effect.
    static EMPTY: ManagedPaths = ManagedPaths {
        runtime_dir: None,
        cuda_backend: None,
    };
    MANAGED.get().unwrap_or(&EMPTY)
}

/// Accept only the directory selected by Python planning. Alternate library names within
/// that directory support explicit build trees as well as catalog bundles, not other builds.
fn candidates(runtime_dir: Option<&std::path::Path>) -> Vec<PathBuf> {
    match runtime_dir.filter(|dir| !dir.as_os_str().is_empty()) {
        Some(dir) => vec![
            dir.join(WHISPER_LIBRARY_SONAME),
            dir.join(WHISPER_LIBRARY_LINK_NAME),
        ],
        None => Vec::new(),
    }
}

/// A loaded runtime plus what registered alongside it.
pub(crate) struct Runtime {
    lib: sys::WhisperLib,
    /// Backends ggml accepted. **Zero means ggml has no devices at all**, which aborts inside
    /// whisper.cpp rather than degrading — under `GGML_BACKEND_DL` even the CPU backend is a
    /// loadable file, so this is the first thing to check when transcription dies hard.
    pub(crate) registered: usize,
    /// The accelerator backend that registered, or `None` when only host backends did. Named
    /// rather than boolean so the reported backend is derived from what actually loaded instead of
    /// guessed from the target OS.
    pub(crate) accelerator: Option<&'static str>,
}

fn load() -> Result<Runtime, WhisperError> {
    let mut last = String::from("no explicit or catalog-pinned runtime directory was resolved");
    for path in candidates(managed().runtime_dir.as_deref()) {
        // SAFETY: dlopen of a caller-designated library. Loading arbitrary code is the point; the
        // paths come from Chowder's own resolution chain, not from query input.
        let lib = match unsafe { sys::WhisperLib::new(&path) } {
            Ok(lib) => lib,
            Err(error) => {
                last = format!("{}: {error}", path.display());
                continue;
            }
        };
        let found = unsafe { version_of(&lib) };
        if found != WHISPER_CPP_VERSION {
            // Not a candidate to skip past: a runtime of the wrong revision is the one failure
            // that must be loud, because using it is memory corruption rather than an error.
            return Err(WhisperError::VersionMismatch {
                expected: WHISPER_CPP_VERSION.to_string(),
                found,
            });
        }
        // Before registration, so backend load diagnostics are filtered like everything else.
        install_log_callbacks(&lib);
        let (registered, accelerator) = register_backends(&lib, path.parent());
        if registered == 0 {
            return Err(WhisperError::Unavailable(format!(
                "{} has no loadable ggml backend modules; provide a complete runtime bundle",
                path.display()
            )));
        }
        return Ok(Runtime {
            lib,
            registered,
            accelerator,
        });
    }
    Err(WhisperError::Unavailable(last))
}

/// Register every backend beside the library, then any explicitly configured accelerator.
///
/// Order matters: ggml scores devices in registration order, and the accelerator is an addition to
/// a working CPU registry rather than a replacement for it. whisper.cpp's library never calls
/// `ggml_backend_load_all()` itself — every upstream caller is an `examples/` binary — so in
/// Chowder's process there is no application layer but Chowder.
///
/// `ggml_backend_load` takes one named file and scans nothing, which is deliberate: ggml's
/// directory-scanning entry point also reads `GGML_BACKEND_PATH`, and here the executable is the
/// Python interpreter. A scan could register whatever sits beside it — including llama's backend,
/// which is built against a different ggml behind the same `libggml-base.so.0` SONAME.
fn register_backends(
    lib: &sys::WhisperLib,
    dir: Option<&std::path::Path>,
) -> (usize, Option<&'static str>) {
    // A runtime is one complete bundle. Do not discover sibling build-tree
    // backends: they are outside the directory fingerprinted by planning.
    let mut registered = 0usize;
    let mut accelerator: Option<&'static str> = None;
    let load_one = |path: &std::path::Path| -> bool {
        let Some(text) = path.to_str().and_then(|t| CString::new(t).ok()) else {
            return false;
        };
        // SAFETY: `text` outlives the call and ggml copies what it retains; null means refused.
        !unsafe { lib.ggml_backend_load(text.as_ptr()) }.is_null()
    };
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Some(entries) = dir.and_then(|dir| std::fs::read_dir(dir).ok()) {
        paths.extend(entries.flatten().map(|entry| entry.path()).filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.starts_with("libggml-") && name.ends_with(BACKEND_MODULE_SUFFIX)
                })
        }));
    }
    // Registration order decides ggml's device order, so it must not depend on readdir order.
    paths.sort();
    paths.dedup();
    for path in paths {
        if load_one(&path) {
            registered += 1;
            // First accelerator wins, and `paths` is sorted, so the answer does not depend on
            // readdir order. A bundle carrying two accelerators is not a configuration Chowder
            // publishes; ggml would still score between them, and this only has to name one.
            accelerator = accelerator.or_else(|| accelerator_kind(&path));
        }
    }
    // Environment overrides were already resolved by Python. Re-reading them
    // here could load a different backend from the one fingerprinted by planning.
    if let Some(backend) = &managed().cuda_backend {
        if load_one(backend) {
            registered += 1;
            // This slot is CUDA by the contract of the variable that names it, so an unrecognised
            // filename here still reports CUDA rather than silently reporting a CPU-only process.
            accelerator = accelerator.or_else(|| Some(accelerator_kind(backend).unwrap_or("cuda")));
        }
    }
    (registered, accelerator)
}

unsafe fn version_of(lib: &sys::WhisperLib) -> String {
    let raw = unsafe { lib.whisper_version() };
    if raw.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(raw) }
        .to_string_lossy()
        .into_owned()
}

/// LazyLock caches the first resolution result for this process, including failure.
/// This is intentional policy even if files or dependency availability later change.
static LIB: LazyLock<Result<Runtime, String>> =
    LazyLock::new(|| load().map_err(|error| error.to_string()));

pub(crate) fn runtime() -> Result<&'static Runtime, WhisperError> {
    if MANAGED.get().is_none() {
        return Err(WhisperError::Unavailable(
            "Whisper runtime must be configured before it is loaded".into(),
        ));
    }
    LIB.as_ref()
        .map_err(|error| WhisperError::Unavailable(error.clone()))
}

pub(crate) fn lib() -> Result<&'static sys::WhisperLib, WhisperError> {
    runtime().map(|runtime| &runtime.lib)
}

/// Optional ABI: missing or partial support never calls bindgen's panic wrappers.
pub(crate) fn window_supported() -> bool {
    let Ok(lib) = lib() else { return false };
    let Ok(version) = lib.whisper_chowder_window_abi_version.as_ref() else {
        return false;
    };
    lib.whisper_chowder_next_seek_from_state.is_ok()
        && lib.whisper_chowder_checkpoint_save.is_ok()
        && lib.whisper_chowder_checkpoint_restore.is_ok()
        && lib.whisper_chowder_checkpoint_free.is_ok()
        // SAFETY: version function has no arguments; no extension struct is used yet.
        && unsafe { version() == 1 }
}

/// The accelerator backend that registered, or `None` when only host backends did or no runtime
/// resolved at all. Identity reporting must describe the process rather than fail, so an
/// unavailable runtime is `None` and never an error.
pub(crate) fn accelerator() -> Option<&'static str> {
    runtime().ok().and_then(|runtime| runtime.accelerator)
}

/// How many backends ggml accepted, or `None` when no runtime resolved.
pub(crate) fn registered_backends() -> Option<usize> {
    runtime().ok().map(|runtime| runtime.registered)
}

pub(crate) fn version() -> String {
    match lib() {
        Ok(lib) => unsafe { version_of(lib) },
        Err(_) => String::new(),
    }
}

pub(crate) fn system_info() -> String {
    let Ok(lib) = lib() else {
        return String::new();
    };
    let raw = unsafe { lib.whisper_print_system_info() };
    if raw.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(raw) }
        .to_string_lossy()
        .into_owned()
}

pub(crate) type LogCallback =
    unsafe extern "C" fn(level: sys::ggml_log_level, text: *const c_char, user_data: *mut c_void);

static LOG_CALLBACK: std::sync::OnceLock<LogCallback> = std::sync::OnceLock::new();

/// Record the diagnostics callback, to be installed when the library loads.
///
/// It deliberately does NOT resolve the library. Installing it eagerly would force resolution at
/// whatever moment logging happens to be configured — which is before Python has seeded the
/// managed paths — and resolution is once per process, so the managed rung would silently never
/// be consulted while an explicit override still appeared to work.
pub(crate) fn set_log_callbacks(callback: LogCallback) {
    let _ = LOG_CALLBACK.set(callback);
}

/// Install the recorded callback on a freshly loaded library, before anything else uses it.
fn install_log_callbacks(lib: &sys::WhisperLib) {
    let Some(callback) = LOG_CALLBACK.get() else {
        return;
    };
    // SAFETY: the callback is process-static, never unwinds, and both libraries use the same ggml
    // callback ABI.
    unsafe {
        lib.whisper_log_set(Some(*callback), std::ptr::null_mut());
        lib.ggml_log_set(Some(*callback), std::ptr::null_mut());
    }
}

/// Context construction parameters. Only the fields Chowder sets are exposed; the rest keep
/// whisper.cpp's defaults, which is what `whisper_context_default_params` is for.
pub(crate) struct ContextParams {
    pub use_gpu: bool,
    pub flash_attn: bool,
    pub gpu_device: i32,
}

/// An owned `whisper_context`.
pub(crate) struct WhisperContext {
    raw: *mut sys::whisper_context,
}

// SAFETY: whisper.cpp permits a context to be used from any one thread at a time, and per-thread
// work happens through a `whisper_state` created from it. The registry serialises state creation
// through its admission gate, so the context is never mutated concurrently.
unsafe impl Send for WhisperContext {}
unsafe impl Sync for WhisperContext {}

impl WhisperContext {
    pub(crate) fn open(model_path: &str, params: ContextParams) -> Result<Self, WhisperError> {
        let lib = lib()?;
        let path = CString::new(model_path).map_err(|_| WhisperError::InitError)?;
        // SAFETY: default params come from the library itself, so every field this build does not
        // set keeps whatever the runtime considers correct.
        let raw = unsafe {
            let mut cparams = lib.whisper_context_default_params();
            cparams.use_gpu = params.use_gpu;
            cparams.flash_attn = params.flash_attn;
            cparams.gpu_device = params.gpu_device;
            // All Chowder inference uses explicit states. Upstream's default
            // constructor otherwise retains a second, unused inference state
            // for the full residency lifetime. Keep its allocation/fallback
            // preflight, but release that temporary state immediately.
            let context = lib.whisper_init_from_file_with_params_no_state(path.as_ptr(), cparams);
            if !context.is_null() {
                let probe = lib.whisper_init_state(context);
                if probe.is_null() {
                    // Match upstream's with-state constructor: state-allocation
                    // failure is an initialization failure, eligible for the
                    // same classified CPU fallback before recording residency.
                    lib.whisper_free(context);
                    return Err(WhisperError::InitError);
                }
                lib.whisper_free_state(probe);
            }
            context
        };
        if raw.is_null() {
            return Err(WhisperError::InitError);
        }
        Ok(Self { raw })
    }

    pub(crate) fn state(&self) -> Result<WhisperState<'_>, WhisperError> {
        let lib = lib()?;
        // SAFETY: `self.raw` is a live context for the borrow's duration.
        let raw = unsafe { lib.whisper_init_state(self.raw) };
        if raw.is_null() {
            return Err(WhisperError::StateError);
        }
        Ok(WhisperState { raw, context: self })
    }

    pub(crate) fn is_multilingual(&self) -> Result<bool, WhisperError> {
        let lib = lib()?;
        // SAFETY: the context remains live throughout this read-only capability query.
        Ok(unsafe { lib.whisper_is_multilingual(self.raw) != 0 })
    }
}

impl Drop for WhisperContext {
    fn drop(&mut self) {
        if let Ok(lib) = lib() {
            // SAFETY: freed exactly once; `self.raw` came from this library and is not aliased.
            unsafe { lib.whisper_free(self.raw) };
        }
    }
}

/// Per-transcription decoder parameters. Borrowed strings must outlive the `full` call, which the
/// lifetime enforces — whisper.cpp stores the pointer rather than copying.
pub(crate) struct FullParams<'a> {
    raw: sys::whisper_full_params,
    _language: Option<CString>,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl FullParams<'_> {
    pub(crate) fn greedy() -> Result<Self, WhisperError> {
        let lib = lib()?;
        // SAFETY: the strategy discriminant comes from the generated bindings.
        let mut raw = unsafe {
            lib.whisper_full_default_params(
                sys::whisper_sampling_strategy_WHISPER_SAMPLING_GREEDY as _,
            )
        };
        raw.print_progress = false;
        raw.print_realtime = false;
        raw.print_timestamps = false;
        raw.print_special = false;
        Ok(Self {
            raw,
            _language: None,
            _marker: std::marker::PhantomData,
        })
    }

    pub(crate) fn set_n_threads(&mut self, threads: c_int) {
        self.raw.n_threads = threads;
    }

    pub(crate) fn set_window(&mut self, offset_samples: usize, clear_context: bool) {
        self.raw.offset_ms = (offset_samples / 16) as c_int;
        self.raw.no_context = clear_context;
    }

    pub(crate) fn set_language(&mut self, language: Option<&str>) {
        match language.and_then(|value| CString::new(value).ok()) {
            Some(text) => {
                self.raw.language = text.as_ptr();
                self._language = Some(text);
            }
            None => {
                self.raw.language = std::ptr::null();
                self._language = None;
            }
        }
    }

    /// whisper.cpp/ggml polls this during execution; returning `true` aborts the run.
    pub(crate) fn set_abort_callback(
        &mut self,
        callback: Option<unsafe extern "C" fn(*mut c_void) -> bool>,
        user_data: *mut c_void,
    ) {
        self.raw.abort_callback = callback;
        self.raw.abort_callback_user_data = user_data;
    }

    pub(crate) fn set_encoder_begin_callback(
        &mut self,
        callback: Option<
            unsafe extern "C" fn(
                *mut sys::whisper_context,
                *mut sys::whisper_state,
                *mut c_void,
            ) -> bool,
        >,
        user_data: *mut c_void,
    ) {
        self.raw.encoder_begin_callback = callback;
        self.raw.encoder_begin_callback_user_data = user_data;
    }
}

pub(crate) struct WhisperState<'a> {
    raw: *mut sys::whisper_state,
    context: &'a WhisperContext,
}

/// An owned, bounded token/RNG checkpoint. The owner must retain its context lease
/// until this value is dropped. Restore checks context identity in the runtime.
pub(crate) struct WindowCheckpoint(*mut sys::whisper_chowder_checkpoint);
// SAFETY: checkpoint owns only copied tokens/RNG, is exclusively owned, and no
// inference tensors. Its runtime is process-static; restore is admission-guarded.
unsafe impl Send for WindowCheckpoint {}
unsafe impl Sync for WindowCheckpoint {}

impl Drop for WindowCheckpoint {
    fn drop(&mut self) {
        if let Ok(lib) = lib() {
            // SAFETY: created only after complete ABI validation, freed once.
            unsafe { lib.whisper_chowder_checkpoint_free(self.0) };
        }
    }
}

impl WhisperState<'_> {
    pub(crate) fn restore_window(
        &mut self,
        checkpoint: &WindowCheckpoint,
    ) -> Result<(), WhisperError> {
        let lib = lib()?;
        if !window_supported() {
            return Err(WhisperError::StateError);
        }
        // SAFETY: live exclusive state, live checkpoint; runtime checks matching context.
        if unsafe {
            lib.whisper_chowder_checkpoint_restore(self.context.raw, self.raw, checkpoint.0)
        } {
            Ok(())
        } else {
            Err(WhisperError::StateError)
        }
    }

    pub(crate) fn save_window(&self) -> Result<WindowCheckpoint, WhisperError> {
        let lib = lib()?;
        if !window_supported() {
            return Err(WhisperError::StateError);
        }
        // SAFETY: state/context live; returned checkpoint owns copies, not borrows.
        let raw = unsafe { lib.whisper_chowder_checkpoint_save(self.context.raw, self.raw) };
        if raw.is_null() {
            Err(WhisperError::StateError)
        } else {
            Ok(WindowCheckpoint(raw))
        }
    }

    pub(crate) fn next_window_sample(&self) -> Result<Option<usize>, WhisperError> {
        let lib = lib()?;
        if !window_supported() {
            return Err(WhisperError::StateError);
        }
        // SAFETY: state live; -1 denotes no decoder pass (short tail).
        let seek = unsafe { lib.whisper_chowder_next_seek_from_state(self.raw) };
        Ok((seek >= 0).then(|| seek as usize * 160))
    }
    pub(crate) fn language(&self) -> Result<String, WhisperError> {
        let lib = lib()?;
        // SAFETY: the state is live and the library owns its static language names.
        let name = unsafe { lib.whisper_lang_str(lib.whisper_full_lang_id_from_state(self.raw)) };
        if name.is_null() {
            return Err(WhisperError::NullSegment);
        }
        Ok(unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned())
    }

    pub(crate) fn full(
        &mut self,
        params: FullParams<'_>,
        samples: &[f32],
    ) -> Result<(), WhisperError> {
        let lib = lib()?;
        // SAFETY: context and state are live; `samples` outlives the call; `params` (and the
        // language string it owns) outlive it because both are dropped after this returns.
        let rc = unsafe {
            lib.whisper_full_with_state(
                self.context.raw,
                self.raw,
                params.raw,
                samples.as_ptr(),
                samples.len() as c_int,
            )
        };
        if rc != 0 {
            return Err(WhisperError::FullFailed(rc));
        }
        Ok(())
    }

    /// `(start_s, end_s, text)` per segment. Public timestamps are seconds, converted from native centiseconds and clamped to PCM duration.
    pub(crate) fn segments(
        &self,
        sample_count: usize,
    ) -> Result<Vec<(f64, f64, String)>, WhisperError> {
        let lib = lib()?;
        // SAFETY: the state is live and owned by this borrow.
        let count = unsafe { lib.whisper_full_n_segments_from_state(self.raw) };
        let mut out = Vec::with_capacity(count.max(0) as usize);
        for index in 0..count {
            // SAFETY: `index` is within the count the library just reported.
            let (start, end, text) = unsafe {
                (
                    lib.whisper_full_get_segment_t0_from_state(self.raw, index),
                    lib.whisper_full_get_segment_t1_from_state(self.raw, index),
                    lib.whisper_full_get_segment_text_from_state(self.raw, index),
                )
            };
            if text.is_null() {
                return Err(WhisperError::NullSegment);
            }
            // Invalid UTF-8 degrades to U+FFFD in THAT segment rather than failing the whole
            // transcription — and with it the whole query.
            let text = unsafe { CStr::from_ptr(text) }
                .to_string_lossy()
                .into_owned();
            if let Some(segment) = public_segment(start, end, text, sample_count) {
                out.push(segment);
            }
        }
        Ok(out)
    }
}

/// Whisper decodes padded input and can timestamp that padding. Public segments
/// describe real PCM only. Suppress the exact non-speech sentinel, never repeated
/// words or mixed speech/annotations. Keep this policy in the local output identity.
fn public_segment(
    start_cs: i64,
    end_cs: i64,
    text: String,
    sample_count: usize,
) -> Option<(f64, f64, String)> {
    let duration = sample_count as f64 / 16000.0;
    let start = (start_cs as f64 / 100.0).clamp(0.0, duration);
    let end = (end_cs as f64 / 100.0).clamp(0.0, duration);
    let text = text.trim();
    if end <= start || text.is_empty() || text == "[BLANK_AUDIO]" {
        return None;
    }
    Some((start, end, text.to_owned()))
}

impl Drop for WhisperState<'_> {
    fn drop(&mut self) {
        if let Ok(lib) = lib() {
            // SAFETY: freed exactly once, before the context it borrows.
            unsafe { lib.whisper_free_state(self.raw) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_segments_bound_padding_and_only_filter_exact_silence_marker() {
        let segment = |a, b, text: &str, n| public_segment(a, b, text.to_owned(), n);
        assert_eq!(
            segment(-10, 1000, " speech ", 93680),
            Some((0.0, 5.855, "speech".into()))
        );
        assert_eq!(segment(100, 100, "word", 160000), None);
        assert_eq!(segment(1100, 1200, "padding", 160000), None);
        assert_eq!(segment(0, 100, "word", 0), None);
        assert_eq!(segment(0, 100, " [BLANK_AUDIO] ", 16000), None);
        assert_eq!(segment(0, 100, "  ", 16000), None);
        for text in [
            "blank audio",
            "wait wait wait",
            "[BLANK_AUDIO] speech",
            "[Music]",
        ] {
            assert_eq!(segment(0, 100, text, 16000), Some((0.0, 1.0, text.into())));
        }
    }

    /// ggml names its loadable backends `libggml-<kind>` and its core libraries `libggml`,
    /// `libggml-base`. Only the accelerators may set the identity's `gpu_backend`, because the
    /// transcript cache keys equivalence on that answer.
    #[test]
    fn accelerator_kind_names_only_hardware_backends() {
        for (file, expected) in [
            ("libggml-metal.so", Some("metal")),
            ("libggml-cuda.so", Some("cuda")),
            ("libggml-vulkan.so", Some("vulkan")),
            // The CPU registry computes on the host, however many variants it ships as.
            ("libggml-cpu.so", None),
            ("libggml-cpu-haswell.so", None),
            ("libggml-cpu-apple_m2_m3.so", None),
            // BLAS and RPC are backends, but neither makes a transcript GPU-derived.
            ("libggml-blas.so", None),
            ("libggml-rpc.so", None),
            // Core libraries are not backends at all, and on macOS they carry a version infix
            // that must not be mistaken for a kind.
            ("libggml-base.so.0", None),
            ("libggml-base.0.dylib", None),
            ("libggml.0.dylib", None),
            ("libwhisper.1.dylib", None),
        ] {
            assert_eq!(
                accelerator_kind(std::path::Path::new(file)),
                expected,
                "{file}"
            );
        }
    }

    /// The two library names differ per platform but must always pair a build-tree symlink name
    /// with the versioned name a published bundle actually installs.
    #[test]
    fn library_names_are_distinct_and_versioned() {
        assert_ne!(WHISPER_LIBRARY_LINK_NAME, WHISPER_LIBRARY_SONAME);
        assert!(WHISPER_LIBRARY_SONAME.contains('1'));
        assert!(WHISPER_LIBRARY_LINK_NAME.starts_with("libwhisper."));
    }

    #[test]
    fn runtime_candidates_stay_inside_the_selected_directory() {
        assert!(candidates(None).is_empty());
        assert!(candidates(Some(std::path::Path::new(""))).is_empty());
        let dir = std::path::Path::new("/selected/whisper-runtime");
        assert_eq!(
            candidates(Some(dir)),
            vec![
                dir.join(WHISPER_LIBRARY_SONAME),
                dir.join(WHISPER_LIBRARY_LINK_NAME)
            ]
        );
    }
}
