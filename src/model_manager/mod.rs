//! Rust-native local-model residency and process management.
//!
//! Rust owns the resident map, subprocess handles, admission/eviction policy, activity accounting,
//! and leases. Python is called only on a cold miss to resolve the user-facing model specification;
//! the resulting lease is transferred into [`crate::ai::runtime::RustRuntime`] immediately.

use std::process::Command;
use std::sync::Mutex;
use std::time::Duration;

use pyo3::exceptions::PyRuntimeError;

pyo3::create_exception!(chowder._native, ModelMemoryError, PyRuntimeError);

mod activity;
mod manager;
mod process;
mod spec;

pub(crate) use activity::{ModelLease, PyModelLease};
pub(crate) use manager::PyLocalModelManager;
pub(crate) use process::{llama_server_build, llama_server_looks_like_oom};
use spec::ResolvedModelSpec;

const DEFAULT_IDLE: Duration = Duration::from_secs(120);
const REAP_INTERVAL: Duration = Duration::from_secs(15);
const STARTUP_TIMEOUT: Duration = Duration::from_secs(120);
const DEFAULT_UPGRADE_TIMEOUT: Duration = Duration::from_secs(120);
const CLOSE_DRAIN: Duration = Duration::from_secs(30);
const SHUTDOWN_GRACE: Duration = Duration::from_secs(5);
const PROCESS_REAP_GRACE: Duration = Duration::from_secs(1);
const STDERR_CHUNKS: usize = 200;
fn configure_server_environment(command: &mut Command, spec: &ResolvedModelSpec) {
    if spec.contract.mmproj.is_some() {
        // llama.cpp randomizes its server-side marker unless this is pinned. Use the transport's
        // actual wire constant so process configuration cannot drift from `prompt_string`.
        command.env(
            "LLAMA_MEDIA_MARKER",
            crate::ai::transport::QWEN3_VL_MEDIA_MARKER,
        );
    }
    // GPU capability is one file appearing. The base build is `GGML_BACKEND_DL`, so its loader
    // scans the executable's own directory and additionally honours this variable — which takes a
    // FILE path, not a directory. Setting it on the child only (never `putenv` in this process)
    // keeps the plan that was fingerprinted and the process that spawns in agreement.
    if let Some(backend) = &spec.cuda_backend {
        command.env("GGML_BACKEND_PATH", backend);
        if !spec.cuda_library_dirs.is_empty() {
            // APPEND, never prepend: a system CUDA install must keep winning over the pip wheels.
            // The child inherits this process's value, so start from that rather than the empty
            // string, and preserve whatever the operator already configured.
            let inherited = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
            let mut entries: Vec<std::ffi::OsString> = std::env::split_paths(&inherited)
                .map(|entry| entry.into_os_string())
                .filter(|entry| !entry.is_empty())
                .collect();
            for dir in &spec.cuda_library_dirs {
                entries.push(dir.as_os_str().to_owned());
            }
            if let Ok(joined) = std::env::join_paths(entries) {
                command.env("LD_LIBRARY_PATH", joined);
            }
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poison| poison.into_inner())
}
