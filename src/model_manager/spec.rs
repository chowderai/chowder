//! Conversion of Python launch plans into immutable native model specifications.

use std::path::PathBuf;

use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct LlamaCppConfig {
    pub(super) parallel: usize,
    pub(super) ctx_size: usize,
    pub(super) batch_size: usize,
    pub(super) ubatch_size: usize,
    pub(super) threads: Option<usize>,
    pub(super) threads_batch: Option<usize>,
    pub(super) gpu_layers: String,
    pub(super) flash_attn: String,
    pub(super) mlock: bool,
    pub(super) cont_batching: bool,
    pub(super) context_shift: bool,
    pub(super) kv_unified: Option<bool>,
    pub(super) cache_ram: Option<i64>,
    pub(super) image_max_tokens: Option<usize>,
}

impl LlamaCppConfig {
    pub(super) fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let config = PyDict::new(py);
        config.set_item("parallel", self.parallel)?;
        config.set_item("ctx_size", self.ctx_size)?;
        config.set_item("batch_size", self.batch_size)?;
        config.set_item("ubatch_size", self.ubatch_size)?;
        config.set_item("threads", self.threads)?;
        config.set_item("threads_batch", self.threads_batch)?;
        config.set_item("gpu_layers", &self.gpu_layers)?;
        config.set_item("flash_attn", &self.flash_attn)?;
        config.set_item("mlock", self.mlock)?;
        config.set_item("cont_batching", self.cont_batching)?;
        config.set_item("context_shift", self.context_shift)?;
        config.set_item("kv_unified", self.kv_unified)?;
        config.set_item("cache_ram", self.cache_ram)?;
        config.set_item("image_max_tokens", self.image_max_tokens)?;
        Ok(config)
    }
}

#[derive(Clone, Debug)]
pub(super) struct LlamaModelContract {
    pub(super) jinja: bool,
    pub(super) mmproj: Option<PathBuf>,
    pub(super) min_llama_build: Option<usize>,
    pub(super) embedding: bool,
    pub(super) pooling: Option<String>,
    pub(super) embd_normalize: Option<i32>,
    pub(super) image_max_tokens: Option<usize>,
}

#[derive(Clone, Debug)]
pub(super) struct ResolvedModelSpec {
    pub(super) gguf_path: PathBuf,
    pub(super) runtime: LlamaCppConfig,
    pub(super) runtime_source: String,
    pub(super) runtime_fingerprint: Option<String>,
    pub(super) llama_gpu_enabled: bool,
    pub(super) contract: LlamaModelContract,
    pub(super) python_executable: PathBuf,
    /// The binary the Python plan fingerprint recorded (explicit override or pinned artifact).
    /// The spec is the agreement channel between the layers — the fingerprinted binary IS
    /// the spawned binary — instead of a mid-execution environment mutation, which would race
    /// glibc `getenv` on detached native threads. Managed launch rejects `None` or a deleted
    /// recorded path; the caller must resolve again rather than substitute another runtime.
    /// External endpoints do not launch a binary and may leave this unset.
    pub(super) server_binary: Option<PathBuf>,
    /// The `libggml-cuda.so` the plan resolved, or `None` on a host with no visible CUDA device.
    /// Becomes the child's `GGML_BACKEND_PATH`, which takes a FILE path, not a directory. Travels
    /// on the spec for the same reason `server_binary` does.
    pub(super) cuda_backend: Option<PathBuf>,
    /// Directories holding the CUDA runtime libraries the `chowder[cuda]` wheels ship, resolved
    /// Python-side. APPENDED to the child's `LD_LIBRARY_PATH`, never prepended, so a system CUDA
    /// install keeps winning over the pip wheels.
    pub(super) cuda_library_dirs: Vec<PathBuf>,
}

impl ResolvedModelSpec {
    pub(super) fn from_python(py: Python<'_>, spec: &Bound<'_, PyAny>) -> PyResult<Self> {
        fn path(value: &Bound<'_, PyAny>) -> PyResult<PathBuf> {
            Ok(PathBuf::from(value.str()?.to_string_lossy().as_ref()))
        }

        fn runtime(value: &Bound<'_, PyAny>) -> PyResult<LlamaCppConfig> {
            Ok(LlamaCppConfig {
                parallel: value.getattr("parallel")?.extract()?,
                ctx_size: value.getattr("ctx_size")?.extract()?,
                batch_size: value.getattr("batch_size")?.extract()?,
                ubatch_size: value.getattr("ubatch_size")?.extract()?,
                threads: value.getattr("threads")?.extract()?,
                threads_batch: value.getattr("threads_batch")?.extract()?,
                gpu_layers: value
                    .getattr("gpu_layers")?
                    .str()?
                    .to_string_lossy()
                    .into_owned(),
                flash_attn: value.getattr("flash_attn")?.extract()?,
                mlock: value.getattr("mlock")?.extract()?,
                cont_batching: value.getattr("cont_batching")?.extract()?,
                context_shift: value.getattr("context_shift")?.extract()?,
                kv_unified: value.getattr("kv_unified")?.extract()?,
                cache_ram: value.getattr("cache_ram")?.extract()?,
                image_max_tokens: value.getattr("image_max_tokens")?.extract()?,
            })
        }

        let runtime_value = spec.getattr("runtime")?;
        let runtime_source = spec.getattr("runtime_source")?.extract()?;
        let runtime_fingerprint = spec.getattr("runtime_fingerprint")?.extract()?;
        // Every current spec carries a frozen decision; native conversion never rereads policy.
        let llama_gpu_enabled = spec.getattr("llama_gpu_enabled")?.extract()?;
        let contract = spec.getattr("contract")?;
        let mmproj = contract.getattr("mmproj")?;
        let min_llama_build = contract.getattr("min_llama_build")?.extract()?;
        let python_executable = py
            .import("sys")?
            .getattr("executable")?
            .extract::<String>()?;
        let optional_path = |name| -> PyResult<Option<PathBuf>> {
            let value = spec.getattr(name)?;
            (!value.is_none()).then(|| path(&value)).transpose()
        };
        let server_binary = optional_path("server_binary")?;
        let cuda_backend = optional_path("cuda_backend")?;
        let cuda_library_dirs = spec
            .getattr("cuda_library_dirs")?
            .try_iter()?
            .map(|item| path(&item?))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            gguf_path: path(&spec.getattr("gguf_path")?)?,
            runtime: runtime(&runtime_value)?,
            runtime_source,
            runtime_fingerprint,
            llama_gpu_enabled,
            contract: LlamaModelContract {
                jinja: contract.getattr("jinja")?.extract()?,
                mmproj: (!mmproj.is_none()).then(|| path(&mmproj)).transpose()?,
                min_llama_build,
                embedding: contract.getattr("embedding")?.extract()?,
                pooling: contract.getattr("pooling")?.extract()?,
                embd_normalize: contract.getattr("embd_normalize")?.extract()?,
                image_max_tokens: contract.getattr("image_max_tokens")?.extract()?,
            },
            python_executable: PathBuf::from(python_executable),
            server_binary,
            cuda_backend,
            cuda_library_dirs,
        })
    }
}
