//! Native Heron RT-DETR layout inference: resize, uint8 CHW preprocessing,
//! two-input ONNX execution, and threshold/label/clamp postprocessing.
//!
//! CoreML is about 2.8x faster on the reference Apple silicon corpus. Use dynamic
//! MLProgram shapes and all Apple compute units: static shapes reduced graph assignment
//! from 803/949 nodes to 25/949 while still passing the inference probe.
//!
//! `chowder.pdf.onnx_runtime` supplies the ordered provider/session plan. Automatic
//! selection honors `CHOWDER_ACCEL`; explicit providers are validated before loading.
//! Accelerated providers are probed and restricted to that plan. The effective provider
//! and CoreML graph coverage are reported in `Engine.status()["acceleration"]`.
//! Preprocessing uses `pil_resize::resize_rgb`, bit-exact with Pillow BILINEAR.

use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex};

#[cfg(target_os = "macos")]
use ort::logging::LogLevel;
use ort::session::Session;
use ort::value::Tensor;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::collections::HashMap;

use crate::model_cache::{count_cache, model_cache, ModelCache};
#[cfg(target_os = "macos")]
use crate::onnx_session::coreml_dispatch;
use crate::onnx_session::{
    cpu_builder, record_effective, session_builder, with_cuda, OnnxSessionConfig,
};
use crate::pdf::parse::parse_types::LayoutDetection;

/// Callers whose launch plan asks for more than one session (the layout contract's CUDA profile:
/// two sessions, a window of two) take round-robin slots, capped here. Everyone else — CPU, and
/// CoreML, whose plan keeps one session — shares one session: a second CoreML session would double
/// the compile and the memory for a single caller to alternate between, and a second CPU session
/// would only split the same cores.
const MAX_HERON_MODELS: usize = 2;
static NEXT_SLOT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const MODEL_SIDE: u32 = 640;
#[cfg(target_os = "macos")]
const MIN_COREML_NODE_COVERAGE: f64 = 0.5;

struct HeronModel {
    session: Mutex<Session>,
    acceleration: HeronAcceleration,
    images_name: String,
    sizes_name: String,
    labels_name: String,
    boxes_name: String,
    scores_name: String,
}

#[derive(Clone, Debug)]
struct HeronAcceleration {
    requested: String,
    effective: String,
    compute_units: Option<String>,
    shape_mode: Option<String>,
    partitions: Option<usize>,
    nodes_supported: Option<usize>,
    nodes_total: Option<usize>,
    fallback_reason: Option<String>,
}

impl HeronAcceleration {
    fn record(&self, config: &OnnxSessionConfig) {
        let provider = match self.effective.as_str() {
            "coreml" => "CoreMLExecutionProvider",
            "cuda" => "CUDAExecutionProvider",
            _ => "CPUExecutionProvider",
        };
        record_effective(config, Some(provider), self.fallback_reason.clone());
    }

    fn cpu(requested: &str, fallback_reason: Option<String>) -> Self {
        Self {
            requested: requested.into(),
            effective: "cpu".into(),
            compute_units: None,
            shape_mode: None,
            partitions: None,
            nodes_supported: None,
            nodes_total: None,
            fallback_reason,
        }
    }

    fn accelerated(requested: &str, provider: &str, capability: Option<CoreMlCapability>) -> Self {
        Self {
            requested: requested.into(),
            effective: provider.into(),
            compute_units: (provider == "coreml").then(|| "all".into()),
            shape_mode: (provider == "coreml").then(|| "dynamic".into()),
            partitions: capability.map(|value| value.partitions),
            nodes_supported: capability.map(|value| value.nodes_supported),
            nodes_total: capability.map(|value| value.nodes_total),
            fallback_reason: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CoreMlCapability {
    partitions: usize,
    nodes_supported: usize,
    nodes_total: usize,
}

const MAX_ACCELERATION_RECORDS: usize = 128;
static ACCELERATION: LazyLock<quick_cache::sync::Cache<String, HeronAcceleration>> =
    LazyLock::new(|| count_cache(MAX_ACCELERATION_RECORDS));

// Keyed on path, canonical session configuration and optional concurrency slot.
static MODELS: LazyLock<ModelCache<HeronModel>> = LazyLock::new(|| model_cache(MAX_HERON_MODELS));

fn build_cpu(path: &str, config: &OnnxSessionConfig) -> Result<Session, String> {
    cpu_builder(config)?
        .commit_from_file(Path::new(path))
        .map_err(|e| format!("heron: cpu load {path}: {e}"))
}

fn build_cuda(path: &str, config: &OnnxSessionConfig) -> Result<Session, String> {
    // Require strict CUDA registration so a CPU fallback cannot be reported as CUDA.
    // Failure must reach build_session’s provider loop for an explicit fallback and
    // recorded fallback_reason. ORT_DYLIB_PATH must supply a CUDA-capable runtime.
    with_cuda(session_builder(config)?, config, true)
        .map_err(|e| format!("heron: cuda provider {path}: {e}"))?
        .0
        .commit_from_file(Path::new(path))
        .map_err(|e| format!("heron: cuda load {path}: {e}"))
}

#[cfg(target_os = "macos")]
fn number_after(message: &str, marker: &str) -> Option<usize> {
    message
        .split_once(marker)?
        .1
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

#[cfg(target_os = "macos")]
fn parse_coreml_capability(message: &str) -> Option<CoreMlCapability> {
    if !message.contains("CoreMLExecutionProvider::GetCapability") {
        return None;
    }
    Some(CoreMlCapability {
        partitions: number_after(message, "number of partitions supported by CoreML:")?,
        nodes_total: number_after(message, "number of nodes in the graph:")?,
        nodes_supported: number_after(message, "number of nodes supported by CoreML:")?,
    })
}

#[cfg(target_os = "macos")]
fn coreml_coverage_is_effective(capability: CoreMlCapability) -> bool {
    capability.nodes_total > 0
        && capability.nodes_supported as f64 / capability.nodes_total as f64
            >= MIN_COREML_NODE_COVERAGE
}

#[cfg(target_os = "macos")]
fn build_coreml(
    path: &str,
    cache_dir: Option<&str>,
    config: &OnnxSessionConfig,
) -> Result<(Session, Option<CoreMlCapability>), String> {
    let capability = Arc::new(Mutex::new(None));
    let captured = capability.clone();
    // GetCapability is an informational diagnostic. The private logger captures it without
    // emitting ORT's verbose load chatter to the user's notebook.
    let builder = session_builder(config)?
        .with_log_level(LogLevel::Verbose)
        .map_err(|e| format!("heron: CoreML log level: {e}"))?
        .with_logger(Box::new(
            move |_level, _category, _id, _location, message| {
                if let Some(value) = parse_coreml_capability(message) {
                    *captured
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(value);
                }
            },
        ))
        .map_err(|e| format!("heron: CoreML logger: {e}"))?
        .with_execution_providers([coreml_dispatch(config, cache_dir)?])
        .map_err(|e| format!("heron: CoreML provider: {e}"))?;
    let session = builder
        .commit_from_file(Path::new(path))
        .map_err(|e| format!("heron: coreml load {path}: {e}"))?;
    let capability = *capability
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Ok((session, capability))
}

fn io_names(session: &Session) -> Result<(String, String, String, String, String), String> {
    let inp = |i: usize| {
        session
            .inputs
            .get(i)
            .map(|x| x.name.clone())
            .ok_or_else(|| format!("heron: missing input {i}"))
    };
    let out = |i: usize| {
        session
            .outputs
            .get(i)
            .map(|x| x.name.clone())
            .ok_or_else(|| format!("heron: missing output {i}"))
    };
    Ok((inp(0)?, inp(1)?, out(0)?, out(1)?, out(2)?))
}

fn load(
    path: &str,
    coreml_cache_dir: Option<&str>,
    config: &OnnxSessionConfig,
    config_key: &str,
) -> Result<HeronModel, String> {
    let (session, acceleration) = build_session(path, coreml_cache_dir, config)?;
    let (a, b, c, d, e) = io_names(&session)?;
    // Which input is "images" (rank-4) vs "orig_target_sizes" (rank-2) is by NAME, not position —
    // RT-DETR exports both; match on the name the Python path uses.
    let (images_name, sizes_name) = if a == "images" || b == "orig_target_sizes" {
        (a, b)
    } else {
        (b, a)
    };
    ACCELERATION.insert(config_key.to_string(), acceleration.clone());
    Ok(HeronModel {
        session: Mutex::new(session),
        acceleration,
        images_name,
        sizes_name,
        labels_name: c,
        boxes_name: d,
        scores_name: e,
    })
}

/// Run one dummy forward on `sess`; `Ok(())` after successful execution, `Err` on failure. An accelerator EP can accept
/// the graph at init yet fail at inference (CoreML on a dynamic-shape export; CUDA with no device),
/// so a build alone isn't proof — this is what decides whether to keep the accelerated session.
fn probe(sess: &mut Session) -> Result<(), String> {
    let images = Tensor::from_array((
        vec![1usize, 3, MODEL_SIDE as usize, MODEL_SIDE as usize],
        vec![0u8; 3 * (MODEL_SIDE as usize).pow(2)],
    ))
    .map_err(|e| format!("probe images: {e}"))?;
    let sizes = Tensor::from_array((vec![1usize, 2], vec![MODEL_SIDE as i64; 2]))
        .map_err(|e| format!("probe sizes: {e}"))?;
    let (a, b, ..) = io_names(sess)?;
    let (iname, sname) = if a == "images" { (a, b) } else { (b, a) };
    sess.run(ort::inputs![iname.as_str() => images, sname.as_str() => sizes])
        .map(|_| ())
        .map_err(|e| format!("probe inference: {e}"))
}

/// Try only the providers in the resolved plan, probing accelerated sessions before accepting
/// them. CPU is eligible only when listed. CoreML persists compilation to `coreml_cache_dir`.
fn build_session(
    path: &str,
    coreml_cache_dir: Option<&str>,
    config: &OnnxSessionConfig,
) -> Result<(Session, HeronAcceleration), String> {
    #[cfg(not(target_os = "macos"))]
    let _ = coreml_cache_dir;

    let requested = match config.providers().first().map(String::as_str) {
        Some("CUDAExecutionProvider") => "cuda",
        Some("CoreMLExecutionProvider") => "coreml",
        _ => "cpu",
    };
    let mut failures = Vec::new();
    for provider in config.providers() {
        match provider.as_str() {
            "CUDAExecutionProvider" => match build_cuda(path, config) {
                Ok(mut session) => match probe(&mut session) {
                    Ok(()) => {
                        return Ok((
                            session,
                            HeronAcceleration::accelerated(requested, "cuda", None),
                        ));
                    }
                    Err(error) => failures.push(error),
                },
                Err(error) => failures.push(error),
            },
            "CoreMLExecutionProvider" => {
                #[cfg(target_os = "macos")]
                match build_coreml(path, coreml_cache_dir, config) {
                    Ok((mut session, capability)) => {
                        let coverage_ok =
                            capability.map(coreml_coverage_is_effective).unwrap_or(true);
                        if coverage_ok {
                            match probe(&mut session) {
                                Ok(()) => {
                                    return Ok((
                                        session,
                                        HeronAcceleration::accelerated(
                                            requested, "coreml", capability,
                                        ),
                                    ));
                                }
                                Err(error) => failures.push(error),
                            }
                        } else if let Some(c) = capability {
                            failures.push(format!(
                                "CoreML accepted only {}/{} graph nodes across {} partitions",
                                c.nodes_supported, c.nodes_total, c.partitions
                            ));
                        }
                    }
                    Err(error) => failures.push(error),
                }
                #[cfg(not(target_os = "macos"))]
                failures.push("CoreMLExecutionProvider is supported only on macOS".into());
            }
            "CPUExecutionProvider" => {
                let session = build_cpu(path, config)?;
                return Ok((
                    session,
                    HeronAcceleration::cpu(
                        requested,
                        (!failures.is_empty()).then(|| failures.join("; ")),
                    ),
                ));
            }
            _ => unreachable!("validated provider"),
        }
    }
    Err(format!(
        "heron: no requested ONNX Runtime provider could run the model{}: {}",
        if config.explicit_providers() {
            " (explicit provider fallback is disabled unless listed)"
        } else {
            ""
        },
        failures.join("; ")
    ))
}

/// Effective Heron provider decision after its model has been loaded. `None` means no Heron
/// retained diagnostic exists for this canonical configuration. Historical entries are bounded;
/// eviction never changes the evidence owned by a live model session.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn heron_acceleration_status(
    lookup: &str,
) -> PyResult<
    Option<(
        String,
        String,
        Option<String>,
        Option<String>,
        Option<usize>,
        Option<usize>,
        Option<usize>,
        Option<String>,
    )>,
> {
    // Planned callers hold the full native JSON, while the model cache stores status under the
    // canonical session key. Canonicalize at the native key authority so Python cannot reproduce
    // (and eventually drift from) Rust's cache-key projection.
    let key = OnnxSessionConfig::parse_for(Some(lookup), "document_layout")
        .and_then(|config| config.cache_key())
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(ACCELERATION.get(&key).map(|status| {
        (
            status.requested,
            status.effective,
            status.compute_units,
            status.shape_mode,
            status.partitions,
            status.nodes_supported,
            status.nodes_total,
            status.fallback_reason,
        )
    }))
}

fn model(
    path: &str,
    coreml_cache_dir: Option<&str>,
    config: &OnnxSessionConfig,
    config_key: &str,
) -> Result<Arc<HeronModel>, String> {
    let slots = config.session_concurrency().min(MAX_HERON_MODELS);
    let key = if slots > 1
        && config
            .providers()
            .first()
            .is_some_and(|p| p != "CPUExecutionProvider")
    {
        let slot = NEXT_SLOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % slots;
        format!("{path}\u{1}{config_key}\u{1}{slot}")
    } else {
        format!("{path}\u{1}{config_key}")
    };
    MODELS.get_or_insert_with(&key, || {
        load(path, coreml_cache_dir, config, config_key).map(Arc::new)
    })
}

/// One kept detection: `(label_id, (x0, y0, x1, y1) clamped to the image, confidence)`.
type RawDetection = (i64, (f64, f64, f64, f64), f64);

struct HeronRuntime<'a> {
    path: &'a str,
    coreml_cache_dir: Option<&'a str>,
    config: &'a OnnxSessionConfig,
    config_key: &'a str,
}

fn infer(
    runtime: &HeronRuntime<'_>,
    rgb: &[u8],
    w: u32,
    h: u32,
    threshold: f64,
) -> Result<Vec<RawDetection>, String> {
    // resize to 640×640 (bit-exact PIL BILINEAR) → uint8 CHW. No normalization (heron takes uint8).
    let side = MODEL_SIDE as usize;
    let resized =
        crate::pdf::models::pil_resize::resize_rgb(rgb, w as usize, h as usize, side, side)?;
    let mut pixels = vec![0u8; 3 * side * side];
    for y in 0..side {
        for x in 0..side {
            let p = (y * side + x) * 3;
            for c in 0..3 {
                pixels[c * side * side + y * side + x] = resized[p + c];
            }
        }
    }

    let m = model(
        runtime.path,
        runtime.coreml_cache_dir,
        runtime.config,
        runtime.config_key,
    )?;
    let mut sess = m
        .session
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let images = Tensor::from_array((vec![1usize, 3, side, side], pixels))
        .map_err(|e| format!("heron: images tensor: {e}"))?;
    // orig_target_sizes = [[width, height]] int64 — heron rescales boxes into these coords.
    let sizes = Tensor::from_array((vec![1usize, 2], vec![w as i64, h as i64]))
        .map_err(|e| format!("heron: sizes tensor: {e}"))?;
    let outputs = sess
        .run(ort::inputs![m.images_name.as_str() => images, m.sizes_name.as_str() => sizes])
        .map_err(|e| format!("heron: run: {e}"))?;

    let (_ls, labels) = outputs
        .get(m.labels_name.as_str())
        .ok_or_else(|| format!("heron: no labels `{}`", m.labels_name))?
        .try_extract_tensor::<i64>()
        .map_err(|e| format!("heron: extract labels: {e}"))?;
    let (bshape, boxes) = outputs
        .get(m.boxes_name.as_str())
        .ok_or_else(|| format!("heron: no boxes `{}`", m.boxes_name))?
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("heron: extract boxes: {e}"))?;
    let (_ss, scores) = outputs
        .get(m.scores_name.as_str())
        .ok_or_else(|| format!("heron: no scores `{}`", m.scores_name))?
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("heron: extract scores: {e}"))?;

    let n = bshape[1] as usize;
    let (iw, ih) = (w as f64, h as f64);
    let mut out = Vec::new();
    for i in 0..n {
        let score = scores[i] as f64;
        if score < threshold {
            continue;
        }
        let b = &boxes[i * 4..i * 4 + 4];
        let (x0, y0, x1, y1) = (b[0] as f64, b[1] as f64, b[2] as f64, b[3] as f64);
        // Exact clamp from layout.py: order-normalize then clamp to the image box.
        let bbox = (
            x0.min(x1).max(0.0),
            y0.min(y1).max(0.0),
            x0.max(x1).min(iw),
            y0.max(y1).min(ih),
        );
        out.push((labels[i], bbox, score));
    }
    // Provenance belongs to the session that produced these detections, not the last model
    // loaded under an equivalent configuration in the diagnostic status map.
    m.acceleration.record(runtime.config);
    Ok(out)
}

/// Python entry: run heron on an RGB page image and return `LayoutDetection`s (label mapped via
/// `id2label`, unknown ids skipped). Preprocess/infer/postprocess run natively; `_dedupe_layout`
/// (also native) is applied by Python afterward. The resolved ONNX plan owns provider and session
/// policy, including whether CPU is eligible. `coreml_cache_dir` persists the
/// CoreML compile across processes; `None` skips it (non-CoreML or caller opted out).
#[pyfunction]
#[pyo3(signature = (model_path, coreml_cache_dir, rgb, w, h, score_threshold, id2label, onnx_config))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn heron_detect(
    py: Python<'_>,
    model_path: &str,
    coreml_cache_dir: Option<&str>,
    rgb: &[u8],
    w: u32,
    h: u32,
    score_threshold: f64,
    id2label: HashMap<i64, Py<PyAny>>,
    onnx_config: &str,
) -> PyResult<Vec<Py<LayoutDetection>>> {
    let config = OnnxSessionConfig::parse_for(Some(onnx_config), "document_layout")
        .map_err(PyRuntimeError::new_err)?;
    let config_key = config.cache_key().map_err(PyRuntimeError::new_err)?;
    let model_path = model_path.to_string();
    let coreml_cache_dir = coreml_cache_dir.map(str::to_string);
    let rgb = rgb.to_vec();
    let kept = py
        .detach(move || {
            let runtime = HeronRuntime {
                path: &model_path,
                coreml_cache_dir: coreml_cache_dir.as_deref(),
                config: &config,
                config_key: &config_key,
            };
            infer(&runtime, &rgb, w, h, score_threshold)
        })
        .map_err(PyRuntimeError::new_err)?;

    let mut out = Vec::with_capacity(kept.len());
    for (label_id, bbox, confidence) in kept {
        let Some(label) = id2label.get(&label_id) else {
            continue;
        };
        out.push(Py::new(
            py,
            LayoutDetection {
                label: label.clone_ref(py),
                bbox,
                confidence,
            },
        )?);
    }
    Ok(out)
}

#[cfg(test)]
mod status_tests {
    use super::*;

    #[test]
    fn diagnostic_history_has_a_global_count_bound() {
        let history = count_cache(MAX_ACCELERATION_RECORDS);
        for index in 0..(MAX_ACCELERATION_RECORDS * 4) {
            history.insert(index.to_string(), HeronAcceleration::cpu("cpu", None));
        }
        assert!(history.len() <= MAX_ACCELERATION_RECORDS);
    }

    #[test]
    fn session_evidence_is_independent_of_the_latest_diagnostic_status() {
        let config = OnnxSessionConfig::parse(Some(
            r#"{
            "providers":["CUDAExecutionProvider","CPUExecutionProvider"],
            "plan":{"operation":"read_documents","workload":"document_layout",
                    "fingerprint":"heron-owned-evidence","session_concurrency":1,
                    "stage_window":1,"batch_size":null}
        }"#,
        ))
        .unwrap();
        let session_evidence =
            HeronAcceleration::cpu("cuda", Some("synthetic probe failure".into()));
        ACCELERATION.insert(
            config.cache_key().unwrap(),
            HeronAcceleration::accelerated("cuda", "cuda", None),
        );
        session_evidence.record(&config);
        let status: Vec<serde_json::Value> =
            serde_json::from_str(&crate::onnx_session::onnx_runtime_status().unwrap()).unwrap();
        let record = status
            .iter()
            .find(|r| r["fingerprint"] == "heron-owned-evidence")
            .unwrap();
        assert_eq!(record["effective_provider"], "CPUExecutionProvider");
        assert_eq!(record["fallback_reason"], "synthetic probe failure");
    }

    #[test]
    fn detailed_status_lookup_uses_the_canonical_session_key() {
        let config = OnnxSessionConfig::parse(Some(
            r#"{
                "providers":["CPUExecutionProvider"],
                "plan":{"operation":"read_documents","workload":"document_layout",
                        "fingerprint":"heron-detail-plan-key","session_concurrency":1,
                        "stage_window":1,"batch_size":null}
            }"#,
        ))
        .unwrap();
        ACCELERATION.insert(
            config.cache_key().unwrap(),
            HeronAcceleration::cpu("cpu", None),
        );

        let status = heron_acceleration_status(
            r#"{
                "providers":["CPUExecutionProvider"],
                "plan":{"operation":"read_documents","workload":"document_layout",
                        "fingerprint":"heron-detail-plan-key","session_concurrency":1,
                        "stage_window":1,"batch_size":null}
            }"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(status.0, "cpu");
        assert_eq!(status.1, "cpu");
    }

    #[test]
    fn status_rejects_legacy_accelerator_lookup() {
        assert!(heron_acceleration_status("coreml").is_err());
    }
}

// Gate the module with its macOS-only helpers to avoid unused imports on Linux.
#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn parses_coreml_graph_coverage() {
        let message = "CoreMLExecutionProvider::GetCapability, number of partitions supported by \
                       CoreML: 47 number of nodes in the graph: 949 number of nodes supported by \
                       CoreML: 803";
        let capability = parse_coreml_capability(message).expect("CoreML capability line");
        assert_eq!(capability.partitions, 47);
        assert_eq!(capability.nodes_supported, 803);
        assert_eq!(capability.nodes_total, 949);
    }

    #[test]
    fn ignores_unrelated_ort_logs() {
        assert!(parse_coreml_capability("session initialized").is_none());
    }

    #[test]
    fn rejects_nominal_but_ineffective_coreml_partitioning() {
        assert!(!coreml_coverage_is_effective(CoreMlCapability {
            partitions: 2,
            nodes_supported: 25,
            nodes_total: 949,
        }));
        assert!(coreml_coverage_is_effective(CoreMlCapability {
            partitions: 47,
            nodes_supported: 803,
            nodes_total: 949,
        }));
    }
}
