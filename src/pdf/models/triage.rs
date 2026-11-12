//! Native batched triage CNN routing.
//!
//! Triage's thumbnail is already 224×224, so there is no resize here. The compute is `÷255`,
//! ImageNet mean/std normalization, the batched MobileNetV3 forward, and `sigmoid` on the routing
//! head (logit index 8).
//! `TriageStage` calls this once per flushed batch, on the provider its plan resolves: CUDA on an
//! NVIDIA host, CPU on Apple Silicon (the CNN is tiny; CoreML's per-call handoff measured slower).
//!
//! **Batch padding.** Flushed batches vary in size (nine sizes over the 200-page OpenDataLoader
//! corpus), and ONNX Runtime's CUDA `Conv` keeps its cuDNN plan for a session's last input shape
//! only, so on a CUDA session every size change re-plans its convolutions. There, batches are
//! padded with all-zero samples to a multiple of the plan's batch size (`TriageStage` flushes at
//! most that many pages), so the session sees one shape, and the padding samples' outputs are
//! discarded. CPU sessions, and calls without a planned batch size, keep the exact batch.
//!
//! This is not output-neutral by construction. Each page's input is unchanged, but cuDNN picks
//! its convolution algorithms per input shape, so a page's routing probability on CUDA depends on
//! the size of the batch it ran in, by up to about 4e-3; a page within that of the routing
//! threshold can route differently. Padding stabilizes the batch shape across timing-dependent
//! flushes. Parsed output was byte-identical to unpadded batches on every document measured.

use std::sync::{Arc, LazyLock, Mutex};

use ort::session::Session;
use ort::value::Tensor;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::model_cache::{model_cache, ModelCache};
use crate::onnx_session::{load_session, OnnxEvidence, OnnxSessionConfig};

const MAX_TRIAGE_MODELS: usize = 2;
const SIDE: usize = 224;
const ROUTING_HEAD: usize = 8;

struct TriageModel {
    session: Mutex<Session>,
    evidence: OnnxEvidence,
    input_name: String,
    output_name: String,
}

static MODELS: LazyLock<ModelCache<TriageModel>> = LazyLock::new(|| model_cache(MAX_TRIAGE_MODELS));

fn load(path: &str, config: &OnnxSessionConfig) -> Result<TriageModel, String> {
    let (session, evidence) = load_session(path, config).map_err(|e| format!("triage: {e}"))?;
    let input_name = session
        .inputs
        .first()
        .map(|i| i.name.clone())
        .ok_or_else(|| "triage: model has no input".to_string())?;
    let output_name = session
        .outputs
        .first()
        .map(|o| o.name.clone())
        .ok_or_else(|| "triage: model has no output".to_string())?;
    Ok(TriageModel {
        session: Mutex::new(session),
        evidence,
        input_name,
        output_name,
    })
}

fn model(
    path: &str,
    config: &OnnxSessionConfig,
    config_key: &str,
) -> Result<Arc<TriageModel>, String> {
    let key = format!("{path}\u{1}{config_key}");
    MODELS.get_or_insert_with(&key, || load(path, config).map(Arc::new))
}

/// `thumbs` is `n` row-major 224×224 RGB thumbnails concatenated (`n * 224*224*3` bytes). Returns the
/// routing probability per page = `sigmoid(logits[:, 8])`. Preprocessing:
/// HWC uint8 → CHW f32 → `÷ 255` → `(x - mean) / std`.
fn route(
    model_path: &str,
    thumbs: &[u8],
    n: usize,
    mean: [f32; 3],
    std: [f32; 3],
    config: &OnnxSessionConfig,
    config_key: &str,
) -> Result<Vec<f64>, String> {
    let stride = SIDE * SIDE * 3;
    let elements = n
        .checked_mul(stride)
        .filter(|&len| len <= isize::MAX as usize / size_of::<f32>())
        .ok_or_else(|| "triage: thumbnail batch exceeds tensor size limit".to_string())?;
    if thumbs.len() != elements {
        return Err(format!(
            "triage: thumbs len {} != n*224*224*3",
            thumbs.len()
        ));
    }
    // Pad only on a session that registered CUDA: a CUDA request whose registration fell back to
    // CPU keeps the exact batch.
    let m = model(model_path, config, config_key)?;
    let bucket = m.evidence.cuda().then(|| config.batch_size()).flatten();
    let padded_elements = padded_batch(n, bucket)
        .and_then(|padded| padded.checked_mul(stride))
        .filter(|&len| len <= isize::MAX as usize / size_of::<f32>())
        .ok_or_else(|| "triage: thumbnail batch exceeds tensor size limit".to_string())?;
    let padded_n = padded_elements / stride;
    // Padding samples stay all-zero (the normalized mean image); their logits are dropped below.
    let mut tensor = vec![0f32; padded_elements];
    for b in 0..n {
        let img = &thumbs[b * stride..(b + 1) * stride];
        for y in 0..SIDE {
            for x in 0..SIDE {
                let p = (y * SIDE + x) * 3;
                for c in 0..3 {
                    let v = img[p + c] as f32 / 255.0;
                    tensor[b * 3 * SIDE * SIDE + c * SIDE * SIDE + y * SIDE + x] =
                        (v - mean[c]) / std[c];
                }
            }
        }
    }

    let mut sess = m
        .session
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let t = Tensor::from_array((vec![padded_n, 3, SIDE, SIDE], tensor))
        .map_err(|e| format!("triage: tensor: {e}"))?;
    let input = m.input_name.as_str();
    let outputs = sess
        .run(ort::inputs![input => t])
        .map_err(|e| format!("triage: run: {e}"))?;
    let (oshape, logits) = outputs
        .get(m.output_name.as_str())
        .ok_or_else(|| format!("triage: no output `{}`", m.output_name))?
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("triage: extract: {e}"))?;
    let probabilities = page_probabilities(oshape, logits, n, padded_n)?;
    m.evidence.record(config);
    Ok(probabilities)
}

/// The batch the session runs for `n` pages: padded to a multiple of `bucket` (the plan's batch
/// size, on a CUDA session), otherwise `n` itself. `None` on overflow.
fn padded_batch(n: usize, bucket: Option<usize>) -> Option<usize> {
    match bucket {
        Some(bucket) if bucket > 1 => n.checked_next_multiple_of(bucket),
        _ => Some(n),
    }
}

/// Routing probabilities for the first `n` of a `padded_n`-sample batch: the logits are validated
/// against the batch that ran, and the padding samples' rows are dropped.
fn page_probabilities(
    shape: &[i64],
    logits: &[f32],
    n: usize,
    padded_n: usize,
) -> Result<Vec<f64>, String> {
    let mut probabilities = routing_probabilities(shape, logits, padded_n)?;
    probabilities.truncate(n);
    Ok(probabilities)
}

fn routing_probabilities(shape: &[i64], logits: &[f32], n: usize) -> Result<Vec<f64>, String> {
    let [batch, classes] = shape else {
        return Err(format!("triage: expected rank-2 logits, got {shape:?}"));
    };
    let ncls = usize::try_from(*classes)
        .ok()
        .filter(|&classes| classes > ROUTING_HEAD)
        .ok_or_else(|| format!("triage: missing routing head in logits shape {shape:?}"))?;
    if usize::try_from(*batch).ok() != Some(n) || n.checked_mul(ncls) != Some(logits.len()) {
        return Err(format!(
            "triage: logits shape {shape:?} does not match batch {n} and data length {}",
            logits.len()
        ));
    }
    Ok((0..n)
        .map(|b| {
            let logit = logits[b * ncls + ROUTING_HEAD];
            1.0 / (1.0 + (-logit as f64).exp())
        })
        .collect())
}

/// Python entry: routing probability per page for a batch of 224×224 RGB thumbnails.
#[pyfunction]
#[pyo3(signature = (model_path, thumbs, n, mean, std, onnx_config=None))]
pub(crate) fn triage_route_batch(
    py: Python<'_>,
    model_path: &str,
    thumbs: &[u8],
    n: usize,
    mean: [f32; 3],
    std: [f32; 3],
    onnx_config: Option<&str>,
) -> PyResult<Vec<f64>> {
    let config = OnnxSessionConfig::parse_for(onnx_config, "document_triage")
        .map_err(PyRuntimeError::new_err)?;
    let config_key = config.cache_key().map_err(PyRuntimeError::new_err)?;
    let model_path = model_path.to_string();
    let thumbs = thumbs.to_vec();
    py.detach(move || route(&model_path, &thumbs, n, mean, std, &config, &config_key))
        .map_err(PyRuntimeError::new_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_input_is_rejected_before_model_loading() {
        let error = route(
            "/nonexistent-model",
            &[],
            usize::MAX,
            [0.; 3],
            [1.; 3],
            &OnnxSessionConfig::default(),
            "test",
        )
        .unwrap_err();
        assert!(error.contains("tensor size limit"));
    }

    #[test]
    fn malformed_logits_are_errors_not_panics() {
        for shape in [
            vec![],
            vec![1],
            vec![1, 9, 1],
            vec![1, 8],
            vec![1, -1],
            vec![2, 9],
        ] {
            assert!(
                routing_probabilities(&shape, &[0.; 9], 1).is_err(),
                "{shape:?}"
            );
        }
        assert!(routing_probabilities(&[1, 9], &[0.; 8], 1).is_err());
        assert!(routing_probabilities(&[1, 9], &[0.; 10], 1).is_err());
    }

    #[test]
    fn cuda_batches_pad_to_the_planned_batch_and_padding_rows_are_dropped() {
        assert_eq!(padded_batch(0, Some(32)), Some(0));
        assert_eq!(padded_batch(1, Some(32)), Some(32));
        assert_eq!(padded_batch(32, Some(32)), Some(32));
        assert_eq!(padded_batch(33, Some(32)), Some(64));
        assert_eq!(padded_batch(3, Some(16)), Some(16));
        assert_eq!(padded_batch(5, None), Some(5));
        assert_eq!(padded_batch(5, Some(1)), Some(5));
        assert_eq!(padded_batch(usize::MAX, Some(32)), None);

        // The bucket comes from the plan's batch size.
        let planned = OnnxSessionConfig::parse(Some(
            r#"{"providers":["CUDAExecutionProvider"],
            "plan":{"operation":"read_documents","workload":"document_triage",
                "fingerprint":"triage-bucket-test","session_concurrency":1,
                "stage_window":1,"batch_size":24}}"#,
        ))
        .unwrap();
        assert_eq!(planned.batch_size(), Some(24));
        assert_eq!(OnnxSessionConfig::default().batch_size(), None);

        // Three pages in a padded batch; every padding row carries a sentinel routing logit.
        let (n, ncls) = (3, ROUTING_HEAD + 1);
        let padded_n = padded_batch(n, Some(32)).unwrap();
        let mut logits = vec![0f32; padded_n * ncls];
        for b in 0..padded_n {
            logits[b * ncls + ROUTING_HEAD] = if b < n { b as f32 } else { 99. };
        }
        let shape = [padded_n as i64, ncls as i64];
        let result = page_probabilities(&shape, &logits, n, padded_n).unwrap();
        assert_eq!(result.len(), n);
        for (b, p) in result.iter().enumerate() {
            assert!((p - 1. / (1. + (-(b as f64)).exp())).abs() < f64::EPSILON);
        }
        // The logits must match the batch that ran, not the page count.
        assert!(
            page_probabilities(&[n as i64, ncls as i64], &logits[..n * ncls], n, padded_n).is_err()
        );
    }

    #[test]
    fn routing_head_preserves_batch_order() {
        let mut logits = [0.; 20];
        logits[18] = 2.;
        let result = routing_probabilities(&[2, 10], &logits, 2).unwrap();
        assert_eq!(result[0], 0.5);
        assert!((result[1] - 1. / (1. + (-2_f64).exp())).abs() < f64::EPSILON);
    }
}
